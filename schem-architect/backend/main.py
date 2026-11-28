"""FastAPI application server for Schem Architect with Dynamic Art Director and BuildScorer."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections import OrderedDict, defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .blueprint_schema import Blueprint
from .config import configure_logging, settings
from .groq_architect import GroqArchitect, GroqArchitectError
from .rl_trainer import DuplicateVoteError, RLTrainer, TrajectoryNotFoundError
from .schematics_exporter import export_schem_v2, export_schem_v3
from .wfc_engine import BlueprintSpec, WFCFailureError, assemble_voxels

configure_logging()
logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1200)
    session_id: str = Field(default="default", min_length=1, max_length=64)


class GenerateRequest(BaseModel):
    blueprint: Blueprint


class FeedbackRequest(BaseModel):
    build_id: str = Field(..., min_length=1, max_length=64)
    vote: Literal[50, -50]


class GroqKeyRequest(BaseModel):
    api_key: str = Field(default="", max_length=256)
    models: list[str] | None = None


class BuildStore:
    """In-memory LRU (max 20) + disk cache for generated builds."""

    def __init__(self, cache_dir: Path, max_items: int = 20) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_items = max_items
        self._lru: OrderedDict[str, tuple[np.ndarray, list[str], dict[str, Any]]] = OrderedDict()

    def put(self, build_id: str, voxels: np.ndarray, palette: list[str], meta: dict[str, Any]) -> None:
        if build_id in self._lru:
            self._lru.move_to_end(build_id)
        self._lru[build_id] = (voxels, palette, meta)
        while len(self._lru) > self.max_items:
            self._lru.popitem(last=False)

        np.savez_compressed(self.cache_dir / f"{build_id}.npz", voxels=voxels)
        (self.cache_dir / f"{build_id}.json").write_text(
            json.dumps({"palette": palette, "meta": meta}),
            encoding="utf-8",
        )

    def get(self, build_id: str) -> tuple[np.ndarray, list[str], dict[str, Any]] | None:
        if build_id in self._lru:
            self._lru.move_to_end(build_id)
            return self._lru[build_id]
        npz_p = self.cache_dir / f"{build_id}.npz"
        json_p = self.cache_dir / f"{build_id}.json"
        if not npz_p.exists() or not json_p.exists():
            return None
        with np.load(npz_p) as data:
            voxels = data["voxels"]
        info = json.loads(json_p.read_text(encoding="utf-8"))
        item = (voxels, info["palette"], info["meta"])
        self._lru[build_id] = item
        while len(self._lru) > self.max_items:
            self._lru.popitem(last=False)
        return item


class RateLimiter:
    """Simple per-IP sliding window rate limiter."""

    def __init__(self, limit_per_min: int = 60) -> None:
        self.limit = limit_per_min
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, ip: str) -> None:
        now = time.monotonic()
        dq = self._hits[ip]
        while dq and now - dq[0] > 60.0:
            dq.popleft()
        if len(dq) >= self.limit:
            raise HTTPException(status_code=429, detail="Rate limit exceeded; please retry shortly.")
        dq.append(now)


def create_app(data_dir: Path | None = None, start_trainer: bool = True) -> FastAPI:
    """Application factory enabling isolated test instances."""
    effective_data = data_dir or settings.data_dir
    trainer = RLTrainer(data_dir=effective_data)
    architect = GroqArchitect()
    builds = BuildStore(cache_dir=effective_data / "builds", max_items=settings.max_cached_builds)
    limiter = RateLimiter(limit_per_min=settings.rate_limit_per_min)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        architect.validate_models()
        if start_trainer:
            trainer.start_background()
        try:
            yield
        finally:
            await trainer.stop_background()

    app = FastAPI(title="Schem Architect", version="2.0.0", lifespan=lifespan)
    app.state.trainer = trainer
    app.state.architect = architect
    app.state.builds = builds

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(HTTPException)
    async def http_exc_handler(_req: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": f"HTTP_{exc.status_code}", "detail": str(exc.detail)},
        )

    @app.exception_handler(RequestValidationError)
    async def val_exc_handler(_req: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"error": "VALIDATION_ERROR", "detail": str(exc.errors())},
        )

    @app.exception_handler(Exception)
    async def generic_exc_handler(_req: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"error": "INTERNAL_ERROR", "detail": "An internal error occurred."},
        )

    def _client_ip(request: Request) -> str:
        return request.client.host if request.client else "unknown"

    @app.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        index_path = settings.frontend_dir / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(index_path)

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "data_version": settings.mc_data_version,
            "trainer_status": trainer.get_metrics()["status"],
        }

    @app.post("/api/chat")
    async def chat_endpoint(req: ChatRequest, request: Request) -> dict[str, Any]:
        limiter.check(_client_ip(request))
        try:
            return await architect.chat(req.message, session_id=req.session_id)
        except GroqArchitectError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    @app.post("/api/generate")
    async def generate_endpoint(req: GenerateRequest, request: Request) -> dict[str, Any]:
        limiter.check(_client_ip(request))
        bp = req.blueprint
        seed = bp.seed if bp.seed is not None else int(uuid.uuid4().int % 1_000_000)
        spec = BlueprintSpec(
            grid_size=bp.grid_size,
            theme=bp.theme,
            tower_count=bp.tower_count,
            garden_density=bp.garden_density,
            roof_style=bp.roof_style,
            seed=seed,
            palette=bp.palette,
            zones=bp.zones,
        )
        build_id = uuid.uuid4().hex[:12]
        try:
            action_grid, report = await asyncio.to_thread(trainer.generate_with_policy, spec, build_id)
        except WFCFailureError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        voxels, palette = await asyncio.to_thread(
            assemble_voxels,
            action_grid,
            bp.theme,
            seed,
            bp.palette,
            True,
        )
        w, h, length = (int(d) for d in voxels.shape)
        if w * h * length > settings.max_blocks:
            raise HTTPException(status_code=400, detail="Generated structure exceeds MAX_BLOCKS.")

        meta = {
            "Name": f"SchemArchitect_{bp.theme}_{build_id}",
            "Author": "Rotex",
            "theme": bp.theme,
            "seed": seed,
        }
        builds.put(build_id, voxels, palette, meta)

        nz_x, nz_y, nz_z = np.nonzero(voxels)
        nz_p = voxels[nz_x, nz_y, nz_z]
        sparse_blocks = [
            [int(x), int(y), int(z), int(p)]
            for x, y, z, p in zip(nz_x.tolist(), nz_y.tolist(), nz_z.tolist(), nz_p.tolist())
        ]
        score_report = report.to_dict()
        return {
            "build_id": build_id,
            "size": [w, h, length],
            "palette": palette,
            "blocks": sparse_blocks,
            "block_count": len(sparse_blocks),
            "score_report": score_report,
            "metrics": score_report,
            "blueprint": bp.model_dump(),
        }

    @app.get("/api/build/{build_id}/schem")
    async def download_schem(build_id: str, v: int = Query(default=2, ge=2, le=3)) -> Response:
        if not build_id.isalnum():
            raise HTTPException(status_code=400, detail="Invalid build_id format.")
        found = builds.get(build_id)
        if found is None:
            raise HTTPException(status_code=404, detail=f"Build {build_id} not found.")
        voxels, palette, meta = found
        if v == 3:
            payload = export_schem_v3(voxels, palette, offset=(0, 0, 0), metadata=meta)
        else:
            payload = export_schem_v2(voxels, palette, offset=(0, 0, 0), metadata=meta)
        headers = {
            "Content-Disposition": f'attachment; filename="schem_{build_id}_v{v}.schem"',
            "Cache-Control": "no-store",
        }
        return Response(content=payload, media_type="application/octet-stream", headers=headers)

    @app.post("/api/feedback")
    async def feedback_endpoint(req: FeedbackRequest, request: Request) -> dict[str, Any]:
        limiter.check(_client_ip(request))
        try:
            updated = trainer.apply_feedback(req.build_id, float(req.vote))
        except TrajectoryNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except DuplicateVoteError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"status": "ok", "build_id": req.build_id, "vote": req.vote, "updated_steps": updated}

    @app.get("/api/training-status")
    async def training_status() -> dict[str, Any]:
        return trainer.get_metrics()

    @app.get("/api/training-stream")
    async def training_stream(request: Request) -> StreamingResponse:
        async def event_gen():
            while True:
                if await request.is_disconnected():
                    break
                payload = json.dumps(trainer.get_metrics())
                yield f"data: {payload}\n\n"
                await asyncio.sleep(1.0)

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.post("/api/training/pause")
    async def pause_training() -> dict[str, Any]:
        trainer.pause()
        return trainer.get_metrics()

    @app.post("/api/training/resume")
    async def resume_training() -> dict[str, Any]:
        trainer.resume()
        return trainer.get_metrics()

    @app.post("/api/settings/groq-key")
    async def set_groq_key(req: GroqKeyRequest, request: Request) -> dict[str, Any]:
        limiter.check(_client_ip(request))
        available = await asyncio.to_thread(architect.set_runtime_key, req.api_key, req.models)
        return {
            "configured": bool(req.api_key.strip()),
            "available_models": available,
        }

    return app


app = create_app()
