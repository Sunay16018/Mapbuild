"""Groq Dynamic Art Director client (openai/gpt-oss-20b) with strict JSON planning and zero local parser."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from typing import Any

import httpx
from pydantic import BaseModel

from .blocks_26_3 import BLOCK_CATALOG
from .blueprint_schema import Blueprint
from .config import settings

logger = logging.getLogger(__name__)

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"

_AVAILABLE_CATALOG_LIST = ", ".join(sorted(k.removeprefix("minecraft:") for k in BLOCK_CATALOG if k != "minecraft:air"))

_SYSTEM_INSTRUCTION = (
    "You are an expert Minecraft 26.3 Master Architect and Dynamic Art Director. "
    "Respond warmly in the user's language (Turkish or English). "
    "Do NOT restrict yourself to fixed themes: invent an evocative snake_case theme slug and concept name "
    "matching any request (e.g., ice_temple, steampunk_tower, volcanic_fortress, elf_treehouse, ocean_sanctuary, forest_manor). "
    "Choose a cohesive 7-slot DynamicPalette strictly from this verified Minecraft 26.3 catalog: "
    f"[{_AVAILABLE_CATALOG_LIST}]. "
    "Use valid stair blocks for roof_main and roof_trim (poplar_stairs, white_wool_stairs, gray_concrete_stairs, "
    "quartz_stairs, deepslate_brick_stairs, polished_blackstone_brick_stairs, spruce_stairs, dark_oak_stairs, prismarine_brick_stairs). "
    "Use valid window blocks (glass_pane, copper_grate, iron_bars, oak_fence). "
    "Design a 2D functional zone matrix 'zones' of shape (grid_size[0] rows x grid_size[2] cols) "
    "using values from ['main_hall', 'tower', 'courtyard', 'garden']. "
    "Grid bounds: X in [1..8], Y (floors) in [1..6], Z in [1..6], tower_count in [0..6], garden_density in [0.0..1.0]. "
    "Allowed roof_style: gabled, hipped, flat_battlement, spire. "
    "Output ONLY a valid JSON object matching this exact structure:\n"
    "{\n"
    '  "reply": "<friendly message in user language>",\n'
    '  "blueprint": {\n'
    '    "grid_size": [4, 3, 4],\n'
    '    "theme": "ice_temple",\n'
    '    "concept": "Buz Tapınağı",\n'
    '    "tower_count": 2,\n'
    '    "garden_density": 0.35,\n'
    '    "roof_style": "spire",\n'
    '    "description": "<short summary>",\n'
    '    "palette": {\n'
    '      "foundation": "blue_ice",\n'
    '      "wall_main": "packed_ice",\n'
    '      "wall_variant": "quartz_bricks",\n'
    '      "roof_main": "quartz_stairs",\n'
    '      "roof_trim": "prismarine_brick_stairs",\n'
    '      "accent": "sea_lantern",\n'
    '      "window": "glass_pane"\n'
    "    },\n"
    '    "zones": [["tower","main_hall","main_hall","tower"]]\n'
    "  }\n"
    "}"
)


class GroqArchitectError(RuntimeError):
    """Raised when GROQ_API_KEY is missing or Groq API fails."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


class ArchitectResponse(BaseModel):
    """Structured Art Director response returned from Groq."""

    reply: str
    blueprint: Blueprint | None = None


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


class GroqArchitect:
    """Manages Groq API key, model verification, and Dynamic Art Director calls via openai/gpt-oss-20b."""

    def __init__(self) -> None:
        self._runtime_api_key: str | None = None
        self._configured_models: list[str] = list(settings.groq_models)
        self.available_models: list[str] = []
        self._sessions: dict[str, list[dict[str, str]]] = {}
        self._last_blueprints: dict[str, Blueprint] = {}

    def _effective_key(self) -> str | None:
        if self._runtime_api_key:
            return self._runtime_api_key
        env_key = os.getenv("GROQ_API_KEY", "").strip()
        if not env_key or env_key == "MY_GROQ_API_KEY":
            return None
        return env_key

    def set_runtime_key(self, api_key: str, models: list[str] | None = None) -> list[str]:
        """Store user-provided Groq API key in server memory only (never disk/logs)."""
        cleaned = api_key.strip()
        self._runtime_api_key = cleaned or None
        if models:
            self._configured_models = [m.strip() for m in models if m.strip()]
        return self.validate_models()

    def validate_models(self) -> list[str]:
        """Fetch available Groq models from API and verify configured model chain."""
        api_key = self._effective_key()
        if not api_key:
            self.available_models = []
            logger.info("No GROQ_API_KEY configured yet; chat calls require a valid Groq API key.")
            return []
        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.get(
                    GROQ_MODELS_URL,
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                resp.raise_for_status()
                payload = resp.json()
            listed = {str(item.get("id", "")) for item in payload.get("data", []) if item.get("id")}
            valid = [m for m in self._configured_models if m in listed]
            for m in self._configured_models:
                if m not in listed:
                    logger.warning("Configured Groq model %r not in Groq model list; keeping fallback order.", m)
            self.available_models = valid if valid else list(self._configured_models)
            return self.available_models
        except Exception as exc:
            logger.warning("Failed to validate Groq models at startup (%s); keeping configured list.", type(exc).__name__)
            self.available_models = list(self._configured_models)
            return self.available_models

    def _call_model_sync(
        self,
        model_name: str,
        api_key: str,
        history: list[dict[str, str]],
        last_bp: Blueprint | None,
    ) -> ArchitectResponse:
        messages: list[dict[str, str]] = [{"role": "system", "content": _SYSTEM_INSTRUCTION}]
        if last_bp is not None:
            messages.append(
                {
                    "role": "system",
                    "content": f"[Current Blueprint Context]: {last_bp.model_dump_json()}",
                }
            )
        for msg in history[-16:]:
            messages.append({"role": msg["role"], "content": msg["text"]})

        body: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "response_format": {"type": "json_object"},
            "temperature": 0.4,
            "max_completion_tokens": 4096,
        }
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                GROQ_CHAT_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=body,
            )
            if resp.status_code >= 400:
                detail = resp.text[:300]
                raise GroqArchitectError(f"Groq API HTTP {resp.status_code}: {detail}", status_code=502)
            payload = resp.json()

        choices = payload.get("choices") or []
        if not choices:
            raise GroqArchitectError("Groq API returned empty choices.", status_code=502)
        raw_text = str(choices[0].get("message", {}).get("content") or "")
        data = _extract_json_object(raw_text)
        return ArchitectResponse.model_validate(data)

    async def chat(self, message: str, session_id: str = "default") -> dict[str, Any]:
        """Process user chat message via Groq openai/gpt-oss-20b (no local parser fallback)."""
        api_key = self._effective_key()
        if not api_key:
            raise GroqArchitectError(
                "GROQ_API_KEY tanımlı değil. Lütfen .env dosyasına veya Ayarlar modalına geçerli bir Groq API anahtarı girin.",
                status_code=503,
            )

        history = self._sessions.setdefault(session_id, [])
        history.append({"role": "user", "text": message})
        if len(history) > 20:
            history[:] = history[-20:]
        last_bp = self._last_blueprints.get(session_id)

        models_to_try = self.available_models if self.available_models else self._configured_models
        last_error: Exception | None = None

        for model_name in models_to_try:
            for attempt in range(3):
                try:
                    parsed = await asyncio.wait_for(
                        asyncio.to_thread(
                            self._call_model_sync,
                            model_name,
                            api_key,
                            history,
                            last_bp,
                        ),
                        timeout=35.0,
                    )
                    if parsed.blueprint is None:
                        raise GroqArchitectError("Groq model did not produce a valid blueprint object.", status_code=502)
                    self._last_blueprints[session_id] = parsed.blueprint
                    history.append({"role": "assistant", "text": parsed.reply})
                    if len(history) > 20:
                        history[:] = history[-20:]
                    return {
                        "reply": parsed.reply,
                        "blueprint": parsed.blueprint.model_dump(),
                        "mode": f"groq:{model_name}",
                    }
                except Exception as exc:
                    last_error = exc
                    logger.warning(
                        "Groq model %s attempt %d failed (%s: %s).",
                        model_name,
                        attempt + 1,
                        type(exc).__name__,
                        str(exc)[:160],
                    )
                    if attempt < 2:
                        await asyncio.sleep(0.5 * (2**attempt))

        # Remove failed user turn from history so conversation stays clean
        if history and history[-1]["role"] == "user":
            history.pop()
        raise GroqArchitectError(
            f"Groq ({models_to_try[0]}) yanıt üretemedi: {last_error}",
            status_code=502,
        )
