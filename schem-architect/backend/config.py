"""Central configuration for Schem Architect."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _parse_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _parse_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


def _parse_models(raw: str | None) -> list[str]:
    default = ["openai/gpt-oss-20b"]
    if not raw or not raw.strip():
        return default
    models = [m.strip() for m in raw.split(",") if m.strip()]
    return models or default


@dataclass
class Settings:
    """Application settings loaded from environment variables."""

    mc_data_version: int = field(default_factory=lambda: _parse_int("MC_DATA_VERSION", 5023))
    mc_blocks_report: str = field(default_factory=lambda: os.getenv("MC_BLOCKS_REPORT", "").strip())
    max_blocks: int = field(default_factory=lambda: _parse_int("MAX_BLOCKS", 4_000_000))
    groq_models: list[str] = field(default_factory=lambda: _parse_models(os.getenv("GROQ_MODELS") or os.getenv("GROQ_MODEL")))
    eps_start: float = field(default_factory=lambda: _parse_float("EPS_START", 1.0))
    eps_min: float = field(default_factory=lambda: _parse_float("EPS_MIN", 0.05))
    eps_decay: float = field(default_factory=lambda: _parse_float("EPS_DECAY", 0.995))
    alpha_start: float = field(default_factory=lambda: _parse_float("ALPHA_START", 0.1))
    alpha_min: float = field(default_factory=lambda: _parse_float("ALPHA_MIN", 0.02))
    gamma: float = field(default_factory=lambda: _parse_float("GAMMA", 0.95))
    data_dir: Path = field(default_factory=lambda: BASE_DIR / "data")
    frontend_dir: Path = field(default_factory=lambda: BASE_DIR / "frontend")
    max_cached_builds: int = 20
    rate_limit_per_min: int = 60
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper())
    cors_origins: list[str] = field(
        default_factory=lambda: [
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
    )


settings = Settings()
settings.data_dir.mkdir(parents=True, exist_ok=True)


def configure_logging() -> None:
    """Configure root logger without leaking secrets."""
    level = getattr(logging, settings.log_level, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
