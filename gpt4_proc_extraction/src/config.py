"""Configuration helpers for the GPT-4 relation extraction project."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()


class Settings(BaseModel):
    """Application-level configuration sourced from environment variables."""

    openai_api_key: Optional[str] = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY") or None)
    openai_base_url: Optional[str] = Field(default_factory=lambda: os.getenv("OPENAI_BASE_URL") or None)
    default_model: str = Field(default_factory=lambda: os.getenv("OPENAI_MODEL") or "gpt-4o-mini")
    default_input_path: Path = Field(default=Path("./data/tot_dataset.json"))
    default_predictions_path: Path = Field(default=Path("./outputs/predictions.jsonl"))
    default_metrics_path: Path = Field(default=Path("./outputs/metrics.json"))

    @property
    def has_api_key(self) -> bool:
        """Return whether an OpenAI API key is present."""
        return bool(self.openai_api_key)


SETTINGS = Settings()


def resolve_model(override: Optional[str]) -> str:
    """Resolve the effective OpenAI model name."""
    return (override or SETTINGS.default_model).strip()


def ensure_parent_dir(path: Path) -> Path:
    """Create parent directories for *path* and return the path for convenience."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
