from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

ENV_PREFIX = "REPOMARKET_"
_FRACTIONS = frozenset(
    {
        "relevance_weight",
        "popularity_weight",
        "proprietary_multiplier",
        "paid_multiplier",
    }
)
MAX_FETCH_TIMEOUT_SECONDS = 120.0
REASONING_EFFORTS = ("low", "high", "max")


class SettingsError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class Settings:
    max_web_queries: int = 3
    max_github_queries: int = 3
    max_github_queries_anonymous: int = 2
    max_fetches: int = 8
    max_results: int = 10
    max_turns: int = 16
    search_results_per_query: int = 8
    github_results_per_query: int = 10
    relevance_weight: float = 0.8
    popularity_weight: float = 0.2
    proprietary_multiplier: float = 0.7
    paid_multiplier: float = 0.6
    active_days: int = 180
    stale_days: int = 730
    rate_limit_cooldown_seconds: float = 60.0
    quota_cooldown_seconds: float = 900.0
    model_timeout_seconds: float = 300.0
    search_timeout_seconds: float = 25.0
    github_timeout_seconds: float = 20.0
    fetch_timeout_seconds: float = 30.0
    search_max_bytes: int = 262144
    fetch_max_bytes: int = 5242880
    tool_output_max_chars: int = 30000
    reasoning_effort: str = "high"

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if environ is None else environ
        values: dict[str, Any] = {}
        for item in fields(cls):
            name = ENV_PREFIX + item.name.upper()
            raw = env.get(name, "").strip()
            if not raw:
                continue
            if item.type == "str":
                values[item.name] = raw
                continue
            try:
                values[item.name] = int(raw) if item.type == "int" else float(raw)
            except ValueError:
                kind = "an integer" if item.type == "int" else "a number"
                raise SettingsError(f"{name} must be {kind}") from None
        settings = cls(**values)
        settings.validate()
        return settings

    def validate(self) -> None:
        for item in fields(self):
            name = ENV_PREFIX + item.name.upper()
            value = getattr(self, item.name)
            if isinstance(value, str):
                continue
            if not math.isfinite(value):
                raise SettingsError(f"{name} must be finite")
            if item.name in _FRACTIONS:
                if not 0.0 <= value <= 1.0:
                    raise SettingsError(f"{name} must be between 0 and 1")
            elif value <= 0:
                raise SettingsError(f"{name} must be greater than 0")
        if not math.isclose(self.relevance_weight + self.popularity_weight, 1.0):
            raise SettingsError(
                f"{ENV_PREFIX}RELEVANCE_WEIGHT and {ENV_PREFIX}POPULARITY_WEIGHT must sum to 1"
            )
        if self.reasoning_effort not in REASONING_EFFORTS:
            raise SettingsError(
                f"{ENV_PREFIX}REASONING_EFFORT must be one of {', '.join(REASONING_EFFORTS)}"
            )
        if self.fetch_timeout_seconds > MAX_FETCH_TIMEOUT_SECONDS:
            raise SettingsError(
                f"{ENV_PREFIX}FETCH_TIMEOUT_SECONDS must be at most {MAX_FETCH_TIMEOUT_SECONDS:g}"
            )


def state_directory(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    if os.name == "nt":
        base = env.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    else:
        base = env.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "repomarket"
