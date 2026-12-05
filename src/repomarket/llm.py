from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

from . import net
from .settings import Settings

BASE_URL = "https://opencode.ai/inference/go/openai/v1"
MODEL = "deepseek-v4.1-flash"
KEY_VARIABLE = "OPENCODE_API_KEY"
_MAX_RESPONSE_BYTES = 16 * 1024 * 1024


class ModelError(Exception):
    pass


class Model:
    def __init__(self, settings: Settings, key: str) -> None:
        self._settings = settings
        self._key = key
        self._session = str(uuid.uuid4())

    def complete(
        self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
    ) -> dict[str, Any]:
        try:
            response = net.request(
                "POST",
                f"{BASE_URL}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self._key}",
                    "Accept": "application/json",
                    "x-opencode-session": self._session,
                },
                json_body={
                    "model": MODEL,
                    "messages": list(messages),
                    "tools": list(tools),
                    "tool_choice": "required",
                    "reasoning_effort": self._settings.reasoning_effort,
                },
                timeout=self._settings.model_timeout_seconds,
                max_bytes=_MAX_RESPONSE_BYTES,
            )
            payload = response.json()
        except net.NetError as error:
            raise ModelError(f"{MODEL} request failed: {error}") from None
        choices = payload.get("choices") if isinstance(payload, dict) else None
        if (
            not isinstance(choices, list)
            or not choices
            or not isinstance(choices[0], dict)
        ):
            raise ModelError(f"{MODEL} returned no choices")
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise ModelError(f"{MODEL} returned no message")
        return message
