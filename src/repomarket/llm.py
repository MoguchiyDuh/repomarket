from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from typing import Any

from . import net
from .settings import Settings
from .websearch import retry_after_seconds

BASE_URL = "https://opencode.ai/inference/go/openai/v1"
MODEL = "deepseek-v4.1-flash"
KEY_VARIABLE = "OPENCODE_API_KEY"
_MAX_RESPONSE_BYTES = 16 * 1024 * 1024
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_RETRY_DELAYS = (2.0, 5.0)
_MAX_RETRY_AFTER = 30.0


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
        body = {
            "model": MODEL,
            "messages": list(messages),
            "tools": list(tools),
            "tool_choice": "required",
            "reasoning_effort": self._settings.reasoning_effort,
        }
        delays = iter(_RETRY_DELAYS)
        while True:
            try:
                response = net.request(
                    "POST",
                    f"{BASE_URL}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self._key}",
                        "Accept": "application/json",
                        "x-opencode-session": self._session,
                    },
                    json_body=body,
                    timeout=self._settings.model_timeout_seconds,
                    max_bytes=_MAX_RESPONSE_BYTES,
                )
                payload = response.json()
                break
            except net.HttpError as error:
                delay = next(delays, None)
                if delay is None or error.status not in _RETRY_STATUSES:
                    raise ModelError(f"{MODEL} request failed: {error}") from None
                wait = retry_after_seconds(error.headers, time.time(), delay)
            except net.ConnectionFailedError as error:
                delay = next(delays, None)
                if delay is None:
                    raise ModelError(f"{MODEL} request failed: {error}") from None
                wait = delay
            except net.NetError as error:
                raise ModelError(f"{MODEL} request failed: {error}") from None
            time.sleep(min(wait, _MAX_RETRY_AFTER))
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
