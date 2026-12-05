from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from . import __version__

USER_AGENT = f"repomarket/{__version__}"
_ERROR_DETAIL_BYTES = 2048
_ERROR_DETAIL_CHARS = 300


class NetError(Exception):
    pass


class HttpError(NetError):
    def __init__(self, status: int, headers: Mapping[str, str], detail: str) -> None:
        super().__init__(f"HTTP {status}: {detail}" if detail else f"HTTP {status}")
        self.status = status
        self.headers = headers


class ConnectionFailedError(NetError):
    pass


class ResponseTooLargeError(NetError):
    pass


@dataclass(frozen=True, slots=True)
class Response:
    status: int
    url: str
    headers: Mapping[str, str]
    body: bytes

    def text(self) -> str:
        return self.body.decode("utf-8", "replace")

    def json(self) -> Any:
        try:
            return json.loads(self.body)
        except ValueError:
            raise NetError("response is not valid JSON") from None


def _lower(headers: Any) -> dict[str, str]:
    return {key.lower(): value for key, value in headers.items()}


def request(
    method: str,
    url: str,
    *,
    timeout: float,
    max_bytes: int,
    headers: Mapping[str, str] | None = None,
    json_body: object | None = None,
    check: Callable[[Mapping[str, str]], None] | None = None,
    opener: urllib.request.OpenerDirector | None = None,
) -> Response:
    request_headers = {"User-Agent": USER_AGENT, **(headers or {})}
    data = None
    if json_body is not None:
        data = json.dumps(json_body).encode()
        request_headers["Content-Type"] = "application/json"
    prepared = urllib.request.Request(
        url, data=data, headers=request_headers, method=method
    )
    open_url = urllib.request.urlopen if opener is None else opener.open
    try:
        with open_url(prepared, timeout=timeout) as response:
            response_headers = _lower(response.headers)
            if check is not None:
                check(response_headers)
            body = response.read(max_bytes + 1)
            if len(body) > max_bytes:
                raise ResponseTooLargeError(f"response exceeds {max_bytes} bytes")
            return Response(response.status, response.url, response_headers, body)
    except urllib.error.HTTPError as error:
        detail = " ".join(
            error.read(_ERROR_DETAIL_BYTES).decode("utf-8", "replace").split()
        )[:_ERROR_DETAIL_CHARS]
        raise HttpError(error.code, _lower(error.headers), detail) from None
    except urllib.error.URLError as error:
        raise ConnectionFailedError(f"connection failed: {error.reason}") from None
    except TimeoutError:
        raise ConnectionFailedError(f"timed out after {timeout:g}s") from None
    except OSError as error:
        raise ConnectionFailedError(
            f"connection failed: {error.strerror or error}"
        ) from None
    except http.client.HTTPException as error:
        raise ConnectionFailedError(
            f"connection failed: {type(error).__name__}"
        ) from None
