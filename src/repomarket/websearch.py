from __future__ import annotations

import base64
import json
import math
import os
import random
import re
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from enum import StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus, urlencode

from . import __version__, net
from .settings import Settings, state_directory

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

STATE_VERSION = 1
STATE_FILENAME = "websearch.json"
LOCK_FILENAME = "websearch.lock"
MCP_ACCEPT = "application/json, text/event-stream"
TINYFISH_PROTOCOL_VERSION = "2025-06-18"


class Provider(StrEnum):
    EXA = "exa"
    FIRECRAWL = "firecrawl"
    PARALLEL = "parallel"
    TAVILY = "tavily"
    TINYFISH = "tinyfish"


KEY_VARIABLES = {
    Provider.EXA: "EXA_API_KEY",
    Provider.FIRECRAWL: "FIRECRAWL_API_KEY",
    Provider.PARALLEL: "PARALLEL_API_KEY",
    Provider.TAVILY: "TAVILY_API_KEY",
    Provider.TINYFISH: "TINYFISH_API_KEY",
}


@dataclass(frozen=True, slots=True)
class Hit:
    url: str
    title: str
    snippet: str


class SearchError(Exception):
    pass


class ProviderError(SearchError):
    pass


class McpToolError(SearchError):
    pass


class SearchUnavailableError(SearchError):
    pass


class StateError(SearchError):
    pass


def _messages(text: str) -> Iterator[Any]:
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            yield json.loads(stripped)
        except ValueError:
            pass
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload.startswith("{"):
            try:
                yield json.loads(payload)
            except ValueError:
                continue


def _call_mcp(
    url: str,
    tool: str,
    arguments: Mapping[str, object],
    headers: Mapping[str, str],
    settings: Settings,
) -> dict[str, Any]:
    response = net.request(
        "POST",
        url,
        headers={"Accept": MCP_ACCEPT, **headers},
        json_body={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool, "arguments": dict(arguments)},
        },
        timeout=settings.search_timeout_seconds,
        max_bytes=settings.search_max_bytes,
    )
    for message in _messages(response.text()):
        if (
            not isinstance(message, dict)
            or message.get("id") is None
            or "method" in message
        ):
            continue
        error = message.get("error")
        if error is not None:
            detail = error.get("message") if isinstance(error, dict) else None
            raise ProviderError(f"{tool}: {detail or 'MCP error'}")
        result = message.get("result")
        if isinstance(result, dict):
            if result.get("isError") is True:
                raise McpToolError(f"{tool}: {_content_text(result) or 'tool error'}")
            return result
    raise ProviderError(f"{tool}: response contained no JSON-RPC result")


def _content_text(result: Mapping[str, Any]) -> str:
    content = result.get("content")
    if not isinstance(content, list):
        return ""
    texts = [
        item["text"]
        for item in content
        if isinstance(item, dict) and isinstance(item.get("text"), str)
    ]
    return "\n".join(text for text in texts if text)


def _resource_json(result: Mapping[str, Any], provider: Provider) -> str | None:
    content = result.get("content")
    if not isinstance(content, list):
        return None
    for item in content:
        resource = item.get("resource") if isinstance(item, dict) else None
        if (
            not isinstance(resource, dict)
            or resource.get("mimeType") != "application/json"
        ):
            continue
        if isinstance(resource.get("text"), str):
            return resource["text"]
        if isinstance(resource.get("blob"), str):
            try:
                return base64.b64decode(resource["blob"], validate=True).decode("utf-8")
            except ValueError:
                raise ProviderError(f"{provider}: resource blob is not valid") from None
    return None


def _json_text(text: str, provider: Provider) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        raise ProviderError(f"{provider}: result is not JSON") from None


def _hits(
    items: Any, title_key: str, snippet: Callable[[dict[str, Any]], str]
) -> list[Hit]:
    hits: list[Hit] = []
    if not isinstance(items, list):
        return hits
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("url"), str):
            continue
        title = item.get(title_key)
        hits.append(
            Hit(item["url"], title if isinstance(title, str) else "", snippet(item))
        )
    return hits


def _string(item: Mapping[str, Any], key: str) -> str:
    value = item.get(key)
    return value if isinstance(value, str) else ""


_EXA_FIELD = re.compile(r"^(Title|URL|Published):[ \t]*(.*)$", re.MULTILINE)
_EXA_CONTENT = re.compile(r"^(?:Highlights|Text):[ \t]*\n?([\s\S]*)", re.MULTILINE)


def _search_exa(query: str, key: str | None, settings: Settings) -> list[Hit]:
    url = "https://mcp.exa.ai/mcp"
    if key is not None:
        url = f"{url}?{urlencode({'exaApiKey': key})}"
    try:
        result = _call_mcp(
            url,
            "web_search_exa",
            {"query": query, "numResults": settings.search_results_per_query},
            {},
            settings,
        )
    except (net.NetError, SearchError) as error:
        if key is not None:
            error.args = tuple(
                str(arg)
                .replace(key, "[redacted]")
                .replace(quote_plus(key), "[redacted]")
                for arg in error.args
            )
        raise
    hits: list[Hit] = []
    for block in _content_text(result).split("\n\n---\n\n"):
        fields = {name: value.strip() for name, value in _EXA_FIELD.findall(block)}
        if not fields.get("URL"):
            continue
        content = _EXA_CONTENT.search(block)
        hits.append(
            Hit(
                fields["URL"],
                fields.get("Title", ""),
                content.group(1).strip() if content else "",
            )
        )
    return hits


def _search_firecrawl(query: str, key: str | None, settings: Settings) -> list[Hit]:
    headers = {} if key is None else {"Authorization": f"Bearer {key}"}
    result = _call_mcp(
        "https://mcp.firecrawl.dev/v2/mcp",
        "firecrawl_search",
        {"query": query, "limit": settings.search_results_per_query},
        headers,
        settings,
    )
    text = _resource_json(result, Provider.FIRECRAWL) or _content_text(result)
    payload = _json_text(text or "{}", Provider.FIRECRAWL)
    data = payload.get("data") if isinstance(payload, dict) else None
    web = data.get("web") if isinstance(data, dict) else None
    return _hits(web, "title", lambda item: _string(item, "description"))


def _search_parallel(query: str, key: str | None, settings: Settings) -> list[Hit]:
    headers = {} if key is None else {"Authorization": f"Bearer {key}"}
    result = _call_mcp(
        "https://search.parallel.ai/mcp",
        "web_search",
        {"objective": query, "search_queries": [query]},
        headers,
        settings,
    )
    structured = result.get("structuredContent")
    items = structured.get("results") if isinstance(structured, dict) else None

    def excerpts(item: dict[str, Any]) -> str:
        values = item.get("excerpts")
        if not isinstance(values, list):
            return ""
        return "\n\n".join(value for value in values if isinstance(value, str))

    return _hits(items, "title", excerpts)[: settings.search_results_per_query]


def _search_tavily(query: str, key: str | None, settings: Settings) -> list[Hit]:
    headers = {"Accept": "application/json", "X-Client-Name": "repomarket"}
    if key is None:
        headers["X-Tavily-Access-Mode"] = "keyless"
    else:
        headers["Authorization"] = f"Bearer {key}"
    response = net.request(
        "POST",
        "https://api.tavily.com/search",
        headers=headers,
        json_body={
            "query": query,
            "search_depth": "basic",
            "chunks_per_source": 3,
            "max_results": settings.search_results_per_query,
        },
        timeout=settings.search_timeout_seconds,
        max_bytes=settings.search_max_bytes,
    )
    payload = response.json()
    items = payload.get("results") if isinstance(payload, dict) else None
    return _hits(items, "title", lambda item: _string(item, "content"))


def _search_tinyfish(query: str, key: str | None, settings: Settings) -> list[Hit]:
    url = "https://agent.tinyfish.ai/mcp"
    if key is None:
        headers = {"X-TinyFish-Access-Mode": "keyless"}
    else:
        headers = {"X-API-Key": key}
        headers["Mcp-Session-Id"] = _tinyfish_session(url, headers, settings)
    result = _call_mcp(url, "search", {"query": query}, headers, settings)
    payload = _json_text(_content_text(result) or "{}", Provider.TINYFISH)
    items = payload.get("results") if isinstance(payload, dict) else None
    return _hits(items, "title", lambda item: _string(item, "snippet"))[
        : settings.search_results_per_query
    ]


def _tinyfish_session(url: str, headers: Mapping[str, str], settings: Settings) -> str:
    response = net.request(
        "POST",
        url,
        headers={"Accept": MCP_ACCEPT, **headers},
        json_body={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": TINYFISH_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "repomarket", "version": __version__},
            },
        },
        timeout=settings.search_timeout_seconds,
        max_bytes=settings.search_max_bytes,
    )
    session = response.headers.get("mcp-session-id", "").strip()
    if not session:
        raise ProviderError("tinyfish: initialize returned no Mcp-Session-Id")
    net.request(
        "POST",
        url,
        headers={"Accept": MCP_ACCEPT, **headers, "Mcp-Session-Id": session},
        json_body={"jsonrpc": "2.0", "method": "notifications/initialized"},
        timeout=settings.search_timeout_seconds,
        max_bytes=settings.search_max_bytes,
    )
    return session


SEARCHERS: dict[Provider, Callable[[str, str | None, Settings], list[Hit]]] = {
    Provider.EXA: _search_exa,
    Provider.FIRECRAWL: _search_firecrawl,
    Provider.PARALLEL: _search_parallel,
    Provider.TAVILY: _search_tavily,
    Provider.TINYFISH: _search_tinyfish,
}


def retry_after_seconds(
    headers: Mapping[str, str], now: float, default: float
) -> float:
    value = headers.get("retry-after", "").strip()
    if not value:
        return default
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = parsedate_to_datetime(value).timestamp() - now
        except (TypeError, ValueError, IndexError):
            return default
    if not math.isfinite(seconds) or seconds < 0:
        return default
    return seconds


@dataclass(slots=True)
class _State:
    affinity: Provider | None
    cooldowns: dict[Provider, int]


def _decode_state(raw: bytes) -> _State:
    try:
        payload = json.loads(raw)
    except ValueError:
        raise StateError("provider state is not valid JSON") from None
    if not isinstance(payload, dict) or set(payload) != {
        "version",
        "affinity",
        "cooldowns",
    }:
        raise StateError("provider state has an invalid shape")
    if type(payload["version"]) is not int or payload["version"] != STATE_VERSION:
        raise StateError(f"unsupported provider state version {payload['version']!r}")
    affinity = payload["affinity"]
    cooldowns = payload["cooldowns"]
    if affinity is not None and (
        not isinstance(affinity, str) or affinity not in Provider._value2member_map_
    ):
        raise StateError("provider state has an unknown affinity provider")
    if not isinstance(cooldowns, dict):
        raise StateError("provider state cooldowns must be an object")
    decoded: dict[Provider, int] = {}
    for name, until in cooldowns.items():
        if name not in Provider._value2member_map_ or type(until) is not int:
            raise StateError("provider state has an invalid cooldown entry")
        decoded[Provider(name)] = until
    return _State(None if affinity is None else Provider(affinity), decoded)


class ProviderPool:
    def __init__(
        self,
        settings: Settings,
        *,
        environ: Mapping[str, str] | None = None,
        directory: Path | None = None,
        searchers: Mapping[Provider, Callable[[str, str | None, Settings], list[Hit]]]
        | None = None,
        rng: random.Random | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._settings = settings
        self._environ = os.environ if environ is None else environ
        self._directory = state_directory(environ) if directory is None else directory
        self._searchers = SEARCHERS if searchers is None else searchers
        self._rng = random.Random() if rng is None else rng
        self._clock = clock

    @contextmanager
    def _state(self) -> Iterator[_State]:
        self._directory.mkdir(parents=True, exist_ok=True)
        with open(self._directory / LOCK_FILENAME, "a+b") as lock:
            if sys.platform == "win32":
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                path = self._directory / STATE_FILENAME
                try:
                    state = _decode_state(path.read_bytes())
                except FileNotFoundError:
                    state = _State(None, {})
                now_ms = int(self._clock() * 1000)
                state.cooldowns = {
                    p: until for p, until in state.cooldowns.items() if until > now_ms
                }
                yield state
                payload = {
                    "version": STATE_VERSION,
                    "affinity": None
                    if state.affinity is None
                    else state.affinity.value,
                    "cooldowns": {
                        p.value: until for p, until in sorted(state.cooldowns.items())
                    },
                }
                handle, temporary = tempfile.mkstemp(
                    dir=self._directory, prefix=".websearch-"
                )
                try:
                    with os.fdopen(handle, "w", encoding="utf-8") as file:
                        json.dump(payload, file)
                    os.replace(temporary, path)
                except BaseException:
                    Path(temporary).unlink(missing_ok=True)
                    raise
            finally:
                if sys.platform == "win32":
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(lock, fcntl.LOCK_UN)

    def _pick(self, tried: set[Provider]) -> Provider | None:
        with self._state() as state:
            available = [
                p for p in Provider if p not in tried and p not in state.cooldowns
            ]
            if not available:
                return None
            if state.affinity in available:
                return state.affinity
            return self._rng.choice(available)

    def _cool(self, provider: Provider, seconds: float) -> None:
        with self._state() as state:
            state.cooldowns[provider] = int((self._clock() + seconds) * 1000)

    def _settle(self, provider: Provider) -> None:
        with self._state() as state:
            state.affinity = provider

    def _key(self, provider: Provider) -> str | None:
        value = self._environ.get(KEY_VARIABLES[provider], "").strip()
        return value or None

    def search(self, query: str) -> tuple[Provider, list[Hit]]:
        tried: set[Provider] = set()
        last_error: Exception | None = None
        while (provider := self._pick(tried)) is not None:
            tried.add(provider)
            try:
                hits = self._searchers[provider](
                    query, self._key(provider), self._settings
                )
            except net.HttpError as error:
                if error.status == 429:
                    seconds = retry_after_seconds(
                        error.headers,
                        self._clock(),
                        self._settings.rate_limit_cooldown_seconds,
                    )
                elif error.status in (402, 432):
                    seconds = self._settings.quota_cooldown_seconds
                else:
                    raise
                self._cool(provider, seconds)
                last_error = error
                continue
            except McpToolError as error:
                self._cool(provider, self._settings.quota_cooldown_seconds)
                last_error = error
                continue
            self._settle(provider)
            return provider, hits
        if last_error is not None:
            raise SearchUnavailableError(
                f"every web-search provider failed; last error: {last_error}"
            )
        with self._state() as state:
            until = min(state.cooldowns.values(), default=0)
        seconds = max(0, until - int(self._clock() * 1000)) // 1000
        raise SearchUnavailableError(
            f"every web-search provider is cooling down; next one is available in {seconds} s"
        )
