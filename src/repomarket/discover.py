from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from . import net, webfetch
from .github import (
    REPOSITORY_PATTERN,
    GitHub,
    GitHubError,
    Release,
    Repository,
    normalize_repository,
    resolve_token,
)
from .llm import KEY_VARIABLE, Model
from .scoring import final_score
from .settings import Settings
from .websearch import ProviderError, ProviderPool

PRODUCT_FORMS = (
    "GUI app",
    "TUI",
    "CLI",
    "library",
    "framework",
    "service",
    "web app",
    "plugin",
)
COSTS = ("FREE", "FREEMIUM", "PAID")
_SNIPPET_CHARS = 600
_TAG_LABEL = re.compile(r"^([A-Za-z][\w.-]*?)[-_/@]v?\d")
_PLAIN_LABELS = frozenset({"release", "rel", "version", "ver", "stable"})
_WORKERS = 8


class DiscoveryError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class Entry:
    name: str
    score: float
    open_source: bool
    license: str
    cost: str
    payment_required: bool
    product_form: str
    fit: str
    tradeoff: str
    note: str | None
    platforms: tuple[str, ...]
    health: str
    latest_release: str | None
    popularity: str
    caveats: tuple[str, ...]
    primary_url: str
    source_url: str | None


@dataclass(frozen=True, slots=True)
class Report:
    assumptions: tuple[str, ...]
    entries: tuple[Entry, ...]


def _nullable(schema: dict[str, Any]) -> dict[str, Any]:
    return {**schema, "type": [schema["type"], "null"]}


_STRING = {"type": "string", "minLength": 1}
_STRINGS = {"type": "array", "items": _STRING}
_URL = {**_STRING, "pattern": r"^https?://\S+$"}


def _result_schema(settings: Settings) -> dict[str, Any]:
    entry = {
        "type": "object",
        "properties": {
            "name": _STRING,
            "product_form": {"type": "string", "enum": list(PRODUCT_FORMS)},
            "github_repo": _nullable({**_STRING, "pattern": REPOSITORY_PATTERN}),
            "source_public": {"type": "boolean"},
            "license_note": _nullable(_STRING),
            "cost": {"type": "string", "enum": list(COSTS)},
            "payment_required": {"type": "boolean"},
            "platforms": _STRINGS,
            "latest_release": _nullable(_STRING),
            "popularity": _nullable(_STRING),
            "caveats": {**_STRINGS, "maxItems": 2},
            "intent_fit": {"type": "integer", "minimum": 0, "maximum": 100},
            "fit": _STRING,
            "tradeoff": _STRING,
            "note": _nullable(_STRING),
            "primary_url": _URL,
            "source_url": _nullable(_URL),
        },
        "additionalProperties": False,
    }
    entry["required"] = list(entry["properties"])
    return {
        "type": "object",
        "properties": {
            "assumptions": {**_STRINGS, "maxItems": 3},
            "results": {
                "type": "array",
                "items": entry,
                "maxItems": settings.max_results,
            },
        },
        "required": ["assumptions", "results"],
        "additionalProperties": False,
    }


def _tool(
    name: str, description: str, properties: dict[str, Any], required: list[str]
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def _tools(settings: Settings) -> list[dict[str, Any]]:
    submit = _result_schema(settings)
    return [
        _tool(
            "web_search",
            "Search the web. Returns titles, URLs, and excerpts.",
            {"query": _STRING},
            ["query"],
        ),
        _tool(
            "github_search",
            "Search GitHub repositories with GitHub search syntax (qualifiers such as stars:>100, topic:, language:, pushed:>2025-01-01). Returns stars, language, license, last push, and description.",
            {"query": _STRING},
            ["query"],
        ),
        _tool(
            "web_fetch",
            "Fetch a page such as an official site or install guide.",
            {
                "url": _STRING,
                "format": {"type": "string", "enum": list(webfetch.FORMATS)},
            },
            ["url"],
        ),
        _tool(
            "github_readme",
            "Read a GitHub repository README.",
            {"repo": {"type": "string", "description": "owner/name"}},
            ["repo"],
        ),
        {
            "type": "function",
            "function": {
                "name": "submit_results",
                "description": "Submit the final shortlist. Call once, after research.",
                "parameters": submit,
            },
        },
    ]


def _system_prompt(
    settings: Settings, github_budget: int, include_inactive: bool
) -> str:
    inactive = (
        "- Archived projects and projects without a push in the last "
        f"{settings.stale_days} days are allowed."
        if include_inactive
        else "- Never submit archived projects or projects without a push in the last "
        f"{settings.stale_days} days; RepoMarket rejects them."
    )
    return f"""You are RepoMarket's discovery engine. Find software that matches the user's need and submit a shortlist.

Process:
1. Interpret the need. If it is ambiguous, choose reasonable interpretations, state them as assumptions (at most 3, each under 12 words), and aim for a diverse shortlist. Never ask the user questions.
2. Search with web_search (1-{settings.max_web_queries} calls) and github_search (1-{github_budget} calls). Use conceptual queries: good matches need not contain the user's words. Independent calls may run in parallel in one turn.
3. Check promising candidates with web_fetch and github_readme ({settings.max_fetches} calls total). Confirm facts that decide an entry (platforms, pricing, license) from tool output instead of memory.
4. Call submit_results once with at most {settings.max_results} entries.

Selection:
- Any software qualifies: apps, TUIs, CLIs, libraries, frameworks, services, plugins. Strongly prefer free and open-source software; include closed-source or paid products only when strongly relevant.
- One entry per ecosystem: Neovim is one entry; its distributions or plugins belong in that entry's note.
- Include only strong, evidence-backed matches. Fewer entries beat padding. Order does not matter; RepoMarket ranks them.
{inactive}
- intent_fit (0-100): core task fulfillment dominates, then explicit user constraints, then workflow and product-form suitability; weak or unsupported evidence lowers it. Ignore popularity, source availability, and price: those are applied separately.

Fields:
- fit: one sentence under 20 words on why it matches. tradeoff: one sentence under 20 words on its main downside. note: one optional sentence under 20 words (ecosystem plugins or distributions), else null.
- platforms: officially supported operating systems only (Linux, macOS, Windows, Android, iOS, Web). Community ports, WSL, browser-only access, and limitations go in caveats.
- caveats: at most 2, each under 10 words, only material runtime, account, internet, hardware, ecosystem, or platform restrictions not already said in tradeoff; usually empty.
- cost: FREE, FREEMIUM (free for the requested use with optional paid tiers), PAID. payment_required: true only when the requested use needs payment.
- github_repo: owner/name of the official source repository on GitHub, else null. source_public: true when the source code is publicly viewable anywhere.
- license_note: short license name such as "MIT", "GPL-3.0 + Apache-2.0", or "Proprietary"; null if unknown. latest_release: version and date from evidence, else null. popularity: a verified non-GitHub metric such as "1.2M weekly npm downloads", else null.
- primary_url: official homepage. source_url: public source repository, else null."""


def _check(value: Any, schema: Mapping[str, Any], path: str) -> str | None:
    kinds = schema["type"]
    allowed: list[str] = kinds if isinstance(kinds, list) else [kinds]
    matches = {
        "string": isinstance(value, str),
        "boolean": isinstance(value, bool),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "array": isinstance(value, list),
        "object": isinstance(value, dict),
        "null": value is None,
    }
    if not any(matches.get(kind, False) for kind in allowed):
        return f"{path} must be {' or '.join(allowed)}"
    if "enum" in schema and value not in schema["enum"]:
        return f"{path} must be one of {', '.join(schema['enum'])}"
    if isinstance(value, str):
        if len(value.strip()) < schema.get("minLength", 0):
            return f"{path} must not be empty"
        if "pattern" in schema and not re.match(schema["pattern"], value):
            return f"{path} must match {schema['pattern']}"
    if (
        isinstance(value, int)
        and not isinstance(value, bool)
        and not schema.get("minimum", value) <= value <= schema.get("maximum", value)
    ):
        return f"{path} must be between {schema['minimum']} and {schema['maximum']}"
    if isinstance(value, list):
        if len(value) > schema.get("maxItems", len(value)):
            return f"{path} must have at most {schema['maxItems']} items"
        for index, item in enumerate(value):
            if error := _check(item, schema["items"], f"{path}[{index}]"):
                return error
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                return f"{path}.{key} is required"
        for key, item in value.items():
            if key not in properties:
                return f"{path}.{key} is not allowed"
            if error := _check(item, properties[key], f"{path}.{key}"):
                return error
    return None


def _duplicates(results: list[dict[str, Any]]) -> str | None:
    seen: dict[tuple[str, str], int] = {}
    for index, item in enumerate(results):
        keys = [("name", item["name"].strip().casefold())]
        if item["github_repo"] is not None:
            keys.append(("github_repo", item["github_repo"].lower()))
        for key in keys:
            if key in seen:
                return f"results[{index}] repeats the {key[0]} of results[{seen[key]}]; merge them into one entry"
            seen[key] = index
    return None


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else f"{text[:limit]}\n[truncated]"


def _date(value: datetime | None) -> str:
    return value.date().isoformat() if value is not None else "unknown"


def _format_hits(hits: list[Any]) -> str:
    if not hits:
        return "No results."
    lines = []
    for index, hit in enumerate(hits, 1):
        snippet = " ".join(hit.snippet.split())[:_SNIPPET_CHARS]
        lines.append(
            f"{index}. {hit.title or '(untitled)'}\n   {hit.url}\n   {snippet}"
        )
    return "\n".join(lines)


def _format_repositories(repositories: list[Repository]) -> str:
    if not repositories:
        return "No repositories."
    lines = []
    for repo in repositories:
        flags = " [archived]" if repo.archived else ""
        lines.append(
            f"{repo.full_name} | {repo.stars:,} stars | {repo.language or 'n/a'} | "
            f"{repo.license or 'no license'} | pushed {_date(repo.pushed_at)}{flags}\n"
            f"  {repo.description or '(no description)'}"
            + (f"\n  homepage: {repo.homepage}" if repo.homepage else "")
            + (f"\n  topics: {', '.join(repo.topics)}" if repo.topics else "")
        )
    return "\n".join(lines)


def _normal(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _foreign_tag(tag: str, repository: str, product: str) -> bool:
    match = _TAG_LABEL.match(tag)
    if match is None:
        return False
    label = _normal(match.group(1))
    if label in _PLAIN_LABELS:
        return False
    return label not in {_normal(repository.split("/")[-1]), _normal(product)}


def _compact(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}k"
    return str(count)


class Discovery:
    def __init__(
        self,
        settings: Settings,
        *,
        environ: Mapping[str, str] | None = None,
        progress: Callable[[str], None] | None = None,
        model: Model | None = None,
        pool: ProviderPool | None = None,
        github: GitHub | None = None,
        include_inactive: bool = False,
    ) -> None:
        env = os.environ if environ is None else environ
        if model is None:
            key = env.get(KEY_VARIABLE, "").strip()
            if not key:
                raise DiscoveryError(f"{KEY_VARIABLE} is not set")
            model = Model(settings, key)
        token = resolve_token(env) if github is None else None
        self._settings = settings
        self._model = model
        self._pool = ProviderPool(settings, environ=env) if pool is None else pool
        self._github = GitHub(settings, token) if github is None else github
        self._progress = progress or (lambda _: None)
        self._include_inactive = include_inactive
        self._github_budget = (
            settings.max_github_queries
            if self._github.authenticated
            else min(settings.max_github_queries, settings.max_github_queries_anonymous)
        )
        self._used = {"web_search": 0, "github_search": 0, "fetch": 0}
        self._succeeded = {"web_search": 0, "github_search": 0}
        self._seen: dict[str, Repository] = {}

    def _reserve(self, name: str) -> str | None:
        limits = {
            "web_search": ("web_search", self._settings.max_web_queries),
            "github_search": ("github_search", self._github_budget),
            "web_fetch": ("fetch", self._settings.max_fetches),
            "github_readme": ("fetch", self._settings.max_fetches),
        }
        if name not in limits:
            return None
        counter, limit = limits[name]
        if self._used[counter] >= limit:
            return f"error: {name} budget exhausted ({limit} calls)"
        self._used[counter] += 1
        return None

    def _run_tool(self, name: str, arguments: dict[str, Any]) -> str:
        limit = self._settings.tool_output_max_chars
        try:
            if name == "web_search":
                query = str(arguments.get("query", "")).strip()
                provider, hits = self._pool.search(query)
                self._progress(f"web search ({provider}): {query}")
                self._succeeded["web_search"] += 1
                return _clip(_format_hits(hits), limit)
            if name == "github_search":
                query = str(arguments.get("query", "")).strip()
                self._progress(f"github search: {query}")
                repositories = self._github.search(query)
                for repo in repositories:
                    self._seen[repo.full_name.lower()] = repo
                self._succeeded["github_search"] += 1
                return _clip(_format_repositories(repositories), limit)
            if name == "web_fetch":
                url = str(arguments.get("url", ""))
                self._progress(f"fetch: {url}")
                text = webfetch.fetch(
                    url, self._settings, str(arguments.get("format") or "markdown")
                )
                return _clip(text, limit)
            if name == "github_readme":
                repo = str(arguments.get("repo", ""))
                self._progress(f"readme: {repo}")
                return _clip(self._github.readme(repo), limit)
        except (net.NetError, ProviderError, GitHubError, webfetch.FetchError) as error:
            return f"error: {error}"
        return f"error: unknown tool {name}"

    def run(self, query: str) -> Report:
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": _system_prompt(
                    self._settings, self._github_budget, self._include_inactive
                ),
            },
            {"role": "user", "content": query},
        ]
        tools = _tools(self._settings)
        schema = _result_schema(self._settings)
        with ThreadPoolExecutor(max_workers=_WORKERS) as executor:
            for _ in range(self._settings.max_turns):
                message = self._model.complete(messages, tools)
                messages.append(message)
                calls = message.get("tool_calls") or []
                if not calls:
                    messages.append(
                        {
                            "role": "user",
                            "content": "Continue with a tool call; finish with submit_results.",
                        }
                    )
                    continue
                outputs: dict[str, str] = {}
                pending: dict[str, Any] = {}
                submissions: list[tuple[str, Any]] = []
                for call in calls:
                    function = call.get("function") or {}
                    name = function.get("name", "")
                    try:
                        arguments = json.loads(function.get("arguments") or "{}")
                    except ValueError:
                        outputs[call["id"]] = "error: arguments are not valid JSON"
                        continue
                    if name == "submit_results":
                        submissions.append((call["id"], arguments))
                    elif error := self._reserve(name):
                        outputs[call["id"]] = error
                    elif not isinstance(arguments, dict):
                        outputs[call["id"]] = "error: arguments must be an object"
                    else:
                        pending[call["id"]] = executor.submit(
                            self._run_tool, name, arguments
                        )
                for call_id, future in pending.items():
                    outputs[call_id] = future.result()
                for call_id, arguments in submissions:
                    error = _check(arguments, schema, "submit_results")
                    if error is None:
                        error = _duplicates(arguments["results"])
                    if error is None:
                        error = self._missing_research()
                    if error is None:
                        self._progress("verifying results")
                        verified = self._verify(arguments["results"], executor)
                        if not isinstance(verified, str):
                            return self._finish(arguments, verified)
                        error = verified
                    outputs[call_id] = f"error: {error}"
                for call in calls:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": outputs.get(call["id"], ""),
                        }
                    )
        raise DiscoveryError(
            f"model did not submit results within {self._settings.max_turns} turns"
        )

    def _missing_research(self) -> str | None:
        if self._succeeded["web_search"] == 0:
            if self._used["web_search"] >= self._settings.max_web_queries:
                raise DiscoveryError("web search failed for every attempt")
            return "run at least one successful web_search before submitting"
        if self._succeeded["github_search"] == 0:
            if self._used["github_search"] >= self._github_budget:
                raise DiscoveryError("GitHub search failed for every attempt")
            return "run at least one successful github_search before submitting"
        return None

    def _verify(
        self, results: list[dict[str, Any]], executor: ThreadPoolExecutor
    ) -> list[tuple[Repository | None, Release | None]] | str:
        names: list[str | None] = []
        problems: list[str] = []
        for index, item in enumerate(results):
            raw = item["github_repo"]
            if raw is None:
                names.append(None)
                continue
            try:
                names.append(normalize_repository(raw))
            except GitHubError:
                names.append(None)
                problems.append(
                    f"results[{index}].github_repo {raw!r} is not owner/name"
                )
        wanted = {name.lower(): name for name in names if name is not None}
        try:
            missing = [name for key, name in wanted.items() if key not in self._seen]
            self._seen.update(self._github.repositories(missing))
            fallback = [name for key, name in wanted.items() if key not in self._seen]
            for name, repo in zip(
                fallback, executor.map(self._github.repository, fallback), strict=True
            ):
                if repo is not None:
                    self._seen[name.lower()] = repo
            for index, name in enumerate(names):
                if name is not None and name.lower() not in self._seen:
                    problems.append(
                        f"results[{index}].github_repo {name!r} is not a public GitHub repository"
                    )
            if problems:
                return "; ".join(problems) + "; fix github_repo or set it to null"
            repositories = [
                None if name is None else self._seen[name.lower()] for name in names
            ]
            if not self._include_inactive:
                problems = self._inactive(repositories)
                if problems:
                    return "; ".join(problems) + "; replace or drop these entries"
            releases = list(
                executor.map(
                    lambda repo: (
                        None
                        if repo is None
                        else self._github.latest_release(repo.full_name)
                    ),
                    repositories,
                )
            )
        except (net.NetError, GitHubError) as error:
            hint = (
                ""
                if self._github.authenticated
                else "; set GITHUB_TOKEN or log in with gh"
            )
            raise DiscoveryError(f"GitHub verification failed: {error}{hint}") from None
        return list(zip(repositories, releases, strict=True))

    def _inactive(self, repositories: list[Repository | None]) -> list[str]:
        cutoff = datetime.now(UTC) - timedelta(days=self._settings.stale_days)
        problems = []
        for index, repo in enumerate(repositories):
            if repo is None:
                continue
            if repo.archived:
                problems.append(f"results[{index}] {repo.full_name} is archived")
            elif repo.pushed_at is not None and repo.pushed_at < cutoff:
                problems.append(
                    f"results[{index}] {repo.full_name} has no push since {_date(repo.pushed_at)}"
                )
        return problems

    def _finish(
        self,
        submission: dict[str, Any],
        verified: list[tuple[Repository | None, Release | None]],
    ) -> Report:
        results = submission["results"]
        now = datetime.now(UTC)
        entries = []
        for item, (repo, release) in zip(results, verified, strict=True):
            proprietary = repo is None and not item["source_public"]
            if repo is not None:
                license_text = (
                    item["license_note"] or repo.license
                    if repo.license == "Other"
                    else repo.license or "No license detected"
                )
                if repo.archived:
                    health = "archived"
                elif repo.pushed_at is None:
                    health = "unknown"
                else:
                    days = (now - repo.pushed_at).days
                    if days <= self._settings.active_days:
                        health = "active"
                    elif days <= self._settings.stale_days:
                        health = "slow"
                    else:
                        health = "inactive"
                if release is None:
                    latest = None
                elif _foreign_tag(release.tag, repo.full_name, item["name"]):
                    latest = item["latest_release"]
                else:
                    latest = f"{release.tag} ({_date(release.published_at)})"
                popularity = f"{_compact(repo.stars)} GitHub stars"
                source_url: str | None = repo.url
            else:
                license_text = item["license_note"] or (
                    "Proprietary" if proprietary else "Unknown"
                )
                health = "unknown"
                latest = item["latest_release"]
                popularity = item["popularity"] or "N/A"
                source_url = item["source_url"]
            entries.append(
                Entry(
                    name=item["name"],
                    score=final_score(
                        item["intent_fit"],
                        repo.stars if repo is not None else None,
                        proprietary,
                        item["payment_required"],
                        self._settings,
                    ),
                    open_source=not proprietary,
                    license=license_text,
                    cost=item["cost"],
                    payment_required=item["payment_required"],
                    product_form=item["product_form"],
                    fit=item["fit"],
                    tradeoff=item["tradeoff"],
                    note=item["note"],
                    platforms=tuple(item["platforms"]),
                    health=health,
                    latest_release=latest,
                    popularity=popularity,
                    caveats=tuple(item["caveats"]),
                    primary_url=item["primary_url"],
                    source_url=source_url,
                )
            )
        entries.sort(key=lambda entry: entry.score, reverse=True)
        return Report(
            tuple(submission["assumptions"]),
            tuple(entries[: self._settings.max_results]),
        )
