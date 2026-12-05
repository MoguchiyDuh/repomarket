from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from urllib.parse import urlencode

from . import net
from .settings import Settings

API_URL = "https://api.github.com"
RAW_URL = "https://raw.githubusercontent.com"
README_NAMES = (
    "README.md",
    "readme.md",
    "Readme.md",
    "README.rst",
    "README",
    "README.markdown",
    "README.txt",
)
SEARCH_QUERY_MAX_CHARS = 256
GH_TIMEOUT_SECONDS = 5.0
API_VERSION = "2026-03-10"
REPOSITORY_PATTERN = r"^[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?/[A-Za-z0-9._-]+$"
_REPOSITORY = re.compile(REPOSITORY_PATTERN)
_MAX_API_BYTES = 4 * 1024 * 1024


class GitHubError(Exception):
    pass


def resolve_token(environ: Mapping[str, str]) -> str | None:
    token = environ.get("GITHUB_TOKEN", "").strip()
    if token:
        return token
    executable = shutil.which("gh", path=environ.get("PATH"))
    if executable is None:
        return None
    try:
        completed = subprocess.run(
            [executable, "auth", "token"],
            capture_output=True,
            text=True,
            timeout=GH_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    token = completed.stdout.strip()
    return token if completed.returncode == 0 and token else None


@dataclass(frozen=True, slots=True)
class Repository:
    full_name: str
    url: str
    description: str
    stars: int
    language: str | None
    license: str | None
    archived: bool
    pushed_at: datetime | None
    homepage: str | None
    topics: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Release:
    tag: str
    published_at: datetime | None


def normalize_repository(value: str) -> str:
    name = (
        value.strip()
        .removeprefix("https://github.com/")
        .removesuffix(".git")
        .strip("/")
    )
    if not _REPOSITORY.match(name):
        raise GitHubError(f"not a GitHub owner/name: {value}")
    return name


def _timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _repository(item: dict[str, Any]) -> Repository:
    license_info = item.get("license")
    license_name = None
    if isinstance(license_info, dict):
        spdx = license_info.get("spdx_id")
        license_name = spdx if spdx and spdx != "NOASSERTION" else "Other"
    topics = item.get("topics")
    return Repository(
        full_name=str(item.get("full_name", "")),
        url=str(item.get("html_url", "")),
        description=str(item.get("description") or ""),
        stars=int(item.get("stargazers_count") or 0),
        language=item.get("language"),
        license=license_name,
        archived=bool(item.get("archived")),
        pushed_at=_timestamp(item.get("pushed_at")),
        homepage=item.get("homepage") or None,
        topics=tuple(topic for topic in topics if isinstance(topic, str))
        if isinstance(topics, list)
        else (),
    )


class GitHub:
    def __init__(self, settings: Settings, token: str | None) -> None:
        self._settings = settings
        self._token = token

    @property
    def authenticated(self) -> bool:
        return self._token is not None

    def _get(
        self,
        path: str,
        accept: str = "application/vnd.github+json",
        max_bytes: int = _MAX_API_BYTES,
    ) -> net.Response:
        headers = {"Accept": accept, "X-GitHub-Api-Version": API_VERSION}
        if self._token is not None:
            headers["Authorization"] = f"Bearer {self._token}"
        return net.request(
            "GET",
            API_URL + path,
            headers=headers,
            timeout=self._settings.github_timeout_seconds,
            max_bytes=max_bytes,
        )

    def search(self, query: str) -> list[Repository]:
        parameters = urlencode(
            {"q": query, "per_page": self._settings.github_results_per_query}
        )
        payload = self._get(f"/search/repositories?{parameters}").json()
        items = payload.get("items") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            raise GitHubError("search response has no items")
        return [
            _repository(item)
            for item in items
            if isinstance(item, dict) and not item.get("private")
        ]

    def repository(self, name: str) -> Repository | None:
        try:
            payload = self._get(f"/repos/{normalize_repository(name)}").json()
        except net.HttpError as error:
            if error.status == 404:
                return None
            raise
        if not isinstance(payload, dict) or payload.get("private"):
            return None
        return _repository(payload)

    def latest_release(self, name: str) -> Release | None:
        try:
            payload = self._get(
                f"/repos/{normalize_repository(name)}/releases/latest"
            ).json()
        except net.HttpError as error:
            if error.status == 404:
                return None
            raise
        if not isinstance(payload, dict) or not isinstance(
            payload.get("tag_name"), str
        ):
            return None
        return Release(payload["tag_name"], _timestamp(payload.get("published_at")))

    def repositories(self, names: Iterable[str]) -> dict[str, Repository]:
        found: dict[str, Repository] = {}
        batch: list[str] = []

        def flush() -> None:
            if not batch:
                return
            parameters = urlencode({"q": " ".join(batch), "per_page": 100})
            try:
                payload = self._get(f"/search/repositories?{parameters}").json()
            except net.HttpError as error:
                if error.status != 422:
                    raise
                payload = {"items": []}
            items = payload.get("items") if isinstance(payload, dict) else None
            if not isinstance(items, list):
                raise GitHubError("search response has no items")
            for item in items:
                if isinstance(item, dict) and not item.get("private"):
                    repo = _repository(item)
                    found[repo.full_name.lower()] = repo
            batch.clear()

        for name in names:
            qualifier = f"repo:{normalize_repository(name)}"
            if len(" ".join([*batch, qualifier])) > SEARCH_QUERY_MAX_CHARS:
                flush()
            batch.append(qualifier)
        flush()
        return found

    def readme(self, name: str) -> str:
        repo = normalize_repository(name)
        for filename in README_NAMES:
            try:
                response = net.request(
                    "GET",
                    f"{RAW_URL}/{repo}/HEAD/{filename}",
                    timeout=self._settings.github_timeout_seconds,
                    max_bytes=self._settings.fetch_max_bytes,
                )
            except net.HttpError as error:
                if error.status == 404:
                    continue
                raise
            return response.text()
        raise GitHubError(f"no README found in {repo}")
