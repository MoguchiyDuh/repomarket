from __future__ import annotations

import re
import string
import threading
import urllib.request
from collections.abc import Callable, Mapping
from html.parser import HTMLParser
from typing import Any
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

from . import __version__, net
from .settings import MAX_FETCH_TIMEOUT_SECONDS, Settings

FORMATS = ("markdown", "text", "html")
BROWSER_USER_AGENT = f"Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko); compatible; RepoMarket/{__version__}"
CHALLENGE_USER_AGENT = "repomarket"
MAX_REDIRECTS = 10
_ACCEPT = {
    "markdown": "text/markdown;q=1.0, text/x-markdown;q=0.9, text/plain;q=0.8, text/html;q=0.7, */*;q=0.1",
    "text": "text/plain;q=1.0, text/markdown;q=0.9, text/html;q=0.8, */*;q=0.1",
    "html": "text/html;q=1.0, application/xhtml+xml;q=0.9, text/plain;q=0.8, text/markdown;q=0.7, */*;q=0.1",
}
_TEXTUAL = frozenset(
    {
        "application/json",
        "application/xml",
        "application/javascript",
        "application/x-javascript",
    }
)
_IMAGE_EXCEPTIONS = frozenset({"image/svg+xml", "image/vnd.fastbidsheet"})


class FetchError(Exception):
    pass


_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


def _validate_url(url: str) -> None:
    try:
        parts = urlsplit(url)
        valid = parts.scheme in ("http", "https") and bool(parts.hostname)
        credentials = parts.username is not None or parts.password is not None
        port = parts.port
    except ValueError:
        raise FetchError(f"invalid URL: {url}") from None
    if port == 0:
        raise FetchError(f"invalid URL: {url}")
    if not valid:
        raise FetchError(f"URL must be http or https: {url}")
    if credentials:
        raise FetchError("URL must not contain credentials")


def _check_content(headers: Mapping[str, str]) -> None:
    mime = headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if mime.startswith("image/") and mime not in _IMAGE_EXCEPTIONS:
        raise FetchError(f"Unsupported fetched image content type: {mime}")
    if mime and not (
        mime.startswith("text/") or mime in _TEXTUAL or mime.endswith(("+json", "+xml"))
    ):
        raise FetchError(f"Unsupported fetched file content type: {mime}")


class _Redirects(urllib.request.HTTPRedirectHandler):
    max_redirections = MAX_REDIRECTS

    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> Any:
        _validate_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)

    def http_error_302(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any
    ) -> Any:
        location = headers.get("location") or headers.get("uri")
        if location:
            try:
                target = urljoin(req.full_url, location)
            except ValueError:
                raise FetchError(f"invalid redirect URL: {location}") from None
            _validate_url(target)
        return super().http_error_302(req, fp, code, msg, headers)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def _ascii_url(url: str) -> str:
    parts = urlsplit(url)._replace(fragment="")
    netloc = parts.netloc
    if not netloc.isascii():
        try:
            host = (parts.hostname or "").encode("idna").decode("ascii")
        except UnicodeError:
            raise FetchError(f"invalid host name: {parts.hostname}") from None
        netloc = host if parts.port is None else f"{host}:{parts.port}"
    try:
        path = quote(parts.path, safe=string.punctuation)
        query = quote(parts.query, safe=string.punctuation)
    except ValueError:
        raise FetchError(f"invalid URL: {url}") from None
    return urlunsplit(parts._replace(netloc=netloc, path=path, query=query))


def _within(seconds: float, work: Callable[[], net.Response]) -> net.Response:
    outcome: list[net.Response | net.NetError | FetchError] = []

    def run() -> None:
        try:
            outcome.append(work())
        except (net.NetError, FetchError) as error:
            outcome.append(error)
        except ValueError as error:
            outcome.append(FetchError(f"invalid request: {error}"))

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(seconds)
    if not outcome:
        if worker.is_alive():
            raise FetchError(f"timed out after {seconds:g}s")
        raise FetchError("fetch failed unexpectedly")
    result = outcome[0]
    if isinstance(result, (net.NetError, FetchError)):
        raise result
    return result


def fetch(
    url: str, settings: Settings, format: str = "markdown", timeout: float | None = None
) -> str:
    if format not in FORMATS:
        raise FetchError(f"format must be one of {', '.join(FORMATS)}")
    seconds = settings.fetch_timeout_seconds if timeout is None else timeout
    if not 0 < seconds <= MAX_FETCH_TIMEOUT_SECONDS:
        raise FetchError(
            f"timeout must be between 0 and {MAX_FETCH_TIMEOUT_SECONDS:g} seconds"
        )
    _validate_url(url.strip())
    target = _ascii_url(url.strip())
    opener = urllib.request.build_opener(_Redirects)

    def attempt(user_agent: str) -> net.Response:
        return net.request(
            "GET",
            target,
            headers={
                "User-Agent": user_agent,
                "Accept": _ACCEPT[format],
                "Accept-Language": "en-US,en;q=0.9",
            },
            timeout=seconds,
            max_bytes=settings.fetch_max_bytes,
            check=_check_content,
            opener=opener,
        )

    def retrieve() -> net.Response:
        try:
            try:
                return attempt(BROWSER_USER_AGENT)
            except net.HttpError as error:
                if (
                    error.status != 403
                    or error.headers.get("cf-mitigated") != "challenge"
                ):
                    raise
                return attempt(CHALLENGE_USER_AGENT)
        except net.HttpError as error:
            if error.status in _REDIRECT_STATUSES:
                raise FetchError(
                    f"too many redirects (limit {MAX_REDIRECTS})"
                ) from None
            raise

    response = _within(seconds, retrieve)
    content = response.text()
    if "text/html" not in response.headers.get("content-type", "") or format == "html":
        return content
    return html_to_markdown(content, response.url, markdown=format == "markdown")


_SKIP = frozenset(
    {
        "head",
        "script",
        "style",
        "noscript",
        "template",
        "svg",
        "iframe",
        "object",
        "embed",
        "canvas",
        "select",
    }
)
_VOID = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "source",
        "track",
        "wbr",
    }
)
_BLOCK = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "dd",
        "details",
        "div",
        "dl",
        "dt",
        "fieldset",
        "figcaption",
        "figure",
        "footer",
        "form",
        "header",
        "main",
        "nav",
        "p",
        "section",
        "summary",
        "table",
        "thead",
        "tbody",
        "tfoot",
    }
)
_HEADINGS = {f"h{level}": level for level in range(1, 7)}


class _Converter(HTMLParser):
    def __init__(self, base_url: str, markdown: bool) -> None:
        super().__init__(convert_charrefs=True)
        self._base = base_url
        self._markdown = markdown
        self._out: list[str] = []
        self._skip_tag: str | None = None
        self._skip_depth = 0
        self._pre = 0
        self._lists: list[int | None] = []
        self._links: list[str | None] = []
        self._cells = 0

    def _emit(self, text: str) -> None:
        self._out.append(text)

    def _block(self) -> None:
        self._emit("\n\n")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._skip_tag == "head" and tag == "body":
            self._skip_tag = None
        if self._skip_tag is not None:
            if tag == self._skip_tag:
                self._skip_depth += 1
            return
        attributes = dict(attrs)
        hidden = "hidden" in attributes or attributes.get("aria-hidden") == "true"
        if tag in _SKIP or (hidden and tag not in _VOID):
            self._skip_tag = tag
            self._skip_depth = 1
            return
        if tag in _HEADINGS:
            self._block()
            if self._markdown:
                self._emit("#" * _HEADINGS[tag] + " ")
        elif tag == "br":
            self._emit("\n")
        elif tag == "hr":
            self._block()
            self._emit("---" if self._markdown else "")
            self._block()
        elif tag == "pre":
            self._block()
            self._pre += 1
            if self._markdown:
                self._emit("```\n")
        elif tag == "code" and self._pre == 0 and self._markdown:
            self._emit("`")
        elif tag in ("ul", "ol"):
            if not self._lists:
                self._block()
            self._lists.append(0 if tag == "ol" else None)
        elif tag == "li":
            indent = "  " * max(0, len(self._lists) - 1)
            marker = "- "
            if self._lists and self._lists[-1] is not None:
                self._lists[-1] = (self._lists[-1] or 0) + 1
                marker = f"{self._lists[-1]}. "
            self._emit(f"\n{indent}{marker}")
        elif tag == "tr":
            self._cells = 0
            self._emit("\n")
        elif tag in ("td", "th"):
            self._emit(" | " if self._cells else "")
            self._cells += 1
        elif tag == "a":
            href = attributes.get("href") or ""
            target = None
            if (
                self._markdown
                and href
                and not href.startswith(("#", "javascript:", "mailto:"))
            ):
                try:
                    target = urljoin(self._base, href)
                except ValueError:
                    target = None
                if target is not None:
                    self._emit("[")
            self._links.append(target)
        elif tag in _BLOCK:
            self._block()

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in _VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if self._skip_tag is not None:
            if tag == self._skip_tag:
                self._skip_depth -= 1
                if self._skip_depth == 0:
                    self._skip_tag = None
            return
        if tag in _HEADINGS:
            self._block()
        elif tag == "pre" and self._pre:
            self._pre -= 1
            if self._markdown:
                self._emit("\n```")
            self._block()
        elif tag == "code" and self._pre == 0 and self._markdown:
            self._emit("`")
        elif tag in ("ul", "ol") and self._lists:
            self._lists.pop()
            if not self._lists:
                self._block()
        elif tag == "a" and self._links:
            target = self._links.pop()
            if target is not None:
                self._emit(f"]({target})")
        elif tag in _BLOCK:
            self._block()

    def handle_data(self, data: str) -> None:
        if self._skip_tag is not None:
            return
        if self._pre:
            self._emit(data)
        else:
            self._emit(re.sub(r"\s+", " ", data))

    def result(self) -> str:
        text = "".join(self._out)
        lines = [line.rstrip() for line in text.split("\n")]
        text = "\n".join(line if line.strip() else "" for line in lines)
        text = re.sub(r"\[\s*\]\([^)]*\)", "", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return "\n".join(
            line[1:] if line.startswith(" ") and not line.startswith("  ") else line
            for line in text.strip().split("\n")
        )


def html_to_markdown(html: str, base_url: str = "", markdown: bool = True) -> str:
    converter = _Converter(base_url, markdown)
    converter.feed(html)
    converter.close()
    return converter.result()
