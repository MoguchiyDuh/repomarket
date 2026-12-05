from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from . import __version__
from .discover import Discovery, DiscoveryError
from .llm import ModelError
from .render import render
from .settings import Settings, SettingsError
from .websearch import SearchError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="repomarket",
        description="Discover and compare software projects from a plain-language need.",
    )
    parser.add_argument(
        "query",
        metavar="QUERY",
        help="plain-language description of the software you need",
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true", help="hide progress messages"
    )
    parser.add_argument(
        "--include-inactive",
        action="store_true",
        help="allow archived projects and projects without recent pushes",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    query: str = args.query.strip()
    if not query:
        parser.error("query must not be empty")

    def progress(message: str) -> None:
        if not args.quiet:
            print(f"· {message}", file=sys.stderr, flush=True)

    try:
        report = Discovery(
            Settings.from_env(),
            progress=progress,
            include_inactive=args.include_inactive,
        ).run(query)
    except (SettingsError, DiscoveryError, ModelError, SearchError) as error:
        print(f"repomarket: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    print(render(report))
    return 0
