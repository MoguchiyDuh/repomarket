from __future__ import annotations

from collections.abc import Iterable

from .discover import Entry, Report


def _join(items: Iterable[str]) -> str:
    return "; ".join(item.strip().rstrip(".") for item in items)


def _entry(rank: int, entry: Entry) -> list[str]:
    indent = " " * 4
    source = "OPEN SOURCE" if entry.open_source else "PROPRIETARY"
    cost = "PAID REQUIRED" if entry.payment_required else entry.cost
    lines = [
        f"{rank:>2}. {entry.name}  [{entry.score:.1f}]",
        f"{indent}{source} · {cost} · {entry.product_form} · License: {entry.license}",
        f"{indent}Fit: {entry.fit}",
        f"{indent}Tradeoff: {entry.tradeoff}",
    ]
    if entry.note:
        lines.append(f"{indent}Note: {entry.note}")
    lines.append(f"{indent}Platforms: {', '.join(entry.platforms) or 'unknown'}")
    lines.append(
        f"{indent}Install: {entry.install} · Configure: {entry.configure} · Learn: {entry.learn}"
    )
    lines.append(
        f"{indent}Maintenance: {entry.health} · Latest release: {entry.latest_release or 'N/A'}"
        f" · Popularity: {entry.popularity}"
    )
    if entry.caveats:
        lines.append(f"{indent}Caveats: {_join(entry.caveats)}")
    lines.append(f"{indent}Home: {entry.primary_url}")
    if entry.source_url:
        lines.append(f"{indent}Source: {entry.source_url}")
    if entry.setup_url:
        lines.append(f"{indent}Setup: {entry.setup_url}")
    return lines


def render(report: Report) -> str:
    lines: list[str] = []
    if report.assumptions:
        lines.append(f"Assumptions: {_join(report.assumptions)}")
        lines.append("")
    if not report.entries:
        lines.append("No strong matches found.")
    for rank, entry in enumerate(report.entries, 1):
        if rank > 1:
            lines.append("")
        lines.extend(_entry(rank, entry))
    return "\n".join(lines)
