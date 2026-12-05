from __future__ import annotations

import math

from .settings import Settings


def star_score(stars: int) -> float:
    return min(100.0, 20.0 * math.log10(max(0, stars) + 1))


def final_score(
    intent_fit: int,
    stars: int | None,
    proprietary: bool,
    payment_required: bool,
    settings: Settings,
) -> float:
    fit = float(min(100, max(0, intent_fit)))
    if stars is None:
        score = fit
    else:
        score = (
            settings.relevance_weight * fit
            + settings.popularity_weight * star_score(stars)
        )
    if proprietary:
        score *= settings.proprietary_multiplier
    if payment_required:
        score *= settings.paid_multiplier
    return round(score, 1)
