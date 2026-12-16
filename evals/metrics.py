"""Scoring. Answers can be page ids or titles."""

import random
from collections.abc import Sequence
from statistics import mean

Key = int | str


def normalise(key: Key) -> Key:
    if isinstance(key, str):
        return " ".join(key.replace("_", " ").split()).casefold()
    return key


def reciprocal_rank(ranked: Sequence[Key | None], gold: Sequence[Key], k: int = 10) -> float:
    """1 / rank of the first right answer in the top k, or 0."""
    if not gold:
        raise ValueError("No right answer exists for this row, so it has no rank.")
    right = {normalise(key) for key in gold}
    for rank, key in enumerate(ranked[:k], start=1):
        if normalise(key) in right:
            return 1 / rank
    return 0.0


def hit_at_k(ranked: Sequence[Key | None], gold: Sequence[Key], k: int) -> bool:
    return reciprocal_rank(ranked, gold, k) > 0


def bootstrap_difference(
    ours: Sequence[float], theirs: Sequence[float], rounds: int = 10_000, seed: int = 2025
) -> tuple[float, float, float]:
    """Mean of ours - theirs on the same rows, with a 95% percentile interval."""
    differences = [a - b for a, b in zip(ours, theirs, strict=True)]
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(rounds))
    return mean(differences), means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]
