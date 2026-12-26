"""Deterministic lexical and vector similarity utilities."""

import math
import re
import unicodedata

from difflib import SequenceMatcher
from collections.abc import Sequence


def normalize_text(text: str) -> str:
    """Normalize text without removing meaningful symbols."""

    normalized = unicodedata.normalize(
        "NFKC", text
    ).casefold()

    return " ".join(normalized.split())


def tokenize(text: str) -> set[str]:
    """Extract normalized words and meaningful symbols."""

    return set(
        re.findall(
            r"\w+|[^\w\s]",
            normalize_text(text),
            flags=re.UNICODE,
        )
    )


def jaccard_similarity(
    first: str,
    second: str,
) -> float:
    """Calculate token intersection over union."""

    left = tokenize(first)
    right = tokenize(second)

    if not left or not right:
        return 0.0

    return len(left & right) / len(left | right)


def character_similarity(
    first: str,
    second: str,
) -> float:
    """Calculate symmetric character sequence similarity."""

    left = normalize_text(first)
    right = normalize_text(second)

    if not left or not right:
        return 0.0

    forward = SequenceMatcher(
        None, left, right, autojunk=False
    ).ratio()

    backward = SequenceMatcher(
        None, right, left, autojunk=False
    ).ratio()

    return (forward + backward) / 2


def lexical_similarity(
    first: str,
    second: str,
) -> float:
    """Combine token and character similarity."""

    return max(
        jaccard_similarity(first, second),
        character_similarity(first, second),
    )


def cosine_similarity(
    first: Sequence[float],
    second: Sequence[float],
) -> float:
    """Calculate cosine similarity between valid vectors."""

    if not first or not second:
        raise ValueError(
            "Embedding vectors cannot be empty"
        )

    if len(first) != len(second):
        raise ValueError(
            "Embedding dimensions do not match"
        )

    if not all(
        math.isfinite(value)
        for vector in (first, second)
        for value in vector
    ):
        raise ValueError(
            "Embedding contains non-finite values"
        )

    left_norm = math.hypot(*first)
    right_norm = math.hypot(*second)

    if left_norm == 0 or right_norm == 0:
        raise ValueError(
            "Zero-length embedding vector"
        )

    if not (
        math.isfinite(left_norm)
        and math.isfinite(right_norm)
    ):
        raise ValueError(
            "Invalid embedding vector magnitude"
        )

    score = math.fsum(
        (a / left_norm) * (b / right_norm)
        for a, b in zip(first, second)
    )

    return max(-1.0, min(1.0, score))
