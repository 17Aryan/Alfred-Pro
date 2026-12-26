"""Tests for lexical and vector similarity."""

import pytest

from alfred_pro.datasets.similarity import (
    normalize_text,
    tokenize,
    jaccard_similarity,
    character_similarity,
    lexical_similarity,
    cosine_similarity,
)


@pytest.mark.parametrize(
    "original,expected",
    [
        ("  HELLO   WORLD ", "hello world"),
        ("Hello\nWorld", "hello world"),
        ("ＡＢＣ", "abc"),
        ("HTTP 404", "http 404"),
    ],
)
def test_normalization(original, expected):

    assert normalize_text(original) == expected


def test_meaningful_symbols_preserved():

    assert normalize_text("2 + 2") != (
        normalize_text("2 - 2")
    )


def test_tokenization():

    assert tokenize("Hello hello WORLD") == {
        "hello", "world"
    }


def test_jaccard_identical_inputs():

    assert jaccard_similarity(
        "Hello World",
        "hello world",
    ) == 1.0


def test_jaccard_unrelated_inputs():

    assert jaccard_similarity(
        "apple",
        "train",
    ) == 0.0


def test_jaccard_partial_overlap():

    assert jaccard_similarity(
        "red blue",
        "blue green",
    ) == pytest.approx(1 / 3)


def test_empty_input_similarity():

    assert lexical_similarity("", "") == 0.0


def test_character_similarity_identical():

    assert character_similarity(
        "HTTP 404",
        "http 404",
    ) == 1.0


def test_character_similarity_is_symmetric():

    first = character_similarity(
        "abcd", "bcda"
    )

    second = character_similarity(
        "bcda", "abcd"
    )

    assert first == second


def test_lexical_similarity_range():

    score = lexical_similarity(
        "HTTP status 404",
        "HTTP status 500",
    )

    assert 0 <= score <= 1


@pytest.mark.parametrize(
    "first,second,expected",
    [
        ([1, 0], [1, 0], 1.0),
        ([1, 0], [0, 1], 0.0),
        ([1, 0], [-1, 0], -1.0),
        ([1, 2], [2, 4], 1.0),
    ],
)
def test_cosine_similarity(
    first, second, expected
):

    assert cosine_similarity(
        first, second
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "first,second",
    [
        ([], []),
        ([1, 2], [1]),
        ([0, 0], [1, 2]),
        ([float("nan"), 1], [1, 2]),
        ([float("inf"), 1], [1, 2]),
    ],
)
def test_invalid_vectors_rejected(first, second):

    with pytest.raises(ValueError):

        cosine_similarity(first, second)
