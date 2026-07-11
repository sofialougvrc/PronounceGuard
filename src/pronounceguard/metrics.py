"""Evaluation metrics for phoneme sequences."""

from __future__ import annotations


def tokenize_phones(phones: str | list[str] | tuple[str, ...]) -> list[str]:
    """Return whitespace-delimited phones as a clean token list."""
    if isinstance(phones, str):
        return [part for part in phones.strip().split() if part]
    return [str(part) for part in phones if str(part)]


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    """Levenshtein edit distance over phone tokens."""
    rows = len(reference) + 1
    cols = len(hypothesis) + 1
    dp = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        dp[i][0] = i
    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):
            substitution = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + substitution,
            )
    return dp[-1][-1]


def phoneme_error_rate(reference: str | list[str], hypothesis: str | list[str]) -> float:
    """Compute PER = edit_distance(reference, hypothesis) / len(reference)."""
    ref = tokenize_phones(reference)
    hyp = tokenize_phones(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
