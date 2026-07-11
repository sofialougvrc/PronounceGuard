"""CMUdict English-side baseline helpers."""

from __future__ import annotations

import re

from pronounceguard.data import load_cmudict_mini


def _load_external_cmudict() -> dict[str, str]:
    try:
        import cmudict
    except ImportError:
        return {}

    entries: dict[str, str] = {}
    for word, phones in cmudict.entries():
        key = re.sub(r"\(\d+\)$", "", word.upper())
        entries.setdefault(key, " ".join(phones).upper())
    return entries


class CMUDictBaseline:
    """Word-by-word CMUdict lookup with a documented mini fallback."""

    def __init__(self) -> None:
        self.entries = load_cmudict_mini()
        external = _load_external_cmudict()
        self.entries.update(external)
        self.using_external = bool(external)

    def predict_word(self, word: str) -> str | None:
        key = re.sub(r"[^A-Za-z']", "", word).upper()
        return self.entries.get(key)

    def predict(self, text: str) -> str:
        phones: list[str] = []
        for word in text.split():
            predicted = self.predict_word(word)
            if predicted:
                phones.extend(predicted.split())
            else:
                phones.append("<UNK>")
        return " ".join(phones)

    def coverage(self, texts: list[str]) -> float:
        words = [word for text in texts for word in text.split()]
        if not words:
            return 0.0
        covered = sum(1 for word in words if self.predict_word(word))
        return covered / len(words)
