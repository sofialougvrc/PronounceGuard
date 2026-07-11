"""Small hybrid/rule G2P used for baselines, demos, and pre-checks."""

from __future__ import annotations

import re
import unicodedata

from pronounceguard.baselines import CMUDictBaseline
from pronounceguard.data import G2PRecord, load_manual_names, manual_lookup, normalize_key


VOWELS = {"A", "E", "I", "O", "U", "AE", "AA", "AO", "AH", "EH", "IH", "OW", "UW", "EY", "AY", "OY"}


def strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


class FilipinoRuleG2P:
    """Approximate Filipino grapheme-to-phone fallback with simple stress."""

    def __init__(self, stress: str = "penultimate") -> None:
        self.stress = stress

    def predict_word(self, word: str) -> list[str]:
        cleaned = re.sub(r"[^A-Za-zñÑ]", "", strip_accents(word)).lower()
        phones: list[str] = []
        i = 0
        while i < len(cleaned):
            two = cleaned[i : i + 2]
            if two == "ng":
                phones.append("NG")
                i += 2
            elif two == "ny":
                phones.append("NY")
                i += 2
            elif two == "ll":
                phones.extend(["L", "Y"])
                i += 2
            elif two == "qu":
                phones.append("K")
                i += 2
            elif two == "ch":
                phones.append("CH")
                i += 2
            elif two == "sh":
                phones.append("SH")
                i += 2
            else:
                ch = cleaned[i]
                phones.extend(self._map_char(ch, cleaned[i + 1 : i + 2]))
                i += 1
        return self._add_stress(phones)

    def _map_char(self, ch: str, next_ch: str) -> list[str]:
        table = {
            "a": ["A"],
            "b": ["B"],
            "d": ["D"],
            "e": ["E"],
            "f": ["F"],
            "g": ["G"],
            "h": ["H"],
            "i": ["I"],
            "j": ["H"],
            "k": ["K"],
            "l": ["L"],
            "m": ["M"],
            "n": ["N"],
            "ñ": ["NY"],
            "o": ["O"],
            "p": ["P"],
            "q": ["K"],
            "r": ["R"],
            "s": ["S"],
            "t": ["T"],
            "u": ["U"],
            "v": ["B"],
            "w": ["W"],
            "x": ["K", "S"],
            "y": ["Y"],
            "z": ["S"],
        }
        if ch == "c":
            return ["S"] if next_ch in {"e", "i", "y"} else ["K"]
        return table.get(ch, [])

    def _add_stress(self, phones: list[str]) -> list[str]:
        vowel_positions = [idx for idx, phone in enumerate(phones) if phone in {"A", "E", "I", "O", "U"}]
        if not vowel_positions:
            return phones
        if self.stress == "final":
            stressed_idx = vowel_positions[-1]
        else:
            stressed_idx = vowel_positions[-2] if len(vowel_positions) >= 2 else vowel_positions[-1]
        with_stress: list[str] = []
        for idx, phone in enumerate(phones):
            if phone in {"A", "E", "I", "O", "U"}:
                with_stress.append(f"{phone}{1 if idx == stressed_idx else 0}")
            else:
                with_stress.append(phone)
        return with_stress

    def predict(self, text: str) -> str:
        phones: list[str] = []
        for word in text.split():
            phones.extend(self.predict_word(word))
        return " ".join(phones)


class HybridG2PPredictor:
    """Dictionary-first Filipino/English hybrid predictor."""

    def __init__(self, records: list[G2PRecord] | None = None) -> None:
        self.records = records or load_manual_names()
        self.lookup = manual_lookup(self.records)
        self.cmu = CMUDictBaseline()
        self.filipino_penult = FilipinoRuleG2P(stress="penultimate")
        self.filipino_final = FilipinoRuleG2P(stress="final")

    def alternatives(self, text: str) -> list[str]:
        key = normalize_key(text)
        if key in self.lookup:
            return [record.phones for record in self.lookup[key]]
        return []

    def predict(self, text: str, mode: str = "hybrid") -> str:
        key = normalize_key(text)
        if mode == "memorized" and key in self.lookup:
            return self.lookup[key][0].phones
        if mode == "filipino_final":
            return self.filipino_final.predict(text)
        if mode == "filipino_penult":
            return self.filipino_penult.predict(text)
        if mode == "english":
            return self.cmu.predict(text)
        if key in self.lookup and mode == "hybrid":
            return self.lookup[key][0].phones

        phones: list[str] = []
        for word in text.split():
            cmu = self.cmu.predict_word(word)
            if cmu and mode in {"hybrid", "english_first"}:
                phones.extend(cmu.split())
            else:
                phones.extend(self.filipino_penult.predict_word(word))
        return " ".join(phones)
