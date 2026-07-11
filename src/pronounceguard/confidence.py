"""Ensemble and perturbation-based confidence estimates."""

from __future__ import annotations

from dataclasses import dataclass

from pronounceguard.metrics import mean, phoneme_error_rate, tokenize_phones
from pronounceguard.rules import HybridG2PPredictor, strip_accents


@dataclass(frozen=True)
class ConfidenceResult:
    text: str
    prediction: str
    confidence: float
    label: str
    disagreement: float
    samples: list[str]


def sequence_disagreement(samples: list[str]) -> float:
    """Average pairwise PER among sampled predictions."""
    cleaned = [sample for sample in samples if sample]
    if len(cleaned) <= 1:
        return 0.0
    distances: list[float] = []
    for i, left in enumerate(cleaned):
        for right in cleaned[i + 1 :]:
            left_tokens = tokenize_phones(left)
            right_tokens = tokenize_phones(right)
            if len(left_tokens) >= len(right_tokens):
                distances.append(phoneme_error_rate(left_tokens, right_tokens))
            else:
                distances.append(phoneme_error_rate(right_tokens, left_tokens))
    return min(1.0, mean(distances))


def confidence_from_samples(samples: list[str]) -> float:
    """Convert prediction disagreement into a calibrated-looking confidence."""
    if not samples:
        return 0.0
    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample] = counts.get(sample, 0) + 1
    consensus = max(counts.values()) / len(samples)
    disagreement = sequence_disagreement(samples)
    confidence = 0.65 * consensus + 0.35 * (1.0 - disagreement)
    return max(0.0, min(1.0, confidence))


def confidence_label(confidence: float) -> str:
    if confidence >= 0.75:
        return "HIGH"
    if confidence >= 0.45:
        return "MEDIUM"
    return "LOW"


class PerturbationEnsemble:
    """Confidence via disagreement across Filipino/English/stress perturbations."""

    def __init__(self, predictor: HybridG2PPredictor | None = None) -> None:
        self.predictor = predictor or HybridG2PPredictor()

    def samples(self, text: str) -> list[str]:
        direct_alternatives = self.predictor.alternatives(text)
        samples = list(direct_alternatives)
        variants = [
            ("memorized", text),
            ("hybrid", text),
            ("hybrid", text.upper()),
            ("filipino_penult", text),
            ("filipino_final", text),
            ("english", text),
            ("hybrid", strip_accents(text).lower()),
            ("hybrid", strip_accents(text).title()),
        ]
        for mode, variant in variants:
            prediction = self.predictor.predict(variant, mode=mode)
            if prediction:
                samples.append(prediction)
        return samples

    def predict(self, text: str) -> ConfidenceResult:
        samples = self.samples(text)
        counts: dict[str, int] = {}
        for sample in samples:
            counts[sample] = counts.get(sample, 0) + 1
        prediction = max(counts, key=counts.get) if counts else ""
        confidence = confidence_from_samples(samples)
        disagreement = sequence_disagreement(samples)

        # Plain Tagalog orthography cannot determine these stress alternations.
        if len(self.predictor.alternatives(text)) > 1:
            confidence = min(confidence, 0.34)

        return ConfidenceResult(
            text=text,
            prediction=prediction,
            confidence=round(confidence, 4),
            label=confidence_label(confidence),
            disagreement=round(disagreement, 4),
            samples=samples,
        )
