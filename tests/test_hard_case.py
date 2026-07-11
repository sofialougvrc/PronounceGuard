from pronounceguard.confidence import PerturbationEnsemble
from pronounceguard.data import load_manual_names
from pronounceguard.rules import HybridG2PPredictor


def test_laya_stress_ambiguity_reports_low_confidence():
    records = [
        record
        for record in load_manual_names()
        if record.split in {"train", "validation"}
        or (record.split == "hard" and record.category == "stress_ambiguous")
    ]
    result = PerturbationEnsemble(HybridG2PPredictor(records)).predict("Laya")
    assert result.label == "LOW"
    assert result.confidence <= 0.45
    assert len(set(result.samples)) > 1
