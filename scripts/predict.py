#!/usr/bin/env python3
"""Predict a pronunciation and confidence label for one name."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pronounceguard.confidence import PerturbationEnsemble
from pronounceguard.rules import HybridG2PPredictor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="Name or full name to transcribe")
    args = parser.parse_args()

    result = PerturbationEnsemble(HybridG2PPredictor()).predict(args.name)
    print(
        json.dumps(
            {
                "name": result.text,
                "prediction": result.prediction,
                "confidence": result.confidence,
                "confidence_label": result.label,
                "disagreement": result.disagreement,
                "samples": result.samples,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
