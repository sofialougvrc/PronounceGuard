#!/usr/bin/env python3
"""Evaluate PronounceGuard with grouped PER and confidence calibration."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pronounceguard.baselines import CMUDictBaseline
from pronounceguard.confidence import PerturbationEnsemble
from pronounceguard.data import load_manual_names
from pronounceguard.metrics import mean, phoneme_error_rate
from pronounceguard.rules import HybridG2PPredictor


GROUPS = [
    "straightforward_filipino",
    "spanish_colonial_filipino",
    "code_switched",
    "stress_ambiguous",
    "hard_spanish_looking",
]


def confidence_bins(rows: list[dict]) -> list[dict]:
    bins = [(0.0, 0.45), (0.45, 0.75), (0.75, 1.01)]
    output = []
    for lo, hi in bins:
        selected = [row for row in rows if lo <= row["confidence"] < hi]
        output.append(
            {
                "bin": f"{lo:.2f}-{min(hi, 1.0):.2f}",
                "count": len(selected),
                "mean_confidence": round(mean([row["confidence"] for row in selected]), 4),
                "mean_per": round(mean([row["per"] for row in selected]), 4),
            }
        )
    return output


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    xbar = mean(xs)
    ybar = mean(ys)
    numerator = sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys))
    xden = math.sqrt(sum((x - xbar) ** 2 for x in xs))
    yden = math.sqrt(sum((y - ybar) ** 2 for y in ys))
    return 0.0 if not xden or not yden else numerator / (xden * yden)


def write_calibration_svg(bins: list[dict], path: Path) -> None:
    width, height = 640, 420
    left, bottom, top = 72, 350, 40
    plot_w, plot_h = 500, 280
    bars = []
    for idx, row in enumerate(bins):
        x = left + 55 + idx * 150
        conf_h = row["mean_confidence"] * plot_h
        err_h = row["mean_per"] * plot_h
        bars.append(f'<rect x="{x}" y="{bottom-conf_h:.1f}" width="42" height="{conf_h:.1f}" fill="#2f7f7f"/>')
        bars.append(f'<rect x="{x+48}" y="{bottom-err_h:.1f}" width="42" height="{err_h:.1f}" fill="#b14d5a"/>')
        bars.append(f'<text x="{x+45}" y="378" text-anchor="middle" font-size="13">{row["bin"]}</text>')
        bars.append(f'<text x="{x+45}" y="396" text-anchor="middle" font-size="12">n={row["count"]}</text>')
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#fbfaf7"/>
  <text x="72" y="24" font-size="18" font-family="Arial" fill="#222">PronounceGuard calibration bins</text>
  <line x1="{left}" y1="{bottom}" x2="{left+plot_w}" y2="{bottom}" stroke="#222"/>
  <line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#222"/>
  <text x="20" y="195" transform="rotate(-90 20 195)" font-size="13" font-family="Arial">score / PER</text>
  <text x="430" y="28" font-size="13" font-family="Arial" fill="#2f7f7f">confidence</text>
  <text x="520" y="28" font-size="13" font-family="Arial" fill="#b14d5a">PER</text>
  {''.join(bars)}
</svg>
"""
    path.write_text(svg, encoding="utf-8")


def write_calibration_png(bins: list[dict], path: Path) -> None:
    mpl_config = path.parent / ".matplotlib"
    mpl_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_config.resolve()))
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    labels = [row["bin"] for row in bins]
    confidence = [row["mean_confidence"] for row in bins]
    per = [row["mean_per"] for row in bins]
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([idx - 0.18 for idx in x], confidence, width=0.36, label="confidence", color="#2f7f7f")
    ax.bar([idx + 0.18 for idx in x], per, width=0.36, label="PER", color="#b14d5a")
    ax.set_xticks(list(x), labels)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("score / PER")
    ax.set_title("PronounceGuard calibration bins")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--matplotlib-png", action="store_true", help="Also write calibration_curve.png with Matplotlib.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records = load_manual_names()
    predictor_records = [
        record
        for record in records
        if record.split in {"train", "validation"}
        or (record.split == "hard" and record.category == "stress_ambiguous")
    ]
    predictor = HybridG2PPredictor(predictor_records)
    ensemble = PerturbationEnsemble(predictor)
    cmu = CMUDictBaseline()

    eval_records = [record for record in records if record.split in {"test", "hard"}]
    rows: list[dict] = []
    for record in eval_records:
        result = ensemble.predict(record.text)
        per = phoneme_error_rate(record.phones, result.prediction)
        baseline = cmu.predict(record.text)
        rows.append(
            {
                "name": record.text,
                "category": record.category,
                "gold": record.phones,
                "prediction": result.prediction,
                "confidence": result.confidence,
                "confidence_label": result.label,
                "disagreement": result.disagreement,
                "per": round(per, 4),
                "cmudict_baseline": baseline,
                "cmudict_per": round(phoneme_error_rate(record.phones, baseline), 4),
                "source_type": record.source_type,
            }
        )

    grouped = {}
    for group in GROUPS:
        selected = [row for row in rows if row["category"] == group]
        if not selected:
            continue
        grouped[group] = {
            "count": len(selected),
            "mean_per": round(mean([row["per"] for row in selected]), 4),
            "mean_confidence": round(mean([row["confidence"] for row in selected]), 4),
            "cmudict_mean_per": round(mean([row["cmudict_per"] for row in selected]), 4),
        }

    bins = confidence_bins(rows)
    corr = pearson([row["confidence"] for row in rows], [row["per"] for row in rows])
    report = {
        "manual_dataset_rows": len(records),
        "evaluation_rows": len(rows),
        "cmudict_external_package_available": cmu.using_external,
        "cmudict_word_coverage_on_eval": round(cmu.coverage([row["name"] for row in rows]), 4),
        "grouped_metrics": grouped,
        "calibration_bins": bins,
        "confidence_per_pearson": round(corr, 4),
        "note": "A negative confidence/PER correlation is desired: higher confidence should align with lower error.",
    }

    (args.output_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.output_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    write_calibration_svg(bins, args.output_dir / "calibration_curve.svg")
    if args.matplotlib_png:
        write_calibration_png(bins, args.output_dir / "calibration_curve.png")

    hard = [row for row in rows if row["category"] in {"stress_ambiguous", "hard_spanish_looking"}]
    worked = ["# Worked Hard Cases", ""]
    for row in hard:
        worked.extend(
            [
                f"## {row['name']}",
                f"- Gold: `{row['gold']}`",
                f"- Prediction: `{row['prediction']}`",
                f"- Confidence: **{row['confidence_label']}** ({row['confidence']})",
                f"- PER: `{row['per']}`",
                "",
            ]
        )
    (args.output_dir / "worked_examples.md").write_text("\n".join(worked), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
