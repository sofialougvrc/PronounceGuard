#!/usr/bin/env python3
"""Export parsed Aquino Tagalog records for inspection."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pronounceguard.data import load_aquino_tagalog


def main() -> None:
    output = Path("data/processed/aquino_tgl_g2p.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    records = load_aquino_tagalog(max_records=None)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "phones", "category", "split", "source_type", "notes"])
        writer.writeheader()
        for record in records:
            writer.writerow(record.__dict__)
    print(f"Wrote {len(records)} Tagalog records to {output}")


if __name__ == "__main__":
    main()
