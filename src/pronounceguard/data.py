"""Dataset loading utilities."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANUAL_NAMES = PROJECT_ROOT / "data" / "raw" / "manual_filipino_names.csv"
CMUDICT_MINI = PROJECT_ROOT / "data" / "raw" / "cmudict_mini_reference.csv"
DEFAULT_AQUINO_ROOT = PROJECT_ROOT / "work" / "external" / "g2p-asr"


@dataclass(frozen=True)
class G2PRecord:
    text: str
    phones: str
    category: str
    split: str
    source_type: str
    notes: str = ""


def normalize_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).casefold()


def load_manual_names(path: Path = MANUAL_NAMES) -> list[G2PRecord]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [
            G2PRecord(
                text=row["name"],
                phones=row["phones"],
                category=row["category"],
                split=row["split"],
                source_type=row["source_type"],
                notes=row.get("notes", ""),
            )
            for row in reader
        ]


def load_cmudict_mini(path: Path = CMUDICT_MINI) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {row["word"].upper(): row["phones"] for row in csv.DictReader(handle)}


def _read_log_utterances(log_path: Path) -> dict[str, str]:
    utterances: dict[str, str] = {}
    with log_path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            match = re.match(r'(?P<utt>\S+)\.wav\s+"[^"]+"\s+"(?P<text>[^"]+)"', line.strip())
            if match:
                utterances[match.group("utt")] = match.group("text")
    return utterances


def _read_csv_phones(csv_path: Path) -> dict[str, str]:
    phones: dict[str, str] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if len(row) < 5:
                continue
            utt = f"{row[1]}.{row[2]}.{row[3]}"
            phones[utt] = row[4].replace("_", " ").upper()
    return phones


def load_aquino_tagalog(
    aquino_root: Path = DEFAULT_AQUINO_ROOT,
    split_root: str = "_large",
    max_records: int | None = None,
) -> list[G2PRecord]:
    """Parse Tagalog word-level records from the cloned Aquino g2p-asr repo."""
    root = aquino_root / "data" / split_root
    records: list[G2PRecord] = []
    for split in ("train", "testref"):
        for csv_path in sorted((root / split / "TGL").glob("*.csv")):
            log_path = csv_path.with_suffix(".log")
            if not log_path.exists():
                continue
            utterances = _read_log_utterances(log_path)
            phones = _read_csv_phones(csv_path)
            for utt_id, text in utterances.items():
                if utt_id not in phones:
                    continue
                records.append(
                    G2PRecord(
                        text=text,
                        phones=phones[utt_id],
                        category="aquino_tgl_word",
                        split="train" if split == "train" else "validation",
                        source_type="aquino_g2p_asr",
                        notes=f"Parsed from {csv_path.relative_to(aquino_root)}",
                    )
                )
                if max_records and len(records) >= max_records:
                    return records
    return records


def load_training_records(
    include_aquino: bool = True,
    aquino_limit: int | None = 1200,
) -> list[G2PRecord]:
    records = [row for row in load_manual_names() if row.split not in {"hard"}]
    if include_aquino and DEFAULT_AQUINO_ROOT.exists():
        records.extend(load_aquino_tagalog(max_records=aquino_limit))
    return records


def manual_lookup(records: list[G2PRecord] | None = None) -> dict[str, list[G2PRecord]]:
    lookup: dict[str, list[G2PRecord]] = {}
    for record in records or load_manual_names():
        lookup.setdefault(normalize_key(record.text), []).append(record)
    return lookup


def maybe_hf_dataset(records: list[G2PRecord]):
    """Return a Hugging Face Dataset when `datasets` is installed."""
    try:
        from datasets import Dataset
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("Install the `datasets` package to build an HF Dataset.") from exc
    return Dataset.from_list([record.__dict__ for record in records])
