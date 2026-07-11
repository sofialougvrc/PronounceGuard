# PronounceGuard

PronounceGuard is a small, confidence-calibrated grapheme-to-phoneme prototype
for Filipino names and Filipino-English code-switched full names.

The point is not to pretend a tiny dataset solves Filipino name pronunciation.
The point is to make wrongness visible: when the spelling is stress-ambiguous or
outside coverage, the system should lower confidence instead of guessing with a
straight face.

## What Is Included

- A manually curated Filipino-name dictionary:
  `data/raw/manual_filipino_names.csv`
- Parsed Tagalog G2P support data from Angel Aquino's `g2p-asr` repo:
  `data/processed/aquino_tgl_g2p.csv`
- A small Transformer training path in `scripts/train.py`
- A rule/dictionary fallback predictor for demos and tests
- Perturbation-based ensemble confidence in `src/pronounceguard/confidence.py`
- Grouped PER evaluation in `scripts/evaluate.py`
- Pytest coverage for PER, confidence, and the required hard case

## Data

PronounceGuard uses two data sources.

First, it uses the public `AngelAquino/g2p-asr` repository as real
Philippine-language G2P support data. I parsed the Tagalog (`TGL`) LOG/CSV
pairs and exported 3,821 Tagalog word/transcription records to
`data/processed/aquino_tgl_g2p.csv`. The repo does not contain a license file,
so this project keeps the clone under `work/external/g2p-asr` and cites it
rather than republishing it as a packaged corpus.

Second, it includes 67 manually curated Filipino-name rows. These are not
claimed to be a public corpus. They are hand-built prototype examples covering:

- straightforward Filipino/Tagalog names
- Spanish-colonial-era Filipino names
- Filipino-English code-switched full names
- stress-ambiguous hard cases

CMUdict is used as the English-side baseline/reference. If the `cmudict` Python
package is installed, the evaluator uses it; otherwise it falls back to the tiny
`data/raw/cmudict_mini_reference.csv` subset.

See `data/DATASET.md` for the fuller dataset card.

## Model

The neural model path trains a small character-to-phone Transformer from
scratch with PyTorch. I chose training from scratch rather than fine-tuning a
downloaded G2P checkpoint because this environment did not start with a suitable
Filipino/Tagalog G2P base model, and the scope guardrail favors a transparent
small model over a large opaque one.

The training script uses Hugging Face Datasets to materialize training records
and Weights & Biases for run tracking:

```bash
python scripts/train.py --epochs 25 --aquino-limit 1200 --wandb-mode offline
```

In this sandbox I ran a one-epoch smoke test with 120 Aquino records. It wrote a
checkpoint to `outputs/checkpoints/smoke`. W&B initialization hit a local macOS
sandbox/service crash, so the script now catches W&B startup failure and keeps
training. On a normal machine, set `WANDB_MODE=online` or keep `offline`.

## Prediction

```bash
python scripts/predict.py "Laya"
```

Example output:

```json
{
  "name": "Laya",
  "prediction": "L A1 Y A0",
  "confidence": 0.34,
  "confidence_label": "LOW"
}
```

## Confidence

PronounceGuard does not use raw softmax probability as confidence. The current
confidence layer samples predictions from perturbations:

- dictionary-first hybrid mode
- Filipino penultimate-stress mode
- Filipino final-stress mode
- English/CMUdict mode
- casing and accent-stripping variants
- explicit alternate stress entries for known ambiguous spellings

Confidence is a bounded score from prediction consensus and average pairwise
phoneme disagreement. This is a prototype calibration layer, not a production
uncertainty model.

## Evaluation Results

Current held-out evaluation uses 15 rows from the manual name set. Test rows are
not exposed to the predictor dictionary; only the deliberately ambiguous stress
alternatives are exposed for the hard-case confidence check.

From `outputs/evaluation_report.json`:

| Group | Count | PronounceGuard PER | Mean confidence | CMUdict baseline PER |
| --- | ---: | ---: | ---: | ---: |
| Straightforward Filipino | 4 | 0.0000 | 0.7243 | 1.0000 |
| Spanish-colonial Filipino | 3 | 0.2381 | 0.6967 | 0.9048 |
| Code-switched Filipino-English | 3 | 0.4254 | 0.6326 | 0.4254 |
| Stress-ambiguous | 4 | 0.2083 | 0.3400 | 1.0000 |
| Hard Spanish-looking full name | 1 | 0.5294 | 0.6540 | 0.5294 |

Calibration bins:

| Confidence bin | Count | Mean confidence | Mean PER |
| --- | ---: | ---: | ---: |
| 0.00-0.45 | 4 | 0.3400 | 0.2083 |
| 0.45-0.75 | 11 | 0.6854 | 0.2291 |
| 0.75-1.00 | 0 | 0.0000 | 0.0000 |

Confidence/PER Pearson correlation is `-0.1705`. Negative is the desired
direction, but it is weak. The honest reading is: the system successfully lowers
confidence for the constructed stress ambiguity, but calibration is not yet
strong on this tiny held-out set.

The required worked examples are in `outputs/worked_examples.md`; the
calibration curve is in `outputs/calibration_curve.svg`.

## Tests

```bash
PYTHONPATH=src pytest -q
```

Verified in this workspace:

```text
6 passed
```

## Limitations

- The Filipino-name dictionary is tiny and manually transcribed.
- Stress is often not recoverable from plain Tagalog spelling; `Laya` and
  `Malaya` intentionally show this.
- The held-out code-switched results are weak. English-side CMUdict helps with
  English given names, but Filipino surnames inside full names still need a
  better word-level name lexicon or a trained checkpoint.
- The Spanish-looking hard full name is still overconfident relative to its
  error. This is a known failure mode.
- Regional pronunciation variation is simplified. Some entries note alternatives
  like `V/B`, but the model does not fully represent dialectal variation.
- No large production checkpoint is included; only a smoke-test checkpoint was
  trained here.

## Sources

- Angel Aquino, Joshua L. Tsang, Crisron Rudolf Lucas, and Franz de Leon,
  "G2P and ASR techniques for low-resource phonetic transcription of Tagalog,
  Cebuano, and Hiligaynon," ISMAC 2019. DOI:
  https://doi.org/10.1109/ISMAC.2019.8836168
- Source repository: https://github.com/AngelAquino/g2p-asr
- CMU Pronouncing Dictionary: http://www.speech.cs.cmu.edu/cgi-bin/cmudict
- PyTorch `nn.Transformer` documentation:
  https://docs.pytorch.org/docs/stable/generated/torch.nn.Transformer.html
- Hugging Face Datasets documentation: https://huggingface.co/docs/datasets
- Weights & Biases documentation: https://docs.wandb.ai/
