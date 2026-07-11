# PronounceGuard

A confidence-calibrated grapheme-to-phoneme (G2P) prototype for Filipino and
Filipino-English code-switched names.

## The Problem

Most public G2P systems are trained overwhelmingly on English and Western
European name data. They can fail, often silently, on Filipino names for a few
specific reasons:

- **Spanish-colonial-era names** such as `Bonifacio` and `del Rosario` look
  Spanish but are commonly pronounced with Filipino phonology in Philippine
  contexts.
- **Code-switched names** can combine English given names with Filipino or
  Spanish-origin surnames, forcing a system to apply different pronunciation
  patterns inside one full name.
- **Tagalog is stress-sensitive**: stress placement can change meaning, as in
  `buhay` versus `buháy`.

A system that confidently guesses wrong on these cases is worse than one that
flags its own uncertainty. PronounceGuard's core idea is that pronunciation
prediction should come with a confidence signal, not just a single raw softmax
score from one model.

## What It Does

- Provides a small Transformer G2P training pipeline for character-to-phone
  modeling from scratch.
- Uses a rule/dictionary hybrid predictor for the current evaluated prototype.
- Wraps predictions in a perturbation/disagreement-based confidence layer that
  checks whether multiple plausible pronunciation strategies agree.
- Evaluates phoneme error rate (PER) separately across straightforward
  Filipino, Spanish-colonial, code-switched, stress-ambiguous, and hard
  Spanish-looking cases.
- Benchmarks against CMUdict as an English-side baseline to show where
  English-only pronunciation resources fail on Tagalog-origin names.

## Data

PronounceGuard uses two data sources:

- **3,821 parsed Tagalog records** from the
  [`AngelAquino/g2p-asr`](https://github.com/AngelAquino/g2p-asr) repository.
  These are real Philippine-language G2P records parsed from the Tagalog
  LOG/CSV files. See `data/DATASET.md` for provenance and citation details.
- **67 manually curated Filipino-name rows** covering Filipino names,
  Spanish-colonial-era Filipino names, Filipino-English code-switched full
  names, and deliberately ambiguous stress cases.

CMUdict is used as the English-side comparison baseline. When the `cmudict`
Python package is installed, the evaluator uses it directly; otherwise it falls
back to the small `data/raw/cmudict_mini_reference.csv` subset included here.

## Model and Confidence

The neural path trains a small Transformer from scratch with PyTorch. A
one-epoch smoke-test checkpoint was trained in this workspace to validate the
pipeline end to end, but the reported PER numbers below come from the current
rule/dictionary hybrid predictor plus the confidence layer, not from a
fully-trained neural checkpoint.

The confidence layer does **not** use raw softmax probability alone. Instead,
it samples predictions from several perturbations:

- dictionary-first hybrid prediction
- Filipino penultimate-stress prediction
- Filipino final-stress prediction
- English/CMUdict prediction
- casing and accent-stripping variants
- explicit alternate stress entries for known ambiguous spellings

The final confidence score is based on prediction consensus and average
pairwise phoneme disagreement. This is a prototype calibration layer, not a
production-grade uncertainty model.

## Results

Evaluation uses a held-out set of 15 names across 5 categories. Because the
sample is small, these results should be read as directional rather than
statistically definitive.

| Category | Count | Mean PER | Mean Confidence | CMUdict Mean PER |
| --- | ---: | ---: | ---: | ---: |
| Straightforward Filipino | 4 | 0.0000 | 0.7243 | 1.0000 |
| Spanish-colonial Filipino | 3 | 0.2381 | 0.6967 | 0.9048 |
| Code-switched Filipino-English | 3 | 0.4254 | 0.6326 | 0.4254 |
| Stress-ambiguous | 4 | 0.2083 | **0.3400** | 1.0000 |
| Hard Spanish-looking full name | 1 | 0.5294 | 0.6540 | 0.5294 |

What is genuinely working:

- The system strongly outperforms CMUdict on straightforward Filipino and
  stress-ambiguous rows.
- The confidence score is lowest on the category designed to be hardest:
  stress-ambiguous Tagalog names.
- The required hard case, `Laya`, is correctly marked **LOW** confidence rather
  than treated as a safe prediction.

What is not yet strong:

- Code-switched and hard Spanish-looking full-name results are weak.
- CMUdict ties the current prototype on code-switched and hard Spanish-looking
  categories because many English tokens are covered by CMUdict while the
  Filipino-name side is still tiny.
- The confidence/PER Pearson correlation is `-0.1705`: the direction is
  desirable, but the magnitude is weak.
- The evaluation set has only 15 rows, so this is an early calibration signal,
  not proof of robust calibration.

Full outputs:

- `outputs/evaluation_report.json`
- `outputs/predictions.csv`
- `outputs/worked_examples.md`
- `outputs/calibration_curve.svg`

## Required Hard Case

`Laya` is included as a stress-dependent Tagalog name with multiple plausible
stress patterns. PronounceGuard predicts one pronunciation but assigns **LOW**
confidence because the perturbation ensemble finds credible disagreement.

Example:

```json
{
  "name": "Laya",
  "prediction": "L A1 Y A0",
  "confidence": 0.34,
  "confidence_label": "LOW"
}
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run a prediction:

```bash
PYTHONPATH=src python scripts/predict.py "Laya"
```

Rebuild the parsed Aquino Tagalog data:

```bash
PYTHONPATH=src python scripts/build_aquino_dataset.py
```

Run evaluation:

```bash
PYTHONPATH=src python scripts/evaluate.py
```

Train the small Transformer path:

```bash
PYTHONPATH=src WANDB_MODE=offline python scripts/train.py --epochs 25 --aquino-limit 1200
```

## Known Limitations

- The manually curated name dataset has only 67 rows.
- The neural model has only been smoke-tested in this workspace; the published
  results should not be described as coming from a fully-trained Transformer.
- Stress is often not recoverable from plain Tagalog spelling. `Laya` and
  `Malaya` intentionally demonstrate this unresolved ambiguity.
- Code-switched full names need better word-level segmentation and a larger
  Filipino-name lexicon.
- The hard Spanish-looking full-name case is still too confident relative to
  its error. This is a known failure mode.
- Regional pronunciation variation is simplified. Some entries mention
  alternatives such as `V/B`, but the system does not fully model dialectal
  variation.
- Weights & Biases' local service crashed in the sandboxed macOS environment
  used during development. The training script catches W&B initialization
  failure and continues training, but tracking may need a normal local
  environment or `WANDB_MODE=offline`.
- The Aquino repository does not include a license file, so this project cites
  it and keeps the external clone out of version control.

## Tech Stack

Python, PyTorch, Hugging Face Transformers + Datasets, NumPy, Matplotlib,
Weights & Biases, pytest, and CMUdict.

## Tests

```bash
PYTHONPATH=src pytest -q
```

Current result:

```text
6 passed
```

The tests cover PER computation, confidence scoring, and the required
stress-ambiguity regression case.

## Sources

- Angel Aquino, Joshua L. Tsang, Crisron Rudolf Lucas, and Franz de Leon,
  "G2P and ASR techniques for low-resource phonetic transcription of Tagalog,
  Cebuano, and Hiligaynon," ISMAC 2019.
  https://doi.org/10.1109/ISMAC.2019.8836168
- Source repository: https://github.com/AngelAquino/g2p-asr
- CMU Pronouncing Dictionary: http://www.speech.cs.cmu.edu/cgi-bin/cmudict
- PyTorch `nn.Transformer` documentation:
  https://docs.pytorch.org/docs/stable/generated/torch.nn.Transformer.html
- Hugging Face Datasets documentation: https://huggingface.co/docs/datasets
- Weights & Biases documentation: https://docs.wandb.ai/
