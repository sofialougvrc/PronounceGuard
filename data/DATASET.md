# PronounceGuard Dataset Card

PronounceGuard uses two kinds of data.

1. **Real Philippine-language G2P support data** from Angel Aquino's `g2p-asr`
   repository. This repository contains Tagalog, Cebuano, and Hiligaynon
   orthographic utterances with gold phonetic transcriptions from the project
   "G2P and ASR techniques for low-resource phonetic transcription of Tagalog,
   Cebuano, and Hiligaynon." In this project we parse the Tagalog (`TGL`) CSV
   and LOG files to supply authentic Tagalog grapheme-phone correspondences.
   The repository does not provide a license file, so it is treated as a
   cited research resource and kept under `work/external/g2p-asr` rather than
   republished as a derived packaged corpus.

2. **A small manually curated Filipino-name dictionary** in
   `data/raw/manual_filipino_names.csv`. It contains Filipino/Tagalog names,
   Spanish-colonial-era Filipino surnames, code-switched Filipino-English full
   names, and deliberately ambiguous stress cases. These entries are manually
   transcribed in an ARPABET-style phone set adapted from the Aquino phone
   inventory plus English CMUdict-style phones for English names.

The included manual name file has 67 rows. Two spellings (`Laya`, `Malaya`) are
intentionally duplicated with alternate stress patterns; those rows are not
used as ordinary supervised training targets and are reserved for the hard-case
confidence check.

## Known Gaps

- The name dictionary is small and manually transcribed. It is suitable for a
  prototype and tests, not for production deployment.
- Stress is not reliably recoverable from plain Filipino orthography. The
  hard-case rows intentionally demonstrate this unresolved ambiguity.
- Filipino pronunciation varies by region and speaker. Some entries include
  one simplified pronunciation while noting dialectal alternatives such as
  `V/B` or `J/H`.
- CMUdict is used as the English-side reference/baseline. If the `cmudict`
  Python package is not installed, PronounceGuard falls back to the small
  `data/raw/cmudict_mini_reference.csv` subset used in the code-switched test
  names.

## Required Citation

If the Aquino data is used, cite:

> Aquino, A., Tsang, J. L., Lucas, C. R., & de Leon, F. (2019). "G2P and ASR
> techniques for low-resource phonetic transcription of Tagalog, Cebuano, and
> Hiligaynon." 2019 International Symposium on Multimedia and Communication
> Technology (ISMAC). https://doi.org/10.1109/ISMAC.2019.8836168
