"""Character and phone vocabularies for seq2seq training."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from pronounceguard.data import G2PRecord


PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"


@dataclass
class Vocab:
    token_to_id: dict[str, int]

    @property
    def id_to_token(self) -> dict[int, str]:
        return {idx: token for token, idx in self.token_to_id.items()}

    def encode(self, tokens: list[str], add_bos: bool = False, add_eos: bool = False) -> list[int]:
        seq = []
        if add_bos:
            seq.append(self.token_to_id[BOS])
        seq.extend(self.token_to_id.get(token, self.token_to_id[UNK]) for token in tokens)
        if add_eos:
            seq.append(self.token_to_id[EOS])
        return seq

    def decode(self, ids: list[int]) -> list[str]:
        inverse = self.id_to_token
        tokens: list[str] = []
        for idx in ids:
            token = inverse.get(int(idx), UNK)
            if token == EOS:
                break
            if token not in {PAD, BOS}:
                tokens.append(token)
        return tokens

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.token_to_id, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Vocab":
        return cls(json.loads(path.read_text(encoding="utf-8")))


def build_vocabs(records: list[G2PRecord]) -> tuple[Vocab, Vocab]:
    input_tokens = {ch for record in records for ch in record.text.lower()}
    output_tokens = {phone for record in records for phone in record.phones.split()}
    special = [PAD, BOS, EOS, UNK]
    char_vocab = Vocab({token: idx for idx, token in enumerate(special + sorted(input_tokens))})
    phone_vocab = Vocab({token: idx for idx, token in enumerate(special + sorted(output_tokens))})
    return char_vocab, phone_vocab


def pad(seq: list[int], length: int, pad_id: int = 0) -> list[int]:
    return seq[:length] + [pad_id] * max(0, length - len(seq))
