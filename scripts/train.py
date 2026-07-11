#!/usr/bin/env python3
"""Train PronounceGuard's tiny Transformer G2P model."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pronounceguard.data import load_training_records, maybe_hf_dataset
from pronounceguard.model import TinyG2PConfig, TinyTransformerG2P, require_torch, torch
from pronounceguard.vocab import BOS, EOS, PAD, build_vocabs, pad


def make_batches(records, char_vocab, phone_vocab, batch_size, max_src, max_tgt, device):
    rows = []
    for record in records:
        src = char_vocab.encode(list(record.text.lower()), add_eos=True)
        tgt = phone_vocab.encode(record.phones.split(), add_bos=True, add_eos=True)
        rows.append((src, tgt))
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        src = torch.tensor([pad(row[0], max_src) for row in batch], dtype=torch.long, device=device)
        tgt = torch.tensor([pad(row[1], max_tgt) for row in batch], dtype=torch.long, device=device)
        yield src, tgt[:, :-1], tgt[:, 1:]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--aquino-limit", type=int, default=1200)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/checkpoints/pronounceguard-tiny"))
    parser.add_argument("--wandb-project", default="pronounceguard")
    parser.add_argument("--wandb-mode", default=os.environ.get("WANDB_MODE", "offline"))
    parser.add_argument("--wandb-dir", type=Path, default=Path("outputs/wandb"))
    args = parser.parse_args()

    require_torch()
    records = load_training_records(include_aquino=True, aquino_limit=args.aquino_limit)
    maybe_hf_dataset(records)  # Explicitly validates the HF Datasets part of the stack.

    train = [record for record in records if record.split == "train"]
    valid = [record for record in records if record.split == "validation"]
    char_vocab, phone_vocab = build_vocabs(train + valid)
    max_src = max(len(record.text) + 1 for record in train + valid)
    max_tgt = max(len(record.phones.split()) + 2 for record in train + valid)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = TinyG2PConfig(
        input_vocab_size=len(char_vocab.token_to_id),
        output_vocab_size=len(phone_vocab.token_to_id),
        max_len=max(max_src, max_tgt) + 4,
    )
    model = TinyTransformerG2P(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=phone_vocab.token_to_id[PAD])

    args.wandb_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("WANDB_DIR", str(args.wandb_dir.resolve()))
    os.environ.setdefault("WANDB_CACHE_DIR", str((args.wandb_dir / "cache").resolve()))
    os.environ.setdefault("WANDB_CONFIG_DIR", str((args.wandb_dir / "config").resolve()))
    os.environ.setdefault("WANDB_DATA_DIR", str((args.wandb_dir / "data").resolve()))

    try:
        import wandb

        wandb.init(
            project=args.wandb_project,
            mode=args.wandb_mode,
            dir=str(args.wandb_dir.resolve()),
            config=vars(args) | config.__dict__,
        )
    except Exception as exc:
        print(f"WARNING: W&B logging disabled after initialization failure: {exc}", file=sys.stderr)
        wandb = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for src, tgt_in, tgt_out in make_batches(train, char_vocab, phone_vocab, args.batch_size, max_src, max_tgt, device):
            optimizer.zero_grad(set_to_none=True)
            logits = model(src, tgt_in)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        train_loss = sum(losses) / len(losses)
        metrics = {"epoch": epoch, "train_loss": train_loss}
        if wandb:
            wandb.log(metrics)
        print(json.dumps(metrics))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output_dir / "model.pt")
    char_vocab.save(args.output_dir / "char_vocab.json")
    phone_vocab.save(args.output_dir / "phone_vocab.json")
    (args.output_dir / "config.json").write_text(json.dumps(config.__dict__, indent=2), encoding="utf-8")
    if wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
