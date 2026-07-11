"""Tiny Transformer seq2seq model for G2P training."""

from __future__ import annotations

from dataclasses import dataclass


try:  # pragma: no cover - exercised only when torch is installed
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None


try:  # pragma: no cover - optional HF integration
    from transformers import PretrainedConfig
except ImportError:  # pragma: no cover
    class PretrainedConfig:  # type: ignore
        model_type = "pronounceguard-tiny-transformer"

        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)


class TinyG2PConfig(PretrainedConfig):
    model_type = "pronounceguard-tiny-transformer"

    def __init__(
        self,
        input_vocab_size: int = 128,
        output_vocab_size: int = 128,
        d_model: int = 96,
        nhead: int = 4,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 2,
        dim_feedforward: int = 192,
        dropout: float = 0.2,
        max_len: int = 96,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.input_vocab_size = input_vocab_size
        self.output_vocab_size = output_vocab_size
        self.d_model = d_model
        self.nhead = nhead
        self.num_encoder_layers = num_encoder_layers
        self.num_decoder_layers = num_decoder_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.max_len = max_len


def require_torch():
    if torch is None or nn is None:  # pragma: no cover
        raise RuntimeError("Install torch to train or run the neural G2P model.")


class PositionalEncoding(nn.Module):  # pragma: no cover - torch-dependent
    def __init__(self, d_model: int, max_len: int = 256) -> None:
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TinyTransformerG2P(nn.Module):  # pragma: no cover - torch-dependent
    def __init__(self, config: TinyG2PConfig) -> None:
        require_torch()
        super().__init__()
        self.config = config
        self.src_embed = nn.Embedding(config.input_vocab_size, config.d_model, padding_idx=0)
        self.tgt_embed = nn.Embedding(config.output_vocab_size, config.d_model, padding_idx=0)
        self.position = PositionalEncoding(config.d_model, config.max_len)
        self.transformer = nn.Transformer(
            d_model=config.d_model,
            nhead=config.nhead,
            num_encoder_layers=config.num_encoder_layers,
            num_decoder_layers=config.num_decoder_layers,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            batch_first=True,
        )
        self.output = nn.Linear(config.d_model, config.output_vocab_size)

    def forward(self, src, tgt_in):
        src_padding = src.eq(0)
        tgt_padding = tgt_in.eq(0)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_in.size(1), device=tgt_in.device)
        src_emb = self.position(self.src_embed(src))
        tgt_emb = self.position(self.tgt_embed(tgt_in))
        hidden = self.transformer(
            src_emb,
            tgt_emb,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_padding,
            tgt_key_padding_mask=tgt_padding,
            memory_key_padding_mask=src_padding,
        )
        return self.output(hidden)

    @torch.no_grad()
    def greedy_decode(self, src, bos_id: int, eos_id: int, max_len: int = 80):
        self.eval()
        batch = src.size(0)
        ys = torch.full((batch, 1), bos_id, dtype=torch.long, device=src.device)
        for _ in range(max_len - 1):
            logits = self.forward(src, ys)
            next_token = logits[:, -1].argmax(dim=-1, keepdim=True)
            ys = torch.cat([ys, next_token], dim=1)
            if bool((next_token == eos_id).all()):
                break
        return ys
