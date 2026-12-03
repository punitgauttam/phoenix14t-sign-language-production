"""Symbolic Transformer for Text2Gloss (Saunders, Camgoz & Bowden, ECCV 2020, Sec. 3.1 / 4.2).

Provenance tags (see reports/saunders_symbolic_reproducibility.md):
  [A]  paper: encoder-decoder Transformer, 2 layers, 8 heads, embedding size 256, sinusoidal positional
       encoding added to the embeddings, scaled dot-product MHA, residual + layer norm around each
       sub-layer, causal self-attention mask in the decoder, final linear layer + softmax, Xavier init,
       Adam (default betas/eps), lr 1e-3, "code based on JoeyNMT".
  [B]  JoeyNMT-derived layer semantics as in the official repo's transformer_layers.py / encoders.py /
       decoders.py (ProgressiveTransformersSLP @ ff8b28c): PRE-layer-norm sub-layers (LayerNorm eps 1e-6
       applied to the sub-layer input, residual added after dropout), final LayerNorm after the encoder
       and decoder stacks, ReLU position-wise FF (Linear-ReLU-Dropout-Linear-Dropout, inside its own
       pre-LN), embeddings NOT scaled by sqrt(d), embedding dropout after positional encoding, output
       projection without bias, biases initialised to zero, embeddings Xavier-initialised (repo config).
       NOTE: the paper's prose says "residual connection and subsequent layer norm" (post-LN); the code it
       is based on is pre-LN.  We follow the code.
  [B*] official repo's *pose* config (Configs/Base.yaml), not confirmed for the symbolic model:
       ff_size = 4 x hidden.
  [C]  not specified anywhere: dropout (grid-searched on dev), tokens embedded with nn.Embedding (the
       paper's Eq. 1 writes W x + b; JoeyNMT has no embedding bias).

The class exposes the same interface as ``AttnSeq2Seq`` (forward / loss / encode / decode_step /
cfg.num_units) so the existing trainer, TF-style beam search (beam.py) and metrics are reused unchanged.
For incremental decoding the per-hypothesis "state" is the token prefix fed so far ([B, t] long tensor);
each step re-runs the (2-layer) decoder over the prefix, which is exact and cheap for gloss lengths.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TransformerConfig:
    src_vocab_size: int
    tgt_vocab_size: int
    num_layers: int = 2          # [A]
    num_heads: int = 8           # [A]
    hidden_size: int = 256       # [A] embedding size == model size
    ff_size: int = 1024          # [B*] 4 x hidden
    dropout: float = 0.1         # [C] grid {0.0, 0.1, 0.3} selected on dev
    emb_dropout: float | None = None   # [B] JoeyNMT: defaults to dropout
    max_len: int = 512
    emb_scale: bool = False      # [B] JoeyNMT Embeddings(scale=...): x sqrt(d). Repo config: unset (False);
                                 # JoeyNMT's own transformer configs: True. Opt-in variant, default = repo.
    arch: str = "transformer"

    @property
    def num_units(self) -> int:   # interface used by beam.py
        return self.hidden_size


class PositionalEncoding(nn.Module):
    """Sinusoidal PE of Vaswani et al. (JoeyNMT ``PositionalEncoding``), added to the embeddings."""

    def __init__(self, size: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, size)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, size, 2).float() * -(math.log(10000.0) / size))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class MHA(nn.Module):
    """Multi-head scaled dot-product attention (JoeyNMT ``MultiHeadedAttention``)."""

    def __init__(self, heads: int, size: int, dropout: float):
        super().__init__()
        assert size % heads == 0
        self.h, self.dk = heads, size // heads
        self.q = nn.Linear(size, size); self.k = nn.Linear(size, size); self.v = nn.Linear(size, size)
        self.out = nn.Linear(size, size)
        self.drop = nn.Dropout(dropout)

    def forward(self, k, v, q, mask):
        """mask: bool, broadcastable to [B, 1 or Tq, Tk]; True = may attend."""
        B = q.size(0)
        split = lambda x: x.view(B, -1, self.h, self.dk).transpose(1, 2)   # [B,h,T,dk]
        Q, K, V = split(self.q(q)) / math.sqrt(self.dk), split(self.k(k)), split(self.v(v))
        scores = Q @ K.transpose(2, 3)                                     # [B,h,Tq,Tk]
        scores = scores.masked_fill(~mask.unsqueeze(1), float("-inf"))
        att = self.drop(torch.softmax(scores, -1))
        ctx = (att @ V).transpose(1, 2).contiguous().view(B, -1, self.h * self.dk)
        return self.out(ctx)


class FF(nn.Module):
    """JoeyNMT ``PositionwiseFeedForward``: own pre-LN, Linear-ReLU-Drop-Linear-Drop, residual."""

    def __init__(self, size: int, ff: int, dropout: float):
        super().__init__()
        self.ln = nn.LayerNorm(size, eps=1e-6)
        self.net = nn.Sequential(nn.Linear(size, ff), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(ff, size), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(self.ln(x)) + x


class EncLayer(nn.Module):
    def __init__(self, c: TransformerConfig):
        super().__init__()
        self.ln = nn.LayerNorm(c.hidden_size, eps=1e-6)
        self.att = MHA(c.num_heads, c.hidden_size, c.dropout)
        self.ff = FF(c.hidden_size, c.ff_size, c.dropout)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, mask):
        h = self.ln(x)
        return self.ff(self.drop(self.att(h, h, h, mask)) + x)


class DecLayer(nn.Module):
    def __init__(self, c: TransformerConfig):
        super().__init__()
        self.ln_self = nn.LayerNorm(c.hidden_size, eps=1e-6)
        self.ln_src = nn.LayerNorm(c.hidden_size, eps=1e-6)
        self.self_att = MHA(c.num_heads, c.hidden_size, c.dropout)
        self.src_att = MHA(c.num_heads, c.hidden_size, c.dropout)
        self.ff = FF(c.hidden_size, c.ff_size, c.dropout)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, memory, src_mask, trg_mask):
        h = self.ln_self(x)
        h1 = self.drop(self.self_att(h, h, h, trg_mask)) + x
        h1n = self.ln_src(h1)
        h2 = self.drop(self.src_att(memory, memory, h1n, src_mask)) + h1
        return self.ff(h2)


class SymbolicTransformer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        H = cfg.hidden_size
        ed = cfg.dropout if cfg.emb_dropout is None else cfg.emb_dropout
        self.src_emb = nn.Embedding(cfg.src_vocab_size, H)
        self.tgt_emb = nn.Embedding(cfg.tgt_vocab_size, H)
        self.pe = PositionalEncoding(H, cfg.max_len)
        self.emb_drop = nn.Dropout(ed)
        self.enc_layers = nn.ModuleList([EncLayer(cfg) for _ in range(cfg.num_layers)])
        self.dec_layers = nn.ModuleList([DecLayer(cfg) for _ in range(cfg.num_layers)])
        self.enc_ln = nn.LayerNorm(H, eps=1e-6)
        self.dec_ln = nn.LayerNorm(H, eps=1e-6)
        self.output_layer = nn.Linear(H, cfg.tgt_vocab_size, bias=False)
        self._esc = math.sqrt(H) if cfg.emb_scale else 1.0
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """[A] Xavier for weights and embeddings (JoeyNMT ``initialize_model`` with initializer=xavier,
        embed_initializer=xavier as in the repo config), [B] zero biases, LayerNorm weight 1 / bias 0."""
        for name, p in self.named_parameters():
            if ".ln" in name or name.startswith(("enc_ln", "dec_ln")) or "ln_" in name:
                nn.init.ones_(p) if name.endswith("weight") else nn.init.zeros_(p)
            elif name.endswith("bias"):
                nn.init.zeros_(p)
            else:
                nn.init.xavier_uniform_(p)

    # -- encoder ------------------------------------------------------------------
    def encode(self, src: torch.Tensor, src_len: torch.Tensor):
        S = src.size(1)
        mask = torch.arange(S, device=src.device)[None, :] < src_len[:, None]          # [B,S]
        x = self.emb_drop(self.pe(self.src_emb(src) * self._esc))
        m3 = mask.unsqueeze(1)                                                          # [B,1,S]
        for layer in self.enc_layers:
            x = layer(x, m3)
        memory = self.enc_ln(x)
        empty = src.new_zeros(src.size(0), 0)     # decoding state = token prefix, starts empty
        return memory, memory, mask, [empty]

    def _decode(self, tgt_in: torch.Tensor, memory: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        T = tgt_in.size(1)
        causal = torch.ones(T, T, dtype=torch.bool, device=tgt_in.device).tril()[None]  # [1,T,T]
        x = self.emb_drop(self.pe(self.tgt_emb(tgt_in) * self._esc))
        sm = mask.unsqueeze(1)
        for layer in self.dec_layers:
            x = layer(x, memory, sm, causal)
        return self.output_layer(self.dec_ln(x))                                         # [B,T,V]

    def forward(self, src, src_len, tgt_in):
        memory, _, mask, _ = self.encode(src, src_len)
        return self._decode(tgt_in, memory, mask)

    def decode_step(self, y_prev, attn_prev, states: List[torch.Tensor], memory, keys, mask):
        prefix = torch.cat([states[0], y_prev[:, None]], 1)
        logits = self._decode(prefix, memory, mask)[:, -1]
        return logits, attn_prev, [prefix], None

    @staticmethod
    def loss(logits, tgt_out, tgt_len, label_smoothing: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor]:
        """Same as AttnSeq2Seq.loss == JoeyNMT XentLoss(reduction=sum) / batch size (normalization=batch)."""
        from slp.text2gloss.model import AttnSeq2Seq
        return AttnSeq2Seq.loss(logits, tgt_out, tgt_len, label_smoothing)
