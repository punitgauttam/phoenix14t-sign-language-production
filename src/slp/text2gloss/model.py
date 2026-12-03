"""Attention-based RNN encoder-decoder (Stoll et al. 2018, Sec. 3.1 / 4.2).

Paper (category A): encoder & decoder of 4 layers x 1000 GRUs, Luong attention,
cross-entropy training, beam-search decoding, dropout 0.2 on GRUs.

Implementation semantics (category B -- tf-nmt tf-1.2 + TF 1.3 tf.contrib.seq2seq):
  * Embedding size == num_units; separate source/target embeddings.
  * ``tf.contrib.rnn.GRUCell`` formulation (reset gate applied *before* the
    candidate matmul, gate bias initialised to 1.0, candidate bias to 0.0):
        [r, u] = sigmoid(W_g [x, h] + b_g)
        c      = tanh(W_c [x, r*h] + b_c)
        h'     = u*h + (1-u)*c
    (PyTorch's cuDNN GRU applies r *after* the matmul -- a different function;
    selectable with ``cell_type="torch"`` as a clearly labelled variant.)
  * ``DropoutWrapper(input_keep_prob=1-dropout)`` on the input of every layer,
    fresh mask every time step, train mode only.
  * Optional ``ResidualWrapper`` on layers 2..L (tf-nmt: num_residual_layers = L-1).
  * Uni-directional encoder (tf-nmt ``encoder_type=uni`` default).
  * Decoder = ``AttentionWrapper(MultiRNNCell)`` with ``LuongAttention``:
        keys      = W_mem * memory  (no bias), memory masked beyond length
        score     = h_top . keys    (multiplicative "general" score, unscaled)
        alpha     = softmax(score)  (padding masked with -inf)
        context   = alpha . memory
        attention = W_att [h_top, context]  (no bias, *no tanh* in TF 1.3)
    ``output_attention=True``; input feeding: next-step cell input is
    concat(embedding, previous attention); initial attention = 0.
  * ``pass_hidden_state=True``: decoder initial cell state = encoder final state.
  * Output projection: Dense(V_tgt, use_bias=False) on the attention vector.
  * Loss: sum of token cross-entropies / batch size.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Seq2SeqConfig:
    src_vocab_size: int
    tgt_vocab_size: int
    num_units: int = 1000
    num_layers: int = 4
    dropout: float = 0.2
    residual: bool = False
    cell_type: str = "tf"            # "tf" (faithful) | "torch" (cuDNN-style variant)
    attention: str = "luong"         # "luong" | "scaled_luong"
    attention_tanh: bool = False     # TF 1.3 AttentionWrapper has no tanh (faithful=False)
    init_op: str = "glorot_normal"   # NSLT fork default; tf-nmt default is "uniform"
    init_weight: float = 0.1
    encoder_type: str = "uni"        # "uni" (tf-nmt default) | "bi" (tf-nmt: num_layers/2 fw + bw stacks)


# ------------------------------------------------------------------ initialisers

def _glorot_normal_tf(t: torch.Tensor) -> None:
    """TF1.x keras glorot_normal: truncated normal (+-2 sd), sd = sqrt(2/(fan_in+fan_out))."""
    fan_in, fan_out = (t.shape[0], t.shape[1]) if t.dim() == 2 else (t.numel(), t.numel())
    sd = math.sqrt(2.0 / (fan_in + fan_out))
    with torch.no_grad():
        nn.init.trunc_normal_(t, 0.0, sd, -2 * sd, 2 * sd)


def init_weight_(t: torch.Tensor, cfg: Seq2SeqConfig) -> None:
    if cfg.init_op == "uniform":
        nn.init.uniform_(t, -cfg.init_weight, cfg.init_weight)
    elif cfg.init_op == "glorot_normal":
        _glorot_normal_tf(t)
    elif cfg.init_op == "glorot_uniform":
        with torch.no_grad():
            fi, fo = t.shape[0], t.shape[1]
            a = math.sqrt(6.0 / (fi + fo))
            t.uniform_(-a, a)
    else:
        raise ValueError(cfg.init_op)


# ------------------------------------------------------------------------ cells

class TFGRUCell(nn.Module):
    """tf.contrib.rnn.GRUCell (TF 1.3).  Kernels stored TF-style [in+H, out]."""

    def __init__(self, input_size: int, hidden: int):
        super().__init__()
        self.hidden = hidden
        self.gate_kernel = nn.Parameter(torch.empty(input_size + hidden, 2 * hidden))
        self.gate_bias = nn.Parameter(torch.ones(2 * hidden))
        self.cand_kernel = nn.Parameter(torch.empty(input_size + hidden, hidden))
        self.cand_bias = nn.Parameter(torch.zeros(hidden))

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        H = self.hidden
        ri = self.gate_kernel.shape[0] - H
        # split matmul avoids materialising the concat
        g = torch.sigmoid(x @ self.gate_kernel[:ri] + h @ self.gate_kernel[ri:] + self.gate_bias)
        r, u = g[:, :H], g[:, H:]
        c = torch.tanh(x @ self.cand_kernel[:ri] + (r * h) @ self.cand_kernel[ri:] + self.cand_bias)
        return u * h + (1.0 - u) * c


class TorchGRUCell(nn.Module):
    """Variant (not faithful): PyTorch/cuDNN GRU formulation."""

    def __init__(self, input_size: int, hidden: int):
        super().__init__()
        self.cell = nn.GRUCell(input_size, hidden)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return self.cell(x, h)


class StackedGRU(nn.Module):
    """MultiRNNCell of (Residual(Dropout(GRU)))."""

    def __init__(self, input_size: int, cfg: Seq2SeqConfig):
        super().__init__()
        Cell = TFGRUCell if cfg.cell_type == "tf" else TorchGRUCell
        self.layers = nn.ModuleList()
        for i in range(cfg.num_layers):
            self.layers.append(Cell(input_size if i == 0 else cfg.num_units, cfg.num_units))
        self.dropout = cfg.dropout
        n_res = cfg.num_layers - 1 if cfg.residual else 0
        self.residual = [i >= cfg.num_layers - n_res for i in range(cfg.num_layers)]

    def forward(self, x: torch.Tensor, states: List[torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        new_states = []
        inp = x
        for i, cell in enumerate(self.layers):
            xin = F.dropout(inp, self.dropout, self.training) if self.dropout > 0 else inp
            h = cell(xin, states[i])
            new_states.append(h)
            out = h + inp if self.residual[i] else h   # ResidualWrapper adds the *undropped* input
            inp = out
        return inp, new_states


# ------------------------------------------------------------------------- model

class AttnSeq2Seq(nn.Module):
    def __init__(self, cfg: Seq2SeqConfig):
        super().__init__()
        self.cfg = cfg
        U = cfg.num_units
        self.emb_enc = nn.Parameter(torch.empty(cfg.src_vocab_size, U))
        self.emb_dec = nn.Parameter(torch.empty(cfg.tgt_vocab_size, U))
        if cfg.encoder_type == "uni":
            self.encoder = StackedGRU(U, cfg)
            M = U
        elif cfg.encoder_type == "bi":
            if cfg.num_layers % 2:
                raise ValueError("bi encoder needs an even num_layers")
            from dataclasses import replace
            half = replace(cfg, num_layers=cfg.num_layers // 2)
            self.encoder_fw = StackedGRU(U, half)
            self.encoder_bw = StackedGRU(U, half)
            M = 2 * U
        else:
            raise ValueError(cfg.encoder_type)
        self.mem_dim = M
        self.decoder = StackedGRU(2 * U, cfg)            # input feeding: [emb; attention]
        self.memory_layer = nn.Parameter(torch.empty(M, U))
        self.attention_layer = nn.Parameter(torch.empty(U + M, U))
        self.output_layer = nn.Parameter(torch.empty(U, cfg.tgt_vocab_size))
        if cfg.attention == "scaled_luong":
            self.attn_g = nn.Parameter(torch.ones(()))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for name, p in self.named_parameters():
            if name.endswith("gate_bias"):
                nn.init.ones_(p)                 # TF GRUCell gates: constant 1.0
            elif name.endswith("attn_g"):
                nn.init.ones_(p)
            elif p.dim() == 1:
                nn.init.zeros_(p)                # candidate bias / torch-cell biases
            else:
                init_weight_(p, self.cfg)

    # -- encoder ---------------------------------------------------------------
    def _run(self, stack: "StackedGRU", emb: torch.Tensor, mask: torch.Tensor, n_layers: int):
        B, S, _ = emb.shape
        U = self.cfg.num_units
        states = [emb.new_zeros(B, U) for _ in range(n_layers)]
        outs = []
        for t in range(S):
            o, ns = stack(emb[:, t], states)
            m = mask[:, t:t + 1].to(o.dtype)
            states = [m * n + (1 - m) * s for n, s in zip(ns, states)]
            outs.append(o * m)
        return torch.stack(outs, 1), states

    def encode(self, src: torch.Tensor, src_len: torch.Tensor):
        """dynamic_rnn semantics: outputs zeroed past length, state frozen at length."""
        B, S = src.shape
        emb = F.embedding(src, self.emb_enc)
        mask = (torch.arange(S, device=src.device)[None, :] < src_len[:, None])  # [B,S]
        if self.cfg.encoder_type == "uni":
            memory, states = self._run(self.encoder, emb, mask, self.cfg.num_layers)
        else:
            # bidirectional_dynamic_rnn: bw stack reads each sequence reversed within its length
            L2 = self.cfg.num_layers // 2
            pos = torch.arange(S, device=src.device)[None, :].expand(B, -1)
            rev = torch.where(mask, src_len[:, None] - 1 - pos, pos)          # [B,S]
            out_f, st_f = self._run(self.encoder_fw, emb, mask, L2)
            emb_r = emb.gather(1, rev[..., None].expand(-1, -1, emb.shape[-1]))
            out_b, st_b = self._run(self.encoder_bw, emb_r, mask, L2)
            out_b = out_b.gather(1, rev[..., None].expand(-1, -1, out_b.shape[-1]))
            memory = torch.cat([out_f, out_b], -1)
            # tf-nmt: encoder_state = (fw_0, bw_0, fw_1, bw_1, ...) for num_bi_layers > 1
            states = []
            for i in range(L2):
                states += [st_f[i], st_b[i]]
        keys = memory @ self.memory_layer                    # [B,S,U]
        return memory, keys, mask, states

    # -- one decoder step ------------------------------------------------------
    def decode_step(self, y_prev: torch.Tensor, attn_prev: torch.Tensor, states: List[torch.Tensor],
                    memory: torch.Tensor, keys: torch.Tensor, mask: torch.Tensor):
        emb = F.embedding(y_prev, self.emb_dec)
        h, states = self.decoder(torch.cat([emb, attn_prev], -1), states)
        score = torch.bmm(keys, h.unsqueeze(-1)).squeeze(-1)       # [B,S]
        if self.cfg.attention == "scaled_luong":
            score = score * self.attn_g
        score = score.masked_fill(~mask, float("-inf"))
        alpha = torch.softmax(score, -1)
        ctx = torch.bmm(alpha.unsqueeze(1), memory).squeeze(1)
        attn = torch.cat([h, ctx], -1) @ self.attention_layer
        if self.cfg.attention_tanh:
            attn = torch.tanh(attn)
        logits = attn @ self.output_layer
        return logits, attn, states, alpha

    def forward(self, src, src_len, tgt_in):
        memory, keys, mask, states = self.encode(src, src_len)
        B, T = tgt_in.shape
        attn = memory.new_zeros(B, self.cfg.num_units)
        logits = []
        for t in range(T):
            lg, attn, states, _ = self.decode_step(tgt_in[:, t], attn, states, memory, keys, mask)
            logits.append(lg)
        return torch.stack(logits, 1)                        # [B,T,V]

    @staticmethod
    def loss(logits: torch.Tensor, tgt_out: torch.Tensor, tgt_len: torch.Tensor,
             label_smoothing: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor]:
        """tf-nmt: sum(crossent * mask) / batch_size.  Returns (loss, n_tokens)."""
        B, T, V = logits.shape
        mask = (torch.arange(T, device=logits.device)[None, :] < tgt_len[:, None]).float()
        ce = F.cross_entropy(logits.reshape(-1, V), tgt_out.reshape(-1), reduction="none",
                             label_smoothing=label_smoothing).view(B, T)
        return (ce * mask).sum() / B, mask.sum()
