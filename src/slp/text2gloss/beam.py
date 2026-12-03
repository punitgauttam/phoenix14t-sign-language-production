"""Decoding: greedy and TF-1.3-``BeamSearchDecoder``-equivalent beam search.

Semantics reproduced (category B, tf.contrib.seq2seq TF 1.3):
  * step 0 expands only beam 0;
  * finished beams may only emit ``</s>`` with log-prob 0 (score frozen) and keep
    competing in the top-k;
  * scores are accumulated log-probs divided by the GNMT length penalty
    ``((5 + len) / 6) ** alpha`` (alpha = ``length_penalty_weight``, 0 => none);
  * stop when all beams finished or after ``maximum_iterations`` steps, where
    tf-nmt uses ``round(2 * max_source_length_in_batch)``;
  * the returned hypothesis is beam 0 of the final step (highest score).
"""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn.functional as F

from .model import AttnSeq2Seq


def _length_penalty(lengths: torch.Tensor, alpha: float) -> torch.Tensor:
    if alpha == 0.0:
        return torch.ones_like(lengths, dtype=torch.float)
    return ((5.0 + lengths.float()) / 6.0) ** alpha


@torch.no_grad()
def beam_search(model: AttnSeq2Seq, src_ids: List[int], sos_id: int, eos_id: int,
                beam_width: int = 3, length_penalty_weight: float = 0.0,
                max_len: Optional[int] = None, device: Optional[torch.device] = None) -> List[int]:
    device = device or next(model.parameters()).device
    if len(src_ids) == 0:
        src_ids = [0]
    src = torch.tensor([src_ids], device=device)
    sl = torch.tensor([len(src_ids)], device=device)
    memory, keys, mask, states = model.encode(src, sl)
    K = beam_width
    max_len = max_len if max_len is not None else int(round(2.0 * len(src_ids)))
    memory, keys, mask = memory.expand(K, -1, -1), keys.expand(K, -1, -1), mask.expand(K, -1)
    states = [s.expand(K, -1).contiguous() for s in states]
    attn = memory.new_zeros(K, model.cfg.num_units)
    y = torch.full((K,), sos_id, device=device, dtype=torch.long)
    beam_scores = torch.zeros(K, device=device)
    finished = torch.zeros(K, dtype=torch.bool, device=device)
    lengths = torch.zeros(K, dtype=torch.long, device=device)
    history: List[torch.Tensor] = []   # tokens per step  [K]
    parents: List[torch.Tensor] = []   # parent beam per step
    for t in range(max_len):
        logits, attn, states, _ = model.decode_step(y, attn, states, memory, keys, mask)
        logp = F.log_softmax(logits, -1)                         # [K,V]
        V = logp.shape[-1]
        if finished.any():
            fin_row = torch.full((V,), float("-inf"), device=device)
            fin_row[eos_id] = 0.0
            logp = torch.where(finished[:, None], fin_row[None, :], logp)
        total = beam_scores[:, None] + logp                      # [K,V]
        new_len = lengths[:, None] + (~finished)[:, None].long()  # [K,1]
        scores = total / _length_penalty(new_len.expand(-1, V), length_penalty_weight)
        flat = scores[0] if t == 0 else scores.reshape(-1)
        k = min(K, flat.numel())
        top_scores, top_idx = flat.topk(k)
        if k < K:  # more beams than candidates: pad with dead (-inf) beams
            top_idx = torch.cat([top_idx, top_idx[:1].expand(K - k)])
        if t == 0:
            par = torch.zeros(K, dtype=torch.long, device=device)
            tok = top_idx
        else:
            par = top_idx // V
            tok = top_idx % V
        beam_scores = total[par, tok]
        if k < K:
            beam_scores = beam_scores.clone()
            beam_scores[k:] = float("-inf")
        lengths = new_len.squeeze(1)[par]
        finished = finished[par] | (tok == eos_id)
        states = [s[par] for s in states]
        attn = attn[par]
        y = tok
        history.append(tok); parents.append(par)
        if bool(finished.all()):
            break
    # gather_tree for beam 0
    out: List[int] = []
    b = 0
    for t in range(len(history) - 1, -1, -1):
        out.append(int(history[t][b]))
        b = int(parents[t][b])
    out.reverse()
    if eos_id in out:
        out = out[:out.index(eos_id)]
    return out


@torch.no_grad()
def greedy(model: AttnSeq2Seq, src_ids: List[int], sos_id: int, eos_id: int,
           max_len: Optional[int] = None, device: Optional[torch.device] = None) -> List[int]:
    return beam_search(model, src_ids, sos_id, eos_id, beam_width=1, max_len=max_len, device=device)


@torch.no_grad()
def translate_corpus(model: AttnSeq2Seq, srcs: List[List[int]], sos_id: int, eos_id: int,
                     beam_width: int = 3, length_penalty_weight: float = 0.0,
                     infer_batch_size: int = 32) -> List[List[int]]:
    """tf-nmt computes max iterations from the *batch* max source length
    (``infer_batch_size`` consecutive sentences); we replicate that."""
    was_training = model.training
    model.eval()
    outs = []
    for i in range(0, len(srcs), infer_batch_size):
        chunk = srcs[i:i + infer_batch_size]
        ml = int(round(2.0 * max(max(len(s), 1) for s in chunk)))
        for s in chunk:
            outs.append(beam_search(model, s, sos_id, eos_id, beam_width, length_penalty_weight, ml))
    model.train(was_training)
    return outs
