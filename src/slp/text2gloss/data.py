"""Parallel text/gloss data pipeline mirroring tf-nmt ``utils/iterator_utils.py``.

Training (``get_iterator``): split on whitespace, drop pairs with an empty side,
truncate source to ``src_max_len`` and target to ``tgt_max_len`` (default 50),
optionally reverse the source, ``target_input = <s> + y``,
``target_output = y + </s>``.  Shuffled every epoch.
Inference (``get_infer_iterator``): source tokens (+ optional reversal), file order.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

import torch

from .vocab import Vocab


def read_lines(path: str | Path) -> List[str]:
    with open(path, encoding="utf-8") as f:
        return [l.rstrip("\n") for l in f]


def tokenize(line: str) -> List[str]:
    # tf.string_split with default delimiter " " drops empty tokens == str.split(" ") w/o empties
    return [t for t in line.strip().split(" ") if t]


@dataclass
class Batch:
    src: torch.Tensor          # [B, S] long, padded with 0 (masked)
    src_len: torch.Tensor      # [B]
    tgt_in: torch.Tensor       # [B, T]
    tgt_out: torch.Tensor      # [B, T]
    tgt_len: torch.Tensor      # [B]

    def to(self, device: torch.device) -> "Batch":
        return Batch(*(t.to(device, non_blocking=True) for t in
                       (self.src, self.src_len, self.tgt_in, self.tgt_out, self.tgt_len)))


class ParallelCorpus:
    def __init__(self, src_lines: Sequence[str], tgt_lines: Sequence[str],
                 src_vocab: Vocab, tgt_vocab: Vocab, src_max_len: Optional[int] = 50,
                 tgt_max_len: Optional[int] = 50, source_reverse: bool = False):
        if len(src_lines) != len(tgt_lines):
            raise ValueError("source/target line count mismatch")
        self.src_vocab, self.tgt_vocab = src_vocab, tgt_vocab
        self.examples: List[Tuple[List[int], List[int]]] = []
        for s, t in zip(src_lines, tgt_lines):
            st, tt = tokenize(s), tokenize(t)
            if not st or not tt:
                continue
            if src_max_len:
                st = st[:src_max_len]
            if tgt_max_len:
                tt = tt[:tgt_max_len]
            if source_reverse:
                st = st[::-1]
            self.examples.append((src_vocab.encode(st), tgt_vocab.encode(tt)))

    def __len__(self) -> int:
        return len(self.examples)

    def batches(self, batch_size: int, shuffle: bool, rng: Optional[random.Random] = None
                ) -> Iterator[Batch]:
        idx = list(range(len(self.examples)))
        if shuffle:
            (rng or random).shuffle(idx)
        for i in range(0, len(idx), batch_size):
            yield self.collate([self.examples[j] for j in idx[i:i + batch_size]])

    def collate(self, exs: Sequence[Tuple[List[int], List[int]]]) -> Batch:
        sos, eos = self.tgt_vocab.sos_id, self.tgt_vocab.eos_id
        B = len(exs)
        S = max(len(s) for s, _ in exs)
        T = max(len(t) for _, t in exs) + 1
        src = torch.zeros(B, S, dtype=torch.long)
        tin = torch.full((B, T), eos, dtype=torch.long)   # tf-nmt pads targets with eos
        tout = torch.full((B, T), eos, dtype=torch.long)
        sl = torch.tensor([len(s) for s, _ in exs])
        tl = torch.tensor([len(t) + 1 for _, t in exs])
        for b, (s, t) in enumerate(exs):
            src[b, :len(s)] = torch.tensor(s)
            tin[b, :len(t) + 1] = torch.tensor([sos] + t)
            tout[b, :len(t) + 1] = torch.tensor(t + [eos])
        return Batch(src, sl, tin, tout, tl)


def encode_sources(lines: Sequence[str], vocab: Vocab, source_reverse: bool = False,
                   src_max_len: Optional[int] = None) -> List[List[int]]:
    out = []
    for l in lines:
        t = tokenize(l)
        if src_max_len:
            t = t[:src_max_len]
        if source_reverse:
            t = t[::-1]
        out.append(vocab.encode(t))
    return out
