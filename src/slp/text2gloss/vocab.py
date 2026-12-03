"""Vocabulary handling mirroring tf-nmt ``utils/vocab_utils.py``.

tf-nmt expects a vocab file with one token per line whose first three entries
are ``<unk>``, ``<s>``, ``</s>`` (``check_vocab``); out-of-vocabulary tokens map
to ``<unk>`` (id 0, ``UNK_ID``).  The NSLT ``phoenix2014T.vocab.{de,gloss}``
files follow exactly this layout.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Iterable, List, Sequence

UNK, SOS, EOS = "<unk>", "<s>", "</s>"
UNK_ID = 0


class Vocab:
    def __init__(self, tokens: Sequence[str]):
        if list(tokens[:3]) != [UNK, SOS, EOS]:
            raise ValueError(f"vocab must start with {UNK},{SOS},{EOS}; got {tokens[:3]}")
        if len(set(tokens)) != len(tokens):
            raise ValueError("duplicate tokens in vocab")
        self.itos: List[str] = list(tokens)
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.unk_id, self.sos_id, self.eos_id = 0, 1, 2

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, toks: Iterable[str]) -> List[int]:
        return [self.stoi.get(t, UNK_ID) for t in toks]

    def decode(self, ids: Iterable[int], strip_eos: bool = True) -> List[str]:
        out = []
        for i in ids:
            if strip_eos and i == self.eos_id:
                break
            out.append(self.itos[i])
        return out

    @classmethod
    def from_file(cls, path: str | Path) -> "Vocab":
        with open(path, encoding="utf-8") as f:
            toks = [l.rstrip("\n") for l in f if l.rstrip("\n") != ""]
        return cls(toks)

    @classmethod
    def build(cls, sentences: Iterable[Sequence[str]], min_freq: int = 1) -> "Vocab":
        c: Counter = Counter(t for s in sentences for t in s)
        toks = sorted(t for t, n in c.items() if n >= min_freq and t not in (UNK, SOS, EOS))
        return cls([UNK, SOS, EOS] + toks)

    def save(self, path: str | Path) -> None:
        Path(path).write_text("\n".join(self.itos) + "\n", encoding="utf-8")
