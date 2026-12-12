"""RWTH-PHOENIX-Weather 2014 T access.

Release layout (verified after extraction, see docs/DATASET.md):
  PHOENIX-2014-T/annotations/manual/PHOENIX-2014-T.{train,dev,test}.corpus.csv
      '|'-separated: name|video|start|end|speaker|orth|translation
  PHOENIX-2014-T/features/fullFrame-210x260px/{split}/{name}/images%04d.png
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from slp.utils.experiment import SCRATCH_ROOT

SPLITS = ("train", "dev", "test")
DEFAULT_ROOT = SCRATCH_ROOT / "data/phoenix14t/PHOENIX-2014-T-release-v3/PHOENIX-2014-T"


@dataclass
class Sample:
    name: str
    split: str
    speaker: str
    orth: str          # gloss sequence
    translation: str   # German text
    frame_dir: Path

    @property
    def glosses(self) -> List[str]:
        return self.orth.split()

    def frames(self) -> List[Path]:
        return sorted(self.frame_dir.glob("*.png"))


def find_root(base: Path) -> Path:
    """Locate the PHOENIX-2014-T directory below ``base``."""
    for p in [base, *base.rglob("PHOENIX-2014-T")]:
        if (p / "annotations" / "manual").is_dir():
            return p
    raise FileNotFoundError(f"PHOENIX-2014-T not found below {base}")


def load_split(root: Path, split: str) -> List[Sample]:
    ann = root / "annotations" / "manual" / f"PHOENIX-2014-T.{split}.corpus.csv"
    out = []
    with open(ann, encoding="utf-8") as f:
        rd = csv.DictReader(f, delimiter="|")
        for r in rd:
            out.append(Sample(r["name"], split, r["speaker"], r["orth"].strip(),
                              r["translation"].strip(),
                              root / "features" / "fullFrame-210x260px" / split / r["name"]))
    return out


def load_all(root: Optional[Path] = None) -> Dict[str, List[Sample]]:
    root = root or DEFAULT_ROOT
    return {s: load_split(root, s) for s in SPLITS}
