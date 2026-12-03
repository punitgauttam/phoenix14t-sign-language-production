"""SEM-1 inference adapter; preprocessing and beam search reuse the project pipeline."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from slp.text2gloss.beam import beam_search
from slp.text2gloss.train import build, build_model
from slp.text2gloss.vocab import Vocab
from slp.utils.experiment import SCRATCH_ROOT, load_config

from .input_utils import validate_source_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEM1_EXP_ID = "T2G-Saunders-Symbolic-20261203-escale-do0.3"
SEM1_OVERRIDES = ("model.emb_scale=true", "model.dropout=0.3")


@dataclass
class SEM1Runtime:
    model: Any
    src_vocab: Vocab
    tgt_vocab: Vocab
    device: torch.device
    checkpoint_path: Path
    source_max_tokens: int


def configured_paths() -> tuple[Path, Path]:
    """Return config/checkpoint paths; environment variables support local/HPC layouts."""
    # Match the project's own SCRATCH_ROOT convention; a generic SCRATCH variable may
    # refer to an unrelated quota or mount on a cluster.
    scratch = Path(os.environ.get("SLP_SCRATCH", str(SCRATCH_ROOT))).expanduser()
    config_path = Path(os.environ.get(
        "SEM1_CONFIG", PROJECT_ROOT / "configs/text2gloss/saunders_symbolic.yaml"
    )).expanduser()
    checkpoint_path = Path(os.environ.get(
        "SEM1_CHECKPOINT",
        scratch / "experiments/text2gloss" / SEM1_EXP_ID / "best.pt",
    )).expanduser()
    return config_path, checkpoint_path


def load_sem1(config_path: str | Path, checkpoint_path: str | Path,
              device_name: str = "auto") -> SEM1Runtime:
    """Load the selected SEM-1 best checkpoint without touching training/evaluation outputs."""
    config_path, checkpoint_path = Path(config_path), Path(checkpoint_path)
    if not config_path.is_file():
        raise FileNotFoundError("SEM-1 configuration file is unavailable.")
    if not checkpoint_path.is_file():
        raise FileNotFoundError("SEM-1 checkpoint is unavailable.")

    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available()
                          else "cpu" if device_name == "auto" else device_name)
    cfg = load_config(config_path, list(SEM1_OVERRIDES))
    src_vocab, tgt_vocab, model_config = build(cfg)
    model = build_model(model_config).to(device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "model" not in checkpoint:
        raise ValueError("Checkpoint does not contain the expected model weights.")
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return SEM1Runtime(
        model=model,
        src_vocab=src_vocab,
        tgt_vocab=tgt_vocab,
        device=device,
        checkpoint_path=checkpoint_path,
        source_max_tokens=int(cfg["data"].get("src_max_len") or 50),
    )


def predict_gloss(runtime: SEM1Runtime, raw_text: str, beam_width: int = 3,
                  length_penalty: float = 1.0, max_decode_tokens: int | None = None
                  ) -> dict[str, Any]:
    """Run one sentence through the project's tokenizer, vocabulary and TF-style beam search."""
    checked = validate_source_text(raw_text, runtime.source_max_tokens)
    if checked.error:
        raise ValueError(checked.error)
    src_ids = runtime.src_vocab.encode(checked.tokens)  # same UNK handling as project inference
    default_max = int(round(2.0 * max(len(src_ids), 1)))
    decode_limit = max_decode_tokens if max_decode_tokens is not None else default_max
    if not 1 <= int(beam_width) <= 10:
        raise ValueError("Beam width must be between 1 and 10.")
    if not 0 <= float(length_penalty) <= 2:
        raise ValueError("Length penalty must be between 0 and 2.")
    if not 1 <= int(decode_limit) <= 100:
        raise ValueError("Maximum decoding length must be between 1 and 100 tokens.")

    started = time.perf_counter()
    output_ids = beam_search(
        runtime.model,
        src_ids,
        runtime.tgt_vocab.sos_id,
        runtime.tgt_vocab.eos_id,
        beam_width=int(beam_width),
        length_penalty_weight=float(length_penalty),
        max_len=int(decode_limit),
        device=runtime.device,
    )
    elapsed = time.perf_counter() - started
    tokens = runtime.tgt_vocab.decode(output_ids)
    return {
        "source_text": checked.text,
        "source_tokens": checked.tokens,
        "unknown_source_tokens": tuple(t for t in checked.tokens if t not in runtime.src_vocab.stoi),
        "gloss_tokens": tuple(tokens),
        "gloss_text": " ".join(tokens),
        "inference_seconds": elapsed,
        "beam_width": int(beam_width),
        "length_penalty": float(length_penalty),
        "max_decode_tokens": int(decode_limit),
        "used_default_decode_limit": max_decode_tokens is None,
        "checkpoint_path": str(runtime.checkpoint_path),
        "device": str(runtime.device),
    }
