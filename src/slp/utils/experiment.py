"""Experiment bookkeeping: seeds, hardware/env capture, registry, manifests."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import random
import signal
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
# Large files (data, checkpoints, experiment outputs) live under $SLP_SCRATCH;
# without it, a git-ignored ./scratch folder in the repository is used.
SCRATCH_ROOT = Path(os.environ.get("SLP_SCRATCH", str(PROJECT_ROOT / "scratch"))).expanduser()
REGISTRY = PROJECT_ROOT / "experiments" / "registry.jsonl"


def now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def source_hash() -> str:
    """sha256 over all project source files (version tracking without git)."""
    h = hashlib.sha256()
    for p in sorted((PROJECT_ROOT / "src").rglob("*.py")):
        h.update(str(p.relative_to(PROJECT_ROOT)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def hardware_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["torch_cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    except ImportError:
        pass
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
        info["nvidia_smi_L"] = out.stdout.strip()
    except Exception:
        pass
    return info


def append_registry(entry: Dict[str, Any], registry: Path = REGISTRY) -> None:
    registry.parent.mkdir(parents=True, exist_ok=True)
    with open(registry, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


class StopFlag:
    """Set by SIGTERM/SIGUSR1 (Slurm pre-timeout signal) so loops can checkpoint & exit."""

    def __init__(self) -> None:
        self.stop = False
        for s in (signal.SIGTERM, getattr(signal, "SIGUSR1", None)):
            if s is None:
                continue
            try:
                signal.signal(s, self._handler)
            except (ValueError, OSError):
                pass

    def _handler(self, signum, frame) -> None:  # noqa: ARG002
        print(f"[signal] received {signum}; will checkpoint and exit", flush=True)
        self.stop = True


def _expand_scratch(value: Any) -> Any:
    """Replace ``${SLP_SCRATCH}`` in config strings with :data:`SCRATCH_ROOT`."""
    if isinstance(value, str):
        return value.replace("${SLP_SCRATCH}", str(SCRATCH_ROOT))
    if isinstance(value, dict):
        return {k: _expand_scratch(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_scratch(v) for v in value]
    return value


def load_yaml(path: str | Path) -> Dict[str, Any]:
    import yaml
    with open(path, encoding="utf-8") as f:
        return _expand_scratch(yaml.safe_load(f))


def deep_update(base: Dict[str, Any], upd: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def parse_overrides(pairs) -> Dict[str, Any]:
    """``a.b=3`` style CLI overrides -> nested dict (values YAML-parsed)."""
    import yaml
    out: Dict[str, Any] = {}
    for p in pairs or []:
        k, v = p.split("=", 1)
        cur = out
        ks = k.split(".")
        for kk in ks[:-1]:
            cur = cur.setdefault(kk, {})
        cur[ks[-1]] = yaml.safe_load(v)
    return out


def load_config(path: str | Path, overrides=None) -> Dict[str, Any]:
    cfg = load_yaml(path)
    if "inherit" in cfg:
        parent = load_config(Path(path).parent / cfg.pop("inherit"))
        cfg = deep_update(parent, cfg)
    return deep_update(cfg, parse_overrides(overrides))
