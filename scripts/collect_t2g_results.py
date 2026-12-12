#!/usr/bin/env python
"""Collect every Text2Gloss run under S/experiments/text2gloss into one table (read-only).

  python scripts/collect_t2g_results.py [--md reports/data/t2g_results.md] [--json reports/data/t2g_results.json]

Numbers come only from each run's train_log.jsonl / summary.json / meta.json, never typed by hand.
Test metrics are shown only if a test_eval_*.metrics.json exists (final models only).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("SLP_SCRATCH", Path(__file__).resolve().parents[1] / "scratch")) / "experiments" / "text2gloss"
PAPER = {"dev_bleu4": 16.34, "test_bleu4": 15.26}
PROJECT_NAMES = {
    "T2G-Saunders-Symbolic-20261203": "SEM-pilot",
    "T2G-Saunders-Symbolic-20261203-escale-do0.3": "SEM-1",
    "T2G-Saunders-Symbolic-20261203-escale-ls0.1": "SEM-2",
}


def load(exp: Path):
    meta = json.loads((exp / "meta.json").read_text(encoding="utf-8")) if (exp / "meta.json").exists() else {}
    hist, train = [], []
    if (exp / "train_log.jsonl").exists():
        for l in open(exp / "train_log.jsonl", encoding="utf-8"):
            r = json.loads(l)
            (hist if "dev" in r else train if "train_ppl" in r else []).append(r)
    summ = json.loads((exp / "summary.json").read_text(encoding="utf-8")) if (exp / "summary.json").exists() else None
    best = max(hist, key=lambda r: r["dev"]["bleu4"]) if hist else None
    tests = sorted(glob.glob(str(exp / "test_eval_*.metrics.json")))
    test = json.loads(Path(tests[-1]).read_text(encoding="utf-8"))["metrics"] if tests else None
    cfg = meta.get("config", {})
    tr = cfg.get("train", {})
    model = cfg.get("model", {})
    if model.get("arch") == "transformer":
        architecture = f"Transformer {model.get('num_layers')}L/{model.get('num_heads')}h/{model.get('hidden_size')}d"
    else:
        architecture = f"GRU {model.get('num_layers')}x{model.get('num_units')}"
    return {
        "project_name": PROJECT_NAMES.get(exp.name, ""), "exp_id": exp.name,
        "architecture": architecture,
        "status": "done" if summ else ("running/partial" if hist or train else "empty"),
        "train_tgt": Path(cfg.get("data", {}).get("train_tgt", "?")).parent.name,
        "batch": tr.get("batch_size"), "lr": tr.get("lr"), "dropout": model.get("dropout"),
        "layers_units": architecture,
        "n_evals": len(hist), "last_epoch": hist[-1]["epoch"] if hist else None,
        "last_train_ppl": train[-1]["train_ppl"] if train else None,
        "best_dev_bleu4": best["dev"]["bleu4"] if best else None, "best_epoch": best["epoch"] if best else None,
        "best_dev": best["dev"] if best else None, "test": test,
        "early_stopped": (summ or {}).get("early_stopped"), "slurm_job": meta.get("hardware", {}).get("slurm_job_id"),
        "source_hash": meta.get("source_hash"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default=None); ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rows = [load(p) for p in sorted(ROOT.iterdir()) if p.is_dir() and p.name.startswith("T2G-")]
    f = lambda x, d=2: "–" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))
    lines = ["| project name | experiment ID | architecture | status | train tgt | batch | lr | drop | evals | last ep | train ppl | best dev B4 (ep) | dev B1 | dev ROUGE | len ratio | test B4 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        d = r["best_dev"] or {}
        lines.append(f"| {r['project_name'] or '—'} | {r['exp_id']} | {r['architecture']} | {r['status']} | {r['train_tgt']} | {r['batch']} | {r['lr']} | {r['dropout']} | "
                     f"{r['n_evals']} | {f(r['last_epoch'],1)} | {f(r['last_train_ppl'],1)} | "
                     f"**{f(r['best_dev_bleu4'])}** ({f(r['best_epoch'],0)}) | {f(d.get('bleu1'))} | "
                     f"{f(d.get('rougeL_tfnmt'))} | {f(d.get('len_ratio'))} | {f((r['test'] or {}).get('bleu4'))} |")
    lines.append(f"| – | *paper (Table 1)* | – | – | – | – | 1e-5 | 0.2 | – | 30 | – | *{PAPER['dev_bleu4']}* | *50.15* | *48.42* | – | *{PAPER['test_bleu4']}* |")
    md = "\n".join(lines)
    print(md)
    if a.md:
        Path(a.md).write_text(md + "\n", encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
