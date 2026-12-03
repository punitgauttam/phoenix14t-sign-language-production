"""Train / evaluate the Text2Gloss NMT model.

Usage:
  python -m slp.text2gloss.train --config configs/text2gloss/baseline_paper.yaml \
      --exp-id T2G-B0-s285 [--set train.seed=1 ...] [--resume]
  python -m slp.text2gloss.train --eval-only --checkpoint CKPT --split test --exp-id ...

Model selection follows tf-nmt (``best_bleu`` dir): the checkpoint with highest
*dev* BLEU-4 is kept.  The test split is decoded only with ``--split test`` in
eval-only mode, or with ``eval.final_test: true`` after training finishes
(final selected model only, never used for selection).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

from slp.evaluation.nmt_metrics import evaluate_lines
from slp.text2gloss.beam import translate_corpus
from slp.text2gloss.data import ParallelCorpus, encode_sources, read_lines
from slp.text2gloss.model import AttnSeq2Seq, Seq2SeqConfig
from slp.text2gloss.vocab import Vocab
from slp.utils.experiment import (SCRATCH_ROOT, StopFlag, append_registry, hardware_info,
                                  load_config, now, set_seed, source_hash, write_json)


def build(cfg: Dict[str, Any]):
    d = cfg["data"]
    sv = Vocab.from_file(d["src_vocab"])
    tv = Vocab.from_file(d["tgt_vocab"])
    m = dict(cfg["model"])
    if m.get("arch", "gru") == "transformer":   # Saunders et al. 2020 Symbolic Transformer
        from slp.text2gloss.transformer import TransformerConfig
        return sv, tv, TransformerConfig(src_vocab_size=len(sv), tgt_vocab_size=len(tv), **m)
    m.pop("arch", None)
    mcfg = Seq2SeqConfig(src_vocab_size=len(sv), tgt_vocab_size=len(tv), **m)
    return sv, tv, mcfg


def build_model(mcfg):
    if getattr(mcfg, "arch", "gru") == "transformer":
        from slp.text2gloss.transformer import SymbolicTransformer
        return SymbolicTransformer(mcfg)
    return AttnSeq2Seq(mcfg)


def decode_split(model, cfg, sv, tv, split: str, device) -> Dict[str, Any]:
    d = cfg["data"]
    src_lines = read_lines(d[f"{split}_src"])
    ref_lines = read_lines(d[f"{split}_tgt"])
    srcs = encode_sources(src_lines, sv, source_reverse=cfg["data"].get("source_reverse", False))
    e = cfg["eval"]
    outs = translate_corpus(model, srcs, tv.sos_id, tv.eos_id, beam_width=e["beam_width"],
                            length_penalty_weight=e.get("length_penalty_weight", 0.0),
                            infer_batch_size=e.get("infer_batch_size", 32))
    hyps = [" ".join(tv.decode(o)) for o in outs]
    metrics = evaluate_lines(hyps, ref_lines)
    from slp.evaluation.saunders_metrics import saunders_bleu   # supplementary (Saunders et al. 2020 code)
    metrics.update(saunders_bleu(hyps, ref_lines))
    return {"hyps": hyps, "metrics": metrics}


def save_ckpt(path: Path, model, opt, state: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict() if opt else None,
                "state": state, "rng": {"py": random.getstate(), "torch": torch.get_rng_state(),
                                        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}},
               tmp)
    tmp.replace(path)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides key.sub=value")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--split", default="dev", choices=["dev", "test", "train"])
    ap.add_argument("--max-steps", type=int, default=None, help="debug: stop after N steps")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    out_dir = Path(cfg.get("out_root", SCRATCH_ROOT / "experiments" / "text2gloss")) / args.exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sv, tv, mcfg = build(cfg)
    tr = cfg["train"]
    tr["lr"] = float(tr["lr"])   # YAML 1.1 parses "5e-4" (no dot) as a string
    set_seed(tr["seed"])
    model = build_model(mcfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    if args.eval_only:
        ck = torch.load(args.checkpoint or out_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        res = decode_split(model, cfg, sv, tv, args.split, device)
        tag = f"{args.split}_eval_{time.strftime('%Y%m%d-%H%M%S')}"
        (out_dir / f"{tag}.hyp").write_text("\n".join(res["hyps"]) + "\n", encoding="utf-8")
        write_json(out_dir / f"{tag}.metrics.json", {"split": args.split, "checkpoint": str(args.checkpoint or out_dir / 'best.pt'),
                                                       "ckpt_state": ck["state"], "metrics": res["metrics"], "time": now()})
        append_registry({"exp_id": args.exp_id, "kind": "text2gloss_eval", "split": args.split,
                         "checkpoint": str(args.checkpoint or out_dir / 'best.pt'), "metrics": res["metrics"],
                         "time": now(), "hardware": hardware_info(), "source_hash": source_hash()})
        print(json.dumps(res["metrics"], indent=1))
        return

    d = cfg["data"]
    train = ParallelCorpus(read_lines(d["train_src"]), read_lines(d["train_tgt"]), sv, tv,
                           d.get("src_max_len", 50), d.get("tgt_max_len", 50), d.get("source_reverse", False))
    opt = torch.optim.Adam(model.parameters(), lr=tr["lr"], betas=(0.9, 0.999), eps=1e-8)
    steps_per_epoch = math.ceil(len(train) / tr["batch_size"])
    total_steps = tr["epochs"] * steps_per_epoch
    eval_every = int(tr.get("eval_every_epochs", 1.0) * steps_per_epoch)
    state = {"step": 0, "epoch": 0, "best_dev_bleu4": -1.0, "best_step": None, "history": [],
             "start_time": now()}
    rng = random.Random(tr["seed"])
    last = out_dir / "last.pt"
    resumed = False
    if args.resume and last.exists():
        # map_location="cpu": RNG states must stay CPU ByteTensors.  map_location=cuda moved them to the
        # GPU -> "TypeError: RNG state must be a torch.ByteTensor" (B1 requeue, job 19571).
        # model/optimizer load_state_dict copy tensors onto the parameters' device themselves.
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]
        random.setstate(ck["rng"]["py"]); torch.set_rng_state(ck["rng"]["torch"].cpu())
        if ck["rng"]["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in ck["rng"]["cuda"]])
        rng.setstate(state["data_rng"]) if "data_rng" in state else None
        resumed = True
        print(f"[resume] step {state['step']} epoch {state['epoch']} lr {opt.param_groups[0]['lr']:g} "
              f"best_dev_bleu4 {state['best_dev_bleu4']:.4f}@{state['best_step']}", flush=True)
    state.setdefault("lr_base", tr["lr"]); state.setdefault("bad_evals", 0)
    if resumed and (state.get("early_stopped") or state["step"] >= total_steps) \
            and (out_dir / "summary.json").exists():
        # requeued/resubmitted after completion: do not train further or duplicate the registry entry
        print(f"[resume] {args.exp_id} already finished at step {state['step']}; nothing to do", flush=True)
        return

    meta = {"exp_id": args.exp_id, "hypothesis": cfg.get("hypothesis", ""), "config": cfg,
            "n_params": n_params, "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
            "hardware": hardware_info(), "source_hash": source_hash(), "start_time": state["start_time"],
            "dataset_split_for_selection": "dev"}
    if resumed and (out_dir / "meta.json").exists():
        # keep the original meta.json as evidence; record each resume separately
        meta.update({"resumed_at_step": state["step"], "resume_time": now()})
        write_json(out_dir / f"meta.resume-{time.strftime('%Y%m%d-%H%M%S')}.json", meta)
    else:
        write_json(out_dir / "meta.json", meta)
    warmup = int(tr.get("warmup_steps", 0))
    sched = tr.get("lr_schedule") or {}          # {type: plateau, factor, patience (evals), min_lr}
    es_pat = tr.get("early_stop_patience")       # in evaluations without dev-BLEU-4 improvement
    print(json.dumps({k: v for k, v in meta.items() if k != "config"}, indent=1, default=str), flush=True)
    log = open(out_dir / "train_log.jsonl", "a", encoding="utf-8")
    stop = StopFlag()
    model.train()
    ls = tr.get("label_smoothing", 0.0)
    t0 = time.time(); run_loss = 0.0; run_tok = 0.0; run_n = 0
    batches = None
    # rebuild the epoch iterator positioned at the current step
    while state["step"] < total_steps and not stop.stop:
        if batches is None:
            batches = train.batches(tr["batch_size"], shuffle=True, rng=rng)
            state["data_rng"] = rng.getstate()
            skip = state["step"] - state["epoch"] * steps_per_epoch
            for _ in range(skip):
                next(batches)
        try:
            b = next(batches)
        except StopIteration:
            state["epoch"] += 1
            batches = None
            continue
        b = b.to(device)
        if warmup or sched:   # opt-in; baseline configs never touch the optimizer lr
            lr_t = state["lr_base"] * (min(1.0, (state["step"] + 1) / warmup) if warmup else 1.0)
            for g in opt.param_groups:
                g["lr"] = lr_t
        logits = model(b.src, b.src_len, b.tgt_in)
        loss, ntok = model.loss(logits, b.tgt_out, b.tgt_len, ls)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tr.get("max_gradient_norm", 5.0))
        opt.step()
        state["step"] += 1
        run_loss += float(loss) * b.src.shape[0]; run_tok += float(ntok); run_n += 1
        if state["step"] % tr.get("log_every", 500) == 0:
            ppl = math.exp(min(run_loss / max(run_tok, 1), 50))
            rec = {"step": state["step"], "epoch": state["step"] / steps_per_epoch, "train_ppl": ppl,
                   "grad_norm": float(gnorm), "sec_per_step": (time.time() - t0) / run_n,
                   "lr": opt.param_groups[0]["lr"], "time": now()}
            log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
            t0 = time.time(); run_loss = run_tok = 0.0; run_n = 0
        if state["step"] % eval_every == 0 or state["step"] == total_steps:
            res = decode_split(model, cfg, sv, tv, "dev", device)
            model.train()
            mt = res["metrics"]
            rec = {"step": state["step"], "epoch": state["step"] / steps_per_epoch, "dev": mt, "time": now()}
            state["history"].append(rec)
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(f"[dev] step {state['step']} ep {rec['epoch']:.2f} BLEU1-4 "
                  f"{mt['bleu1']:.2f}/{mt['bleu2']:.2f}/{mt['bleu3']:.2f}/{mt['bleu4']:.2f} "
                  f"ROUGE {mt['rougeL_tfnmt']:.2f}", flush=True)
            improved = mt["bleu4"] > state["best_dev_bleu4"]
            if improved:
                state["best_dev_bleu4"] = mt["bleu4"]; state["best_step"] = state["step"]
                save_ckpt(out_dir / "best.pt", model, None, dict(state))
                (out_dir / "best_dev.hyp").write_text("\n".join(res["hyps"]) + "\n", encoding="utf-8")
                write_json(out_dir / "best_dev.metrics.json", rec)
            state["bad_evals"] = 0 if improved else state["bad_evals"] + 1
            if sched.get("type") == "plateau" and state["bad_evals"] > 0 \
                    and state["bad_evals"] % int(sched.get("patience", 2)) == 0:
                new_lr = state["lr_base"] * float(sched.get("factor", 0.5))
                if sched.get("stop_below_min_lr") and new_lr < float(sched.get("min_lr", 1e-6)):
                    # JoeyNMT/Saunders repo: training ends when the decayed lr drops below learning_rate_min
                    state["early_stopped"] = True
                    print(f"[early-stop] lr {new_lr:g} < min_lr {sched.get('min_lr')}", flush=True)
                new_lr = max(new_lr, float(sched.get("min_lr", 1e-6)))
                print(f"[lr] plateau: {state['lr_base']:g} -> {new_lr:g}", flush=True)
                state["lr_base"] = new_lr
                log.write(json.dumps({"step": state["step"], "lr_decay_to": new_lr, "time": now()}) + "\n"); log.flush()
            if es_pat and state["bad_evals"] >= int(es_pat):
                state["early_stopped"] = True
                print(f"[early-stop] no dev BLEU-4 gain for {state['bad_evals']} evals "
                      f"(best {state['best_dev_bleu4']:.2f} @ {state['best_step']})", flush=True)
            save_ckpt(last, model, opt, state)
            if state.get("early_stopped"):
                break
        if args.max_steps and state["step"] >= args.max_steps:
            break
    save_ckpt(last, model, opt, state)
    if stop.stop:
        print("[exit] stopped by signal; resume with --resume", flush=True)
        raise SystemExit(3)
    if args.max_steps and state["step"] >= args.max_steps and state["step"] < total_steps \
            and not state.get("early_stopped"):
        print(f"[exit] --max-steps {args.max_steps} reached (debug run): no summary/registry entry", flush=True)
        return
    state["end_time"] = now()
    summary = {"exp_id": args.exp_id, "kind": "text2gloss_train", "hypothesis": cfg.get("hypothesis", ""),
               "config_file": args.config, "overrides": args.set, "seed": tr["seed"],
               "best_dev_bleu4": state["best_dev_bleu4"], "best_step": state["best_step"],
               "best_dev_metrics": next((h["dev"] for h in state["history"] if h["step"] == state["best_step"]), None),
               "checkpoint": str(out_dir / "best.pt"), "start_time": state["start_time"],
               "end_time": state["end_time"], "hardware": hardware_info(), "source_hash": source_hash(),
               "out_dir": str(out_dir), "final_step": state["step"],
               "early_stopped": bool(state.get("early_stopped", False))}
    if cfg["eval"].get("final_test", False):
        ck = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        res = decode_split(model, cfg, sv, tv, "test", device)
        (out_dir / "best_test.hyp").write_text("\n".join(res["hyps"]) + "\n", encoding="utf-8")
        summary["test_metrics"] = res["metrics"]
    write_json(out_dir / "summary.json", summary)
    append_registry(summary)
    print(json.dumps(summary, indent=1, default=str), flush=True)


if __name__ == "__main__":
    main()
