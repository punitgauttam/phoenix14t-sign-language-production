"""Train the pose-conditioned generation network (Stoll et al. Sec. 3.3, 4.3).

Paper schedule [A]: 90k iterations multi-signer, lr 2e-4 -> 2e-5 after 20k, Adam;
then 10k iterations fine-tuning on one signer.  Batch size / betas [C].

  python -m slp.generation.train --config configs/generation/baseline_paper.yaml --exp-id G-B0 [--resume]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from slp.generation.data import FrameCache, PoseFrameDataset
from slp.generation.networks import (Discriminator, EncoderGenerator, discriminator_loss,
                                     generator_loss, init_dcgan)
from slp.utils.experiment import (SCRATCH_ROOT, StopFlag, append_registry, hardware_info,
                                  load_config, now, set_seed, source_hash, write_json)


def infinite(dl):
    while True:
        for b in dl:
            yield b


def save_grid(path: Path, base, real, fake, hm, n: int = 6) -> None:
    import cv2
    def im(t):
        return ((t.clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy()
    rows = []
    for i in range(min(n, base.shape[0])):
        sk = (hm[i].max(0)[0] * 255).byte().cpu().numpy()
        sk = np.repeat(sk[:, :, None], 3, 2)
        rows.append(np.concatenate([im(base[i]), sk, im(real[i]), im(fake[i])], 1))
    cv2.imwrite(str(path), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-iters", type=int, default=None, help="debug cap")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    out = Path(cfg.get("out_root", SCRATCH_ROOT / "experiments" / "generation")) / a.exp_id
    (out / "samples").mkdir(parents=True, exist_ok=True)
    tr, mc = cfg["train"], cfg["model"]
    set_seed(tr["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = FrameCache(cfg["data"]["cache"])
    ft_signer = cfg["data"].get("finetune_signer")
    if ft_signer == "auto":   # most training frames
        sg, cnt = np.unique(cache.index["signer"][cache.index["split"] == cfg["data"].get("train_split", "train")],
                            return_counts=True)
        ft_signer = str(sg[np.argmax(cnt)])
    stage_iters = [("multi", tr["iters_multi"], None), ("finetune", tr["iters_finetune"], [ft_signer])]

    G = EncoderGenerator(hm_ch=10, use_skips=mc.get("use_skips", True), fc1=mc.get("fc1", 8192)).to(dev)
    D = Discriminator(hm_ch=10).to(dev)
    G.apply(init_dcgan); D.apply(init_dcgan)
    b1, b2 = tr.get("betas", [0.5, 0.999])
    oG = torch.optim.Adam(G.parameters(), lr=tr["lr"], betas=(b1, b2))
    oD = torch.optim.Adam(D.parameters(), lr=tr["lr"], betas=(b1, b2))
    state = {"it": 0, "start_time": now(), "finetune_signer": ft_signer}
    last = out / "last.pt"
    if a.resume and last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"])
        oG.load_state_dict(ck["oG"]); oD.load_state_dict(ck["oD"]); state = ck["state"]
        print(f"[resume] it {state['it']}", flush=True)
    meta = {"exp_id": a.exp_id, "hypothesis": cfg.get("hypothesis", ""), "config": cfg,
            "n_params_G": sum(p.numel() for p in G.parameters()),
            "n_params_D": sum(p.numel() for p in D.parameters()), "finetune_signer": ft_signer,
            "hardware": hardware_info(), "source_hash": source_hash(), "start_time": state["start_time"]}
    write_json(out / "meta.json", meta)
    print(json.dumps({k: v for k, v in meta.items() if k != "config"}, indent=1, default=str), flush=True)
    log = open(out / "train_log.jsonl", "a", encoding="utf-8")
    stop = StopFlag()
    lam = tr.get("lambda_pix", 1.0)
    total = sum(s[1] for s in stage_iters)
    t0 = time.time()
    for name, iters, signers in stage_iters:
        start = sum(s[1] for s in stage_iters[: [s[0] for s in stage_iters].index(name)])
        if state["it"] >= start + iters:
            continue
        ds = PoseFrameDataset(cache, cfg["data"].get("train_split", "train"), signers,
                              radius=mc.get("heatmap_radius", 3.0))
        dl = DataLoader(ds, batch_size=tr["batch_size"], shuffle=True, num_workers=tr.get("workers", 4),
                        drop_last=True, pin_memory=True, persistent_workers=tr.get("workers", 4) > 0)
        print(f"[stage {name}] {len(ds)} frames, signers={signers or 'all'}", flush=True)
        it_dl = infinite(dl)
        G.train(); D.train()
        while state["it"] < start + iters and not stop.stop:
            lr = tr["lr"] if state["it"] < tr["lr_drop_at"] else tr["lr"] * tr["lr_drop_factor"]
            for o in (oG, oD):
                for g in o.param_groups:
                    g["lr"] = lr
            base, real, hm, _ = next(it_dl)
            base, real, hm = base.to(dev, non_blocking=True), real.to(dev, non_blocking=True), hm.to(dev, non_blocking=True)
            fake = G(base, hm)
            # --- D step (Eq. 7)
            ld = discriminator_loss(D(base, real, hm), D(base, fake.detach(), hm))
            oD.zero_grad(set_to_none=True); ld.backward(); oD.step()
            # --- G step (Eq. 8-10)
            lg, lga, lpix = generator_loss(D(base, fake, hm), fake, real, lam)
            oG.zero_grad(set_to_none=True); lg.backward(); oG.step()
            state["it"] += 1
            if state["it"] % tr.get("log_every", 200) == 0:
                rec = {"it": state["it"], "stage": name, "lr": lr, "L_dis": float(ld), "L_gen": float(lg),
                       "L_ga": float(lga), "L_pix": float(lpix), "sec_per_it": (time.time() - t0) / tr.get("log_every", 200),
                       "time": now()}
                log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True); t0 = time.time()
            if state["it"] % tr.get("sample_every", 5000) == 0:
                with torch.no_grad():
                    save_grid(out / "samples" / f"it{state['it']:06d}.jpg", base, real, fake, hm)
            if state["it"] % tr.get("ckpt_every", 5000) == 0:
                torch.save({"G": G.state_dict(), "D": D.state_dict(), "oG": oG.state_dict(),
                            "oD": oD.state_dict(), "state": state}, last)
            if a.max_iters and state["it"] >= a.max_iters:
                break
        if stop.stop or (a.max_iters and state["it"] >= a.max_iters):
            break
        torch.save({"G": G.state_dict(), "state": dict(state)}, out / f"G_{name}.pt")
    torch.save({"G": G.state_dict(), "D": D.state_dict(), "oG": oG.state_dict(), "oD": oD.state_dict(),
                "state": state}, last)
    if stop.stop:
        print("[exit] signal; resume with --resume", flush=True)
        raise SystemExit(3)
    if state["it"] >= total:
        state["end_time"] = now()
        summ = {"exp_id": a.exp_id, "kind": "generation_train", "hypothesis": cfg.get("hypothesis", ""),
                "config_file": a.config, "overrides": a.set, "seed": tr["seed"], "iters": state["it"],
                "finetune_signer": ft_signer, "checkpoint": str(out / "G_finetune.pt"),
                "start_time": state["start_time"], "end_time": state["end_time"],
                "hardware": hardware_info(), "source_hash": source_hash(), "out_dir": str(out)}
        write_json(out / "summary.json", summ)
        append_registry(summ)


if __name__ == "__main__":
    main()
