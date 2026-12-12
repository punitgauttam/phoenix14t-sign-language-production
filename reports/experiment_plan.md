# Text2Gloss experiment plan (ranked)

## Final update — 2026-12-03, 20:07 IST

- **SEM-1** (Stoll-Enhanced Model 1) is selected by dev: 19.6495 BLEU-4 with beam 3 / length penalty 1.0; final test BLEU-4 is 17.3443.
- **SEM-2** (Stoll-Enhanced Model 2) has best dev BLEU-4 13.9097 at epoch 38; it was not selected for test.
- SEM is the project-specific identity for these symbolic Transformer experiments. Their 2-layer, 8-head, 256-dimensional architecture is informed by Saunders, Camgoz and Bowden (ECCV 2020); keep that citation as methodology context.
- Active runs and final evaluation are tracked in `reports/next_steps.md` and `reports/FINAL_RESULTS_DEC_03.md`.

- **Objective**: dev BLEU-4 > 16.34, and then test > 15.26 for the single selected model. tf-nmt BLEU, simple refs.
- **Selection**: dev BLEU-4 only. Test is decoded once, for the final model.
- **Seed**: 285 for all comparisons. Extra seeds only for the finalists.
- **Paper architecture fixed** (4×1000 GRU, Luong, dropout 0.2) until stage 2.

Baselines (completed or in progress):

| ID | what | status |
|---|---|---|
| T2G-B0-paper-s285 | paper optimiser (Adam 1e-5, 30 ep, batch 1), NSLT complex train targets | done: dev 5.97, test 5.16 |
| T2G-B1-official-simple-s285 | B0 with official simple train targets (one factor) | resumed from step 94,021 (job 19675). Paired control for the annotation factor at the paper optimiser |

## Stage 1: optimisation regime (highest expected value)

Evidence: underfitting (see research_audit.md §3.2). Parent: B1. Factor: optimiser regime, batch 1 → 32 plus an lr grid. The other change, up to 60 epochs with early stopping (patience 10 evaluations), affects only the compute spent. Selection stays best dev BLEU-4.

| ID | config | change vs parent | hypothesis | cost (measured: 0.42 s/step with 4 runs on one 2g slice) | risk |
|---|---|---|---|---|---|
| T2G-R1-simple-b32-lr2e-4-s285 | R1_simple_b32 + lr 2e-4 | batch 32, lr 2e-4 | lower ppl, BLEU-4 >> 5 | ≤ 1.6 h shared slice | may still underfit |
| T2G-R1-simple-b32-lr5e-4-s285 | R1_simple_b32 | batch 32, lr 5e-4 | as above | same | n/a |
| T2G-R1-simple-b32-lr1e-3-s285 | R1_simple_b32 + lr 1e-3 | batch 32, lr 1e-3 | as above | same | instability in a 4-layer GRU |
| T2G-R1-complex-b32-lr5e-4-s285 | R1_complex_b32 | vs R1-simple-lr5e-4: train targets complex | complex targets < simple at a fixed optimum | same | n/a |

All four run in job 19676 (general QoS, requeue-safe). Decision rule: pick the lr with the best dev BLEU-4. If the best lr is at the edge of the grid (2e-4 or 1e-3), extend the grid one step in that direction.

## Stage 2: conditional on the stage-1 winner (one factor each, same seed)

Ordered by expected gain per GPU-hour. Exact runs are chosen from the stage-1 evidence: overfitting gap, train ppl vs dev, and prediction errors.

1. **Decoding (no training, minutes on CPU or GPU)**: beam {1, 3, 5, 10} × length penalty {0, 0.6, 1.0} on dev for the stage-1 best checkpoint. Hypothesis: B0-style repetition and short or long outputs are partly a decode artefact.
2. **Regularisation**: dropout 0.2 → 0.3, and → 0.5. Hypothesis: 59M parameters for 7k pairs overfits once optimisation works (check whether train ppl ≪ dev behaviour, and whether dev BLEU peaks early).
3. **LR schedule**: plateau decay (factor 0.5, patience 3) vs constant. Hypothesis: late-training refinement.
4. **Label smoothing 0.1**. Hypothesis: better calibration for beam search.
5. **Capacity**: 2×512 or 2×1000 GRU (deviation from the [A] architecture; reported as an extension). Bi-directional encoder [B option].
6. **Checkpoint averaging** of the last k "best-region" checkpoints. Requires saving per-epoch weights, so only if stage 2 is close to the target.

Not planned:
- Subword/BPE on glosses: glosses are whole-word symbols, OOV is 0.4%, and BPE would change the reference tokenisation unless merged back.
- Data augmentation: no leakage-safe source of extra parallel data.

## Stage 3: confirmation

- The best configuration is run with seeds {285, 1, 2} and reported as mean ± sd. The model is selected on dev, and the selected checkpoint is then decoded **once** on test.
- Downstream: the predicted glosses go into the existing LUT (LUT-B0-uniform) to measure DTW-MJE of text → pose against GT glosses → pose (Phase 8).

## Reproducibility metadata (automatic, per run)

Each run records the following:
- `meta.json`: full resolved config, hypothesis, n_params, hardware incl. Slurm job id, GPU/MIG UUID, torch/cuda/cudnn versions, source hash;
- `meta.resume-*.json` for each resume;
- `train_log.jsonl`: ppl, grad norm, lr, s/step, dev metrics each epoch;
- `best.pt`, `last.pt`, `best_dev.hyp`, `best_dev.metrics.json`;
- `summary.json`, plus a registry line in `experiments/registry.jsonl`.

Data checksums: `S/data/phoenix14t/{nslt_text,official_gloss}/SHA256SUMS`.
