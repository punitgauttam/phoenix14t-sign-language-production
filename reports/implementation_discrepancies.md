# Implementation discrepancies: paper vs our Text2Gloss

Tags: **[A]** stated in the paper. **[B]** tf-nmt tf-1.2 / TF 1.3 semantics, which the README names as the toolchain. **[B\*]** same-lab NSLT fork default, not confirmed for Text2Gloss. **[C]** our decision.
Evidence paths are relative to the project root or to `/scratch/punit.kumar.pg26/stoll-bmvc2018/` (S/).

| # | Paper specification | Our implementation (B0) | Difference | Impact | Evidence | Proposed action |
|---|---|---|---|---|---|---|
| 1 | Train/eval targets: PHOENIX14T glosses; **gloss vocab 1,066** [A] | B0 trains on NSLT `train.gloss` = the **complex** train annotation (1,232 types). Dev/test refs = simple protocol | Train and test annotation styles differ. 16.3% of B0 train tokens are `__ON__/__OFF__/loc-/cl-/__PU__/...` vs 0.8% in dev refs; mean length 9.55 vs 7.22 | **High.** B0 inserts `__ON__` in 161/519 dev hypotheses and `__OFF__` in 46. A *perfect* complex-style predictor scores only 57.4 BLEU-4 against simple refs (train-set measurement) | reports/data/t2g_data_diagnostics.json; reports/data/analysis_B0_dev.md | B1 (same lr) and R1-simple vs R1-complex (fixed optimisation) isolate this factor. The simple train file has 1,085 types, **closer to the paper's 1,066** than the complex file's 1,232. That is circumstantial evidence the paper trained on simple-style targets |
| 2 | Adam, **lr 1e-5, 30 epochs** [A]; batch not stated | Batch 1 [B\*], 212,880 updates | Batch size unknown. With tf-nmt's default batch 128, 30 epochs would be about 1.7k updates, *less* training than B0 | **Highest.** B0 is severely underfit: train ppl 101 → 17.6, still falling at epoch 30; dev BLEU still rising (best 5.97 at ep 28) | S/experiments/text2gloss/T2G-B0-paper-s285/train_log.jsonl | The paper's stated optimiser cannot reach 16.34 under any batch size we can derive. Fix optimisation (R1 grid). This is labelled an improvement, not the paper protocol |
| 3 | Gradient clipping not stated | clip-by-global-norm 5 [B] | n/a | Raw grad norm is 60–450 at **every** logged step, so every update is clipped. With Adam this mostly rescales the moment estimates | train_log.jsonl `grad_norm` | Keep 5 (tf-nmt default). Revisit only if R1 is unstable |
| 4 | 4×1000 GRU enc/dec, Luong attention, dropout 0.2 [A] | Same. TF GRUCell (reset before candidate matmul, gate bias 1.0), Luong "general" score, attention layer without tanh (TF 1.3), input feeding, pass_hidden_state, no output bias | none known | n/a | src/slp/text2gloss/model.py; tests/test_text2gloss.py::test_tf_gru_equations | Keep as the paper architecture. Size and regularisation are separate ablations (stage 2) |
| 5 | Encoder type, residuals, source reversal not stated | uni, no residual, no reversal [B defaults] | possible | unknown | configs/text2gloss/baseline_paper.yaml | Stage-2 ablation (bi encoder) only if stage 1 plateaus below target |
| 6 | Embedding size and sharing not stated | emb = num_units = 1000, separate src/tgt [B] | n/a | 59.1M params for 7k sentences, so overfitting risk once optimisation works | meta.json n_params | Stage 2: dropout 0.3/0.5, smaller models |
| 7 | Init not stated | glorot-normal (truncated) [B\*] | possible | low | model.py | keep |
| 8 | Beam search, width not stated [A] | TF-1.3 BeamSearchDecoder semantics, width 3, no length penalty, max_iter = round(2 × max src len in an infer batch of 32) | width / LP unknown | B0 hypotheses loop to max length (repetition) | analysis_B0_dev.md worst examples | Decode-only sweep of beam {1,3,5,10} × LP {0, 0.6, 1.0} on dev for the selected model (no retraining) |
| 9 | BLEU / ROUGE implementation: tf-nmt scripts [B] | Bit-exact port; corpus BLEU, no smoothing, BLEU-n with max_order = n, whitespace tokens, single reference | none | n/a | tests/test_metrics.py (matches original scripts) | Keep. All numbers in reports use this. Dev/test refs = NSLT files = official files (identical line by line) |
| 10 | Splits: PHOENIX14T 7096/519/642 [A] | Same files; source lines identical between NSLT and official, line-aligned | none | n/a | t2g_data_diagnostics.json alignment | n/a |
| 11 | Checkpoint selection not stated | best dev BLEU-4, eval every epoch [C; B best_bleu] | granularity | low | train.py | keep |
| 12 | Tokenisation / normalisation not stated | NSLT files are already lower-cased and tokenised (German); glosses as given | none | n/a | data files | keep |
| 13 | Max lengths not stated | 50/50 [B]; 1 train source of 53 tokens is truncated; no target truncated | negligible | negligible | t2g_data_diagnostics.json `n_gt50` | keep |
| 14 | OOV handling | `<unk>` = id 0 [B]. Ref tokens OOV vs train: 0.51% (complex) / 0.37% (simple) on dev | n/a | caps BLEU-1 marginally | coverage block | keep |
| 15 | Leakage | 25/519 dev and 32/642 test German sentences also occur verbatim in train (dataset property, not our error) | n/a | small optimistic bias for every system, the paper's included | leakage block | report only |
| 16 | Resume after interruption (engineering) | `torch.load(map_location=cuda)` put the CPU RNG ByteTensor on the GPU → `TypeError` on requeue | bug | lost B1 job 19571's requeue | S/logs/slurm/t2g-B1-19571.out | **Fixed** (map_location="cpu" + `.cpu()`); bit-exact resume tests |

## Unresolved

- 1,066 vs 1,085 gloss types: the paper copies 1,066 from Camgoz et al. 2018. No normalisation of the simple train file that gives exactly 1,066 has been found.
- The authors' checkpoint (Dropbox) is dead, so their hypotheses cannot be re-scored.
