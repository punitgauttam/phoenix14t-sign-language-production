# Final Results — December 3, 2026

**Headline result: SEM-1 test BLEU-4 17.3443.** This is 2.0843 points above the published Stoll et al. BMVC 2018 Text-to-Gloss test BLEU-4 of 15.26. The model and decoder were selected using development data only; this checkpoint has one recorded test evaluation.

## Results

| System | Dev BLEU-4 | Test BLEU-4 | Notes |
|---|---:|---:|---|
| Stoll et al. BMVC 2018 published result | 16.34 | 15.26 | Table 1 in [Stoll et al., “Sign Language Production using Neural Machine Translation and Generative Adversarial Networks”](https://bmva-archive.org.uk/bmvc/2018/contents/papers/0906.pdf) |
| Previous R1 model | 14.4705 | 11.9078 | Historical project comparison |
| **Stoll-Enhanced Model 1 (SEM-1)** | **19.6495** | **17.3443** | Dev-selected checkpoint and decoder; final test job 19791 |

The project computes corpus BLEU-4 with its tf-nmt/NSLT-compatible implementation: no smoothing, four-gram corpus precision and brevity penalty, one reference, and whitespace tokenization. The test evaluation used the PHOENIX14T test split (642 examples) and the project's validated simple-protocol test references. Stoll et al. report BLEU-4 on PHOENIX14T dev/test, but do not document the exact scorer version or tokenization settings. The result is therefore a comparison on the same BLEU-4 metric family and benchmark split; bit-for-bit parity with the paper's scorer cannot be independently confirmed.

The saved test metrics JSON records `split`, checkpoint path, timestamp and metric values; it does not embed a prose protocol field. The protocol above is verified from the saved resolved config and `src/slp/evaluation/nmt_metrics.py`.

## SEM-1 methodology and selection

SEM-1 is our project-specific model name. Its existing run directory is `T2G-Saunders-Symbolic-20261203-escale-do0.3`; that directory name is retained as artifact provenance and is not the model identity.

- **Architecture:** symbolic Transformer, 2 layers, 8 heads, hidden size 256, feed-forward size 1024, embedding scaling, dropout 0.3; 4,984,576 parameters.
- **Training:** German text to official simple-protocol PHOENIX14T train glosses; seed 285; batch size 8; Adam at 0.001; gradient norm clip 5; plateau schedule. The published Stoll Text-to-Gloss system instead uses a 4-layer, 1000-unit GRU encoder/decoder with Luong attention, dropout 0.2, Adam at 1e-5 and 30 epochs. The paper does not clearly identify which PHOENIX14T training gloss annotation file it used; SEM-1's training annotation choice is recorded in its config and metadata.
- **Methodology reference:** the Transformer design follows the progressive Transformer approach in [Saunders, Camgoz and Bowden, “Progressive Transformers for End-to-End Sign Language Production,” ECCV 2020](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/1430_ECCV_2020_paper.php). This is methodology provenance; SEM-1 remains the project model name.
- **Checkpoint:** `/scratch/punit.kumar.pg26/stoll-bmvc2018/experiments/text2gloss/T2G-Saunders-Symbolic-20261203-escale-do0.3/best.pt`.
- **Dev-only selection:** decoder sweep selected beam width 3 and length penalty 1.0, yielding dev BLEU-4 19.6494748463. The checkpoint's greedy dev score was 19.3804695294 at epoch 49.
- **Final test:** BLEU-1 54.4942, BLEU-2 34.8763, BLEU-3 24.0836, BLEU-4 17.3443344979. Job 19791 ran CPU-only and completed in 4 minutes 25 seconds. No test result was used for model or decoder selection.

## Reproduction record

From the project root, the following command reproduces the **development-only** beam/length-penalty sweep using the saved best checkpoint. It writes the sweep JSON and per-setting dev hypotheses into the experiment directory; it is recorded here and was not rerun during this audit.

```bash
source slurm/env.sh
"$SLP_PY" scripts/decode_sweep.py \
  --exp T2G-Saunders-Symbolic-20261203-escale-do0.3 \
  --checkpoint best.pt \
  --beams 1 3 5 10 \
  --lps 0 0.6 1.0 \
  --threads 4
```

The following command records the selected-checkpoint evaluation invocation. **Do not run it for this result:** it evaluates the held-out test split again. The preserved metrics and hypotheses below are the final test record.

```bash
source slurm/env.sh
"$SLP_PY" -m slp.text2gloss.train \
  --config configs/text2gloss/saunders_symbolic.yaml \
  --exp-id T2G-Saunders-Symbolic-20261203-escale-do0.3 \
  --eval-only \
  --checkpoint /scratch/punit.kumar.pg26/stoll-bmvc2018/experiments/text2gloss/T2G-Saunders-Symbolic-20261203-escale-do0.3/best.pt \
  --split test \
  --set model.emb_scale=true model.dropout=0.3 \
        eval.beam_width=3 eval.length_penalty_weight=1.0
```

## Preserved artifacts and provenance

A read-only inventory found resolved config and source-hash metadata plus `best.pt` for all 15 Text2Gloss experiment directories. The trained SEM-1 and SEM-2 runs retain their training logs, resumable checkpoints, best-dev metrics and hypotheses, dev sweep JSON, and per-setting dev predictions. The R1 decode-only directory is not a training run and naturally has no training log or `last.pt`.

For SEM-1, `meta.json` contains the fully resolved config, hardware/run metadata and source hash `c01180e52599ff47`. This is the project's 16-hex-character SHA-256 prefix over the Python files in `src/`; it matches the current source tree. The YAML config is `configs/text2gloss/saunders_symbolic.yaml` (SHA-256 `aac2024a9a080c5fe0610cc3c98ae47fbdbc355754c8b7a8a536b57e5a845451`).

- Selection: `/scratch/punit.kumar.pg26/stoll-bmvc2018/experiments/text2gloss/final_selected_model.json` (`selection_split: dev`; checkpoint, dev score, beam and length penalty recorded).
- Dev sweep: SEM-1's `decode_sweep_dev.json` and `decode_sweep/dev_bw*_lp*.hyp` files; ten settings are recorded. `best_dev.metrics.json` and `best_dev.hyp` preserve greedy validation output.
- Test metrics: `/scratch/punit.kumar.pg26/stoll-bmvc2018/experiments/text2gloss/T2G-Saunders-Symbolic-20261203-escale-do0.3/test_eval_20261203-200711.metrics.json` (SHA-256 `bf923a3b90a6ebbaae800b3f112b800919dfd0455d8cc638ddfb90bd36e276e6`).
- Test predictions: adjacent `test_eval_20261203-200711.hyp` (642 lines; SHA-256 `ece97363b772e41061ad2d4508d4d5f99f39f7f56269a07006cffb0cb63e9827`).
- Selected checkpoint SHA-256: `4e647a3f6dcc92934c446c77cb15a927eb6d50e6ac19cf17030d7dec92625abb`.

## Limitations

- The Stoll baseline uses a GRU and its published training recipe; SEM-1 uses a Transformer and a different optimizer, batch size, and training annotation choice. The result exceeds the published score but does not reproduce the Stoll model or training recipe.
- The Stoll paper does not specify its exact BLEU scorer/tokenization implementation or clearly state its train-target annotation file. Exact scorer and training-data parity cannot be established from the paper.
- This is a single-seed result. Test evaluation was performed once, after dev-only model and decoder selection.

Checkpoint and fallback details are in [`reports/checkpoint_safety_audit.md`](reports/checkpoint_safety_audit.md); the current experiment summary and generated result table are in [`reports/experiment_results.md`](reports/experiment_results.md) and [`reports/data/t2g_results.md`](reports/data/t2g_results.md).
