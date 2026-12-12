# Reproduction status: Stoll et al., BMVC 2018

Last updated: 2026-12-03, 20:07 IST. Live numbers are in `reports/experiment_results.md`.

Classification used below:
- **Reproduced**: paper method and protocol, measured.
- **Modern re-implementation**: the same method in a new framework, with semantics matched to the authors' toolchain.
- **Approximate**: an unspecified detail filled in by us, or the data substituted.
- **Not implemented**.

| Component | Status | Notes / evidence |
|---|---|---|
| PHOENIX14T data (7096/519/642) | reproduced | validated, reports/data/phoenix_validation.json |
| Text2Gloss model (4×1000 GRU, Luong, beam) | modern re-implementation (PyTorch, tf-1.2 semantics) | unit-tested equations and beam semantics |
| Text2Gloss metric (tf-nmt BLEU-1..4, ROUGE-L) | reproduced (bit-exact port) | tests/test_metrics.py |
| Text2Gloss **paper protocol** (Adam 1e-5, 30 ep) | run, **not reproduced** | B0: dev 5.97 / test 5.16 vs paper 16.34 / 15.26. Severely underfit (audit §3–4) |
| Text2Gloss **improved optimisation** (batch 32, Adam 5e-4, early stopping; official simple train targets) | improvement, **not the paper protocol** | stage 1 R1, see experiment_results.md. Selection is on dev only |
| OpenPose skeletons (COCO-18, 10 joints) | approximate (converted caffemodel, single scale) | 827,354 frames extracted |
| Pose normalisation (Eq. 3–5) | re-implementation; head = nose and abs(·) as a norm are approximations | tests/test_pose_gan.py |
| Gloss → pose LUT with DTW mean (Eq. 6) | approximate: **uniform gloss segmentation**, because PHOENIX14T has no gloss timing | LUT-B0-uniform: dev DTW-MJE 12.13 px vs 14.05 for a static pose |
| Text → gloss → pose (FULL, without GAN) | re-implementation | dev DTW-MJE with B0 glosses 12.67 px (reports/data/text2pose_dev_B0.json). Improved-model glosses pending |
| Pose-conditioned GAN generator (Fig. 2) | re-implemented and smoke-tested only | **SMILE is restricted** (Zenodo 7701457, no public files); a PHOENIX-frame substitute is documented as D5. Full GAN training has not been completed |
| Video generation / qualitative Table 3 | not reproduced | depends on the GAN. Eight skeleton demo videos exist (pose only, no images) |

## Claims we can and cannot make

- **Can**: compare the published PHOENIX14T BLEU-4 results with our corpus BLEU-4 scores using the project's tf-nmt/NSLT-compatible scorer and validated split references. The paper reports BLEU-4 but does not specify the exact scorer version or tokenization, so bit-for-bit scorer parity is not established. SEM-1's Transformer, optimizer and official simple train annotation differ from the published Stoll GRU recipe; this is a score comparison, not a reproduction of that model.
- **Cannot**: that the paper's stated recipe reproduces 16.34 (it does not, in our hands); or any video-generation equivalence with the paper (SMILE is unavailable).

## SEM terminology and current symbolic-model result

**SEM** means *Stoll-Enhanced Model* and is the project-specific name for our symbolic Transformer experiments. SEM-1 uses two layers, eight heads and 256-dimensional embeddings, with embedding scaling and dropout 0.3. Its best greedy dev BLEU-4 is 19.3805 at epoch 49; a dev-only decoder sweep selected beam 3 and length penalty 1.0 with dev BLEU-4 19.6495. Its one final test evaluation scored BLEU-4 17.3443, 2.0843 above the published 15.26 test score. The numerical comparison uses the same BLEU-4 metric family and PHOENIX14T split, but exact paper-side scorer parity is undocumented. SEM-2 is the label-smoothing variant; its resumable checkpoint was saved on the pre-timeout signal and was not selected. The architecture is informed by Saunders, Camgoz and Bowden (ECCV 2020); that is methodology provenance, not the model's identity.
