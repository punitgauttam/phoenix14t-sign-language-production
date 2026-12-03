# Experiment design

Principles:
- **One change per experiment** relative to a named parent.
- A hypothesis is written **before** the run.
- Selection uses dev BLEU-4. Test is decoded only for final configurations.
- Seed variability is reported where the budget permits.
- The paper configuration stays available as `configs/text2gloss/baseline_paper.yaml`.

Experiment IDs:
- `T2G-<tag>-s<seed>`: Text2Gloss
- `LUT-<tag>`: pose lookup table
- `G-<tag>`: generator
- `DEC-<tag>`: decode-only sweeps on an existing checkpoint

## Stage A: Text2Gloss

| ID | Parent | Single change | Hypothesis (written before running) | Status |
|---|---|---|---|---|
| T2G-B0-paper-s285 | n/a | paper + NSLT-default config | the re-implementation reaches about 16.3 dev / 15.3 test BLEU-4 | running (job 19480) |
| DEC-beam | B0 | beam width {1, 3, 5, 10} × length penalty {0, 0.6, 1.0}, decode only | beam/length settings move dev BLEU-4 by < 1 point. If hypotheses are systematically short (BP < 1), a length penalty helps. | planned (cheap) |
| T2G-I* | B0 | chosen from the error analysis (candidates below) | see below | gated on the B0 analysis |

Candidate single-factor improvements, ranked by the expected evidence in the error analysis:
1. **Regularisation (dropout 0.2 → 0.3/0.4).** About 59M parameters on 7k sentences; overfitting is visible as dev BLEU peaking early while train perplexity keeps falling.
2. **Label smoothing 0.1.** Over-confident beams produce short or generic gloss outputs.
3. **Source BPE (1k/2k merges).** German compounds and rare place names give 57 dev / 59 test OOV types. BPE removes `<unk>` on the source (dev unk rate 0.0 at 1k merges).
4. **Bidirectional encoder (tf-nmt `bi`).** Gloss order often differs from German word order; future context helps the alignment.
5. **Residual connections / source reversal** (the NSLT command-line settings).
6. **Larger batch + higher learning rate** (e.g. 32 / 1e-4). Mainly a compute-efficiency extension; a change of optimisation regime, not of the model.

## Stage B: pose LUT (supplementary metric DTW-MJE on dev)

| ID | Change vs LUT-B0 | Hypothesis |
|---|---|---|
| LUT-B0-uniform | uniform segmentation, first-example reference, per-frame normalisation | baseline |
| LUT-I1-dtwseg | DTW re-segmentation (2 iterations) | uniform boundaries mis-assign frames; re-segmentation lowers the dev DTW-MJE |
| LUT-I2-medoid | medoid reference | an arbitrary first example can be atypical; a medoid gives sharper templates |
| LUT-I3-seqnorm | per-sequence normalisation | per-frame neck alignment removes real torso motion |
| LUT-I4-blend | linear transition blending (4 frames) | removes discontinuities at gloss boundaries |

## Stage C: generator

| ID | Change | Hypothesis |
|---|---|---|
| G-B0-paper | Figure-2 network, L_ga + L_pix (λ = 1), paper schedule, PHOENIX track | produces frames of the fine-tune signer following the conditioning pose |
| G-I1-lambda100 | λ_pix = 100 (pix2pix weighting) | with λ = 1 the adversarial term dominates, so stronger reconstruction improves SSIM/LPIPS and pose adherence |

Only run if budget remains after the Stage A improvements.
