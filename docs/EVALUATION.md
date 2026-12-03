# Evaluation protocol

## 1. Text2Gloss (primary, quantitative)

**What the paper reports.** BLEU-1..4 and ROUGE-L F1 on PHOENIX14T dev and test (Table 1). The **primary target is test BLEU-4 = 15.26**. Dev BLEU-4 is 16.34.

**Implementation.** `src/slp/evaluation/nmt_metrics.py` is a port of tf-nmt `scripts/bleu.py` and `scripts/rouge.py`, the same files as in NSLT. `tests/test_metrics.py` checks it **bit-exactly against the original scripts**, imported from `third_party/`.

- **BLEU-n**:
  - corpus-level, no smoothing;
  - uniform weights over orders 1..n, so "BLEU-2" is the geometric mean of the 1- and 2-gram precisions times the brevity penalty;
  - brevity penalty uses the shortest reference;
  - computed for n = 1..4, as NSLT's `evaluation_utils._bleu` loops `max_order` over 1..4.
  This is **not** sacreBLEU: there is no tokenisation, and lines are `strip()`-ed and split on single spaces.
- **ROUGE-L**: tf-nmt `rouge_l/f_score`. It is the sentence-level LCS F-measure, averaged over sentences, with **β = P_lcs / R_lcs** (a quirk of the tf-seq2seq code). We report it as `rougeL_tfnmt` (the paper-comparable number). A conventional β = 1 F1 is reported separately as `rougeL_f1_beta1_supplementary` and is never compared with the paper.
- **References and hypotheses**:
  - references are the raw gloss lines, including special glosses such as `__ON__`, `__OFF__`, `loc-…`, `cl-…`, `IX`;
  - `<unk>` in hypotheses is left as is;
  - hypotheses are truncated at the first `</s>` (tf-nmt `get_translation`).

**Comparability caveats.**
- The paper's own score comes from the authors' TF model (whose checkpoint is unavailable). We cannot re-score their outputs.
- Whether they evaluated the best-dev or last checkpoint is inferred from the released model's name (`text2gloss_best_model`).

**Protocol.**
1. All selection (checkpoints, hyper-parameters, improvements) uses **dev** BLEU-4.
2. **Test** is decoded once per *final* configuration. Seeds of a fixed final configuration may each be decoded on test, to report mean ± sd.
3. Report all five metrics, length ratio, n-gram precisions, per-sentence analysis, and the error categories (below).

**Error analysis (`scripts/analyze_t2g.py`).** Per-sentence BLEU and edit operations (substitution, deletion, insertion) via Levenshtein alignment. Gloss length statistics: hypothesis vs reference, by reference-length bucket. Frequency of OOV/rare-gloss errors. Behaviour on special glosses (`__ON__`/`__OFF__`, `loc-`, `IX`, numbers). Most confused gloss pairs.

## 2. Gloss → pose (supplementary, quantitative)

The paper reports nothing numeric for this stage. We define **DTW-MJE**: the mean per-joint Euclidean distance, in pixels of the reference skeleton, between the LUT pose sequence for the *GT* glosses and the normalised GT OpenPose sequence, after DTW alignment.
- It measures whether the gloss-to-motion mapping reproduces the recorded motion, independent of timing.
- It is reported alongside a **static mean pose** reference point (the reference skeleton, held still).
- Limitations:
  - OpenPose noise sets a floor;
  - DTW forgives timing errors;
  - a lower MJE does not mean a better-*understood* sign (no hands or face are modelled).

## 3. Generation (supplementary; the paper is qualitative only)

The paper's Sec. 4.3 and Table 3 are **qualitative** (four sequences, every 10th frame, GT vs GAN / LUT+GAN / FULL). We reproduce that format (`scripts/produce_videos.py`, contact sheets plus MP4s) and add these metrics on held-out dev frames of the fine-tuning signer (pathway "GAN", where pixel GT exists):

| Metric | Measures | Limitation |
|---|---|---|
| SSIM, PSNR | pixel/structural similarity to the GT frame | favour blur; sensitive to misalignment |
| LPIPS (AlexNet) | perceptual distance | learned on natural images; not sign-aware |
| Pose adherence: OpenPose re-detection mean joint error (px @ 128), PCK@3/6, detection rate | does the image show the conditioning pose? | upper-body joints only; the OpenPose error floor is measured on the real frames |

For LUT+GAN and FULL there is no frame-aligned GT, so we report pose adherence plus DTW-MJE.

**Image realism or pose adherence is not evidence of linguistically correct signing.** No human evaluation by DGS signers was possible in this project. That is the only valid test of intelligibility, and it is listed as future work.

The **Text2Gloss BLEU is never used as a video metric**. Beating Table 1 does not mean beating the full production system.
