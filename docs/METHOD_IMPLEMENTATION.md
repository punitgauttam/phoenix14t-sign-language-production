# Method → implementation map

Each paper component is mapped to engineering tasks, the code that implements it, its tests, and a provenance tag:
- **A**: explicit in the paper.
- **B**: discoverable from the authors' implementation or toolchain (tf-nmt tf-1.2, TF 1.3 `tf.contrib.seq2seq`, tf-nmt/NSLT metric scripts).
- **B\***: default of the same lab's **NSLT** fork (`github.com/neccam/nslt`). That fork is the closest public relative of the unreleased Text2Gloss training code. **Not confirmed** for Text2Gloss.
- **C**: our engineering decision or approximation, not a fact from the paper.

## Stage A: Text2Gloss (`src/slp/text2gloss/`)

| # | Component | Decision | Tag | Code | Test |
|---|---|---|---|---|---|
| A1 | Data | PHOENIX14T `.de`/`.gloss` files exactly as shipped in NSLT `Data/` (lower-cased, tokenised German; gloss strings as in the corpus). Validated line by line against the official CSV with `scripts/validate_phoenix.py`. | B | `data.py` | `test_tokenize_and_corpus` |
| A2 | Tokenisation | split on single spaces, dropping empties (`tf.string_split`) | B | `data.tokenize` | ✓ |
| A3 | Vocabulary | NSLT `phoenix2014T.vocab.{de,gloss}`: `<unk>,<s>,</s>` first, then train-split types (2,888 German, 1,232 gloss; verified = train vocab exactly) | B / B\* | `vocab.py` | `test_vocab_layout_and_unk` |
| A4 | Length filter | drop empty pairs; truncate src/tgt to 50 tokens for training | B | `ParallelCorpus` | ✓ |
| A5 | Embeddings | separate src/tgt, dim = num_units = 1000 | B | `model.py` | |
| A6 | Encoder | 4-layer uni-directional GRU, 1000 units | A (layers, units, GRU), B (uni) | `StackedGRU` | padding invariance |
| A7 | GRU cell | TF 1.3 `GRUCell`: reset gate before the candidate matmul; gate bias 1.0, candidate bias 0 | B | `TFGRUCell` | `test_tf_gru_equations` |
| A8 | Dropout | `DropoutWrapper(input_keep_prob=0.8)` at every layer input, per time step, train only | A (0.2), B (placement) | `StackedGRU` | |
| A9 | Residual | off (tf-nmt default); on as an ablation (NSLT CLI used it for Sign2Text) | C | `residual` | padding invariance |
| A10 | Attention | Luong multiplicative: keys = W·memory (no bias), score = h_top·key, softmax with padding masked, context = Σα·memory, attention = W_c[h; c] (no bias, **no tanh**, TF 1.3), output_attention, input feeding, zero initial attention | A (Luong), B (details) | `decode_step` | |
| A11 | Decoder init | encoder final states → decoder states (`pass_hidden_state`) | B | `encode` | |
| A12 | Output | Dense(V_gloss, no bias) on the attention vector | B | `output_layer` | |
| A13 | Loss | Σ token CE / batch size | A (CE), B (reduction) | `AttnSeq2Seq.loss` | `test_loss_masking` |
| A14 | Optimiser | Adam(lr = 1e-5, β = 0.9/0.999, ε = 1e-8), global-norm clip 5 | A (Adam, 1e-5), B (clip, β) | `train.py` | |
| A15 | Schedule | 30 epochs | A | `train.py` | |
| A16 | Batch size | 1 → 212,880 updates. Makes lr 1e-5 over 30 epochs plausible. | B\* | config | |
| A17 | Init | glorot-normal (TF1 truncated-normal variant) | B\* | `init_weight_` | |
| A18 | Seed | 285 | B\* | config | |
| A19 | Decoding | beam search, width 3, no length penalty, max length round(2 × batch-max source length), output beam 0 | A (beam), B\* (3), B (rest) | `beam.py` | beam vs greedy, exhaustive |
| A20 | Selection | best dev BLEU-4 checkpoint, evaluated every epoch (tf-nmt evaluates every N steps) | B / C (interval) | `train.py` | |
| A21 | Metrics | ported tf-nmt `bleu.py` (BLEU-n, n = 1..4, as the NSLT loop) and `rouge.py` (ROUGE-L "F" with β = P/R, mean over sentences) | B | `evaluation/nmt_metrics.py` | **bit-exact vs original scripts** |

The original toolchain itself (Python 2.7 / TF 1.3) cannot use the cluster's Blackwell GPUs, and there is no container runtime. It is kept unchanged in `third_party/` for reference. A CPU-only TF1 run was judged out of scope: about 212k batch-1 steps of a 60M-parameter model is days of CPU time. See ENVIRONMENT_SETUP.md.

## Stage B: Gloss → pose (`src/slp/pose/`)

| # | Component | Decision | Tag | Code | Test |
|---|---|---|---|---|---|
| B1 | Pose estimator | OpenPose COCO-18 body model (CMU caffemodel converted to PyTorch, `body_pose_model.pth`, sha256 25a948c1…). Network definition written by us. | A (OpenPose), C (model choice) | `openpose.py` | shape test |
| B2 | Inference | single scale, image height → 368, stride 8, pad 128, BGR/256 − 0.5 (CMU demo pre-processing); fp16 | B (demo), C (single scale, fp16) | `OpenPoseExtractor` | |
| B3 | Decoding | per-joint heat-map maximum after Gaussian σ = 3 smoothing; conf < 0.1 → missing. One interpreter per frame, so multi-person PAF parsing is skipped. | C | `decode_peaks` | `test_decode_peaks` |
| B4 | Joint selection | head = Nose; COCO-18 → [0, 1, 2, 3, 4, 5, 6, 7, 8, 11]; BODY_25 → [0, 1, 2, 3, 4, 5, 6, 7, 9, 12] | A (10 joints), B (indices), C (head) | `joints.py` | `test_joint_maps` |
| B5 | Missing joints | linear temporal interpolation of short gaps before normalisation; frames lacking neck or shoulders → NaN | C | `interpolate_missing` | ✓ |
| B6 | Normalisation | Eq. 3–5 literally, per frame, abs(·) = Euclidean norm. Variant: per-sequence median (keeps sway). Zero or invalid shoulder width → NaN frame. | A / C | `normalize.py` | `test_normalisation_*` |
| B7 | Reference skeleton | median skeleton of the target (fine-tuning) signer | C | `scripts/build_lut.py` | |
| B8 | Gloss boundaries | **uniform segmentation** of each sentence (PHOENIX14T has no gloss timing). Extension: DTW re-segmentation against templates. | C | `lut.py` | `test_lut_*`, `test_segment_by_templates` |
| B9 | DTW | steps (1,0),(0,1),(1,1); cost = mean per-joint Euclidean distance over jointly observed joints | C | `dtw.py` | `test_dtw_identity_and_shift` |
| B10 | Eq. 6 | warp each example onto the reference's time axis (mean of matched frames), then average (NaN-aware). Reference = first example (literal "Skel_norm0"); extension: DTW medoid. Groups capped at 200 random examples for tractability. | A / C | `dtw_mean`, `GlossLUT` | ✓ |
| B11 | Sentence pose | concatenate templates. Unknown gloss: skip. Extension: linear blending. | A (concat, implied) / C | `sequence_for` | ✓ |

## Stage C: Generation (`src/slp/generation/`)

| # | Component | Decision | Tag | Code | Test |
|---|---|---|---|---|---|
| C1 | Heat map | 128×128×10 binary discs, radius 3 px; missing joint = empty channel | A / C (radius) | `pose/heatmap.py` | ✓ |
| C2 | Encoder | Figure-2 channel plan exactly; 4×4 stride-2 convs, BN (not first), LeakyReLU 0.2; heat map max-pool-resized and concatenated before every conv stage and FC1; FC 16,544→8,192→200; heat-map FC 163,840→100; concat 300 | A (plan), C (kernels/BN/act) | `Encoder` | `test_gan_shapes_match_figure2` |
| C3 | Generator | 300 → deconv 4×4×1024; deconv ×4 to 64×64×64 with skip concats (2058/1034/522/266/138 channels as in the figure); resize-conv = nearest ×2 + 3×3 conv → tanh | A (plan), C (details) | `Generator` | ✓ |
| C4 | Discriminator | input concat(I_bp, I, H) = 16 ch; conv 64-128-256-512-512 (stride 2, BN, LReLU) → linear logit | A (inputs), C (arch) | `Discriminator` | ✓ |
| C5 | Losses | Eq. 7–10 with BCE-with-logits; L_pix = mean absolute error; λ_pix = 1 | A / C (mean) | `*_loss` | ✓ |
| C6 | No KL term | none: the paper describes none | A | | |
| C7 | Optimiser | Adam lr 2e-4 → 2e-5 at 20k iterations; β = (0.5, 0.999) (DCGAN) | A / C (β) | `generation/train.py` | |
| C8 | Iterations | 90k multi-signer + 10k single-signer fine-tune | A | config | |
| C9 | Data | **SMILE is restricted** (see DATA_ACCESS.md). Alternative track: PHOENIX14T train frames (9 signers), frame padded to square and resized to 128²; base pose = automatically chosen rest frame per signer (both wrists lowest). | Deviation (C) | `generation/data.py` | |

## Evaluation (`src/slp/evaluation/`)

| Item | Decision | Tag |
|---|---|---|
| Text2Gloss | BLEU-1..4 + ROUGE-L(tf-nmt), dev for selection, test for the final model only | A / B |
| Pose mapping | DTW-aligned mean joint error (normalised pixels) between the LUT sequence and the GT OpenPose sequence on dev/test | C (supplementary) |
| Generation | SSIM, PSNR, LPIPS vs GT frames; pose adherence = OpenPose re-detection error on generated frames | C (supplementary; the paper is qualitative only) |
