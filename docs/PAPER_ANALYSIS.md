# Paper analysis: Stoll, Camgoz, Hadfield & Bowden, *Sign Language Production using Neural Machine Translation and Generative Adversarial Networks*, BMVC 2018

Source read: author copy `personalpages.surrey.ac.uk/s.hadfield/papers/Stoll18.pdf`, 12 pages, sha256 `5515dcbe…`, stored at `/scratch/…/downloads/paper/Stoll18.pdf`. The `cihancamgoz.com` copy failed TLS verification (certificate host mismatch), so it was not used. Every page was read, including Figure 1, Figure 2 (rendered at 600 dpi to read the layer labels), Tables 1–3 and the references.

Tags used throughout:
- **[A]** explicitly stated in the paper.
- **[B]** discoverable from the authors' code or toolchain.
- **[C]** not specified, so an engineering decision is needed.

## 1. Motivation

- Deaf signers' first language is a sign language. Written spoken language is not a substitute for it.
- Avatar-based production needs costly motion capture or hand-built parametric models, and gloss-concatenation systems lose non-manual information.
- The paper proposes a data-driven pipeline that needs only minimal gloss- and skeleton-level annotation. It generates sign *video* directly, with no avatar.

## 2. Problem formulation

Input: a spoken German sentence S_N = {w_1 … w_N}. Output: a video of a person signing its DGS translation. The task is decomposed into three stages [A]:
1. **Text → gloss** with NMT.
2. **Gloss → 2D skeletal pose sequence** with a learned lookup table (LUT).
3. **Pose (+ signer appearance) → image frames** with a convolutional encoder plus a conditional GAN, applied frame by frame.

## 3. Contributions (as claimed)

1. An NMT-based continuous text-to-gloss network, followed by conversion into pose sequences.
2. A generative network conditioned on pose and appearance that needs no refinement network.
3. "The first end-to-end spoken language-to-sign-language video translation system without the need for costly motion capture or an avatar."

## 4. Architecture and every processing stage

### 4.1 Text2Gloss (Sec. 3.1, 4.2)

- Encoder-decoder [Sutskever et al.] with Luong attention [A].
- o_{1:N}, h_S = Encoder(S_N) (Eq. 1). gloss_m = argmax Decoder(h_S, α(o_{1:N}), gloss_{m−1}) (Eq. 2) [A].
- **4 encoder and 4 decoder layers, 1000 GRUs each** [A].
- Luong attention "as it utilises both encoder and decoder outputs during context vector calculation" [A].
- Training uses cross-entropy over the glosses at each step [A]. Testing uses a **beam-search** decoder [A]; the beam width is not given [C].
- **Adam, learning rate 1e-5, 30 epochs, dropout 0.2 on the GRUs** [A].
- The models were trained with "an earlier version of Luong et al.'s NMT code (tf-1.2 branch)" [B, from the text2gloss README]. That fixes the attention/GRU/beam semantics (see METHOD_IMPLEMENTATION.md).
- Not given [C]: batch size, embedding size, uni- vs bi-directional encoder, residual connections, source reversal, initialisation, gradient clipping, max lengths, beam width, length penalty, vocabulary construction, checkpoint selection.

### 4.2 Gloss → skeletal pose (Sec. 3.2)

- OpenPose [Cao et al.] 2D joints. Lower body is ignored. **10 joints: head, neck, shoulders, elbows, wrists, hips**, as pixel (x, y) [A].
- Normalisation to a chosen reference skeleton [A]:
  - (3) translate so the necks coincide: Skel_T = Skel + (N_ref − N_in);
  - (4) scale factor from shoulder widths: f = |Sl_ref − Sr_ref| / |Sl_in − Sr_in|;
  - (5) scale about the reference neck: Skel_norm = N_ref + (Skel_T − N_ref)·f.
- LUT construction [A]: group all skeletal sequences by gloss "using their gloss annotations", DTW-align each group's sequences, and average (Eq. 6): Skel_gloss = (1/i) Σ_j DTW(Skel_norm_j, Skel_norm_0).
- Inference [A, Fig. 1]: look up the mean sequence of each predicted gloss to form the pose sequence. Concatenation is implied by Fig. 1; any transition handling is not described [C].
- Not given [C]:
  - which OpenPose model (COCO-18 or BODY_25);
  - which joint represents "head";
  - handling of missing or low-confidence joints;
  - whether normalisation is per frame or per sequence;
  - the vector meaning of abs(·) in Eq. 4;
  - how Skel_norm_0 is chosen;
  - the DTW frame distance and warping convention;
  - **how gloss time boundaries are obtained**. PHOENIX14T has no gloss-level timing (see DATASET.md). This is the biggest hidden detail of the pipeline.

### 4.3 Pose-conditioned sign generation (Sec. 3.3, Fig. 2)

- A convolutional image encoder **E**, then a conditional DCGAN-style generator **G** and discriminator **D** [A]. The DCGAN design rules of [Radford et al.] were "adapted" [A].
- E takes an image of the signer in a **base pose (not signing)** [A].
- The skeleton is a **128×128×10 binary heat map**. It is resized and concatenated to the input before each of the **five convolution stages** and before the **first FC layer**. The full-size heat map goes through its own FC layer, and that vector is concatenated with the image embedding [A].
- G uses **up-convolution and resize-convolution**, with **skip connections** from the encoder [A].
- Figure 2 tensor sizes, read from the figure [A]:
  - E: 128²×3 → concat 128²×13 → conv 64²×64 → concat 64²×74 → conv 32²×128 → concat 32²×138 → conv 16²×256 → concat 16²×266 → conv 8²×512 → concat 8²×522 → conv 4²×1024 → concat 4²×1034 → FC 1×8192 → FC 1×200 → concat 1×300. The 100-d heat-map embedding follows from 300 − 200.
  - G: deconv 4²×1024 → concat 4²×2058 → deconv 8²×512 → concat 8²×1034 → deconv 16²×256 → concat 16²×522 → deconv 32²×128 → concat 32²×266 → deconv 64²×64 → concat 64²×138 → resize-conv 128²×3.
  - Skip sources are the encoder's concat tensors (1034 = 1024 + 10, etc.).
- D receives (base-pose image, real or generated image, heat map) [A]. Its architecture is not described [C].
- The paper calls the network a "VAE/GAN hybrid", but **no KL or variational term is described**: the encoder outputs a deterministic vector, and the only losses are Eq. 7–10. We implement no KL term.
- Not given [C]: kernel sizes, strides, normalisation layers, activations, D architecture, batch size, Adam β's, heat-map disc radius, pixel-loss reduction (mean or sum), loss weighting beyond "L_ga + L_pix", data augmentation, and the image pre-processing for SMILE (1920×1080 Kinect frames → 128×128).

### 4.4 Losses (Sec. 3.3.3) [A]

- (7) L_dis = L_ce(D(I_bp, I_tp, H_sk), 1) + L_ce(D(I_bp, Î_tp, H_sk), 0)
- (8) L_ga = L_ce(D(I_bp, Î_tp, H_sk), 1)
- (9) L_pix = |I_tp − Î_tp|
- (10) L_gen = L_ga + L_pix
- E is treated as part of G and trained jointly with it.

## 5. Datasets (Sec. 4.1)

- **PHOENIX14T** [Camgoz et al. CVPR 2018], used for text → gloss. It has 8,257 sequences, 9 signers, a gloss vocabulary of 1,066 and a German vocabulary of 2,887 [A]. Its normalised OpenPose skeletons also build the LUT and drive the "GAN" evaluation (Sec. 4.3) [A].
- **SMILE** DSGS dataset [Ebling et al. LREC 2018], used to train the generator [A]. It has 42 signers × 100 isolated signs × 3 repetitions in Swiss German Sign Language. It is multi-view, and only the **Kinect colour stream** is used.

## 6. Training details (Sec. 4.3)

- GAN: trained on **40 signers for 90,000 iterations**, then **fine-tuned on one signer for 10,000 iterations**. **Adam, lr 2e-4, lowered to 2e-5 after 20,000 iterations** [A]. Batch size and β's are not given [C].
- Inference speed is about **4 s per frame** [A]. Hardware is not stated.

## 7. Evaluation protocol and results

- **Text2Gloss**: BLEU-1..4 and ROUGE-L F1 on PHOENIX14T dev/test [A]. The metric implementation is the tf-nmt/NSLT `bleu.py`/`rouge.py` [B] (see EVALUATION.md).

Table 1 (paper):

| | dev B1 | B2 | B3 | B4 | ROUGE | test B1 | B2 | B3 | B4 | ROUGE |
|---|---|---|---|---|---|---|---|---|---|---|
| Gloss2Text [2] (*reverse direction, reference only*) | 44.64 | 31.71 | 24.31 | 19.68 | 44.91 | 44.47 | 31.00 | 23.37 | 18.75 | 43.88 |
| **Text2Gloss (paper)** | **50.15** | **32.47** | **22.30** | **16.34** | **48.42** | **50.67** | **32.25** | **21.54** | **15.26** | **48.10** |

The Gloss2Text row is the opposite translation direction, taken from Camgoz et al. 2018. It is **not a baseline** for Text2Gloss and we never compare against it.

- **Table 2**: four qualitative example translations.
- **Sign video generation**: **qualitative only** (Table 3). Four sequences, with every 10th frame shown, under three conditions:
  - "GAN": GT PHOENIX skeletons → generator;
  - "LUT + GAN": GT glosses → LUT → generator;
  - "FULL": text → NMT → LUT → generator.
  These are compared visually with PHOENIX GT frames. **No quantitative image or pose metric is reported** for generation.

## 8. Ablations

The only ablation is the qualitative three-stage comparison above. There is no numeric ablation of architecture or loss choices.

## 9. Limitations (stated and observed)

- Stated: low output resolution (128×128) and blurry face and hands; much more work is needed to compete with avatars.
- Observed:
  - The pose representation has 10 body joints and **no hand shape or face**, so linguistically essential manual and non-manual features cannot be represented.
  - The LUT concatenates isolated mean motions: there is no co-articulation, prosody or transitions.
  - Averaging DTW-aligned sequences smooths motion and shrinks its amplitude.
  - Evaluation of video is purely qualitative.
  - The generator is trained on SMILE (DSGS isolated signs) but driven by PHOENIX (DGS continuous) skeletons, so there is a domain gap.
  - The gloss segmentation method for PHOENIX is unspecified.

## 10. Missing implementation details (summary)

See `METHOD_IMPLEMENTATION.md` for the decision made for each item. Each one is listed in `docs/KNOWN_ISSUES.md` and `reports/BASELINE_REPRODUCTION.md` as a deviation risk.

| Item | Status |
|---|---|
| NMT batch size, init, beam width, clipping | [B*] taken from the same lab's NSLT fork defaults (batch 1, glorot-normal, beam 3, clip 5, Adam 1e-5); not confirmed for Text2Gloss |
| Bi- or uni-directional encoder, residual, source reversal | [C] tf-nmt defaults (uni, no residual, no reversal); others are ablations |
| Checkpoint selection | [B] tf-nmt keeps the best-dev-BLEU checkpoint; the released model is named `text2gloss_best_model` |
| OpenPose model, head joint | [C] COCO-18 converted caffemodel, Nose |
| Gloss timing for the LUT | [C] uniform segmentation (baseline), DTW re-segmentation (extension) |
| GAN layer hyper-parameters, D architecture, batch | [C] DCGAN rules |
| Pixel-loss reduction | [C] mean |
