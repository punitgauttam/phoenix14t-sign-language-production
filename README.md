<p align="center">
  <img src="docs/assets/banner.svg" alt="Sign Language Production on PHOENIX14T banner" width="100%">
</p>

# Sign Language Production: German Text → DGS Gloss (PHOENIX14T)

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white)
![Slurm HPC](https://img.shields.io/badge/HPC-Slurm%20%2B%20Blackwell%20GPUs-555)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This repository reproduces and extends Stoll et al., *Sign Language Production using Neural Machine Translation and Generative Adversarial Networks* (BMVC 2018), on the PHOENIX14T benchmark. The official repository contains no training code, so the full pipeline is re-implemented from the paper:

1. **Text2Gloss:** German text → DGS gloss.
2. **Gloss → pose:** a look-up table (LUT) built with DTW averaging.
3. **Pose-conditioned GAN** generator.

The pipeline is a faithful PyTorch port of the original TF 1.3 model, with metrics that match the original scorers bit-for-bit. A 2-layer symbolic Transformer (**SEM-1**), selected on development data only, reaches **test BLEU-4 17.34**, above the published 15.26. A Streamlit demo turns typed or dictated German into a predicted gloss sequence.

## Results at a glance

Corpus BLEU-4 on the PHOENIX14T dev (519) and test (642) splits. Source: [`reports/FINAL_RESULTS_DEC_03.md`](reports/FINAL_RESULTS_DEC_03.md).

| System | Dev BLEU-4 | Test BLEU-4 |
|---|---:|---:|
| Stoll et al., BMVC 2018 (published) | 16.34 | 15.26 |
| Paper protocol re-run here (GRU, Adam 1e-5, 30 epochs) | 5.97 | 5.16 |
| Previous R1 model (improved optimisation) | 14.4705 | 11.9078 |
| **SEM-1 (this repo, symbolic Transformer, 5.0M params)** | **19.6495** | **17.3443 (+2.0843)** |

**How the SEM-1 result was obtained:**

- **Selection and test protocol.** The model and the decoder (beam 3, length penalty 1.0) were chosen on dev only, and the test split was then evaluated once.
- **Seeds.** This is a single-seed result (seed 285).
- **Not a reproduction of the Stoll model.** SEM-1's Transformer, optimiser and training annotation differ from the published GRU recipe, so this is a score comparison on the same BLEU-4 metric family and split.
- **Scorer parity.** The paper does not document its exact scorer or tokenisation, so bit-for-bit scorer parity cannot be confirmed.

**Pose stage (dev):**

| Method | DTW-MJE |
|---|---:|
| LUT with uniform gloss segmentation | 12.13 px |
| Static pose (comparison) | 14.05 px |
| Full text → gloss → pose pipeline (B0 glosses) | 12.67 px |

## Demo

![Streamlit interface: German sentence in, predicted DGS gloss out](docs/assets/ui_screenshot.png)

The screenshot shows the Streamlit interface running locally. A German sentence is typed, or dictated through the browser's Web Speech API (`de-DE`), and SEM-1 predicts the DGS gloss sequence. The trained checkpoint lives on the cluster and is not distributed, so this README shows the interface without a live prediction. Gloss is an intermediate linguistic annotation, not a written sign language, and the app does not generate sign video.

## Architecture

```mermaid
flowchart LR
  T["German sentence"] --> TG["Text2Gloss<br/>GRU + Luong attention + beam (paper)<br/>or SEM-1 Transformer"]
  TG --> G["DGS gloss sequence"]
  G --> LUT["Gloss to pose LUT<br/>OpenPose COCO-18, Eq. 3-5 normalisation,<br/>DTW-averaged per-gloss poses (Eq. 6)"]
  LUT --> P["2D upper-body pose sequence"]
  P --> GAN["Pose-conditioned generator<br/>skip connections, conditional discriminator,<br/>L_ga + L_pix"]
  GAN --> V["Sign video frames"]
  subgraph Eval["Evaluation"]
    BLEU["tf-nmt-compatible BLEU-1..4, ROUGE-L<br/>bit-exact port"]
    DTW["DTW-MJE for poses"]
  end
  G -.-> BLEU
  P -.-> DTW
  UI["Streamlit UI<br/>text or speech input"] --> TG
```

| Component | Status |
|---|---|
| PHOENIX14T data (7096 / 519 / 642) | validated |
| Text2Gloss GRU + Luong + beam (`src/slp/text2gloss`) | modern re-implementation, unit-tested against TF semantics |
| BLEU / ROUGE metrics | bit-exact port, `tests/test_metrics.py` |
| OpenPose skeletons, pose normalisation, DTW LUT (`src/slp/pose`) | re-implemented; uniform gloss segmentation is an approximation (no gloss timing in PHOENIX14T); 827,354 frames extracted |
| Pose-conditioned GAN (`src/slp/generation`) | re-implemented and smoke-tested only; SMILE is access-restricted |

Full status and provenance tags ([A] paper, [B] authors' toolchain, [C] own decisions) are in [`reports/reproduction_status.md`](reports/reproduction_status.md) and [`docs/METHOD_IMPLEMENTATION.md`](docs/METHOD_IMPLEMENTATION.md).

## Highlights

- **Re-implemented from the paper alone.** The official repository has only a README and a dead model link. Every component is re-implemented, with provenance tags recording what comes from the paper and what was a project decision.
- **Bit-exact evaluation.** The original `bleu.py` and `rouge.py` scorers are ported and tested, and the TF GRUCell, AttentionWrapper (Luong) and BeamSearchDecoder semantics are covered by unit tests.
- **A data issue that others copy.** The widely copied NSLT `phoenix2014T.train.gloss` file uses the *complex* annotation protocol, where 17% of tokens are special tokens such as `__ON__` and `loc-`. The dev and test references use the *simple* protocol ([docs/DATASET.md](docs/DATASET.md)).
- **Disciplined selection.** More than 13 configured experiments ran on a Slurm cluster with Blackwell GPUs. Model and decoder choice used dev data only, followed by a single recorded test evaluation with hashed artifacts.
- **Honest reproduction status.** The paper's own recipe was re-run and underfits (test 5.16 vs. 15.26 published). This is reported as "not reproduced" rather than hidden.
- **Speech-enabled demo.** German speech input works through the browser, and inputs over 50 tokens are rejected rather than silently truncated.

## Quickstart

Large files (dataset, pose caches, checkpoints, experiment outputs) live under `$SLP_SCRATCH`, for example `export SLP_SCRATCH=/scratch/<user>/stoll-bmvc2018` on an HPC cluster. If it is unset, a git-ignored `./scratch` folder in the repository is used. Config files refer to it as `${SLP_SCRATCH}`.

```bash
git clone https://github.com/punitgauttam/phoenix14t-sign-language-production.git
cd phoenix14t-sign-language-production
conda env create -f environment.yml -p $SLP_SCRATCH/envs/slp   # torch 2.7.1+cu128
conda activate $SLP_SCRATCH/envs/slp
pip install -e .
pytest                                                          # CPU unit tests
```

Data access is described in [`docs/DATA_ACCESS.md`](docs/DATA_ACCESS.md). Training and evaluation entry points are listed below; the full protocol is in [`docs/REPRODUCTION_PROTOCOL.md`](docs/REPRODUCTION_PROTOCOL.md).

```bash
# Text2Gloss: train, then evaluate on dev
python -m slp.text2gloss.train --config configs/text2gloss/saunders_symbolic.yaml --exp-id SEM1 \
    --set model.emb_scale=true model.dropout=0.3
python -m slp.text2gloss.train --config configs/text2gloss/saunders_symbolic.yaml --exp-id SEM1 \
    --eval-only --checkpoint $SLP_SCRATCH/experiments/text2gloss/SEM1/best.pt --split dev
python scripts/decode_sweep.py --exp SEM1 --beams 1 3 5 10 --lps 0 0.6 1.0   # dev-only decoder sweep

# Pose and generation
python scripts/extract_pose_phoenix.py --split train --out $SLP_SCRATCH/data/phoenix14t/pose_openpose_coco18
python scripts/build_lut.py --exp-id LUT-B0 --out $SLP_SCRATCH/experiments/pose/LUT-B0.pkl
python -m slp.generation.train --config configs/generation/baseline_paper.yaml --exp-id G-B0-paper

# Web interface (bind to localhost; no authentication)
pip install -r requirements-ui.txt
streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

<details>
<summary>Web interface details</summary>

- **Checkpoint.** The UI reads the SEM-1 checkpoint from `$SLP_SCRATCH/experiments/text2gloss/T2G-Saunders-Symbolic-20261203-escale-do0.3/best.pt`. Set `SEM1_CHECKPOINT` to use another compatible checkpoint, or `SEM1_CONFIG` to override the YAML config.
- **Decoding.** The defaults are beam width 3 and length penalty 1.0, with advanced controls in the sidebar. CUDA is used when available, otherwise the CPU.
- **Speech.** The microphone uses the browser's Web Speech Recognition API (`de-DE`), so the browser may use its vendor's speech service. The app itself does not upload or save recordings.
- **Remote access.** On a cluster, forward the port: `ssh -N -L 8501:127.0.0.1:8501 <user>@<hpc-login-host>`. Never bind to a public interface.

</details>

## Repository layout

```
src/slp/
  text2gloss/      GRU + Luong attention, beam search, symbolic Transformer, training
  pose/            OpenPose wrapper, joints, normalisation, DTW, gloss-to-pose LUT
  generation/      pose-conditioned generator and discriminator
  evaluation/      bit-exact BLEU/ROUGE, image and pose metrics
  data/            PHOENIX14T loaders
configs/           text2gloss and generation experiment configs
scripts/           pose extraction, LUT building, decode sweeps, analysis, demos
ui/, app.py        Streamlit interface (inference, speech, input validation)
tests/             CPU unit tests (TF semantics, metrics, pose/GAN, UI)
docs/              paper analysis, method, dataset, protocol, evaluation, known issues
reports/           final results, experiment log, reproduction status, discrepancies
third_party/       upstream reference code used for semantic parity
```

## Limitations and next steps

- **The paper protocol is not reproduced.** The stated recipe (Adam 1e-5, 30 epochs) underfits here, scoring test 5.16 against 15.26 published. SEM-1 beats the published number with a different model and recipe.
- **Single seed and one test run.** Variance across seeds has not been measured.
- **GAN and video stages are incomplete.** SMILE is access-restricted, so the generator is only smoke-tested on a PHOENIX-frame substitute, and the paper's qualitative video results are not reproduced.
- **Approximate gloss segmentation.** The pose LUT uses uniform gloss segmentation because PHOENIX14T has no gloss timing.
- **Weather domain only.** The data covers German weather forecasts, and the model may not generalise to other domains.
  - **Windows tests.** The suite passes on Windows with Python 3.11: **61 passed, 0 failed, 0 skipped** in a fresh virtual environment. POSIX-only requeue signal handling is omitted when `SIGUSR1` is unavailable; text files use explicit UTF-8 encoding.
- **Next steps.** Run multi-seed SEM-1 training, train the full GAN once a suitable video dataset is available, and learn gloss alignment instead of uniform segmentation.

See [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md) and [`reports/implementation_discrepancies.md`](reports/implementation_discrepancies.md).

## License

This repository is licensed under the [MIT License](LICENSE). The `third_party/` folders keep their own upstream licences; each contains its upstream `LICENSE` file.

## Author

**Punit Kumar Gautam**, MS in Artificial Intelligence, Plaksha University. [![LinkedIn](https://img.shields.io/badge/LinkedIn-Punit%20Gautam-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/punit-gautam-a24575251)

Documentation index: [PAPER_ANALYSIS](docs/PAPER_ANALYSIS.md), [METHOD_IMPLEMENTATION](docs/METHOD_IMPLEMENTATION.md), [ARCHITECTURE](docs/ARCHITECTURE.md), [DATASET](docs/DATASET.md), [DATA_ACCESS](docs/DATA_ACCESS.md), [REPRODUCTION_PROTOCOL](docs/REPRODUCTION_PROTOCOL.md), [EXPERIMENT_DESIGN](docs/EXPERIMENT_DESIGN.md), [EVALUATION](docs/EVALUATION.md), [KNOWN_ISSUES](docs/KNOWN_ISSUES.md), [RESEARCH_LOG](docs/RESEARCH_LOG.md).
