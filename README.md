# Sign Language Production: German Text → DGS Gloss (PHOENIX14T)

**Reproduction and extension of Stoll et al. (BMVC 2018), with a Transformer model that beats the published Text-to-Gloss result.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white) ![Slurm HPC](https://img.shields.io/badge/HPC-Slurm%20%2B%20Blackwell%20GPUs-555) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

| System | Dev BLEU-4 | Test BLEU-4 |
|---|---:|---:|
| Stoll et al., BMVC 2018 (published) | 16.34 | 15.26 |
| **SEM-1 (this repo, symbolic Transformer)** | **19.65** | **17.34 (+2.08)** |

**Highlights**
- Re-implemented the full pipeline from the paper alone (the official repo has no training code). It's a faithful PyTorch port of the TF 1.3 GRU + Luong-attention + beam-search model, with unit tests covering the TF semantics and metrics that match the original scorers **bit-for-bit**.
- Found a widely copied data issue: the common NSLT `train.gloss` file uses the *complex* annotation protocol (17% special tokens), while dev/test use the *simple* one ([docs/DATASET.md](docs/DATASET.md)).
- Ran 13+ configured experiments on a Slurm GPU cluster. Model and decoder selection used dev data only, followed by a single recorded test evaluation ([FINAL_RESULTS_DEC_03.md](FINAL_RESULTS_DEC_03.md)).
- Streamlit demo: type or dictate German (Web Speech API) and get the predicted DGS gloss sequence.

---

## Paper being reproduced
Paper: S. Stoll, N. C. Camgoz, S. Hadfield, R. Bowden, *Sign Language Production using Neural Machine Translation and Generative Adversarial Networks*, BMVC 2018.

The pipeline is **spoken German text → DGS gloss sequence → 2D upper-body pose sequence → sign video frames**:
1. **Text2Gloss**: 4-layer, 1000-unit GRU encoder-decoder with Luong attention and beam search (`src/slp/text2gloss`).
2. **Gloss→pose LUT**: OpenPose joints, neck/shoulder normalisation (Eq. 3–5), and DTW-averaged per-gloss templates (Eq. 6) (`src/slp/pose`).
3. **Pose-conditioned generator**: the Figure-2 encoder/generator with skip connections, a conditional discriminator, and L_ga + L_pix (`src/slp/generation`).

> Final results and selection protocol: **[FINAL_RESULTS_DEC_03.md](FINAL_RESULTS_DEC_03.md)**. Experiment log: [reports/experiment_results.md](reports/experiment_results.md).

## Key facts established

- The official repo `neccam/text2gloss` contains **only a README and a (now dead) model-download link**. There is no training, pose or GAN code. Everything here is re-implemented, with provenance tags [A] paper / [B] authors' toolchain / [B\*] same-lab NSLT defaults / [C] our decisions (`docs/METHOD_IMPLEMENTATION.md`).
- The original stack (Python 2.7, TF 1.3) cannot use the cluster's Blackwell GPUs, so the work is a faithful PyTorch port. TF semantics (GRUCell, AttentionWrapper/Luong, BeamSearchDecoder) are covered by unit tests, and the metrics are **bit-exact** with the original `bleu.py`/`rouge.py`.
- **SMILE is access-restricted.** The generator is trained on PHOENIX14T frames instead: an explicit deviation, so Sec. 4.3 is not exactly reproduced.
- Data finding: the widely used NSLT `phoenix2014T.train.gloss` file is the **complex** train annotation (17% of tokens are `__ON__`/`__OFF__`/`loc-`/`cl-`/…), while dev/test references follow the simple protocol (`docs/DATASET.md`).

## Layout
See `docs/ARCHITECTURE.md`. Large files (dataset, pose caches, checkpoints, experiment outputs) live under `$SLP_SCRATCH`, e.g. `export SLP_SCRATCH=/scratch/<user>/stoll-bmvc2018` on an HPC cluster. If it is unset, a git-ignored `./scratch` folder in the repository is used. Config files refer to it as `${SLP_SCRATCH}`.

## Setup
```bash
conda env create -f environment.yml -p $SLP_SCRATCH/envs/slp   # torch 2.7.1+cu128
PY=$SLP_SCRATCH/envs/slp/bin/python
$PY -m pip install -e .
$PY -m pytest                                    # CPU unit tests
```

## Usage
See `docs/REPRODUCTION_PROTOCOL.md`. In short:
```bash
sbatch slurm/text2gloss_train.sbatch configs/text2gloss/baseline_paper.yaml T2G-B0-paper-s285
sbatch slurm/text2gloss_eval.sbatch  configs/text2gloss/baseline_paper.yaml T2G-B0-paper-s285 dev
sbatch slurm/pose_extract.sbatch train
$PY scripts/build_lut.py --exp-id LUT-B0 --out /scratch/.../experiments/pose/LUT-B0.pkl
sbatch slurm/generation_train.sbatch configs/generation/baseline_paper.yaml G-B0-paper
```

## Results
SEM-1 (2-layer symbolic Transformer, 8 heads, d=256, 5.0M params; beam 3, length penalty 1.0) reaches **test BLEU-4 17.34**, compared with the paper's 15.26. Full table, methodology and scorer caveats: [FINAL_RESULTS_DEC_03.md](FINAL_RESULTS_DEC_03.md).

## Running the Web Interface

The Streamlit research prototype performs **German text-to-DGS-gloss prediction**. SEM-1 expects German input, which the interface passes directly to the unchanged best-development checkpoint. It predicts DGS gloss labels and does not create sign videos or animation.

Use the existing HPC environment configured for this project. Its Python environment is `$SLP_SCRATCH/envs/slp`:

```bash
source $SLP_SCRATCH/envs/slp/bin/activate
python -m pip install -r requirements-ui.txt
```

The default checkpoint is read from the project's `SCRATCH_ROOT` convention: `$SLP_SCRATCH/experiments/text2gloss/T2G-Saunders-Symbolic-20261203-escale-do0.3/best.pt`, falling back to the project-defined scratch root. To use a different compatible SEM-1 checkpoint, set `SEM1_CHECKPOINT`. `SEM1_CONFIG` can override the YAML config location; the SEM-1 model overrides are applied by the UI so the selected architecture matches the trained checkpoint. The selected SEM-1 run has dev BLEU-4 19.6495 and final test BLEU-4 17.3443.

Launch on the HPC compute session or approved CPU environment, bound to localhost:

```bash
streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Enter or dictate a German sentence, review/edit the recognized text, then choose **Generate gloss**. The interface displays the original German input and predicted DGS gloss separately. German input is passed directly through the existing SEM-1 tokenizer, vocabulary, and autoregressive beam-search decoder; inputs above 50 tokens are rejected without truncation. The default decoding is beam width 3 and length penalty 1.0. Advanced decoding controls are available in the sidebar. Model weights are cached in the Streamlit process; CUDA is used when available, otherwise inference runs on CPU.

The microphone uses the browser's Web Speech Recognition API with locale `de-DE`; browser support and microphone permission vary. The app itself does not upload or save microphone recordings, but browser recognition may use the browser vendor's speech service. Browser speech synthesis reads only the original German input sentence with a German voice. Predicted gloss is never sent to speech synthesis.

From your workstation, forward that port over SSH (replace the host with your authorized login host):

```bash
ssh -N -L 8501:127.0.0.1:8501 <user>@<hpc-login-host>
```

Then open `http://localhost:8501`. Do not bind to a public interface; this prototype has no authentication. The model is trained on PHOENIX14T weather-domain German and may not generalize to arbitrary domains. Gloss is an intermediate linguistic annotation, not a written sign language.

## Documentation index
`docs/`: [PAPER_ANALYSIS](docs/PAPER_ANALYSIS.md), [METHOD_IMPLEMENTATION](docs/METHOD_IMPLEMENTATION.md), [ARCHITECTURE](docs/ARCHITECTURE.md), [DATASET](docs/DATASET.md), [DATA_ACCESS](docs/DATA_ACCESS.md), [REPRODUCTION_PROTOCOL](docs/REPRODUCTION_PROTOCOL.md), [EXPERIMENT_DESIGN](docs/EXPERIMENT_DESIGN.md), [EVALUATION](docs/EVALUATION.md), [KNOWN_ISSUES](docs/KNOWN_ISSUES.md).

`reports/`: [experiment_plan](reports/experiment_plan.md), [experiment_results](reports/experiment_results.md), [reproduction_status](reports/reproduction_status.md), [implementation_discrepancies](reports/implementation_discrepancies.md).
