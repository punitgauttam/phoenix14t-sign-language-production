# Software architecture

```text
stoll-bmvc2018-sign-language-production/          (git-free source tree, /home; small files only)
├── configs/{text2gloss,generation,pose}/   YAML configs; values tagged [A]/[B]/[B*]/[C]; `inherit:` supported
├── src/slp/                                installable package (src layout; `pip install -e .`)
│   ├── text2gloss/  vocab.py data.py model.py beam.py train.py
│   ├── pose/        joints.py openpose.py normalize.py dtw.py lut.py heatmap.py
│   ├── generation/  networks.py data.py train.py
│   ├── data/        phoenix.py                 (PHOENIX14T annotation and frame access)
│   ├── evaluation/  nmt_metrics.py image_metrics.py
│   └── utils/       experiment.py              (seed, config, registry, hardware, signals)
├── scripts/        validate_phoenix.py extract_pose_phoenix.py build_frame_cache.py build_lut.py
│                   analyze_t2g.py prepare_bpe.py eval_generation.py produce_videos.py install_env.sh
├── slurm/          env.sh + *.sbatch (rtx / msai-ai-dl / course; USR1 checkpoint + resume)
├── tests/          CPU unit tests (metrics bit-exact vs originals; TF semantics; pose maths; GAN shapes)
├── third_party/    unmodified text2gloss, tf-nmt tf-1.2, nslt (SOURCES.txt has the commit hashes)
├── experiments/    registry.jsonl (one JSON record per run or evaluation)
├── docs/ reports/
└── outputs/        small copies of final predictions and figures

/scratch/punit.kumar.pg26/stoll-bmvc2018/       (large files)
├── envs/slp/                     conda env
├── downloads/{paper,repo,text2gloss_model}/
├── data/phoenix14t/{raw,PHOENIX-2014-T-release-v3,nslt_text,bpe*,pose_openpose_coco18,frame_cache128_s4}
├── models/openpose/body_pose_model.pth
├── experiments/{text2gloss,generation,pose}/<EXP_ID>/   checkpoints, logs, predictions, metrics
└── logs/slurm/
```

The package is `src/slp/` rather than separate top-level `src/text2gloss` etc. so that the modules are importable as one versioned package (`slp.*`). It matches the requested layout one level deeper.

## Data flow

```text
German text ──Text2Gloss (4×1000 GRU + Luong, beam)──► gloss seq ─┐
PHOENIX frames ──OpenPose──► 18 kp ──select 10──► interpolate ──Eq.3-5──► normalised seqs
                                                    │ uniform / DTW segmentation by gloss
                                                    ▼
                                          Eq. 6 DTW-mean templates = LUT
gloss seq ──LUT──► normalised pose seq ──re-target to signer base skeleton──► 128² binary heat maps
base-pose image + heat map ──E (5 conv + 2 FC, heat map at every stage) ⊕ heat-map FC ──► z(300)
z + skips ──G (deconv ×5, resize-conv)──► frame ;  D(base, frame, heat map) ──► real/fake
```

## Experiment bookkeeping

Every run directory holds:
- `meta.json`: config, hypothesis, hardware, source hash, start time;
- `train_log.jsonl`;
- `last.pt` (resume) and `best.pt`;
- prediction files and `*.metrics.json`;
- `summary.json`: end time, best dev, checkpoint.

Each summary or evaluation is also appended to `experiments/registry.jsonl`. There is no git, so `source_hash` (sha256 over `src/**/*.py`) versions the code.
