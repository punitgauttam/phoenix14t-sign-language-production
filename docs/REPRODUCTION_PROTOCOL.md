# Reproduction protocol

All commands run from the project root. `PY=$SLP_SCRATCH/envs/slp/bin/python`.

## 0. Environment and tests (login node)
```bash
conda env create -f environment.yml -p $SLP_SCRATCH/envs/slp && $SLP_SCRATCH/envs/slp/bin/python -m pip install -e .
$PY -m pytest
```

## 1. Data
```bash
# PHOENIX14T (public, 41.7 GB) -> scratch, then extract
cd $SLP_SCRATCH/data/phoenix14t/raw && wget -c https://www-i6.informatik.rwth-aachen.de/ftp/pub/rwth-phoenix/2016/phoenix-2014-T.v3.tar.gz
tar xzf phoenix-2014-T.v3.tar.gz -C ..          # via slurm/cpu_job or on the login node
$PY scripts/validate_phoenix.py --out reports/data/phoenix_validation.json
```
The Text2Gloss text files come from NSLT `Data/` (`third_party/nslt/Data`), copied to `data/phoenix14t/nslt_text/` with `SHA256SUMS`.

## 2. Text2Gloss baseline (paper config)
```bash
sbatch slurm/text2gloss_train.sbatch configs/text2gloss/baseline_paper.yaml T2G-B0-paper-s285
# resubmit the same line to resume after a timeout/preemption (trainer exits 3 on USR1)
sbatch slurm/text2gloss_eval.sbatch configs/text2gloss/baseline_paper.yaml T2G-B0-paper-s285 dev
sbatch slurm/text2gloss_eval.sbatch configs/text2gloss/baseline_paper.yaml T2G-B0-paper-s285 test   # final model only
```
Outputs go to `/scratch/.../experiments/text2gloss/<EXP>/`: `best.pt`, `best_dev.hyp`, `*_eval_*.hyp`, `*.metrics.json`.

## 3. Pose extraction, LUT, frame cache
```bash
for s in train dev test; do sbatch slurm/pose_extract.sbatch $s; done
sbatch slurm/cpu_job.sbatch scripts/build_lut.py --exp-id LUT-B0-uniform --out /scratch/.../experiments/pose/LUT-B0-uniform.pkl
sbatch slurm/cpu_job.sbatch scripts/build_frame_cache.py
```

## 4. Generation (alternative track: PHOENIX frames)
```bash
sbatch slurm/generation_train.sbatch configs/generation/baseline_paper.yaml G-B0-paper
$PY scripts/eval_generation.py --exp-dir /scratch/.../experiments/generation/G-B0-paper --split dev   # GPU job
$PY scripts/produce_videos.py --gen-exp ... --lut ... --t2g-hyp <dev hyp> --split dev --out outputs/videos
```

## Rules
- Select on dev only. Test is decoded once per final configuration.
- Never copy paper numbers into experiment outputs. Paper values live only in report tables, labelled "paper".
- Every run gets a unique `--exp-id`, plus a hypothesis in its config, and a registry entry.
