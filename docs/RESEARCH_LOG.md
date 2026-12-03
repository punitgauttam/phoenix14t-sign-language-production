# Research log (chronological; times are IST)

## 2026-12-03

**00:30 Workspace audit.** Started in `~/projects/sign2gpt-research`. All subdirectories are empty, including `legacy_notes/`, so there are no Sign2GPT notes to quarantine. `~/projects/Sign2GPT` and `/scratch/.../sign2gpt-research/*` are also empty. Nothing was deleted or renamed. New project root: `~/projects/stoll-bmvc2018-sign-language-production`. New scratch root: `/scratch/punit.kumar.pg26/stoll-bmvc2018`.

**00:33 HPC audit** (docs/HPC_ENVIRONMENT.md).
- Partitions `rtx` (MIG slices) and `h200` (not allowed for our QoS).
- QoS: `general` (12 h) and `course` (36 h, account msai-ai-dl).
- No CUDA module or containers; conda via `module load conda/miniforge3`.
- Home quota 20 G.

**00:36 Paper.**
- The cihancamgoz.com PDF failed TLS (host mismatch), so the Surrey author copy was used.
- poppler is not installed, so the Read tool could not render PDFs. Created a scratch env with PyMuPDF to extract text and render pages.
- Read the full paper. Figure 2 was rendered at 600 dpi to read the layer sizes.

**00:37 Official repo.** `neccam/text2gloss` contains **only** README, `download_model.sh` (one Dropbox wget) and the GPL-3 LICENSE. There is no training, GAN or pose code. The README says the models were trained with tf-nmt **tf-1.2** under Python 2.7 / TF ≥ 1.3, and shows an inference command only.

**00:39**
- PHOENIX14T: public, CC BY-NC-SA 3.0, 41.7 GB. Scratch has ample space, so the download was started with `wget -c`.
- Authors' checkpoint: the Dropbox link returns an error page and Wayback gave a 403, so the **checkpoint is unavailable**.

**00:40 Diagnostic `srun` (job 19477).**
- GPU is an RTX PRO 6000 Blackwell (MIG 1g.24gb), driver CUDA 13.3.
- The `curl` test printed nothing, so we assume no internet on compute nodes.
- Implication: TF1 cannot run on these GPUs, so the work proceeds as a PyTorch re-implementation.

**00:41 SMILE.** The Zenodo record 7701457 is **restricted** (no public files). This blocks exact reproduction of Sec. 4.3. Decided on the PHOENIX-frames alternative track, clearly labelled.

**00:43 tf-nmt tf-1.2 and NSLT audit.**
- Read the model, attention, GRU, loss, beam and eval code.
- Key finding: NSLT (the same lab's fork) defaults to **Adam lr 1e-5** (matching the paper), batch size **1**, glorot-normal init, beam width **3** and seed 285. With batch 1, "lr 1e-5 for 30 epochs" is 212,880 updates, which is plausible. With tf-nmt's default batch of 128 it would be only about 1,660 updates. We adopt the NSLT defaults as [B\*].
- NSLT `Data/` ships the PHOENIX14T `.de`/`.gloss` splits and vocabs. The vocab equals the train-split types exactly, so there is no leakage.
- Found the ROUGE "F" quirk (β = P/R).

**00:50 Env.** `pip install torch` failed with `Errno 14 Bad address` (Lustre). Retried with TMPDIR on scratch and with no cache: same failure. Installing the large wheels individually with `--no-deps` worked. torch 2.7.1+cu128 is OK.

**00:55 Code.**
- Metrics port, Text2Gloss model (TF GRUCell, AttentionWrapper/Luong semantics), TF-style beam search, trainer with resume, signal handling and registry.
- Tests: 22 passing. The first run failed because the beam width exceeded the vocabulary in a toy test; fixed by padding with dead beams.

**01:00 Diagnostic job 19478 (`general`)** sat at Priority (about 5k vs about 88k for `course`), so it was cancelled. Switched all scripts to `--account=msai-ai-dl --qos=course`.

**01:03 Diagnostic job 19479 (`course`, 20 min cap).**
- 59.4M parameters, **0.094 s/step**; dev decoding takes about 10 s.
- Early dev BLEU-1 is about 5 (at step 1–3k with lr 1e-5; expected).
- Projected full baseline: about 5.8 h.

**01:00–01:10 Pose and GAN stages implemented.**
- OpenPose COCO network definition (our own code; converted CMU weights from HF), Eq. 3–5 normalisation, DTW / Eq. 6, LUT, heat maps.
- Figure-2 encoder/generator and DCGAN discriminator.
- 36 tests passing. The first normalisation test failed because of a fixture bug: limb lengths were not scaled with shoulder width, so the test was wrong, not the code.

**01:11 Approval.** The user approved the full GPU budget (about 50–60 slice-hours) after seeing the estimate.

**01:12** Submitted **job 19480: T2G-B0-paper-s285** (Text2Gloss baseline, paper config).

**01:15–01:40 Data findings.**
- Validated PHOENIX14T: 8,257 sequences, 9 signers, 947,756 frames, start/end = −1 (no gloss timing).
- NSLT `train.gloss` is identical (7096/7096 lines) to the official **complex** train annotation; dev/test follow the simple protocol. Built `official_gloss/` (simple train, 1,085 types). See DATASET.md.
- Submitted **job 19482: T2G-B1** (official train gloss; single factor vs B0).

**01:40–02:10 External intervention.** B1 job 19482 was found user-held and the pose processes SIGSTOPped. I asked; the user chose "Resume both", so I ran `scontrol release 19482` and SIGCONT.

**Overlap strategy.** Under QoS `course` only one GPU is allowed per user. Batch-1 Text2Gloss is launch-bound, so OpenPose extraction runs as an overlapped step inside B0's allocation (`srun --jobid=19480 --overlap`). Cost: B0 goes from 0.094 to about 0.18 s/step; pose runs at about 72 fps. Dev pose is done; test and train are in progress, resumable per shard.

**Smoke tests (in-sample, dev only, NOT results).**
- SMOKE-lut-dev: 393 templates, DTW-MJE 11.2 px vs 14.1 px for a static pose.
- SMOKE-gan (40 iterations): losses finite, sample grids written. Fixes needed on the way: base-frame split, fine-tune-signer split, and `persistent_workers` when workers = 0.
- GAN speed: 0.28 s/it measured under contention, 1.4 s/it with workers = 0 next to two other processes.

**02:45 B0 trajectory.**
- Dev BLEU-4 by epoch: 0.00 / 2.33 / 2.73 / 2.95 / 3.02 / 3.26 (ep6, best) / 1.67 (ep7). Train ppl about 52 at epoch 7.
- Hypotheses start with `__ON__` and repeat one gloss (e.g. "__ON__ REGEN REGEN REGEN REGEN"), so the model is strongly underfit at lr 1e-5 [A] with batch 1 [B\*].
- B0 is kept unchanged as the paper-protocol run.
- Decision: cancelled the still-pending 19482 (it never started) and submitted **packed job 19495** (one 1g.24gb slice, 22 h limit), holding three runs:
  - T2G-B1-official-s285 (B1, unchanged);
  - T2G-I1-lr1e-4-s285 (B0 + lr 1e-4);
  - T2G-I1b-official-lr1e-4-s285 (B1 + lr 1e-4).
- Each is a single factor vs its parent, selected on dev only. Estimated 14–20 slice-hours, replacing B1 plus the separately planned improvement slot, so the total stays within the approved budget.

**02:50 Mistake.** Started a second train-extraction step (19480.22) without noticing that the original `dev test train` loop had already reached train. Found it at 03:10, by which time both trees were SIGSTOPped by the user. Killing the duplicate (PIDs 3510266, 3510290, 3510291) was blocked by the tool's permission check and is waiting on the user. Lesson: check `ps` inside the allocation before starting any step.

**03:00–03:25 Deadline re-plan (user instruction).**
- Priorities: protect B0; finish Text2Gloss; build the train LUT; a real Text→Gloss→Pose demo; GAN reported as future work (no new GAN training). B1/I1 are optional.
- Findings:
  - Job 19495 would grab the only GPU when B0 ends.
  - The paused pose steps die with job 19480, so the train split must be re-extracted in a new allocation.
  - The "16.67 steps/s" reading was a log-granularity artifact; the real speed is 10.3 steps/s.
  - B0 is limited by one CPU thread.
- Added `scripts/text2pose_demo.py` (smoke-tested), `slurm/post_b0_pipeline.sh` (not submitted), `docs/EXECUTION_STATUS.md` and `reports/data/pose_validation_dev_test.json`.
**03:30** User decisions: cancel 19495 (done); leave both paused pose trees alone. Submitted the post-B0 chain: 19496 test decode (CPU), 19497 train OpenPose (GPU), 19498 LUT (CPU), 19499 demo (CPU), all chained on 19480.

## 2026-12-03 (afternoon session): audit, B1 recovery, stage-1 campaign

**14:30 State found.**
- No jobs were running.
- `sacct` shows **B1 job 19571 was PREEMPTED by QoS at 13:24**: `course` preempts `general` via REQUEUE. It was not interrupted by a user. The SIGTERM handler saved `last.pt` at step 94,021. The automatic requeue at 13:31 crashed in 9 s with `TypeError: RNG state must be a torch.ByteTensor`.
- The proposed `map_location="cpu"` fix had **not** been applied (train.py:115 still had `map_location=device`).

**14:40 Audit findings** (reports/research_audit.md, implementation_discrepancies.md):
- (1) B0 is optimisation-limited:
  - train ppl 101 → 17.6, still falling at epoch 30;
  - raw grad norm 60–450 against clip 5 at every logged step;
  - dev BLEU still rising.
- (2) B0's train targets are the complex annotation:
  - 16.3% special tokens vs 0.8% in the dev refs;
  - `__ON__` appears in 161 of 519 dev hypotheses;
  - complex-vs-simple train BLEU-4 is only 57.4.
- (3) The metric, splits and references are comparable to the paper (bit-exact tf-nmt port; NSLT dev/test refs identical to official).
- (4) Downstream: B0 hypotheses → LUT give DTW-MJE 12.67, vs 12.13 for GT glosses and 14.05 for a static pose.

**14:52 Fixes** (backup in backups/20261203-145222/):
- resume uses map_location=cpu, and RNG tensors are moved to CPU;
- meta.json is preserved on resume;
- debug `--max-steps` runs write no registry entry;
- a requeue after completion does nothing;
- opt-in warmup, plateau and early stopping;
- lr is coerced to float.
New tests/test_t2g_resume.py (bit-exact resume). 44 tests pass.

**14:55 Job 19673** (diagnostic on a *copy* of B1 last.pt):
- All resume checks passed: step 94021, epoch 13, Adam step 94021, CPU and CUDA RNG OK, meta preserved, original sha unchanged.
- The bench part then crashed: `train.lr=5e-4` is parsed by YAML as a *string*. My grep filter hid the traceback. Fixed and tested.
- 19674 (B1, afterok) was cancelled because its dependency could never be satisfied.

**14:56 Job 19675: B1 resumed with the same exp-id** from step 94,021 (course, cn03 1g.24gb).

**14:57 Job 19676** (general QoS, cn02 2g.48gb, requeue-safe):
- Stage-1 R1 grid: batch 32 × lr {2e-4, 5e-4, 1e-3} on simple targets, plus lr 5e-4 on complex targets.
- 4 runs share one slice at 0.42 s/step each.

**15:20** B1 (19675) **preempted again**, this time by a higher QoS (paid/faculty/rfphd preempt course) at about step 110k. It checkpointed on SIGTERM and was requeued.
- 15:24: cancelled the *pending* requeued entry and packed B1 (same exp-id, resume) together with S2 do0.3 / do0.5 / ls0.1 into **19685** (course).
- The 24 h request hit **AssocGrpWallLimit**: the msai-ai-dl user budget is 1800 min, of which 682 were used. Reduced to 6 h. Also reduced to 4 CPUs / 32G so it fits a node.

**15:29** A **concurrent actor** (another session or the user) edited `scripts/build_lut.py` (added `--train-gloss-source` and ID checks; the functions I import are unchanged). It also submitted **19687 t2g-post** (`afterok:19676,19685`), which selects among the six B0/B1/R1 runs and decodes *test*. I did not touch it, and flagged it in next_steps.md. I will not cancel 19685, because 19687 depends on it.

**15:50 R1-simple-lr5e-4 finished:** best dev BLEU-4 **13.80** at epoch 17 (B0 5.97), early-stopped at epoch 27, train ppl 1.4. Clear overfitting after epoch 17.
- R1-complex-lr5e-4: 9.29. So the annotation factor costs −4.5 at a fixed optimiser.

**15:55–16:05 Decode sweep** (dev only, CPU step inside 19676) on R1-lr5e-4 best.pt:
- Every setting of beam {1, 3, 5, 10} × LP {0, 0.6, 1.0} scores 13.2–13.8.
- Beam 3 / LP 0 is best, so decoding is not a lever. LP lengthens outputs (len 0.90 → 0.94) but costs precision.

**16:05** Queued **19708** (general, afterany:19676): S2-plateau, S2-bi, S2-2layer.

**16:52–16:57 Final pipeline (user-approved change to 19687).**
- 19685 was blocked on fair-share priority (about 14k vs 95–118k for jobs ahead). B1 still needed about 3.5 h of GPU after starting, so the 10 PM deadline was at risk. All six selector candidates already had best.pt and best_dev.metrics.json. B1 (5.42 at epoch 15, tracking B0's 5.97 final) cannot overtake the leader (14.47).
- With user approval: `scontrol update jobid=19687 Dependency=` (`afterok:19676` was rejected because 19676 had been purged; it is COMPLETED 0:0, so the dependency was already satisfied). Also TimeLimit 6h→1h, mem 48G→16G, CPUs 8→4 (past steps used ≤1.3 GB and about 2 min). Pre-change state saved in backups/slurm-state/19687-before-20261203-165412.txt.
- 19687 started 16:54:48 on cn04 and COMPLETED 0:0 in 1:52 (MaxRSS 1.7 GB).
- Results:
  - **Winner T2G-R1-simple-b32-lr1e-3-s285, dev 14.47, test 11.91** (B1 48.63, ROUGE 46.15, BP 0.94).
  - LUT 1085 templates, dev DTW-MJE 12.13 vs 14.05 for a static pose.
  - 8 demos.
  - Downstream dev DTW-MJE: winner glosses 12.45, B0 12.67, GT 12.13.
- Caveat: B1 was selected on partial (epoch-15) metrics, shown as complete=False in selection.json. Re-check once B1 finishes. Dev→test drop: 14.47 → 11.91.

**2026-12-04 Streamlit SEM-1 demo.** Added a Streamlit interface around the existing `build`/`build_model`, `Vocab`, project `tokenize`, and TF-style `beam_search` pipeline. The input is German, not English; the UI rejects inputs above the model's 50-token source limit rather than inheriting the training-only truncation. It defaults to the SEM-1 best-dev checkpoint and auto-selects CPU when CUDA is unavailable. The checkpoint, experiment outputs and evaluation pipeline were not changed.
- Added browser-native microphone recognition with `de-DE` locale and browser-native speech synthesis for the natural-language input only. Gloss text is never passed to the speech component. UI disclosure notes that browser recognition may use the browser vendor's service; the app does not store or upload audio itself. No browser was installed, so actual microphone/voice playback could not be exercised in this session.
- Initial checkpoint discovery incorrectly preferred the shell's generic `SCRATCH` value, which points outside the project. Corrected the resolver to use the existing `SLP_SCRATCH`/`SCRATCH_ROOT` convention; SEM-1 then loaded successfully from its recorded checkpoint.
- The first TTS isolation unit test was too broad because it rejected the word “gloss” in a harmless microphone status message. Narrowed it to assert that the speech-synthesis API has exactly one utterance source and it is the input-text variable.
- Verified CPU inference on two German examples with the actual SEM-1 checkpoint: “morgen wird es sonnig .” → `MORGEN MEISTENS SONNE`; “am nachmittag regnet es in der region .” → `NACH MITTAG DANN REGEN`. The UI examples were then checked against the source vocabulary; one was adjusted to avoid an out-of-vocabulary token. Empty and 51-token inputs were rejected; the overlength input remained untruncated.
- Validation: Python compile passed; 3 UI unit tests and all 55 project tests passed. Streamlit 1.68 was installed in a temporary isolated venv (not the project ML environment); AppTest rendered the UI without exceptions, invoked typed-input inference using the real checkpoint, and showed the configured missing-checkpoint error without a traceback. A localhost server smoke check returned HTTP 200 and `/_stcore/health`=`ok`.

**2026-12-04 English-input UI extension.** Changed the app-facing source language to English while keeping SEM-1's model, checkpoint, German tokenizer/vocabulary, and beam-search inference unchanged. A new adapter validates English, translates with local Argos Translate en→de, normalizes the German string to the trained source conventions, enforces the existing source-token limit, and supplies only that German string to SEM-1. The UI shows original English, translated German, and predicted DGS gloss separately and explicitly warns that translation errors can affect predictions. Browser recognition uses `en-US`; browser speech synthesis receives only original English text and selects an English voice. No gloss or German translation is spoken. Recognition may use a browser vendor's own service, as disclosed in the UI.
- Translation choice: Argos Translate is open source and inference is offline/local after setup, so no paid or runtime translation API is required. Its en→de model is a separate ~150 MB download into project scratch; the first installation requires internet access. Runtime/UI dependencies are kept optional in `requirements-ui.txt`; the SEM-1 training environment/checkpoint is untouched.
- Added tests for English validation, German-only handoff into inference, translation failure/overlength rejection before inference, and unchanged direct German SEM-1 inference. Existing voice tests now check that the browser TTS utterance source is exactly the original input string and is configured for an English locale/voice. Browser hardware/service integration remains dependent on browser support and microphone permission; no audio is uploaded by the app.
- Installed Argos Translate 1.11 and its en→de 1.3 package in an isolated temporary UI environment and project scratch, respectively; the SEM-1 training environment and checkpoint were not changed. Configured Argos MiniSBD locally to avoid external sentence-splitting resources. End-to-end CPU check: “It will be sunny tomorrow.” → “Morgen wird es sonnig.” → SEM-1 input `morgen wird es sonnig .` → `MORGEN MEISTENS SONNE`. Streamlit AppTest also submitted typed English through all three displayed stages without errors. Python compilation passed and all 61 tests passed. Browser microphone and audio playback remain untested on physical browser hardware in this environment.
