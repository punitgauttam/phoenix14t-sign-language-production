# Known issues, deviations and risks

## Deviations from the paper (each one is also tagged in METHOD_IMPLEMENTATION.md)

| ID | Deviation | Why | Impact |
|---|---|---|---|
| D1 | PyTorch re-implementation instead of TF 1.3 / tf-nmt | TF1 cannot use Blackwell GPUs; no container runtime | numerics differ slightly (fp32 kernels, RNG). Semantics unit-tested. |
| D2 | Batch 1, glorot-normal init, beam 3, seed 285 taken from the NSLT fork | not in the paper (lr 1e-5 matches the NSLT default exactly) | if Text2Gloss used other values, the baseline may differ |
| D3 | Uni-directional encoder, no residual, no source reversal | tf-nmt defaults; the paper is silent | ablated as extensions |
| D4 | Dev evaluation every epoch for checkpoint selection | tf-nmt evaluates on a step schedule | selection granularity only |
| D5 | **Generator trained on PHOENIX14T frames, not SMILE** | SMILE is access-restricted (Zenodo 7701457) | not an exact reproduction of Sec. 4.3. Fewer signers (9 vs 40); lower resolution source (210×260 vs 1920×1080). |
| D6 | OpenPose: converted COCO-18 caffemodel in PyTorch, single scale, single-person peak decoding | OpenPose binary not available; one person per frame | keypoints close to OpenPose but not identical to the authors' run |
| D7 | Uniform gloss segmentation for the LUT | PHOENIX14T has no gloss timing; the paper does not say how boundaries were found | a key unknown; DTW re-segmentation studied as an extension |
| D8 | Head = Nose; abs(·) in Eq. 4 read as the Euclidean norm; per-frame normalisation | unspecified | documented choice |
| D9 | GAN layer details (kernels, BN, activations, D architecture, batch 16, β 0.5) | unspecified; DCGAN rules | figure-level channel plan is exact |
| D10 | L_pix uses mean (not sum) absolute error | unspecified | relative weight of L_ga vs L_pix |
| D11 | GAN trained on every 4th frame (stride-4 cache) | storage/IO; adjacent frames are near-duplicates | negligible |

## Unresolved discrepancies

- **Gloss vocabulary**: the paper reports 1,066 and the PHOENIX14T train files contain 1,232 gloss types. The German side matches: 2,887 in the paper vs 2,888 in the files. The 1,066 figure is copied from Camgoz et al. 2018. We have not found a normalisation that yields 1,066. It does not affect the evaluation, since references are the raw gloss lines.
- **SMILE signer count**: 42 in the paper vs 16 + 22 = 38 in the Zenodo description.
- **Authors' checkpoint unavailable** (Dropbox link dead), so their outputs cannot be re-scored with our metric code.

## Engineering issues encountered

- `pip install torch` into a Lustre-hosted env failed with `OSError: [Errno 14] Bad address` inside `shutil.copyfileobj` while writing wheel contents. It was reproducible with and without the pip cache and with TMPDIR on Lustre or local disk. **Workaround:** install the large wheels one at a time with `--no-cache-dir --no-deps` (`scripts/install_env.sh`).
- `cihancamgoz.com` fails TLS verification (certificate host mismatch), so the author copy from `personalpages.surrey.ac.uk` was used.
- QoS `general` jobs get about 5,000 priority vs about 88,000 for `course`, so all jobs use `course`. `course` allows 1 GPU per user, which serialises GPU jobs. Lower-priority `general` jobs can run in parallel.
- Compute nodes have no internet: weights (OpenPose, LPIPS AlexNet) are pre-downloaded to scratch.
