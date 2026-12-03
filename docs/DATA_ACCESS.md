# Data access

Each entry records what was checked, when, and the outcome. Nothing was downloaded without first checking size, licence and storage.

## PHOENIX14T (RWTH-PHOENIX-Weather 2014 T)

| Item | Finding (2026-12-03) |
|---|---|
| Official page | https://www-i6.informatik.rwth-aachen.de/~koller/RWTH-PHOENIX-2014-T/ |
| Archive | `https://www-i6.informatik.rwth-aachen.de/ftp/pub/rwth-phoenix/2016/phoenix-2014-T.v3.tar.gz` |
| Size | 41,699,758,035 bytes (HTTP `Content-Length`), Last-Modified 2018-03-29 |
| Access | public HTTP download; no registration or credentials |
| Licence | page links to **CC BY-NC-SA 3.0** (non-commercial research use; share-alike) |
| Citation | Camgoz et al., *Neural Sign Language Translation*, CVPR 2018 |
| Storage | `/scratch/punit.kumar.pg26/stoll-bmvc2018/data/phoenix14t/raw/` (scratch: 187 TB free, no user quota) |
| Download | `wget -c` on the login node, started 00:39 IST, resumable |
| Page `README` link | returns 404, so the README is taken from inside the archive |

**Text files used for Text2Gloss.** The same lab's NSLT repository (`github.com/neccam/nslt`, commit `0695158`, `Data/`) ships the exact tf-nmt input files:
- `phoenix2014T.{train,dev,test}.{de,gloss}`: 7,096 / 519 / 642 lines;
- `phoenix2014T.vocab.{de,gloss}`.

These are copied, with SHA256 sums, to `data/phoenix14t/nslt_text/`. `scripts/validate_phoenix.py` compares them line by line with the official CSV annotations (results in DATASET.md).

## SMILE Swiss German Sign Language Dataset

| Item | Finding (2026-12-03) |
|---|---|
| Reference | Ebling et al., LREC 2018 |
| Host | Zenodo record **7701457** (published 2023-03-06) and the Idiap data page |
| Zenodo API | `access_right: "restricted"`; **no public files** (`files: []`) |
| Content (per Zenodo description) | 100 isolated DSGS signs by 16 L1 and 22 L2 adult signers; Kinect colour MP4 1920×1080 @ 30 fps; Kinect 3D pose CSV; **OpenPose JSON (2D + confidences)**; iLex XML annotations |
| Licence (LREC anthology page) | CC BY-NC 4.0 |
| Status | **Blocked.** An access request on Zenodo (or to Idiap/UZH) by the user is required. We did not attempt to bypass it. |

Note that the Zenodo description counts 38 participants (16 + 22). The paper says 42 signers. This should be checked once access is granted.

**Consequence.** The generation network is trained on a **documented alternative track**: PHOENIX14T train frames, 9 signers, 210×260 px. Fine-tuning uses one PHOENIX signer. This is *not* an exact reproduction of Sec. 4.3. Once SMILE access is granted, `src/slp/generation/data.py` needs only a SMILE frame-cache builder (Kinect colour + OpenPose JSON, BODY_25 or COCO mapping in `pose/joints.py`).

## Authors' pretrained Text2Gloss model

`third_party/text2gloss/download_model.sh` points at `https://www.dropbox.com/s/l7mx1zaaj3z2ds5/text2gloss_best_model.tar.gz?dl=0`.
- `dl=1` and `raw=1` both return a Dropbox HTML **error page** (`Dropbox - Error`, `error_pages__disabled`), about 107 KB.
- `dl.dropboxusercontent.com` returns a 925-byte HTML page.
- A Wayback Machine availability query returned `upstream_error 403`.

**The checkpoint is unavailable**, so the authors' predictions cannot be re-scored. The response body is kept as `downloads/text2gloss_model/dropbox_response.html`.

## OpenPose weights

- `body_pose_model.pth` comes from `huggingface.co/lllyasviel/Annotators` (209,267,595 bytes, sha256 `25a948c16078b0f0…`). It is the CMU OpenPose COCO body caffemodel converted to PyTorch.
- OpenPose's own licence is academic/non-commercial, which is compatible with this research use.
