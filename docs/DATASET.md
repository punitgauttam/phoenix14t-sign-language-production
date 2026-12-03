# Datasets

## PHOENIX14T: verified contents

Extracted to `/scratch/punit.kumar.pg26/stoll-bmvc2018/data/phoenix14t/PHOENIX-2014-T-release-v3/`. The archive is 41,699,758,035 bytes, equal to the HTTP Content-Length. Extracted size is 41 GB, with **947,756 PNG frames**.

```text
PHOENIX-2014-T/
├── annotations/manual/PHOENIX-2014-T.{train,dev,test}.corpus.csv          # '|' sep: name|video|start|end|speaker|orth|translation
│                      PHOENIX-2014-T.train-complex-annotation.corpus.csv   # richer train glosses (see below)
├── evaluation/sign-recognition/ (sclite WER)   sign-translation/{bleu.py,rouge.py}
├── features/fullFrame-210x260px/{train,dev,test}/<name>/images%04d.png     # 210×260 px, 25 fps
└── models/languagemodels/phoenix-2014-t.gloss.train.ngram-M4.sri.lm.gz
```

`start`/`end` are **−1 for every segment: there is no gloss- or frame-level timing**. The README says segment boundaries came from PHOENIX-2014 or from an automatic alignment. This confirms that the paper's "group skeletal sequences by gloss annotations" needed an unstated segmentation step (deviation D7).

Validation report: `reports/data/phoenix_validation.json`, from `scripts/validate_phoenix.py`.

| | train | dev | test | paper |
|---|---|---|---|---|
| sequences | 7,096 | 519 | 642 | 8,257 total ✓ |
| signers | 9 | 9 | 9 | 9 ✓ |
| gloss vocab (official annotation) | **1,085** | 393 | 411 | 1,066 ✗ (see KNOWN_ISSUES) |
| German vocab | **2,887** | 951 | 1,001 | 2,887 ✓ |
| gloss tokens | 55,247 | 3,748 | 4,264 | |
| German tokens | 99,081 | 6,820 | 7,816 | |
| gloss OOV token rate vs train | n/a | 0.37% (12 types) | 0.45% (19 types) | |
| German OOV token rate vs train | n/a | 0.84% | 0.77% | |
| frames / sequence (200-sample check) | mean 120, 17–368 | 106, 17–251 | 101, 17–242 | |
| missing frame directories | 0 | 0 | 0 | |
| frame size | 210×260 | 210×260 | 210×260 | |

Signer distribution in train: Signer01 1,862; Signer05 1,629; Signer04 1,056; Signer08 848; Signer07 768; Signer03 582; Signer09 233; Signer02 83; Signer06 35.

### Leakage checks
- No sample name occurs in more than one split.
- Identical (German, gloss) pairs: 7 train∩dev and 12 train∩test. Identical German sentences: 20 train∩test.
- These are natural duplicates in weather broadcasts (greetings, short stock phrases). They are inherent to the official split, are reported here, and are not removed.

### Text2Gloss inputs: NSLT files vs the official annotation
Checked per sample name, using the NSLT `.sign` path files to align the NSLT line order with the CSV order:

| | German (`.de`) | glosses (`.gloss`) |
|---|---|---|
| train | official translation + `" ."`, 7,096/7,096 | **= train-complex-annotation, 7,096/7,096**; only 725/7,096 equal the official simple annotation |
| dev | official + `" ."`, 519/519 | = official, 519/519 |
| test | official + `" ."`, 642/642 | = official, 642/642 |

The complex annotation contains tokens that the dev/test protocol does not use:
- `__ON__` 2,560, `__OFF__` 2,753, `__PU__` 897, `__HOLD__` 679, `__LEFTHAND__` 442, `__EMP__` 304;
- `loc-` prefixes (e.g. `loc-REGION` 933) and `cl-` prefixes (e.g. `cl-KOMMEN` 752);
- `-PLUSPLUS` suffixes.

Together these are 17% of NSLT train tokens, against 0.6% (24 tokens, all `neg-`/`poss-`) in dev references. Mean target length: 9.55 for NSLT train, 7.79 for official train, 7.22 for dev. Which train annotation the authors used for Text2Gloss is not stated. The paper's gloss vocabulary (1,066) is closer to the simple annotation (1,085) than to the complex one (1,232). We run both, as **T2G-B0** (NSLT files) and **T2G-B1** (official train annotation, `data/phoenix14t/official_gloss/`). This is a single controlled change.

The paper's Table 2 shows German with umlauts transliterated (e.g. *unbestaendig*, *suedosten*). Transliteration of the train vocabulary is collision-free (2,888 → 2,888 types), so it does not change the model's input; we keep the NSLT spelling.

### Official evaluation scripts
`evaluation/sign-translation/{bleu.py,rouge.py}` differ from tf-nmt's `scripts/{bleu,rouge}.py` only in whitespace and comments (diff checked). Our port is bit-exact with tf-nmt (`tests/test_metrics.py`), so it is also exact with the official scripts.

## SMILE

Restricted, so not available (see DATA_ACCESS.md). The generator uses the PHOENIX alternative track (deviation D5).

## Derived data (scratch)

| Path | Content |
|---|---|
| `nslt_text/` | NSLT Text2Gloss files + SHA256SUMS |
| `official_gloss/` | same, but train glosses = official simple annotation, + SHA256SUMS |
| `bpe1000/`, `bpe2000/` | source-side BPE variants (train-only merges) |
| `pose_openpose_coco18/{split}/shard_*.npz` | OpenPose keypoints per sample [T, 18, 3] |
| `frame_cache128_s4/` | 128×128 frames (stride 4) + 10-joint keypoints, for the generator |
