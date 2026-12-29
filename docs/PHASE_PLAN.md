# Dataset, Detector and Calibration Implementation Plan

This plan turns the Phase 1 roadmap into small, reviewable commits. Work stops at
the end of every phase so the changes can be reviewed, tested and committed before
the next phase starts.

Ground rules that apply to every phase:

- All images, dataset copies, manifests and model checkpoints stay local and
  gitignored; never commit dataset media or weights.
- Code is MIT-licensed and fully local-capable. Data/weights retain the license of
  the sources they come from (some public datasets are research/non-commercial).
- No benchmark number, score or pretrained detector weight is invented. A result is
  only reported after running on the documented split.
- Existing Phase 1 module contracts, graceful fallback behaviour and Phase 2/3
  scope boundaries stay intact.

---

## Phase 1 — Dataset tooling and image-generation guide

**Goal:** make it possible to collect a traceable, leakage-safe dataset while the
rest of the work is still being built.

Deliverables:

- [x] Image-generation guide with a balanced prompt bank, provider priorities,
  pacing, naming and licensing rules (`docs/IMAGE_GENERATION_GUIDE.md`).
- [x] Phase plan and explicit review/commit boundaries (this file).
- [x] Dataset directory and workflow documentation (`data/README.md`).
- [x] Manifest schema, validation, hashing, duplicate/near-duplicate checks,
  grouped train/validation/calibration/test splitting, normalization, social-copy
  derivation and ImageFolder export (`trueframe/datasets.py`).
- [x] Dataset CLI (`scripts/dataset.py`) with `validate`, `stats`, `import-generated`,
  `normalize`, `social`, `split`, `dedupe` and `export` subcommands.
- [x] Optional public-subset fetchers (`scripts/fetch_public_subset.py`) for
  OpenFake and the MLLM-Generated Image Dataset; small subsets only, opt-in, never
  run automatically.
- [x] Tests for all dataset tooling that do not require network access or real
  dataset downloads.
- [x] README update describing the new dataset workflow.

Not in Phase 1:

- No model training, backbone selection, benchmark numbers or calibration.
- No inference behaviour changes in `deep_learning.py` or the ensemble.
- No bulk dataset download and no committed images.

**Stop for review after Phase 1.** Suggested commit message:
`feat: add dataset tooling and image-generation guide`.

---

## Phase 2 — Lightweight detector benchmark and fine-tuning

**Goal:** choose and train the best light-weight detector for CPU, Apple Silicon
(MPS) and CUDA while keeping inference batched and fast enough for future
streaming/video work.

Deliverables:

- [x] Batched inference in `trueframe/pipeline/deep_learning.py` with automatic
  `cuda` → `mps` → `cpu` device selection (explicit override still supported).
- [x] Backbone shortlist benchmark (frozen linear probe first, then fine-tune the top
  candidates), including lightweight families RepViT, MobileNetV4, EfficientViT
  and EdgeNeXt, with EfficientNet-B4 as a heavier upper bound
  (`scripts/benchmark_detectors.py`).
- [x] Training script upgrades: manifest-driven grouped splits, augmentation,
  early stopping, validation-only threshold/temperature calibration, checkpoint
  metadata including input size, preprocessing, dataset/split hash and metrics
  (`scripts/train_classifier.py`, `trueframe/training.py`).
- [x] Evaluation report with AUC-ROC, TPR@1%FPR / TPR@5%FPR, F1, accuracy, Brier/ECE,
  per-provider / per-category / social-copy slices, model size and CPU/MPS/CUDA
  latency/throughput at batch sizes 1, 8 and 32.
- [x] Candidate ranking/selection logic by robust cross-provider AUROC within a
  tolerance of the best, then latency/size (not by a single in-distribution
  number). Actual trained checkpoints and measured benchmark numbers are not
  fabricated: they require running the workflow on the local dataset in Phase 4.

**Stop for review after Phase 2.** Suggested commit message:
`feat: add lightweight detector benchmark and fine-tuning workflow`.

---

## Phase 3 — Classical threshold and ensemble calibration

**Goal:** replace hard-coded classical thresholds and weights with values fitted
on the calibration split only, using the selected detector as an optional input.

Deliverables:

- Raw-feature export for FFT, noise/SRM, DCT, EXIF and input assessment over the
  manifest calibration split; raw values are kept separate from current scores.
- Regime-aware calibration for FFT (PNG/JPEG, Q-factor, resampling), SRM/noise,
  DCT/ELA and input-assessment cutoffs.
- Readable, versioned calibration config (raw feature → calibrated score mapping,
  per-module weights and ensemble settings); no fitting on validation/test data.
- EXIF rules validated separately, including metadata-spoof cases such as a
  synthetic image carrying camera-like EXIF.
- Freeze calibration, then evaluate once on the held-out test split and report
  overall, per-provider, per-category, social-copy and calibration metrics.

**Stop for review after Phase 3.** Suggested commit message:
`feat: calibrate classical modules and ensemble on labelled data`.

---

## Phase 4 — Final held-out evaluation and documentation

**Goal:** publish an honest end-to-end result and leave the repository easy to
reproduce.

Deliverables:

- Run the frozen pipeline once on untouched test slices: held-out generator /
  HF Spaces families, OpenFake OOD test, fresh user-generated validation and
  social-copy variants.
- Store machine-readable reports under a documented local output path (not raw
  dataset media in git).
- Update README/docs with measured results, dataset/split hashes, checkpoint
  provenance, licenses and known limitations.
- Confirm tests, CLI smoke checks and dependency fallbacks still pass.

**Stop for review after Phase 4.** Suggested commit message:
`docs: publish held-out evaluation and final dataset report`.
