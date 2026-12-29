# TrueFrame local data directory

Everything in `data/` except this README and `data/download_*.py` is gitignored.
Images, copied public subsets, derived copies, manifests and generation logs stay
local and are never committed. Do not put dataset media or model weights in git.

## Layout created by the Phase 1 tooling

```text
data/
├── generated/                  # manual gap-provider images (split later)
│   └── <provider>/<category>/<prompt_id>_<nn>.<ext>
├── fresh-validation/           # core fresh validation + held-out HF Spaces
│   └── <provider>/<category>/<prompt_id>_<nn>.<ext>
├── raw/                        # public dataset subsets (OpenFake, MLLM, ...)
│   ├── openfake/
│   └── mllm/
├── normalized/                 # equal-processing copies for training/classical
│   └── <label>/<record-id>.jpg
├── social/                     # test-only recompressed copies
│   └── <label>/<record-id>.jpg
├── generations-export/         # optional ImageFolder export for a split
├── manifest.jsonl              # single local manifest (all records)
└── generation_log.csv          # optional manual metadata sheet
```

The manifest is JSON Lines, one record per asset/variant. Required fields and
shared conventions live in `trueframe/datasets.py`; run
`python scripts/dataset.py validate --help` for checks. Paths in the manifest are
relative to `data/` (the `--root` passed to the CLI).

## Typical workflow

```bash
# 1. Optional public subsets (small streaming pilot; never bulk by default)
pip install -e ".[data]"
python scripts/fetch_public_subset.py openfake \
  --root data --split train --revision v2.0 --max-per-provider 20 \
  --manifest data/manifest.jsonl
python scripts/fetch_public_subset.py mllm \
  --root data --max-per-provider 20 --manifest data/manifest.jsonl

# 2. Import your manual generations (see docs/IMAGE_GENERATION_GUIDE.md)
python scripts/dataset.py import-generated \
  --root data --source-dir generated --manifest data/manifest.jsonl
python scripts/dataset.py import-generated \
  --root data --source-dir fresh-validation --manifest data/manifest.jsonl --lock-test

# 3. Validate, inspect and check duplicates before splitting
python scripts/dataset.py validate --manifest data/manifest.jsonl --root data --check-hashes
python scripts/dataset.py stats --manifest data/manifest.jsonl
python scripts/dataset.py dedupe --manifest data/manifest.jsonl --root data --variant original

# 4. Make metadata-stripped normalized copies for both classes
python scripts/dataset.py normalize \
  --manifest data/manifest.jsonl --root data \
  --max-side 1024 --quality 90

# 5. Assign grouped splits (derived variants stay with their parent group)
python scripts/dataset.py split \
  --manifest data/manifest.jsonl --seed 42 \
  --holdout-provider z-image \
  --holdout-provider hf-heldout-space__some-base-model

# 6. Derive social-media copies ONLY from test-split records
python scripts/dataset.py social \
  --manifest data/manifest.jsonl --root data \
  --from-variant normalized --max-side 1024 --quality 65

# 7. Export one split/variant as an ImageFolder tree for training
python scripts/dataset.py export \
  --manifest data/manifest.jsonl --root data --split train \
  --variant normalized --output data/generations-export/train

# 8. After installing the optional DL extra, run the detector workflow
# (probe/selection uses train + validation only; test stays locked)
pip install -e ".[dl]"
python scripts/benchmark_detectors.py \
  --manifest data/manifest.jsonl --data-root data --stage all --top-k 2 \
  --output-dir reports/detector_benchmark
python scripts/train_classifier.py \
  --manifest data/manifest.jsonl --data-root data \
  --model-name repvit_m0_9 --output trueframe/models/detector.pt
```

Manifest-driven training never reads the `test` split. Temperature and decision
threshold are fitted on `validation` only; checkpoints store input size,
preprocessing, validation metrics and dataset/split fingerprints.

## Splitting and leakage rules

- Splits are grouped by root image: an original and its normalized/social copies
  never land in different splits.
- `--holdout-provider` forces all records for that provider/source to `test`
  (for example a held-out generator family or real-image source). Repeat the flag
  for multiple holdouts.
- Records imported with `--lock-test` or fetched with `--lock-test` (OpenFake
  `core/test`, `reddit/test`) are never reassigned by the splitter.
- `social` copies are test-only by construction; the splitter also forces a root
  group containing a social variant to `test`.
- `validate` checks that no parent/child group spans multiple splits.

## Normalization / social-copy defaults

- `normalize`: apply EXIF orientation, convert to RGB, resize only if the longest
  side exceeds `--max-side` (default 1024, LANCZOS, no upscaling), save as JPEG
  quality 90 with 4:2:0 chroma subsampling, no EXIF/ICC metadata. This is applied
  identically to real and synthetic images.
- `social`: derive only from the selected test-split source variant, resize to
  `--max-side` (default 1024), save JPEG quality 65 with 4:2:0, metadata stripped.
  Intended only for robustness measurement, never training.

## Licensing

- OpenFake: CC-BY-NC-4.0 with provider-specific non-commercial terms; keep local.
- MLLM-Generated Image Dataset: Apache-2.0 with an additional research-only
  restriction stated by the authors.
- Manual generations: subject to each provider's terms; record provider, model
  version and settings in `generation_log.csv`.
- Checkpoints trained on research-only data may inherit non-commercial/research
  restrictions. The model loader remains checkpoint-agnostic so a commercially
  clean checkpoint can be swapped in later.
