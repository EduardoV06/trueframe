# TrueFrame

> **Is this image real?** TrueFrame is an open-source engine for detecting AI-generated images through a multi-layered forensic analysis pipeline.

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python 3.10+](https://img.shields.io/badge/Python-3.10+-brightgreen.svg)
![Status: In Development](https://img.shields.io/badge/Status-In%20Development-orange.svg)

## Motivation

The rapid evolution of generative models such as Stable Diffusion, Midjourney, DALL-E, Firefly and others has made it increasingly difficult to distinguish real photographs from synthetic ones. This creates concrete problems in journalism, fact-checking, legal evidence, social media misinformation, and personal trust.

TrueFrame addresses this by combining multiple independent forensic techniques into a single, transparent, and extensible analysis engine. Rather than relying on a single black-box model, TrueFrame layers classical signal processing, deep learning, and metadata forensics to produce a verdict with explainability: you know *why* an image was flagged, not just *that* it was flagged.

The project is fully open-source, locally runnable, and built to be auditable. Phase 1 analyzes local files (or in-memory `PIL.Image` objects) and never uploads them; social-media URL fetching is planned for Phase 2.

## Core Features

- Multi-technique forensic pipeline: FFT, noise/SRM, DCT, EXIF forensics and an optional deep-learning classifier
- Automatic input quality assessment (detects screenshots, resampled and heavily recompressed images, reports JPEG Q-factor only when a real JPEG quantization table exists)
- Rule-based ensemble with per-module confidence, automatic weight renormalization and a five-level verdict
- Explainable output: per-module diagnostics and human-readable reasoning; raw visualization arrays are available in the Python API
- Fully local execution with no network calls during analysis
- CLI interface for local files (`trueframe analyze ...`, `--report` for JSON)
- Evaluation utilities (`scripts/evaluate.py`, `trueframe/evaluation.py`) and a deep-learning fine-tuning script
- Reproducible dataset tooling: JSONL manifests, grouped splits, near-duplicate checks, metadata-stripped normalization, social-copy derivation and optional small public-subset fetchers
- Streamlit UI, URL fetcher and public web app are planned for later phases

## How It Works

TrueFrame processes each image through a sequential pipeline of independent analysis modules. Each module produces a confidence score (0.0 = certainly real, 1.0 = certainly synthetic). These scores are combined by an ensemble layer into a final verdict.

```
Input (file or URL)
        │
        ▼
┌───────────────────┐
│  Input Assessment │  ← Detects file quality, origin, compression level
└────────┬──────────┘
         │
         ▼
┌────────────────────────────────────────────────────────┐
│                  Analysis Pipeline                      │
│                                                        │
│  ┌──────────────┐  ┌──────────────┐  ┌─────────────┐  │
│  │ FFT Analysis │  │ Noise / SRM  │  │ DCT / JPEG  │  │
│  └──────────────┘  └──────────────┘  └─────────────┘  │
│  ┌──────────────┐  ┌──────────────┐  ┌─────────────┐  │
│  │ EXIF Forensic│  │  CNN / ViT   │  │ Face / Geom │  │
│  └──────────────┘  └──────────────┘  └─────────────┘  │
│  ┌──────────────┐                                      │
│  │ C2PA / Prov. │                                      │
│  └──────────────┘                                      │
└────────────────────────┬───────────────────────────────┘
                         │
                         ▼
              ┌─────────────────────┐
              │   Ensemble Layer    │  ← Weighs active modules
              └──────────┬──────────┘
                         │
                         ▼
              ┌─────────────────────┐
              │   Verdict + Report  │  ← Score, confidence, explanation
              └─────────────────────┘
```

Modules are **automatically enabled or disabled** and re-weighted based on input quality. For example, screenshots disable EXIF and SRM, heavily compressed JPEGs disable SRM, and resampled images reduce FFT/SRM weights. If a module is unavailable (no trained deep-learning checkpoint, or ExifTool not installed for the full metadata tree), its result is reported as disabled and the ensemble renormalizes the remaining weights automatically instead of inventing a score.

> **Status:** the input assessment plus FFT, noise/SRM, DCT, EXIF forensics, rule-based ensemble, CLI and evaluation tooling are implemented and tested. Dataset tooling and the image-generation guide are implemented, and the detector track adds batched CPU/MPS/CUDA inference, manifest-driven fine-tuning with validation-only calibration, and a lightweight backbone benchmark workflow (see `docs/PHASE_PLAN.md`). No dataset media or trained detector weights are bundled, and no benchmark numbers are claimed. Face geometry, C2PA verification and the URL fetcher are still planned.

## Techniques

### 1. Frequency Domain Analysis (FFT)
Generative models, particularly GANs, produce characteristic artifacts in the frequency domain that are invisible to the human eye. TrueFrame applies a 2D Fast Fourier Transform to the image, computes the power spectrum, and extracts statistical features from the resulting representation. Real photographs exhibit a specific falloff pattern in high frequencies; synthetic images often deviate from this in detectable ways.

**Implementation:** Custom, `numpy.fft.fft2`, manual feature extraction over the spectrum.

### 2. Noise Residual Analysis (SRM)
Real cameras introduce sensor-level noise patterns that are unique per device (PRNU, Photo Response Non-Uniformity). Synthetic images lack this structure. TrueFrame extracts noise residuals using Spatial Rich Model (SRM) high-pass filters, then analyzes the statistical consistency of the resulting residual map. Inconsistencies or the complete absence of expected noise patterns are strong indicators of synthesis.

**Implementation:** Custom, convolutional high-pass filters implemented in NumPy/SciPy.

### 3. DCT Block Artifact Analysis
Standard JPEG compression operates on 8×8 pixel blocks via Discrete Cosine Transform. Real images compressed as JPEG show predictable and consistent artifacts across these blocks. AI-generated images, even when saved as JPEG, often exhibit discontinuities and inconsistencies at block boundaries that differ from natural compression patterns.

**Implementation:** Custom, DCT computed via `scipy.fft.dctn`, block-level analysis.

### 4. EXIF Metadata Forensics
Photographs taken by real cameras embed rich metadata: camera model, lens, exposure settings, timestamp, GPS coordinates, and software chain. TrueFrame evaluates metadata in three layers (presence/completeness, physical/internal consistency, and software/provenance chain) and aggregates additive evidence into a score (0.0 = real, 1.0 = synthetic).

Absence of metadata is deliberately treated as a **weak** signal, because social media, messaging apps and screenshots routinely strip it. Stronger signals include contradictory capture timestamps, impossible exposure triangles, 35mm-equivalent/focal-length mismatches, lens focal-range violations, serial-number mismatches, software anachronisms, malformed XMP `PreservedFileName`, AI generator strings in software fields, and Stable Diffusion parameter blocks in PNG `parameters` chunks. Rule weights and rationale live in `exif_guidelines_v2.md`.

**Implementation:** `trueframe/pipeline/exif_forensics.py` uses **ExifTool** (`exiftool -j -a -u -g1`) when installed for the full EXIF/XMP/IPTC/ICC/Maker Notes tree, and falls back to Pillow otherwise or for in-memory images. ExifTool is recommended but optional.

### 5. Deep Learning Classifier (timm backbone, optional)
`trueframe/pipeline/deep_learning.py` provides a checkpoint-agnostic timm inference wrapper (PyTorch + `timm`) that loads a fine-tuned classifier (`trueframe/models/efficientnet_b4_trueframe.pt` by default). **No trained detector weights are bundled with the repository and nothing is downloaded at runtime.** When PyTorch, `timm` or the checkpoint is missing, the module returns a disabled result with a warning and the ensemble continues with the classical modules.

Inference is batched through `analyze_deep_learning_batch` with automatic device selection (`cuda`, then `mps`, then `cpu`) and an explicit `--device` override. Checkpoints can store input size, normalization preprocessing, temperature scaling, decision threshold, dataset/split fingerprints and validation metrics; older EfficientNet-B4 checkpoints remain compatible through defaults.

`scripts/benchmark_detectors.py` runs frozen linear probes over a lightweight backbone shortlist (RepViT, MobileNetV4, EfficientViT, EdgeNeXt, with EfficientNet-B4 as an upper bound), reports overall and sliced validation metrics plus model size and CPU/MPS/CUDA latency/throughput at batch sizes 1, 8 and 32, and fine-tunes the top candidates. `scripts/train_classifier.py` supports manifest-driven grouped splits (`--manifest`, `--data-root`, `--variant`, train/validation splits) and the legacy `real/` vs. `synthetic/` ImageFolder layout. Training adds augmentation, early stopping and validation-only temperature/threshold calibration. Pretrained timm weights require network access on first run; pass `--no-pretrained` to train from scratch offline. No datasets are downloaded by the scripts.

**Implementation:** PyTorch + `timm` (`pip install -e ".[dl]"`).

### 6. Facial Geometry Inconsistency Detection (Phase 2, planned)
AI-generated faces frequently exhibit subtle geometric anomalies: asymmetric eyes, malformed ears, inconsistent teeth, irregular hairlines, and perspective-breaking artifacts in the background. When implemented, this module will activate when a face is detected, extract facial landmarks and analyze geometric consistency.

**Status:** not implemented; scheduled for Phase 2 (MediaPipe Face Mesh).

### 7. C2PA / Content Credentials Verification (Phase 2, planned)
The Coalition for Content Provenance and Authenticity (C2PA) is an industry standard adopted by Adobe, Microsoft, Sony, Nikon, and others. Images signed at capture carry a cryptographically verifiable manifest attesting to their origin. When implemented, TrueFrame will check for C2PA manifests and validate the signature chain.

**Status:** not implemented; scheduled for Phase 2 (`c2pa-python`).

### 8. Ensemble & Verdict Layer
Each active module returns a score (0.0 = real, 1.0 = synthetic), a confidence, and an input-assessment weight. Phase 1 uses a transparent rule-based combination: each module's effective weight is `ensemble_weight × confidence`, disabled modules are skipped, and the remaining weights are renormalized automatically. Agreement between modules adjusts overall confidence, and the report includes a per-module breakdown (score, confidence, normalized weight, contribution, direction) plus an explanation string built from module features.

Verdict thresholds: `Real < 0.20`, `Likely Real < 0.40`, `Uncertain 0.40 to 0.60`, `Likely Synthetic 0.60 to 0.80`, `Synthetic > 0.80`.

**Implementation:** `trueframe/pipeline/ensemble.py` (NumPy). A learned meta-model (MLP/XGBoost) is planned once calibrated benchmark data is available.

## Social Media URL Fetcher (Phase 2, planned)

The fetcher module is planned for Phase 2. It will accept public social media post URLs and extract the highest-quality version of the image directly from the source, bypassing the quality loss of screenshots. In Phase 1, passing an HTTP(S) URL to the analyzer or CLI returns a clear "not implemented yet" error; use local files or an in-memory `PIL.Image`.

**Supported platforms (planned):**

| Platform | Library | Notes |
|---|---|---|
| Instagram | `instaloader` | Public posts only |
| X / Twitter | `gallery-dl` | Public posts only |
| Facebook | `gallery-dl` | Public posts only |
| Reddit | `gallery-dl` | Public posts only |
| Pinterest | `gallery-dl` | Public posts only |
| Flickr | `gallery-dl` | Public posts only |
| Direct URL | `httpx` | Any direct image link |

When a URL is provided, TrueFrame fetches the image, runs the full analysis pipeline, and additionally surfaces available post metadata (publication date, account name, caption) as auxiliary context. Fetched images are analyzed in memory and not persisted to disk unless explicitly configured.

> **Note:** TrueFrame only fetches publicly accessible content. Users are responsible for compliance with each platform's Terms of Service. This tool is intended for research, journalism, and personal fact-checking purposes.

## Datasets

Dataset media, copies and manifests are local research data: they live under
`data/` and are gitignored. Nothing is downloaded by TrueFrame during analysis,
and no benchmark results are claimed yet.

The dataset phase uses a mix of public research subsets and small manual
generations:

| Source | Role | License / notes |
|---|---|---|
| **OpenFake v2** (`ComplexDataLab/OpenFake`, Hugging Face) | Bulk training pool + official held-out OOD test split (`core/test`, `reddit/test`) | CC-BY-NC-4.0; provider-specific non-commercial terms apply; keep local |
| **MLLM-Generated Image Detection Dataset** (`zr-zhang/...`, Hugging Face) | Supplemental hard frontier subset (GPT Image 2, Nano Banana 2, FLUX.2, Qwen Image 2.1) covering texture/structure/hybrid content | Apache-2.0 with a research-only restriction stated by the authors |
| **Manual generations** (Nano Banana, GPT-Image, FLUX, Adobe Firefly, NightCafe, Perchance, Z-Image Turbo, HF Spaces) | Gap providers, fresh validation and held-out generator families | Subject to each provider's terms; record provenance in the local generation log |

Workflow and phases:

- `docs/PHASE_PLAN.md`: phased implementation plan with review/commit boundaries.
- `docs/IMAGE_GENERATION_GUIDE.md`: provider priorities, prompt bank, file naming,
  generation log and holdout rules for manual generation.
- `data/README.md`: local layout, manifest workflow, split/leakage rules,
  normalization/social-copy defaults and licensing.

Dataset preparation is handled by `trueframe/datasets.py` and `scripts/dataset.py`
(`validate`, `stats`, `import-generated`, `normalize`, `split`, `social`, `dedupe`,
`export`). Optional, capped public-subset fetchers live in
`scripts/fetch_public_subset.py` (`openfake`, `mllm`). Splits are grouped so
derived copies never leak across train/validation/calibration/test; social-copy
variants are generated only from test records.

Primary evaluation metric: **AUC-ROC**, with TPR at low false-positive rates
(1% / 5%), F1, accuracy, calibration error (Brier/ECE), per-provider/per-category
slices and cross-generator / social-copy robustness reported separately.

## Project Roadmap

### Phase 1: Core Engine
- [X] Input assessment module (accurate JPEG Q-factor, format detection, responsible weighting)
- [X] FFT analysis module
- [X] Noise / SRM analysis module
- [X] DCT block analysis module
- [X] EXIF forensics module (ExifTool + Pillow fallback, three-layer consistency scoring)
- [X] Deep learning inference scaffold + training script (graceful fallback when dependencies/checkpoint are absent)
- [ ] Trained EfficientNet-B4 checkpoint with reported validation metrics (no weights are bundled yet)
- [X] Rule-based ensemble layer (confidence-weighted, automatic renormalization, explainable breakdown)
- [ ] Learned ensemble meta-model (pending a calibrated benchmark dataset)
- [X] CLI interface (local images, human summary and `--report` JSON)
- [X] Evaluation pipeline and metrics tooling (`scripts/evaluate.py`)
- [ ] Published benchmark results on a labelled real/synthetic dataset

### Dataset, Detector & Calibration Phases

Detailed deliverables and commit boundaries are in `docs/PHASE_PLAN.md`.

- [X] Phase 1 (dataset track): dataset tooling, manifest/split/dedup/normalization/social-copy CLI and image-generation guide
- [X] Phase 2 (detector track): lightweight detector benchmark + fine-tuning workflow, batched CPU/MPS/CUDA inference, calibration metrics and slice reporting
- [ ] Trained lightweight checkpoint selected and benchmarked on the local dataset (no weights or fabricated numbers are bundled)
- [ ] Phase 3: classical threshold and ensemble calibration on the calibration split
- [ ] Phase 4: frozen held-out evaluation and documented measured results

### Phase 2: Enrichment
- [ ] Vision Transformer (ViT) alternative backbone
- [ ] Facial geometry module (MediaPipe)
- [ ] C2PA verification module
- [ ] Social media URL fetcher
- [ ] Streamlit UI for local use
- [ ] Explainability visualizations (GradCAM, frequency heatmaps)

### Phase 3: Production
- [ ] Dockerized deployment
- [ ] REST API (FastAPI)
- [ ] Public web interface
- [ ] Cloud hosting (TBD)
- [ ] Custom domain

## Tech Stack

| Layer | Technology |
|---|---|
| Core language | Python 3.10+ |
| Deep learning (optional) | PyTorch, torchvision, `timm` (Phase 2: ViT alternative) |
| Classical signal processing | NumPy, SciPy |
| Image handling | Pillow, OpenCV |
| Metadata | ExifTool (recommended system binary) + Pillow fallback |
| Face analysis (Phase 2) | MediaPipe |
| C2PA (Phase 2) | c2pa-python |
| Ensemble | NumPy rule-based (Phase 2: scikit-learn / XGBoost meta-model) |
| URL fetching (Phase 2) | gallery-dl, instaloader, httpx |
| Local UI (Phase 2) | Streamlit |
| API (Phase 3) | FastAPI |
| Containerization (Phase 3) | Docker |

## Repository Structure

```
trueframe/
├── trueframe/
│   ├── pipeline/
│   │   ├── common.py            ← shared format/Q-factor/EXIF helpers + result contract
│   │   ├── input_assessment.py  ← quality, screenshot/resampling, module weights
│   │   ├── fft_analysis.py
│   │   ├── noise_analysis.py
│   │   ├── dct_analysis.py
│   │   ├── exif_forensics.py    ← ExifTool + Pillow metadata forensics
│   │   ├── deep_learning.py     ← batched timm inference wrapper (graceful fallback)
│   │   ├── ensemble.py          ← rule-based ensemble + verdict mapping
│   │   └── brisque_libsvm.py    ← BRISQUE/NIQE helper implementation
│   ├── analyzer.py              ← end-to-end orchestrator (file or in-memory image)
│   ├── cli.py                   ← `trueframe analyze ...`
│   ├── config.py                ← paths, Phase 1 module list, verdict thresholds
│   ├── datasets.py              ← manifest schema, splits, dedup, normalization, social copies
│   ├── detector.py              ← backbone registry, split sampling, probes, ranking
│   ├── evaluation.py            ← ROC-AUC / TPR@FPR / Brier / ECE + sliced evaluation + calibration
│   ├── training.py              ← lazy torch/timm training, probe and latency helpers
│   ├── download_models.py       ← optional BRISQUE/NIQE model downloader
│   └── models/                  ← quality models and optional trained DL checkpoint (gitignored)
├── scripts/
│   ├── dataset.py               ← local dataset manifest/derivation CLI
│   ├── fetch_public_subset.py   ← capped OpenFake/MLLM subset fetchers (optional)
│   ├── evaluate.py              ← benchmark over labelled real/synthetic folders
│   ├── benchmark_detectors.py   ← backbone probe/fine-tune benchmark and selection
│   └── train_classifier.py      ← manifest or ImageFolder fine-tuning
├── docs/
│   ├── PHASE_PLAN.md            ← dataset/detector/calibration phases and commit boundaries
│   ├── IMAGE_GENERATION_GUIDE.md ← prompt bank and manual generation protocol
│   └── generation_log_template.csv
├── notebooks/                   ← exploratory analysis and technique validation
├── data/                        ← local datasets, manifests and copies (gitignored; see data/README.md)
├── tests/                       ← pytest suite (generated in-memory fixtures)
├── exif_guidelines_v2.md        ← EXIF rule weights and rationale
├── pyproject.toml
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.10+
- Optional but recommended: **ExifTool** for full EXIF/XMP/IPTC/Maker Notes extraction. Without it, the EXIF module falls back to Pillow (limited metadata) and reports a warning.
  - macOS: `brew install exiftool`
  - Debian/Ubuntu: `sudo apt-get update && sudo apt-get install -y libimage-exiftool-perl`
  - Verify: `exiftool -ver`

### Install

```bash
git clone https://github.com/yourusername/trueframe.git
cd trueframe

# Core Phase 1 install
pip install -e .

# Optional: download BRISQUE/NIQE quality models into trueframe/models/
# (if absent, input assessment uses documented heuristic fallbacks and warns)
python -m trueframe.download_models

# Optional: deep-learning dependencies (torch, torchvision, timm, ...)
pip install -e ".[dl]"

# Optional: dataset fetchers (datasets, huggingface_hub, pyarrow)
pip install -e ".[data]"
```

### Quickstart

```bash
# Analyze a local file (human-readable summary)
trueframe analyze path/to/image.jpg

# Full JSON report (per-module features, weights, explanation, warnings)
trueframe analyze path/to/image.jpg --report

# If the package entry point is not on PATH
python -m trueframe.cli analyze path/to/image.png

# Useful flags
trueframe analyze image.jpg --models-dir trueframe/models
trueframe analyze image.jpg --dl-weights path/to/detector_checkpoint.pt
trueframe analyze image.jpg --no-dl
```

> Phase 1 accepts local files (and in-memory `PIL.Image` objects via `trueframe.analyzer.analyze_image`). Passing a social-media URL is Phase 2 and currently fails with a clear error.

### Python API

```python
from PIL import Image
from trueframe.analyzer import analyze_image, serialize_report

report = analyze_image("photo.jpg")
print(report["verdict"], report["score"], report["confidence"])

for line in report["explanation"]:
    print(line)

# JSON-safe copy with raw visualization arrays omitted
payload = serialize_report(report)
```

### Deep Learning Training and Evaluation

No detector weights are bundled or fabricated. Install the optional DL extra and run the manifest-driven workflow on your local `train` and `validation` splits (the locked `test` split is never read during training or selection):

```bash
pip install -e ".[dl]"

# Frozen linear probes for the shortlist, then fine-tune the top 2.
# Writes checkpoints and a JSON report under reports/detector_benchmark/.
python scripts/benchmark_detectors.py \
  --manifest data/manifest.jsonl --data-root data \
  --stage all --top-k 2 --output-dir reports/detector_benchmark

# Or train a specific backbone directly.
python scripts/train_classifier.py \
  --manifest data/manifest.jsonl --data-root data \
  --variant normalized --model-name repvit_m0_9 \
  --output trueframe/models/detector.pt \
  --epochs 10 --batch-size 16 --patience 5 \
  --report reports/train_report.json

# Legacy ImageFolder layout is still accepted (real/ and synthetic/ folders).
python scripts/train_classifier.py \
  --train-dir data/train --val-dir data/val \
  --output trueframe/models/efficientnet_b4_trueframe.pt \
  --epochs 10 --batch-size 16
```

Checkpoints store input size, preprocessing, validation-only temperature and threshold, dataset/split hashes and metrics. Once a checkpoint exists, `deep_learning` becomes active automatically in the pipeline (`--device cpu|mps|cuda` overrides automatic device selection). Evaluate the classical/end-to-end pipeline and per-module scores on labelled folders:

```bash
python scripts/evaluate.py \
  --real-dir data/eval/real \
  --synthetic-dir data/eval/synthetic \
  --output reports/eval.json --dl-weights trueframe/models/detector.pt
```

Detector benchmark reports include AUC-ROC, TPR@1%FPR / TPR@5%FPR, F1, accuracy, Brier/ECE, per-provider/category/social-copy slices, model size and latency/throughput at batch sizes 1, 8 and 32.

### Dataset Preparation

Start with `docs/IMAGE_GENERATION_GUIDE.md` for manual generations and
`data/README.md` for the local layout. Typical commands:

```bash
# Public subsets (small capped pilot by default; never bulk download)
pip install -e ".[data]"
python scripts/fetch_public_subset.py openfake \
  --root data --split train --revision v2.0 --max-per-provider 20
python scripts/fetch_public_subset.py mllm \
  --root data --max-per-provider 20

# Import generations saved under data/generated/ and data/fresh-validation/
python scripts/dataset.py import-generated \
  --root data --source-dir generated --manifest data/manifest.jsonl
python scripts/dataset.py import-generated \
  --root data --source-dir fresh-validation --manifest data/manifest.jsonl --lock-test

# Validate, normalize, split, derive test-only social copies, export a split
python scripts/dataset.py validate --manifest data/manifest.jsonl --root data --check-hashes
python scripts/dataset.py normalize --manifest data/manifest.jsonl --root data
python scripts/dataset.py split --manifest data/manifest.jsonl \
  --seed 42 --holdout-provider z-image
python scripts/dataset.py social --manifest data/manifest.jsonl --root data
python scripts/dataset.py export --manifest data/manifest.jsonl --root data \
  --split train --variant normalized --output data/generations-export/train
```

No dataset images, manifests or derived copies should be committed to git.

### Tests

```bash
pytest
# Optional: run checks against local sample images (IMG_7191.JPG, IMG_8493.png, IMG_8563.PNG)
TRUEFRAME_RUN_SAMPLES=1 pytest tests/test_samples.py
```

## Contributing

TrueFrame is open to contributions. If you are working on image forensics, generative model detection, or just want to help build the tooling, feel free to open an issue or a pull request.

Areas where help is especially welcome: new generator datasets, additional platform support in the fetcher, and UI/UX for the Streamlit interface.

## License

MIT License. See [LICENSE](LICENSE) for details.

## References

- Wang et al., *CNN-generated images are surprisingly easy to spot... for now* (2020)
- Gragnaniello et al., *Are GAN generated images easy to detect?* (2021)
- Corvi et al., *On the detection of synthetic images generated by diffusion models* (2023)
- Bird & Lotfi, *CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images* (2023)
- C2PA Specification: https://c2pa.org/specifications/
- ArtiFact Dataset: https://github.com/awsaf49/artifact
- GenImage Dataset: https://github.com/GenImage-Dataset/GenImage
- OpenFake Dataset: https://huggingface.co/datasets/ComplexDataLab/OpenFake
- MLLM-Generated Image Detection Dataset: https://huggingface.co/datasets/zr-zhang/MLLM-Generated-Image-Detection-Dataset
