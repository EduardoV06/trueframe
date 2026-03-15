# TrueFrame

> **Is this image real?** TrueFrame is an open-source engine for detecting AI-generated images through a multi-layered forensic analysis pipeline.

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python 3.10+](https://img.shields.io/badge/Python-3.10+-brightgreen.svg)
![Status: In Development](https://img.shields.io/badge/Status-In%20Development-orange.svg)

---

## Motivation

The rapid evolution of generative models — Stable Diffusion, Midjourney, DALL-E, Firefly and others — has made it increasingly difficult to distinguish real photographs from synthetic ones. This creates concrete problems in journalism, fact-checking, legal evidence, social media misinformation, and personal trust.

TrueFrame addresses this by combining multiple independent forensic techniques into a single, transparent, and extensible analysis engine. Rather than relying on a single black-box model, TrueFrame layers classical signal processing, deep learning, and metadata forensics to produce a verdict with explainability — you know *why* an image was flagged, not just *that* it was flagged.

The project is fully open-source, locally runnable, and built to be auditable. No image is sent to external services unless the user explicitly provides a social media URL.

---

## Core Features

- Multi-technique forensic pipeline (classical + deep learning + metadata)
- Automatic input quality assessment (detects screenshots, recompressed images)
- Social media URL fetcher (Instagram, X/Twitter, Facebook, Reddit, Pinterest)
- Per-technique confidence scores with ensemble final verdict
- Explainability output: visual heatmaps, frequency spectra, noise residuals
- Fully local execution — no cloud dependency for core analysis
- CLI interface (Phase 1), Streamlit UI (Phase 2), public web app (Phase 3)

---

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

Modules are **automatically enabled or disabled** based on input quality. If TrueFrame detects that an image is a screenshot or heavily recompressed, it disables techniques that depend on signal integrity (EXIF, noise residuals) and increases the weight of the deep learning model accordingly.

---

## Techniques

### 1. Frequency Domain Analysis (FFT)
Generative models — particularly GANs — produce characteristic artifacts in the frequency domain that are invisible to the human eye. TrueFrame applies a 2D Fast Fourier Transform to the image, computes the power spectrum, and extracts statistical features from the resulting representation. Real photographs exhibit a specific falloff pattern in high frequencies; synthetic images often deviate from this in detectable ways.

**Implementation:** Custom — `numpy.fft.fft2`, manual feature extraction over the spectrum.

---

### 2. Noise Residual Analysis (SRM)
Real cameras introduce sensor-level noise patterns that are unique per device (PRNU — Photo Response Non-Uniformity). Synthetic images lack this structure. TrueFrame extracts noise residuals using Spatial Rich Model (SRM) high-pass filters, then analyzes the statistical consistency of the resulting residual map. Inconsistencies or the complete absence of expected noise patterns are strong indicators of synthesis.

**Implementation:** Custom — convolutional high-pass filters implemented in NumPy/SciPy.

---

### 3. DCT Block Artifact Analysis
Standard JPEG compression operates on 8×8 pixel blocks via Discrete Cosine Transform. Real images compressed as JPEG show predictable and consistent artifacts across these blocks. AI-generated images, even when saved as JPEG, often exhibit discontinuities and inconsistencies at block boundaries that differ from natural compression patterns.

**Implementation:** Custom — DCT computed via `scipy.fft.dctn`, block-level analysis.

---

### 4. EXIF Metadata Forensics
Photographs taken by real cameras embed rich metadata: camera model, lens, exposure settings, timestamp, GPS coordinates, and software chain. AI-generated images typically have absent, minimal, or internally inconsistent EXIF data. TrueFrame parses the full EXIF tree, checks for expected fields, validates internal consistency (e.g., timestamp vs. GPS), and scores the result.

**Implementation:** `Pillow` + `piexif` — custom consistency rules, no reimplementation needed.

---

### 5. Deep Learning Classifier (CNN / ViT)
The primary learning-based component. A pretrained EfficientNet-B4 or Vision Transformer (ViT-B/16) is fine-tuned on curated real vs. synthetic image datasets. This model captures high-level semantic and textural features that classical methods may miss, and is the most robust module for general-purpose detection.

The model is trained with cross-generator evaluation in mind: it is explicitly tested on generators not seen during training to assess generalization.

**Implementation:** PyTorch + HuggingFace Transformers. Transfer learning from pretrained checkpoints.

---

### 6. Facial Geometry Inconsistency Detection
AI-generated faces frequently exhibit subtle geometric anomalies: asymmetric eyes, malformed ears, inconsistent teeth, irregular hairlines, and perspective-breaking artifacts in the background. When TrueFrame detects a face in the image, it activates this module: facial landmarks are extracted and analyzed for geometric consistency.

**Implementation:** MediaPipe Face Mesh for landmark extraction. Custom geometric consistency scoring.

---

### 7. C2PA / Content Credentials Verification
The Coalition for Content Provenance and Authenticity (C2PA) is an industry standard adopted by Adobe, Microsoft, Sony, Nikon, and others. Images signed at capture carry a cryptographically verifiable manifest attesting to their origin. TrueFrame checks for C2PA manifests and, when present, validates the signature chain. This does not directly detect AI generation but positively confirms authenticity when a valid manifest exists.

**Implementation:** `c2pa-python` (official C2PA Python bindings).

---

### 8. Ensemble & Verdict Layer
Each active module returns a score and a confidence weight. The ensemble layer combines these using a trained meta-model (a lightweight MLP or XGBoost) that learns the optimal weighting across modules for different image types. The final output includes the aggregate score, a verdict (Real / Likely Real / Uncertain / Likely Synthetic / Synthetic), and a per-module breakdown.

**Implementation:** Custom — scikit-learn or XGBoost for the meta-model.

---

## Social Media URL Fetcher

TrueFrame includes an optional fetcher module that accepts public social media post URLs and extracts the highest-quality version of the image directly from the source — bypassing the quality loss of screenshots.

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

---

## Datasets

The following datasets are used for training, fine-tuning, and benchmarking:

| Dataset | Description | Size | Use |
|---|---|---|---|
| **CIFAKE** | CIFAR-10 real images vs. Stable Diffusion generated | ~120k | Initial baseline, fast iteration |
| **ArtiFact** | Real vs. generated by SD, MJ, DALL-E and others | ~2.5M | Primary training set |
| **GenImage** | ImageNet real vs. 8 different generators | ~1.3M | Cross-generator generalization |
| **FaceForensics++** | Real vs. deepfake faces (video frames) | ~1.8M frames | Facial module training |
| **WildFake** | In-the-wild images from social media | Varies | Robustness evaluation |
| **RAISE** | RAW camera images with full EXIF | ~8k | Noise and EXIF module calibration |

Primary evaluation metric: **AUC-ROC**. Secondary metrics: F1-score, and cross-generator accuracy (model tested on generators unseen during training) — the most meaningful real-world benchmark.

---

## Project Roadmap

### Phase 1 — Core Engine (current)
- [X] Input assessment module
- [X] FFT analysis module
- [X] Noise / SRM analysis module
- [X] DCT block analysis module
- [ ] EXIF forensics module
- [ ] Deep learning classifier (EfficientNet baseline)
- [ ] Ensemble layer (rule-based first, learned second)
- [ ] CLI interface
- [ ] Evaluation pipeline and benchmarks

### Phase 2 — Enrichment
- [ ] Vision Transformer (ViT) alternative backbone
- [ ] Facial geometry module (MediaPipe)
- [ ] C2PA verification module
- [ ] Social media URL fetcher
- [ ] Streamlit UI for local use
- [ ] Explainability visualizations (GradCAM, frequency heatmaps)

### Phase 3 — Production
- [ ] Dockerized deployment
- [ ] REST API (FastAPI)
- [ ] Public web interface
- [ ] Cloud hosting (TBD)
- [ ] Custom domain

---

## Tech Stack

| Layer | Technology |
|---|---|
| Core language | Python 3.10+ |
| Deep learning | PyTorch, HuggingFace Transformers |
| Classical signal processing | NumPy, SciPy |
| Image handling | Pillow, OpenCV |
| Face analysis | MediaPipe |
| Metadata | piexif |
| C2PA | c2pa-python |
| Ensemble / ML utils | scikit-learn, XGBoost |
| URL fetching | gallery-dl, instaloader, httpx |
| Local UI (Phase 2) | Streamlit |
| API (Phase 3) | FastAPI |
| Containerization | Docker |

---

## Repository Structure (planned)

```
trueframe/
├── trueframe/
│   ├── pipeline/
│   │   ├── input_assessment.py
│   │   ├── fft_analysis.py
│   │   ├── noise_analysis.py
│   │   ├── dct_analysis.py
│   │   ├── exif_forensics.py
│   │   ├── deep_learning.py
│   │   ├── face_geometry.py
│   │   ├── c2pa_verification.py
│   │   └── ensemble.py
│   ├── fetcher/
│   │   ├── base.py
│   │   ├── instagram.py
│   │   ├── twitter.py
│   │   └── generic.py
│   ├── models/            ← pretrained weights (gitignored, downloaded on setup)
│   ├── cli.py
│   └── config.py
├── notebooks/             ← exploratory analysis and technique validation
├── data/                  ← dataset download scripts (data itself gitignored)
├── tests/
├── app/                   ← Streamlit UI (Phase 2)
├── api/                   ← FastAPI (Phase 3)
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## Getting Started

> Installation instructions will be added as Phase 1 progresses.

```bash
git clone https://github.com/yourusername/trueframe.git
cd trueframe
pip install -e .
```

```bash
# Analyze a local image
trueframe analyze path/to/image.jpg

# Analyze from a social media URL
trueframe analyze https://www.instagram.com/p/example/

# Output full per-module report
trueframe analyze path/to/image.jpg --report
```

---

## Contributing

TrueFrame is open to contributions. If you are working on image forensics, generative model detection, or just want to help build the tooling, feel free to open an issue or a pull request.

Areas where help is especially welcome: new generator datasets, additional platform support in the fetcher, and UI/UX for the Streamlit interface.

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## References

- Wang et al., *CNN-generated images are surprisingly easy to spot... for now* (2020)
- Gragnaniello et al., *Are GAN generated images easy to detect?* (2021)
- Corvi et al., *On the detection of synthetic images generated by diffusion models* (2023)
- Bird & Lotfi, *CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images* (2023)
- C2PA Specification — https://c2pa.org/specifications/
- ArtiFact Dataset — https://github.com/awsaf49/artifact
- GenImage Dataset — https://github.com/GenImage-Dataset/GenImage