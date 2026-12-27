# trueframe/config.py
#
# Central configuration for TrueFrame: model locations, module names and
# ensemble verdict thresholds. Keeping these in one place avoids drift between
# the CLI, pipeline modules and tests.

from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
MODELS_DIR = PACKAGE_DIR / "models"

# ---------------------------------------------------------------------------
# Pretrained model files (downloaded separately — never committed)
# ---------------------------------------------------------------------------
DEFAULT_BRISQUE_MODEL = MODELS_DIR / "allmodel"
DEFAULT_BRISQUE_RANGE = MODELS_DIR / "allrange"
DEFAULT_NIQE_MODEL = MODELS_DIR / "niqe_model_release.mat"
DEFAULT_DL_WEIGHTS = MODELS_DIR / "efficientnet_b4_trueframe.pt"

# ---------------------------------------------------------------------------
# Pipeline modules
# ---------------------------------------------------------------------------
# Phase 1 modules only. Phase 2 modules (face_geometry, c2pa) are intentionally
# not scheduled yet; see AGENTS.md.
PHASE1_MODULES = ("fft", "noise_srm", "dct", "exif", "deep_learning")

# ---------------------------------------------------------------------------
# Ensemble verdict thresholds
# ---------------------------------------------------------------------------
# score in [0.0, 1.0]: 0.0 = certainly real, 1.0 = certainly synthetic.
VERDICT_THRESHOLDS = {
    "real_max": 0.20,
    "likely_real_max": 0.40,
    "uncertain_max": 0.60,
    "likely_synthetic_max": 0.80,
}

VERDICTS = (
    "Real",
    "Likely Real",
    "Uncertain",
    "Likely Synthetic",
    "Synthetic",
)
