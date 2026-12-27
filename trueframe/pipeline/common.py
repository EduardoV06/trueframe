# trueframe/pipeline/common.py
#
# Shared helpers for the forensic pipeline: image format detection, grayscale
# loading, JPEG Q-factor estimation, EXIF extraction, chroma subsampling and
# the common module-result contract.

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from PIL import ExifTags, Image

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CHROMA_FULL       = 0
CHROMA_MODERATE   = 1
CHROMA_COMPRESSED = 2
CHROMA_LOSSLESS   = 3

STD_LUMA_QUANT_TABLE = np.array([
    16, 11, 10, 16,  24,  40,  51,  61,
    12, 12, 14, 19,  26,  58,  60,  55,
    14, 13, 16, 24,  40,  57,  69,  56,
    14, 17, 22, 29,  51,  87,  80,  62,
    18, 22, 37, 56,  68, 109, 103,  77,
    24, 35, 55, 64,  81, 104, 113,  92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103,  99,
], dtype=np.float64)


# ---------------------------------------------------------------------------
# Format & loading helpers
# ---------------------------------------------------------------------------

def get_image_format(image: Image.Image) -> Optional[str]:
    """Returns the upper-case PIL format name (e.g. 'JPEG', 'PNG') or None."""
    fmt = getattr(image, "format", None)
    if not fmt:
        info_fmt = image.info.get("format")
        if isinstance(info_fmt, str):
            fmt = info_fmt
    return fmt.upper() if fmt else None


def is_jpeg(image: Image.Image) -> bool:
    return get_image_format(image) in ("JPEG", "JPG")


def load_gray_float(image: Image.Image, dtype=np.float32) -> np.ndarray:
    """Converts any PIL image to a grayscale float array."""
    return np.array(image.convert("L"), dtype=dtype)


# ---------------------------------------------------------------------------
# JPEG Q-factor
# ---------------------------------------------------------------------------

def estimate_jpeg_qfactor(image: Image.Image) -> Optional[int]:
    """
    Estimates the JPEG Q-factor (0-100) from the luminance quantization table.

    Inverts the Annex K scaling formula (ISO 10918-1):
        s = median(luma / std50) * 50
    then maps s -> Q via the piecewise inverse of the libjpeg scaling function.

    Returns None when the image has no quantization table (e.g. PNG, or a PIL
    image that was converted in memory). We deliberately do NOT re-encode the
    image to fabricate a table: doing so would report a meaningless quality
    value for non-JPEG inputs.
    """
    fmt = get_image_format(image)
    if fmt is not None and fmt not in ("JPEG", "JPG"):
        return None

    qt = getattr(image, "quantization", None)
    if not qt or 0 not in qt:
        return None

    luma = np.array(list(qt[0]), dtype=np.float64)
    if luma.size != STD_LUMA_QUANT_TABLE.size:
        return None

    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.where(STD_LUMA_QUANT_TABLE > 0, luma / STD_LUMA_QUANT_TABLE, 1.0)

    # s = ratio * 50 where ratio = luma_quant / std50_quant.
    # libjpeg scaling: q >= 50 -> ratio = 2 - q/50 (so s = 100 - q)
    #                  q <  50 -> ratio = 50 / q  (so s = 2500 / q)
    s = float(np.median(ratios) * 50.0)
    if s <= 0.0:
        q = 100
    elif s < 50.0:
        q = int(round(100.0 - s))
    else:
        q = int(round(2500.0 / s))
    return int(np.clip(q, 0, 100))


# ---------------------------------------------------------------------------
# Chroma subsampling
# ---------------------------------------------------------------------------

def detect_chroma_subsampling(image: Image.Image) -> dict:
    """Reads chroma subsampling scheme from the JPEG info dict.

    Lossless formats (PNG, TIFF, ...) report scheme='lossless' and are treated
    as noise-reliable; unknown formats are reported conservatively.
    """
    fmt = get_image_format(image)
    if fmt is not None and fmt not in ("JPEG", "JPG"):
        return {
            "scheme": "lossless",
            "code": CHROMA_LOSSLESS,
            "noise_reliable": True,
        }

    code = int(image.info.get("subsampling", -1))
    return {
        "scheme": {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}.get(code, "unknown"),
        "code": code,
        "noise_reliable": bool(code in (CHROMA_FULL, CHROMA_MODERATE)),
    }


# ---------------------------------------------------------------------------
# EXIF (basic, Pillow-only — used by input_assessment)
# ---------------------------------------------------------------------------

def extract_exif(image: Image.Image) -> dict:
    """Extracts the top-level EXIF tags with Pillow (no external binary)."""
    raw = None
    try:
        raw = image.getexif()
    except Exception:
        raw = None
    if not raw:
        try:
            raw = image._getexif()  # type: ignore[attr-defined]
        except Exception:
            raw = None
    if not raw:
        return {}
    try:
        return {ExifTags.TAGS.get(k, k): v for k, v in raw.items()}
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Module result contract
# ---------------------------------------------------------------------------
#
# Every analysis module returns the same dict shape:
#   {
#     'module':          str,
#     'enabled':         bool,
#     'score':           float | None,   # 0.0 = real, 1.0 = synthetic
#     'confidence':      float | None,
#     'ensemble_weight': float,
#     'features':        dict,
#     'visualizations':  dict,
#     'warnings':        list[str],
#   }

MODULE_RESULT_KEYS = (
    "module",
    "enabled",
    "score",
    "confidence",
    "ensemble_weight",
    "features",
    "visualizations",
    "warnings",
)


def make_result(
    module: str,
    *,
    enabled: bool = True,
    score: Optional[float] = None,
    confidence: Optional[float] = None,
    ensemble_weight: float = 0.0,
    features: Optional[dict[str, Any]] = None,
    visualizations: Optional[dict[str, Any]] = None,
    warnings: Optional[list[str]] = None,
) -> dict:
    """Builds a module result guaranteed to follow the ensemble contract."""
    return {
        "module": module,
        "enabled": bool(enabled),
        "score": float(np.clip(score, 0.0, 1.0)) if score is not None else None,
        "confidence": (
            float(np.clip(confidence, 0.0, 1.0)) if confidence is not None else None
        ),
        "ensemble_weight": float(ensemble_weight),
        "features": dict(features or {}),
        "visualizations": dict(visualizations or {}),
        "warnings": list(warnings or []),
    }


def disabled_result(module: str, reason: str) -> dict:
    """Contract-conformant result for a module that did not run."""
    return make_result(
        module,
        enabled=False,
        score=None,
        confidence=None,
        ensemble_weight=0.0,
        features={},
        visualizations={},
        warnings=[reason],
    )
