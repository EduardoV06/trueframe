# trueframe/pipeline/input_assessment.py
#
# Input Assessment Module
# -----------------------
# Evaluates image quality, origin, and structural integrity before the forensic
# pipeline runs. Determines which analysis modules are reliable given the image state.
#
# Dependencies: numpy, scipy, Pillow

from __future__ import annotations

import io
import importlib.util
import warnings as _warnings
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ExifTags
from scipy.ndimage import convolve
from scipy.special import gamma
from scipy.optimize import minimize_scalar

import brisque_libsvm


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

AI_CANONICAL_SIZES = {256, 512, 640, 768, 1024, 1280, 1536, 2048}

COMMON_SCREEN_RESOLUTIONS = {
    (1280, 720),  (1280, 800),  (1366, 768),  (1440, 900),
    (1600, 900),  (1920, 1080), (1920, 1200), (2048, 1152),
    (2560, 1080), (2560, 1440), (2560, 1600), (3440, 1440),
    (3840, 2160), (1080, 1920), (1170, 2532), (1284, 2778),
    (1440, 3120), (1080, 2340),
}

QFACTOR_NOISE_THRESHOLD = 50
QFACTOR_DCT_THRESHOLD   = 30

CHROMA_FULL       = 0
CHROMA_MODERATE   = 1
CHROMA_COMPRESSED = 2

FFT_PEAK_THRESHOLD = 3.5


# ---------------------------------------------------------------------------
# MSCN
# ---------------------------------------------------------------------------

def compute_mscn(gray: np.ndarray, sigma: float = 7 / 6) -> np.ndarray:
    """
    Mean Subtracted Contrast Normalized coefficients (Mittal et al. 2012).
    Î(i,j) = (I(i,j) - μ(i,j)) / (σ(i,j) + C), C=1.0 stabilizes flat regions.
    """
    k = 3
    y, x   = np.mgrid[-k:k + 1, -k:k + 1]
    kernel = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    kernel /= kernel.sum()

    local_mean    = convolve(gray, kernel, mode='reflect')
    local_sq_mean = convolve(gray ** 2, kernel, mode='reflect')
    local_std     = np.sqrt(np.maximum(local_sq_mean - local_mean ** 2, 0.0))

    return (gray - local_mean) / (local_std + 1.0)


# ---------------------------------------------------------------------------
# GGD
# ---------------------------------------------------------------------------

def fit_ggd(coefficients: np.ndarray) -> tuple[float, float]:
    """
    Fits a GGD by method of moments (Sharifi & Leon-Garcia, 1995).
    r(α) = Γ(2/α)² / (Γ(1/α)·Γ(3/α)) — minimize |r(α) - r̂| to recover α,
    then derive β from the second moment. Returns (alpha, sigma_sq).
    """
    c     = coefficients.ravel().astype(np.float64)
    r_hat = (np.mean(np.abs(c)) ** 2) / (np.mean(c ** 2) + 1e-12)

    def objective(a):
        r = (gamma(2.0 / a) ** 2) / (gamma(1.0 / a) * gamma(3.0 / a))
        return (r - r_hat) ** 2

    result = minimize_scalar(objective, bounds=(0.1, 10.0), method='bounded')
    alpha  = float(result.x)
    beta   = float(np.sqrt(np.mean(c ** 2) * gamma(1.0 / alpha) / gamma(3.0 / alpha)))
    return alpha, float(beta ** 2)


# ---------------------------------------------------------------------------
# AGGD
# ---------------------------------------------------------------------------

def fit_aggd(coefficients: np.ndarray) -> tuple[float, float, float, float]:
    """
    Fits an Asymmetric GGD to MSCN neighbor products.
    Left/right tails are fit separately — σ_l and σ_r capture directional asymmetry
    in the coefficient distribution. Returns (alpha, mean, sigma_l_sq, sigma_r_sq).
    """
    c     = coefficients.ravel().astype(np.float64)
    left  = c[c < 0]
    right = c[c >= 0]

    if len(left) == 0 or len(right) == 0:
        alpha, sq = fit_ggd(c)
        return alpha, 0.0, sq, sq

    sigma_l = float(np.sqrt(np.mean(left  ** 2)))
    sigma_r = float(np.sqrt(np.mean(right ** 2)))
    r_hat   = (np.mean(np.abs(c)) ** 2) / (np.mean(c ** 2) + 1e-12)

    def objective(a):
        r = (gamma(2.0 / a) ** 2) / (gamma(1.0 / a) * gamma(3.0 / a))
        return (r - r_hat) ** 2

    result = minimize_scalar(objective, bounds=(0.1, 10.0), method='bounded')
    alpha  = float(result.x)
    mean   = float((sigma_r - sigma_l) * (gamma(2.0 / alpha) / gamma(1.0 / alpha)))
    return alpha, mean, float(sigma_l ** 2), float(sigma_r ** 2)


# ---------------------------------------------------------------------------
# BRISQUE features (36-dim)
# ---------------------------------------------------------------------------

def extract_brisque_features(gray: np.ndarray) -> np.ndarray:
    """
    36-dim BRISQUE feature vector: 18 features per scale (original + 0.5×).
    18 = 2 GGD params (MSCN) + 4 neighbor pairs × 4 AGGD params.
    Mittal et al. IEEE TIP 2012.
    """
    def _scale(img: np.ndarray) -> np.ndarray:
        mscn    = compute_mscn(img)
        h_pair  = mscn[:, :-1] * mscn[:, 1:]
        v_pair  = mscn[:-1, :] * mscn[1:, :]
        d1_pair = mscn[:-1, :-1] * mscn[1:, 1:]
        d2_pair = mscn[1:, :-1]  * mscn[:-1, 1:]
        feats   = list(fit_ggd(mscn))
        for pair in [h_pair, v_pair, d1_pair, d2_pair]:
            feats.extend(fit_aggd(pair))
        return np.array(feats, dtype=np.float64)  # 18 features

    return np.concatenate([_scale(gray), _scale(gray[::2, ::2])])  # 36 features


# ---------------------------------------------------------------------------
# BRISQUE score
# ---------------------------------------------------------------------------

def _load_brisque_module():
    """
    Robust loader for brisque_libsvm.py.
    Search order: installed package → relative import → filesystem
    (trueframe/ and project root).
    """
    import sys
    try:
        import importlib
        return importlib.import_module('trueframe.pipeline.brisque_libsvm')
    except ImportError:
        pass

    try:
        from importlib import import_module
        pkg = __name__.rsplit('.', 1)[0] if '.' in __name__ else None
        if pkg:
            return import_module('.brisque_libsvm', package=pkg)
    except ImportError:
        pass

    import importlib.util 
    here = Path(__file__).resolve().parent
    candidates = [
        here / 'brisque_libsvm.py',           
        here.parent / 'brisque_libsvm.py',   
        here / 'pipeline' / 'brisque_libsvm.py',
    ]
    for candidate in candidates:
        if candidate.exists():
            spec = importlib.util.spec_from_file_location('brisque_libsvm', candidate)
            mod  = importlib.util.module_from_spec(spec)
            
            sys.modules['brisque_libsvm'] = mod 
            
            spec.loader.exec_module(mod)
            return mod

    return None


def brisque_score(
    image: np.ndarray,
    model_path: Optional[str] = None,
    range_path: Optional[str] = None,
) -> float:
    """
    BRISQUE quality score. With allmodel + allrange: calibrated SVR output in [0, 100].
    Without models: heuristic based on GGD alpha deviation from 2.0 (Gaussian baseline).
    Lower score = higher perceptual quality / more natural statistics.
    """
    features = extract_brisque_features(image)

    if model_path is not None and range_path is not None:
            try:
                m = brisque_libsvm.load_brisque_model(model_path, range_path)
                return brisque_libsvm.predict_brisque(features, m)
            except Exception as e:
                _warnings.warn(f"BRISQUE model failed ({e}). Falling back to heuristic.")

    alpha_mean = (features[0] + features[18]) / 2.0
    return float(np.clip(abs(alpha_mean - 2.0) * 25.0, 0.0, 100.0))


# ---------------------------------------------------------------------------
# NIQE score
# ---------------------------------------------------------------------------

def niqe_score(gray: np.ndarray, model_path: Optional[str] = None) -> float:
    """
    NIQE via Mahalanobis distance between test and reference MSCN statistics
    (Mittal et al. IEEE SPL 2013). Lower = more natural.

    Only patches with variance ≥ 75% of mean patch variance are used —
    flat/uniform patches carry no structural information and would dilute the
    feature mean toward a degenerate estimate.
    """
    patch_size, stride = 96, 64
    h, w = gray.shape

    patches = [
        gray[i:i + patch_size, j:j + patch_size]
        for i in range(0, h - patch_size + 1, stride)
        for j in range(0, w - patch_size + 1, stride)
    ]
    if not patches:
        return float('nan')

    variances     = [float(np.var(p)) for p in patches]
    threshold     = 0.75 * float(np.mean(variances))
    sharp_patches = [p for p, v in zip(patches, variances) if v >= threshold] or patches

    F       = np.array([extract_brisque_features(p) for p in sharp_patches])
    mu_test = np.mean(F, axis=0)                                              # (36,)
    cov_t   = np.cov(F, rowvar=False) + np.eye(F.shape[1]) * 1e-6            # (36,36)

    if model_path is not None:
        try:
            from scipy.io import loadmat
            mat   = loadmat(model_path)
            mu_r  = mat['mu_prisparam'].ravel()    # (36,)
            cov_r = mat['cov_prisparam']            # (36,36)

            d     = mu_test - mu_r
            cov_a = (cov_t + cov_r) / 2.0

            try:
                score = float(np.sqrt(np.maximum(d @ np.linalg.inv(cov_a) @ d, 0.0)))
            except np.linalg.LinAlgError:
                score = float(np.linalg.norm(d))
            return score

        except Exception as e:
            _warnings.warn(f"NIQE model failed ({e}). Falling back to heuristic.")

    return float(np.clip(np.mean(np.abs(F[:, 0] - 2.0)) * 3.0, 0.0, 20.0))


# ---------------------------------------------------------------------------
# JPEG Q-Factor
# ---------------------------------------------------------------------------

def estimate_jpeg_qfactor(image: Image.Image) -> Optional[int]:
    """
    Estimates JPEG Q-factor (0–100) from the luminance quantization table.
    Inverts the Annex K scaling formula (ISO 10918-1): s = median(luma / std50) * 50,
    then maps s → Q via the piecewise inverse of the libjpeg scaling function.
    Returns None if no quantization table is present.
    """
    qt = getattr(image, 'quantization', None)
    if not qt:
        raw = io.BytesIO()
        try:
            image.save(raw, format='JPEG', quality=95)
            raw.seek(0)
            qt = getattr(Image.open(raw), 'quantization', None)
        except Exception:
            return None
    if not qt:
        return None

    luma  = np.array(list(qt[0]), dtype=np.float64)
    std50 = np.array([
        16, 11, 10, 16,  24,  40,  51,  61,
        12, 12, 14, 19,  26,  58,  60,  55,
        14, 13, 16, 24,  40,  57,  69,  56,
        14, 17, 22, 29,  51,  87,  80,  62,
        18, 22, 37, 56,  68, 109, 103,  77,
        24, 35, 55, 64,  81, 104, 113,  92,
        49, 64, 78, 87, 103, 121, 120, 101,
        72, 92, 95, 98, 112, 100, 103,  99,
    ], dtype=np.float64)

    with np.errstate(divide='ignore', invalid='ignore'):
        ratios = np.where(std50 > 0, luma / std50, 1.0)

    s = float(np.median(ratios) * 50.0)
    if   s <= 1.0:  q = 100
    elif s <  50.0: q = int(round(50.0 / s * 50.0))
    else:           q = int(round(100.0 - s / 2.0))
    return int(np.clip(q, 0, 100))


# ---------------------------------------------------------------------------
# Chroma Subsampling
# ---------------------------------------------------------------------------

def detect_chroma_subsampling(image: Image.Image) -> dict:
    """Reads chroma subsampling scheme directly from the JPEG info dict."""
    code = int(image.info.get('subsampling', -1))
    return {
        'scheme':         {0: '4:4:4', 1: '4:2:2', 2: '4:2:0'}.get(code, 'unknown'),
        'code':           code,
        'noise_reliable': bool(code in (CHROMA_FULL, CHROMA_MODERATE)),
    }


# ---------------------------------------------------------------------------
# Resampling Detection
# ---------------------------------------------------------------------------

def detect_resampling(
    gray: np.ndarray,
    image_size: tuple[int, int],
    has_camera_exif: bool = False,
) -> dict:
    """
    Two complementary signals for post-generation resizing:

    Signal 1 — Canonical resolution:
        AI generators produce fixed output dimensions (512, 768, 1024...).
        If neither dimension is a multiple of a canonical size, the image was
        likely resized after generation.
        Exception: when has_camera_exif=True, the resolution is native camera output
        (e.g. 6240×4160 on a Canon 6D) — canonical check is bypassed to avoid
        false positives on authentic photographs.

    Signal 2 — Spectral periodicity (FFT):
        Bilinear/bicubic interpolation introduces periodic peaks in the spectrum,
        detectable by z-score: point > μ + 3.5σ.

    Requires both signals (confidence > 0.5) to flag as resampled — a single signal
    alone yields confidence = 0.5, is_resampled = False.
    """
    w, h = image_size

    def _canonical(dim: int) -> bool:
        return dim in AI_CANONICAL_SIZES or any(dim % s == 0 for s in AI_CANONICAL_SIZES)

    if has_camera_exif:
        canonical_match = True   # native camera resolution — exempt from signal 1
    else:
        canonical_match = bool(_canonical(w) and _canonical(h))

    nearest   = lambda d: int(min(AI_CANONICAL_SIZES, key=lambda s: abs(s - d)))
    suspected = (nearest(w), nearest(h)) if not canonical_match else None

    fft_mag = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
    cy, cx  = np.array(fft_mag.shape) // 2
    fft_mag[cy - 5:cy + 5, cx - 5:cx + 5] = 0.0
    log_mag = np.log1p(fft_mag)

    mean_v = float(np.mean(log_mag))
    std_v  = float(np.std(log_mag))
    peaks  = bool(int(np.sum(log_mag > mean_v + FFT_PEAK_THRESHOLD * std_v)) > 20)

    signals    = [not canonical_match, peaks]
    confidence = float(sum(signals) / len(signals))

    # confidence > 0.5 requires both signals (confidence == 1.0)
    return {
        'is_resampled':            bool(confidence > 0.5),
        'confidence':              round(confidence, 4),
        'canonical_size_match':    canonical_match,
        'spectral_peaks_found':    peaks,
        'suspected_original_size': suspected,
    }


# ---------------------------------------------------------------------------
# Screenshot Detection
# ---------------------------------------------------------------------------

def detect_screenshot(
    gray: np.ndarray,
    image_size: tuple[int, int],
    exif: Optional[dict],
    image_format: Optional[str] = None,
) -> dict:
    """
    Four complementary signals, decision threshold: ≥ 2 active.

    Signal 4 (abrupt integer-valued edges):
        Lossless PNGs have integer-valued gradients by definition, which would
        trivially fire this signal. The corrected version requires edges to be
        both abrupt (|grad| ≥ 10) AND integer-valued — this combination is
        characteristic of UI rendering and avoids false positives on
        photorealistic AI-generated PNGs.
    """
    w, h = image_size

    # Signal 1: screen resolution match
    s1 = bool(
        (w, h) in COMMON_SCREEN_RESOLUTIONS or
        (h, w) in COMMON_SCREEN_RESOLUTIONS
    )

    # Signal 2: no camera EXIF fields
    cam = {'Make', 'Model', 'FocalLength', 'ExposureTime', 'FNumber'}
    s2  = bool(not (exif and any(k in exif for k in cam)))

    # Signal 3: orthogonal FFT peaks from UI edges
    log_mag      = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))))
    cy, cx       = np.array(log_mag.shape) // 2
    overall_mean = float(np.mean(log_mag))
    h_mean       = float(np.mean(log_mag[cy - 3:cy + 3, :]))
    v_mean       = float(np.mean(log_mag[:, cx - 3:cx + 3]))
    s3           = bool((h_mean > overall_mean * 1.4) or (v_mean > overall_mean * 1.4))

    # Signal 4: abrupt integer-valued gradients (see docstring)
    grads       = np.concatenate([
        np.abs(np.diff(gray, axis=0).ravel()),
        np.abs(np.diff(gray, axis=1).ravel()),
    ])
    abrupt_int  = float(np.sum((grads >= 10.0) & (grads == np.round(grads))) / len(grads))
    s4          = bool(abrupt_int > 0.15)

    signals = {
        'resolution_match':       s1,
        'no_camera_exif':         s2,
        'orthogonal_fft_peaks':   s3,
        'high_integer_precision': s4,
    }

    active = int(sum(signals.values()))
    return {
        'is_screenshot': bool(active >= 2),
        'confidence':    round(float(active / len(signals)), 4),
        'signals':       signals,
    }


# ---------------------------------------------------------------------------
# EXIF
# ---------------------------------------------------------------------------

def _extract_exif(image: Image.Image) -> dict:
    try:
        raw = image._getexif()  # type: ignore[attr-defined]
        if not raw:
            return {}
        return {ExifTags.TAGS.get(k, k): v for k, v in raw.items()}
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# assess_input — entry point
# ---------------------------------------------------------------------------

def assess_input(
    image: Image.Image,
    brisque_model_path: Optional[str] = None,
    brisque_range_path: Optional[str] = None,
    niqe_model_path:    Optional[str] = None,
) -> dict:
    """
    Evaluates image quality and origin. Orchestrates all sub-modules and returns
    a dict with quality scores, origin flags, and pipeline activation decisions.

    Args:
        image              : PIL Image (any mode).
        brisque_model_path : path to `allmodel` (LibSVM SVR).
        brisque_range_path : path to `allrange` (LibSVM svm-scale).
        niqe_model_path    : path to niqe_model_release.mat.
    """
    pipeline_warnings: list[str] = []

    # fmt must be captured before convert() — PIL clears image.format on conversion
    fmt = getattr(image, 'format', None)
    if image.mode != 'RGB':
        image = image.convert('RGB')

    gray = np.array(image.convert('L'), dtype=np.float64)
    size = image.size  # (width, height)

    exif            = _extract_exif(image)
    cam_fields      = {'Make', 'Model', 'FocalLength', 'ExposureTime', 'FNumber'}
    has_camera_exif = bool(any(k in exif for k in cam_fields))

    jpeg_qfactor      = estimate_jpeg_qfactor(image)
    chroma            = detect_chroma_subsampling(image)
    screenshot_result = detect_screenshot(gray, size, exif, image_format=fmt)

    # has_camera_exif passed to suppress false positives on native camera resolutions
    resampling_result = detect_resampling(gray, size, has_camera_exif=has_camera_exif)

    brisque = brisque_score(gray, brisque_model_path, brisque_range_path)
    niqe    = niqe_score(gray, niqe_model_path)

    is_heavily_compressed = bool(jpeg_qfactor is not None and jpeg_qfactor < QFACTOR_NOISE_THRESHOLD)
    is_screenshot         = screenshot_result['is_screenshot']
    is_resampled          = resampling_result['is_resampled']

    # -----------------------------------------------------------------------
    # Pipeline activation
    # -----------------------------------------------------------------------
    all_modules = ['fft', 'noise_srm', 'dct', 'exif', 'deep_learning', 'face_geometry', 'c2pa']
    disabled: set[str] = set()
    weights: dict[str, float] = {m: 1.0 for m in all_modules}

    if is_screenshot:
        disabled.update(['noise_srm', 'exif', 'c2pa'])
        weights['fft']           *= 0.5
        weights['deep_learning'] *= 1.5
        pipeline_warnings.append(
            "Screenshot detected — EXIF, SRM and C2PA disabled. "
            "Deep learning weight increased."
        )

    if is_heavily_compressed:
        disabled.add('noise_srm')
        weights['dct']           *= 0.6
        weights['deep_learning'] *= 1.3
        pipeline_warnings.append(
            f"Low JPEG Q-factor ({jpeg_qfactor}) — SRM disabled. "
            "DCT weight reduced."
        )

    if jpeg_qfactor is not None and jpeg_qfactor < QFACTOR_DCT_THRESHOLD:
        disabled.add('dct')
        pipeline_warnings.append(
            f"Very low JPEG Q-factor ({jpeg_qfactor}) — DCT module also disabled."
        )

    if chroma['code'] == CHROMA_COMPRESSED and 'noise_srm' not in disabled:
        weights['noise_srm'] *= 0.7
        pipeline_warnings.append("Chroma 4:2:0 — SRM weight reduced.")

    if not has_camera_exif and 'exif' not in disabled:
        weights['exif'] *= 0.5
        pipeline_warnings.append("No camera EXIF — EXIF module weight reduced.")

    if is_resampled:
        weights['noise_srm'] = weights.get('noise_srm', 1.0) * 0.8
        weights['fft']       *= 0.8
        pipeline_warnings.append(
            "Resampling detected — FFT and SRM weights reduced."
        )

    # Normalize active weights; zero out disabled modules
    active_modules = [m for m in all_modules if m not in disabled]
    total_weight   = sum(weights[m] for m in active_modules)
    normalised: dict[str, float] = {
        m: (round(weights[m] / total_weight, 4) if m not in disabled and total_weight > 0 else 0.0)
        for m in all_modules
    }
    weights = normalised

    return {
        'brisque':                 round(float(brisque), 4),
        'niqe':                    round(float(niqe),    4),
        'jpeg_qfactor':            jpeg_qfactor,
        'chroma':                  chroma,
        'is_screenshot':           is_screenshot,
        'screenshot_confidence':   round(screenshot_result['confidence'], 4),
        'screenshot_signals':      screenshot_result['signals'],
        'is_resampled':            is_resampled,
        'resampling_confidence':   round(resampling_result['confidence'], 4),
        'resampling_details':      resampling_result,
        'is_heavily_compressed':   is_heavily_compressed,
        'exif':                    exif,
        'has_camera_exif':         has_camera_exif,
        'size':                    size,
        'mode':                    image.mode,
        'format':                  fmt,
        'active_modules':          active_modules,
        'disabled_modules':        list(disabled),
        'module_weights':          weights,
        'warnings':                pipeline_warnings,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description='TrueFrame - Input Assessment Module',
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument('image',
        help='Path to the image to evaluate.')
    parser.add_argument('--brisque-model', metavar='PATH', default=None,
        help='Path to allmodel (LibSVM SVR).')
    parser.add_argument('--brisque-range', metavar='PATH', default=None,
        help='Path to allrange (LibSVM svm-scale).')
    parser.add_argument('--niqe-model', metavar='PATH', default=None,
        help='Path to niqe_model_release.mat.')
    parser.add_argument('--show-exif', action='store_true',
        help='Include full EXIF in output.')
    args = parser.parse_args()

    img    = Image.open(args.image)
    result = assess_input(
        img,
        brisque_model_path=args.brisque_model,
        brisque_range_path=args.brisque_range,
        niqe_model_path=args.niqe_model,
    )

    if not args.show_exif:
        keys           = list(result.pop('exif').keys())
        result['exif'] = f'({len(keys)} fields — use --show-exif to display)'

    print(json.dumps(result, indent=2, default=str))