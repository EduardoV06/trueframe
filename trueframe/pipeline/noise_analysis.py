# trueframe/pipeline/noise_analysis.py
#
# Noise Residual Analysis Module (PRNU + SRM)
# --------------------------------------------
# Analyzes the image noise residual to detect the absence or inconsistency
# of noise patterns characteristic of real camera sensors.
#
# Techniques:
#   1. PRNU (Photo Response Non-Uniformity) via Wavelet Wiener
#   2. SRM (Spatial Rich Model) via Laplacian filter
#   3. Residual statistics: variance, kurtosis, skewness
#   4. Spatial noise uniformity map (patch-based)
#   5. Spectral analysis of the PRNU noise residual (FFT of residual)
#
# ---------------------------------------------------------------------------
# ARCHITECTURAL NOTE — FFT here vs. fft_analysis.py
# ---------------------------------------------------------------------------
#   noise_analysis._analyze_residual_spectrum(prnu_residual):
#       Operates on the WAVELET NOISE RESIDUAL. Detects periodicity injected
#       by convolutional networks into the noise layer — a stride artifact
#       that betrays synthetic origin.
#       Signal: spectral peaks in the residual indicate structured (CNN) noise.
#
#   fft_analysis.analyze_fft(image):
#       Operates on the ORIGINAL IMAGE. Detects power spectrum fingerprints —
#       deviation from the natural 1/f² rolloff that GANs and diffusion models
#       fail to reproduce, plus periodic upsampling grid artifacts.
#       Signal: shallow spectral slope, checkerboard peaks in the full image PSD.
#
# These two modules are complementary and must remain separate.
# ---------------------------------------------------------------------------
#
# Output contract (Ensemble Layer):
#   {
#     'module':          'noise_srm',
#     'enabled':         bool,
#     'score':           float,   # 0.0 = real, 1.0 = synthetic
#     'confidence':      float,
#     'ensemble_weight': float,
#     'features':        dict,
#     'visualizations':  dict,
#     'warnings':        list[str],
#   }
#
# Dependencies: numpy, scipy, pywavelets, opencv-python, Pillow

from __future__ import annotations

from typing import Optional

import numpy as np
import cv2
import pywt
from PIL import Image
from scipy import fftpack, stats

try:
    from .common import load_gray_float
except ImportError:  # direct script execution
    from common import load_gray_float  # type: ignore[no-redef]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Real camera PRNU residual variance range.
# Below LOW → noise absent (synthetic). Above HIGH → very noisy image (high ISO),
# module confidence is reduced.
PRNU_VAR_LOW  = 5.0
PRNU_VAR_HIGH = 300.0

# SRM residual variance threshold. The Laplacian amplifies spatial correlation
# breaks; splicing or multi-origin regions produce consistently elevated values.
SRM_VAR_THRESHOLD = 2.0

UNIFORMITY_PATCH = 64

# PRNU residual kurtosis bounds.
# Pure Gaussian noise → Pearson kurtosis ≈ 3.
# Below LOW → residual is too uniform (synthetic / over-smoothed).
# Above HIGH → excessive structure in residual (AI artifacts or manipulation).
KURTOSIS_RESIDUAL_LOW  = 1.5
KURTOSIS_RESIDUAL_HIGH = 8.0

# CNN upsampling periodicity threshold: peak above mean + ZSCORE * std flags
# structured periodicity in the noise residual.
SPECTRAL_PEAK_ZSCORE   = 4.0
SPECTRAL_PEAK_MIN      = 10


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

_load_gray_float = load_gray_float


# ---------------------------------------------------------------------------
# PRNU — Wavelet residual
# ---------------------------------------------------------------------------

def _extract_prnu_residual(
    gray:    np.ndarray,
    wavelet: str = 'db8',
    level:   int = 2,
) -> np.ndarray:
    """
    Extracts the PRNU residual via wavelet decomposition (Lukas et al. 2006).

    All detail subbands are zeroed, retaining only the approximation cA.
    Reconstructing from cA alone yields a low-frequency "clean" version;
    subtracting it from the original isolates sensor noise + PRNU + processing artifacts.

    Real cameras produce PRNU residuals with variance in [PRNU_VAR_LOW, PRNU_VAR_HIGH].
    Synthetic images fall well below this range — generative models don't simulate
    sensor-level noise structure.

    Args:
        gray:    float32 array (H, W).
        wavelet: Wavelet family — db8 (Daubechies 8) is the Lukas et al. default.
        level:   Decomposition levels.
    """
    coeffs          = pywt.wavedec2(gray, wavelet, level=level)
    coeffs_filtered = [coeffs[0]] + [(None, None, None)] * level
    img_smooth      = pywt.waverec2(coeffs_filtered, wavelet)

    img_smooth = cv2.resize(img_smooth, (gray.shape[1], gray.shape[0]))
    return gray - img_smooth.astype(np.float32)


def _analyze_prnu(residual: np.ndarray) -> dict:
    """
    Statistical analysis of the PRNU residual.

    Anomaly signal:
      - Very low variance → absent camera noise (synthetic origin)
      - Kurtosis outside the natural range → atypical noise distribution

    Returns dict with: variance, std, kurtosis, skewness, var_score,
                      kurt_anomaly, prnu_score.
    """
    flat = residual.ravel()
    var  = float(np.var(flat))
    std  = float(np.std(flat))
    kurt = float(stats.kurtosis(flat, fisher=False))
    skew = float(stats.skew(flat))

    # Score is 1.0 when var ≤ PRNU_VAR_LOW (noise absent), falls to 0 at PRNU_VAR_HIGH
    var_score = float(np.clip(
        1.0 - (var - PRNU_VAR_LOW) / (PRNU_VAR_HIGH - PRNU_VAR_LOW),
        0.0, 1.0,
    ))

    kurt_anomaly = 0.0
    if kurt < KURTOSIS_RESIDUAL_LOW:
        kurt_anomaly = float(np.clip(
            (KURTOSIS_RESIDUAL_LOW - kurt) / KURTOSIS_RESIDUAL_LOW,
            0.0, 1.0,
        ))
    elif kurt > KURTOSIS_RESIDUAL_HIGH:
        kurt_anomaly = float(np.clip(
            (kurt - KURTOSIS_RESIDUAL_HIGH) / KURTOSIS_RESIDUAL_HIGH,
            0.0, 1.0,
        ))

    prnu_score = float(np.clip(0.6 * var_score + 0.4 * kurt_anomaly, 0.0, 1.0))

    return {
        'variance':     round(var, 4),
        'std':          round(std, 4),
        'kurtosis':     round(kurt, 4),
        'skewness':     round(skew, 4),
        'var_score':    round(var_score, 4),
        'kurt_anomaly': round(kurt_anomaly, 4),
        'prnu_score':   round(prnu_score, 4),
    }


# ---------------------------------------------------------------------------
# SRM — Laplacian residual
# ---------------------------------------------------------------------------

def _extract_srm_residual(gray: np.ndarray) -> np.ndarray:
    """
    Extracts the SRM residual via second-order Laplacian filter.

    The Laplacian amplifies spatial correlation discontinuities. Tampered or
    multi-origin regions produce a consistently elevated residual. Truncation
    to [-3, 3] follows the classical SRM convention (Fridrich & Kodovsky, 2012).
    """
    kernel   = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32)
    residual = cv2.filter2D(gray, -1, kernel)
    return np.clip(residual, -3.0, 3.0)


def _analyze_srm(residual: np.ndarray) -> dict:
    """
    Statistical analysis of the SRM residual.

    Elevated variance signals local inconsistencies: splicing, partial generation,
    or composition boundaries where correlation structure changes abruptly.

    Returns dict with: variance, std, kurtosis, skewness, srm_score.
    """
    flat = residual.ravel()
    var  = float(np.var(flat))
    std  = float(np.std(flat))
    kurt = float(stats.kurtosis(flat, fisher=False))
    skew = float(stats.skew(flat))

    srm_score = float(np.clip(var / SRM_VAR_THRESHOLD, 0.0, 1.0))

    return {
        'variance':  round(var, 4),
        'std':       round(std, 4),
        'kurtosis':  round(kurt, 4),
        'skewness':  round(skew, 4),
        'srm_score': round(srm_score, 4),
    }


# ---------------------------------------------------------------------------
# Spatial noise uniformity (patch-based)
# ---------------------------------------------------------------------------

def _compute_spatial_uniformity(
    residual:   np.ndarray,
    patch_size: int = UNIFORMITY_PATCH,
) -> dict:
    """
    Measures local variance consistency across non-overlapping patches.

    Real cameras produce spatially uniform noise variance (excluding saturated
    or deep shadow regions). Spliced or composited images show high inter-patch
    variance inconsistency.

    Inconsistency metric: relative MAD (MAD / median), which is the robust
    equivalent of CV (std / mean). A single spliced region won't inflate the
    result the way it would with std-based dispersion.

    Returns dict with: n_patches, mean_patch_var, median_patch_var,
                      mad_relative, uniformity_score.
    """
    h, w       = residual.shape
    variances  = [
        float(np.var(residual[i:i + patch_size, j:j + patch_size]))
        for i in range(0, h - patch_size + 1, patch_size)
        for j in range(0, w - patch_size + 1, patch_size)
    ]

    if len(variances) < 4:
        return {
            'n_patches':        len(variances),
            'mean_patch_var':   float(np.mean(variances)) if variances else 0.0,
            'median_patch_var': 0.0,
            'mad_relative':     0.0,
            'uniformity_score': 0.0,
        }

    arr    = np.array(variances)
    median = float(np.median(arr))
    mad    = float(np.median(np.abs(arr - median)))

    mad_relative = float(mad / (median + 1e-9))

    # mad_relative > 1.0 is strongly suspicious; score saturates at 1.0
    uniformity_score = float(np.clip(mad_relative / 1.0, 0.0, 1.0))

    return {
        'n_patches':        len(variances),
        'mean_patch_var':   round(float(np.mean(arr)), 4),
        'median_patch_var': round(median, 4),
        'mad_relative':     round(mad_relative, 4),
        'uniformity_score': round(uniformity_score, 4),
    }


# ---------------------------------------------------------------------------
# Spectral analysis of the noise residual
# ---------------------------------------------------------------------------

def _analyze_residual_spectrum(residual: np.ndarray) -> dict:
    """
    Analyzes the frequency spectrum of the PRNU NOISE RESIDUAL — not the image.

    Real camera noise is approximately white → flat spectrum.
    CNN upsampling (stride artifacts, transposed convolutions) injects periodicity
    into the residual, detectable as spectral peaks above the noise floor by z-score.

    Each score term is clipped to [0, 1] before combination — prevents either
    term from dominating when the other is near zero.

    Returns dict with: n_spectral_peaks, has_periodic_pattern,
                      peak_zscore, spectrum_score.
    """
    fft_mag = np.abs(fftpack.fftshift(fftpack.fft2(residual.astype(np.float64))))
    cy, cx  = np.array(fft_mag.shape) // 2

    # Zero DC neighborhood — dominant low-frequency component would otherwise
    # inflate the mean and suppress the z-score of genuine spectral peaks.
    fft_mag[cy - 5:cy + 5, cx - 5:cx + 5] = 0.0
    log_mag  = np.log1p(fft_mag)

    mean_val = float(np.mean(log_mag))
    std_val  = float(np.std(log_mag))

    n_peaks      = int(np.sum(log_mag > mean_val + SPECTRAL_PEAK_ZSCORE * std_val))
    has_periodic = bool(n_peaks > SPECTRAL_PEAK_MIN)

    max_val     = float(np.max(log_mag))
    peak_zscore = float((max_val - mean_val) / (std_val + 1e-9))

    term_peaks   = float(np.clip(n_peaks / (SPECTRAL_PEAK_MIN * 5.0), 0.0, 1.0))
    term_zscore  = float(np.clip(
        (peak_zscore - SPECTRAL_PEAK_ZSCORE) / SPECTRAL_PEAK_ZSCORE,
        0.0, 1.0,
    ))
    spectrum_score = float(np.clip(0.5 * term_peaks + 0.5 * term_zscore, 0.0, 1.0))

    return {
        'n_spectral_peaks':     n_peaks,
        'has_periodic_pattern': has_periodic,
        'peak_zscore':          round(peak_zscore, 4),
        'spectrum_score':       round(spectrum_score, 4),
        '_log_spectrum':        log_mag,   # (H, W) float64, _ prefix = internal use only
    }


# ---------------------------------------------------------------------------
# Module score
# ---------------------------------------------------------------------------

def _compute_module_score(
    prnu:          dict,
    srm:           dict,
    uniformity:    dict,
    spectrum:      dict,
    is_compressed: bool,
) -> tuple[float, float]:
    """
    Weighted combination of sub-scores into final score (0=real, 1=synthetic).

    Weights:
      prnu_score        0.35
      srm_score         0.25
      uniformity_score  0.25
      spectrum_score    0.15

    Confidence is reduced for heavily compressed images — JPEG quantization
    destroys part of the noise signal these methods depend on.
    """
    score = float(np.clip(
        0.35 * prnu['prnu_score'] +
        0.25 * srm['srm_score'] +
        0.25 * uniformity['uniformity_score'] +
        0.15 * spectrum['spectrum_score'],
        0.0, 1.0,
    ))
    confidence = 0.7 if is_compressed else 1.0

    return round(score, 4), round(confidence, 4)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def analyze_noise(
    image:      Image.Image,
    assessment: Optional[dict] = None,
) -> dict:
    """
    Module entry point. If `assessment` (dict from assess_input()) is provided:
      - Checks activation in assessment['active_modules'].
      - Inherits ensemble_weight from assessment['module_weights']['noise_srm'].
      - Uses is_heavily_compressed to calibrate confidence.
      - Emits warnings for screenshot, resampling, and 4:2:0 chroma.

    Returns a dict compatible with the Ensemble Layer contract.
    """
    module_warnings: list[str] = []
    ensemble_weight = 1.0
    is_compressed   = False

    if assessment is not None:
        if 'noise_srm' not in assessment.get('active_modules', ['noise_srm']):
            return {
                'module':          'noise_srm',
                'enabled':         False,
                'score':           None,
                'confidence':      None,
                'ensemble_weight': 0.0,
                'features':        {},
                'visualizations':  {},
                'warnings':        ['noise_srm module disabled by input_assessment.'],
            }
        ensemble_weight = assessment.get('module_weights', {}).get('noise_srm', 1.0)
        is_compressed   = bool(assessment.get('is_heavily_compressed', False))

        if assessment.get('is_screenshot'):
            module_warnings.append(
                'Screenshot detected — PRNU residual does not reflect real camera noise; '
                'PRNU signal is invalid for this image type.'
            )
        if assessment.get('is_resampled'):
            module_warnings.append(
                'Resampling detected — bilinear/bicubic interpolation introduces '
                'correlations in the wavelet residual that can mask the PRNU signal.'
            )
        chroma = assessment.get('chroma', {})
        if chroma.get('code') == 2:   # 4:2:0
            module_warnings.append(
                'Chroma subsampling 4:2:0 — chroma downsampling introduces grid '
                'artifacts in the SRM residual; SRM score may be inflated.'
            )

    gray = _load_gray_float(image)

    prnu_residual = _extract_prnu_residual(gray)
    srm_residual  = _extract_srm_residual(gray)

    prnu_stats  = _analyze_prnu(prnu_residual)
    srm_stats   = _analyze_srm(srm_residual)
    uniformity  = _compute_spatial_uniformity(prnu_residual)
    spectrum    = _analyze_residual_spectrum(prnu_residual)

    log_spectrum = spectrum.pop('_log_spectrum', None)

    score, confidence = _compute_module_score(
        prnu_stats, srm_stats, uniformity, spectrum, is_compressed
    )

    return {
        'module':          'noise_srm',
        'enabled':         True,
        'score':           score,
        'confidence':      confidence,
        'ensemble_weight': ensemble_weight,
        'features': {
            'prnu':       prnu_stats,
            'srm':        srm_stats,
            'uniformity': uniformity,
            'spectrum':   spectrum,
        },
        'visualizations': {
            'prnu_residual': prnu_residual,   # (H, W) float32
            'srm_residual':  srm_residual,    # (H, W) float32
            'log_spectrum':  log_spectrum,    # (H, W) float64
        },
        'warnings': module_warnings,
    }


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def plot_residuals(image: Image.Image, result: dict):
    """Original image, PRNU residual, and SRM residual side by side."""
    import matplotlib.pyplot as plt

    gray          = _load_gray_float(image)
    prnu_residual = result['visualizations'].get('prnu_residual')
    srm_residual  = result['visualizations'].get('srm_residual')

    prnu_var = result['features']['prnu']['variance']
    srm_var  = result['features']['srm']['variance']

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    data = [
        (gray,          'Original Image',                     'gray'),
        (prnu_residual, f'PRNU Residual (var={prnu_var:.2f})', 'gray'),
        (srm_residual,  f'SRM Residual (var={srm_var:.2f})',   'RdBu_r'),
    ]
    for ax, (arr, title, cmap) in zip(axes, data):
        ax.imshow(arr, cmap=cmap)
        ax.set_title(title)
        ax.axis('off')

    plt.tight_layout()
    plt.show()


def plot_spectrum(result: dict):
    """Log-magnitude spectrum of the PRNU residual with peak indicators."""
    import matplotlib.pyplot as plt

    log_spec = result['visualizations'].get('log_spectrum')
    if log_spec is None:
        print('Spectrum not available.')
        return

    spec_feat = result['features']['spectrum']
    plt.figure(figsize=(8, 7))
    plt.imshow(log_spec, cmap='inferno')
    plt.colorbar(label='log(1 + |FFT|)')
    plt.title(
        f"PRNU Residual Spectrum  |  "
        f"peaks={spec_feat['n_spectral_peaks']}  "
        f"periodic={spec_feat['has_periodic_pattern']}  "
        f"zscore={spec_feat['peak_zscore']:.2f}"
    )
    plt.axis('off')
    plt.tight_layout()
    plt.show()


def plot_noise_uniformity(result: dict):
    """Patch variance histogram with relative MAD indicator."""
    import matplotlib.pyplot as plt

    prnu_residual = result['visualizations'].get('prnu_residual')
    if prnu_residual is None:
        print('PRNU residual not available.')
        return

    h, w = prnu_residual.shape
    ps   = UNIFORMITY_PATCH
    variances = [
        float(np.var(prnu_residual[i:i + ps, j:j + ps]))
        for i in range(0, h - ps + 1, ps)
        for j in range(0, w - ps + 1, ps)
    ]

    unif_feat  = result['features']['uniformity']
    mad_rel    = unif_feat['mad_relative']
    median_var = unif_feat['median_patch_var']

    plt.figure(figsize=(9, 4))
    plt.hist(variances, bins=40, color='teal', alpha=0.8, edgecolor='white')
    plt.axvline(median_var, color='orange', linestyle='--', label=f'Median={median_var:.2f}')
    plt.title(f'Noise Variance per Patch  |  relative MAD={mad_rel:.4f}')
    plt.xlabel('PRNU Residual Variance')
    plt.ylabel('Patch Count')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description='TrueFrame — Noise Residual Analysis Module (PRNU + SRM)',
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument('image', help='Path to the image to analyze.')
    parser.add_argument('--plot', action='store_true', help='Display visualization plots.')
    args = parser.parse_args()

    img    = Image.open(args.image)
    result = analyze_noise(img)

    output = {k: v for k, v in result.items() if k != 'visualizations'}
    print(json.dumps(output, indent=2, default=str))

    if args.plot:
        plot_residuals(img, result)
        plot_spectrum(result)
        plot_noise_uniformity(result)