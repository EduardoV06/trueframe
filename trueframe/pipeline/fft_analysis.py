# trueframe/pipeline/fft_analysis.py
#
# Frequency Domain Analysis (FFT)
# ---------------------------------------------------------------------------
# Operates on the ORIGINAL IMAGE — see architectural note below.
#
# ---------------------------------------------------------------------------
# ARCHITECTURAL NOTE — this module vs. noise_analysis._analyze_residual_spectrum
# ---------------------------------------------------------------------------
#   noise_analysis._analyze_residual_spectrum(prnu_residual):
#       Operates on the WAVELET NOISE RESIDUAL. Detects stride-induced periodicity
#       in the noise layer — a CNN upsampling fingerprint.
#
#   fft_analysis.analyze_fft(image):
#       Operates on the ORIGINAL IMAGE. Detects power spectrum fingerprints —
#       deviation from the natural 1/f² rolloff, GAN upsampling grid artifacts,
#       artificial anisotropy, and HF energy suppression from diffusion smoothing.
# ---------------------------------------------------------------------------
#
# Signals:
#   1. Spectral slope (α via log-log regression on radial PSD profile)
#   2. Grid / checkerboard artifacts (periodic spectral peaks, conditioned on format)
#   3. Spectral anisotropy (CV excluding naturally dominant cardinal axes)
#   4. HF / total energy ratio (normalized, format-aware thresholds)
#
# Output contract (Ensemble Layer):
#   {
#     'module':          'fft',
#     'enabled':         bool,
#     'score':           float,
#     'confidence':      float,
#     'ensemble_weight': float,
#     'features':        dict,
#     'visualizations':  dict,
#     'warnings':        list[str],
#   }
#
# Dependencies: numpy, scipy, Pillow

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import fftpack
from scipy import stats as scipy_stats
from PIL import Image


# ---------------------------------------------------------------------------
# Calibrated constants
# ---------------------------------------------------------------------------

# --- Slope (Signal 1) ---
# Natural scene PSD follows α ∈ [-4.0, -1.5] (Field 1987; Torralba & Oliva 2003).
SLOPE_NATURAL_MIN   = -4.0   # steeper → likely aggressive diffusion smoothing
SLOPE_NATURAL_MAX   = -1.5   # shallower → GAN / synthesis artifact
SLOPE_GAN_MAX       = -0.5   # above → score saturates at 1.0

# --- Peaks / checkerboard (Signal 2) ---
PEAK_ZSCORE_THRESHOLD  = 4.5   # raised to tolerate naturally sharp HF peaks

PEAK_FRACTION_NATURAL  = 0.001
PEAK_FRACTION_SYNTH    = 0.005
PEAK_MIN_COUNT         = 8     # minimum peaks required to assess grid regularity

GRID_REGULARITY_STD    = 20.0

# --- Anisotropy (Signal 3) ---
ANGLE_BIN_DEG          = 10

CARDINAL_MARGIN        = 15

ANISOTROPY_CV_NATURAL  = 1.5
ANISOTROPY_CV_SYNTH    = 3.0

# --- HF fraction (Signal 4) ---
HF_RADIUS_FRACTION     = 0.85
DC_EXCLUSION_FRACTION  = 0.02

# Canon 6D Mark II measured at 3.85e-5. Diffusion JPEG expected < 2e-5
# (denoising + quantization removes HF energy).
HF_FRACTION_CAMERA_JPG = 5e-5
HF_FRACTION_SYNTH_JPG  = 2e-5

# PNG thresholds estimated from Corvi 2023 — not yet validated on real camera dataset.
HF_FRACTION_CAMERA_PNG = 5e-4
HF_FRACTION_SYNTH_PNG  = 3e-5
HF_NEEDS_CALIBRATION   = True

# --- Confidence ---
QFACTOR_CONFIDENCE_THRESHOLD = 70


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _load_gray_float(image: Image.Image) -> np.ndarray:
    return np.array(image.convert('L'), dtype=np.float32)


def _is_jpeg(image: Image.Image) -> bool:
    fmt = getattr(image, 'format', None) or ''
    return fmt.upper() in ('JPEG', 'JPG')


def _estimate_jpeg_qfactor(image: Image.Image) -> Optional[int]:
    """
    Estimates Q-factor directly from the image's DQT table.
    Inverts the JPEG standard quantization formula: s = median(luma / std50) * 50,
    then maps s to Q via the piecewise inverse of the libjpeg scaling function.
    """
    qt = getattr(image, 'quantization', None)
    if not qt:
        return None

    luma  = np.array(list(qt[0]), dtype=np.float64)
    std50 = np.array([
        16, 11, 10, 16, 24, 40, 51, 61,
        12, 12, 14, 19, 26, 58, 60, 55,
        14, 13, 16, 24, 40, 57, 69, 56,
        14, 17, 22, 29, 51, 87, 80, 62,
        18, 22, 37, 56, 68, 109, 103, 77,
        24, 35, 55, 64, 81, 104, 113, 92,
        49, 64, 78, 87, 103, 121, 120, 101,
        72, 92, 95, 98, 112, 100, 103, 99,
    ], dtype=np.float64)

    with np.errstate(divide='ignore', invalid='ignore'):
        ratios = np.where(std50 > 0, luma / std50, 1.0)

    s = float(np.median(ratios) * 50.0)
    if   s <= 1.0:  q = 100
    elif s < 50.0:  q = int(round(50.0 / s * 50.0))
    else:           q = int(round(100.0 - s / 2.0))
    return int(np.clip(q, 0, 100))


def _compute_psd(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, int]:
    """
    Computes the centered 2D power spectral density (PSD = |F|²).

    Returns:
        psd:     (H, W) float64 — centered power spectrum
        log_vis: (H, W) float64 — 20·log(|F|+1) dB for visualization
        cy, cx:  zero-frequency coordinates
    """
    f      = fftpack.fft2(gray.astype(np.float64))
    fshift = fftpack.fftshift(f)
    psd    = np.abs(fshift) ** 2
    log_vis = 20.0 * np.log(np.abs(fshift) + 1.0)
    h, w   = gray.shape
    return psd, log_vis, h // 2, w // 2


def _radial_profile(psd: np.ndarray, cy: int, cx: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Mean radial PSD profile via bincount — O(N), no Python loop.

    Returns:
        radii:   integer radii [0, 1, …, r_max]
        profile: mean energy per radius bin
    """
    h, w     = psd.shape
    y, x     = np.indices((h, w))
    r        = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(np.int32).ravel()
    psd_flat = psd.ravel()

    count   = np.bincount(r)
    total   = np.bincount(r, weights=psd_flat)
    valid   = count > 0
    profile = np.zeros(len(count))
    profile[valid] = total[valid] / count[valid]

    return np.arange(len(count)), profile


# ---------------------------------------------------------------------------
# Signal 1 — Spectral slope
# ---------------------------------------------------------------------------

def _spectral_slope(psd: np.ndarray, cy: int, cx: int) -> dict:
    """
    Fits α of the power law PSD(r) ∝ r^α via log-log linear regression on
    the radial profile. Natural range calibrated to [-4.0, -1.5].

    Shallow slope (α > -1.5) is the primary GAN fingerprint — generators fail
    to reproduce the natural HF rolloff. Over-smoothing (α < -4.0) gets a capped
    score of 0.5: it is a weaker signal, consistent with aggressive diffusion
    denoising but also with heavy JPEG compression of real images.

    DC (r=0) and edges (r > 95% r_max) are excluded — windowing artifacts distort
    the spectrum near the boundary.
    """
    radii, profile = _radial_profile(psd, cy, cx)

    r_max     = len(radii) - 1
    mask      = (radii >= 1) & (radii <= int(r_max * 0.95)) & (profile > 0)
    log_r     = np.log(radii[mask].astype(np.float64))
    log_psd   = np.log(profile[mask])

    if len(log_r) < 10:
        return {
            'slope': None, 'intercept': None, 'r_squared': None,
            'slope_deviation': None, 'slope_score': 0.0,
            '_radii': radii, '_profile': profile,
        }

    result    = scipy_stats.linregress(log_r, log_psd)
    slope     = float(result.slope)
    intercept = float(result.intercept)
    r_sq      = float(result.rvalue ** 2)

    if SLOPE_NATURAL_MIN <= slope <= SLOPE_NATURAL_MAX:
        slope_score = 0.0
    elif slope > SLOPE_NATURAL_MAX:
        # Shallow: GAN artifact — linear ramp to 1.0 at SLOPE_GAN_MAX
        slope_score = float(np.clip(
            (slope - SLOPE_NATURAL_MAX) / (SLOPE_GAN_MAX - SLOPE_NATURAL_MAX),
            0.0, 1.0,
        ))
    else:
        # Over-smooth: weaker signal, capped at 0.5
        slope_score = float(np.clip(
            (SLOPE_NATURAL_MIN - slope) / abs(SLOPE_NATURAL_MIN),
            0.0, 0.5,
        ))

    return {
        'slope':           round(slope, 4),
        'intercept':       round(intercept, 4),
        'r_squared':       round(r_sq, 4),
        'slope_deviation': round(slope - SLOPE_NATURAL_MAX, 4),  # positive = shallow = GAN-like
        'natural_range':   [SLOPE_NATURAL_MIN, SLOPE_NATURAL_MAX],
        'slope_score':     round(slope_score, 4),
        '_radii':          radii,
        '_profile':        profile,
    }


# ---------------------------------------------------------------------------
# Signal 2 — Grid / checkerboard artifacts
# ---------------------------------------------------------------------------

def _peak_analysis(psd: np.ndarray, cy: int, cx: int, is_jpeg: bool) -> dict:
    """
    Detects periodic spectral peaks characteristic of GAN upsampling grids.

    Returns dict with: n_peaks, peak_fraction, has_periodic_pattern,
                      peak_zscore, grid_regularity_std, is_regular_grid,
                      checkerboard_score.
    """
    # log(|F|+1) = log(sqrt(PSD)+1) stabilizes variance across magnitude scales
    log_mag          = np.log1p(np.sqrt(psd))
    log_mag_nobias   = log_mag.copy()
    log_mag_nobias[cy - 5:cy + 5, cx - 5:cx + 5] = 0.0

    h, w         = psd.shape
    spectrum_area = float(h * w)

    mean_val = float(np.mean(log_mag_nobias))
    std_val  = float(np.std(log_mag_nobias))

    peak_mask     = log_mag_nobias > mean_val + PEAK_ZSCORE_THRESHOLD * std_val
    n_peaks       = int(np.sum(peak_mask))
    peak_fraction = float(n_peaks / spectrum_area)
    has_periodic  = bool(peak_fraction > PEAK_FRACTION_NATURAL)

    max_val     = float(np.max(log_mag_nobias))
    peak_zscore = float((max_val - mean_val) / (std_val + 1e-9))

    grid_reg_std    = None
    is_regular_grid = False

    if not is_jpeg and n_peaks >= PEAK_MIN_COUNT:
        ys, xs        = np.where(peak_mask)
        angles        = np.degrees(np.arctan2(ys - cy, xs - cx)) % 360.0
        angles_sorted = np.sort(angles)
        spacings      = np.diff(angles_sorted)
        spacings      = np.append(spacings, (360.0 - angles_sorted[-1]) + angles_sorted[0])
        grid_reg_std  = float(np.std(spacings))
        is_regular_grid = bool(grid_reg_std < GRID_REGULARITY_STD)

    term_frac   = float(np.clip(
        (peak_fraction - PEAK_FRACTION_NATURAL) /
        (PEAK_FRACTION_SYNTH - PEAK_FRACTION_NATURAL),
        0.0, 1.0,
    ))
    # JPEG DCT 8x8 codec produces very sharp spectral peaks (measured Canon: peak_zscore=7.25)
    # regardless of image origin — term_zscore would be meaningless here.
    # For JPEG, peak_fraction (normalized count) is the only reliable discriminant.
    term_zscore = 0.0 if is_jpeg else float(np.clip(
        (peak_zscore - PEAK_ZSCORE_THRESHOLD) / PEAK_ZSCORE_THRESHOLD,
        0.0, 1.0,
    ))
    term_grid   = (1.0 if is_regular_grid else 0.0) if not is_jpeg else 0.0

    if is_jpeg:
        checkerboard_score = float(np.clip(
            0.75 * term_frac + 0.25 * term_grid,
            0.0, 1.0,
        ))
    else:
        checkerboard_score = float(np.clip(
            0.40 * term_frac + 0.35 * term_zscore + 0.25 * term_grid,
            0.0, 1.0,
        ))

    return {
        'n_peaks':              n_peaks,
        'peak_fraction':        round(peak_fraction, 6),
        'has_periodic_pattern': has_periodic,
        'peak_zscore':          round(peak_zscore, 4),
        'grid_regularity_std':  round(grid_reg_std, 4) if grid_reg_std is not None else None,
        'is_regular_grid':      is_regular_grid,
        'jpeg_grid_test_skipped': is_jpeg,
        'checkerboard_score':   round(checkerboard_score, 4),
    }


# ---------------------------------------------------------------------------
# Signal 3 — Spectral anisotropy
# ---------------------------------------------------------------------------

def _spectral_anisotropy(psd: np.ndarray, cy: int, cx: int) -> dict:
    """
    Measures artificial directional anisotropy, excluding cardinal axes.

    Real cameras: CV over non-cardinal bins ≈ 0.3–1.0 (gradual variation).
    AI with oriented filters: CV > ANISOTROPY_CV_SYNTH (> 3.0).
    Cardinal axes (0°, 90°, 180°) are excluded because horizontal/vertical
    dominance is structural in natural images and would inflate the CV baseline.
    """
    h, w    = psd.shape
    y, x    = np.indices((h, w))
    theta   = np.degrees(np.arctan2(y - cy, x - cx)) % 180.0

    angle_bins       = np.arange(0, 181, ANGLE_BIN_DEG)
    variance_per_bin: list[float] = []
    bin_centers      = (angle_bins[:-1] + angle_bins[1:]) / 2.0

    for i in range(len(angle_bins) - 1):
        mask = (theta >= angle_bins[i]) & (theta < angle_bins[i + 1])
        variance_per_bin.append(float(np.var(psd[mask])) if np.sum(mask) > 0 else 0.0)

    cardinals = [0.0, 90.0, 180.0]
    non_cardinal_mask = np.ones(len(bin_centers), dtype=bool)
    for c in cardinals:
        non_cardinal_mask &= (np.abs(bin_centers - c) > CARDINAL_MARGIN)

    vpa     = np.array(variance_per_bin)
    vpa_nc  = vpa[non_cardinal_mask]

    if len(vpa_nc) < 3:
        cv = 0.0
    else:
        mean_v = float(np.mean(vpa_nc))
        std_v  = float(np.std(vpa_nc))
        cv     = float(std_v / (mean_v + 1e-9))

    dominant_bin   = int(np.argmax(vpa))
    dominant_angle = float(angle_bins[dominant_bin])

    anisotropy_score = float(np.clip(
        (cv - ANISOTROPY_CV_NATURAL) / (ANISOTROPY_CV_SYNTH - ANISOTROPY_CV_NATURAL),
        0.0, 1.0,
    ))

    return {
        'angle_bins':             angle_bins[:-1].tolist(),
        'variance_per_angle':     [round(v, 4) for v in variance_per_bin],
        'cv_anisotropy':          round(cv, 4),
        'cv_non_cardinal_only':   True,
        'dominant_angle_deg':     round(dominant_angle, 1),
        'anisotropy_score':       round(anisotropy_score, 4),
    }


# ---------------------------------------------------------------------------
# Signal 4 — High-frequency energy fraction
# ---------------------------------------------------------------------------

def _hf_fraction(
    psd:      np.ndarray,
    cy:       int,
    cx:       int,
    is_jpeg:  bool,
) -> dict:
    """
    HF_fraction = sum(PSD[r > 85% r_max]) / sum(PSD[r > 2% r_max])

    Diffusion models suppress HF energy via iterative denoising — the smoothed output
    has systematically lower HF_fraction than real camera images of the same resolution.
    Excluding the DC band from the denominator prevents the dominant low-frequency
    energy from masking the HF signal entirely in high-resolution images.

    JPEG vs PNG: DCT quantization independently removes HF energy — a real JPEG will
    have lower HF_fraction than its lossless equivalent. Separate thresholds per format
    avoid penalizing authentic JPEG images for compression-induced HF loss.
    PNG thresholds are flagged as needing empirical validation (HF_NEEDS_CALIBRATION).
    """
    radii, profile = _radial_profile(psd, cy, cx)
    r_max = float(len(radii) - 1)

    total_mask = radii >= r_max * DC_EXCLUSION_FRACTION
    hf_mask    = radii >= r_max * HF_RADIUS_FRACTION

    total_energy = float(np.sum(profile[total_mask])) + 1e-9
    hf_energy    = float(np.sum(profile[hf_mask]))
    hf_frac      = float(hf_energy / total_energy)

    cam_min  = HF_FRACTION_CAMERA_JPG if is_jpeg else HF_FRACTION_CAMERA_PNG
    synth_max = HF_FRACTION_SYNTH_JPG  if is_jpeg else HF_FRACTION_SYNTH_PNG

    # Score rises when hf_frac falls below the camera baseline toward the synthetic floor
    hf_score = float(np.clip(
        (cam_min - hf_frac) / (cam_min - synth_max + 1e-12),
        0.0, 1.0,
    ))

    return {
        'hf_energy':          round(hf_energy, 4),
        'total_energy':       round(total_energy, 4),
        'hf_fraction':        round(hf_frac, 8),
        'format_adjusted':    is_jpeg,
        'needs_calibration':  HF_NEEDS_CALIBRATION and not is_jpeg,
        'hf_score':           round(hf_score, 4),
    }


# ---------------------------------------------------------------------------
# Module score
# ---------------------------------------------------------------------------

def _compute_module_score(
    slope:        dict,
    peaks:        dict,
    anisotropy:   dict,
    hf:           dict,
    jpeg_qfactor: Optional[int],
    is_jpeg:      bool,
) -> tuple[float, float]:
    """
    Weighted combination of the four sub-scores.

    When HF is flagged as needs_calibration (PNG without camera reference), its weight
    is zeroed and redistributed to slope and checkerboard to avoid contaminating the score
    with an uncalibrated signal.

    Confidence schedule:
      JPEG, Q < 70:  slope corrupted by quantization → clipped to [0.3, 0.7]
      JPEG, Q ≥ 70:  slope mildly affected → 0.8
      PNG:           full confidence
    """
    slope_score = slope.get('slope_score') or 0.0
    hf_uncalibrated = hf.get('needs_calibration', False)

    w_slope  = 0.50 if hf_uncalibrated else 0.45
    w_checks = 0.45 if hf_uncalibrated else 0.40
    w_anis   = 0.05
    w_hf     = 0.00 if hf_uncalibrated else 0.10

    if slope.get('slope') is None:
        # Image too small for reliable regression — consolidate into checkerboard
        score = float(np.clip(
            (w_checks + w_slope) * peaks['checkerboard_score'] +
            w_anis * anisotropy['anisotropy_score'] +
            w_hf   * hf['hf_score'],
            0.0, 1.0,
        ))
    else:
        score = float(np.clip(
            w_slope  * slope_score +
            w_checks * peaks['checkerboard_score'] +
            w_anis   * anisotropy['anisotropy_score'] +
            w_hf     * hf['hf_score'],
            0.0, 1.0,
        ))

    if is_jpeg:
        if jpeg_qfactor is not None and jpeg_qfactor < QFACTOR_CONFIDENCE_THRESHOLD:
            confidence = float(np.clip(jpeg_qfactor / QFACTOR_CONFIDENCE_THRESHOLD, 0.3, 0.7))
        else:
            confidence = 0.8
    else:
        confidence = 1.0

    return round(score, 4), round(confidence, 4)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def analyze_fft(
    image:      Image.Image,
    assessment: Optional[dict] = None,
) -> dict:
    """
    Module entry point. PSD is computed once and passed to all sub-functions —
    avoids recomputing the FFT four times.

    If `assessment` is provided: checks activation, inherits ensemble_weight and
    jpeg_qfactor. When standalone: auto-detects jpeg_qfactor from the image.
    """
    module_warnings: list[str] = []
    ensemble_weight = 1.0
    jpeg_qfactor: Optional[int] = None
    is_jpeg = _is_jpeg(image)

    if assessment is not None:
        if 'fft' not in assessment.get('active_modules', ['fft']):
            return {
                'module': 'fft', 'enabled': False,
                'score': None, 'confidence': None,
                'ensemble_weight': 0.0,
                'features': {}, 'visualizations': {},
                'warnings': ['FFT module disabled by input_assessment.'],
            }
        ensemble_weight = assessment.get('module_weights', {}).get('fft', 1.0)
        jpeg_qfactor    = assessment.get('jpeg_qfactor')
    else:
        # Standalone: detect Q-factor directly from image
        jpeg_qfactor = _estimate_jpeg_qfactor(image)

    if not is_jpeg:
        module_warnings.append(
            'HF_fraction (PNG): thresholds estimated from limited sample — '
            'weight zeroed until calibration with real dataset (50+ cameras and 50+ AI images).'
        )
    if is_jpeg:
        module_warnings.append(
            'JPEG image — checkerboard term_zscore suppressed (DCT 8x8 codec '
            'inflates peak_zscore artificially). Slope and HF mildly affected. '
            'Confidence reduced to 0.8.'
        )
    if jpeg_qfactor is not None and jpeg_qfactor < QFACTOR_CONFIDENCE_THRESHOLD:
        module_warnings.append(
            f'Low Q-factor ({jpeg_qfactor}) — slope and HF signals corrupted '
            'by DCT quantization. Confidence substantially reduced.'
        )
    if assessment is not None and assessment.get('is_screenshot'):
        module_warnings.append(
            'Screenshot detected — orthogonal UI peaks unrelated to synthesis.'
        )
    if assessment is not None and assessment.get('is_resampled'):
        module_warnings.append(
            'Resampling detected — interpolation may artificially elevate peak_fraction.'
        )

    gray          = _load_gray_float(image)
    psd, log_vis, cy, cx = _compute_psd(gray)

    slope      = _spectral_slope(psd, cy, cx)
    peaks      = _peak_analysis(psd, cy, cx, is_jpeg=is_jpeg)
    anisotropy = _spectral_anisotropy(psd, cy, cx)
    hf         = _hf_fraction(psd, cy, cx, is_jpeg=is_jpeg)

    score, confidence = _compute_module_score(
        slope, peaks, anisotropy, hf, jpeg_qfactor, is_jpeg
    )

    radii   = slope.pop('_radii', None)
    profile = slope.pop('_profile', None)

    return {
        'module':          'fft',
        'enabled':         True,
        'score':           score,
        'confidence':      confidence,
        'ensemble_weight': ensemble_weight,
        'features': {
            'spectral_slope': slope,
            'peaks':          peaks,
            'anisotropy':     anisotropy,
            'hf':             hf,
            'jpeg_qfactor':   jpeg_qfactor,
            'is_jpeg':        is_jpeg,
        },
        'visualizations': {
            'log_spectrum':   log_vis,           # (H, W) float64 dB
            'radial_profile': (radii, profile),  # (r[], PSD(r)[]) for slope plot
        },
        'warnings': module_warnings,
    }


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def plot_spectrum(result: dict):
    """Log-magnitude spectrum heatmap."""
    import matplotlib.pyplot as plt

    log_spec   = result['visualizations'].get('log_spectrum')
    peaks_feat = result['features']['peaks']
    if log_spec is None:
        return

    plt.figure(figsize=(8, 7))
    plt.imshow(log_spec, cmap='inferno')
    plt.colorbar(label='20·log(|F|+1) dB')
    plt.title(
        f"FFT Spectrum  |  peak_frac={peaks_feat['peak_fraction']:.5f}  "
        f"regular_grid={peaks_feat['is_regular_grid']}  "
        f"score={result['score']}"
    )
    plt.axis('off')
    plt.tight_layout()
    plt.show()


def plot_radial_profile(result: dict):
    """Log-log radial PSD profile with fitted power law and natural range band."""
    import matplotlib.pyplot as plt

    radii, profile = result['visualizations'].get('radial_profile', (None, None))
    slope_feat     = result['features']['spectral_slope']
    if radii is None:
        return

    alpha = slope_feat.get('slope')
    r_sq  = slope_feat.get('r_squared')
    r_max = len(radii) - 1
    mask  = (radii >= 1) & (radii <= int(r_max * 0.95)) & (profile > 0)

    plt.figure(figsize=(9, 5))
    plt.loglog(radii[mask], profile[mask], color='steelblue', alpha=0.7, label='Radial PSD')

    if alpha is not None:
        intercept = slope_feat['intercept']
        fit_line  = np.exp(intercept) * (radii[mask].astype(float) ** alpha)
        plt.loglog(radii[mask], fit_line, 'r--',
                   label=f'Fit: α={alpha:.2f}  R²={r_sq:.3f}')

    r_ref = radii[mask]
    y_nat_min = np.exp(np.log(profile[mask[0] if mask.any() else 0] + 1e-9)) * (r_ref ** SLOPE_NATURAL_MIN)
    y_nat_max = np.exp(np.log(profile[mask[0] if mask.any() else 0] + 1e-9)) * (r_ref ** SLOPE_NATURAL_MAX)

    plt.title('Radial PSD Profile  |  natural range shaded [-4.0, -1.5]')
    plt.xlabel('Radial frequency')
    plt.ylabel('Mean spectral power')
    plt.legend()
    plt.grid(alpha=0.3, which='both')
    plt.tight_layout()
    plt.show()


def plot_anisotropy(result: dict):
    """Angular spectral variance polar plot — non-cardinal bins only."""
    import matplotlib.pyplot as plt

    anis  = result['features']['anisotropy']
    bins  = np.array(anis['angle_bins'])
    vpa   = np.array(anis['variance_per_angle'])
    cv    = anis['cv_anisotropy']
    score = anis['anisotropy_score']

    theta = np.deg2rad(bins)
    theta = np.append(theta, theta[0])
    vpa_n = np.append(vpa, vpa[0])

    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=(6, 6))
    ax.plot(theta, vpa_n, color='darkorange')
    ax.fill(theta, vpa_n, alpha=0.25, color='darkorange')
    ax.set_title(f'Anisotropy (non-cardinal bins)  |  CV={cv:.3f}  score={score}', pad=15)
    plt.tight_layout()
    plt.show()


def plot_hf_fraction(result: dict):
    """Normalized radial PSD with HF/total bands marked."""
    import matplotlib.pyplot as plt

    radii, profile = result['visualizations'].get('radial_profile', (None, None))
    if radii is None:
        return

    hf_feat = result['features']['hf']
    r_max   = float(len(radii) - 1)
    mask    = (radii >= 1) & (profile > 0)
    r_norm  = radii[mask] / r_max
    p_norm  = profile[mask] / (np.max(profile[mask]) + 1e-9)

    plt.figure(figsize=(9, 4))
    plt.semilogy(r_norm, p_norm, color='steelblue', label='Normalized PSD')
    plt.axvspan(HF_RADIUS_FRACTION, 1.0, alpha=0.18, color='red', label='HF band')
    plt.axvspan(DC_EXCLUSION_FRACTION, HF_RADIUS_FRACTION,
                alpha=0.08, color='green', label='Total band (ex-DC)')
    plt.title(
        f"HF fraction = {hf_feat['hf_fraction']:.6f}  |  "
        f"score={hf_feat['hf_score']}  "
        f"(JPEG adj={hf_feat['format_adjusted']})"
    )
    plt.xlabel('Normalized radial frequency')
    plt.ylabel('Power (log)')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import argparse, json

    parser = argparse.ArgumentParser(
        description='TrueFrame — FFT Frequency Domain Analysis',
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument('image', help='Path to the image to analyze.')
    parser.add_argument('--plot', action='store_true', help='Display visualization plots.')
    args = parser.parse_args()

    img    = Image.open(args.image)
    result = analyze_fft(img)

    output = {k: v for k, v in result.items() if k != 'visualizations'}
    print(json.dumps(output, indent=2, default=str))

    if args.plot:
        plot_spectrum(result)
        plot_radial_profile(result)
        plot_anisotropy(result)
        plot_hf_fraction(result)