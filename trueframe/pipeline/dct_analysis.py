# trueframe/pipeline/dct_analysis.py
#
# DCT Block Artifact Analysis
# ----------------------------
# Detects JPEG compression signature inconsistencies (double-JPEG, splicing)
# and atypical AC coefficient distributions that separate photographic from synthetic images.
#
# Techniques:
#   1. AC coefficient kurtosis/skewness  — Laplacian vs. flattened synthetic distribution
#   2. Block boundary discontinuity      — 8x8 block artifact ratio
#   3. Multi-quality ELA                 — closes the double-JPEG blind spot at fixed Q
#   4. ELA sliding window                — catches localized splicing invisible to global variance
#   5. Region comparison via Wasserstein — histogrammed for O(bins) instead of O(n log n)
#
# Output contract (Ensemble Layer):
#   {
#     'module':          'dct',
#     'enabled':         bool,
#     'score':           float,   # 0.0 = real, 1.0 = synthetic
#     'confidence':      float,
#     'ensemble_weight': float,
#     'features':        dict,
#     'visualizations':  dict,
#     'warnings':        list[str],
#   }

from __future__ import annotations

import io
from typing import Optional

import numpy as np
import cv2
from PIL import Image
from scipy.fftpack import dctn
from scipy import stats
from skimage.util import view_as_blocks
from skimage.measure import shannon_entropy

try:
    from .common import load_gray_float
except ImportError:  # direct script execution
    from common import load_gray_float  # type: ignore[no-redef]


# AC coefficient (0,1) sits at low frequency — sensitive to splicing before texture detail kicks in.
DEFAULT_COEFF = (0, 1)

EMD_ALERT_THRESHOLD    = 2.0
EMD_CRITICAL_THRESHOLD = 5.0

ELA_QUALITIES = (75, 85, 92)
ELA_SCALE     = 15  # visual amplification factor for ELA maps

# Natural images follow a super-Gaussian (Laplacian-like) AC distribution → Pearson kurtosis > 3.
# Synthetic images tend toward more uniform AC distributions, pulling kurtosis down.
NATURAL_KURTOSIS_MIN = 3.0

# Below this Q-factor, JPEG quantization artificially flattens the AC distribution,
# making kurtosis indistinguishable from synthetic. Scale anomaly by (qfactor / threshold)
# to suppress false positives on heavily compressed social media images.
KURTOSIS_QFACTOR_ATTENUATION_THRESHOLD = 75

# Each ELA component is clipped individually before the weighted sum — prevents a single
# extreme term from collapsing the score to 1.0 regardless of the other component.
ELA_STD_THRESHOLD = 4.0
ELA_VAR_THRESHOLD = 64.0  # = ELA_STD_THRESHOLD²

# A window is flagged as anomalous if its std exceeds median + SIGMA_FACTOR * MAD.
# MAD instead of std-of-stds: robust to outliers, which are exactly the signal we want.
ELA_WINDOW_SIZE         = 64
ELA_WINDOW_STRIDE       = 32
ELA_WINDOW_SIGMA_FACTOR = 3.0

# Above this count, project coefficients onto a histogram and pass densities to
# wasserstein_distance — reduces from O(n log n) to O(bins) with negligible forensic loss.
EMD_HISTOGRAM_THRESHOLD = 8_000
EMD_N_BINS              = 256
EMD_COEFF_RANGE         = (-128.0, 128.0)


# ---------------------------------------------------------------------------
# Block extraction
# ---------------------------------------------------------------------------

_load_gray = load_gray_float


def _extract_dct_blocks(gray: np.ndarray) -> np.ndarray:
    """Returns (n_rows, n_cols, 8, 8) orthonormalized DCT coefficients."""
    h = (gray.shape[0] // 8) * 8
    w = (gray.shape[1] // 8) * 8
    blocks = view_as_blocks(gray[:h, :w], block_shape=(8, 8))
    return dctn(blocks.astype(np.float64), axes=(2, 3), norm='ortho')


# ---------------------------------------------------------------------------
# DCT statistics
# ---------------------------------------------------------------------------

def _compute_dct_statistics(
    dct_blocks:   np.ndarray,
    jpeg_qfactor: Optional[int] = None,
) -> dict:
    """
    Global AC coefficient statistics. Index [0,0] (DC component) is excluded.

    Q-factor attenuation: aggressive JPEG quantization flattens the AC distribution
    independently of image origin — scaling the anomaly prevents penalizing authentic
    camera photos that passed through lossy pipelines (WhatsApp, Instagram, etc.).
    """
    dc_coeffs = dct_blocks[:, :, 0, 0].ravel()
    ac_coeffs = dct_blocks[:, :, :, :].reshape(-1, 64)[:, 1:].ravel()

    kurt = float(stats.kurtosis(ac_coeffs, fisher=False))  # Pearson
    skew = float(stats.skew(ac_coeffs))

    raw_anomaly = float(max(0.0, NATURAL_KURTOSIS_MIN - kurt) / NATURAL_KURTOSIS_MIN)

    if jpeg_qfactor is not None and jpeg_qfactor < KURTOSIS_QFACTOR_ATTENUATION_THRESHOLD:
        attenuation      = float(jpeg_qfactor) / KURTOSIS_QFACTOR_ATTENUATION_THRESHOLD
        kurtosis_anomaly = round(raw_anomaly * attenuation, 4)
        attenuated       = True
    else:
        kurtosis_anomaly = round(raw_anomaly, 4)
        attenuated       = False

    return {
        'dc_mean':             float(np.mean(dc_coeffs)),
        'dc_std':              float(np.std(dc_coeffs)),
        'ac_mean':             float(np.mean(ac_coeffs)),
        'ac_std':              float(np.std(ac_coeffs)),
        'ac_variance':         float(np.var(ac_coeffs)),
        'kurtosis':            round(kurt, 4),
        'skewness':            round(skew, 4),
        'kurtosis_anomaly':    kurtosis_anomaly,
        'kurtosis_attenuated': attenuated,
    }


# ---------------------------------------------------------------------------
# Block boundary discontinuity
# ---------------------------------------------------------------------------

def _compute_block_boundary_score(gray: np.ndarray) -> dict:
    """
    Measures 8x8 boundary jumps relative to internal gradient magnitude.

    Photographic JPEG artifacts are proportional to local gradients → boundary_ratio ≈ 1.
    AI images forced into JPEG show either abrupt discontinuities (generated without native
    compression) or none at all (PNG→JPEG pipeline). boundary_score linearizes the ratio
    over [1.0, 2.5].
    """
    h = (gray.shape[0] // 8) * 8
    w = (gray.shape[1] // 8) * 8
    g = gray[:h, :w].astype(np.float32)

    h_boundaries  = np.abs(g[7::8, :][:-1, :] - g[8::8, :])
    v_boundaries  = np.abs(g[:, 7::8][:, :-1] - g[:, 8::8])

    internal_h    = np.abs(np.diff(g, axis=0))
    internal_v    = np.abs(np.diff(g, axis=1))
    mean_internal = float((np.mean(internal_h) + np.mean(internal_v)) / 2.0)
    mean_h_jump   = float(np.mean(h_boundaries))
    mean_v_jump   = float(np.mean(v_boundaries))

    boundary_ratio = (
        (mean_h_jump + mean_v_jump) / (2.0 * mean_internal)
        if mean_internal > 1e-6 else 0.0
    )
    boundary_score = float(np.clip((boundary_ratio - 1.0) / 1.5, 0.0, 1.0))

    return {
        'mean_h_boundary_jump': round(mean_h_jump, 4),
        'mean_v_boundary_jump': round(mean_v_jump, 4),
        'mean_internal_diff':   round(mean_internal, 4),
        'boundary_ratio':       round(boundary_ratio, 4),
        'boundary_score':       round(boundary_score, 4),
    }


# ---------------------------------------------------------------------------
# ELA core
# ---------------------------------------------------------------------------

def _recompress_and_diff(
    image:   Image.Image,
    quality: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Recompresses to JPEG in memory and returns the absolute difference map.

    ela_gray:   (H, W) float32 — channel-averaged error
    ela_visual: (H, W, 3) uint8 — amplified by ELA_SCALE for visualization
    """
    original = np.array(image.convert('RGB'), dtype=np.float32)

    buf = io.BytesIO()
    image.convert('RGB').save(buf, format='JPEG', quality=quality)
    buf.seek(0)
    resaved = np.array(Image.open(buf).convert('RGB'), dtype=np.float32)

    min_h = min(original.shape[0], resaved.shape[0])
    min_w = min(original.shape[1], resaved.shape[1])
    diff  = np.abs(original[:min_h, :min_w] - resaved[:min_h, :min_w])

    ela_gray   = diff.mean(axis=2)
    ela_visual = np.clip(diff * ELA_SCALE, 0, 255).astype(np.uint8)
    return ela_gray, ela_visual


def _ela_score_from_map(ela_gray: np.ndarray) -> dict:
    """
    Scalar metrics from an ELA map.

    Clipping each component before the weighted sum preserves proportionality
    when std or variance are extreme — prevents either term from saturating the score alone.
    """
    mean_val = float(np.mean(ela_gray))
    std_val  = float(np.std(ela_gray))
    var_val  = float(np.var(ela_gray))
    ent_val  = float(shannon_entropy(ela_gray.astype(np.uint8)))

    term_std  = float(np.clip(std_val / ELA_STD_THRESHOLD, 0.0, 1.0))
    term_var  = float(np.clip(var_val / ELA_VAR_THRESHOLD,  0.0, 1.0))
    ela_score = float(np.clip(0.5 * term_std + 0.5 * term_var, 0.0, 1.0))

    return {
        'mean':      round(mean_val, 4),
        'std':       round(std_val, 4),
        'variance':  round(var_val, 4),
        'entropy':   round(ent_val, 4),
        'ela_score': round(ela_score, 4),
    }


# ---------------------------------------------------------------------------
# Multi-quality ELA
# ---------------------------------------------------------------------------

def _perform_ela_multi_quality(image: Image.Image) -> dict:
    """
    Runs ELA at multiple quality levels to cover the double-JPEG blind spot.

    When the recompression quality matches the image's original Q-factor, the ELA signal
    nearly vanishes — a single-quality pass would miss authentic splicing. Running across
    ELA_QUALITIES and taking max(scores) ensures at least one quality level produces a
    meaningful signal regardless of the original compression history.

    Most informative map: quality with the highest std in the difference map, which
    maximizes contrast between regions of different origin.
    """
    per_quality: dict[int, dict] = {}
    best_q    = ELA_QUALITIES[0]
    best_std  = -1.0
    best_map  = None
    best_gray = None

    for q in ELA_QUALITIES:
        ela_gray, ela_visual = _recompress_and_diff(image, quality=q)
        metrics = _ela_score_from_map(ela_gray)
        per_quality[q] = metrics

        if metrics['std'] > best_std:
            best_std  = metrics['std']
            best_q    = q
            best_map  = ela_visual
            best_gray = ela_gray

    sw          = _ela_sliding_window(best_gray)
    final_score = max(v['ela_score'] for v in per_quality.values())

    return {
        'best_quality':   best_q,
        'per_quality':    per_quality,
        'ela_score':      round(final_score, 4),
        'sliding_window': sw,
        '_best_ela_map':  best_map,
    }


# ---------------------------------------------------------------------------
# ELA sliding window — localized splicing
# ---------------------------------------------------------------------------

def _ela_sliding_window(
    ela_gray:    np.ndarray,
    window_size: int = ELA_WINDOW_SIZE,
    stride:      int = ELA_WINDOW_STRIDE,
) -> dict:
    """
    Detects localized splicing that doesn't shift global variance enough to trigger an alert.

    Anomaly criterion: window_std > median(stds) + SIGMA_FACTOR * MAD.
    MAD is used instead of std-of-stds because it is robust to outliers — which are exactly
    the signal we're trying to isolate.
    """
    h, w = ela_gray.shape
    window_stds: list[float] = []

    for i in range(0, h - window_size + 1, stride):
        for j in range(0, w - window_size + 1, stride):
            window_stds.append(float(np.std(ela_gray[i:i + window_size, j:j + window_size])))

    if len(window_stds) < 4:
        return {
            'n_windows':         len(window_stds),
            'n_anomalous':       0,
            'anomaly_fraction':  0.0,
            'max_window_std':    0.0,
            'median_window_std': 0.0,
            'local_score':       0.0,
        }

    arr       = np.array(window_stds)
    median    = float(np.median(arr))
    mad       = float(np.median(np.abs(arr - median)))
    threshold = median + ELA_WINDOW_SIGMA_FACTOR * mad

    n_anomalous      = int(np.sum(arr > threshold))
    anomaly_fraction = float(n_anomalous / len(arr))
    local_score      = float(np.clip(anomaly_fraction / 0.05, 0.0, 1.0))

    return {
        'n_windows':         len(window_stds),
        'n_anomalous':       n_anomalous,
        'anomaly_fraction':  round(anomaly_fraction, 4),
        'max_window_std':    round(float(np.max(arr)), 4),
        'median_window_std': round(median, 4),
        'local_score':       round(local_score, 4),
    }


# ---------------------------------------------------------------------------
# Region comparison via Wasserstein distance
# ---------------------------------------------------------------------------

def compare_regions(
    image:       Image.Image,
    region_a:    tuple[int, int, int, int],
    region_b:    tuple[int, int, int, int],
    coeff_coord: tuple[int, int] = DEFAULT_COEFF,
) -> dict:
    """
    Compares the DCT compression signature of two image regions.

    For large regions (> EMD_HISTOGRAM_THRESHOLD points), projects coefficients onto
    N_BINS bins and passes the densities to wasserstein_distance — O(bins) vs O(n log n)
    with negligible loss of forensic sensitivity.
    """
    gray       = _load_gray(image)
    h_clean    = (gray.shape[0] // 8) * 8
    w_clean    = (gray.shape[1] // 8) * 8
    blocks_all = view_as_blocks(gray[:h_clean, :w_clean], block_shape=(8, 8))

    def _get_coeffs(region: tuple[int, int, int, int]) -> np.ndarray:
        x, y, w, h = region
        sub     = blocks_all[y // 8:y // 8 + h // 8, x // 8:x // 8 + w // 8]
        dct_res = dctn(sub.astype(np.float64), axes=(2, 3), norm='ortho')
        return dct_res[:, :, coeff_coord[0], coeff_coord[1]].ravel()

    coeffs_a = _get_coeffs(region_a)
    coeffs_b = _get_coeffs(region_b)

    use_histogram = (
        len(coeffs_a) > EMD_HISTOGRAM_THRESHOLD or
        len(coeffs_b) > EMD_HISTOGRAM_THRESHOLD
    )

    if use_histogram:
        bins    = np.linspace(EMD_COEFF_RANGE[0], EMD_COEFF_RANGE[1], EMD_N_BINS + 1)
        centers = (bins[:-1] + bins[1:]) / 2.0
        hist_a, _ = np.histogram(coeffs_a, bins=bins, density=True)
        hist_b, _ = np.histogram(coeffs_b, bins=bins, density=True)
        emd_value = float(stats.wasserstein_distance(
            centers, centers,
            u_weights=hist_a + 1e-9, v_weights=hist_b + 1e-9,
        ))
        method = 'histogram'
    else:
        emd_value = float(stats.wasserstein_distance(coeffs_a, coeffs_b))
        method    = 'exact'

    if emd_value > EMD_CRITICAL_THRESHOLD:
        verdict = 'CRITICAL: high probability of manipulation or distinct origins'
    elif emd_value > EMD_ALERT_THRESHOLD:
        verdict = 'ALERT: divergent compression signatures'
    else:
        verdict = 'CONSISTENT: compatible compression signatures'

    return {
        'emd_value':   round(emd_value, 4),
        'verdict':     verdict,
        'coeff_coord': coeff_coord,
        'method':      method,
        '_coeffs_a':   coeffs_a,
        '_coeffs_b':   coeffs_b,
    }


# ---------------------------------------------------------------------------
# Module score
# ---------------------------------------------------------------------------

def _compute_module_score(
    dct_stats:    dict,
    boundary:     dict,
    ela:          dict,
    jpeg_qfactor: Optional[int],
) -> tuple[float, float]:
    """
    Weighted combination of sub-scores into final score (0=real, 1=synthetic).

    Weights:
      kurtosis_anomaly          0.25 — already attenuated by Q-factor if needed
      ela_score (multi-quality) 0.40 — max across recompression qualities
      ela local_score (sliding) 0.10 — localized splicing signal
      boundary_score            0.25 — atypical block discontinuities

    Confidence degrades below Q-factor 60 — the ensemble should down-weight this
    module when DCT signal integrity is substantially degraded by compression.
    """
    local_score = ela.get('sliding_window', {}).get('local_score', 0.0)

    score = float(np.clip(
        0.25 * dct_stats['kurtosis_anomaly'] +
        0.40 * ela['ela_score'] +
        0.10 * local_score +
        0.25 * boundary['boundary_score'],
        0.0, 1.0,
    ))

    confidence = (
        float(np.clip(jpeg_qfactor / 60.0, 0.3, 1.0))
        if jpeg_qfactor is not None and jpeg_qfactor < 60
        else 1.0
    )

    return round(score, 4), round(confidence, 4)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def analyze_dct(
    image:      Image.Image,
    assessment: Optional[dict] = None,
) -> dict:
    """
    Module entry point. When `assessment` is provided, checks if the module is active,
    inherits ensemble_weight, and uses jpeg_qfactor to attenuate kurtosis_anomaly
    and calibrate confidence.
    """
    module_warnings: list[str] = []
    ensemble_weight = 1.0
    jpeg_qfactor    = None

    if assessment is not None:
        if 'dct' not in assessment.get('active_modules', ['dct']):
            return {
                'module':          'dct',
                'enabled':         False,
                'score':           None,
                'confidence':      None,
                'ensemble_weight': 0.0,
                'features':        {},
                'visualizations':  {},
                'warnings':        ['DCT module disabled by input_assessment.'],
            }
        ensemble_weight = assessment.get('module_weights', {}).get('dct', 1.0)
        jpeg_qfactor    = assessment.get('jpeg_qfactor')

        if assessment.get('is_screenshot'):
            module_warnings.append(
                'Screenshot detected — OS subpixel rendering introduces DCT block artifacts '
                'and atypical ELA patterns unrelated to AI generation.'
            )
        if jpeg_qfactor is not None and jpeg_qfactor < KURTOSIS_QFACTOR_ATTENUATION_THRESHOLD:
            factor = jpeg_qfactor / KURTOSIS_QFACTOR_ATTENUATION_THRESHOLD
            module_warnings.append(
                f'Low Q-factor ({jpeg_qfactor}) — kurtosis_anomaly attenuated '
                f'(factor {factor:.2f}) to avoid false positives from aggressive compression.'
            )

    gray       = _load_gray(image)
    dct_blocks = _extract_dct_blocks(gray)
    dct_stats  = _compute_dct_statistics(dct_blocks, jpeg_qfactor=jpeg_qfactor)
    boundary   = _compute_block_boundary_score(gray)
    ela        = _perform_ela_multi_quality(image)

    score, confidence = _compute_module_score(dct_stats, boundary, ela, jpeg_qfactor)

    ela_map   = ela.pop('_best_ela_map', None)
    ac_sample = dct_blocks[:, :, :, :].reshape(-1, 64)[:, 1:].ravel()
    if len(ac_sample) > 50_000:
        rng       = np.random.default_rng(42)
        ac_sample = rng.choice(ac_sample, size=50_000, replace=False)

    return {
        'module':          'dct',
        'enabled':         True,
        'score':           score,
        'confidence':      confidence,
        'ensemble_weight': ensemble_weight,
        'features': {
            'dct_statistics': dct_stats,
            'block_boundary': boundary,
            'ela':            ela,
            'jpeg_qfactor':   jpeg_qfactor,
        },
        'visualizations': {
            'ela_map':   ela_map,    # (H, W, 3) uint8, most informative quality level
            'ac_coeffs': ac_sample,  # 1-D float sample for histogram visualization
        },
        'warnings': module_warnings,
    }


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def plot_dct_block_sample(image: Image.Image, block_row: int = 10, block_col: int = 10):
    """Plots raw pixels and DCT coefficients for a single 8x8 block."""
    import matplotlib.pyplot as plt

    gray   = _load_gray(image)
    blocks = view_as_blocks(
        gray[:(gray.shape[0] // 8) * 8, :(gray.shape[1] // 8) * 8],
        block_shape=(8, 8),
    )
    dct_b = dctn(blocks.astype(np.float64), axes=(2, 3), norm='ortho')

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].set_title(f'Original Pixels — block [{block_row},{block_col}]')
    axes[0].imshow(blocks[block_row, block_col], cmap='gray')
    fig.colorbar(axes[0].images[0], ax=axes[0])

    im = axes[1].imshow(np.log(np.abs(dct_b[block_row, block_col]) + 1), cmap='magma')
    axes[1].set_title('DCT Coefficients (log scale)')
    fig.colorbar(im, ax=axes[1], label='log(amplitude)')

    plt.tight_layout()
    plt.show()


def plot_ela(image: Image.Image, result: dict):
    """
    Plots the ELA map (most informative quality), original image, and
    per-quality score panel.
    """
    import matplotlib.pyplot as plt

    ela_map = result['visualizations'].get('ela_map')
    if ela_map is None:
        print('ELA map not available.')
        return

    ela_feat = result['features']['ela']
    best_q   = ela_feat['best_quality']
    per_q    = ela_feat['per_quality']

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(image.convert('RGB'))
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    axes[1].imshow(ela_map)
    axes[1].set_title(f'ELA Map — Q{best_q} (most informative)')
    axes[1].axis('off')

    qs     = sorted(per_q.keys())
    scores = [per_q[q]['ela_score'] for q in qs]
    colors = ['#e74c3c' if q == best_q else '#3498db' for q in qs]
    bars   = axes[2].bar([str(q) for q in qs], scores, color=colors)
    axes[2].set_title('ELA Score by Recompression Quality')
    axes[2].set_xlabel('JPEG Quality')
    axes[2].set_ylabel('ELA Score')
    axes[2].set_ylim(0, 1)
    for bar, score in zip(bars, scores):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
            f'{score:.3f}', ha='center', va='bottom', fontsize=10,
        )

    plt.tight_layout()
    plt.show()


def plot_ac_histogram(result: dict):
    """Plots AC coefficient histogram with kurtosis annotation."""
    import matplotlib.pyplot as plt

    ac = result['visualizations'].get('ac_coeffs')
    if ac is None:
        print('AC coefficients not available.')
        return

    feat      = result['features']['dct_statistics']
    attn_note = ' [attenuated by Q-factor]' if feat['kurtosis_attenuated'] else ''

    plt.figure(figsize=(10, 5))
    plt.hist(ac, bins=200, density=True, color='steelblue', alpha=0.8, range=(-80, 80))
    plt.title(
        f"AC Coefficient Distribution  |  "
        f"kurtosis={feat['kurtosis']:.2f}  "
        f"skewness={feat['skewness']:.2f}  "
        f"anomaly={feat['kurtosis_anomaly']:.3f}{attn_note}"
    )
    plt.xlabel('DCT Coefficient Value')
    plt.ylabel('Density')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_region_comparison(cmp_result: dict):
    """Plots comparative coefficient histogram for two regions (output of compare_regions)."""
    import matplotlib.pyplot as plt

    coeffs_a = cmp_result.get('_coeffs_a')
    coeffs_b = cmp_result.get('_coeffs_b')
    if coeffs_a is None or coeffs_b is None:
        print('Run compare_regions() first to generate this plot.')
        return

    plt.figure(figsize=(12, 5))
    plt.title(
        f"Region Comparison — coefficient {cmp_result['coeff_coord']}  |  "
        f"EMD={cmp_result['emd_value']:.4f}  ({cmp_result.get('method', '?')})"
    )
    plt.hist(coeffs_a, bins=80, alpha=0.55, label='Region A (Suspect)',    color='crimson',   density=True, range=(-60, 60))
    plt.hist(coeffs_b, bins=80, alpha=0.55, label='Region B (Reference)',  color='royalblue', density=True, range=(-60, 60))
    plt.legend()
    plt.xlabel('DCT Coefficient Value')
    plt.ylabel('Density')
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
        description='TrueFrame — DCT Block Artifact Analysis Module',
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument('image', help='Path to the image to analyze.')
    parser.add_argument(
        '--region-a', metavar='X,Y,W,H', default=None,
        help='Suspect region for comparison (pixels). E.g.: 100,100,200,200',
    )
    parser.add_argument(
        '--region-b', metavar='X,Y,W,H', default=None,
        help='Reference region for comparison (pixels). E.g.: 500,500,200,200',
    )
    parser.add_argument('--plot', action='store_true', help='Display visualization plots.')
    args = parser.parse_args()

    img    = Image.open(args.image)
    result = analyze_dct(img)

    output = {k: v for k, v in result.items() if k != 'visualizations'}
    print(json.dumps(output, indent=2, default=str))

    cmp_result = None
    if args.region_a and args.region_b:
        ra         = tuple(int(x) for x in args.region_a.split(','))
        rb         = tuple(int(x) for x in args.region_b.split(','))
        cmp_result = compare_regions(img, ra, rb)
        print('\n--- Region Comparison ---')
        print(json.dumps({k: v for k, v in cmp_result.items() if not k.startswith('_')}, indent=2))

    if args.plot:
        plot_ac_histogram(result)
        plot_ela(img, result)
        if cmp_result:
            plot_region_comparison(cmp_result)