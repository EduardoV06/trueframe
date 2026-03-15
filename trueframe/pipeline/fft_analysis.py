# trueframe/pipeline/fft_analysis.py
#
# Frequency Domain Analysis (FFT)
# ---------------------------------------------------------------------------
# Opera sobre a IMAGEM ORIGINAL — ver nota arquitetural abaixo.
#
# ---------------------------------------------------------------------------
# NOTA ARQUITETURAL — este módulo vs. noise_analysis._analyze_residual_spectrum
# ---------------------------------------------------------------------------
#   noise_analysis._analyze_residual_spectrum(prnu_residual):
#       Opera sobre o RESÍDUO DE RUÍDO wavelet. Detecta periodicidade no
#       ruído introduzida por redes convolucionais (stride artifacts).
#
#   fft_analysis.analyze_fft(image):
#       Opera sobre a IMAGEM ORIGINAL. Detecta fingerprints no espectro de
#       potência — desvio da lei 1/f² de cenas naturais, artefatos de grade
#       de upsampling, anisotropia artificial e supressão de altas frequências.
# ---------------------------------------------------------------------------
#
# Técnicas implementadas:
#   1. Inclinação espectral (slope α via regressão log-log sobre perfil radial)
#   2. Artefatos de grade / checkerboard (picos periódicos, condicionado por formato)
#   3. Anisotropia espectral (CV excluindo eixos cardinais naturalmente dominantes)
#   4. Razão HF / total (fração de energia em alta frequência, normalizada)
#
# Output contract (para o Ensemble Layer):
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
# Dependências: numpy, scipy, Pillow
#
# Changelog:
#   v1: rascunho inicial — 4 funções isoladas, constantes indefinidas,
#       slope calculado sobre grid de coordenadas (incorreto)
#   v2: reconstrução completa — slope via perfil radial + regressão log-log,
#       peak_analysis com constantes definidas e teste de regularidade,
#       anisotropia com dict completo, HF/LF ratio, output contract, CLI
#   v3: RECALIBRAÇÃO completa baseada em dados reais:
#       — Slope: range natural expandido para [-4.0, -1.5]; sinal forense
#         é slope RASO (GAN), não STEEP; Canon -3.4 agora score≈0
#       — Peaks: normalizados por área do espectro (peak_fraction);
#         JPEG 8×8 DCT cria grade regular idêntica a GAN checkerboard →
#         is_regular_grid e term_zscore desativados para imagens JPEG
#       — Anisotropia: bins cardinais (0°, 90°, 180° ± CARDINAL_MARGIN)
#         excluídos do CV; peso reduzido para 0.05 (sinal conteúdo-dependente)
#       — HF: substituído por HF_fraction = HF_energy / total_energy;
#         thresholds recalibrados para escala real (3–8×10⁻⁵); PNG marcado
#         como needs_calibration → peso 0.0 até validação empírica com dataset
#       — FFT computado UMA vez passado a todas sub-funções
#       — jpeg_qfactor auto-detectado quando standalone

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import fftpack
from scipy import stats as scipy_stats
from PIL import Image


# ---------------------------------------------------------------------------
# Constantes calibradas
# ---------------------------------------------------------------------------

# --- Slope (Sinal 1) ---
# PSD de imagens naturais: slope entre -4.0 e -1.5 (Field 1987; Torralba 2003).
# O sinal forense é slope RASO (GANs não reproduzem rolloff de HF):
#   GAN típico:       slope entre -0.5 e -1.5
#   Câmera natural:   slope entre -1.5 e -4.0
#   Over-smoothed:    slope abaixo de -4.5
# Score 0 dentro do range natural, subindo exponencialmente para valores rasos.
SLOPE_NATURAL_MIN   = -4.0   # mais steep que isso → possível over-smoothing
SLOPE_NATURAL_MAX   = -1.5   # mais raso que isso → GAN / síntese
SLOPE_GAN_MAX       = -0.5   # acima → score 1.0 (claramente GAN)

# --- Peaks / checkerboard (Sinal 2) ---
PEAK_ZSCORE_THRESHOLD  = 4.5   # z-score mínimo para pico (elevado para HF natural)
# Fração do espectro que é "pico" — normalizado por área (não contagem absoluta).
# Imagens reais: peak_fraction tipicamente < 0.001.
# GAN com checkerboard: peak_fraction > 0.005.
PEAK_FRACTION_NATURAL  = 0.001
PEAK_FRACTION_SYNTH    = 0.005
PEAK_MIN_COUNT         = 8     # mínimo para avaliar regularidade da grade
# Regularidade angular: picos regularmente espaçados = grade GAN.
# Para JPEG: grade regular é ESPERADA (DCT 8×8) → teste desativado.
GRID_REGULARITY_STD    = 20.0

# --- Anisotropia (Sinal 3) ---
ANGLE_BIN_DEG          = 10
# Margem de exclusão dos eixos cardinais (graus).
# Eixos 0°, 90°, 180° dominam SEMPRE em fotos reais (horizonte, paredes).
# O CV deve medir anisotropia dos bins intermediários, não a dominância natural.
CARDINAL_MARGIN        = 15    # exclui bins dentro de ±15° dos eixos cardinais
# Threshold de CV sobre bins não-cardinais: acima → anisotropia artificial
ANISOTROPY_CV_NATURAL  = 1.5
ANISOTROPY_CV_SYNTH    = 3.0

# --- HF fraction (Sinal 4) ---
# Fração de energia em alta frequência sobre energia total.
# ESTADO DE CALIBRAÇÃO: thresholds derivados de 2 amostras reais.
#   Medições disponíveis:
#     Canon 6D JPEG Q100: hf_fraction ≈ 3.85e-5  (câmera real)
#     Nano Banana 2 PNG:  hf_fraction ≈ 7.55e-5  (sintético GAN-like)
#   Limitações:
#     — Sem referência PNG de câmera real → JPEG_PNG não comparáveis diretamente
#     — HF signal detecta especificamente DIFUSÃO (over-smoothing por denoising),
#       não GANs (que podem ter HF elevado por checkerboard). Nano Banana
#       tem HF > Canon JPEG por ser PNG lossless, não por ser câmera real.
#     — Requer dataset com 50+ imagens por classe para calibração definitiva.
#   Impacto: peso reduzido para 0.10 até recalibração com dataset real.
HF_RADIUS_FRACTION     = 0.85
DC_EXCLUSION_FRACTION  = 0.02

# JPEG: Canon mediu 3.85e-5. Difusão JPEG esperada < 2e-5 (denoising + quantização).
HF_FRACTION_CAMERA_JPG = 5e-5    # câmera JPEG (estimado da medição)
HF_FRACTION_SYNTH_JPG  = 2e-5    # difusão JPEG (estimado, não medido)

# PNG: AI GAN mediu 7.55e-5. Câmera PNG esperada 5–20× maior pelo ruído de sensor.
# Difusão PNG esperada < 3e-5 (Corvi 2023).
HF_FRACTION_CAMERA_PNG = 5e-4    # câmera PNG (estimado, NÃO MEDIDO — precisa calibração)
HF_FRACTION_SYNTH_PNG  = 3e-5    # difusão PNG (baseado em Corvi 2023)
HF_NEEDS_CALIBRATION   = True    # flag: thresholds PNG não validados empiricamente

# --- Confiança ---
# JPEG quantização corrompre sinais 1 e 4 substancialmente
QFACTOR_CONFIDENCE_THRESHOLD = 70


# ---------------------------------------------------------------------------
# Utilitários
# ---------------------------------------------------------------------------

def _load_gray_float(image: Image.Image) -> np.ndarray:
    """Converte PIL Image para float32 em escala de cinza [0, 255]."""
    return np.array(image.convert('L'), dtype=np.float32)


def _is_jpeg(image: Image.Image) -> bool:
    """Retorna True se a imagem é JPEG (com quantização DCT)."""
    fmt = getattr(image, 'format', None) or ''
    return fmt.upper() in ('JPEG', 'JPG')


def _estimate_jpeg_qfactor(image: Image.Image) -> Optional[int]:
    """
    Estima Q-factor JPEG diretamente da tabela DQT da imagem.
    Retorna None se a imagem não for JPEG ou não tiver tabela DQT.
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
    Computa o espectro de potência 2D centralizado (PSD = |F|²).

    Retorna:
        psd:     (H, W) float64 — espectro de potência centralizado
        log_vis: (H, W) float64 — 20·log(|F|+1) dB para visualização
        cy, cx:  coordenadas do centro (frequência zero)
    """
    f      = fftpack.fft2(gray.astype(np.float64))
    fshift = fftpack.fftshift(f)
    psd    = np.abs(fshift) ** 2
    log_vis = 20.0 * np.log(np.abs(fshift) + 1.0)
    h, w   = gray.shape
    return psd, log_vis, h // 2, w // 2


def _radial_profile(psd: np.ndarray, cy: int, cx: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Perfil radial médio da PSD via bincount — O(N), sem loop Python.

    Returns:
        radii:   array de raios inteiros [0, 1, …, r_max]
        profile: energia média para cada raio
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
# Sinal 1 — Inclinação espectral
# ---------------------------------------------------------------------------

def _spectral_slope(psd: np.ndarray, cy: int, cx: int) -> dict:
    """
    Ajusta α da lei de potência PSD(r) ∝ r^α via regressão linear log-log.

    Range natural calibrado: [-4.0, -1.5].
    O sinal forense é slope RASO (GANs não reproduzem rolloff de HF).
    Score 0 dentro do range natural; sobe para slope > -1.5 (GAN-like).
    Over-smoothing (slope < -4.5) recebe score moderado — sinal mais fraco.

    Exclui DC (r=0) e bordas (r > 95% r_max) onde janelamento distorce.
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

    # Score: 0 dentro do range natural; sobe para slope raso (GAN)
    if SLOPE_NATURAL_MIN <= slope <= SLOPE_NATURAL_MAX:
        slope_score = 0.0
    elif slope > SLOPE_NATURAL_MAX:
        # Muito raso: GAN artifact — score sobe linearmente até 1.0 em GAN_MAX
        slope_score = float(np.clip(
            (slope - SLOPE_NATURAL_MAX) / (SLOPE_GAN_MAX - SLOPE_NATURAL_MAX),
            0.0, 1.0,
        ))
    else:
        # Muito steep: over-smoothing (difusão agressiva) — sinal mais fraco
        slope_score = float(np.clip(
            (SLOPE_NATURAL_MIN - slope) / abs(SLOPE_NATURAL_MIN),
            0.0, 0.5,   # cap em 0.5 — evidência mais fraca
        ))

    return {
        'slope':           round(slope, 4),
        'intercept':       round(intercept, 4),
        'r_squared':       round(r_sq, 4),
        'slope_deviation': round(slope - SLOPE_NATURAL_MAX, 4),  # positivo = raso = GAN
        'natural_range':   [SLOPE_NATURAL_MIN, SLOPE_NATURAL_MAX],
        'slope_score':     round(slope_score, 4),
        '_radii':          radii,
        '_profile':        profile,
    }


# ---------------------------------------------------------------------------
# Sinal 2 — Artefatos de grade / checkerboard
# ---------------------------------------------------------------------------

def _peak_analysis(psd: np.ndarray, cy: int, cx: int, is_jpeg: bool) -> dict:
    """
    Detecta picos periódicos característicos de artefatos de grade GAN.

    Problema de calibração v2:
      JPEG 8×8 DCT cria picos EXATAMENTE nas frequências múltiplas de 1/8 da
      imagem, formando uma grade perfeitamente regular (std ≈ 0.03°). O teste
      de grade regular foi projetado para detectar GAN stride artifacts — mas
      JPEG os produz com ainda mais regularidade, gerando falsos positivos.

    Correções v3:
      — Normaliza n_peaks pela área do espectro (peak_fraction) em vez de
        contagem absoluta, que cresce linearmente com a resolução da imagem.
      — Para imagens JPEG: is_regular_grid desativado (grade regular é ESPERADA
        pelo codec, não é evidência de síntese).

    Returns dict com: n_peaks, peak_fraction, has_periodic_pattern,
                      peak_zscore, grid_regularity_std, is_regular_grid,
                      checkerboard_score.
    """
    # Opera sobre log(|F|+1) = log(sqrt(PSD)+1) para estabilidade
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

    # Teste de regularidade: apenas para imagens não-JPEG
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

    # Score — clipping por componente
    term_frac   = float(np.clip(
        (peak_fraction - PEAK_FRACTION_NATURAL) /
        (PEAK_FRACTION_SYNTH - PEAK_FRACTION_NATURAL),
        0.0, 1.0,
    ))
    # Para JPEG: term_zscore zerado — o codec DCT 8×8 produz picos muito nítidos
    # que elevam artificialmente o peak_zscore (Canon: 7.25) mesmo sem artefatos
    # de grade sintéticos. O sinal discriminante para JPEG é exclusivamente
    # peak_fraction (contagem normalizada), não a intensidade do pico mais alto.
    term_zscore = 0.0 if is_jpeg else float(np.clip(
        (peak_zscore - PEAK_ZSCORE_THRESHOLD) / PEAK_ZSCORE_THRESHOLD,
        0.0, 1.0,
    ))
    term_grid   = (1.0 if is_regular_grid else 0.0) if not is_jpeg else 0.0

    # Redistribui peso do term_zscore para term_frac quando JPEG
    if is_jpeg:
        checkerboard_score = float(np.clip(
            0.75 * term_frac + 0.25 * term_grid,   # term_grid=0 para JPEG → só term_frac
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
# Sinal 3 — Anisotropia espectral
# ---------------------------------------------------------------------------

def _spectral_anisotropy(psd: np.ndarray, cy: int, cx: int) -> dict:
    """
    Mede anisotropia direcional artificial excluindo eixos cardinais.

    Problema de calibração v2:
      Os bins de 0°, 90° e 180° são sempre dominantes em qualquer foto real
      por causa de linhas horizontais e verticais naturais (horizonte, paredes,
      janelas). O CV era medindo essa dominância natural, não anisotropia
      artificial de filtros convolucionais.

    Correção v3:
      Exclui bins dentro de ±CARDINAL_MARGIN° dos eixos cardinais do cálculo
      do CV. O CV resultante mede a variação entre direções DIAGONAIS e
      OBLÍQUAS — onde filtros convolucionais com orientação fixa deixam marcas.

    Câmera real: CV sobre bins não-cardinais ≈ 0.3 – 1.0 (suave)
    IA com filtros orientados: CV > ANISOTROPY_CV_SYNTH (>3.0)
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

    # Identifica bins cardinais a excluir do CV
    cardinals = [0.0, 90.0, 180.0]
    non_cardinal_mask = np.ones(len(bin_centers), dtype=bool)
    for c in cardinals:
        non_cardinal_mask &= (np.abs(bin_centers - c) > CARDINAL_MARGIN)

    vpa     = np.array(variance_per_bin)
    vpa_nc  = vpa[non_cardinal_mask]   # bins não-cardinais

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
# Sinal 4 — Fração de energia em alta frequência (HF fraction)
# ---------------------------------------------------------------------------

def _hf_fraction(
    psd:      np.ndarray,
    cy:       int,
    cx:       int,
    is_jpeg:  bool,
) -> dict:
    """
    Calcula a fração de energia espectral na banda de alta frequência.

    Substitui a razão HF/LF com thresholds absolutos da v2 — que ficava
    orders of magnitude abaixo dos thresholds porque a PSD bruta tem
    magnitudes enormes para imagens de alta resolução.

    HF_fraction = soma(PSD[r > 85% r_max]) / soma(PSD[r > 2% r_max])
    (exclui DC e banda muito baixa do denominador)

    JPEG vs PNG:
      JPEG remove energia de HF pela quantização DCT — Canon JPG terá
      HF_fraction sistematicamente menor que um PNG lossless da mesma cena.
      Thresholds separados por formato evitam penalizar JPEG por isso.
      A confiança deste sinal é reduzida para JPEG independentemente do Q.

    Câmera real (PNG):  HF_fraction ≈ 0.001–0.010  → score ≈ 0
    Difusão (PNG):      HF_fraction < 0.0008        → score sobe
    """
    radii, profile = _radial_profile(psd, cy, cx)
    r_max = float(len(radii) - 1)

    total_mask = radii >= r_max * DC_EXCLUSION_FRACTION
    hf_mask    = radii >= r_max * HF_RADIUS_FRACTION

    total_energy = float(np.sum(profile[total_mask])) + 1e-9
    hf_energy    = float(np.sum(profile[hf_mask]))
    hf_frac      = float(hf_energy / total_energy)

    # Thresholds dependem do formato (JPEG vs lossless)
    cam_min  = HF_FRACTION_CAMERA_JPG if is_jpeg else HF_FRACTION_CAMERA_PNG
    synth_max = HF_FRACTION_SYNTH_JPG  if is_jpeg else HF_FRACTION_SYNTH_PNG

    # Score: fração baixa demais → over-smoothed → difusão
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
# Score final do módulo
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
    Combina os quatro sub-scores.

    Pesos v4 (ajustados por estado de calibração):
      slope_score:         0.45 — sinal mais robusto e calibrado
      checkerboard_score:  0.40 — grade periódica, discrimina GAN vs real
      anisotropy_score:    0.05 — reduzido: muito sensível a conteúdo da cena
      hf_score:            0.10 — reduzido: thresholds PNG não validados ainda;
                                  detecta difusão especificamente, não GANs

    Quando HF está marcado como needs_calibration (PNG), seu peso é zerado
    e redistribuído para slope e checkerboard para não contaminar o score.

    Confiança:
      JPEG < 70:  slope corrompido pela quantização → 0.3–0.7
      JPEG >= 70: slope levemente afetado → 0.8
      PNG:        confiança total
    """
    slope_score = slope.get('slope_score') or 0.0
    hf_uncalibrated = hf.get('needs_calibration', False)

    # Se HF não calibrado (PNG sem referência de câmera), zera peso e redistribui
    w_slope  = 0.50 if hf_uncalibrated else 0.45
    w_checks = 0.45 if hf_uncalibrated else 0.40
    w_anis   = 0.05
    w_hf     = 0.00 if hf_uncalibrated else 0.10

    if slope.get('slope') is None:
        # Slope indisponível (imagem pequena): redistribui tudo para checkerboard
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
            # JPEG de qualidade OK: slope levemente afetado, HF afetado
            confidence = 0.8
    else:
        confidence = 1.0

    return round(score, 4), round(confidence, 4)


# ---------------------------------------------------------------------------
# Ponto de entrada principal
# ---------------------------------------------------------------------------

def analyze_fft(
    image:      Image.Image,
    assessment: Optional[dict] = None,
) -> dict:
    """
    Ponto de entrada do módulo FFT.

    Computa a PSD UMA vez e passa o array a todas as sub-funções —
    evita recomputar FFT 4 vezes como na v2.

    Se `assessment` for fornecido: verifica ativação, herda ensemble_weight
    e jpeg_qfactor. Quando standalone: auto-detecta jpeg_qfactor da imagem.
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
                'warnings': ['Módulo FFT desativado pelo input_assessment.'],
            }
        ensemble_weight = assessment.get('module_weights', {}).get('fft', 1.0)
        jpeg_qfactor    = assessment.get('jpeg_qfactor')
    else:
        # Standalone: detecta Q-factor diretamente da imagem
        jpeg_qfactor = _estimate_jpeg_qfactor(image)

    if not is_jpeg:
        module_warnings.append(
            'HF_fraction (PNG): thresholds estimados de amostra limitada — '
            'peso zerado até calibração com dataset real (50+ câmeras e 50+ AI).'
        )
    if is_jpeg:
        module_warnings.append(
            'Imagem JPEG — term_zscore de checkerboard suprimido (DCT 8×8 '
            'eleva peak_zscore artificialmente). Slope e HF levemente afetados. '
            'Confiança reduzida para 0.8.'
        )
    if jpeg_qfactor is not None and jpeg_qfactor < QFACTOR_CONFIDENCE_THRESHOLD:
        module_warnings.append(
            f'Q-factor baixo ({jpeg_qfactor}) — sinais de slope e HF corrompidos '
            'pela quantização DCT. Confiança reduzida substancialmente.'
        )
    if assessment is not None and assessment.get('is_screenshot'):
        module_warnings.append(
            'Screenshot detectado — picos ortogonais de UI não relacionados a síntese.'
        )
    if assessment is not None and assessment.get('is_resampled'):
        module_warnings.append(
            'Resampling detectado — interpolação pode elevar peak_fraction falsamente.'
        )

    # Compute PSD uma única vez
    gray          = _load_gray_float(image)
    psd, log_vis, cy, cx = _compute_psd(gray)

    # Sub-análises (todas recebem psd já computado)
    slope      = _spectral_slope(psd, cy, cx)
    peaks      = _peak_analysis(psd, cy, cx, is_jpeg=is_jpeg)
    anisotropy = _spectral_anisotropy(psd, cy, cx)
    hf         = _hf_fraction(psd, cy, cx, is_jpeg=is_jpeg)

    score, confidence = _compute_module_score(
        slope, peaks, anisotropy, hf, jpeg_qfactor, is_jpeg
    )

    # Separa arrays internos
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
            'log_spectrum':   log_vis,        # (H, W) float64 dB
            'radial_profile': (radii, profile), # (r[], PSD(r)[]) para plot slope
        },
        'warnings': module_warnings,
    }


# ---------------------------------------------------------------------------
# Helpers de visualização
# ---------------------------------------------------------------------------

def plot_spectrum(result: dict):
    """Espectro logarítmico em heatmap."""
    import matplotlib.pyplot as plt

    log_spec   = result['visualizations'].get('log_spectrum')
    peaks_feat = result['features']['peaks']
    if log_spec is None:
        return

    plt.figure(figsize=(8, 7))
    plt.imshow(log_spec, cmap='inferno')
    plt.colorbar(label='20·log(|F|+1) dB')
    plt.title(
        f"Espectro FFT  |  peak_frac={peaks_feat['peak_fraction']:.5f}  "
        f"grade_regular={peaks_feat['is_regular_grid']}  "
        f"score={result['score']}"
    )
    plt.axis('off')
    plt.tight_layout()
    plt.show()


def plot_radial_profile(result: dict):
    """Perfil radial da PSD em log-log com reta ajustada e range natural."""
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
    plt.loglog(radii[mask], profile[mask], color='steelblue', alpha=0.7, label='PSD radial')

    if alpha is not None:
        intercept = slope_feat['intercept']
        fit_line  = np.exp(intercept) * (radii[mask].astype(float) ** alpha)
        plt.loglog(radii[mask], fit_line, 'r--',
                   label=f'Ajuste: α={alpha:.2f}  R²={r_sq:.3f}')

    # Banda natural de referência
    r_ref = radii[mask]
    y_nat_min = np.exp(np.log(profile[mask[0] if mask.any() else 0] + 1e-9)) * (r_ref ** SLOPE_NATURAL_MIN)
    y_nat_max = np.exp(np.log(profile[mask[0] if mask.any() else 0] + 1e-9)) * (r_ref ** SLOPE_NATURAL_MAX)

    plt.title('Perfil Radial da PSD  |  range natural sombreado [-4.0, -1.5]')
    plt.xlabel('Frequência radial')
    plt.ylabel('Potência espectral média')
    plt.legend()
    plt.grid(alpha=0.3, which='both')
    plt.tight_layout()
    plt.show()


def plot_anisotropy(result: dict):
    """Variância espectral por bin angular — gráfico polar."""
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
    ax.set_title(f'Anisotropia (bins não-cardinais)  |  CV={cv:.3f}  score={score}', pad=15)
    plt.tight_layout()
    plt.show()


def plot_hf_fraction(result: dict):
    """Perfil radial normalizado com bandas HF/total marcadas."""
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
    plt.semilogy(r_norm, p_norm, color='steelblue', label='PSD normalizada')
    plt.axvspan(HF_RADIUS_FRACTION, 1.0, alpha=0.18, color='red', label='Banda HF')
    plt.axvspan(DC_EXCLUSION_FRACTION, HF_RADIUS_FRACTION,
                alpha=0.08, color='green', label='Banda total (ex-DC)')
    plt.title(
        f"HF fraction = {hf_feat['hf_fraction']:.6f}  |  "
        f"score={hf_feat['hf_score']}  "
        f"(JPEG adj={hf_feat['format_adjusted']})"
    )
    plt.xlabel('Frequência radial normalizada')
    plt.ylabel('Potência (log)')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# CLI standalone
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import argparse, json

    parser = argparse.ArgumentParser(
        description='TrueFrame — FFT Frequency Domain Analysis',
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument('image', help='Caminho para a imagem a analisar.')
    parser.add_argument('--plot', action='store_true', help='Exibe plots de visualização.')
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