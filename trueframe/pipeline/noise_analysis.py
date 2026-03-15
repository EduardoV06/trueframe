# trueframe/pipeline/noise_analysis.py
#
# Noise Residual Analysis Module (PRNU + SRM)
# --------------------------------------------
# Analisa o resíduo de ruído da imagem para detectar ausência ou
# inconsistência dos padrões de ruído característicos de câmeras reais.
#
# Técnicas implementadas:
#   1. PRNU (Photo Response Non-Uniformity) via Wavelet Wiener
#   2. SRM (Spatial Rich Model) via filtro Laplaciano
#   3. Estatísticas do resíduo: variância, kurtosis, skewness
#   4. Mapa de uniformidade espacial do ruído (patch-based)
#   5. Análise espectral do resíduo de ruído (FFT do resíduo PRNU)
#
# ---------------------------------------------------------------------------
# NOTA ARQUITETURAL — FFT neste módulo vs. fft_analysis.py
# ---------------------------------------------------------------------------
# Este módulo contém análise de FFT, mas opera sobre o RESÍDUO DE RUÍDO
# (saída da decomposição wavelet), NÃO sobre a imagem original.
#
# Esses são dois sinais completamente diferentes:
#
#   noise_analysis._analyze_residual_spectrum(prnu_residual):
#       Detecta PERIODICIDADE NO RUÍDO — redes convolucionais introduzem
#       padrões periódicos no resíduo que traem sua origem sintética.
#       Sinal: picos espectrais no resíduo indicam ruído estruturado (CNN).
#
#   fft_analysis.analyze_fft(image):
#       Detecta ARTEFATOS DE FREQUÊNCIA NA IMAGEM ORIGINAL — GANs e
#       modelos de difusão deixam fingerprints no espectro de potência da
#       imagem (desvio no rolloff de altas frequências, grade periódica).
#       Sinal: desvio da curva 1/f natural de fotografias reais.
#
# Os dois módulos são complementares e devem coexistir como módulos separados.
# ---------------------------------------------------------------------------
#
# Output contract (para o Ensemble Layer):
#   {
#     'module':          'noise_srm',
#     'enabled':         bool,
#     'score':           float,   # 0.0 = certamente real, 1.0 = certamente sintético
#     'confidence':      float,   # 0.0 – 1.0
#     'ensemble_weight': float,   # herdado do input_assessment
#     'features':        dict,    # features detalhadas para explainability
#     'visualizations':  dict,    # arrays prontos para plot
#     'warnings':        list[str],
#   }
#
# Dependências: numpy, scipy, pywavelets, opencv-python, Pillow
#
# Changelog:
#   v1: rascunho inicial com prnu() e srm() isolados
#   v2: refatoração em módulo de pipeline com contrato de output uniforme,
#       adição de análise estatística completa, uniformidade espacial,
#       análise espectral do resíduo, CLI standalone,
#       integração com assessment dict do input_assessment.py
#   v3: nota arquitetural explícita separando este FFT do fft_analysis.py;
#       documentação dos limiares de kurtosis com justificativa de câmera;
#       MAD em _compute_spatial_uniformity (mais robusto que CV puro);
#       score espectral com saturação por componente.

from __future__ import annotations

from typing import Optional

import numpy as np
import cv2
import pywt
from PIL import Image
from scipy import fftpack, stats


# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

# Faixa de variância de resíduo PRNU para imagens de câmera real.
# Abaixo de LOW → ruído ausente (sintético). Acima de HIGH → imagem
# muito ruidosa (ISO alto) — confiança do módulo é reduzida.
PRNU_VAR_LOW  = 5.0
PRNU_VAR_HIGH = 300.0

# Variância SRM: acima deste valor indica quebras de correlação local.
# O filtro Laplaciano amplifica descontinuidades; imagens com splicing
# ou regiões de origem diferente geram valores consistentemente altos.
SRM_VAR_THRESHOLD = 2.0

# Patch size para análise de uniformidade espacial do ruído.
UNIFORMITY_PATCH = 64

# Kurtosis do resíduo PRNU:
# Ruído Gaussiano puro → kurtosis de Pearson ≈ 3.
# Abaixo de LOW → resíduo excessivamente uniforme (sintético / suavizado).
# Acima de HIGH → ruído com estrutura excessiva (manipulação ou artefatos de IA).
KURTOSIS_RESIDUAL_LOW  = 1.5
KURTOSIS_RESIDUAL_HIGH = 8.0

# Análise espectral do resíduo: pico acima de mean + ZSCORE * std indica
# periodicidade introduzida por convolução de rede neural.
SPECTRAL_PEAK_ZSCORE   = 4.0
SPECTRAL_PEAK_MIN      = 10   # número mínimo de picos para considerar periódico


# ---------------------------------------------------------------------------
# 1. Carregamento
# ---------------------------------------------------------------------------

def _load_gray_float(image: Image.Image) -> np.ndarray:
    """Converte PIL Image para float32 em escala de cinza [0, 255]."""
    return np.array(image.convert('L'), dtype=np.float32)


# ---------------------------------------------------------------------------
# 2. PRNU — Resíduo Wavelet
# ---------------------------------------------------------------------------

def _extract_prnu_residual(
    gray:    np.ndarray,
    wavelet: str = 'db8',
    level:   int = 2,
) -> np.ndarray:
    """
    Extrai o resíduo PRNU por decomposição Wavelet (método Lukas et al. 2006).

    Decompõe a imagem, zera todos os sub-bandas de detalhe (retendo apenas
    a aproximação cA), reconstrói a versão "limpa" por aproximação de baixa
    frequência e subtrai da original.

    O resíduo contém: ruído de sensor + PRNU + artefatos de processamento.
    Câmeras reais têm PRNU com variância na faixa [PRNU_VAR_LOW, PRNU_VAR_HIGH].
    Imagens sintéticas têm variância muito abaixo desse intervalo.

    Args:
        gray:    Array float32 (H, W).
        wavelet: Família wavelet (db8 = Daubechies 8, padrão Lukas et al.).
        level:   Níveis de decomposição.
    """
    coeffs          = pywt.wavedec2(gray, wavelet, level=level)
    coeffs_filtered = [coeffs[0]] + [(None, None, None)] * level
    img_smooth      = pywt.waverec2(coeffs_filtered, wavelet)

    # waverec2 pode alterar dimensões por padding — alinha com resize
    img_smooth = cv2.resize(img_smooth, (gray.shape[1], gray.shape[0]))
    return gray - img_smooth.astype(np.float32)


def _analyze_prnu(residual: np.ndarray) -> dict:
    """
    Analisa estatisticamente o resíduo PRNU.

    Score de anomalia:
      - Variância muito baixa → ausência de ruído de câmera (sintético)
      - Kurtosis fora da faixa natural → estrutura de ruído atípica

    Returns dict com: variance, std, kurtosis, skewness, var_score,
                      kurt_anomaly, prnu_score.
    """
    flat = residual.ravel()
    var  = float(np.var(flat))
    std  = float(np.std(flat))
    kurt = float(stats.kurtosis(flat, fisher=False))
    skew = float(stats.skew(flat))

    # Score de variância: 1.0 quando var ≤ LOW (ausência de ruído)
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
# 3. SRM — Resíduo Laplaciano
# ---------------------------------------------------------------------------

def _extract_srm_residual(gray: np.ndarray) -> np.ndarray:
    """
    Extrai resíduo SRM via filtro Laplaciano de 2ª ordem.

    O filtro realça descontinuidades de correlação espacial.
    Regiões adulteradas ou de origens diferentes apresentam resíduo
    consistentemente elevado. Truncamento em [-3, 3] segue a convenção
    SRM clássica (Fridrich & Kodovsky, 2012).
    """
    kernel   = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32)
    residual = cv2.filter2D(gray, -1, kernel)
    return np.clip(residual, -3.0, 3.0)


def _analyze_srm(residual: np.ndarray) -> dict:
    """
    Analisa estatisticamente o resíduo SRM.

    Variância elevada indica inconsistências locais (splicing, geração parcial,
    bordas de composição).

    Returns dict com: variance, std, kurtosis, skewness, srm_score.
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
# 4. Uniformidade espacial do ruído (patch-based)
# ---------------------------------------------------------------------------

def _compute_spatial_uniformity(
    residual:   np.ndarray,
    patch_size: int = UNIFORMITY_PATCH,
) -> dict:
    """
    Divide o resíduo em patches e mede a consistência da variância local.

    Câmeras reais apresentam variância de ruído relativamente uniforme em
    toda a imagem (exceto regiões saturadas ou de sombra extrema).
    Imagens com splicing ou composição parcial mostram variância muito
    inconsistente entre regiões.

    Métrica de inconsistência: MAD relativo (MAD / mediana).
    Usa MAD ao invés de CV (std/média) porque é mais robusto a outliers —
    uma única região de splicing não infla o resultado artificialmente.

    Returns dict com: n_patches, mean_patch_var, median_patch_var,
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

    # MAD relativo: MAD / mediana (equivalente ao CV mas robusto)
    mad_relative = float(mad / (median + 1e-9))

    # Score: MAD relativo > 1.0 é muito suspeito; normalizado em [0, 1]
    uniformity_score = float(np.clip(mad_relative / 1.0, 0.0, 1.0))

    return {
        'n_patches':        len(variances),
        'mean_patch_var':   round(float(np.mean(arr)), 4),
        'median_patch_var': round(median, 4),
        'mad_relative':     round(mad_relative, 4),
        'uniformity_score': round(uniformity_score, 4),
    }


# ---------------------------------------------------------------------------
# 5. Análise espectral do resíduo de ruído
# ---------------------------------------------------------------------------

def _analyze_residual_spectrum(residual: np.ndarray) -> dict:
    """
    Analisa o espectro de frequência do RESÍDUO DE RUÍDO PRNU.

    *** NÃO CONFUNDIR com fft_analysis.py ***
    fft_analysis.py analisa o espectro da imagem original para detectar
    fingerprints de GANs/difusão (desvio de rolloff 1/f).
    Esta função analisa o espectro do RESÍDUO para detectar periodicidade
    introduzida por redes convolucionais no padrão de ruído sintético.

    Ruído de câmera real é aproximadamente branco → espectro plano.
    CNNs introduzem periodicidade no resíduo → picos espectrais acima
    do nível de ruído, detectáveis por Z-score.

    Returns dict com: n_spectral_peaks, has_periodic_pattern,
                      peak_zscore, spectrum_score.
    """
    fft_mag = np.abs(fftpack.fftshift(fftpack.fft2(residual.astype(np.float64))))
    cy, cx  = np.array(fft_mag.shape) // 2

    # Remove DC e vizinhança (componente de baixa frequência dominante)
    fft_mag[cy - 5:cy + 5, cx - 5:cx + 5] = 0.0
    log_mag  = np.log1p(fft_mag)

    mean_val = float(np.mean(log_mag))
    std_val  = float(np.std(log_mag))

    n_peaks      = int(np.sum(log_mag > mean_val + SPECTRAL_PEAK_ZSCORE * std_val))
    has_periodic = bool(n_peaks > SPECTRAL_PEAK_MIN)

    max_val     = float(np.max(log_mag))
    peak_zscore = float((max_val - mean_val) / (std_val + 1e-9))

    # Clipping por componente: cada termo limitado a [0, 1] antes da combinação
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
        '_log_spectrum':        log_mag,   # (H, W) float64, prefixo _ = uso interno
    }


# ---------------------------------------------------------------------------
# 6. Score final do módulo
# ---------------------------------------------------------------------------

def _compute_module_score(
    prnu:          dict,
    srm:           dict,
    uniformity:    dict,
    spectrum:      dict,
    is_compressed: bool,
) -> tuple[float, float]:
    """
    Combina os sub-scores em score final (0=real, 1=sintético) e confiança.

    Pesos nominais:
      - prnu_score:        0.35
      - srm_score:         0.25
      - uniformity_score:  0.25
      - spectrum_score:    0.15

    Confiança: reduzida para imagens fortemente comprimidas, pois
    JPEG destrói parte do sinal de ruído que esses métodos dependem.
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
# 7. Ponto de entrada principal
# ---------------------------------------------------------------------------

def analyze_noise(
    image:      Image.Image,
    assessment: Optional[dict] = None,
) -> dict:
    """
    Ponto de entrada do módulo de análise de ruído.

    Se `assessment` (dict de assess_input()) for fornecido:
      - Verifica se o módulo está ativo em assessment['active_modules'].
      - Herda ensemble_weight de assessment['module_weights']['noise_srm'].
      - Usa is_heavily_compressed para calibrar confiança.
      - Emite warnings para screenshot, resampling e chroma 4:2:0.

    Returns dict compatível com o contrato do Ensemble Layer.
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
                'warnings':        ['Módulo noise_srm desativado pelo input_assessment.'],
            }
        ensemble_weight = assessment.get('module_weights', {}).get('noise_srm', 1.0)
        is_compressed   = bool(assessment.get('is_heavily_compressed', False))

        if assessment.get('is_screenshot'):
            module_warnings.append(
                'Screenshot detectado — resíduo PRNU não reflete ruído de câmera real; '
                'sinal de PRNU inválido para este tipo de imagem.'
            )
        if assessment.get('is_resampled'):
            module_warnings.append(
                'Resampling detectado — interpolação bilinear/bicúbica introduz '
                'correlações no resíduo wavelet que podem mascarar o sinal de PRNU.'
            )
        chroma = assessment.get('chroma', {})
        if chroma.get('code') == 2:   # 4:2:0
            module_warnings.append(
                'Chroma subsampling 4:2:0 — downsampling de croma introduz '
                'artefatos de grid no resíduo SRM; score de SRM pode ser inflado.'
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
# Helpers de visualização
# ---------------------------------------------------------------------------

def plot_residuals(image: Image.Image, result: dict):
    """Plota imagem original, resíduo PRNU e resíduo SRM lado a lado."""
    import matplotlib.pyplot as plt

    gray          = _load_gray_float(image)
    prnu_residual = result['visualizations'].get('prnu_residual')
    srm_residual  = result['visualizations'].get('srm_residual')

    prnu_var = result['features']['prnu']['variance']
    srm_var  = result['features']['srm']['variance']

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    data = [
        (gray,          'Imagem Original',                  'gray'),
        (prnu_residual, f'Resíduo PRNU (var={prnu_var:.2f})', 'gray'),
        (srm_residual,  f'Resíduo SRM (var={srm_var:.2f})',   'RdBu_r'),
    ]
    for ax, (arr, title, cmap) in zip(axes, data):
        ax.imshow(arr, cmap=cmap)
        ax.set_title(title)
        ax.axis('off')

    plt.tight_layout()
    plt.show()


def plot_spectrum(result: dict):
    """Plota o espectro logarítmico do resíduo PRNU com indicador de picos."""
    import matplotlib.pyplot as plt

    log_spec = result['visualizations'].get('log_spectrum')
    if log_spec is None:
        print('Espectro não disponível.')
        return

    spec_feat = result['features']['spectrum']
    plt.figure(figsize=(8, 7))
    plt.imshow(log_spec, cmap='inferno')
    plt.colorbar(label='log(1 + |FFT|)')
    plt.title(
        f"Espectro do Resíduo PRNU  |  "
        f"picos={spec_feat['n_spectral_peaks']}  "
        f"periódico={spec_feat['has_periodic_pattern']}  "
        f"zscore={spec_feat['peak_zscore']:.2f}"
    )
    plt.axis('off')
    plt.tight_layout()
    plt.show()


def plot_noise_uniformity(result: dict):
    """Plota histograma das variâncias de patch com indicador de MAD relativo."""
    import matplotlib.pyplot as plt

    prnu_residual = result['visualizations'].get('prnu_residual')
    if prnu_residual is None:
        print('Resíduo PRNU não disponível.')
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
    plt.axvline(median_var, color='orange', linestyle='--', label=f'Mediana={median_var:.2f}')
    plt.title(f'Variância de Ruído por Patch  |  MAD relativo={mad_rel:.4f}')
    plt.xlabel('Variância do Resíduo PRNU')
    plt.ylabel('Contagem de Patches')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# CLI standalone
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description='TrueFrame — Noise Residual Analysis Module (PRNU + SRM)',
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument('image', help='Caminho para a imagem a analisar.')
    parser.add_argument('--plot', action='store_true', help='Exibe plots de visualização.')
    args = parser.parse_args()

    img    = Image.open(args.image)
    result = analyze_noise(img)

    output = {k: v for k, v in result.items() if k != 'visualizations'}
    print(json.dumps(output, indent=2, default=str))

    if args.plot:
        plot_residuals(img, result)
        plot_spectrum(result)
        plot_noise_uniformity(result)