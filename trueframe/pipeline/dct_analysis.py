# trueframe/pipeline/dct_analysis.py
#
# DCT Block Artifact Analysis Module
# ------------------------------------
# Analisa artefatos de compressão JPEG via DCT em blocos 8×8.
# Detecta inconsistências de assinatura de compressão (double-JPEG, splicing)
# e padrões estatísticos atípicos de coeficientes AC que distinguem imagens
# sintéticas de fotográficas.
#
# Técnicas implementadas:
#   1. Estatísticas globais dos coeficientes DCT (média, std, kurtosis, skewness)
#   2. Análise de descontinuidade de blocos (block boundary artifacts)
#   3. ELA multi-qualidade — elimina o blind spot do double-JPEG em Q fixo
#   4. ELA sliding window — detecta splicing localizado invisível à variância global
#   5. Análise comparativa de regiões via Wasserstein histogramizado (O(bins), não O(n))
#
# Output contract (para o Ensemble Layer):
#   {
#     'module':          'dct',
#     'enabled':         bool,
#     'score':           float,   # 0.0 = certamente real, 1.0 = certamente sintético
#     'confidence':      float,   # 0.0 – 1.0 (confiança interna do módulo)
#     'ensemble_weight': float,   # herdado do input_assessment
#     'features':        dict,    # features detalhadas para explainability
#     'visualizations':  dict,    # arrays prontos para plot
#     'warnings':        list[str],
#   }
#
# Dependências: numpy, scipy, scikit-image, opencv-python, Pillow
#
# Changelog:
#   v1: rascunho inicial (funções exploratórias isoladas)
#   v2: refatoração em módulo de pipeline com contrato de output uniforme,
#       adição de kurtosis/skewness (TODO anterior), CLI standalone,
#       integração com assessment dict do input_assessment.py
#   v3: ELA multi-qualidade (fix double-JPEG blind spot);
#       atenuação da kurtosis_anomaly por Q-factor baixo (fix falso positivo em
#       imagens WhatsApp/Instagram comprimidas agressivamente);
#       clipping por componente antes da soma ponderada do ela_score;
#       EMD histogramizado para regiões grandes (O(bins) vs O(n·log n));
#       ELA sliding window para detecção de splicing localizado.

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


# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

# Coeficiente AC padrão para análise comparativa (frequência baixa, sensível a splicing)
DEFAULT_COEFF = (0, 1)

# Limiares de distância de Wasserstein
EMD_ALERT_THRESHOLD    = 2.0
EMD_CRITICAL_THRESHOLD = 5.0

# ELA multi-qualidade
# Três qualidades cobrindo espectros distintos de compressão.
# Com qualidade única, se a imagem foi salva nessa mesma qualidade o mapa ELA
# fica quase preto (double-JPEG blind spot). Rodando em múltiplas qualidades,
# pelo menos dois valores divergem do Q original — forçando o erro a aparecer.
ELA_QUALITIES = (75, 85, 92)
ELA_SCALE     = 15   # fator de amplificação visual

# Kurtosis de referência para coeficientes DCT de imagens naturais.
# Distribuição laplaciana/super-gaussiana → kurtosis de Pearson > 3.
# Imagens sintéticas tendem a kurtosis mais baixa nos AC.
NATURAL_KURTOSIS_MIN = 3.0

# Abaixo deste Q-factor, JPEG achata artificialmente a distribuição dos AC,
# tornando a kurtosis indistinguível de imagens sintéticas.
# O score de anomalia é multiplicado por (qfactor / threshold) para evitar
# falsos positivos em fotos de WhatsApp/Instagram.
KURTOSIS_QFACTOR_ATTENUATION_THRESHOLD = 75

# Thresholds de ELA — cada componente é clipado individualmente antes da soma
# para preservar proporções mesmo com valores extremos.
ELA_STD_THRESHOLD = 4.0
ELA_VAR_THRESHOLD = 64.0   # = ELA_STD_THRESHOLD^2

# Sliding window ELA: janela é "anômala" se std > mediana + SIGMA_FACTOR * MAD
ELA_WINDOW_SIZE         = 64
ELA_WINDOW_STRIDE       = 32
ELA_WINDOW_SIGMA_FACTOR = 3.0

# EMD histogramizado: acima deste n, usa histograma ao invés de pontos exatos
EMD_HISTOGRAM_THRESHOLD = 8_000
EMD_N_BINS              = 256
EMD_COEFF_RANGE         = (-128.0, 128.0)


# ---------------------------------------------------------------------------
# 1. Extração de blocos DCT 8×8
# ---------------------------------------------------------------------------

def _load_gray(image: Image.Image) -> np.ndarray:
    """Converte PIL Image para array float32 em escala de cinza."""
    return np.array(image.convert('L'), dtype=np.float32)


def _extract_dct_blocks(gray: np.ndarray) -> np.ndarray:
    """
    Divide a imagem em blocos 8×8 e aplica DCT-2D a cada bloco.

    Returns:
        dct_blocks: array (n_rows, n_cols, 8, 8) com os coeficientes DCT.
    """
    h = (gray.shape[0] // 8) * 8
    w = (gray.shape[1] // 8) * 8
    blocks = view_as_blocks(gray[:h, :w], block_shape=(8, 8))
    return dctn(blocks.astype(np.float64), axes=(2, 3), norm='ortho')


# ---------------------------------------------------------------------------
# 2. Estatísticas globais dos coeficientes DCT
# ---------------------------------------------------------------------------

def _compute_dct_statistics(
    dct_blocks:   np.ndarray,
    jpeg_qfactor: Optional[int] = None,
) -> dict:
    """
    Extrai estatísticas globais dos coeficientes AC (excluindo DC [0,0]).

    Atenuação por Q-factor:
        Abaixo de KURTOSIS_QFACTOR_ATTENUATION_THRESHOLD, a compressão JPEG
        achata a distribuição dos AC artificialmente. O score de anomalia é
        multiplicado por (qfactor / threshold) para evitar falsos positivos
        em fotos vindas de WhatsApp, Instagram ou afins.

    Args:
        dct_blocks:   Array (n_rows, n_cols, 8, 8) de coeficientes DCT.
        jpeg_qfactor: Q-factor estimado da imagem (None se desconhecido).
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
# 3. Análise de descontinuidade de blocos (block boundary artifacts)
# ---------------------------------------------------------------------------

import numpy as np

def _compute_block_boundary_score(gray: np.ndarray) -> dict:
    """
    Mede a descontinuidade média nas fronteiras dos blocos 8×8.

    JPEG natural introduz artefatos de bloco suaves e consistentes.
    Imagens de IA frequentemente apresentam descontinuidades abruptas
    (geração não-JPEG forçada a JPEG) ou ausentes (PNG lossless → JPEG).

    Returns dict com: mean_h_jump, mean_v_jump, boundary_ratio, boundary_score.
    """
    h = (gray.shape[0] // 8) * 8
    w = (gray.shape[1] // 8) * 8
    g = gray[:h, :w].astype(np.float32)

    # FIX: Slice [:-1] directly on the first operand before subtraction
    # to drop the final image edge that has no adjacent block below/right of it.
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
# 4. ELA — núcleo de recompressão (por qualidade)
# ---------------------------------------------------------------------------

def _recompress_and_diff(
    image:   Image.Image,
    quality: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Recomprime a imagem em JPEG com a qualidade dada (tudo em memória)
    e retorna (ela_gray, ela_visual).

    Returns:
        ela_gray:   (H, W) float32 — diferença absoluta média RGB
        ela_visual: (H, W, 3) uint8 — mapa amplificado para visualização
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
    Extrai métricas escalares de um mapa ELA.

    Cada componente é clipado individualmente antes da soma ponderada —
    preserva proporções mesmo quando std ou var são extremos,
    evitando que um único termo domine o resultado.
    """
    mean_val = float(np.mean(ela_gray))
    std_val  = float(np.std(ela_gray))
    var_val  = float(np.var(ela_gray))
    ent_val  = float(shannon_entropy(ela_gray.astype(np.uint8)))

    # Clipping por componente antes da soma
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
# 5. ELA multi-qualidade
# ---------------------------------------------------------------------------

def _perform_ela_multi_quality(image: Image.Image) -> dict:
    """
    Executa ELA em ELA_QUALITIES e seleciona o mapa mais informativo.

    Seleção: qualidade com maior std no mapa de diferenças — isso indica
    maior contraste entre regiões de origens distintas, tornando a análise
    mais sensível independente do Q-factor original da imagem.

    Score final: máximo dos scores individuais. Usar o máximo (não a média)
    evita que qualidades "cegas" (próximas ao Q original) puxem o score para
    baixo e mascarem splicing real.

    Returns dict com: best_quality, per_quality, ela_score, sliding_window,
                      _best_ela_map (array para visualização, prefixo _ interno).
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
# 6. ELA sliding window — splicing localizado
# ---------------------------------------------------------------------------

def _ela_sliding_window(
    ela_gray:    np.ndarray,
    window_size: int = ELA_WINDOW_SIZE,
    stride:      int = ELA_WINDOW_STRIDE,
) -> dict:
    """
    Varre o mapa ELA com janelas sobrepostas e detecta anomalias localizadas.

    Motivação: o splicing de um objeto pequeno em uma imagem grande pode não
    mover a variância global o suficiente para disparar um alerta. Mas a
    janela centrada sobre a região colada terá std muito acima das demais.

    Critério de anomalia: std_janela > mediana(stds) + SIGMA_FACTOR * MAD.
    Usa MAD (Median Absolute Deviation) em vez de std das stds porque é
    robusto a outliers — exatamente o que estamos tentando detectar.

    Returns dict com: n_windows, n_anomalous, anomaly_fraction,
                      max_window_std, median_window_std, local_score.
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
# 7. Análise comparativa de regiões (Wasserstein histogramizado)
# ---------------------------------------------------------------------------

def compare_regions(
    image:       Image.Image,
    region_a:    tuple[int, int, int, int],
    region_b:    tuple[int, int, int, int],
    coeff_coord: tuple[int, int] = DEFAULT_COEFF,
) -> dict:
    """
    Compara a assinatura de compressão DCT de duas regiões via Wasserstein (EMD).

    Para regiões grandes (> EMD_HISTOGRAM_THRESHOLD pontos), usa EMD histogramizado:
    projeta os coeficientes em N_BINS bins e passa as densidades para
    wasserstein_distance. Isso torna o cálculo O(bins) ao invés de O(n·log n),
    sem perda prática de sensibilidade para fins de detecção forense.

    Args:
        image:       PIL Image.
        region_a:    (x, y, w, h) em pixels — área suspeita.
        region_b:    (x, y, w, h) em pixels — área de referência.
        coeff_coord: Índice (row, col) do coeficiente DCT a comparar.

    Returns dict com: emd_value, verdict, coeff_coord, method,
                      _coeffs_a, _coeffs_b (prefixo _ = uso interno para plot).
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
        verdict = 'CRITICAL: Alta probabilidade de manipulação ou origens distintas'
    elif emd_value > EMD_ALERT_THRESHOLD:
        verdict = 'ALERT: Assinaturas de compressão divergentes'
    else:
        verdict = 'CONSISTENT: Assinaturas de compressão compatíveis'

    return {
        'emd_value':   round(emd_value, 4),
        'verdict':     verdict,
        'coeff_coord': coeff_coord,
        'method':      method,
        '_coeffs_a':   coeffs_a,
        '_coeffs_b':   coeffs_b,
    }


# ---------------------------------------------------------------------------
# 8. Score final do módulo
# ---------------------------------------------------------------------------

def _compute_module_score(
    dct_stats:    dict,
    boundary:     dict,
    ela:          dict,
    jpeg_qfactor: Optional[int],
) -> tuple[float, float]:
    """
    Combina os sub-scores em score final (0=real, 1=sintético) e confiança.

    Pesos:
      - kurtosis_anomaly:           0.25 — atenuado por Q-factor baixo
      - ela_score (multi-quality):  0.40 — score máximo entre qualidades
      - ela local_score (sliding):  0.10 — sinal de splicing localizado
      - boundary_score:             0.25 — artefatos de bloco atípicos

    Confiança: degradada quando Q-factor < 60, sinalizando ao Ensemble
    que o sinal DCT está parcialmente destruído pela compressão.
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
# 9. Ponto de entrada principal
# ---------------------------------------------------------------------------

def analyze_dct(
    image:      Image.Image,
    assessment: Optional[dict] = None,
) -> dict:
    """
    Ponto de entrada do módulo DCT.

    Se `assessment` (dict de assess_input()) for fornecido:
      - Verifica se o módulo está ativo em assessment['active_modules'].
      - Herda ensemble_weight de assessment['module_weights']['dct'].
      - Usa jpeg_qfactor para atenuar kurtosis_anomaly e calibrar confiança.
      - Emite warnings específicos para screenshots e Q-factor baixo.

    Returns dict compatível com o contrato do Ensemble Layer.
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
                'warnings':        ['Módulo DCT desativado pelo input_assessment.'],
            }
        ensemble_weight = assessment.get('module_weights', {}).get('dct', 1.0)
        jpeg_qfactor    = assessment.get('jpeg_qfactor')

        if assessment.get('is_screenshot'):
            module_warnings.append(
                'Screenshot detectado — subpixel rendering do OS introduz artefatos '
                'de bloco DCT e padrões de ELA atípicos não relacionados a geração por IA.'
            )
        if jpeg_qfactor is not None and jpeg_qfactor < KURTOSIS_QFACTOR_ATTENUATION_THRESHOLD:
            factor = jpeg_qfactor / KURTOSIS_QFACTOR_ATTENUATION_THRESHOLD
            module_warnings.append(
                f'Q-factor baixo ({jpeg_qfactor}) — kurtosis_anomaly atenuada '
                f'(fator {factor:.2f}) para evitar falso positivo por compressão agressiva.'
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
            'ela_map':   ela_map,     # (H, W, 3) uint8, qualidade mais informativa
            'ac_coeffs': ac_sample,   # 1-D float, amostra para histograma
        },
        'warnings': module_warnings,
    }


# ---------------------------------------------------------------------------
# Helpers de visualização
# ---------------------------------------------------------------------------

def plot_dct_block_sample(image: Image.Image, block_row: int = 10, block_col: int = 10):
    """Plota pixels originais e coeficientes DCT de um bloco 8×8."""
    import matplotlib.pyplot as plt

    gray   = _load_gray(image)
    blocks = view_as_blocks(
        gray[:(gray.shape[0] // 8) * 8, :(gray.shape[1] // 8) * 8],
        block_shape=(8, 8),
    )
    dct_b = dctn(blocks.astype(np.float64), axes=(2, 3), norm='ortho')

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].set_title(f'Pixels Originais — bloco [{block_row},{block_col}]')
    axes[0].imshow(blocks[block_row, block_col], cmap='gray')
    fig.colorbar(axes[0].images[0], ax=axes[0])

    im = axes[1].imshow(np.log(np.abs(dct_b[block_row, block_col]) + 1), cmap='magma')
    axes[1].set_title('Coeficientes DCT (escala log)')
    fig.colorbar(im, ax=axes[1], label='log(amplitude)')

    plt.tight_layout()
    plt.show()


def plot_ela(image: Image.Image, result: dict):
    """
    Plota mapa ELA (qualidade mais informativa), imagem original e
    painel de scores por qualidade de recompressão.
    """
    import matplotlib.pyplot as plt

    ela_map = result['visualizations'].get('ela_map')
    if ela_map is None:
        print('Mapa ELA não disponível.')
        return

    ela_feat = result['features']['ela']
    best_q   = ela_feat['best_quality']
    per_q    = ela_feat['per_quality']

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(image.convert('RGB'))
    axes[0].set_title('Imagem Original')
    axes[0].axis('off')

    axes[1].imshow(ela_map)
    axes[1].set_title(f'Mapa ELA — Q{best_q} (mais informativo)')
    axes[1].axis('off')

    qs     = sorted(per_q.keys())
    scores = [per_q[q]['ela_score'] for q in qs]
    colors = ['#e74c3c' if q == best_q else '#3498db' for q in qs]
    bars   = axes[2].bar([str(q) for q in qs], scores, color=colors)
    axes[2].set_title('ELA Score por Qualidade de Recompressão')
    axes[2].set_xlabel('Qualidade JPEG')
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
    """Plota histograma dos coeficientes AC com indicador de kurtosis."""
    import matplotlib.pyplot as plt

    ac = result['visualizations'].get('ac_coeffs')
    if ac is None:
        print('Coeficientes AC não disponíveis.')
        return

    feat      = result['features']['dct_statistics']
    attn_note = ' [atenuada por Q-factor]' if feat['kurtosis_attenuated'] else ''

    plt.figure(figsize=(10, 5))
    plt.hist(ac, bins=200, density=True, color='steelblue', alpha=0.8, range=(-80, 80))
    plt.title(
        f"Distribuição dos Coeficientes AC  |  "
        f"kurtosis={feat['kurtosis']:.2f}  "
        f"skewness={feat['skewness']:.2f}  "
        f"anomaly={feat['kurtosis_anomaly']:.3f}{attn_note}"
    )
    plt.xlabel('Valor do Coeficiente DCT')
    plt.ylabel('Densidade')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_region_comparison(cmp_result: dict):
    """Plota histograma comparativo de duas regiões (saída de compare_regions)."""
    import matplotlib.pyplot as plt

    coeffs_a = cmp_result.get('_coeffs_a')
    coeffs_b = cmp_result.get('_coeffs_b')
    if coeffs_a is None or coeffs_b is None:
        print('Use compare_regions() para obter este plot.')
        return

    plt.figure(figsize=(12, 5))
    plt.title(
        f"Comparação de Regiões — coeficiente {cmp_result['coeff_coord']}  |  "
        f"EMD={cmp_result['emd_value']:.4f}  ({cmp_result.get('method', '?')})"
    )
    plt.hist(coeffs_a, bins=80, alpha=0.55, label='Área A (Suspeita)',   color='crimson',   density=True, range=(-60, 60))
    plt.hist(coeffs_b, bins=80, alpha=0.55, label='Área B (Referência)', color='royalblue', density=True, range=(-60, 60))
    plt.legend()
    plt.xlabel('Valor do Coeficiente DCT')
    plt.ylabel('Densidade')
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
        description='TrueFrame — DCT Block Artifact Analysis Module',
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument('image', help='Caminho para a imagem a analisar.')
    parser.add_argument(
        '--region-a', metavar='X,Y,W,H', default=None,
        help='Região suspeita para comparação (pixels). Ex: 100,100,200,200',
    )
    parser.add_argument(
        '--region-b', metavar='X,Y,W,H', default=None,
        help='Região de referência para comparação (pixels). Ex: 500,500,200,200',
    )
    parser.add_argument('--plot', action='store_true', help='Exibe plots de visualização.')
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
        print('\n--- Comparação de Regiões ---')
        print(json.dumps({k: v for k, v in cmp_result.items() if not k.startswith('_')}, indent=2))

    if args.plot:
        plot_ac_histogram(result)
        plot_ela(img, result)
        if cmp_result:
            plot_region_comparison(cmp_result)