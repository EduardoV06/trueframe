# trueframe/pipeline/input_assessment.py
#
# Input Assessment Module
# -----------------------
# Avalia a qualidade, origem e integridade estrutural de uma imagem de entrada
# antes de o pipeline forense ser executado. Determina quais módulos de análise
# são confiáveis dado o estado da imagem.
#
# Dependências: numpy, scipy, Pillow
# Sem deep learning — este módulo deve ser rápido e leve.
#
# Changelog:
#   v3 → v4:
#   - BUGFIX brisque_libsvm: adicionado ao caminho de busca trueframe/ direto
#   - BUGFIX NIQE shape (10,)≠(36,): _patch_features agora retorna 36 features
#     (mesmo vetor BRISQUE escala-1) para compatibilidade com modelparameters.mat
#   - BUGFIX resampling falso positivo em fotos de câmera: detect_resampling
#     aceita has_camera_exif; se True, bypassa o canonical size check (câmeras
#     têm resoluções nativas que não são múltiplos de tamanhos de geradores IA).
#     Threshold de is_resampled elevado para > 0.5 (requer ambos os sinais).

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
# Constantes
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
# 1. MSCN
# ---------------------------------------------------------------------------

def compute_mscn(gray: np.ndarray, sigma: float = 7 / 6) -> np.ndarray:
    """
    Coeficientes MSCN (Mean Subtracted Contrast Normalized).
    Mittal et al. 2012: Î(i,j) = (I(i,j) - mu(i,j)) / (sigma(i,j) + C)
    C=1.0 evita divisão por zero em regiões planas.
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
# 2. GGD
# ---------------------------------------------------------------------------

def fit_ggd(coefficients: np.ndarray) -> tuple[float, float]:
    """
    Ajusta GGD pelo método dos momentos (Sharifi & Leon-Garcia, 1995).
    r(a) = Gamma(2/a)^2 / (Gamma(1/a) * Gamma(3/a))
    Retorna (alpha, sigma_sq).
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
# 3. AGGD
# ---------------------------------------------------------------------------

def fit_aggd(coefficients: np.ndarray) -> tuple[float, float, float, float]:
    """
    Ajusta AGGD a produtos de vizinhos MSCN.
    Retorna (alpha, mean, sigma_l_sq, sigma_r_sq).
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
# 4. BRISQUE features (36-dim)
# ---------------------------------------------------------------------------

def extract_brisque_features(gray: np.ndarray) -> np.ndarray:
    """
    Vetor BRISQUE 36-dim: 18 features por escala (original + 0.5x).
    18 = 2 params GGD + 4 pares vizinhos x 4 params AGGD.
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
# 5. BRISQUE score
# ---------------------------------------------------------------------------

def _load_brisque_module():
    """
    Carrega brisque_libsvm.py de forma robusta.
    Procura em: pacote instalado → relativo → filesystem (trueframe/ e raiz).
    """
    import sys # <-- Add this import    

    # Tentativa 1: pacote instalado
    try:
        import importlib
        return importlib.import_module('trueframe.pipeline.brisque_libsvm')
    except ImportError:
        pass

    # Tentativa 2: import relativo
    try:
        from importlib import import_module
        pkg = __name__.rsplit('.', 1)[0] if '.' in __name__ else None
        if pkg:
            return import_module('.brisque_libsvm', package=pkg)
    except ImportError:
        pass

    # Tentativa 3: filesystem — procura em trueframe/ e em diretórios pai
    import importlib.util # Ensure this is available
    here = Path(__file__).resolve().parent
    candidates = [
        here / 'brisque_libsvm.py',           # mesmo diretório (trueframe/)
        here.parent / 'brisque_libsvm.py',    # raiz do projeto
        here / 'pipeline' / 'brisque_libsvm.py',
    ]
    for candidate in candidates:
        if candidate.exists():
            spec = importlib.util.spec_from_file_location('brisque_libsvm', candidate)
            mod  = importlib.util.module_from_spec(spec)
            
            # --- CRITICAL FIX ---
            # Dataclasses need the module to exist in sys.modules to evaluate type hints
            sys.modules['brisque_libsvm'] = mod 
            # --------------------
            
            spec.loader.exec_module(mod)
            return mod

    return None


def brisque_score(
    image: np.ndarray,
    model_path: Optional[str] = None,
    range_path: Optional[str] = None,
) -> float:
    """
    Score BRISQUE. Com allmodel+allrange: SVR calibrado [0,100].
    Sem modelos: heurística via desvio do alpha GGD em relação a 2.0.
    Menor score = melhor qualidade / mais natural.
    """
    features = extract_brisque_features(image)

    if model_path is not None and range_path is not None:
            try:
                m = brisque_libsvm.load_brisque_model(model_path, range_path)
                return brisque_libsvm.predict_brisque(features, m)
            except Exception as e:
                _warnings.warn(f"BRISQUE modelo falhou ({e}). Usando heurística.")

    # Heurística: imagens naturais têm alpha ≈ 2.0
    alpha_mean = (features[0] + features[18]) / 2.0
    return float(np.clip(abs(alpha_mean - 2.0) * 25.0, 0.0, 100.0))


# ---------------------------------------------------------------------------
# 6. NIQE score
# ---------------------------------------------------------------------------

def niqe_score(gray: np.ndarray, model_path: Optional[str] = None) -> float:
    """
    Score NIQE via distância de Mahalanobis.
    Mittal et al. IEEE SPL 2013. Menor = mais natural.

    IMPORTANTE: o modelparameters.mat do repositório oficial (Bovik/csjunxu)
    foi treinado com 36 features por patch — o mesmo vetor BRISQUE em escala
    única (18 features) extraído em dois tamanhos de patch concatenados, ou
    simplesmente as 36 features BRISQUE completas. Nossa implementação usa
    extract_brisque_features() por patch para garantir compatibilidade de shape.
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

    # Filtra patches planos
    variances     = [float(np.var(p)) for p in patches]
    threshold     = 0.75 * float(np.mean(variances))
    sharp_patches = [p for p, v in zip(patches, variances) if v >= threshold] or patches

    # 36 features por patch — compatível com modelparameters.mat (shape 36,)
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
            _warnings.warn(f"NIQE modelo falhou ({e}). Usando heurística.")

    # Heurística: desvio médio do alpha em relação a 2.0
    return float(np.clip(np.mean(np.abs(F[:, 0] - 2.0)) * 3.0, 0.0, 20.0))


# ---------------------------------------------------------------------------
# 7. JPEG Q-Factor
# ---------------------------------------------------------------------------

def estimate_jpeg_qfactor(image: Image.Image) -> Optional[int]:
    """
    Estima Q-factor JPEG (0-100) pela quantization table de luminância.
    Inverte a fórmula de escalonamento do Annex K (ISO 10918-1).
    Retorna None se não houver tabela de quantização.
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
# 8. Chroma Subsampling
# ---------------------------------------------------------------------------

def detect_chroma_subsampling(image: Image.Image) -> dict:
    """Detecta chroma subsampling do JPEG via Pillow info dict."""
    code = int(image.info.get('subsampling', -1))
    return {
        'scheme':         {0: '4:4:4', 1: '4:2:2', 2: '4:2:0'}.get(code, 'unknown'),
        'code':           code,
        'noise_reliable': bool(code in (CHROMA_FULL, CHROMA_MODERATE)),
    }


# ---------------------------------------------------------------------------
# 9. Detecção de Resampling
# ---------------------------------------------------------------------------

def detect_resampling(
    gray: np.ndarray,
    image_size: tuple[int, int],
    has_camera_exif: bool = False,
) -> dict:
    """
    Detecta redimensionamento por dois sinais complementares:

    Sinal 1 — Resolução canônica:
        Geradores de IA produzem resoluções fixas (512, 768, 1024...).
        Se ambas as dimensões não forem múltiplos dessas resoluções,
        houve redimensionamento pós-geração.

        EXCEÇÃO IMPORTANTE: se has_camera_exif=True, a imagem veio de uma
        câmera real com resolução nativa própria (ex: 6240×4160 da Canon 6D).
        Câmeras não são geradores de IA, então ignoramos o canonical check
        para evitar falso positivo.

    Sinal 2 — Periodicidade espectral (FFT):
        Interpolação bilinear/bicúbica introduz picos periódicos no espectro.
        Detectados por Z-score: ponto > mu + 3.5*sigma.

    Threshold: confidence > 0.5 (requer AMBOS os sinais).
    Com apenas um sinal ativo: confidence = 0.5, is_resampled = False.

    Returns dict com is_resampled, confidence, e detalhes dos sinais.
    """
    w, h = image_size

    def _canonical(dim: int) -> bool:
        return dim in AI_CANONICAL_SIZES or any(dim % s == 0 for s in AI_CANONICAL_SIZES)

    # Se tem EXIF de câmera, a resolução é nativa — não aplica canonical check
    if has_camera_exif:
        canonical_match = True   # exonera a imagem do sinal 1
    else:
        canonical_match = bool(_canonical(w) and _canonical(h))

    nearest   = lambda d: int(min(AI_CANONICAL_SIZES, key=lambda s: abs(s - d)))
    suspected = (nearest(w), nearest(h)) if not canonical_match else None

    # Sinal 2: picos espectrais (FFT)
    fft_mag = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
    cy, cx  = np.array(fft_mag.shape) // 2
    fft_mag[cy - 5:cy + 5, cx - 5:cx + 5] = 0.0
    log_mag = np.log1p(fft_mag)

    mean_v = float(np.mean(log_mag))
    std_v  = float(np.std(log_mag))
    peaks  = bool(int(np.sum(log_mag > mean_v + FFT_PEAK_THRESHOLD * std_v)) > 20)

    signals    = [not canonical_match, peaks]
    confidence = float(sum(signals) / len(signals))

    # Threshold > 0.5 exige ambos os sinais (confidence == 1.0)
    # Com apenas um sinal: confidence = 0.5 → is_resampled = False
    return {
        'is_resampled':            bool(confidence > 0.5),
        'confidence':              round(confidence, 4),
        'canonical_size_match':    canonical_match,
        'spectral_peaks_found':    peaks,
        'suspected_original_size': suspected,
    }


# ---------------------------------------------------------------------------
# 10. Detecção de Screenshot
# ---------------------------------------------------------------------------

def detect_screenshot(
    gray: np.ndarray,
    image_size: tuple[int, int],
    exif: Optional[dict],
    image_format: Optional[str] = None,
) -> dict:
    """
    Detecta screenshots por 4 sinais complementares. Decisão: >= 2 sinais.

    Sinal 4 (bordas abruptas e inteiras):
        PNGs lossless têm todos os gradientes inteiros por definição.
        A versão corrigida exige bordas ABRUPTAS (|grad| >= 10) E inteiras,
        evitando falso positivo em PNGs fotorrealistas gerados por IA.
    """
    w, h = image_size

    # Sinal 1: resolução de tela
    s1 = bool(
        (w, h) in COMMON_SCREEN_RESOLUTIONS or
        (h, w) in COMMON_SCREEN_RESOLUTIONS
    )

    # Sinal 2: sem EXIF de câmera
    cam = {'Make', 'Model', 'FocalLength', 'ExposureTime', 'FNumber'}
    s2  = bool(not (exif and any(k in exif for k in cam)))

    # Sinal 3: picos ortogonais no FFT (bordas de UI)
    log_mag      = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))))
    cy, cx       = np.array(log_mag.shape) // 2
    overall_mean = float(np.mean(log_mag))
    h_mean       = float(np.mean(log_mag[cy - 3:cy + 3, :]))
    v_mean       = float(np.mean(log_mag[:, cx - 3:cx + 3]))
    s3           = bool((h_mean > overall_mean * 1.4) or (v_mean > overall_mean * 1.4))

    # Sinal 4: bordas abruptas E inteiras (corrigido para PNG lossless)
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
# 11. EXIF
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
# 12. assess_input — ponto de entrada principal
# ---------------------------------------------------------------------------

def assess_input(
    image: Image.Image,
    brisque_model_path: Optional[str] = None,
    brisque_range_path: Optional[str] = None,
    niqe_model_path:    Optional[str] = None,
) -> dict:
    """
    Avalia qualidade e origem da imagem. Orquestra todos os sub-módulos
    e retorna dict com scores, flags de origem e decisões de pipeline.

    Args:
        image              : PIL Image (qualquer modo).
        brisque_model_path : caminho para `allmodel` (LibSVM SVR).
        brisque_range_path : caminho para `allrange` (LibSVM svm-scale).
        niqe_model_path    : caminho para niqe_model_release.mat.
    """
    pipeline_warnings: list[str] = []

    # Captura formato ANTES de convert() — convert() apaga image.format
    fmt = getattr(image, 'format', None)
    if image.mode != 'RGB':
        image = image.convert('RGB')

    gray = np.array(image.convert('L'), dtype=np.float64)
    size = image.size  # (width, height)

    # EXIF
    exif            = _extract_exif(image)
    cam_fields      = {'Make', 'Model', 'FocalLength', 'ExposureTime', 'FNumber'}
    has_camera_exif = bool(any(k in exif for k in cam_fields))

    # Sub-módulos
    jpeg_qfactor      = estimate_jpeg_qfactor(image)
    chroma            = detect_chroma_subsampling(image)
    screenshot_result = detect_screenshot(gray, size, exif, image_format=fmt)

    # Resampling: passa has_camera_exif para evitar falso positivo em fotos de câmera
    resampling_result = detect_resampling(gray, size, has_camera_exif=has_camera_exif)

    # Scores de qualidade
    brisque = brisque_score(gray, brisque_model_path, brisque_range_path)
    niqe    = niqe_score(gray, niqe_model_path)

    # Flags derivadas
    is_heavily_compressed = bool(jpeg_qfactor is not None and jpeg_qfactor < QFACTOR_NOISE_THRESHOLD)
    is_screenshot         = screenshot_result['is_screenshot']
    is_resampled          = resampling_result['is_resampled']

    # -----------------------------------------------------------------------
    # Ativação do pipeline
    # -----------------------------------------------------------------------
    all_modules = ['fft', 'noise_srm', 'dct', 'exif', 'deep_learning', 'face_geometry', 'c2pa']
    disabled: set[str] = set()
    weights: dict[str, float] = {m: 1.0 for m in all_modules}

    if is_screenshot:
        disabled.update(['noise_srm', 'exif', 'c2pa'])
        weights['fft']           *= 0.5
        weights['deep_learning'] *= 1.5
        pipeline_warnings.append(
            "Screenshot detectado — EXIF, SRM e C2PA desativados. "
            "Peso do DL aumentado."
        )

    if is_heavily_compressed:
        disabled.add('noise_srm')
        weights['dct']           *= 0.6
        weights['deep_learning'] *= 1.3
        pipeline_warnings.append(
            f"Q-factor JPEG baixo ({jpeg_qfactor}) — SRM desativado. "
            "DCT com peso reduzido."
        )

    if jpeg_qfactor is not None and jpeg_qfactor < QFACTOR_DCT_THRESHOLD:
        disabled.add('dct')
        pipeline_warnings.append(
            f"Q-factor JPEG muito baixo ({jpeg_qfactor}) — DCT também desativado."
        )

    if chroma['code'] == CHROMA_COMPRESSED and 'noise_srm' not in disabled:
        weights['noise_srm'] *= 0.7
        pipeline_warnings.append("Chroma 4:2:0 — peso do SRM reduzido.")

    if not has_camera_exif and 'exif' not in disabled:
        weights['exif'] *= 0.5
        pipeline_warnings.append("EXIF de camera ausente — peso do modulo EXIF reduzido.")

    if is_resampled:
        weights['noise_srm'] = weights.get('noise_srm', 1.0) * 0.8
        weights['fft']       *= 0.8
        pipeline_warnings.append(
            "Resampling detectado — pesos de FFT e SRM reduzidos."
        )

    # Normaliza ativos; zera desativados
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
        help='Caminho para a imagem a avaliar.')
    parser.add_argument('--brisque-model', metavar='PATH', default=None,
        help='Caminho para allmodel (LibSVM SVR).')
    parser.add_argument('--brisque-range', metavar='PATH', default=None,
        help='Caminho para allrange (LibSVM svm-scale).')
    parser.add_argument('--niqe-model', metavar='PATH', default=None,
        help='Caminho para niqe_model_release.mat.')
    parser.add_argument('--show-exif', action='store_true',
        help='Inclui EXIF completo na saída.')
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
        result['exif'] = f'({len(keys)} campos — use --show-exif para ver)'

    print(json.dumps(result, indent=2, default=str))