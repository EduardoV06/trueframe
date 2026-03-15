# trueframe/pipeline/brisque_libsvm.py
#
# Loader para o modelo BRISQUE oficial (UT Austin / Mittal et al. 2012)
# Compatível com os arquivos `allmodel` e `allrange` do BRISQUE_release.zip
#
# Uso:
#   model = load_brisque_model("path/to/allmodel", "path/to/allrange")
#   score = predict_brisque(features_36d, model)

from __future__ import annotations

import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class BrisqueModel:
    """Holds everything needed for BRISQUE SVR inference."""
    # From allmodel
    gamma: float                          # RBF kernel gamma
    rho: float                            # SVR bias (negated in libsvm)
    sv: np.ndarray                        # Support vectors — shape (n_sv, 36)
    alphas: np.ndarray                    # Dual coefficients — shape (n_sv,)

    # From allrange
    feat_min: np.ndarray                  # Per-feature min — shape (36,)
    feat_max: np.ndarray                  # Per-feature max — shape (36,)
    scale_lower: float = -1.0            # Target range lower bound
    scale_upper: float = 1.0             # Target range upper bound


# ---------------------------------------------------------------------------
# Parser: allrange
# ---------------------------------------------------------------------------

def load_allrange(path: str | Path) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Parse the LibSVM svm-scale range file (`allrange`).

    File format:
        x                           ← header: 'x' means feature scaling
        lower upper                 ← target range, typically -1 1
        idx   min_val   max_val     ← one line per feature (1-indexed)
        ...

    Returns:
        feat_min   : np.ndarray shape (36,)
        feat_max   : np.ndarray shape (36,)
        scale_lower: float  (target range lower, typically -1)
        scale_upper: float  (target range upper, typically  1)
    """
    lines = Path(path).read_text().strip().splitlines()

    # Line 0: 'x' (feature scaling mode, not label scaling)
    assert lines[0].strip() == 'x', f"Unexpected allrange header: {lines[0]!r}"

    # Line 1: target scale range
    scale_lower, scale_upper = map(float, lines[1].split())

    # Remaining lines: index min max
    indices, mins, maxs = [], [], []
    for line in lines[2:]:
        parts = line.split()
        if len(parts) != 3:
            continue
        idx, mn, mx = int(parts[0]), float(parts[1]), float(parts[2])
        indices.append(idx)
        mins.append(mn)
        maxs.append(mx)

    n_features = max(indices)
    feat_min = np.zeros(n_features, dtype=np.float64)
    feat_max = np.ones(n_features,  dtype=np.float64)

    for idx, mn, mx in zip(indices, mins, maxs):
        feat_min[idx - 1] = mn   # convert 1-indexed → 0-indexed
        feat_max[idx - 1] = mx

    return feat_min, feat_max, scale_lower, scale_upper


# ---------------------------------------------------------------------------
# Parser: allmodel
# ---------------------------------------------------------------------------

def load_allmodel(path: str | Path) -> tuple[float, float, np.ndarray, np.ndarray]:
    """
    Parse the LibSVM SVR model file (`allmodel`).

    Relevant fields extracted:
        gamma   : RBF kernel parameter
        rho     : decision boundary bias (LibSVM stores it negated vs. w·x+b)
        sv      : support vector matrix, shape (n_sv, n_features)
        alphas  : dual coefficients, shape (n_sv,)

    LibSVM model format (text):
        svm_type epsilon_svr
        kernel_type rbf
        gamma <value>
        ...
        rho <value>
        ...
        SV
        <alpha> <idx>:<val> <idx>:<val> ...    ← one line per support vector
    """
    text = Path(path).read_text()
    lines = text.strip().splitlines()

    gamma = None
    rho   = None
    sv_start_idx = None

    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('gamma'):
            gamma = float(stripped.split()[1])
        elif stripped.startswith('rho'):
            rho = float(stripped.split()[1])
        elif stripped == 'SV':
            sv_start_idx = i + 1
            break

    assert gamma is not None, "gamma not found in allmodel"
    assert rho   is not None, "rho not found in allmodel"
    assert sv_start_idx is not None, "SV section not found in allmodel"

    sv_lines = lines[sv_start_idx:]
    alphas_list = []
    sv_list     = []

    for line in sv_lines:
        if not line.strip():
            continue
        parts = line.split()

        # First token is the dual coefficient (alpha * y in regression = just alpha)
        alpha = float(parts[0])
        alphas_list.append(alpha)

        # Remaining tokens: index:value pairs (1-indexed, sparse)
        pairs = {}
        for token in parts[1:]:
            if ':' not in token:
                continue
            idx_str, val_str = token.split(':', 1)
            pairs[int(idx_str)] = float(val_str)

        # Determine feature dimension from the max index seen
        max_idx = max(pairs.keys()) if pairs else 0
        sv_list.append((max_idx, pairs))

    # Build dense support vector matrix
    n_sv = len(sv_list)
    n_features = max(m for m, _ in sv_list) if sv_list else 36
    sv_matrix = np.zeros((n_sv, n_features), dtype=np.float64)

    for row, (_, pairs) in enumerate(sv_list):
        for idx, val in pairs.items():
            sv_matrix[row, idx - 1] = val   # 1-indexed → 0-indexed

    return gamma, rho, sv_matrix, np.array(alphas_list, dtype=np.float64)


# ---------------------------------------------------------------------------
# Model loader (combines both files)
# ---------------------------------------------------------------------------

def load_brisque_model(
    model_path: str | Path,
    range_path: str | Path,
) -> BrisqueModel:
    """
    Load the complete BRISQUE model from the two official LibSVM files.

    Args:
        model_path: Path to `allmodel`
        range_path: Path to `allrange`

    Returns:
        BrisqueModel ready for inference.

    Example:
        model = load_brisque_model("BRISQUE_release/allmodel",
                                   "BRISQUE_release/allrange")
        score = predict_brisque(features, model)
    """
    feat_min, feat_max, scale_lower, scale_upper = load_allrange(range_path)
    gamma, rho, sv, alphas = load_allmodel(model_path)

    return BrisqueModel(
        gamma=gamma,
        rho=rho,
        sv=sv,
        alphas=alphas,
        feat_min=feat_min,
        feat_max=feat_max,
        scale_lower=scale_lower,
        scale_upper=scale_upper,
    )


# ---------------------------------------------------------------------------
# Feature scaling (replicates svm-scale behaviour)
# ---------------------------------------------------------------------------

def scale_features(
    features: np.ndarray,
    model: BrisqueModel,
) -> np.ndarray:
    """
    Scale features using the allrange min/max, mapping each feature to
    [scale_lower, scale_upper] — identical to what svm-scale does.

    Formula (LibSVM svm-scale):
        x_scaled = lower + (upper - lower) * (x - min) / (max - min)

    Features where max == min are left at scale_lower (no information).
    """
    lo = model.scale_lower
    hi = model.scale_upper

    denom = model.feat_max - model.feat_min
    # Avoid division by zero for constant features
    safe_denom = np.where(denom == 0, 1.0, denom)

    scaled = lo + (hi - lo) * (features - model.feat_min) / safe_denom
    # Clamp to target range (svm-scale does this implicitly)
    scaled = np.clip(scaled, lo, hi)

    return scaled


# ---------------------------------------------------------------------------
# SVR prediction (RBF kernel)
# ---------------------------------------------------------------------------

def predict_brisque(
    features: np.ndarray,
    model: BrisqueModel,
) -> float:
    """
    Predict BRISQUE quality score for a 36-dim feature vector.

    Pipeline:
        1. Scale features with allrange (replicates svm-scale)
        2. Compute RBF kernel against all support vectors
        3. Weighted sum + bias → score

    RBF kernel:
        K(x, sv_i) = exp(-γ · ||x - sv_i||²)

    SVR decision:
        score = Σᵢ αᵢ · K(x, sv_i) - ρ

    Note: LibSVM stores rho with a sign convention such that the decision
    function is  Σ αᵢ K(x,svᵢ) - rho  (subtract rho, not add).

    Args:
        features: raw 36-dim BRISQUE feature vector (from extract_brisque_features)
        model:    loaded BrisqueModel

    Returns:
        Quality score, typically in [0, 100]. Lower = better quality.
    """
    assert len(features) == model.sv.shape[1], (
        f"Feature dim mismatch: got {len(features)}, "
        f"model expects {model.sv.shape[1]}"
    )

    # Step 1: scale
    x = scale_features(features, model)

    # Step 2: RBF kernel — vectorised over all support vectors
    # diff: shape (n_sv, n_features)
    diff   = x[np.newaxis, :] - model.sv
    sq_dist = np.sum(diff ** 2, axis=1)           # shape (n_sv,)
    kernel  = np.exp(-model.gamma * sq_dist)       # shape (n_sv,)

    # Step 3: weighted sum minus bias
    score = float(np.dot(model.alphas, kernel) - model.rho)

    return float(np.clip(score, 0.0, 100.0))


# ---------------------------------------------------------------------------
# Convenience: quick sanity check
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import sys

    if len(sys.argv) < 3:
        print("Usage: python brisque_libsvm.py <allmodel_path> <allrange_path> [image_path]")
        sys.exit(1)

    model_path = sys.argv[1]
    range_path = sys.argv[2]

    print("Loading BRISQUE model...")
    model = load_brisque_model(model_path, range_path)
    print(f"  gamma={model.gamma}, rho={model.rho}")
    print(f"  support vectors: {model.sv.shape}")
    print(f"  feature range: [{model.feat_min.min():.4f}, {model.feat_max.max():.4f}]")
    print(f"  scale target: [{model.scale_lower}, {model.scale_upper}]")

    if len(sys.argv) >= 4:
        from PIL import Image
        import numpy as np
        # Import from the main module
        import sys, os
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from input_assessment import extract_brisque_features

        img   = Image.open(sys.argv[3]).convert('L')
        gray  = np.array(img, dtype=np.float64)
        feats = extract_brisque_features(gray)
        score = predict_brisque(feats, model)
        print(f"\nBRISQUE score for {sys.argv[3]}: {score:.2f}")