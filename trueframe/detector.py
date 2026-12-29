# trueframe/detector.py
#
# Detector-backbone registry, manifest sample resolution, reproducible dataset
# fingerprints and lightweight linear-probe / candidate-ranking helpers.
#
# This module intentionally imports only the scientific core (NumPy/SciPy/PIL).
# PyTorch, torchvision and timm are loaded lazily by training/benchmark code so
# the classical pipeline keeps working when the optional DL extra is absent.

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Backbone shortlist
# ---------------------------------------------------------------------------

BACKBONE_CANDIDATES: tuple[dict, ...] = (
    {
        "name": "repvit_m0_9",
        "family": "RepViT",
        "role": "lightweight",
        "notes": "Mobile-friendly reparameterised ViT, timm backbone.",
    },
    {
        "name": "mobilenetv4_conv_small",
        "family": "MobileNetV4",
        "role": "lightweight",
        "notes": "Compact convolutional MobileNetV4 variant.",
    },
    {
        "name": "efficientvit_b0",
        "family": "EfficientViT",
        "role": "lightweight",
        "notes": "Linearly-attention EfficientViT B0.",
    },
    {
        "name": "edgenext_xx_small",
        "family": "EdgeNeXt",
        "role": "lightweight",
        "notes": "Hybrid CNN/Transformer edge model.",
    },
    {
        "name": "efficientnet_b4",
        "family": "EfficientNet-B4",
        "role": "upper_bound",
        "notes": "Heavier accuracy upper bound; not the default lightweight pick.",
    },
)

DEFAULT_FINETUNE_ROLES = ("lightweight",)


def candidate_backbones(
    names: Optional[Sequence[str]] = None,
) -> list[dict]:
    """Returns the shortlist (or the requested subset) with metadata."""
    by_name = {entry["name"]: entry for entry in BACKBONE_CANDIDATES}
    if names is None:
        return [dict(entry) for entry in BACKBONE_CANDIDATES]
    selected: list[dict] = []
    for raw_name in names:
        name = str(raw_name).strip()
        if not name:
            continue
        if name in by_name:
            selected.append(dict(by_name[name]))
        else:
            selected.append(
                {
                    "name": name,
                    "family": "custom",
                    "role": "custom",
                    "notes": "Custom timm model name supplied by the caller.",
                }
            )
    return selected


# ---------------------------------------------------------------------------
# Manifest sample resolution and fingerprints
# ---------------------------------------------------------------------------

def _label_to_int(value: object) -> int:
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "real":
            return 0
        if lowered in {"synthetic", "fake", "ai"}:
            return 1
        return int(lowered)
    return int(value)


def samples_for_split(
    records: Iterable[dict],
    root: str | Path,
    split: str,
    *,
    variant: str = "normalized",
    providers: Optional[Iterable[str]] = None,
    categories: Optional[Iterable[str]] = None,
    limit: Optional[int] = None,
) -> list[dict]:
    """
    Resolves manifest records for one split/variant into absolute-path samples.

    Missing files fail fast instead of silently dropping data. Output is sorted
    by record id so runs are reproducible across filesystems.
    """
    root_path = Path(root)
    provider_filter = {str(item) for item in providers} if providers else None
    category_filter = {str(item) for item in categories} if categories else None

    selected: list[dict] = []
    missing: list[str] = []
    for record in records:
        if record.get("split") != split:
            continue
        if variant and record.get("variant") != variant:
            continue
        provider = str(record.get("provider") or "unknown")
        category = str(record.get("category") or "other")
        if provider_filter and provider not in provider_filter:
            continue
        if category_filter and category not in category_filter:
            continue
        relative_path = record.get("path")
        if not relative_path:
            raise ValueError(f"Manifest record {record.get('id')} has no path.")
        file_path = root_path / str(relative_path)
        if not file_path.is_file():
            missing.append(str(relative_path))
            continue
        selected.append(
            {
                "id": str(record.get("id")),
                "path": str(file_path),
                "relative_path": str(relative_path),
                "label": _label_to_int(record.get("label")),
                "label_name": str(record.get("label")),
                "provider": provider,
                "category": category,
                "tier": str(record.get("tier") or "unknown"),
                "variant": str(record.get("variant") or "original"),
                "split": str(record.get("split") or "unassigned"),
                "source_dataset": str(record.get("source_dataset") or "unknown"),
                "sha256": record.get("sha256"),
            }
        )

    if missing:
        preview = ", ".join(missing[:5])
        suffix = " ..." if len(missing) > 5 else ""
        raise FileNotFoundError(
            f"{len(missing)} manifest file(s) for split '{split}' / variant "
            f"'{variant}' are missing under {root_path}: {preview}{suffix}"
        )
    selected.sort(key=lambda item: item["id"])
    if limit is not None:
        selected = selected[: max(0, int(limit))]
    if not selected:
        raise ValueError(
            f"No manifest records found for split '{split}' and variant "
            f"'{variant}'"
            + (f" (filters: providers={sorted(provider_filter)})" if provider_filter else "")
            + ". Check the manifest or run dataset.py normalize/split first."
        )
    return selected


def _canonical_records(records: Iterable[dict], splits: Optional[set[str]]) -> list[dict]:
    canonical: list[dict] = []
    for record in records:
        if splits is not None and record.get("split") not in splits:
            continue
        canonical.append(
            {
                "id": record.get("id"),
                "path": record.get("path"),
                "sha256": record.get("sha256"),
                "label": record.get("label"),
                "provider": record.get("provider"),
                "category": record.get("category"),
                "variant": record.get("variant"),
                "tier": record.get("tier"),
                "split": record.get("split"),
                "source_dataset": record.get("source_dataset"),
                "source_id": record.get("source_id"),
                "parent_id": record.get("parent_id"),
            }
        )
    canonical.sort(
        key=lambda item: (str(item.get("id")), str(item.get("path")))
    )
    return canonical


def manifest_fingerprint(records: Iterable[dict]) -> str:
    """SHA-256 over the canonical manifest fields used for training/evaluation."""
    payload = json.dumps(
        _canonical_records(records, None),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def split_fingerprint(records: Iterable[dict], splits: Sequence[str]) -> str:
    """SHA-256 fingerprint of the selected splits (e.g. train + validation)."""
    split_set = {str(split) for split in splits}
    payload = json.dumps(
        _canonical_records(records, split_set),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def split_counts(records: Iterable[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        split = str(record.get("split") or "unassigned")
        counts[split] = counts.get(split, 0) + 1
    return dict(sorted(counts.items()))


# ---------------------------------------------------------------------------
# Frozen linear probe (NumPy/SciPy, deterministic)
# ---------------------------------------------------------------------------

def _sigmoid(values: np.ndarray) -> np.ndarray:
    out = np.empty_like(values, dtype=np.float64)
    positive = values >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    out[~positive] = exp_values / (1.0 + exp_values)
    return out


def fit_linear_probe(
    features: Sequence[Sequence[float]] | np.ndarray,
    labels: Sequence[int],
    *,
    l2: float = 1e-3,
    max_iter: int = 200,
) -> dict:
    """
    Fits a standardized L2-regularised logistic-regression head on frozen
    features. Returns parameters consumed by linear_probe_logits().
    """
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError("features must be a non-empty 2D array")
    if x.shape[0] != y.size:
        raise ValueError("features and labels must have the same length")
    if not np.all(np.isfinite(x)):
        raise ValueError("features contain non-finite values")
    if l2 < 0:
        raise ValueError("l2 must be >= 0")
    if np.all(y == y[0]):
        raise ValueError("linear probe needs both real and synthetic labels")

    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    standardized = (x - mean) / scale
    n_samples, n_features = standardized.shape

    from scipy.optimize import minimize

    def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
        weights = params[:-1]
        bias = params[-1]
        logits = standardized @ weights + bias
        probabilities = _sigmoid(logits)
        loss = float(
            np.mean(np.logaddexp(0.0, logits) - y * logits)
            + 0.5 * l2 * np.dot(weights, weights)
        )
        residual = (probabilities - y) / n_samples
        grad_weights = standardized.T @ residual + l2 * weights
        grad_bias = float(np.sum(residual))
        return loss, np.concatenate([grad_weights, [grad_bias]])

    initial = np.zeros(n_features + 1, dtype=np.float64)
    result = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": int(max_iter)},
    )
    if not result.success and not np.all(np.isfinite(result.x)):
        raise RuntimeError(f"linear probe optimisation failed: {result.message}")
    return {
        "weights": result.x[:-1].astype(float).tolist(),
        "bias": float(result.x[-1]),
        "mean": mean.astype(float).tolist(),
        "scale": scale.astype(float).tolist(),
        "l2": float(l2),
    }


def linear_probe_logits(
    features: Sequence[Sequence[float]] | np.ndarray, probe: dict
) -> np.ndarray:
    """Computes logits for features using a fitted linear-probe dictionary."""
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("features must be a 2D array")
    weights = np.asarray(probe["weights"], dtype=np.float64)
    bias = float(probe["bias"])
    mean = np.asarray(probe["mean"], dtype=np.float64)
    scale = np.asarray(probe["scale"], dtype=np.float64)
    if x.shape[1] != weights.size:
        raise ValueError("feature dimension does not match probe")
    return ((x - mean) / scale) @ weights + bias


# ---------------------------------------------------------------------------
# Candidate ranking / selection
# ---------------------------------------------------------------------------

def rank_benchmark_results(
    results: Sequence[dict],
    *,
    auc_tolerance: float = 0.01,
    roles: Optional[Iterable[str]] = None,
) -> dict:
    """
    Ranks successful benchmark result entries by robust (cross-provider)
    AUC, then selects among result entries within auc_tolerance of the best
    by latency and model size instead of a single in-distribution number.

    Each result entry is expected to contain:
      status ("ok" or error), model, role,
      selection: {robust_auc, latency_ms_per_image, model_bytes}
    """
    allowed_roles = {str(role) for role in roles} if roles else None
    valid: list[dict] = []
    for entry in results:
        if entry.get("status", "ok") != "ok":
            continue
        if allowed_roles is not None and entry.get("role") not in allowed_roles:
            continue
        selection = entry.get("selection") or {}
        robust_auc = selection.get("robust_auc")
        if robust_auc is None:
            continue
        try:
            float(robust_auc)
        except (TypeError, ValueError):
            continue
        valid.append(entry)

    def sort_key(entry: dict) -> tuple:
        selection = entry.get("selection") or {}
        latency = selection.get("latency_ms_per_image")
        model_bytes = selection.get("model_bytes")
        return (
            -float(selection.get("robust_auc")),
            float(latency) if latency is not None else float("inf"),
            float(model_bytes) if model_bytes is not None else float("inf"),
            str(entry.get("model") or ""),
        )

    ordered = sorted(valid, key=sort_key)
    if not ordered:
        return {"recommended": None, "recommended_detail": None, "ranking": []}

    best_auc = float((ordered[0].get("selection") or {}).get("robust_auc"))
    competitive = [
        entry
        for entry in ordered
        if best_auc - float((entry.get("selection") or {}).get("robust_auc"))
        <= float(auc_tolerance)
    ]

    def efficiency_key(entry: dict) -> tuple:
        selection = entry.get("selection") or {}
        latency = selection.get("latency_ms_per_image")
        model_bytes = selection.get("model_bytes")
        return (
            float(latency) if latency is not None else float("inf"),
            float(model_bytes) if model_bytes is not None else float("inf"),
            str(entry.get("model") or ""),
        )

    chosen = min(competitive, key=efficiency_key)
    ranking = [
        {
            "model": entry.get("model"),
            "family": entry.get("family"),
            "role": entry.get("role"),
            "robust_auc": (entry.get("selection") or {}).get("robust_auc"),
            "latency_ms_per_image": (
                entry.get("selection") or {}
            ).get("latency_ms_per_image"),
            "model_bytes": (entry.get("selection") or {}).get("model_bytes"),
            "within_auc_tolerance": entry in competitive,
        }
        for entry in ordered
    ]
    return {
        "recommended": chosen.get("model"),
        "recommended_detail": {
            "model": chosen.get("model"),
            "family": chosen.get("family"),
            "role": chosen.get("role"),
            "selection": chosen.get("selection"),
        },
        "auc_tolerance": float(auc_tolerance),
        "ranking": ranking,
    }
