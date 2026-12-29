# trueframe/evaluation.py
#
# Evaluation utilities: ROC-AUC (rank-based, no sklearn dependency), binary
# classification metrics, calibration diagnostics and end-to-end pipeline
# benchmarking over labelled real/synthetic image directories.

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def roc_auc_score(labels: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    """
    ROC-AUC via the Mann-Whitney U statistic (handles ties with average ranks).
    Labels: 0 = real, 1 = synthetic. Returns None if a single class is present.
    """
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.size == 0 or y.size != s.size:
        return None
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None

    order = np.argsort(s, kind="mergesort")
    sorted_scores = s[order]
    ranks = np.empty(s.size, dtype=np.float64)

    # Average ranks for tied scores.
    i = 0
    while i < s.size:
        j = i + 1
        while j < s.size and sorted_scores[j] == sorted_scores[i]:
            j += 1
        average_rank = (i + 1 + j) / 2.0  # 1-based ranks [i+1 .. j]
        ranks[order[i:j]] = average_rank
        i = j

    rank_sum_pos = float(np.sum(ranks[y == 1]))
    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def brier_score(
    labels: Sequence[int], probabilities: Sequence[float]
) -> Optional[float]:
    """Mean squared error between probabilities and binary labels."""
    y = np.asarray(labels, dtype=np.float64)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.size == 0 or y.size != p.size:
        return None
    return float(np.mean((np.clip(p, 0.0, 1.0) - y) ** 2))


def expected_calibration_error(
    labels: Sequence[int],
    probabilities: Sequence[float],
    n_bins: int = 15,
) -> Optional[float]:
    """Equal-width expected calibration error (ECE)."""
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.size == 0 or y.size != p.size:
        return None
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    p = np.clip(p, 0.0, 1.0)
    bins = np.minimum((p * n_bins).astype(np.int64), n_bins - 1)
    ece = 0.0
    n = float(y.size)
    for bin_index in range(n_bins):
        mask = bins == bin_index
        count = int(np.sum(mask))
        if count == 0:
            continue
        confidence = float(np.mean(p[mask]))
        accuracy = float(np.mean(y[mask]))
        ece += (count / n) * abs(confidence - accuracy)
    return float(ece)


def tpr_at_fpr(
    labels: Sequence[int],
    scores: Sequence[float],
    target_fpr: float,
) -> Optional[float]:
    """Maximum true-positive rate with false-positive rate <= target_fpr."""
    if not 0.0 < target_fpr <= 1.0:
        raise ValueError("target_fpr must be in (0, 1]")
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.size == 0 or y.size != s.size:
        return None
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None

    order = np.argsort(-s, kind="mergesort")
    sorted_scores = s[order]
    sorted_labels = y[order]
    tp = 0
    fp = 0
    best_tpr = 0.0
    i = 0
    while i < sorted_scores.size:
        j = i
        score = sorted_scores[i]
        while j < sorted_scores.size and sorted_scores[j] == score:
            if sorted_labels[j] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        if (fp / n_neg) <= target_fpr:
            best_tpr = max(best_tpr, tp / n_pos)
        i = j
    return float(best_tpr)


def _binary_metrics_from_arrays(
    y: np.ndarray, s: np.ndarray, threshold: float
) -> dict:
    n = int(y.size)
    pred = (s >= threshold).astype(np.int64)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))

    accuracy = (tp + tn) / n if n else None
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "n": n,
        "n_real": int(np.sum(y == 0)),
        "n_synthetic": int(np.sum(y == 1)),
        "auc_roc": roc_auc_score(y.tolist(), s.tolist()),
        "accuracy": round(float(accuracy), 4) if accuracy is not None else None,
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "brier": brier_score(y.tolist(), s.tolist()),
        "ece": expected_calibration_error(y.tolist(), s.tolist()),
        "tpr_at_1pct_fpr": tpr_at_fpr(y.tolist(), s.tolist(), 0.01),
        "tpr_at_5pct_fpr": tpr_at_fpr(y.tolist(), s.tolist(), 0.05),
        "threshold": threshold,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def binary_metrics(
    labels: Sequence[int],
    scores: Sequence[Optional[float]],
    threshold: float = 0.5,
) -> dict:
    """Computes AUC, TPR@FPR, F1, accuracy, precision, recall, Brier and ECE."""
    pairs = [
        (int(label), float(score))
        for label, score in zip(labels, scores)
        if score is not None
    ]
    n = len(pairs)
    if n == 0:
        return {
            "n": 0,
            "n_excluded": len(list(labels)),
            "n_real": 0,
            "n_synthetic": 0,
            "auc_roc": None,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "brier": None,
            "ece": None,
            "tpr_at_1pct_fpr": None,
            "tpr_at_5pct_fpr": None,
            "threshold": threshold,
        }

    y = np.array([label for label, _ in pairs], dtype=np.int64)
    s = np.array([score for _, score in pairs], dtype=np.float64)
    result = _binary_metrics_from_arrays(y, s, threshold)
    result["n_excluded"] = len(list(labels)) - n
    return result


# ---------------------------------------------------------------------------
# Validation-only calibration helpers
# ---------------------------------------------------------------------------

def temperature_probabilities(
    logits: Sequence[float], temperature: float = 1.0
) -> np.ndarray:
    """Apply scalar temperature scaling to logits and return sigmoid probabilities."""
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    temp = float(temperature)
    if not np.isfinite(temp) or temp <= 0:
        raise ValueError("temperature must be a positive finite number")
    scaled = z / temp
    out = np.empty_like(scaled)
    positive = scaled >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-scaled[positive]))
    exp_scaled = np.exp(scaled[~positive])
    out[~positive] = exp_scaled / (1.0 + exp_scaled)
    return out


def fit_temperature(
    logits: Sequence[float],
    labels: Sequence[int],
    *,
    min_temperature: float = 0.01,
    max_temperature: float = 100.0,
) -> float:
    """
    Fits a single temperature on validation logits by minimising negative
    log-likelihood. Returns 1.0 when only one class is present.
    """
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if z.size == 0 or z.size != y.size:
        raise ValueError("logits and labels must be non-empty and same length")
    if min_temperature <= 0 or max_temperature <= min_temperature:
        raise ValueError("invalid temperature bounds")
    if np.all(y == y[0]):
        return 1.0

    from scipy.optimize import minimize_scalar

    def nll(log_temperature: float) -> float:
        temperature = float(np.exp(log_temperature))
        scaled = z / temperature
        # log(1 + exp(scaled)) - y * scaled, numerically stable.
        return float(np.mean(np.logaddexp(0.0, scaled) - y * scaled))

    result = minimize_scalar(
        nll,
        bounds=(np.log(min_temperature), np.log(max_temperature)),
        method="bounded",
        options={"xatol": 1e-6},
    )
    temperature = float(np.exp(result.x))
    return round(float(np.clip(temperature, min_temperature, max_temperature)), 6)


def select_threshold(
    labels: Sequence[int], probabilities: Sequence[float]
) -> float:
    """
    Selects a decision threshold on validation probabilities by maximising F1,
    then accuracy, then closeness to 0.5. Predictions use score >= threshold.
    """
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    p = np.clip(
        np.asarray(probabilities, dtype=np.float64).reshape(-1), 0.0, 1.0
    )
    if y.size == 0 or y.size != p.size:
        raise ValueError("labels and probabilities must be non-empty and same length")
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(-p, kind="mergesort")
    sorted_probs = p[order]
    sorted_labels = y[order]
    tp = 0
    fp = 0
    best_key: Optional[tuple[float, float, float]] = None
    best_threshold = 0.5
    i = 0
    while i < sorted_probs.size:
        score = float(sorted_probs[i])
        j = i
        while j < sorted_probs.size and sorted_probs[j] == sorted_probs[i]:
            if sorted_labels[j] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        fn = n_pos - tp
        tn = n_neg - fp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        accuracy = (tp + tn) / (n_pos + n_neg)
        key = (f1, accuracy, -abs(score - 0.5))
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = score
        i = j
    return float(np.clip(best_threshold, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Sliced evaluation
# ---------------------------------------------------------------------------

def _record_label(record: dict) -> int:
    value = record.get("label")
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "real":
            return 0
        if lowered in {"synthetic", "fake", "ai"}:
            return 1
        return int(lowered)
    return int(value)


def evaluate_predictions(
    records: Sequence[dict],
    scores: Sequence[Optional[float]],
    threshold: float = 0.5,
) -> dict:
    """
    Evaluates synchronized records and synthetic-probability scores, returning
    overall metrics and slices by provider/category/variant/source/tier.
    """
    if len(records) != len(scores):
        raise ValueError("records and scores must have the same length")
    labels = [_record_label(record) for record in records]
    overall = binary_metrics(labels, scores, threshold=threshold)

    slice_fields = {
        "by_provider": "provider",
        "by_category": "category",
        "by_variant": "variant",
        "by_source_dataset": "source_dataset",
        "by_tier": "tier",
    }
    slices: dict[str, dict[str, dict]] = {}
    for slice_name, field in slice_fields.items():
        groups: dict[str, list[int]] = {}
        for index, record in enumerate(records):
            key = str(record.get(field) or "unknown")
            groups.setdefault(key, []).append(index)
        per_group: dict[str, dict] = {}
        for key in sorted(groups):
            indices = groups[key]
            per_group[key] = binary_metrics(
                [labels[i] for i in indices],
                [scores[i] for i in indices],
                threshold=threshold,
            )
        slices[slice_name] = per_group

    return {
        "label_meaning": {"0": "real", "1": "synthetic"},
        "threshold": threshold,
        "n_records": len(records),
        "overall": overall,
        "social_copy": slices["by_variant"].get("social"),
        "slices": slices,
    }


def worst_slice_auc(
    evaluation_report: dict,
    slice_name: str = "by_provider",
    min_n: int = 10,
) -> Optional[float]:
    """Minimum AUC across eligible slices with at least min_n records."""
    per_slice = (evaluation_report.get("slices") or {}).get(slice_name) or {}
    aucs = [
        metrics.get("auc_roc")
        for metrics in per_slice.values()
        if metrics.get("auc_roc") is not None and metrics.get("n", 0) >= min_n
    ]
    return float(min(aucs)) if aucs else None


# ---------------------------------------------------------------------------
# End-to-end benchmark
# ---------------------------------------------------------------------------

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif",
}


def collect_images(directory: str | Path, limit: Optional[int] = None) -> list[Path]:
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Directory not found: {root}")
    files = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    return files[:limit] if limit is not None else files


def evaluate_samples(
    samples: Iterable[tuple[str | Path, int]],
    analyze_kwargs: Optional[dict[str, Any]] = None,
    progress: Optional[Callable[[int, int, Path], None]] = None,
) -> dict:
    """
    Runs the full pipeline over (path, label) samples (label 1 = synthetic,
    0 = real) and computes overall + per-module metrics.
    """
    from .analyzer import analyze_image

    kwargs = dict(analyze_kwargs or {})
    sample_list = list(samples)
    records: list[dict] = []
    labels: list[int] = []
    scores: list[Optional[float]] = []
    module_names: set[str] = set()

    for index, (path, label) in enumerate(sample_list, start=1):
        if progress:
            progress(index, len(sample_list), Path(path))
        try:
            report = analyze_image(path, **kwargs)
        except Exception as exc:
            records.append(
                {
                    "path": str(path),
                    "label": int(label),
                    "error": str(exc),
                }
            )
            labels.append(int(label))
            scores.append(None)
            continue

        modules = report.get("modules") or {}
        module_names.update(modules)
        records.append(
            {
                "path": str(path),
                "label": int(label),
                "verdict": report.get("verdict"),
                "score": report.get("score"),
                "confidence": report.get("confidence"),
                "modules": {
                    name: {
                        "enabled": result.get("enabled"),
                        "score": result.get("score"),
                        "confidence": result.get("confidence"),
                        "ensemble_weight": result.get("ensemble_weight"),
                    }
                    for name, result in modules.items()
                },
            }
        )
        labels.append(int(label))
        scores.append(report.get("score"))

    per_module: dict[str, dict] = {}
    for name in sorted(module_names):
        module_scores = [
            (record.get("modules", {}).get(name) or {}).get("score")
            if not record.get("error")
            else None
            for record in records
        ]
        per_module[name] = binary_metrics(labels, module_scores)

    return {
        "label_meaning": {"0": "real", "1": "synthetic"},
        "overall": binary_metrics(labels, scores),
        "per_module": per_module,
        "n_errors": sum(1 for record in records if record.get("error")),
        "records": records,
    }
