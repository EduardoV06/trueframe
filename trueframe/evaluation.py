# trueframe/evaluation.py
#
# Evaluation utilities: ROC-AUC (rank-based, no sklearn dependency), binary
# classification metrics and end-to-end pipeline benchmarking over labelled
# real/synthetic image directories.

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


def binary_metrics(
    labels: Sequence[int],
    scores: Sequence[Optional[float]],
    threshold: float = 0.5,
) -> dict:
    """Computes AUC, F1, accuracy, precision, recall for synthetic=1 scores."""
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
            "auc_roc": None,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "threshold": threshold,
        }

    y = np.array([label for label, _ in pairs], dtype=np.int64)
    s = np.array([score for _, score in pairs], dtype=np.float64)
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
        "n_excluded": len(list(labels)) - n,
        "n_real": int(np.sum(y == 0)),
        "n_synthetic": int(np.sum(y == 1)),
        "auc_roc": roc_auc_score(y.tolist(), s.tolist()),
        "accuracy": round(float(accuracy), 4) if accuracy is not None else None,
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "threshold": threshold,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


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
