# trueframe/pipeline/ensemble.py
#
# Ensemble & Verdict Layer
# ------------------------
# Combines the active module results into a single score, a five-level verdict
# and an explainable breakdown.
#
# Phase 1 implementation is rule-based (weighted average by confidence); a
# learned meta-model (MLP / XGBoost) is planned as a later refinement once the
# evaluation pipeline has real benchmark data.
#
# Effective module weight = ensemble_weight (from input_assessment) * confidence
# (from the module itself). Unavailable / disabled modules are skipped and the
# remaining weights are automatically renormalized by the weighted average.
#
# Dependencies: numpy

from __future__ import annotations

from typing import Any, Iterable, Optional

import numpy as np

try:
    from ..config import VERDICT_THRESHOLDS
except ImportError:
    try:
        from trueframe.config import VERDICT_THRESHOLDS
    except ImportError:
        VERDICT_THRESHOLDS = {
            "real_max": 0.20,
            "likely_real_max": 0.40,
            "uncertain_max": 0.60,
            "likely_synthetic_max": 0.80,
        }


# ---------------------------------------------------------------------------
# Verdict mapping
# ---------------------------------------------------------------------------

def verdict_for_score(
    score: float,
    thresholds: Optional[dict[str, float]] = None,
) -> str:
    """Maps a synthetic-probability score in [0, 1] to one of the five verdicts."""
    t = thresholds or VERDICT_THRESHOLDS
    if score < t["real_max"]:
        return "Real"
    if score < t["likely_real_max"]:
        return "Likely Real"
    if score <= t["uncertain_max"]:
        return "Uncertain"
    if score <= t["likely_synthetic_max"]:
        return "Likely Synthetic"
    return "Synthetic"


# ---------------------------------------------------------------------------
# Explanation helpers
# ---------------------------------------------------------------------------

def _format_number(value: Any, digits: int = 2) -> str:
    if isinstance(value, (int, float, np.floating, np.integer)):
        return f"{float(value):.{digits}f}"
    return str(value)


def _module_summary(name: str, result: dict) -> str:
    """Builds a compact, human-readable explanation from module features."""
    features = result.get("features") or {}
    try:
        if name == "fft":
            slope = features.get("spectral_slope", {})
            peaks = features.get("peaks", {})
            anis = features.get("anisotropy", {})
            hf = features.get("hf", {})
            parts = []
            if slope.get("slope") is not None:
                parts.append(
                    f"spectral slope α={_format_number(slope['slope'])} "
                    f"(natural [-4.0, -1.5])"
                )
            if peaks:
                parts.append(
                    f"periodic peak fraction={_format_number(peaks.get('peak_fraction'), 5)}, "
                    f"regular grid={peaks.get('is_regular_grid')}"
                )
            if anis:
                parts.append(
                    f"anisotropy CV={_format_number(anis.get('cv_anisotropy'))}"
                )
            if hf:
                parts.append(
                    f"HF fraction={_format_number(hf.get('hf_fraction'), 6)}"
                )
            return "; ".join(parts)

        if name == "noise_srm":
            prnu = features.get("prnu", {})
            srm = features.get("srm", {})
            uniformity = features.get("uniformity", {})
            spectrum = features.get("spectrum", {})
            parts = [
                f"PRNU residual variance={_format_number(prnu.get('variance'))}",
                f"SRM variance={_format_number(srm.get('variance'))}",
                f"patch uniformity relative MAD={_format_number(uniformity.get('mad_relative'))}",
                f"residual spectral peaks={spectrum.get('n_spectral_peaks', 0)}",
            ]
            return "; ".join(parts)

        if name == "dct":
            stats = features.get("dct_statistics", {})
            boundary = features.get("block_boundary", {})
            ela = features.get("ela", {})
            parts = [
                f"AC kurtosis={_format_number(stats.get('kurtosis'))}",
                f"boundary ratio={_format_number(boundary.get('boundary_ratio'))}",
                f"ELA score={_format_number(ela.get('ela_score'))}",
            ]
            sw = ela.get("sliding_window", {})
            if sw:
                parts.append(
                    f"ELA local anomaly fraction={_format_number(sw.get('anomaly_fraction'), 4)}"
                )
            return "; ".join(parts)

        if name == "exif":
            inconsistencies = features.get("inconsistencies") or []
            if not inconsistencies:
                source = features.get("metadata_source", "unknown")
                return f"no metadata inconsistencies detected (source: {source})"
            ordered = sorted(
                inconsistencies, key=lambda item: item.get("weight", 0.0), reverse=True
            )
            top = ordered[:3]
            text = "; ".join(
                f"{item.get('description')} (+{_format_number(item.get('weight'))})"
                for item in top
            )
            if len(ordered) > len(top):
                text += f"; +{len(ordered) - len(top)} more"
            return text

        if name == "deep_learning":
            probability = features.get("probability_synthetic")
            model = features.get("model", "deep learning model")
            if probability is not None:
                return f"{model} synthetic probability={_format_number(probability, 4)}"
            return model

    except Exception:
        # Explanation must never break the ensemble.
        pass

    return "no detailed summary available"


def _direction(score: Optional[float]) -> str:
    if score is None:
        return "no evidence"
    if score >= 0.60:
        return "leans synthetic"
    if score <= 0.40:
        return "leans real"
    return "inconclusive"


# ---------------------------------------------------------------------------
# Combination
# ---------------------------------------------------------------------------

def _normalize_results(
    results: dict[str, dict] | Iterable[dict],
) -> list[dict]:
    if isinstance(results, dict):
        items = list(results.values())
    else:
        items = list(results)
    return [r for r in items if isinstance(r, dict) and r.get("module")]


def combine_module_results(
    results: dict[str, dict] | Iterable[dict],
    assessment: Optional[dict] = None,
    thresholds: Optional[dict[str, float]] = None,
) -> dict:
    """
    Combines module results into an ensemble verdict.

    Args:
        results:    mapping module_name -> module result (or iterable of results).
        assessment: optional input_assessment output (used only for context;
                    module weights are carried in each module result).
        thresholds: optional verdict threshold overrides.
    """
    module_results = _normalize_results(results)
    active: list[tuple[dict, float]] = []

    breakdown: list[dict] = []
    warnings: list[str] = []

    for result in module_results:
        name = str(result.get("module"))
        for warning in result.get("warnings") or []:
            warnings.append(f"{name}: {warning}")

        enabled = bool(result.get("enabled"))
        score = result.get("score")
        confidence = result.get("confidence")
        base_weight = float(result.get("ensemble_weight") or 0.0)

        is_active = (
            enabled
            and score is not None
            and confidence is not None
            and base_weight > 0.0
        )
        entry = {
            "module": name,
            "enabled": enabled,
            "score": float(score) if score is not None else None,
            "confidence": float(confidence) if confidence is not None else None,
            "base_weight": round(base_weight, 6),
            "effective_weight": 0.0,
            "normalized_weight": 0.0,
            "contribution": 0.0,
            "summary": (
                _module_summary(name, result)
                if enabled
                else (result.get("warnings") or ["disabled"])[0]
            ),
        }

        if is_active:
            effective = base_weight * float(confidence)
            active.append((result, effective))
            entry["effective_weight"] = round(effective, 6)

        breakdown.append(entry)

    total_effective = sum(eff for _, eff in active)

    if not active or total_effective <= 0.0:
        return {
            "score": None,
            "verdict": "Uncertain",
            "confidence": 0.0,
            "agreement": 0.0,
            "mean_module_confidence": 0.0,
            "thresholds": dict(thresholds or VERDICT_THRESHOLDS),
            "module_breakdown": breakdown,
            "explanation": [
                "No active modules produced a usable score — verdict is Uncertain."
            ],
            "warnings": warnings + ["No active modules produced a usable score."],
        }

    weighted_scores = np.array(
        [float(result["score"]) for result, _ in active], dtype=np.float64
    )
    effective_weights = np.array([eff for _, eff in active], dtype=np.float64)
    confidences = np.array(
        [float(result["confidence"]) for result, _ in active], dtype=np.float64
    )
    normalized = effective_weights / total_effective

    aggregate_score = float(np.sum(weighted_scores * normalized))
    weighted_variance = float(
        np.sum(normalized * (weighted_scores - aggregate_score) ** 2)
    )
    weighted_std = float(np.sqrt(max(0.0, weighted_variance)))
    # Weighted std over scores in [0, 1] maxes at 0.5 -> map to [0, 1].
    agreement = float(np.clip(1.0 - 2.0 * weighted_std, 0.0, 1.0))
    mean_confidence = float(np.sum(confidences * normalized))
    overall_confidence = float(
        np.clip(mean_confidence * (0.5 + 0.5 * agreement), 0.0, 1.0)
    )

    verdict = verdict_for_score(aggregate_score, thresholds)

    # Fill in contributions in the breakdown.
    active_by_name: dict[str, tuple[float, float]] = {}
    for idx, (result, eff) in enumerate(active):
        active_by_name[str(result["module"])] = (float(normalized[idx]), eff)
    for entry in breakdown:
        if entry["module"] in active_by_name:
            norm_weight, _ = active_by_name[entry["module"]]
            entry["normalized_weight"] = round(norm_weight, 6)
            entry["contribution"] = round(
                float(entry["score"]) * norm_weight, 6
            )
            entry["direction"] = _direction(entry["score"])

    # Explanation: verdict line + per-module lines ordered by influence.
    explanation: list[str] = [
        (
            f"{verdict}: aggregate synthetic score {aggregate_score:.3f} "
            f"(thresholds: Real < {VERDICT_THRESHOLDS['real_max']:.2f}, "
            f"Likely Real < {VERDICT_THRESHOLDS['likely_real_max']:.2f}, "
            f"Uncertain {VERDICT_THRESHOLDS['likely_real_max']:.2f}-"
            f"{VERDICT_THRESHOLDS['uncertain_max']:.2f}, ...)"
        )
    ]
    ordered_active = sorted(
        zip(active, normalized), key=lambda item: item[1], reverse=True
    )
    for (result, _), norm_weight in ordered_active:
        name = str(result["module"])
        score = float(result["score"])
        confidence = float(result["confidence"])
        explanation.append(
            f"{name}: score {score:.3f} ({_direction(score)}), "
            f"confidence {confidence:.2f}, weight {norm_weight:.2f} — "
            f"{_module_summary(name, result)}"
        )

    return {
        "score": round(aggregate_score, 4),
        "verdict": verdict,
        "confidence": round(overall_confidence, 4),
        "agreement": round(agreement, 4),
        "mean_module_confidence": round(mean_confidence, 4),
        "thresholds": dict(thresholds or VERDICT_THRESHOLDS),
        "module_breakdown": breakdown,
        "explanation": explanation,
        "warnings": warnings,
    }


# Alias for readability in callers
combine = combine_module_results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="TrueFrame — Ensemble Layer (combine module JSON files)",
    )
    parser.add_argument("modules", nargs="+",
                        help="JSON files containing module results (one per file or list).")
    args = parser.parse_args()

    collected: list[dict] = []
    for path in args.modules:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, list):
            collected.extend(payload)
        else:
            collected.append(payload)

    print(json.dumps(combine_module_results(collected), indent=2, default=str))
