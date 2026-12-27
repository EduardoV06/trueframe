from __future__ import annotations

import pytest

from trueframe.pipeline.common import disabled_result, make_result
from trueframe.pipeline.ensemble import combine_module_results, verdict_for_score


@pytest.mark.parametrize(
    "score,expected",
    [
        (0.0, "Real"),
        (0.19, "Real"),
        (0.20, "Likely Real"),
        (0.39, "Likely Real"),
        (0.40, "Uncertain"),
        (0.50, "Uncertain"),
        (0.60, "Uncertain"),
        (0.61, "Likely Synthetic"),
        (0.80, "Likely Synthetic"),
        (0.81, "Synthetic"),
        (1.0, "Synthetic"),
    ],
)
def test_verdict_thresholds(score, expected):
    assert verdict_for_score(score) == expected


def test_weighted_combination_uses_confidence_and_renormalizes():
    results = {
        "fft": make_result(
            "fft", score=0.2, confidence=1.0, ensemble_weight=0.5,
            features={}, warnings=[],
        ),
        "noise_srm": make_result(
            "noise_srm", score=0.9, confidence=0.5, ensemble_weight=0.5,
            features={}, warnings=[],
        ),
        "deep_learning": disabled_result("deep_learning", "not available"),
    }
    combined = combine_module_results(results)
    # eff weights: fft 0.5, noise 0.25 -> score = (0.1 + 0.225) / 0.75
    assert combined["score"] == pytest.approx(0.4333, abs=1e-3)
    assert combined["verdict"] == "Uncertain"
    assert 0.0 <= combined["confidence"] <= 1.0
    breakdown = {entry["module"]: entry for entry in combined["module_breakdown"]}
    assert breakdown["fft"]["normalized_weight"] == pytest.approx(2 / 3, abs=1e-3)
    assert breakdown["noise_srm"]["normalized_weight"] == pytest.approx(1 / 3, abs=1e-3)
    assert breakdown["deep_learning"]["normalized_weight"] == 0.0
    assert breakdown["deep_learning"]["score"] is None
    assert any("fft" in line for line in combined["explanation"])
    assert any("deep_learning" in warning for warning in combined["warnings"])


def test_agreement_reduces_confidence():
    agreeing = combine_module_results({
        "fft": make_result("fft", score=0.8, confidence=0.9, ensemble_weight=0.5),
        "dct": make_result("dct", score=0.8, confidence=0.9, ensemble_weight=0.5),
    })
    disagreeing = combine_module_results({
        "fft": make_result("fft", score=0.1, confidence=0.9, ensemble_weight=0.5),
        "dct": make_result("dct", score=0.9, confidence=0.9, ensemble_weight=0.5),
    })
    assert agreeing["agreement"] > disagreeing["agreement"]
    assert agreeing["confidence"] > disagreeing["confidence"]
    assert disagreeing["verdict"] == "Uncertain"


def test_no_active_modules():
    combined = combine_module_results(
        {"fft": disabled_result("fft", "disabled")}
    )
    assert combined["score"] is None
    assert combined["verdict"] == "Uncertain"
    assert combined["confidence"] == 0.0
    assert combined["warnings"]


def test_accepts_list_of_results_and_zero_weight_skipped():
    combined = combine_module_results([
        make_result("fft", score=1.0, confidence=1.0, ensemble_weight=0.0),
        disabled_result("dct", "nope"),
    ])
    assert combined["score"] is None
