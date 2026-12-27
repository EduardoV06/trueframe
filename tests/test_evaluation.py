from __future__ import annotations

from pathlib import Path

import pytest

import trueframe.evaluation as evaluation


def test_collect_images_filters_and_sorts(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "b.jpg").write_bytes(b"x")
    (tmp_path / "a.PNG").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("ignore")
    (tmp_path / "sub" / "c.webp").write_bytes(b"x")

    files = evaluation.collect_images(tmp_path)
    assert [p.name for p in files] == ["a.PNG", "b.jpg", "c.webp"]
    assert len(evaluation.collect_images(tmp_path, limit=2)) == 2


def test_evaluate_samples_aggregates_overall_and_modules(monkeypatch, tmp_path):
    calls = []

    def fake_analyze(path, **kwargs):
        calls.append(path)
        name = Path(path).name
        if name.startswith("real"):
            score = 0.2
        elif name.startswith("synth"):
            score = 0.8
        else:
            raise RuntimeError("corrupt image")
        return {
            "verdict": "Likely Synthetic" if score >= 0.6 else "Likely Real",
            "score": score,
            "confidence": 0.8,
            "modules": {
                "fft": {"enabled": True, "score": score, "confidence": 0.8,
                        "ensemble_weight": 0.5},
                "dct": {"enabled": True, "score": 0.9, "confidence": 0.8,
                        "ensemble_weight": 0.5},
            },
        }

    monkeypatch.setattr("trueframe.analyzer.analyze_image", fake_analyze)

    samples = [
        (tmp_path / "real_1.jpg", 0),
        (tmp_path / "real_2.jpg", 0),
        (tmp_path / "synth_1.jpg", 1),
        (tmp_path / "synth_2.jpg", 1),
        (tmp_path / "bad.jpg", 1),
    ]
    result = evaluation.evaluate_samples(samples, analyze_kwargs={"device": "cpu"})

    assert len(calls) == 5
    assert result["n_errors"] == 1
    assert result["overall"]["auc_roc"] == 1.0
    assert result["overall"]["accuracy"] == 1.0
    assert result["per_module"]["fft"]["auc_roc"] == 1.0
    # dct always predicts synthetic -> AUC 0.5 (all ties across classes).
    assert result["per_module"]["dct"]["auc_roc"] == pytest.approx(0.5)
    assert result["label_meaning"] == {"0": "real", "1": "synthetic"}
