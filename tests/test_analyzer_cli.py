from __future__ import annotations

import json

import pytest

from trueframe.analyzer import analyze_image, serialize_report
from trueframe.cli import main
from trueframe.config import VERDICTS
from trueframe.evaluation import binary_metrics, roc_auc_score


def test_analyze_image_end_to_end(photo_jpeg, tmp_path):
    missing_models = tmp_path / "no_models"
    report = analyze_image(photo_jpeg, models_dir=missing_models)

    assert report["file"] == "photo.jpg"
    assert report["verdict"] in VERDICTS
    assert 0.0 <= report["score"] <= 1.0
    assert 0.0 <= report["confidence"] <= 1.0
    assert set(report["modules"]) == {
        "fft", "noise_srm", "dct", "exif", "deep_learning"
    }
    assert report["input"]["format"] == "JPEG"
    assert report["input_assessment"]["jpeg_qfactor"] is not None
    assert report["explanation"]
    assert isinstance(report["warnings"], list)
    # Missing quality models should be surfaced, not silently ignored.
    assert any("BRISQUE" in warning for warning in report["warnings"])

    serialized = serialize_report(report)
    text = json.dumps(serialized, ensure_ascii=False)
    assert "verdict" in json.loads(text)
    for module in serialized["modules"].values():
        assert module["visualizations"] == {}


def test_analyze_in_memory_image_never_uses_disk(tmp_path, photo_image):
    before = set(tmp_path.iterdir())
    report = analyze_image(photo_image)
    after = set(tmp_path.iterdir())
    assert before == after
    assert report["file"] == "<in-memory>"
    assert report["verdict"] in VERDICTS


def test_analyze_image_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        analyze_image(tmp_path / "missing.jpg")
    with pytest.raises(NotImplementedError):
        analyze_image("https://example.com/image.jpg")


def test_cli_human_and_report_output(photo_png, tmp_path, capsys):
    missing_models = tmp_path / "no_models"

    rc = main(["analyze", photo_png, "--models-dir", str(missing_models)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Verdict:" in out
    assert "Modules:" in out
    assert "Why:" in out

    rc = main([
        "analyze", photo_png, "--report", "--models-dir", str(missing_models)
    ])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["verdict"] in VERDICTS
    assert payload["modules"]["fft"]["enabled"] is True
    assert payload["modules"]["fft"]["visualizations"] == {}


def test_cli_no_dl_flag(photo_png, tmp_path, capsys):
    missing_models = tmp_path / "no_models"
    rc = main([
        "analyze", photo_png, "--report", "--no-dl",
        "--models-dir", str(missing_models),
    ])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    dl = payload["modules"]["deep_learning"]
    assert dl["enabled"] is False
    assert dl["score"] is None
    assert any("disabled" in warning.lower() for warning in dl["warnings"])


def test_cli_missing_file_returns_error_code(tmp_path, capsys):
    rc = main(["analyze", str(tmp_path / "missing.png")])
    assert rc == 2
    assert "not found" in capsys.readouterr().err.lower()


def test_evaluation_metrics():
    assert roc_auc_score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc_score([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert roc_auc_score([0, 1], [0.5, 0.5]) == pytest.approx(0.5)
    assert roc_auc_score([0, 0], [0.1, 0.2]) is None

    metrics = binary_metrics([0, 0, 1, 1], [0.1, 0.4, 0.7, 0.9], threshold=0.5)
    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["confusion_matrix"] == {"tp": 2, "fp": 0, "tn": 2, "fn": 0}
    assert metrics["auc_roc"] == 1.0

    with_none = binary_metrics([0, 1], [None, 0.8])
    assert with_none["n"] == 1
    assert with_none["n_excluded"] == 1
