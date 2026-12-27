from __future__ import annotations

import importlib

from PIL import Image

from trueframe.config import PHASE1_MODULES
from trueframe.pipeline.common import MODULE_RESULT_KEYS
from trueframe.pipeline.dct_analysis import analyze_dct
from trueframe.pipeline.deep_learning import analyze_deep_learning
from trueframe.pipeline.exif_forensics import analyze_exif
from trueframe.pipeline.fft_analysis import analyze_fft
from trueframe.pipeline.input_assessment import assess_input, brisque_score
from trueframe.pipeline.noise_analysis import analyze_noise


def test_package_import_works():
    # Regression: input_assessment used to fail on top-level `import brisque_libsvm`.
    module = importlib.import_module("trueframe.pipeline.input_assessment")
    assert hasattr(module, "assess_input")


def test_brisque_module_loader_finds_implementation():
    from trueframe.pipeline.input_assessment import _load_brisque_module

    assert _load_brisque_module() is not None


def test_brisque_heuristic_range(photo_image):
    gray = __import__("numpy").asarray(photo_image.convert("L"), dtype="float64")
    score = brisque_score(gray)
    assert 0.0 <= score <= 100.0


def test_assess_input_png_and_jpeg(photo_png, photo_jpeg):
    with Image.open(photo_png) as img:
        png = assess_input(img)
    assert png["format"] == "PNG"
    assert png["jpeg_qfactor"] is None
    assert png["is_jpeg"] is False
    assert png["active_modules"] == [
        m for m in PHASE1_MODULES if m in png["active_modules"]
    ]
    active_weights = [
        png["module_weights"][m] for m in png["active_modules"]
    ]
    assert abs(sum(active_weights) - 1.0) < 0.02
    for m in png["disabled_modules"]:
        assert png["module_weights"][m] == 0.0

    with Image.open(photo_jpeg) as img:
        jpg = assess_input(img)
    assert jpg["format"] == "JPEG"
    assert jpg["jpeg_qfactor"] is not None
    assert jpg["is_jpeg"] is True
    assert set(jpg["module_weights"]) == set(PHASE1_MODULES)


def test_each_module_contract_on_photo(photo_image):
    calls = [
        ("fft", lambda: analyze_fft(photo_image)),
        ("noise_srm", lambda: analyze_noise(photo_image)),
        ("dct", lambda: analyze_dct(photo_image)),
        ("exif", lambda: analyze_exif(photo_image)),
    ]
    for module_name, call in calls:
        result = call()
        assert tuple(result.keys()) == MODULE_RESULT_KEYS
        assert result["module"] == module_name
        assert result["enabled"] is True
        assert result["score"] is not None and 0.0 <= result["score"] <= 1.0
        assert result["confidence"] is not None
        assert 0.0 <= result["confidence"] <= 1.0
        assert isinstance(result["features"], dict)
        assert isinstance(result["warnings"], list)


def test_deep_learning_graceful_without_weights(photo_image, tmp_path):
    result = analyze_deep_learning(
        photo_image, model_path=tmp_path / "missing.pt"
    )
    assert tuple(result.keys()) == MODULE_RESULT_KEYS
    assert result["module"] == "deep_learning"
    if not result["enabled"]:
        assert result["score"] is None
        assert result["confidence"] is None
        assert result["warnings"]


def test_modules_disabled_by_assessment(photo_image):
    assessment = {
        "active_modules": [],
        "module_weights": {m: 0.0 for m in PHASE1_MODULES},
        "jpeg_qfactor": None,
    }
    calls = [
        ("fft", analyze_fft),
        ("noise_srm", analyze_noise),
        ("dct", analyze_dct),
        ("exif", analyze_exif),
        ("deep_learning", analyze_deep_learning),
    ]
    for name, func in calls:
        result = func(photo_image, assessment=assessment)
        assert tuple(result.keys()) == MODULE_RESULT_KEYS
        assert result["module"] == name
        assert result["enabled"] is False
        assert result["score"] is None
        assert result["confidence"] is None
        assert result["ensemble_weight"] == 0.0
        assert result["warnings"]
