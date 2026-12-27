from __future__ import annotations

from PIL import Image

from trueframe.pipeline.common import (
    MODULE_RESULT_KEYS,
    detect_chroma_subsampling,
    disabled_result,
    estimate_jpeg_qfactor,
    extract_exif,
    get_image_format,
    is_jpeg,
    make_result,
)


def test_jpeg_qfactor_from_quantization_table(photo_jpeg):
    with Image.open(photo_jpeg) as img:
        q = estimate_jpeg_qfactor(img)
        assert q is not None
        assert 88 <= q <= 92
        assert is_jpeg(img)
        assert get_image_format(img) == "JPEG"


def test_png_has_no_fabricated_qfactor(photo_png):
    with Image.open(photo_png) as img:
        assert estimate_jpeg_qfactor(img) is None
        assert get_image_format(img) == "PNG"
        assert not is_jpeg(img)


def test_qfactor_none_for_converted_in_memory_image(photo_jpeg):
    with Image.open(photo_jpeg) as img:
        converted = img.convert("RGB")
        # Conversion strips the quantization table; must not fabricate a Q value.
        assert estimate_jpeg_qfactor(converted) is None


def test_chroma_subsampling_lossless_vs_jpeg(photo_png, photo_jpeg):
    with Image.open(photo_png) as img:
        chroma = detect_chroma_subsampling(img)
        assert chroma["scheme"] == "lossless"
        assert chroma["noise_reliable"] is True
    with Image.open(photo_jpeg) as img:
        chroma = detect_chroma_subsampling(img)
        assert chroma["scheme"] in {"4:4:4", "4:2:2", "4:2:0", "unknown"}


def test_extract_exif_returns_dict(photo_png):
    with Image.open(photo_png) as img:
        assert extract_exif(img) == {}


def test_module_result_contract():
    result = make_result("demo", score=0.4, confidence=0.8, ensemble_weight=0.5)
    assert tuple(result.keys()) == MODULE_RESULT_KEYS
    assert result["enabled"] is True
    assert result["score"] == 0.4

    disabled = disabled_result("demo", "not applicable")
    assert disabled["enabled"] is False
    assert disabled["score"] is None
    assert disabled["confidence"] is None
    assert disabled["ensemble_weight"] == 0.0
    assert disabled["warnings"] == ["not applicable"]
    # score clipping
    assert make_result("demo", score=1.7, confidence=-0.2)["score"] == 1.0
    assert make_result("demo", score=1.7, confidence=-0.2)["confidence"] == 0.0
