from __future__ import annotations

from PIL import Image, PngImagePlugin

from trueframe.pipeline.exif_forensics import (
    _expected_crop_factor,
    _score_metadata,
    analyze_exif,
    extract_metadata,
)


def _info(source: str = "exiftool"):
    return {
        "exiftool_available": source == "exiftool",
        "source": source,
        "exiftool_error": None,
    }


def _base_canon_metadata() -> dict:
    return {
        "IFD0:Make": "Canon",
        "IFD0:Model": "Canon EOS 6D Mark II",
        "IFD0:Software": "Adobe Photoshop Lightroom Classic 14.3.1 (Macintosh)",
        "ExifIFD:DateTimeOriginal": "2025:09:22 11:52:18",
        "ExifIFD:ExposureTime": "1/1600",
        "ExifIFD:FNumber": 2.8,
        "ExifIFD:ISO": 100,
        "ExifIFD:FocalLength": "105.0 mm",
        "ExifIFD:LensModel": "EF70-200mm f/2.8L USM",
        "ExifIFD:SerialNumber": "512053000014",
        "XMP-aux:SerialNumber": "512053000014",
        "XMP-xmp:CreatorTool": "Adobe Photoshop Lightroom Classic 14.3.1 (Macintosh)",
        "XMP-xmpMM:HistorySoftwareAgent": "Adobe Photoshop Lightroom Classic 14.3.1 (Macintosh)",
        "XMP-xmpMM:PreservedFileName": "_MG_6917.JPG",
        "XMP-crs:ProcessVersion": "15.4",
        "Canon:ShutterCount": 2000,
    }


def test_clean_canon_metadata_scores_low():
    analysis = _score_metadata(_base_canon_metadata(), _info())
    assert analysis["score"] < 0.1
    assert analysis["inconsistencies"] == []
    assert analysis["confidence"] == 1.0


def test_ai_generator_in_png_parameters_is_decisive():
    flat = {
        "PNG:Parameters": (
            "a cat, Steps: 20, Sampler: Euler a, CFG scale: 7, Seed: 12345, "
            "Model hash: abc"
        ),
        "IFD0:Make": "Nikon",
    }
    analysis = _score_metadata(flat, _info("pillow"))
    assert analysis["score"] >= 0.95
    ids = [item["id"] for item in analysis["inconsistencies"]]
    assert "ai_generator_png_parameters" in ids
    # Even if the prompt has no explicit generator keyword, SD markers flag it.
    assert analysis["layer_scores"]["software_chain"] == 0.95


def test_ai_generator_in_software_string():
    flat = {"IFD0:Software": "Stable Diffusion WebUI 1.10", "IFD0:Make": "Canon"}
    analysis = _score_metadata(flat, _info("pillow"))
    assert analysis["score"] >= 0.9
    assert any(i["id"] == "ai_generator_string" for i in analysis["inconsistencies"])


def test_lightroom_export_without_maker_notes_not_penalized():
    flat = _base_canon_metadata()
    flat.pop("Canon:ShutterCount")
    analysis = _score_metadata(flat, _info())
    ids = [i["id"] for i in analysis["inconsistencies"]]
    assert "maker_notes_absent" not in ids
    assert analysis["checks"]["maker_notes_stripped_by_editor"] is True
    assert analysis["score"] == 0.0


def test_small_timestamp_skew_tolerated():
    flat = _base_canon_metadata()
    flat["IFD0:DateTime"] = "2025:09:21 12:16:15"
    analysis = _score_metadata(flat, _info())
    ids = [i["id"] for i in analysis["inconsistencies"]]
    assert "timestamp_order_violation" not in ids
    assert analysis["checks"]["timestamp_skew_ignored_hours"] > 0


def test_timestamp_order_violation():
    flat = {
        "IFD0:Make": "Canon",
        "IFD0:Model": "Canon EOS R5",
        "IFD0:DateTime": "2020:01:01 10:00:00",
        "ExifIFD:DateTimeOriginal": "2025:09:22 11:52:18",
        "ExifIFD:DateTimeDigitized": "2025:09:22 11:52:18",
        "ExifIFD:ExposureTime": "1/100",
        "ExifIFD:FNumber": 4,
        "ExifIFD:ISO": 200,
        "ExifIFD:FocalLength": "50.0 mm",
    }
    analysis = _score_metadata(flat, _info("pillow"))
    ids = [i["id"] for i in analysis["inconsistencies"]]
    assert "timestamp_order_violation" in ids
    assert analysis["layer_scores"]["physical_consistency"] >= 0.4


def test_exposure_equation_violation():
    # f/22 at 1/8000s ISO 100 -> LightValue ~21.9, beyond [-6, 18].
    flat = {
        "IFD0:Make": "Nikon",
        "IFD0:Model": "NIKON D850",
        "ExifIFD:DateTimeOriginal": "2024:01:01 12:00:00",
        "ExifIFD:ExposureTime": "1/8000",
        "ExifIFD:FNumber": 22,
        "ExifIFD:ISO": 100,
        "ExifIFD:FocalLength": "50.0 mm",
    }
    analysis = _score_metadata(flat, _info("pillow"))
    ids = [i["id"] for i in analysis["inconsistencies"]]
    assert "exposure_equation_violation" in ids
    assert analysis["checks"]["light_value"] > 18


def test_crop_factor_mismatch_and_expected_factors():
    assert _expected_crop_factor("Canon", "Canon EOS 6D Mark II") == 1.0
    assert _expected_crop_factor("Canon", "Canon EOS 90D") == 1.6
    assert _expected_crop_factor("Nikon", "NIKON D3500") == 1.5
    assert _expected_crop_factor("Apple", "iPhone 14 Pro Max") is None

    flat = {
        "IFD0:Make": "Nikon",
        "IFD0:Model": "NIKON D3500",
        "ExifIFD:FocalLength": "35.0 mm",
        "ExifIFD:FocalLengthIn35mmFormat": "35 mm",
        "ExifIFD:DateTimeOriginal": "2024:01:01 12:00:00",
        "ExifIFD:ExposureTime": "1/100",
        "ExifIFD:FNumber": 5.6,
        "ExifIFD:ISO": 200,
    }
    analysis = _score_metadata(flat, _info("pillow"))
    ids = [i["id"] for i in analysis["inconsistencies"]]
    assert "crop_factor_mismatch" in ids
    assert analysis["checks"]["observed_crop_factor"] == 1.0
    assert analysis["checks"]["expected_crop_factor"] == 1.5


def test_lens_focal_mismatch():
    flat = {
        "IFD0:Make": "Canon",
        "IFD0:Model": "Canon EOS R5",
        "ExifIFD:FocalLength": "24.0 mm",
        "ExifIFD:LensModel": "RF70-200mm F2.8 L IS USM",
        "ExifIFD:ExposureTime": "1/100",
        "ExifIFD:FNumber": 4,
        "ExifIFD:ISO": 100,
        "ExifIFD:DateTimeOriginal": "2024:01:01 12:00:00",
    }
    analysis = _score_metadata(flat, _info("pillow"))
    ids = [i["id"] for i in analysis["inconsistencies"]]
    assert "lens_focal_mismatch" in ids


def test_serial_mismatch_requires_exiftool():
    flat = _base_canon_metadata()
    flat["XMP-aux:SerialNumber"] = "999999999999"
    analysis = _score_metadata(flat, _info())
    ids = [i["id"] for i in analysis["inconsistencies"]]
    assert "serial_number_mismatch" in ids


def test_missing_metadata_is_weak_signal_not_high_score():
    analysis = _score_metadata({}, _info("none"))
    ids = [i["id"] for i in analysis["inconsistencies"]]
    assert "no_camera_fields" in ids
    assert analysis["score"] == 0.15
    assert analysis["confidence"] <= 0.55


def test_preserved_filename_mismatch():
    flat = _base_canon_metadata()
    flat["XMP-xmpMM:PreservedFileName"] = "8f14e45f-ceea-467a-9e3a-1b2c3d4e5f60.png"
    analysis = _score_metadata(flat, _info())
    ids = [i["id"] for i in analysis["inconsistencies"]]
    assert "preserved_filename_mismatch" in ids


def test_png_text_parameters_detected_exiftool_and_pillow(tmp_path):
    img = Image.new("RGB", (64, 64), color=(128, 128, 128))
    info = PngImagePlugin.PngInfo()
    info.add_text(
        "parameters",
        "a landscape, Steps: 30, Sampler: DPM++ 2M, CFG scale: 7, Seed: 42",
    )
    path = tmp_path / "sd.png"
    img.save(path, format="PNG", pnginfo=info)

    with Image.open(path) as opened:
        opened.load()
        flat, meta_info = extract_metadata(image=opened)
        keys = {key.lower() for key in flat}
        assert "png:parameters" in keys
        result = analyze_exif(opened)
        assert result["enabled"] is True
        if meta_info["source"] == "exiftool":
            assert result["score"] >= 0.95

        # In-memory copy has no filename/.format: force the Pillow path.
        copy = opened.copy()
    flat_copy, meta_info_copy = extract_metadata(image=copy)
    assert meta_info_copy["source"] == "pillow"
    assert any(key.lower() == "png:parameters" for key in flat_copy)
    result_copy = analyze_exif(copy)
    assert result_copy["score"] >= 0.95
    assert result_copy["features"]["metadata_source"] == "pillow"
    assert any(
        item["id"] == "ai_generator_png_parameters"
        for item in result_copy["features"]["inconsistencies"]
    )


def test_exif_disabled_by_assessment():
    assessment = {
        "active_modules": [],
        "module_weights": {"exif": 0.0},
    }
    result = analyze_exif(Image.new("RGB", (32, 32)), assessment=assessment)
    assert result["enabled"] is False
    assert result["score"] is None
