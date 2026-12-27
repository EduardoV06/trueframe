from __future__ import annotations

import os
from pathlib import Path

import pytest

from trueframe.analyzer import analyze_image
from trueframe.pipeline.exif_forensics import analyze_exif

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CANON = ROOT / "IMG_7191.JPG"
SAMPLE_IPHONE = ROOT / "IMG_8493.png"
SAMPLE_ARTIFICIAL = ROOT / "IMG_8563.PNG"

RUN_SAMPLES = os.environ.get("TRUEFRAME_RUN_SAMPLES", "").lower() in {"1", "true", "yes"}

pytestmark = pytest.mark.skipif(
    not RUN_SAMPLES,
    reason="Set TRUEFRAME_RUN_SAMPLES=1 to run verification against local sample images.",
)


@pytest.mark.skipif(not SAMPLE_CANON.is_file(), reason="Canon sample not present")
def test_canon_professional_sample_exif_is_clean():
    result = analyze_exif(image_path=str(SAMPLE_CANON))
    assert result["enabled"] is True
    assert result["score"] < 0.2


@pytest.mark.skipif(not SAMPLE_IPHONE.is_file(), reason="iPhone sample not present")
def test_iphone_sample_exif_is_clean():
    result = analyze_exif(image_path=str(SAMPLE_IPHONE))
    assert result["enabled"] is True
    assert result["score"] < 0.2


@pytest.mark.skipif(
    not (SAMPLE_CANON.is_file() and SAMPLE_IPHONE.is_file() and SAMPLE_ARTIFICIAL.is_file()),
    reason="Sample images not present",
)
def test_full_pipeline_on_samples():
    canon = analyze_image(SAMPLE_CANON)
    iphone = analyze_image(SAMPLE_IPHONE)
    artificial = analyze_image(SAMPLE_ARTIFICIAL)

    for report in (canon, iphone, artificial):
        assert report["verdict"] in {"Real", "Likely Real", "Uncertain",
                                     "Likely Synthetic", "Synthetic"}
        assert 0.0 <= report["score"] <= 1.0
        assert set(report["modules"]) == {
            "fft", "noise_srm", "dct", "exif", "deep_learning"
        }

    # EXIF should strongly separate the real camera samples from the
    # metadata-less artificial candidate (weak absence signal only).
    assert canon["modules"]["exif"]["score"] < 0.2
    assert iphone["modules"]["exif"]["score"] < 0.2
    assert artificial["modules"]["exif"]["score"] <= 0.2
