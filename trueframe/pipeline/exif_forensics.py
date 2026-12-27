# trueframe/pipeline/exif_forensics.py
#
# EXIF Forensics Module
# ---------------------
# Evaluates metadata presence, internal physical consistency and the software /
# provenance chain. Uses ExifTool when available (full metadata tree: EXIF,
# XMP, IPTC, ICC, Maker Notes, PNG chunks) and falls back to Pillow otherwise.
#
# Design principles (see exif_guidelines_v2.md):
#   - EXIF proves innocence, not guilt: absence is a weak signal because social
#     networks strip metadata; internal contradictions are much stronger.
#   - Scores accumulate additively with saturation into [0.0, 1.0]
#     (0.0 = real, 1.0 = synthetic).
#   - Sub-scores per layer are exposed for the ensemble / explainability.
#
# Output contract (Ensemble Layer):
#   {
#     'module':          'exif',
#     'enabled':         bool,
#     'score':           float,   # 0.0 = real, 1.0 = synthetic
#     'confidence':      float,
#     'ensemble_weight': float,
#     'features':        dict,
#     'visualizations':  dict,
#     'warnings':        list[str],
#   }
#
# Dependencies: Pillow; optional system binary `exiftool` (recommended).

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from datetime import datetime, timedelta
from typing import Any, Optional

from PIL import ExifTags, Image

try:
    from .common import disabled_result, get_image_format, make_result
except ImportError:  # direct script execution
    from common import disabled_result, get_image_format, make_result  # type: ignore[no-redef]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EXIFTOOL_TIMEOUT_SECONDS = 30

# Real-world clock/timezone skew tolerance for timestamp ordering checks.
# (A real Canon Lightroom export has ModifyDate ~23.6h before DateTimeOriginal,
# likely due to camera clock/timezone; only larger gaps are treated as
# timestamp-order violations.)
TIMESTAMP_SKEW_TOLERANCE = timedelta(hours=26)

# Editing/export software that commonly strips Maker Notes / camera-private
# blocks while leaving Make/Model intact. Maker Notes absence is not penalized
# when one of these is declared.
EDITING_SOFTWARE_RE = re.compile(
    r"lightroom|photoshop|camera raw|gimp|darktable|capture one|affinity|"
    r"pixelmator|paintshop|acdsee|snapseed|vsco|picasa|picsart|canva|topaz|"
    r"dxo|on1|luminar|rawtherapee|digikam|imagemagick|graphicsmagick",
    re.IGNORECASE,
)

# AI generator strings. Matched case-insensitively against software-like
# metadata fields (Software, CreatorTool, XMP history, PNG text chunks, ...).
AI_GENERATOR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("stable diffusion", re.compile(r"stable[\s_-]?diffusion", re.IGNORECASE)),
    ("sdxl", re.compile(r"\bsdxl\b", re.IGNORECASE)),
    ("midjourney", re.compile(r"\bmidjourney\b", re.IGNORECASE)),
    ("dall-e", re.compile(r"\bdall[\s·._-]?e\b", re.IGNORECASE)),
    ("openai", re.compile(r"\bopenai\b", re.IGNORECASE)),
    ("chatgpt", re.compile(r"\bchatgpt\b", re.IGNORECASE)),
    ("gpt-image", re.compile(r"\bgpt-image\b", re.IGNORECASE)),
    ("adobe firefly", re.compile(r"\badobe\s+firefly\b|\bfirefly\b", re.IGNORECASE)),
    ("nano banana", re.compile(r"nano[\s_-]?banana", re.IGNORECASE)),
    ("gemini", re.compile(r"\bgemini\b", re.IGNORECASE)),
    ("imagen", re.compile(r"\bimagen\s*\d*\b", re.IGNORECASE)),
    ("flux", re.compile(r"\bflux[\s._-]?(?:1|pro|dev|schnell)\b|\bblack forest labs\b",
                        re.IGNORECASE)),
    ("comfyui", re.compile(r"\bcomfyui\b", re.IGNORECASE)),
    ("automatic1111", re.compile(r"automatic1111", re.IGNORECASE)),
    ("invokeai", re.compile(r"\binvokeai\b", re.IGNORECASE)),
    ("leonardo", re.compile(r"\bleonardo\.?ai\b", re.IGNORECASE)),
    ("playground ai", re.compile(r"playground\s*ai", re.IGNORECASE)),
    ("ideogram", re.compile(r"\bideogram\b", re.IGNORECASE)),
    ("recraft", re.compile(r"\brecraft\b", re.IGNORECASE)),
    ("krea", re.compile(r"\bkrea\.ai\b", re.IGNORECASE)),
    ("sora", re.compile(r"\bsora\b", re.IGNORECASE)),
    ("runway", re.compile(r"\brunway\s*(?:ml|gen)", re.IGNORECASE)),
    ("novelai", re.compile(r"\bnovelai\b", re.IGNORECASE)),
    ("dreamstudio", re.compile(r"\bdreamstudio\b", re.IGNORECASE)),
    ("fooocus", re.compile(r"\bfooocus\b", re.IGNORECASE)),
    ("civitai", re.compile(r"\bcivitai\b", re.IGNORECASE)),
)

# Stable Diffusion / Automatic1111 PNG tEXt param block markers.
PNG_SD_PARAM_INDICATORS = (
    "Steps:",
    "Sampler:",
    "CFG scale:",
    "Seed:",
    "Model hash:",
)

# Software-like metadata tags scanned for generator strings.
SOFTWARE_LIKE_TAGS = {
    "software",
    "processingsoftware",
    "creatortool",
    "historysoftwareagent",
    "description",
    "comment",
    "parameters",
    "usercomment",
    "title",
    "artist",
    "credit",
    "raw",  # raw XMP blob (Pillow fallback)
}

# Camera naming conventions for XMP-xmpMM:PreservedFileName.
CAMERA_FILENAME_PATTERNS = (
    re.compile(r"^_?MG_\d{3,5}\.(?:jpe?g|cr2|cr3|png|heic|tiff?)$", re.IGNORECASE),   # Canon
    re.compile(r"^_?DSC[FNE_]?\d{3,5}\.(?:jpe?g|nef|arw|png|tiff?)$", re.IGNORECASE),  # Nikon/Sony/Fuji
    re.compile(r"^(?:IMG|DSC|PXL|VID|GOPR|GOPRO|DJI)[_\d]*\d{3,6}\."
               r"(?:jpe?g|png|heic|heif|dng|mp4|mov)$", re.IGNORECASE),               # Apple/DJI/Pixel
    re.compile(r"^G\d{3}\d{4}\.(?:jpe?g|png)$", re.IGNORECASE),                        # GoPro
    re.compile(r"^[A-Za-z0-9_-]*\d{4,}[A-Za-z0-9_-]*\."
               r"(?:jpe?g|png|heic|heif|nef|cr2|cr3|arw|raf|dng|tiff?)$", re.IGNORECASE),
)

# Lightroom Classic major version -> release year (used for anachronism check).
LIGHTROOM_CLASSIC_RELEASE_YEAR = {
    7: 2017,
    8: 2018,
    9: 2019,
    10: 2020,
    11: 2021,
    12: 2022,
    13: 2023,
    14: 2024,
    15: 2025,
}

# Camera manufacturer -> ExifTool maker-note group name.
MAKER_NOTE_GROUPS = {
    "canon": "canon",
    "nikon": "nikon",
    "sony": "sony",
    "fujifilm": "fujifilm",
    "olympus": "olympus",
    "om digital solutions": "olympus",
    "panasonic": "panasonic",
    "apple": "apple",
    "pentax": "pentax",
    "leica": "leica",
    "samsung": "samsung",
}

# Weights from the revised score architecture (exif_guidelines_v2.md).
WEIGHTS = {
    "ai_generator_png_parameters": 0.95,
    "ai_generator_string": 0.90,
    "timestamp_order_violation": 0.40,
    "timestamp_digitized_before_original": 0.25,
    "serial_number_mismatch": 0.35,
    "exposure_equation_violation": 0.35,
    "crop_factor_mismatch": 0.30,
    "lens_focal_mismatch": 0.30,
    "software_anachronism": 0.30,
    "preserved_filename_mismatch": 0.20,
    "maker_notes_absent": 0.20,
    "xmp_crs_absent_with_lightroom": 0.15,
    "selective_field_absence": 0.20,
    "no_camera_fields": 0.15,
    "suspicious_completeness": 0.08,
}


# ---------------------------------------------------------------------------
# Metadata loading
# ---------------------------------------------------------------------------

def exiftool_available() -> bool:
    return shutil.which("exiftool") is not None


def _flatten_exiftool_grouped(grouped: dict) -> dict:
    """Flattens ExifTool `-g1 -j` output into 'Group:Tag' -> value pairs."""
    flat: dict[str, Any] = {}
    for group, fields in grouped.items():
        if isinstance(fields, dict):
            for tag, value in fields.items():
                flat[f"{group}:{tag}"] = value
        elif group != "SourceFile":
            flat[group] = fields
    return flat


def _run_exiftool(image_path: str) -> tuple[Optional[dict], Optional[str]]:
    if not exiftool_available():
        return None, "exiftool not found in PATH"
    try:
        result = subprocess.run(
            ["exiftool", "-j", "-a", "-u", "-g1", "--", image_path],
            capture_output=True,
            text=True,
            check=True,
            timeout=EXIFTOOL_TIMEOUT_SECONDS,
        )
        payload = json.loads(result.stdout)
        if not payload or not isinstance(payload, list):
            return None, "empty ExifTool output"
        return _flatten_exiftool_grouped(payload[0]), None
    except FileNotFoundError:
        return None, "exiftool not found in PATH"
    except subprocess.TimeoutExpired:
        return None, f"exiftool timed out after {EXIFTOOL_TIMEOUT_SECONDS}s"
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip().splitlines()
        detail = stderr[-1] if stderr else f"exit code {exc.returncode}"
        return None, f"exiftool failed: {detail}"
    except Exception as exc:  # malformed JSON, etc.
        return None, f"exiftool error: {exc}"


def _pillow_metadata(image: Image.Image) -> dict:
    """Builds a flat metadata dict using Pillow only (limited fallback)."""
    flat: dict[str, Any] = {}

    try:
        exif = image.getexif()
    except Exception:
        exif = None

    if exif:
        for key, value in exif.items():
            flat[f"IFD0:{ExifTags.TAGS.get(key, key)}"] = value
        # Exif IFD (0x8769) and GPS IFD (0x8825)
        try:
            exif_ifd = exif.get_ifd(0x8769)
            for key, value in exif_ifd.items():
                flat[f"ExifIFD:{ExifTags.TAGS.get(key, key)}"] = value
        except Exception:
            pass
        try:
            gps_ifd = exif.get_ifd(0x8825)
            for key, value in gps_ifd.items():
                flat[f"GPS:{ExifTags.GPSTAGS.get(key, key)}"] = value
        except Exception:
            pass

    info = getattr(image, "info", {}) or {}
    fmt = get_image_format(image)

    # PNG tEXt / iTXt chunks (Pillow exposes them via .text; .copy() loses it
    # but image.info still holds the text keys)
    text = getattr(image, "text", None)
    if isinstance(text, dict):
        for key, value in text.items():
            if isinstance(value, str):
                flat[f"PNG:{key}"] = value

    # Remaining simple text metadata in image.info (PNG chunks etc.)
    skip_info_keys = {
        "xmp", "XML:com.adobe.xmp", "exif", "icc_profile", "photoshop",
        "adobe", "adobe_transform", "dpi", "jfif", "jfif_version",
        "jfif_unit", "jfif_density", "progressive", "progression",
    }
    for key, value in info.items():
        if key.lower() in skip_info_keys or not isinstance(value, str):
            continue
        # PIL copies / in-memory images may not carry `.format`; the Stable
        # Diffusion `parameters` key is a PNG tEXt convention regardless.
        is_png_text = fmt == "PNG" or key.lower() == "parameters"
        prefixed = f"PNG:{key}" if is_png_text else f"Info:{key}"
        flat.setdefault(prefixed, value)

    # Raw XMP blob, if embedded (scanned for generator strings; no XMP parsing)
    for key in ("xmp", "XML:com.adobe.xmp"):
        raw = info.get(key)
        if not raw:
            continue
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8", "ignore")
        if isinstance(raw, str):
            flat["XMP:raw"] = raw
            break

    return flat


def extract_metadata(
    image: Optional[Image.Image] = None,
    image_path: Optional[str] = None,
) -> tuple[dict, dict]:
    """
    Loads metadata from a file path (ExifTool preferred, Pillow fallback) or
    from an in-memory PIL image (Pillow only — never writes temporary files).

    Returns (flat_metadata, info) where info records the source and errors.
    """
    info: dict[str, Any] = {
        "exiftool_available": exiftool_available(),
        "source": "none",
        "exiftool_error": None,
    }

    path = image_path
    if path is None and image is not None:
        candidate = getattr(image, "filename", None)
        if candidate and os.path.isfile(candidate):
            path = candidate

    flat: dict = {}
    if path and os.path.isfile(path):
        flat_exif, error = _run_exiftool(path)
        if flat_exif is not None:
            info["source"] = "exiftool"
            return flat_exif, info
        info["exiftool_error"] = error

    if image is not None:
        flat = _pillow_metadata(image)
        if flat:
            info["source"] = "pillow"
    return flat, info


# ---------------------------------------------------------------------------
# Tag lookup helpers
# ---------------------------------------------------------------------------

def _tag_rows(flat: dict) -> list[tuple[str, str, str, Any]]:
    """Returns (full_key_lower, group_lower, tag_lower, value) rows."""
    rows = []
    for key, value in flat.items():
        lower = str(key).lower()
        if ":" in lower:
            group, tag = lower.split(":", 1)
        else:
            group, tag = "", lower
        rows.append((lower, group, tag, value))
    return rows


def _values(
    rows: list[tuple[str, str, str, Any]],
    tags: set[str] | tuple[str, ...] | str,
    groups: Optional[set[str] | tuple[str, ...] | str] = None,
) -> list[tuple[str, Any]]:
    """Finds (full_key, value) pairs matching any tag name and optional groups."""
    if isinstance(tags, str):
        tags = {tags}
    tag_set = {t.lower() for t in tags}
    group_set = None
    if groups is not None:
        group_set = {groups.lower()} if isinstance(groups, str) else {g.lower() for g in groups}

    out = []
    for lower, group, tag, value in rows:
        if tag not in tag_set:
            continue
        if group_set is not None and group not in group_set:
            continue
        if value is None or value == "" or value == []:
            continue
        out.append((lower, value))
    return out


def _first(
    rows: list[tuple[str, str, str, Any]],
    tags: set[str] | tuple[str, ...] | str,
    groups: Optional[set[str] | tuple[str, ...] | str] = None,
) -> Any:
    matches = _values(rows, tags, groups)
    return matches[0][1] if matches else None


def _text(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return " ".join(str(v) for v in value)
    return str(value) if value is not None else ""


def _joined(
    rows: list[tuple[str, str, str, Any]],
    tags: set[str] | tuple[str, ...] | str,
    groups: Optional[set[str] | tuple[str, ...] | str] = None,
) -> str:
    return " ".join(_text(value) for _, value in _values(rows, tags, groups))


def _number(value: Any) -> Optional[float]:
    """Parses ExifTool-style numbers: 2.8, '1/1600', 'f/2.8', '105.0 mm'."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (list, tuple)):
        return _number(value[0]) if value else None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    frac = re.search(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", text)
    if frac:
        denom = float(frac.group(2))
        return float(frac.group(1)) / denom if denom else None
    num = re.search(r"[-+]?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(num.group(0)) if num else None


def _parse_datetime(value: Any) -> Optional[datetime]:
    text = _text(value)
    match = re.search(
        r"(\d{4})[:\-/](\d{2})[:\-/](\d{2})[ T](\d{2}):(\d{2}):(\d{2})", text
    )
    if not match:
        return None
    try:
        return datetime(*(int(g) for g in match.groups()))
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Domain heuristics
# ---------------------------------------------------------------------------

def _find_ai_generator(text: str) -> Optional[str]:
    for label, pattern in AI_GENERATOR_PATTERNS:
        if pattern.search(text):
            return label
    return None


def _expected_crop_factor(make: str, model: str) -> Optional[float]:
    """Returns the expected 35mm-equivalent crop factor, or None if unknown."""
    make_l = make.lower().strip()
    model_l = model.lower().strip()
    if not model_l:
        return None

    # Smartphones: sensor sizes vary per lens and model — skip.
    if "apple" in make_l or "iphone" in model_l:
        return None

    if "canon" in make_l:
        if re.search(r"\b(?:5d|6d|1d|1ds|r5|r6|r3|r1|r8|rp)\b", model_l):
            return 1.0
        if re.search(r"\beos\s+r\b", model_l):
            return 1.0
        if re.search(r"\b(?:r7|r10|r50|r100)\b", model_l) or "eos m" in model_l:
            return 1.6
        if re.search(r"\b\d{2,4}d\b", model_l) or "rebel" in model_l:
            return 1.6
        return None

    if "nikon" in make_l:
        if re.search(r"\b(?:d3|d4|d5|d6|d600|d610|d700|d750|d780|d800|d810|d850|df"
                     r"|z5|z6|z7|z8|z9)\b", model_l):
            return 1.0
        if re.search(r"\b(?:1 j|j1|j2|j3|j4|j5|v1|v2|v3)\b", model_l):
            return 2.7
        if re.search(
            r"\b(?:d1|d2|d40|d50|d70|d80|d90|d100|d200|d300|d500|d[3-7]\d{3}"
            r"|z30|z50|zfc)\b",
            model_l,
        ):
            return 1.5
        return None

    if "sony" in make_l:
        if (
            any(token in model_l for token in ("ilce-7", "ilce-9", "ilce-1"))
            or re.search(r"\b(?:a7|a9|a99|a900|a850)\b", model_l)
        ):
            return 1.0
        if (
            any(token in model_l for token in ("ilce-6", "ilce-5", "ilce-3", "nex-"))
            or re.search(r"\ba(?:5|6)\d{3}\b", model_l)
        ):
            return 1.5
        return None

    if "fujifilm" in make_l:
        if "gfx" in model_l:
            return 0.79
        if model_l.startswith("x") or "finepix" in model_l:
            return 1.5
        return None

    if "olympus" in make_l or "om digital" in make_l:
        return 2.0

    if "panasonic" in make_l:
        if "dc-s" in model_l or "lumix s" in model_l:
            return 1.0
        return 2.0

    if "pentax" in make_l:
        return 1.0 if "k-1" in model_l else 1.5

    if "leica" in make_l:
        if re.search(r"\b(?:m[0-9]+|q[0-9]*|sl[0-9]*)\b", model_l):
            return 1.0
        return 1.5

    return None


def _parse_lens_focal_range(lens_model: str) -> Optional[tuple[float, float]]:
    """Extracts the focal range in mm from a lens model string, if present."""
    range_match = re.search(
        r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*mm", lens_model, re.IGNORECASE
    )
    if range_match:
        low = float(range_match.group(1))
        high = float(range_match.group(2))
        if low > 0 and high >= low:
            return low, high
    single = re.search(r"(\d+(?:\.\d+)?)\s*mm", lens_model, re.IGNORECASE)
    if single:
        value = float(single.group(1))
        if value > 0:
            return value, value
    return None


def _looks_like_camera_filename(name: str) -> bool:
    return any(p.match(name.strip()) for p in CAMERA_FILENAME_PATTERNS)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _score_metadata(
    flat: dict,
    info: dict,
    assessment: Optional[dict] = None,
) -> dict:
    rows = _tag_rows(flat)
    exiftool_used = info.get("source") == "exiftool"

    inconsistencies: list[dict[str, Any]] = []
    checks: dict[str, Any] = {}

    def add(
        check_id: str,
        weight: float,
        layer: str,
        description: str,
        evidence: Optional[dict] = None,
    ) -> None:
        inconsistencies.append(
            {
                "id": check_id,
                "weight": weight,
                "layer": layer,
                "description": description,
                "evidence": evidence or {},
            }
        )

    # --- Convenience lookups ------------------------------------------------
    make = _text(_first(rows, "make", groups={"ifd0", "xmp-tiff"}))
    model = _text(_first(rows, "model", groups={"ifd0", "xmp-tiff"}))
    software = _text(
        _first(rows, {"software", "creatortool"}, groups={"ifd0", "xmp-xmp", "png"})
    )
    history_agents = _joined(rows, "historysoftwareagent", groups={"xmp-xmpmm"})
    software_blob = " ".join(
        part for part in (software, history_agents) if part
    )
    date_original = _parse_datetime(
        _first(rows, {"datetimeoriginal", "createdate"},
               groups={"exififd", "xmp-exif", "xmp-photoshop", "ifd0"})
    )
    date_digitized = _parse_datetime(
        _first(rows, {"datetimedigitized", "createdate",
                      "digitalcreationdatetime", "digitalcreationdate"},
               groups={"exififd", "xmp-exif", "xmp-photoshop", "composite"})
    )
    date_modified = _parse_datetime(
        _first(rows, {"datetime", "modifydate", "metadatadate"},
               groups={"ifd0", "xmp-xmp", "exiftool"})
    )
    focal_length = _number(
        _first(rows, {"focallength"}, groups={"exififd", "xmp-exif"})
    )
    focal_35 = _number(
        _first(rows, {"focallengthin35mmfilm", "focallengthin35mmformat"},
               groups={"exififd", "xmp-exif", "xmp-exifex"})
    )
    lens_model = _text(
        _first(rows, "lensmodel",
               groups={"exififd", "xmp-aux", "xmp-exifex", "composite"})
    )
    exposure_time = _number(
        _first(rows, {"exposuretime"}, groups={"exififd", "xmp-exif"})
    )
    f_number = _number(_first(rows, {"fnumber"}, groups={"exififd", "xmp-exif"}))
    iso = _number(
        _first(rows, {"iso", "isospeedratings", "photographicsensitivity",
                      "recomendedexposureindex", "recommendedexposureindex"},
               groups={"exififd", "xmp-exif"})
    )

    camera_fields_present = {
        "make": bool(make),
        "model": bool(model),
        "datetime_original": date_original is not None,
        "exposure_time": exposure_time is not None,
        "f_number": f_number is not None,
        "iso": iso is not None,
        "focal_length": focal_length is not None,
    }
    has_any_camera_field = any(camera_fields_present.values())
    canonical_present = {
        "make": bool(make),
        "model": bool(model),
        "datetime_original": date_original is not None,
        "exposure_time": exposure_time is not None,
        "f_number": f_number is not None,
        "iso": iso is not None,
        "focal_length": focal_length is not None,
        "lens_model": bool(lens_model),
    }

    # --- Layer 3: software chain / AI generator strings ---------------------
    png_parameters = _values(rows, {"parameters"}, groups={"png"})
    png_parameter_text = " ".join(_text(v) for _, v in png_parameters)
    ai_detected: Optional[dict[str, str]] = None

    sd_marker = next(
        (ind for ind in PNG_SD_PARAM_INDICATORS if ind in png_parameter_text), None
    )
    if png_parameter_text and sd_marker:
        match = _find_ai_generator(png_parameter_text)
        add(
            "ai_generator_png_parameters",
            WEIGHTS["ai_generator_png_parameters"],
            "software_chain",
            "PNG parameters chunk contains Stable Diffusion generation parameters",
            {"field": "PNG:Parameters", "indicator": sd_marker,
             "generator": match or "stable diffusion parameters"},
        )
        ai_detected = {
            "field": "PNG:Parameters",
            "generator": match or "stable diffusion parameters",
            "indicator": sd_marker,
        }
    else:
        # Scan software-like fields and PNG text chunks for generator strings.
        candidates: list[tuple[str, str]] = []
        for lower, group, tag, value in rows:
            if tag not in SOFTWARE_LIKE_TAGS:
                continue
            if group in {"file", "system", "exiftool", "composite", "icc-header",
                         "icc_profile", "exiftof"}:
                continue
            text = _text(value)
            if text:
                candidates.append((lower, text))

        for key, text in candidates:
            generator = _find_ai_generator(text)
            if not generator:
                continue
            is_png_parameters = key.startswith("png:") and (
                key.endswith(":parameters") or key == "parameters"
            )
            check_id = (
                "ai_generator_png_parameters"
                if is_png_parameters
                else "ai_generator_string"
            )
            weight = WEIGHTS[check_id]
            add(
                check_id,
                weight,
                "software_chain",
                f"AI generator string '{generator}' found in {key}",
                {"field": key, "generator": generator,
                 "value_excerpt": text[:200]},
            )
            ai_detected = {"field": key, "generator": generator}
            break

    checks["ai_detected"] = ai_detected

    # Software anachronism: Lightroom Classic version newer than capture date.
    if date_original and software_blob:
        lr_match = re.search(r"lightroom\s+classic\s+(\d+)", software_blob,
                             re.IGNORECASE)
        if lr_match:
            major = int(lr_match.group(1))
            release_year = LIGHTROOM_CLASSIC_RELEASE_YEAR.get(major)
            if release_year and date_original.year < release_year:
                add(
                    "software_anachronism",
                    WEIGHTS["software_anachronism"],
                    "software_chain",
                    (
                        f"Lightroom Classic {major} requires {release_year}, "
                        f"but capture date is {date_original.year}"
                    ),
                    {"software": software_blob[:200],
                     "capture_date": date_original.isoformat()},
                )

    # PreservedFileName format mismatch (XMP-xmpMM).
    preserved = _text(_first(rows, "preservedfilename", groups={"xmp-xmpmm"}))
    if preserved:
        checks["preserved_filename"] = preserved
        if not _looks_like_camera_filename(preserved):
            add(
                "preserved_filename_mismatch",
                WEIGHTS["preserved_filename_mismatch"],
                "software_chain",
                (
                    f"XMP PreservedFileName '{preserved}' does not follow a known "
                    "camera naming convention"
                ),
                {"preserved_filename": preserved},
            )

    # XMP-crs missing when Software claims Lightroom / Camera Raw.
    if exiftool_used and software_blob:
        lr_or_acr = re.search(
            r"lightroom|adobe\s+camera\s+raw|camera\s+raw", software_blob,
            re.IGNORECASE,
        )
        has_xmp_crs = any(group == "xmp-crs" for _, group, _, _ in rows)
        checks["xmp_crs_present"] = has_xmp_crs
        if lr_or_acr and not has_xmp_crs:
            add(
                "xmp_crs_absent_with_lightroom",
                WEIGHTS["xmp_crs_absent_with_lightroom"],
                "software_chain",
                "Software claims Lightroom/Camera Raw but XMP-crs block is absent",
                {"software": software_blob[:200]},
            )

    # --- Layer 2: physical / internal consistency ---------------------------
    if date_original and date_modified:
        gap = date_original - date_modified
        if gap > TIMESTAMP_SKEW_TOLERANCE:
            add(
                "timestamp_order_violation",
                WEIGHTS["timestamp_order_violation"],
                "physical_consistency",
                (
                    "DateTimeOriginal is later than DateTime "
                    f"({date_original.isoformat()} > {date_modified.isoformat()})"
                ),
                {"date_time_original": date_original.isoformat(),
                 "date_time": date_modified.isoformat(),
                 "gap_hours": round(gap.total_seconds() / 3600.0, 2)},
            )
        elif gap > timedelta(0):
            # Within timezone/clock skew tolerance: record but do not penalize.
            checks["timestamp_skew_ignored_hours"] = round(
                gap.total_seconds() / 3600.0, 2
            )
    if date_original and date_digitized:
        gap = date_original - date_digitized
        if gap > TIMESTAMP_SKEW_TOLERANCE:
            add(
                "timestamp_digitized_before_original",
                WEIGHTS["timestamp_digitized_before_original"],
                "physical_consistency",
                (
                    "DateTimeDigitized is earlier than DateTimeOriginal "
                    f"({date_digitized.isoformat()} < {date_original.isoformat()})"
                ),
                {"date_time_original": date_original.isoformat(),
                 "date_time_digitized": date_digitized.isoformat()},
            )

    # Exposure equation: LightValue = log2(N^2 / t) - log2(ISO / 100)
    if (
        exposure_time is not None
        and f_number is not None
        and iso is not None
        and exposure_time > 0
        and f_number > 0
        and iso > 0
    ):
        light_value = math.log2((f_number ** 2) / exposure_time) - math.log2(iso / 100.0)
        checks["light_value"] = round(light_value, 3)
        if light_value < -6.0 or light_value > 18.0:
            add(
                "exposure_equation_violation",
                WEIGHTS["exposure_equation_violation"],
                "physical_consistency",
                (
                    f"Exposure triangle implies LightValue {light_value:.2f}, "
                    "outside the physically plausible range [-6, 18]"
                ),
                {"exposure_time": exposure_time, "f_number": f_number,
                 "iso": iso, "light_value": round(light_value, 3)},
            )

    # Crop factor / FocalLengthIn35mm consistency
    expected_crop = _expected_crop_factor(make, model)
    checks["expected_crop_factor"] = expected_crop
    if expected_crop is not None and focal_length and focal_35 and focal_length > 0:
        ratio = focal_35 / focal_length
        checks["observed_crop_factor"] = round(ratio, 3)
        if abs(ratio - expected_crop) > 0.15:
            add(
                "crop_factor_mismatch",
                WEIGHTS["crop_factor_mismatch"],
                "physical_consistency",
                (
                    f"35mm equivalent / focal length ratio is {ratio:.2f}, "
                    f"expected {expected_crop:.2f} for {make} {model}".strip()
                ),
                {"make": make, "model": model, "focal_length": focal_length,
                 "focal_length_35mm": focal_35, "expected_crop": expected_crop,
                 "observed_crop": round(ratio, 3)},
            )

    # Lens focal range vs FocalLength
    if lens_model and focal_length:
        lens_range = _parse_lens_focal_range(lens_model)
        checks["lens_focal_range_mm"] = list(lens_range) if lens_range else None
        if lens_range:
            low, high = lens_range
            tolerance = 2.0 if low == high else 1.0
            if focal_length < low - tolerance or focal_length > high + tolerance:
                add(
                    "lens_focal_mismatch",
                    WEIGHTS["lens_focal_mismatch"],
                    "physical_consistency",
                    (
                        f"FocalLength {focal_length:g}mm is outside the range of "
                        f"LensModel '{lens_model}' ({low:g}-{high:g}mm)"
                    ),
                    {"lens_model": lens_model, "focal_length": focal_length,
                     "lens_range_mm": [low, high]},
                )

    # SerialNumber mismatch (ExifIFD vs XMP-aux; also IFD0 vs ExifIFD)
    if exiftool_used:
        serial_exif = _text(_first(rows, {"serialnumber", "bodyserialnumber"},
                                   groups={"exififd"}))
        serial_xmp = _text(_first(rows, {"serialnumber"},
                                  groups={"xmp-aux"}))
        serial_ifd0 = _text(_first(rows, {"serialnumber"}, groups={"ifd0"}))
        checks["serial_numbers"] = {
            "exif": serial_exif or None,
            "xmp_aux": serial_xmp or None,
            "ifd0": serial_ifd0 or None,
        }
        mismatch = False
        evidence: dict[str, Any] = {}
        if serial_exif and serial_xmp and serial_exif.strip() != serial_xmp.strip():
            mismatch = True
            evidence = {"exif": serial_exif, "xmp_aux": serial_xmp}
        elif serial_ifd0 and serial_exif and serial_ifd0.strip() != serial_exif.strip():
            mismatch = True
            evidence = {"ifd0": serial_ifd0, "exif": serial_exif}
        if mismatch:
            add(
                "serial_number_mismatch",
                WEIGHTS["serial_number_mismatch"],
                "physical_consistency",
                "Camera serial number differs between metadata locations",
                evidence,
            )

    # --- Layer 1: presence / completeness -----------------------------------
    # Maker Notes absent for a known camera model (ExifTool full tree only).
    maker_group = None
    if exiftool_used and make:
        for brand, group in MAKER_NOTE_GROUPS.items():
            if brand in make.lower():
                maker_group = group
                break
    checks["maker_note_group"] = maker_group
    if maker_group:
        has_maker_notes = any(group == maker_group for _, group, _, _ in rows)
        checks["maker_notes_present"] = has_maker_notes
        if not has_maker_notes:
            # Editors/exports often strip Maker Notes; only flag when no known
            # editing pipeline explains the absence.
            editor = EDITING_SOFTWARE_RE.search(software_blob)
            checks["maker_notes_stripped_by_editor"] = bool(editor)
            if editor:
                checks["maker_notes_note"] = (
                    f"Maker Notes absent but editing software detected "
                    f"('{editor.group(0)}') — not penalized"
                )
            else:
                add(
                    "maker_notes_absent",
                    WEIGHTS["maker_notes_absent"],
                    "presence",
                    (
                        f"Make/Model indicates {make} {model}, but the {maker_group} "
                        "Maker Notes block is absent"
                    ).strip(),
                    {"make": make, "model": model, "expected_group": maker_group},
                )

    # Selective field absence: high-level tags without the camera identity.
    selective: list[str] = []
    if not make and not model:
        if focal_length is not None or focal_35 is not None:
            selective.append("FocalLength without Make/Model")
        if exposure_time is not None or f_number is not None or iso is not None:
            selective.append("Exposure settings without Make/Model")
        if date_original is not None:
            selective.append("DateTimeOriginal without Make/Model")
        has_gps = any(group == "gps" or tag.startswith("gps")
                      for _, group, tag, _ in rows)
        if has_gps:
            selective.append("GPS metadata without Make/Model")
    else:
        if date_modified is not None and date_original is None:
            selective.append("DateTime without DateTimeOriginal")
    checks["selective_absence_signals"] = selective
    if selective:
        add(
            "selective_field_absence",
            WEIGHTS["selective_field_absence"],
            "presence",
            "Selective metadata absence: " + "; ".join(selective),
            {"signals": selective},
        )

    if not has_any_camera_field:
        add(
            "no_camera_fields",
            WEIGHTS["no_camera_fields"],
            "presence",
            (
                "No camera EXIF fields found — weak signal (social media and "
                "screenshots strip metadata)"
            ),
            {"metadata_source": info.get("source", "none")},
        )

    # Suspicious completeness: all canonical fields present but no private
    # maker notes / XMP history signals from a real capture (ExifTool only).
    if (
        exiftool_used
        and all(canonical_present.values())
        and maker_group
        and not checks.get("maker_notes_present", False)
        and not any(group in {"xmp-crs", "xmp-xmpmm"} for _, group, _, _ in rows)
    ):
        add(
            "suspicious_completeness",
            WEIGHTS["suspicious_completeness"],
            "presence",
            (
                "Complete canonical EXIF set but no Maker Notes or XMP history "
                "— metadata may have been synthesized"
            ),
            {"canonical_fields": canonical_present},
        )

    # --- Aggregate ----------------------------------------------------------
    layer_scores = {"presence": 0.0, "physical_consistency": 0.0,
                    "software_chain": 0.0}
    for item in inconsistencies:
        layer_scores[item["layer"]] += item["weight"]

    score = float(min(1.0, sum(item["weight"] for item in inconsistencies)))
    sub_scores = {
        "presence_score": round(min(1.0, layer_scores["presence"]), 4),
        "physical_consistency_score": round(
            min(1.0, layer_scores["physical_consistency"]), 4
        ),
        "software_chain_score": round(min(1.0, layer_scores["software_chain"]), 4),
    }

    # --- Confidence ---------------------------------------------------------
    if info.get("source") == "exiftool":
        confidence = 1.0
    elif info.get("source") == "pillow":
        confidence = 0.75
    else:
        confidence = 0.5
    if not has_any_camera_field:
        confidence = min(confidence, 0.55)
    if assessment is not None:
        if assessment.get("is_heavily_compressed"):
            confidence *= 0.7
        if assessment.get("is_screenshot"):
            confidence *= 0.5
    confidence = round(float(max(0.0, min(1.0, confidence))), 4)

    return {
        "score": round(score, 4),
        "confidence": confidence,
        "layer_scores": {
            k: round(min(1.0, v), 4) for k, v in layer_scores.items()
        },
        "sub_scores": sub_scores,
        "inconsistencies": inconsistencies,
        "camera_fields_present": camera_fields_present,
        "canonical_present": canonical_present,
        "checks": checks,
        "metadata_source": info.get("source", "none"),
        "exiftool_available": bool(info.get("exiftool_available")),
        "exiftool_error": info.get("exiftool_error"),
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def analyze_exif(
    image: Optional[Image.Image] = None,
    assessment: Optional[dict] = None,
    image_path: Optional[str] = None,
) -> dict:
    """
    EXIF forensics entry point.

    Args:
        image:       PIL image (in-memory analysis; Pillow metadata fallback).
        assessment:  Output of assess_input(); controls activation, weight and
                     confidence modifiers.
        image_path:  File path for ExifTool inspection (optional). In-memory
                     images are never written to disk.
    """
    module_warnings: list[str] = []
    ensemble_weight = 1.0

    if assessment is not None:
        if "exif" not in assessment.get("active_modules", ["exif"]):
            return disabled_result("exif", "exif module disabled by input_assessment.")
        ensemble_weight = assessment.get("module_weights", {}).get("exif", 1.0)

    if image is None and not image_path:
        return disabled_result("exif", "exif module requires an image or image_path.")
    if image is None and image_path:
        try:
            image = Image.open(image_path)
            image.load()
        except Exception as exc:
            return disabled_result("exif", f"could not open image: {exc}")

    flat, info = extract_metadata(image=image, image_path=image_path)
    analysis = _score_metadata(flat, info, assessment=assessment)

    source = info.get("source")
    if source == "pillow":
        module_warnings.append(
            "ExifTool unavailable or not used — Pillow fallback is limited "
            "(no full XMP/IPTC/Maker Notes tree or PNG parameter chunks)."
        )
        if info.get("exiftool_error") and info.get("exiftool_available"):
            module_warnings.append(f"ExifTool fallback reason: {info['exiftool_error']}")
    elif source == "none":
        module_warnings.append("No metadata could be extracted from this image.")

    if not any(analysis["camera_fields_present"].values()):
        module_warnings.append(
            "No camera EXIF fields found — absence is a weak signal: social "
            "media, messaging apps and screenshots routinely strip metadata."
        )
    if analysis["checks"].get("ai_detected"):
        detected = analysis["checks"]["ai_detected"]
        module_warnings.append(
            f"AI generator string detected in {detected.get('field')} "
            f"({detected.get('generator')})."
        )

    features = {
        "layers": analysis["layer_scores"],
        "sub_scores": analysis["sub_scores"],
        "inconsistencies": analysis["inconsistencies"],
        "camera_fields_present": analysis["camera_fields_present"],
        "canonical_present": analysis["canonical_present"],
        "checks": analysis["checks"],
        "metadata_source": analysis["metadata_source"],
        "exiftool_available": analysis["exiftool_available"],
        "exiftool_error": analysis["exiftool_error"],
        "metadata_field_count": len(flat),
    }

    return make_result(
        "exif",
        enabled=True,
        score=analysis["score"],
        confidence=analysis["confidence"],
        ensemble_weight=ensemble_weight,
        features=features,
        visualizations={},
        warnings=module_warnings,
    )


# Backwards/alternative naming used in AGENTS.md wording
analyze_exif_forensics = analyze_exif


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="TrueFrame — EXIF Forensics Module",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("image", help="Path to the image to analyze.")
    args = parser.parse_args()

    img = Image.open(args.image)
    img.load()
    result = analyze_exif(img, image_path=args.image)
    print(json.dumps(result, indent=2, default=str))
