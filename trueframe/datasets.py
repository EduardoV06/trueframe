# trueframe/datasets.py
#
# Dataset tooling for the real-vs-synthetic benchmark: manifest schema and
# validation, exact/near-duplicate checks, grouped train/validation/calibration/
# test splitting, metadata-stripped normalization, test-only social-copy
# derivation, manual-generation import and ImageFolder export.
#
# Images and manifests are local research data. Nothing in this module
# downloads a dataset or modifies source images.

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

from PIL import Image, ImageOps

MANIFEST_VERSION = 1

LABELS = ("real", "synthetic")
VARIANTS = ("original", "normalized", "social")
ORIGINS = ("public_dataset", "user_generated", "derived")
SPLITS = ("train", "validation", "calibration", "test", "unassigned")
TIERS = ("core", "mid", "broad", "real", "unknown")
CATEGORIES = (
    "scenes",
    "people",
    "animals_objects_food",
    "documents_text",
    "ui_screenshots",
    "other",
)

REQUIRED_FIELDS = (
    "id",
    "path",
    "sha256",
    "label",
    "provider",
    "tier",
    "category",
    "variant",
    "origin",
    "split",
)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif",
}

OPENFAKE_DATASET = "ComplexDataLab/OpenFake"
MLLM_DATASET = "zr-zhang/MLLM-Generated-Image-Detection-Dataset"

_CORE_PROVIDERS = {"gpt-image", "nano-banana", "flux"}
_MID_PROVIDERS = {
    "ideogram", "nightcafe", "adobe-firefly", "z-image", "qwen-image",
    "midjourney", "imagen", "recraft", "dall-e", "seedream", "krea",
    "hidream",
}
_MANUAL_PROVIDERS = {
    "nano-banana": "core",
    "gpt-image": "core",
    "flux": "core",
    "ideogram": "mid",
    "nightcafe": "mid",
    "adobe-firefly": "mid",
    "z-image": "mid",
    "perchance": "broad",
}

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PROMPT_ID_RE = re.compile(r"^(P\d{2,})(?:[_-].*)?$", re.IGNORECASE)
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def slugify(value: str) -> str:
    """Lowercase ASCII-ish slug used for providers and filenames."""
    slug = re.sub(r"[^a-z0-9]+", "-", str(value).strip().lower())
    return slug.strip("-") or "unknown"


def normalize_provider(value: str) -> str:
    """Normalize a manual provider folder while preserving '__' HF separators."""
    provider = str(value).strip().lower()
    provider = re.sub(r"[^a-z0-9_.:-]+", "-", provider)
    return provider.strip("-") or "unknown"


def safe_stem(value: str) -> str:
    """Filesystem-safe stem for derived copies."""
    stem = _SAFE_FILENAME_RE.sub("_", str(value).strip())
    return stem.strip("._") or "record"


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def image_info(path: str | Path) -> dict:
    with Image.open(path) as image:
        fmt = (image.format or "").upper()
        return {
            "width": int(image.width),
            "height": int(image.height),
            "format": fmt or None,
        }


def record_id_for_generated(provider: str, category: str, filename: str) -> str:
    stem = Path(filename).stem
    return (
        f"gen-{normalize_provider(provider)}-{slugify(category)}-{slugify(stem)}"
    )


def is_image_path(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


# ---------------------------------------------------------------------------
# Provider mapping for public datasets and manual generations
# ---------------------------------------------------------------------------

def _canonical_provider(slug: str) -> str:
    if slug.startswith("gpt-image"):
        return "gpt-image"
    if slug.startswith("nano-banana"):
        return "nano-banana"
    if slug.startswith("flux"):
        return "flux"
    if slug.startswith("ideogram"):
        return "ideogram"
    if slug.startswith("z-image"):
        return "z-image"
    if slug.startswith("qwen-image"):
        return "qwen-image"
    if slug.startswith("midjourney"):
        return "midjourney"
    if slug.startswith("imagen"):
        return "imagen"
    if slug.startswith("recraft"):
        return "recraft"
    if slug.startswith("dall-e") or slug.startswith("dalle"):
        return "dall-e"
    if slug.startswith("seedream"):
        return "seedream"
    if slug.startswith("grok"):
        return "grok"
    if slug.startswith("firefly") or slug.startswith("adobe-firefly"):
        return "adobe-firefly"
    return slug


def tier_for_provider(
    provider: str,
    *,
    model_type: str = "",
    generator_version: str = "",
) -> str:
    """Infer a coarse tier from provider and public-dataset model metadata."""
    provider_slug = normalize_provider(provider)
    type_lower = str(model_type or "").strip().lower()
    version_lower = str(generator_version or "").strip().lower()

    if provider_slug.startswith("real:") or provider_slug == "real":
        return "real"
    if any(token in type_lower for token in ("finetune", "fine-tune", "lora", "video")):
        return "broad"
    if any(token in version_lower for token in ("lora", "finetune", "fine-tune")):
        return "broad"
    if provider_slug in _CORE_PROVIDERS:
        return "core"
    if provider_slug in _MID_PROVIDERS:
        return "mid"
    if provider_slug in _MANUAL_PROVIDERS:
        return _MANUAL_PROVIDERS[provider_slug]
    if provider_slug.startswith("hf-"):
        return "broad"
    if provider_slug in {"perchance", "unknown"}:
        return "broad"
    return "broad"


def map_generator_model(model: str, model_type: str = "") -> dict:
    """Maps a public-dataset model string to provider/tier/version fields."""
    raw = str(model or "").strip()
    slug = slugify(raw)
    provider = _canonical_provider(slug)
    return {
        "provider": provider,
        "tier": tier_for_provider(
            provider, model_type=model_type, generator_version=raw
        ),
        "generator_version": raw,
    }


def map_openfake_row_metadata(row: dict) -> dict:
    """Maps non-image OpenFake row columns to manifest fields."""
    label_raw = str(row.get("label", "")).strip().lower()
    if label_raw in {"fake", "synthetic", "ai", "1"}:
        label = "synthetic"
    elif label_raw in {"real", "0"}:
        label = "real"
    else:
        raise ValueError(f"Unknown OpenFake label: {row.get('label')!r}")

    model = str(row.get("model", "") or "").strip()
    model_type = str(row.get("type", "") or "").strip()
    if label == "real":
        provider = f"real:{slugify(model)}"
        generator_version = ""
        tier = "real"
    else:
        mapped = map_generator_model(model, model_type)
        provider = mapped["provider"]
        generator_version = mapped["generator_version"]
        tier = mapped["tier"]

    return {
        "label": label,
        "provider": provider,
        "tier": tier,
        "generator_version": generator_version or None,
        "category": "other",
        "source_id": str(row.get("row_id") or "") or None,
        "prompt": str(row.get("prompt") or "") or None,
        "source_category": model_type or None,
        "release_date": str(row.get("release_date") or "") or None,
    }


def map_mllm_path(path_in_repo: str) -> Optional[dict]:
    """
    Maps an MLLM-Generated Image Dataset repo path to manifest fields.

    Layout: images/<Model Folder>/<Regime>/<file>
    """
    parts = Path(path_in_repo).parts
    if len(parts) < 4 or parts[0] != "images":
        return None
    model_folder, regime, filename = parts[1], parts[2], parts[3]
    if Path(filename).suffix.lower() not in IMAGE_EXTENSIONS:
        return None

    folder_slug = slugify(model_folder)
    if folder_slug == "real":
        label = "real"
        provider = "real:mllm"
        tier = "real"
        generator_version = ""
    else:
        label = "synthetic"
        mapped = map_generator_model(model_folder, "")
        provider = mapped["provider"]
        tier = mapped["tier"]
        generator_version = model_folder

    return {
        "label": label,
        "provider": provider,
        "tier": tier,
        "category": "other",
        "source_category": regime,
        "generator_version": generator_version or None,
        "filename": filename,
    }


# ---------------------------------------------------------------------------
# Manifest I/O and validation
# ---------------------------------------------------------------------------

def read_manifest(path: str | Path) -> list[dict]:
    manifest_path = Path(path)
    if not manifest_path.exists():
        return []
    records: list[dict] = []
    with open(manifest_path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {manifest_path} line {line_number}: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"Manifest line {line_number} in {manifest_path} is not an object"
                )
            records.append(record)
    return records


def write_manifest(path: str | Path, records: Iterable[dict]) -> None:
    manifest_path = Path(path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    with open(temp_path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
            )
    temp_path.replace(manifest_path)


def _validate_record_values(record: dict, index: int) -> list[str]:
    errors: list[str] = []
    prefix = f"record {index} ({record.get('id', '?')})"
    for field in REQUIRED_FIELDS:
        value = record.get(field)
        if value is None or (isinstance(value, str) and not value.strip()):
            errors.append(f"{prefix}: missing required field '{field}'")

    def check_choice(field: str, choices: tuple[str, ...]) -> None:
        value = record.get(field)
        if value is not None and value not in choices:
            errors.append(
                f"{prefix}: invalid {field}={value!r} (expected one of {choices})"
            )

    check_choice("label", LABELS)
    check_choice("variant", VARIANTS)
    check_choice("origin", ORIGINS)
    check_choice("split", SPLITS)
    check_choice("tier", TIERS)
    check_choice("category", CATEGORIES)

    sha = record.get("sha256")
    if sha is not None and (
        not isinstance(sha, str) or not _SHA256_RE.match(sha.lower())
    ):
        errors.append(f"{prefix}: sha256 must be a 64-character hex digest")

    path_value = record.get("path")
    if isinstance(path_value, str) and path_value.strip():
        path_obj = Path(path_value)
        if path_obj.is_absolute() or ".." in path_obj.parts:
            errors.append(f"{prefix}: path must be relative and stay inside root")

    for field in ("width", "height"):
        value = record.get(field)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
        ):
            errors.append(f"{prefix}: {field} must be a positive integer")

    if record.get("variant") in {"normalized", "social"} and not record.get("parent_id"):
        errors.append(f"{prefix}: derived variant requires 'parent_id'")

    return errors


def _root_id_map(records: list[dict]) -> dict[str, str]:
    id_map = {record["id"]: record for record in records}
    roots: dict[str, str] = {}
    for record in records:
        current = record["id"]
        seen: set[str] = set()
        while True:
            if current in seen:
                break
            seen.add(current)
            parent_id = (id_map.get(current) or {}).get("parent_id")
            if not parent_id or parent_id not in id_map:
                break
            current = parent_id
        roots[record["id"]] = current
    return roots


def _group_records(records: list[dict]) -> tuple[dict[str, str], dict[str, list[dict]]]:
    roots = _root_id_map(records)
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[roots[record["id"]]].append(record)
    return roots, dict(groups)


def check_group_split_leakage(records: list[dict]) -> list[str]:
    """Returns errors if any parent/child group spans splits or social is not test."""
    errors: list[str] = []
    _, groups = _group_records(records)
    for root_id, group in sorted(groups.items()):
        splits = sorted({str(record.get("split", "unassigned")) for record in group})
        if len(splits) > 1:
            errors.append(
                f"group '{root_id}' spans multiple splits: {', '.join(splits)}"
            )
        for record in group:
            if record.get("variant") == "social" and record.get("split") != "test":
                errors.append(
                    f"social record '{record.get('id')}' must be in split 'test', "
                    f"got {record.get('split')!r}"
                )
    return errors


def validate_manifest(
    records: list[dict],
    *,
    root: Optional[str | Path] = None,
    check_hashes: bool = False,
) -> dict:
    """Validates schema, uniqueness, optional files/hashes and split leakage."""
    errors: list[str] = []
    warnings: list[str] = []
    root_path = Path(root) if root is not None else None

    seen_ids: dict[str, int] = {}
    original_hash_labels: dict[str, set[str]] = defaultdict(set)
    original_hash_paths: dict[str, str] = {}
    all_ids = {str(record.get("id")) for record in records}

    for index, record in enumerate(records, start=1):
        errors.extend(_validate_record_values(record, index))
        record_id = record.get("id")
        if isinstance(record_id, str):
            if record_id in seen_ids:
                errors.append(
                    f"record {index}: duplicate id '{record_id}' "
                    f"(first seen at record {seen_ids[record_id]})"
                )
            else:
                seen_ids[record_id] = index

        parent_id = record.get("parent_id")
        if parent_id and parent_id not in all_ids:
            warnings.append(
                f"record {index} ({record_id}): parent_id '{parent_id}' not found"
            )

        if record.get("variant") == "original" and isinstance(record.get("sha256"), str):
            sha = record["sha256"].lower()
            label = str(record.get("label"))
            original_hash_labels[sha].add(label)
            if sha in original_hash_paths and original_hash_paths[sha] != record.get("path"):
                warnings.append(
                    f"record {index} ({record_id}): exact duplicate original image "
                    f"as '{original_hash_paths[sha]}'"
                )
            else:
                original_hash_paths[sha] = str(record.get("path"))

        if root_path is not None and isinstance(record.get("path"), str):
            file_path = root_path / record["path"]
            if not file_path.is_file():
                errors.append(
                    f"record {index} ({record_id}): file not found: {file_path}"
                )
            elif check_hashes:
                actual = sha256_file(file_path)
                expected = str(record.get("sha256", "")).lower()
                if actual != expected:
                    errors.append(
                        f"record {index} ({record_id}): sha256 mismatch for "
                        f"{file_path} (expected {expected[:12]}..., got {actual[:12]}...)"
                    )

    for sha, labels in original_hash_labels.items():
        if len(labels) > 1:
            errors.append(
                f"same original image hash {sha[:12]}... appears with conflicting "
                f"labels: {sorted(labels)}"
            )

    errors.extend(check_group_split_leakage(records))

    return {
        "ok": not errors,
        "n_records": len(records),
        "n_errors": len(errors),
        "n_warnings": len(warnings),
        "errors": errors,
        "warnings": warnings,
    }


def summarize_manifest(records: list[dict]) -> dict:
    """Returns compact counts useful for checking dataset balance."""
    by_split: Counter = Counter()
    by_label: Counter = Counter()
    by_provider: Counter = Counter()
    by_tier: Counter = Counter()
    by_category: Counter = Counter()
    by_variant: Counter = Counter()
    by_origin: Counter = Counter()
    split_label: Counter = Counter()
    provider_label: Counter = Counter()

    for record in records:
        split = str(record.get("split", "unassigned"))
        label = str(record.get("label", "unknown"))
        provider = str(record.get("provider", "unknown"))
        by_split[split] += 1
        by_label[label] += 1
        by_provider[provider] += 1
        by_tier[str(record.get("tier", "unknown"))] += 1
        by_category[str(record.get("category", "other"))] += 1
        by_variant[str(record.get("variant", "original"))] += 1
        by_origin[str(record.get("origin", "unknown"))] += 1
        split_label[(split, label)] += 1
        provider_label[(provider, label)] += 1

    return {
        "n_records": len(records),
        "by_split": dict(sorted(by_split.items())),
        "by_label": dict(sorted(by_label.items())),
        "by_provider": dict(sorted(by_provider.items())),
        "by_tier": dict(sorted(by_tier.items())),
        "by_category": dict(sorted(by_category.items())),
        "by_variant": dict(sorted(by_variant.items())),
        "by_origin": dict(sorted(by_origin.items())),
        "by_split_label": {
            f"{split}|{label}": count
            for (split, label), count in sorted(split_label.items())
        },
        "by_provider_label": {
            f"{provider}|{label}": count
            for (provider, label), count in sorted(provider_label.items())
        },
    }


# ---------------------------------------------------------------------------
# Near-duplicate detection (dHash)
# ---------------------------------------------------------------------------

def dhash_image(path: str | Path, hash_size: int = 8) -> int:
    """64-bit difference hash for perceptual near-duplicate screening."""
    with Image.open(path) as image:
        gray = ImageOps.exif_transpose(image).convert("L")
        resized = gray.resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        pixels = list(resized.getdata())
    bits = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            left = pixels[offset + col]
            right = pixels[offset + col + 1]
            bits = (bits << 1) | int(left > right)
    return bits


def find_near_duplicates(
    records: list[dict],
    root: str | Path,
    *,
    threshold: int = 8,
    variant: str = "original",
) -> list[dict]:
    """Finds perceptual near-duplicates among a manifest variant using dHash."""
    if not 0 <= threshold <= 64:
        raise ValueError("threshold must be between 0 and 64")
    root_path = Path(root)
    selected = [
        record for record in records
        if record.get("variant") == variant
        and (root_path / str(record.get("path", ""))).is_file()
    ]
    hashes: list[int] = []
    for record in selected:
        hashes.append(dhash_image(root_path / record["path"]))

    # Split 64-bit hashes into sixteen 4-bit bands to avoid comparing all pairs.
    # With 16 bands, any pair within Hamming distance <= 15 must share a band.
    band_count = 16
    band_width = 64 // band_count
    band_mask = (1 << band_width) - 1
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, value in enumerate(hashes):
        for band in range(band_count):
            key = (band, (value >> (band * band_width)) & band_mask)
            buckets[key].append(index)

    candidate_pairs: set[tuple[int, int]] = set()
    if threshold >= band_count:
        # High thresholds cannot rely on the banding shortcut; compare all pairs.
        for a in range(len(hashes)):
            for b in range(a + 1, len(hashes)):
                candidate_pairs.add((a, b))
    else:
        for members in buckets.values():
            if len(members) < 2:
                continue
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    a, b = members[i], members[j]
                    if a > b:
                        a, b = b, a
                    candidate_pairs.add((a, b))

    pairs: list[dict] = []
    for a, b in sorted(candidate_pairs):
        distance = (hashes[a] ^ hashes[b]).bit_count()
        if distance <= threshold:
            rec_a, rec_b = selected[a], selected[b]
            pairs.append({
                "a": rec_a.get("id"),
                "b": rec_b.get("id"),
                "path_a": rec_a.get("path"),
                "path_b": rec_b.get("path"),
                "label_a": rec_a.get("label"),
                "label_b": rec_b.get("label"),
                "distance": distance,
                "same_label": rec_a.get("label") == rec_b.get("label"),
            })

    pairs.sort(key=lambda item: (item["distance"], str(item["a"]), str(item["b"])))
    return pairs


# ---------------------------------------------------------------------------
# Normalization / social-copy derivation
# ---------------------------------------------------------------------------

def _open_oriented_rgb(image_path: str | Path) -> Image.Image:
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source)
        if image.mode in {"RGBA", "LA"} or "transparency" in image.info:
            rgba = image.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.getchannel("A"))
            rgb = background
        else:
            rgb = image.convert("RGB")
        return rgb.copy()


def _resize_max_side(image: Image.Image, max_side: Optional[int]) -> Image.Image:
    if max_side is None:
        return image
    if max_side <= 0:
        raise ValueError("max_side must be positive or None")
    width, height = image.size
    longest = max(width, height)
    if longest <= max_side:
        return image
    scale = max_side / float(longest)
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def derive_image_file(
    source_path: str | Path,
    dest_path: str | Path,
    *,
    max_side: Optional[int] = 1024,
    quality: int = 90,
    image_format: str = "jpeg",
) -> dict:
    """Writes a metadata-stripped, equal-processing copy of an image."""
    fmt_lower = image_format.lower()
    if fmt_lower in {"jpg", "jpeg"}:
        fmt_lower = "jpeg"
    elif fmt_lower != "png":
        raise ValueError("image_format must be 'jpeg' (or 'jpg') or 'png'")
    if not 1 <= quality <= 100:
        raise ValueError("quality must be between 1 and 100")

    image = _resize_max_side(_open_oriented_rgb(source_path), max_side)
    destination = Path(dest_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if fmt_lower == "jpeg":
        image.save(
            destination,
            format="JPEG",
            quality=quality,
            subsampling=2,  # 4:2:0
            optimize=True,
        )
    else:
        image.save(destination, format="PNG", optimize=True)

    info = image_info(destination)
    info["sha256"] = sha256_file(destination)
    return info


def normalize_manifest(
    records: list[dict],
    root: str | Path,
    *,
    max_side: int = 1024,
    quality: int = 90,
    image_format: str = "jpeg",
    output_dir: str = "normalized",
) -> tuple[list[dict], dict]:
    """Derives normalized copies for every original record."""
    root_path = Path(root)
    extension = ".jpg" if image_format.lower() in {"jpeg", "jpg"} else ".png"
    derived: list[dict] = []

    for record in records:
        if record.get("variant") != "original":
            continue
        source_path = root_path / record["path"]
        if not source_path.is_file():
            raise FileNotFoundError(f"Source image not found: {source_path}")

        new_id = f"{record['id']}__normalized"
        relative_path = (
            Path(output_dir) / str(record["label"]) / f"{safe_stem(new_id)}{extension}"
        )
        dest_path = root_path / relative_path
        info = derive_image_file(
            source_path,
            dest_path,
            max_side=max_side,
            quality=quality,
            image_format=image_format,
        )
        new_record = dict(record)
        new_record.update({
            "id": new_id,
            "path": relative_path.as_posix(),
            "sha256": info["sha256"],
            "variant": "normalized",
            "origin": "derived",
            "parent_id": record["id"],
            "width": info["width"],
            "height": info["height"],
            "format": info["format"],
            "metadata_stripped": True,
            "derivation": {
                "from_id": record["id"],
                "operation": "normalize",
                "max_side": max_side,
                "quality": quality if extension == ".jpg" else None,
                "format": image_format.lower(),
                "metadata_stripped": True,
            },
        })
        for key in ("split_locked",):
            if key in record:
                new_record[key] = record[key]
        derived.append(new_record)

    kept = [record for record in records if record.get("variant") != "normalized"]
    result = kept + derived
    return result, {"derived": len(derived), "total": len(result)}


def socialize_manifest(
    records: list[dict],
    root: str | Path,
    *,
    from_variant: str = "normalized",
    max_side: int = 1024,
    quality: int = 65,
    output_dir: str = "social",
) -> tuple[list[dict], dict]:
    """Derives test-only social-media-style recompressed copies."""
    if from_variant not in {"original", "normalized"}:
        raise ValueError("from_variant must be 'original' or 'normalized'")
    root_path = Path(root)
    derived: list[dict] = []

    for record in records:
        if record.get("variant") != from_variant or record.get("split") != "test":
            continue
        source_path = root_path / record["path"]
        if not source_path.is_file():
            raise FileNotFoundError(f"Source image not found: {source_path}")

        new_id = f"{record['id']}__social"
        relative_path = (
            Path(output_dir) / str(record["label"]) / f"{safe_stem(new_id)}.jpg"
        )
        dest_path = root_path / relative_path
        info = derive_image_file(
            source_path,
            dest_path,
            max_side=max_side,
            quality=quality,
            image_format="jpeg",
        )
        new_record = dict(record)
        new_record.update({
            "id": new_id,
            "path": relative_path.as_posix(),
            "sha256": info["sha256"],
            "variant": "social",
            "origin": "derived",
            "parent_id": record["id"],
            "width": info["width"],
            "height": info["height"],
            "format": info["format"],
            "metadata_stripped": True,
            "derivation": {
                "from_id": record["id"],
                "operation": "social_recompression",
                "max_side": max_side,
                "quality": quality,
                "format": "jpeg",
                "metadata_stripped": True,
            },
        })
        derived.append(new_record)

    kept = [record for record in records if record.get("variant") != "social"]
    result = kept + derived
    return result, {
        "derived": len(derived),
        "total": len(result),
        "from_variant": from_variant,
    }


# ---------------------------------------------------------------------------
# Grouped splitting
# ---------------------------------------------------------------------------

def _allocate_split_counts(
    n: int,
    *,
    val_fraction: float,
    calibration_fraction: float,
    test_fraction: float,
) -> dict[str, int]:
    fractions = {
        "validation": float(val_fraction),
        "calibration": float(calibration_fraction),
        "test": float(test_fraction),
    }
    if any(value < 0 for value in fractions.values()):
        raise ValueError("split fractions must be non-negative")
    total = sum(fractions.values())
    if total >= 1.0:
        raise ValueError("validation + calibration + test fractions must sum to < 1.0")
    if n <= 0:
        return {"train": 0, "validation": 0, "calibration": 0, "test": 0}

    active = [name for name, value in fractions.items() if value > 0]
    train_fraction = 1.0 - total
    targets = [("train", n * train_fraction)]
    targets.extend((name, n * fractions[name]) for name in active if fractions[name] > 0)

    counts = {name: int(math.floor(value)) for name, value in targets}
    remainders = sorted(
        (
            (value - math.floor(value), order, name)
            for order, (name, value) in enumerate(targets)
        ),
        key=lambda item: (-item[0], item[1]),
    )
    leftover = n - sum(counts.values())
    for _, _, name in remainders:
        if leftover <= 0:
            break
        counts[name] += 1
        leftover -= 1

    # Keep at least one training example and one per active eval split when possible.
    if n >= len(active) + 1:
        for name in active:
            if counts.get(name, 0) > 0:
                continue
            donor = max(
                (key for key in ("train", *active) if counts.get(key, 0) > 1),
                key=lambda key: counts[key],
                default=None,
            )
            if donor is not None:
                counts[donor] -= 1
                counts[name] = counts.get(name, 0) + 1

    if counts.get("train", 0) == 0 and active:
        donor = max(active, key=lambda key: counts.get(key, 0), default=None)
        if donor is not None and counts.get(donor, 0) > 0:
            counts[donor] -= 1
            counts["train"] = 1

    return {
        "train": int(counts.get("train", 0)),
        "validation": int(counts.get("validation", 0)),
        "calibration": int(counts.get("calibration", 0)),
        "test": int(counts.get("test", 0)),
    }


def assign_splits(
    records: list[dict],
    *,
    seed: int = 42,
    val_fraction: float = 0.15,
    calibration_fraction: float = 0.15,
    test_fraction: float = 0.15,
    holdout_providers: Iterable[str] = (),
) -> tuple[list[dict], dict]:
    """
    Assigns grouped splits without separating derived copies from their parent.

    Locked records (`split_locked=True`) keep their split. A root group containing
    a social variant or a holdout provider is assigned to `test`. Other groups are
    stratified by (label, provider) and shuffled deterministically.
    """
    output = [dict(record) for record in records]
    _, groups = _group_records(output)
    holdout = {str(item) for item in holdout_providers}
    group_split: dict[str, str] = {}
    assignable: dict[tuple[str, str], list[str]] = defaultdict(list)

    for root_id in sorted(groups):
        group = groups[root_id]
        labels = {str(record.get("label")) for record in group}
        providers = {str(record.get("provider")) for record in group}
        if len(labels) > 1:
            raise ValueError(f"group '{root_id}' spans multiple labels: {sorted(labels)}")
        if len(providers) > 1:
            raise ValueError(
                f"group '{root_id}' spans multiple providers: {sorted(providers)}"
            )
        label = next(iter(labels))
        provider = next(iter(providers))

        locked = [record for record in group if record.get("split_locked")]
        if locked:
            locked_splits = {str(record.get("split")) for record in locked}
            if len(locked_splits) != 1 or "unassigned" in locked_splits:
                raise ValueError(
                    f"group '{root_id}' has conflicting/invalid locked splits: "
                    f"{sorted(locked_splits)}"
                )
            group_split[root_id] = next(iter(locked_splits))
        elif any(record.get("variant") == "social" for record in group):
            group_split[root_id] = "test"
        elif provider in holdout:
            group_split[root_id] = "test"
        else:
            assignable[(label, provider)].append(root_id)

    rng = random.Random(int(seed))
    for key in sorted(assignable):
        root_ids = sorted(assignable[key])
        rng.shuffle(root_ids)
        counts = _allocate_split_counts(
            len(root_ids),
            val_fraction=val_fraction,
            calibration_fraction=calibration_fraction,
            test_fraction=test_fraction,
        )
        cursor = 0
        if counts.get("train", 0):
            for root_id in root_ids[cursor:cursor + counts["train"]]:
                group_split[root_id] = "train"
            cursor += counts["train"]
        for split_name in ("validation", "calibration", "test"):
            count = counts.get(split_name, 0)
            if count:
                for root_id in root_ids[cursor:cursor + count]:
                    group_split[root_id] = split_name
                cursor += count

    for root_id, group in groups.items():
        split = group_split[root_id]
        for record in group:
            record["split"] = split

    by_split: Counter = Counter()
    by_split_label: Counter = Counter()
    by_provider_split: Counter = Counter()
    for record in output:
        split = str(record.get("split"))
        label = str(record.get("label"))
        provider = str(record.get("provider"))
        by_split[split] += 1
        by_split_label[(split, label)] += 1
        by_provider_split[(provider, split)] += 1

    stats = {
        "n_records": len(output),
        "by_split": dict(sorted(by_split.items())),
        "by_split_label": {
            f"{split}|{label}": count
            for (split, label), count in sorted(by_split_label.items())
        },
        "by_provider_split": {
            f"{provider}|{split}": count
            for (provider, split), count in sorted(by_provider_split.items())
        },
    }
    return output, stats


# ---------------------------------------------------------------------------
# Manual generation import
# ---------------------------------------------------------------------------

def _read_generation_log(path: Optional[str | Path]) -> tuple[dict[str, dict], list[str]]:
    warnings: list[str] = []
    if not path:
        return {}, warnings
    log_path = Path(path)
    if not log_path.is_file():
        raise FileNotFoundError(f"Generation log not found: {log_path}")
    rows: dict[str, dict] = {}
    with open(log_path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "relative_path" not in reader.fieldnames:
            raise ValueError(
                f"{log_path} must contain a 'relative_path' column"
            )
        for line_number, raw_row in enumerate(reader, start=2):
            row = {
                str(key).strip(): (value or "").strip()
                for key, value in raw_row.items()
                if key is not None
            }
            rel = row.get("relative_path", "").replace("\\", "/").lstrip("./")
            if not rel:
                warnings.append(f"{log_path} line {line_number}: empty relative_path")
                continue
            if rel in rows:
                warnings.append(
                    f"{log_path} line {line_number}: duplicate relative_path '{rel}' "
                    "(last row wins)"
                )
            rows[rel] = row
    return rows, warnings


def import_generated(
    records: list[dict],
    root: str | Path,
    source_dir: str = "generated",
    *,
    lock_test: bool = False,
    metadata_csv: Optional[str | Path] = None,
) -> tuple[list[dict], dict]:
    """
    Imports manual generations laid out as
    <source_dir>/<provider>/<category>/<prompt_id>_<nn>.<ext>.
    """
    root_path = Path(root)
    source_root = root_path / source_dir
    if not source_root.is_dir():
        raise FileNotFoundError(f"Source directory not found: {source_root}")

    metadata, warnings = _read_generation_log(metadata_csv)
    existing_by_path = {
        str(record.get("path")): record for record in records if record.get("path")
    }
    existing_ids = {str(record.get("id")) for record in records}
    output = list(records)
    imported = 0
    skipped_existing = 0
    used_metadata_paths: set[str] = set()

    for image_path in sorted(source_root.rglob("*")):
        if not is_image_path(image_path):
            continue
        relative_to_source = image_path.relative_to(source_root)
        if len(relative_to_source.parts) != 3:
            raise ValueError(
                "Generated images must follow "
                f"'{source_dir}/<provider>/<category>/<file>', got "
                f"'{relative_to_source.as_posix()}'"
            )
        provider_dir, category_dir, filename = relative_to_source.parts
        relative_key = relative_to_source.as_posix()
        meta = metadata.get(relative_key, {})
        if meta:
            used_metadata_paths.add(relative_key)

        provider = (meta.get("provider") or provider_dir).strip()
        category = (meta.get("category") or category_dir).strip()
        if not provider:
            raise ValueError(f"Empty provider for {relative_key}")
        if category not in CATEGORIES:
            raise ValueError(
                f"Invalid category '{category}' for {relative_key}; "
                f"expected one of {CATEGORIES}"
            )

        prompt_id = (meta.get("prompt_id") or "").strip()
        if not prompt_id:
            match = _PROMPT_ID_RE.match(image_path.stem)
            if match:
                prompt_id = match.group(1).upper()
            else:
                warnings.append(
                    f"{relative_key}: filename does not start with a prompt ID "
                    "(expected P01_01.ext); prompt_id left empty"
                )

        root_relative_path = (
            Path(source_dir) / relative_to_source
        ).as_posix()
        if root_relative_path in existing_by_path:
            skipped_existing += 1
            continue

        provider_slug = normalize_provider(provider)
        record_id = record_id_for_generated(provider_slug, category, filename)
        if record_id in existing_ids:
            suffix = sha256_file(image_path)[:8]
            record_id = f"{record_id}-{suffix}"
        existing_ids.add(record_id)

        info = image_info(image_path)
        tier = (meta.get("tier") or "").strip() or tier_for_provider(
            provider_slug, generator_version=meta.get("generator_version", "")
        )
        if tier not in TIERS:
            warnings.append(
                f"{relative_key}: invalid metadata tier '{tier}', using inferred tier"
            )
            tier = tier_for_provider(provider_slug)

        record: dict[str, Any] = {
            "id": record_id,
            "path": root_relative_path,
            "sha256": sha256_file(image_path),
            "label": "synthetic",
            "provider": provider_slug,
            "tier": tier,
            "category": category,
            "variant": "original",
            "origin": "user_generated",
            "split": "test" if lock_test else "unassigned",
            "split_locked": bool(lock_test),
            "width": info["width"],
            "height": info["height"],
            "format": info["format"],
            "source_dataset": "user_generated",
        }
        if prompt_id:
            record["prompt_id"] = prompt_id
        if meta.get("prompt"):
            record["prompt"] = meta["prompt"]
        if meta.get("generator_version"):
            record["generator_version"] = meta["generator_version"]
        if meta.get("generated_at"):
            record["generated_at"] = meta["generated_at"]
        if meta.get("settings"):
            record["settings"] = meta["settings"]
        if meta.get("notes"):
            record["notes"] = meta["notes"]
        if meta.get("license"):
            record["license"] = meta["license"]
        if meta.get("source_url"):
            record["source_url"] = meta["source_url"]

        output.append(record)
        existing_by_path[root_relative_path] = record
        imported += 1

    for unused in sorted(set(metadata) - used_metadata_paths):
        warnings.append(f"Metadata row did not match an imported image: '{unused}'")

    return output, {
        "imported": imported,
        "skipped_existing": skipped_existing,
        "total": len(output),
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# ImageFolder export
# ---------------------------------------------------------------------------

def export_imagefolder(
    records: list[dict],
    root: str | Path,
    output_dir: str | Path,
    *,
    split: str,
    variant: str = "normalized",
    mode: str = "symlink",
    provider: Optional[str] = None,
    category: Optional[str] = None,
) -> dict:
    """Exports one split/variant as output_dir/{real,synthetic}/... for training."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    if mode not in {"symlink", "copy"}:
        raise ValueError("mode must be 'symlink' or 'copy'")

    root_path = Path(root)
    destination_root = Path(output_dir)
    counts: Counter = Counter()
    missing: list[str] = []

    for record in records:
        if record.get("split") != split or record.get("variant") != variant:
            continue
        if provider is not None and record.get("provider") != provider:
            continue
        if category is not None and record.get("category") != category:
            continue
        source_path = root_path / str(record.get("path", ""))
        if not source_path.is_file():
            missing.append(str(source_path))
            continue
        label = str(record.get("label"))
        if label not in LABELS:
            raise ValueError(f"Record {record.get('id')} has invalid label {label!r}")
        target_dir = destination_root / label
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / (
            safe_stem(str(record.get("id"))) + source_path.suffix.lower()
        )
        if target_path.exists() or target_path.is_symlink():
            target_path.unlink()
        if mode == "symlink":
            try:
                target_path.symlink_to(source_path.resolve())
            except OSError:
                shutil.copy2(source_path, target_path)
        else:
            shutil.copy2(source_path, target_path)
        counts[label] += 1

    if missing:
        raise FileNotFoundError(
            "Missing source files during export: " + ", ".join(missing[:5])
        )
    return {
        "exported": int(sum(counts.values())),
        "by_label": dict(sorted(counts.items())),
        "output_dir": str(destination_root),
        "split": split,
        "variant": variant,
        "mode": mode,
    }
