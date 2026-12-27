from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from trueframe import datasets as ds

REPO_ROOT = Path(__file__).resolve().parent.parent


def _dummy_sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _save_pattern(path: Path, *, size=(120, 80), seed: int = 0, value: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    arr = np.clip(arr.astype(np.int16) + value, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def _make_image_record(
    root: Path,
    relative_path: str,
    *,
    record_id: str,
    label: str = "synthetic",
    provider: str = "flux",
    tier: str = "core",
    category: str = "scenes",
    variant: str = "original",
    origin: str = "user_generated",
    split: str = "unassigned",
    **extra,
) -> dict:
    file_path = root / relative_path
    source = root / "__source__" / f"{record_id}.png"
    _save_pattern(source, seed=abs(hash(record_id)) % 100000)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_bytes(source.read_bytes())
    info = ds.image_info(file_path)
    record = {
        "id": record_id,
        "path": relative_path,
        "sha256": ds.sha256_file(file_path),
        "label": label,
        "provider": provider,
        "tier": tier,
        "category": category,
        "variant": variant,
        "origin": origin,
        "split": split,
        "width": info["width"],
        "height": info["height"],
        "format": info["format"],
    }
    record.update(extra)
    return record


def _synthetic_record(record_id: str, *, label: str = "synthetic", provider: str = "flux",
                      parent_id: str | None = None, variant: str = "original",
                      split: str = "unassigned", split_locked: bool = False) -> dict:
    record = {
        "id": record_id,
        "path": f"raw/{record_id}.png",
        "sha256": _dummy_sha(record_id),
        "label": label,
        "provider": provider,
        "tier": "core" if label == "synthetic" else "real",
        "category": "scenes",
        "variant": variant,
        "origin": "derived" if parent_id else "public_dataset",
        "split": split,
        "split_locked": split_locked,
    }
    if parent_id:
        record["parent_id"] = parent_id
    return record


# ---------------------------------------------------------------------------
# Mapping / helpers
# ---------------------------------------------------------------------------

def test_provider_mapping_and_tiers():
    assert ds.slugify("GPT Image 2") == "gpt-image-2"
    mapped = ds.map_generator_model("gpt-image-2.0", "Base")
    assert mapped["provider"] == "gpt-image"
    assert mapped["tier"] == "core"
    assert mapped["generator_version"] == "gpt-image-2.0"

    assert ds.map_generator_model("nano-banana-pro")["provider"] == "nano-banana"
    assert ds.map_generator_model("flux.2-klein-9b")["provider"] == "flux"
    assert ds.map_generator_model("ideogram-3.0")["provider"] == "ideogram"
    assert ds.map_generator_model("z-image-turbo")["provider"] == "z-image"
    assert ds.map_generator_model("some-lora", "LoRA")["tier"] == "broad"
    assert ds.tier_for_provider("hf-some-space__base-model") == "broad"
    assert ds.tier_for_provider("perchance") == "broad"
    assert ds.tier_for_provider("nightcafe") == "mid"
    assert ds.tier_for_provider("real:laion") == "real"

    real = ds.map_openfake_row_metadata({
        "label": "real", "model": "laion", "type": "real",
        "row_id": "r1", "prompt": "a caption",
    })
    assert real["label"] == "real"
    assert real["provider"] == "real:laion"
    assert real["tier"] == "real"
    assert real["source_id"] == "r1"

    fake = ds.map_openfake_row_metadata({
        "label": "fake", "model": "nano-banana-pro", "type": "Base",
        "row_id": "r2", "prompt": "",
    })
    assert fake["label"] == "synthetic"
    assert fake["provider"] == "nano-banana"
    assert fake["tier"] == "core"
    assert fake["source_category"] == "Base"

    with pytest.raises(ValueError):
        ds.map_openfake_row_metadata({"label": "maybe", "model": "flux"})

    mllm = ds.map_mllm_path("images/GPT Image 2/Structure Images/0001.png")
    assert mllm is not None
    assert mllm["provider"] == "gpt-image"
    assert mllm["label"] == "synthetic"
    assert mllm["source_category"] == "Structure Images"
    mllm_real = ds.map_mllm_path("images/Real/Texture Images/0002.jpg")
    assert mllm_real is not None
    assert mllm_real["label"] == "real"
    assert mllm_real["provider"] == "real:mllm"
    assert mllm_real["tier"] == "real"
    assert ds.map_mllm_path("images/FLUX.2/0001.png") is None
    assert ds.map_mllm_path("README.md") is None


def test_manifest_io_roundtrip(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    records = [_synthetic_record("a"), _synthetic_record("b")]
    ds.write_manifest(manifest, records)
    assert ds.read_manifest(manifest) == records
    assert ds.read_manifest(tmp_path / "missing.jsonl") == []
    manifest.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        ds.read_manifest(manifest)


# ---------------------------------------------------------------------------
# Validation / duplicates
# ---------------------------------------------------------------------------

def test_validate_manifest_errors_and_warnings(tmp_path):
    root = tmp_path / "data"
    a = _make_image_record(root, "raw/a.png", record_id="a")
    b = _make_image_record(root, "raw/b.png", record_id="b")
    b["sha256"] = a["sha256"]

    report = ds.validate_manifest([a, b], root=root)
    assert report["ok"] is True
    assert report["n_warnings"] == 1  # same-label exact duplicate original
    assert any("exact duplicate" in warning for warning in report["warnings"])

    conflicting = dict(b, label="real", provider="real:coco", tier="real")
    report = ds.validate_manifest([a, conflicting], root=root)
    assert report["ok"] is False
    assert any("conflicting labels" in error for error in report["errors"])

    missing = dict(a)
    missing.pop("label")
    report = ds.validate_manifest([missing])
    assert any("missing required field 'label'" in error for error in report["errors"])

    duplicate_id = dict(a, path="raw/c.png")
    report = ds.validate_manifest([a, duplicate_id])
    assert any("duplicate id" in error for error in report["errors"])

    traversal = dict(a, path="../outside.png")
    report = ds.validate_manifest([traversal])
    assert any("relative" in error for error in report["errors"])

    absent = dict(a, path="raw/absent.png")
    report = ds.validate_manifest([absent], root=root)
    assert any("file not found" in error for error in report["errors"])

    wrong_hash = dict(a, sha256="0" * 64)
    report = ds.validate_manifest([wrong_hash], root=root, check_hashes=True)
    assert any("sha256 mismatch" in error for error in report["errors"])

    bad_category = dict(a, category="not-a-category")
    assert not ds.validate_manifest([bad_category])["ok"]

    orphan = dict(a, variant="normalized", parent_id="missing-parent")
    report = ds.validate_manifest([orphan])
    assert any("parent_id" in warning for warning in report["warnings"])


def test_validate_split_leakage_and_social_rule():
    parent = _synthetic_record("p", split="train")
    child = _synthetic_record(
        "p__normalized", parent_id="p", variant="normalized", split="test"
    )
    report = ds.validate_manifest([parent, child])
    assert report["ok"] is False
    assert any("spans multiple splits" in error for error in report["errors"])

    social = _synthetic_record(
        "p__social", parent_id="p", variant="social", split="train"
    )
    report = ds.validate_manifest([parent, social])
    assert any("must be in split 'test'" in error for error in report["errors"])


def test_near_duplicates_dhash(tmp_path):
    root = tmp_path
    _save_pattern(root / "a.png", size=(128, 96), seed=5)
    # A near-identical image: same base pattern plus a tiny brightness shift.
    image = Image.open(root / "a.png").convert("RGB")
    arr = np.clip(np.asarray(image, dtype=np.int16) + 1, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(root / "b.png")
    _save_pattern(root / "c.png", size=(128, 96), seed=99, value=80)

    records = [
        {"id": "a", "path": "a.png", "label": "real", "variant": "original"},
        {"id": "b", "path": "b.png", "label": "synthetic", "variant": "original"},
        {"id": "c", "path": "c.png", "label": "real", "variant": "original"},
        {
            "id": "a_norm", "path": "a.png", "label": "real",
            "variant": "normalized",
        },
    ]
    pairs = ds.find_near_duplicates(records, root, threshold=8)
    pair_map = {frozenset((pair["a"], pair["b"])): pair for pair in pairs}
    assert frozenset(("a", "b")) in pair_map
    pair = pair_map[frozenset(("a", "b"))]
    assert pair["distance"] <= 8
    assert pair["same_label"] is False
    assert frozenset(("a", "c")) not in pair_map

    all_pairs = ds.find_near_duplicates(records, root, threshold=64)
    all_pair_keys = {frozenset((pair["a"], pair["b"])) for pair in all_pairs}
    assert frozenset(("a", "c")) in all_pair_keys

    normalized_pairs = ds.find_near_duplicates(
        records, root, threshold=8, variant="normalized"
    )
    assert normalized_pairs == []

    with pytest.raises(ValueError):
        ds.find_near_duplicates(records, root, threshold=65)


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------

def test_allocate_split_counts_edges():
    counts = ds._allocate_split_counts(
        20, val_fraction=0.15, calibration_fraction=0.15, test_fraction=0.15
    )
    assert sum(counts.values()) == 20
    assert counts["train"] >= 1
    assert all(counts[name] >= 1 for name in ("validation", "calibration", "test"))

    counts = ds._allocate_split_counts(
        4, val_fraction=0.15, calibration_fraction=0.15, test_fraction=0.15
    )
    assert sum(counts.values()) == 4
    assert counts == {"train": 1, "validation": 1, "calibration": 1, "test": 1}

    counts = ds._allocate_split_counts(
        1, val_fraction=0.15, calibration_fraction=0.15, test_fraction=0.15
    )
    assert counts == {"train": 1, "validation": 0, "calibration": 0, "test": 0}

    counts = ds._allocate_split_counts(
        2, val_fraction=0.5, calibration_fraction=0.3, test_fraction=0.1
    )
    assert sum(counts.values()) == 2
    assert counts["train"] >= 1

    with pytest.raises(ValueError):
        ds._allocate_split_counts(
            10, val_fraction=0.4, calibration_fraction=0.3, test_fraction=0.3
        )


def test_assign_splits_grouped_holdout_and_locked():
    records: list[dict] = []
    for index in range(12):
        records.append(_synthetic_record(f"flux-{index}", provider="flux"))
    for index in range(4):
        records.append(_synthetic_record(f"z-{index}", provider="z-image"))
    for index in range(8):
        records.append(_synthetic_record(
            f"real-{index}", label="real", provider="real:coco"
        ))
    # Locked external test record and its normalized child.
    records.append(_synthetic_record(
        "locked", label="real", provider="real:docci",
        split="test", split_locked=True,
    ))
    records.append(_synthetic_record(
        "locked__normalized", label="real", provider="real:docci",
        parent_id="locked", variant="normalized", split="test", split_locked=True,
    ))
    # Derived copy of a normal record, and a social copy forcing its group to test.
    records.append(_synthetic_record(
        "flux-0__normalized", parent_id="flux-0", variant="normalized",
        provider="flux",
    ))
    records.append(_synthetic_record(
        "flux-1__normalized", parent_id="flux-1", variant="normalized",
        provider="flux",
    ))
    records.append(_synthetic_record(
        "flux-1__normalized__social", parent_id="flux-1__normalized",
        variant="social", provider="flux",
    ))

    original_copy = [dict(record) for record in records]
    first, stats = ds.assign_splits(
        records,
        seed=7,
        holdout_providers=["z-image", "real:docci"],
    )
    second, _ = ds.assign_splits(
        records,
        seed=7,
        holdout_providers=["z-image", "real:docci"],
    )
    assert records == original_copy  # input not mutated
    assert not ds.validate_manifest(first)["errors"]
    assert ds.validate_manifest(first)["ok"] is True
    assert stats["by_split"]

    split_by_id = {record["id"]: record["split"] for record in first}
    assert split_by_id == {record["id"]: record["split"] for record in second}
    assert split_by_id["flux-0"] == split_by_id["flux-0__normalized"]
    assert split_by_id["flux-1"] == "test"
    assert split_by_id["flux-1__normalized"] == "test"
    assert split_by_id["flux-1__normalized__social"] == "test"
    assert all(split_by_id[f"z-{i}"] == "test" for i in range(4))
    assert split_by_id["locked"] == "test"
    assert split_by_id["locked__normalized"] == "test"
    assert "train" in set(split_by_id.values())

    with pytest.raises(ValueError):
        ds.assign_splits(records, val_fraction=0.5, calibration_fraction=0.3,
                         test_fraction=0.3)


# ---------------------------------------------------------------------------
# Normalization / social copies
# ---------------------------------------------------------------------------

def test_normalize_and_social_manifest(tmp_path):
    root = tmp_path / "data"
    root.mkdir()

    # Make an EXIF-oriented JPEG: stored 400x200, orientation 6 means 200x400.
    real_path = root / "raw" / "real.jpg"
    real_path.parent.mkdir(parents=True)
    image = Image.new("RGB", (400, 200), (120, 140, 160))
    exif = Image.Exif()
    exif[0x0112] = 6
    image.save(real_path, format="JPEG", quality=95, exif=exif)
    real_info = ds.image_info(real_path)
    real_record = {
        "id": "real-1", "path": "raw/real.jpg", "sha256": ds.sha256_file(real_path),
        "label": "real", "provider": "real:coco", "tier": "real",
        "category": "other", "variant": "original", "origin": "public_dataset",
        "split": "validation", "width": real_info["width"],
        "height": real_info["height"], "format": real_info["format"],
        "metadata_stripped": False,
    }

    synth_path = root / "raw" / "synth.png"
    _save_pattern(synth_path, size=(300, 150), seed=3)
    synth_record = {
        "id": "synth-1", "path": "raw/synth.png", "sha256": ds.sha256_file(synth_path),
        "label": "synthetic", "provider": "flux", "tier": "core",
        "category": "scenes", "variant": "original", "origin": "public_dataset",
        "split": "test",
    }

    records, summary = ds.normalize_manifest(
        [real_record, synth_record], root,
        max_side=100, quality=80, image_format="jpeg",
    )
    assert summary["derived"] == 2
    assert len(records) == 4
    normalized = {record["id"]: record for record in records if record["variant"] == "normalized"}
    assert set(normalized) == {"real-1__normalized", "synth-1__normalized"}
    real_norm = normalized["real-1__normalized"]
    assert real_norm["split"] == "validation"
    assert real_norm["parent_id"] == "real-1"
    assert real_norm["metadata_stripped"] is True
    assert real_norm["format"] == "JPEG"
    assert max(real_norm["width"], real_norm["height"]) == 100
    # EXIF orientation 6 applied before resize -> stored 200x400 becomes 50x100.
    assert (real_norm["width"], real_norm["height"]) == (50, 100)
    with Image.open(root / real_norm["path"]) as normalized_image:
        assert normalized_image.getexif().get(0x0112) is None
    assert ds.validate_manifest(records, root=root, check_hashes=True)["ok"] is True

    # Re-running normalization replaces derived records instead of duplicating them.
    again, summary_again = ds.normalize_manifest(records, root, max_side=100, quality=80)
    assert summary_again["derived"] == 2
    assert len(again) == 4
    assert len([r for r in again if r["id"] == "synth-1__normalized"]) == 1

    # Social copies derive only from the test-split synthetic normalized record.
    social_records, social_summary = ds.socialize_manifest(
        again, root, from_variant="normalized", max_side=64, quality=60
    )
    assert social_summary["derived"] == 1
    social = [record for record in social_records if record["variant"] == "social"]
    assert len(social) == 1
    assert social[0]["id"] == "synth-1__normalized__social"
    assert social[0]["split"] == "test"
    assert social[0]["parent_id"] == "synth-1__normalized"
    assert social[0]["metadata_stripped"] is True
    assert max(social[0]["width"], social[0]["height"]) == 64
    assert ds.validate_manifest(social_records, root=root, check_hashes=True)["ok"] is True

    # No test records -> no social copies.
    _, empty_summary = ds.socialize_manifest(
        [real_record], root, from_variant="original"
    )
    assert empty_summary["derived"] == 0

    with pytest.raises(ValueError):
        ds.socialize_manifest(again, root, from_variant="social")
    with pytest.raises(ValueError):
        ds.derive_image_file(real_path, root / "x.bmp", image_format="bmp")


# ---------------------------------------------------------------------------
# Manual generation import / export / stats
# ---------------------------------------------------------------------------

def test_import_generated_with_metadata_and_idempotence(tmp_path):
    root = tmp_path / "data"
    _save_pattern(
        root / "generated" / "adobe-firefly" / "documents_text" / "P19_01.png",
        size=(160, 100), seed=1,
    )
    _save_pattern(
        root / "generated" / "hf-some-space__some-base" / "people" / "P08_01.png",
        size=(100, 160), seed=2,
    )
    log = tmp_path / "generation_log.csv"
    log.write_text(
        "relative_path,provider,category,prompt_id,prompt,generator_version,"
        "generated_at,settings,notes\n"
        "adobe-firefly/documents_text/P19_01.png,adobe-firefly,documents_text,P19,"
        "\"A fictional cafe menu\",firefly-image-model-4,2026-12-27,"
        "\"aspect=1:1; style=photo\",sample\n"
        "unmatched/file.png,flux,scenes,P01,,,,\n",
        encoding="utf-8",
    )

    records, summary = ds.import_generated(
        [], root, "generated", metadata_csv=log
    )
    assert summary["imported"] == 2
    assert len(summary["warnings"]) == 1
    assert "did not match" in summary["warnings"][0]
    by_provider = {record["provider"]: record for record in records}
    firefly = by_provider["adobe-firefly"]
    assert firefly["label"] == "synthetic"
    assert firefly["tier"] == "mid"
    assert firefly["category"] == "documents_text"
    assert firefly["prompt_id"] == "P19"
    assert firefly["prompt"] == "A fictional cafe menu"
    assert firefly["generator_version"] == "firefly-image-model-4"
    assert firefly["generated_at"] == "2026-12-27"
    assert firefly["settings"] == "aspect=1:1; style=photo"
    assert firefly["split"] == "unassigned"
    assert firefly["split_locked"] is False
    assert firefly["origin"] == "user_generated"
    assert firefly["sha256"] == ds.sha256_file(root / firefly["path"])
    hf = by_provider["hf-some-space__some-base"]
    assert hf["tier"] == "broad"
    assert hf["prompt_id"] == "P08"
    assert ds.validate_manifest(records, root=root, check_hashes=True)["ok"] is True

    again, again_summary = ds.import_generated(records, root, "generated")
    assert again_summary["imported"] == 0
    assert again_summary["skipped_existing"] == 2
    assert len(again) == 2

    # Locked fresh-validation import.
    _save_pattern(
        root / "fresh-validation" / "nano-banana" / "scenes" / "P01_01.png",
        seed=3,
    )
    locked, locked_summary = ds.import_generated(
        records, root, "fresh-validation", lock_test=True
    )
    assert locked_summary["imported"] == 1
    fresh = [record for record in locked if record["provider"] == "nano-banana"][0]
    assert fresh["tier"] == "core"
    assert fresh["split"] == "test"
    assert fresh["split_locked"] is True

    # Invalid layouts/categories are rejected with clear errors.
    _save_pattern(root / "bad" / "provider" / "flat.png", seed=4)
    with pytest.raises(ValueError, match="must follow"):
        ds.import_generated([], root, "bad")
    _save_pattern(root / "badcat" / "flux" / "unknown" / "P01_01.png", seed=5)
    with pytest.raises(ValueError, match="Invalid category"):
        ds.import_generated([], root, "badcat")

    # Filename without prompt ID still imports with a warning.
    _save_pattern(root / "noid" / "flux" / "scenes" / "random.png", seed=6)
    noid_records, noid_summary = ds.import_generated([], root, "noid")
    assert noid_summary["imported"] == 1
    assert "prompt ID" in noid_summary["warnings"][0]
    assert "prompt_id" not in noid_records[0]

    bad_log = tmp_path / "bad.csv"
    bad_log.write_text("path,prompt\nx,y\n", encoding="utf-8")
    with pytest.raises(ValueError, match="relative_path"):
        ds.import_generated([], root, "generated", metadata_csv=bad_log)


def test_export_imagefolder_and_stats(tmp_path):
    root = tmp_path / "data"
    real = _make_image_record(
        root, "normalized/real/r1.jpg", record_id="r1", label="real",
        provider="real:coco", tier="real", variant="normalized",
        origin="derived", split="train", parent_id="r1-orig",
    )
    synth = _make_image_record(
        root, "normalized/synthetic/s1.jpg", record_id="s1",
        variant="normalized", origin="derived", split="train",
        parent_id="s1-orig",
    )
    other_split = _make_image_record(
        root, "normalized/synthetic/s2.jpg", record_id="s2",
        variant="normalized", origin="derived", split="test",
        parent_id="s2-orig",
    )
    # Parents are required for validation, but export does not use the manifest.
    records = [real, synth, other_split]

    out = tmp_path / "export_train"
    summary = ds.export_imagefolder(
        records, root, out, split="train", variant="normalized"
    )
    assert summary["exported"] == 2
    assert summary["by_label"] == {"real": 1, "synthetic": 1}
    assert (out / "real" / "r1.jpg").is_file()
    assert (out / "synthetic" / "s1.jpg").is_file()
    assert (out / "real" / "r1.jpg").is_symlink()

    filtered = ds.export_imagefolder(
        records, root, tmp_path / "export_flux", split="train",
        variant="normalized", mode="copy", provider="flux",
    )
    assert filtered["exported"] == 1
    assert not (tmp_path / "export_flux" / "real").exists()
    assert (tmp_path / "export_flux" / "synthetic" / "s1.jpg").is_file()

    with pytest.raises(ValueError):
        ds.export_imagefolder(records, root, tmp_path / "x", split="nope")
    with pytest.raises(ValueError):
        ds.export_imagefolder(records, root, tmp_path / "x", split="train",
                              variant="normalized", mode="hardlink")

    stats = ds.summarize_manifest(records)
    assert stats["n_records"] == 3
    assert stats["by_split"] == {"test": 1, "train": 2}
    assert stats["by_provider_label"]["flux|synthetic"] == 2


# ---------------------------------------------------------------------------
# CLI integration
# ---------------------------------------------------------------------------

def test_dataset_cli_lifecycle(tmp_path):
    root = tmp_path / "data"
    for index in range(4):
        _save_pattern(
            root / "generated" / "adobe-firefly" / "scenes" / f"P01_0{index + 1}.png",
            seed=10 + index,
        )
    for index in range(4):
        _save_pattern(
            root / "generated" / "nightcafe" / "people" / f"P08_0{index + 1}.png",
            seed=20 + index,
        )
    for index in range(4):
        _save_pattern(
            root / "generated" / "perchance" / "ui_screenshots"
            / f"P25_0{index + 1}.png",
            seed=30 + index,
        )

    manifest = root / "manifest.jsonl"
    # Seed real records so both classes exist.
    real_records = []
    for index in range(4):
        rel = f"raw/real/real_{index}.png"
        _save_pattern(root / rel, size=(80, 60), seed=40 + index)
        info = ds.image_info(root / rel)
        real_records.append({
            "id": f"real-{index}", "path": rel, "sha256": ds.sha256_file(root / rel),
            "label": "real", "provider": "real:coco", "tier": "real",
            "category": "other", "variant": "original", "origin": "public_dataset",
            "split": "unassigned", "width": info["width"],
            "height": info["height"], "format": info["format"],
        })
    ds.write_manifest(manifest, real_records)

    def run(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "dataset.py"), *args],
            cwd=REPO_ROOT, capture_output=True, text=True, check=False,
        )

    result = run(
        "import-generated", "--root", str(root), "--source-dir", "generated",
        "--manifest", str(manifest),
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["imported"] == 12

    result = run("stats", "--manifest", str(manifest), "--json")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["by_label"] == {"real": 4, "synthetic": 12}

    result = run(
        "validate", "--manifest", str(manifest), "--root", str(root),
        "--check-hashes",
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["ok"] is True

    result = run(
        "normalize", "--manifest", str(manifest), "--root", str(root),
        "--max-side", "64", "--quality", "80",
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["derived"] == 16

    result = run(
        "split", "--manifest", str(manifest), "--seed", "5",
        "--holdout-provider", "nightcafe",
    )
    assert result.returncode == 0, result.stderr
    split_stats = json.loads(result.stdout)
    assert split_stats["n_records"] == 32
    assert split_stats["by_split"]["test"] == 14  # original + normalized pairs

    records = ds.read_manifest(manifest)
    split_by_id = {record["id"]: record["split"] for record in records}
    assert all(
        split_by_id[record["id"]] == "test"
        for record in records if record["provider"] == "nightcafe"
    )
    assert ds.validate_manifest(records)["ok"] is True

    result = run(
        "social", "--manifest", str(manifest), "--root", str(root),
        "--from-variant", "normalized", "--max-side", "48", "--quality", "60",
    )
    assert result.returncode == 0, result.stderr
    social_summary = json.loads(result.stdout)
    assert social_summary["derived"] >= 1
    records = ds.read_manifest(manifest)
    assert all(
        record["split"] == "test" for record in records
        if record["variant"] == "social"
    )
    assert ds.validate_manifest(
        records, root=root, check_hashes=True
    )["ok"] is True

    export_dir = root / "export" / "train"
    result = run(
        "export", "--manifest", str(manifest), "--root", str(root),
        "--split", "train", "--variant", "normalized", "--output", str(export_dir),
    )
    assert result.returncode == 0, result.stderr
    assert (export_dir / "real").is_dir()
    assert (export_dir / "synthetic").is_dir()
    assert any((export_dir / "real").iterdir())
    assert any((export_dir / "synthetic").iterdir())

    result = run(
        "dedupe", "--manifest", str(manifest), "--root", str(root),
        "--variant", "original",
    )
    assert result.returncode == 0, result.stderr
    assert "n_pairs" in json.loads(result.stdout)


# ---------------------------------------------------------------------------
# Public subset fetchers (with fake datasets/HF modules; no network)
# ---------------------------------------------------------------------------

def test_fetch_openfake_subset_with_fake_datasets(tmp_path):
    extra = tmp_path / "fake_modules"
    extra.mkdir()
    (extra / "datasets.py").write_text(
        """
from PIL import Image

class FakeImage:
    def __init__(self, color, mode="RGB"):
        self.color = color
        self.mode = mode

    def save(self, path, format=None):
        Image.new("RGB", (32, 24), self.color).save(path, format=format or "PNG")

    def convert(self, mode):
        return self

def load_dataset(*args, **kwargs):
    return iter([
        {"label": "fake", "model": "flux.1-dev", "type": "Base",
         "row_id": "f1", "prompt": "p1", "image": FakeImage((10, 20, 30))},
        {"label": "fake", "model": "flux.1-dev", "type": "Base",
         "row_id": "f2", "prompt": "p2", "image": FakeImage((40, 50, 60))},
        {"label": "fake", "model": "flux.1-dev", "type": "Base",
         "row_id": "f3", "prompt": "p3", "image": FakeImage((70, 80, 90))},
        {"label": "real", "model": "laion", "type": "real",
         "row_id": "r1", "prompt": "p4", "image": FakeImage((100, 110, 120))},
        {"label": "fake", "model": "nano-banana-pro", "type": "Base",
         "row_id": "n1", "prompt": "p5", "image": FakeImage((130, 140, 150))},
    ])
""",
        encoding="utf-8",
    )
    root = tmp_path / "data"
    manifest = root / "manifest.jsonl"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(extra) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "fetch_public_subset.py"),
            "openfake", "--root", str(root), "--manifest", str(manifest),
            "--providers", "flux,real:laion",
            "--max-per-provider", "2", "--max-total", "3",
        ],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["imported"] == 3
    assert summary["by_provider"] == {"flux": 2, "real:laion": 1}
    assert summary["imported_real"] == 1
    assert summary["imported_synthetic"] == 2
    assert summary["stopped_reason"] == "max-total reached"

    records = ds.read_manifest(manifest)
    assert len(records) == 3
    assert all(record["split"] == "unassigned" for record in records)
    assert all(record["split_locked"] is False for record in records)
    assert all(record["license"] == "cc-by-nc-4.0" for record in records)
    assert all(record["source_dataset"] == ds.OPENFAKE_DATASET for record in records)
    assert all(record["format"] == "PNG" for record in records)
    assert all(record["metadata_stripped"] is True for record in records)
    assert ds.validate_manifest(records, root=root, check_hashes=True)["ok"] is True


def test_fetch_mllm_subset_with_fake_hf_hub(tmp_path):
    extra = tmp_path / "fake_modules"
    extra.mkdir()
    (extra / "huggingface_hub.py").write_text(
        """
import zlib
from pathlib import Path
from PIL import Image

class Thing:
    def __init__(self, path, size=None):
        self.path = path
        self.size = size

class HfApi:
    def list_repo_tree(self, **kwargs):
        return [
            Thing("images", None),
            Thing("images/FLUX.2/Texture Images/0001.png", 100),
            Thing("images/FLUX.2/Texture Images/0002.png", 100),
            Thing("images/FLUX.2/Texture Images/0003.png", 100),
            Thing("images/GPT Image 2/Structure Images/0001.png", 100),
            Thing("images/GPT Image 2/Structure Images/0002.png", 100),
            Thing("images/Nano Banana 2/Hybrid Images/0001.png", 100),
            Thing("images/Qwen Image 2.1/Texture Images/0001.png", 100),
            Thing("images/Real/Texture Images/0001.jpg", 100),
            Thing("images/Real/Texture Images/0002.jpg", 100),
            Thing("README.md", 100),
        ]

def hf_hub_download(repo_id, filename, repo_type=None, revision=None):
    cache = Path(__file__).resolve().parent / "cache" / filename
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        value = zlib.crc32(filename.encode("utf-8"))
        color = (value % 251, (value // 251) % 251, (value // 63001) % 251)
        fmt = "JPEG" if filename.lower().endswith((".jpg", ".jpeg")) else "PNG"
        Image.new("RGB", (48, 32), color).save(cache, format=fmt)
    return str(cache)
""",
        encoding="utf-8",
    )
    root = tmp_path / "data"
    manifest = root / "manifest.jsonl"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(extra) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "fetch_public_subset.py"),
            "mllm", "--root", str(root), "--manifest", str(manifest),
            "--max-per-provider", "2", "--max-total", "6", "--lock-test",
        ],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["imported"] == 6
    assert summary["imported_real"] == 1
    assert summary["by_provider"]["flux"] == 2
    assert summary["lock_test"] is True

    records = ds.read_manifest(manifest)
    assert len(records) == 6
    assert all(record["split"] == "test" for record in records)
    assert all(record["split_locked"] is True for record in records)
    assert all(record["license"] == "apache-2.0" for record in records)
    real = [record for record in records if record["label"] == "real"]
    assert len(real) == 1
    assert real[0]["provider"] == "real:mllm"
    assert real[0]["path"].endswith(".jpg")
    assert ds.validate_manifest(records, root=root, check_hashes=True)["ok"] is True

