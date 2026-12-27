#!/usr/bin/env python3
# scripts/fetch_public_subset.py
#
# Small, opt-in subset fetchers for the two public datasets used by TrueFrame:
#   openfake  ComplexDataLab/OpenFake (streaming via `datasets`)
#   mllm      zr-zhang/MLLM-Generated-Image-Detection-Dataset (HF Hub files)
#
# Both commands cap downloads by default (20 per provider, 50 total), never run
# automatically during analysis, and append records to the local manifest.
# Install optional dependencies with: pip install -e ".[data]"

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trueframe.datasets import (  # noqa: E402
    MLLM_DATASET,
    OPENFAKE_DATASET,
    image_info,
    map_mllm_path,
    map_openfake_row_metadata,
    read_manifest,
    safe_stem,
    sha256_file,
    slugify,
    validate_manifest,
    write_manifest,
)


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True))


def _parse_providers(value: str) -> set[str]:
    return {item.strip() for item in str(value or "").split(",") if item.strip()}


def _prepare_existing(manifest_path: Path) -> tuple[list[dict], set[str]]:
    existing = read_manifest(manifest_path)
    existing_paths = {
        str(record.get("path")) for record in existing if record.get("path")
    }
    return existing, existing_paths


def _dedupe_id(record_id: str, existing_ids: set[str], extra: str = "") -> str:
    candidate = record_id
    if candidate in existing_ids:
        suffix = sha256_text(extra or record_id)[:8]
        candidate = f"{record_id}-{suffix}"
    counter = 2
    while candidate in existing_ids:
        candidate = f"{record_id}-{counter}"
        counter += 1
    return candidate


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _interleave_mllm_paths(candidate_paths: list[str]) -> list[str]:
    """Round-robin across providers so small subsets include every class/provider."""
    grouped: dict[str, list[str]] = defaultdict(list)
    for path in sorted(candidate_paths):
        meta = map_mllm_path(path)
        if meta is not None:
            grouped[meta["provider"]].append(path)
    ordered: list[str] = []
    providers = sorted(grouped)
    index = 0
    while True:
        added = False
        for provider in providers:
            provider_paths = grouped[provider]
            if index < len(provider_paths):
                ordered.append(provider_paths[index])
                added = True
        if not added:
            break
        index += 1
    return ordered


def _common_manifest_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", default="data", help="Local dataset root.")
    parser.add_argument(
        "--manifest",
        default=None,
        help="Manifest JSONL path (default: <root>/manifest.jsonl).",
    )
    parser.add_argument(
        "--max-per-provider", type=int, default=20,
        help="Maximum newly imported images per provider (default: 20).",
    )
    parser.add_argument(
        "--max-total", type=int, default=50,
        help="Maximum newly imported images in this run (default: 50; 0 = no cap).",
    )
    parser.add_argument(
        "--max-scan", type=int, default=50000,
        help="Maximum source rows/paths to inspect (default: 50000).",
    )
    parser.add_argument(
        "--providers", default="",
        help="Optional comma-separated provider slugs to keep.",
    )
    parser.add_argument(
        "--lock-test", action="store_true",
        help="Mark imported records as split=test with split_locked=true.",
    )


def _resolved_manifest(args: argparse.Namespace) -> Path:
    if args.manifest:
        return Path(args.manifest)
    return Path(args.root) / "manifest.jsonl"


def _finish_manifest(
    manifest_path: Path,
    existing: list[dict],
    imported: list[dict],
    summary: dict,
) -> int:
    records = existing + imported
    report = validate_manifest(records)
    if not report["ok"]:
        print("Error: fetched records failed manifest validation.", file=sys.stderr)
        _print_json(report)
        return 1
    write_manifest(manifest_path, records)
    _print_json(summary)
    return 0


def cmd_openfake(args: argparse.Namespace) -> int:
    if args.max_per_provider <= 0 or args.max_total < 0 or args.max_scan <= 0:
        print("Error: quota arguments must be positive (max-total 0 = uncapped).",
              file=sys.stderr)
        return 2
    try:
        from datasets import load_dataset
    except Exception as exc:
        print(
            "Error: the OpenFake fetcher needs the optional data dependencies "
            f"({exc}). Install with: pip install -e \".[data]\"",
            file=sys.stderr,
        )
        return 2

    root = Path(args.root)
    manifest_path = _resolved_manifest(args)
    existing, existing_paths = _prepare_existing(manifest_path)
    existing_ids = {str(record.get("id")) for record in existing}
    providers_filter = _parse_providers(args.providers)
    lock_test = bool(args.lock_test or args.split == "test" or args.config == "reddit")

    try:
        stream = load_dataset(
            OPENFAKE_DATASET,
            args.config,
            split=args.split,
            streaming=True,
            revision=args.revision,
        )
    except Exception as exc:
        print(f"Error: could not open {OPENFAKE_DATASET}: {exc}", file=sys.stderr)
        return 2

    imported: list[dict] = []
    imported_counts: Counter = Counter()
    seen_counts: Counter = Counter()
    warnings: list[str] = []
    scanned = 0
    stopped_reason = "source exhausted"

    for row in stream:
        if scanned >= args.max_scan:
            stopped_reason = "max-scan reached"
            break
        if args.max_total and len(imported) >= args.max_total:
            stopped_reason = "max-total reached"
            break
        if providers_filter and all(
            seen_counts[provider] >= args.max_per_provider
            for provider in providers_filter
        ):
            stopped_reason = "all requested provider quotas reached"
            break
        scanned += 1
        try:
            meta = map_openfake_row_metadata(row)
        except Exception as exc:
            warnings.append(f"row {scanned}: skipped ({exc})")
            continue
        provider = meta["provider"]
        if providers_filter and provider not in providers_filter:
            continue
        if seen_counts[provider] >= args.max_per_provider:
            continue

        source_id = meta.get("source_id") or f"row-{scanned}"
        record_id = _dedupe_id(
            f"of-{slugify(source_id)}", existing_ids, extra=f"{args.split}:{scanned}"
        )
        relative_path = (
            Path("raw") / "openfake" / slugify(args.config) / slugify(args.split)
            / slugify(provider) / f"{safe_stem(record_id)}.png"
        )
        if relative_path.as_posix() in existing_paths:
            seen_counts[provider] += 1
            continue

        image = row.get("image")
        if image is None or not hasattr(image, "save"):
            warnings.append(f"row {scanned}: missing/unsupported image object")
            continue
        destination = root / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            if getattr(image, "mode", "RGB") not in {"RGB", "RGBA", "L"}:
                image = image.convert("RGB")
            # Public HF datasets are decoded to pixels; save losslessly as PNG.
            image.save(destination, format="PNG")
        except Exception as exc:
            warnings.append(f"row {scanned}: failed to save image ({exc})")
            if destination.exists():
                destination.unlink()
            continue

        info = image_info(destination)
        record: dict = {
            "id": record_id,
            "path": relative_path.as_posix(),
            "sha256": sha256_file(destination),
            "label": meta["label"],
            "provider": provider,
            "tier": meta["tier"],
            "category": "other",
            "variant": "original",
            "origin": "public_dataset",
            "split": "test" if lock_test else "unassigned",
            "split_locked": lock_test,
            "width": info["width"],
            "height": info["height"],
            "format": info["format"],
            "metadata_stripped": True,
            "source_dataset": OPENFAKE_DATASET,
            "source_id": meta.get("source_id"),
            "source_split": args.split,
            "source_dataset_revision": args.revision,
            "source_url": f"https://huggingface.co/datasets/{OPENFAKE_DATASET}",
            "license": "cc-by-nc-4.0",
            "license_notes": (
                "OpenFake v2+; some provider subsets carry non-commercial terms. "
                "Keep local; do not redistribute."
            ),
        }
        for key in (
            "generator_version", "prompt", "source_category", "release_date"
        ):
            if meta.get(key):
                record[key] = meta[key]

        imported.append(record)
        existing_ids.add(record_id)
        existing_paths.add(relative_path.as_posix())
        imported_counts[provider] += 1
        seen_counts[provider] += 1

    summary = {
        "dataset": OPENFAKE_DATASET,
        "config": args.config,
        "split": args.split,
        "revision": args.revision,
        "scanned": scanned,
        "imported": len(imported),
        "by_provider": dict(sorted(imported_counts.items())),
        "imported_real": sum(1 for record in imported if record["label"] == "real"),
        "imported_synthetic": sum(
            1 for record in imported if record["label"] == "synthetic"
        ),
        "lock_test": lock_test,
        "stopped_reason": stopped_reason,
        "warnings": warnings[:20],
        "n_warnings": len(warnings),
        "manifest": str(manifest_path),
    }
    return _finish_manifest(manifest_path, existing, imported, summary)


def cmd_mllm(args: argparse.Namespace) -> int:
    if args.max_per_provider <= 0 or args.max_total < 0 or args.max_scan <= 0:
        print("Error: quota arguments must be positive (max-total 0 = uncapped).",
              file=sys.stderr)
        return 2
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except Exception as exc:
        print(
            "Error: the MLLM fetcher needs huggingface_hub "
            f"({exc}). Install with: pip install -e \".[data]\"",
            file=sys.stderr,
        )
        return 2

    root = Path(args.root)
    manifest_path = _resolved_manifest(args)
    existing, existing_paths = _prepare_existing(manifest_path)
    existing_ids = {str(record.get("id")) for record in existing}
    providers_filter = _parse_providers(args.providers)

    api = HfApi()
    try:
        tree_kwargs = {"repo_id": MLLM_DATASET, "repo_type": "dataset",
                       "path_in_repo": "images", "recursive": True}
        if args.revision:
            tree_kwargs["revision"] = args.revision
        items = list(api.list_repo_tree(**tree_kwargs))
    except Exception as exc:
        print(f"Error: could not list {MLLM_DATASET}: {exc}", file=sys.stderr)
        return 2

    candidate_paths: list[str] = []
    for item in items:
        if getattr(item, "size", None) is None:
            continue  # directory entry
        path = str(getattr(item, "path", ""))
        if map_mllm_path(path) is not None:
            candidate_paths.append(path)
    candidate_paths = _interleave_mllm_paths(candidate_paths)

    imported: list[dict] = []
    imported_counts: Counter = Counter()
    seen_counts: Counter = Counter()
    warnings: list[str] = []
    scanned = 0
    stopped_reason = "source exhausted"

    for path_in_repo in candidate_paths:
        if scanned >= args.max_scan:
            stopped_reason = "max-scan reached"
            break
        if args.max_total and len(imported) >= args.max_total:
            stopped_reason = "max-total reached"
            break
        meta = map_mllm_path(path_in_repo)
        if meta is None:
            continue
        scanned += 1
        provider = meta["provider"]
        if providers_filter and provider not in providers_filter:
            continue
        if seen_counts[provider] >= args.max_per_provider:
            continue

        record_id = _dedupe_id(
            "mllm-"
            + slugify(provider)
            + "-"
            + slugify(meta["source_category"] or "other")
            + "-"
            + slugify(Path(path_in_repo).stem),
            existing_ids,
            extra=path_in_repo,
        )
        suffix = Path(path_in_repo).suffix.lower() or ".png"
        relative_path = (
            Path("raw") / "mllm" / slugify(provider)
            / f"{safe_stem(record_id)}{suffix}"
        )
        if relative_path.as_posix() in existing_paths:
            seen_counts[provider] += 1
            continue

        destination = root / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            download_kwargs = {
                "repo_id": MLLM_DATASET,
                "filename": path_in_repo,
                "repo_type": "dataset",
            }
            if args.revision:
                download_kwargs["revision"] = args.revision
            cached_path = hf_hub_download(**download_kwargs)
            shutil.copy2(cached_path, destination)
            info = image_info(destination)
        except Exception as exc:
            warnings.append(f"{path_in_repo}: failed to fetch ({exc})")
            if destination.exists():
                destination.unlink()
            continue

        record: dict = {
            "id": record_id,
            "path": relative_path.as_posix(),
            "sha256": sha256_file(destination),
            "label": meta["label"],
            "provider": provider,
            "tier": meta["tier"],
            "category": "other",
            "variant": "original",
            "origin": "public_dataset",
            "split": "test" if args.lock_test else "unassigned",
            "split_locked": bool(args.lock_test),
            "width": info["width"],
            "height": info["height"],
            "format": info["format"],
            "source_dataset": MLLM_DATASET,
            "source_id": path_in_repo,
            "source_category": meta.get("source_category"),
            "source_url": (
                f"https://huggingface.co/datasets/{MLLM_DATASET}/blob/main/"
                f"{quote(path_in_repo, safe='/')}"
            ),
            "license": "apache-2.0",
            "license_notes": (
                "Dataset README adds a research-only restriction; keep local and "
                "do not redistribute."
            ),
        }
        if meta.get("generator_version"):
            record["generator_version"] = meta["generator_version"]

        imported.append(record)
        existing_ids.add(record_id)
        existing_paths.add(relative_path.as_posix())
        imported_counts[provider] += 1
        seen_counts[provider] += 1

    summary = {
        "dataset": MLLM_DATASET,
        "scanned": scanned,
        "imported": len(imported),
        "by_provider": dict(sorted(imported_counts.items())),
        "imported_real": sum(1 for record in imported if record["label"] == "real"),
        "imported_synthetic": sum(
            1 for record in imported if record["label"] == "synthetic"
        ),
        "lock_test": bool(args.lock_test),
        "stopped_reason": stopped_reason,
        "warnings": warnings[:20],
        "n_warnings": len(warnings),
        "manifest": str(manifest_path),
    }
    return _finish_manifest(manifest_path, existing, imported, summary)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fetch_public_subset.py",
        description=(
            "Fetch small labelled subsets from public AI-image detection datasets. "
            "Quotas are capped by default; nothing is downloaded by analysis."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    openfake_parser = subparsers.add_parser(
        "openfake", help="Stream a subset from ComplexDataLab/OpenFake."
    )
    _common_manifest_args(openfake_parser)
    openfake_parser.add_argument("--config", default="core")
    openfake_parser.add_argument("--split", default="train")
    openfake_parser.add_argument(
        "--revision", default="v2.0",
        help="OpenFake revision/tag (default: v2.0 frozen core benchmark).",
    )
    openfake_parser.set_defaults(func=cmd_openfake)

    mllm_parser = subparsers.add_parser(
        "mllm", help="Fetch a subset from the MLLM-Generated Image Dataset."
    )
    _common_manifest_args(mllm_parser)
    mllm_parser.add_argument(
        "--revision", default=None,
        help="Optional Hugging Face dataset revision/commit.",
    )
    mllm_parser.set_defaults(func=cmd_mllm)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
