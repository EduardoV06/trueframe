#!/usr/bin/env python3
# scripts/dataset.py
#
# Local dataset preparation CLI for TrueFrame:
#   validate | stats | import-generated | normalize | split | social | dedupe | export
#
# No dataset is downloaded by this script. All paths in the manifest are relative
# to --root (default: data), and no network access is performed.

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trueframe.datasets import (  # noqa: E402
    CATEGORIES,
    SPLITS,
    VARIANTS,
    assign_splits,
    export_imagefolder,
    find_near_duplicates,
    import_generated,
    normalize_manifest,
    read_manifest,
    socialize_manifest,
    summarize_manifest,
    validate_manifest,
    write_manifest,
)


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True))


def _print_stats_human(stats: dict) -> None:
    print(f"Records: {stats['n_records']}")
    for title, key in (
        ("Label", "by_label"),
        ("Split", "by_split"),
        ("Variant", "by_variant"),
        ("Tier", "by_tier"),
        ("Category", "by_category"),
        ("Provider", "by_provider"),
    ):
        values = stats.get(key) or {}
        if values:
            rendered = ", ".join(f"{name}={count}" for name, count in values.items())
            print(f"{title}: {rendered}")
    if stats.get("by_split_label"):
        print("Split x label:")
        for name, count in stats["by_split_label"].items():
            print(f"  {name}: {count}")


def _write_checked(manifest: Path, records: list[dict], root: Optional[str]) -> bool:
    report = validate_manifest(records, root=root)
    if not report["ok"]:
        print("Validation failed; manifest was not written.", file=sys.stderr)
        _print_json(report)
        return False
    write_manifest(manifest, records)
    return True


def cmd_validate(args: argparse.Namespace) -> int:
    records = read_manifest(args.manifest)
    report = validate_manifest(
        records, root=args.root, check_hashes=args.check_hashes
    )
    if args.near_duplicates:
        if not args.root:
            print("Error: --near-duplicates requires --root.", file=sys.stderr)
            return 2
        pairs = find_near_duplicates(
            records,
            args.root,
            threshold=args.near_threshold,
            variant=args.near_variant,
        )
        for pair in pairs:
            report["warnings"].append(
                f"near-duplicate pair {pair['a']} / {pair['b']} "
                f"(distance={pair['distance']}, labels={pair['label_a']}/"
                f"{pair['label_b']})"
            )
        report["n_warnings"] = len(report["warnings"])
        report["near_duplicates"] = pairs
    _print_json(report)
    return 0 if report["ok"] else 1


def cmd_stats(args: argparse.Namespace) -> int:
    records = read_manifest(args.manifest)
    stats = summarize_manifest(records)
    if args.json:
        _print_json(stats)
    else:
        _print_stats_human(stats)
    return 0


def cmd_import_generated(args: argparse.Namespace) -> int:
    existing = read_manifest(args.manifest)
    records, summary = import_generated(
        existing,
        args.root,
        source_dir=args.source_dir,
        lock_test=args.lock_test,
        metadata_csv=args.metadata_csv,
    )
    if not _write_checked(args.manifest, records, args.root):
        return 1
    _print_json(summary)
    return 0


def cmd_normalize(args: argparse.Namespace) -> int:
    records = read_manifest(args.manifest)
    updated, summary = normalize_manifest(
        records,
        args.root,
        max_side=args.max_side,
        quality=args.quality,
        image_format=args.format,
        output_dir=args.output_dir,
    )
    if summary["derived"] == 0:
        print("Error: manifest contains no original records to normalize.", file=sys.stderr)
        return 2
    if not _write_checked(args.manifest, updated, args.root):
        return 1
    _print_json({**summary, "manifest": str(args.manifest)})
    return 0


def cmd_social(args: argparse.Namespace) -> int:
    records = read_manifest(args.manifest)
    updated, summary = socialize_manifest(
        records,
        args.root,
        from_variant=args.from_variant,
        max_side=args.max_side,
        quality=args.quality,
        output_dir=args.output_dir,
    )
    if summary["derived"] == 0:
        print(
            "Error: no test-split records with variant "
            f"'{args.from_variant}' to derive social copies from. "
            "Assign splits first (locked test records or --holdout-provider).",
            file=sys.stderr,
        )
        return 2
    if not _write_checked(args.manifest, updated, args.root):
        return 1
    _print_json({**summary, "manifest": str(args.manifest)})
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    records = read_manifest(args.manifest)
    updated, stats = assign_splits(
        records,
        seed=args.seed,
        val_fraction=args.val_fraction,
        calibration_fraction=args.calibration_fraction,
        test_fraction=args.test_fraction,
        holdout_providers=args.holdout_provider or [],
    )
    if not _write_checked(args.manifest, updated, None):
        return 1
    _print_json(stats)
    return 0


def cmd_dedupe(args: argparse.Namespace) -> int:
    records = read_manifest(args.manifest)
    pairs = find_near_duplicates(
        records,
        args.root,
        threshold=args.threshold,
        variant=args.variant,
    )
    payload = {
        "n_records": len(records),
        "variant": args.variant,
        "threshold": args.threshold,
        "n_pairs": len(pairs),
        "n_cross_label_pairs": sum(1 for pair in pairs if not pair["same_label"]),
        "pairs": pairs,
    }
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Saved duplicate report to {output_path}")
    _print_json(payload)
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    records = read_manifest(args.manifest)
    summary = export_imagefolder(
        records,
        args.root,
        args.output,
        split=args.split,
        variant=args.variant,
        mode=args.mode,
        provider=args.provider,
        category=args.category,
    )
    _print_json(summary)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dataset.py",
        description="TrueFrame local dataset manifest and derivation tooling.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser(
        "validate", help="Validate manifest schema, duplicates and split leakage."
    )
    validate_parser.add_argument("--manifest", required=True)
    validate_parser.add_argument("--root", default=None)
    validate_parser.add_argument("--check-hashes", action="store_true")
    validate_parser.add_argument("--near-duplicates", action="store_true")
    validate_parser.add_argument("--near-threshold", type=int, default=8)
    validate_parser.add_argument(
        "--near-variant", choices=VARIANTS, default="original"
    )
    validate_parser.set_defaults(func=cmd_validate)

    stats_parser = subparsers.add_parser("stats", help="Show manifest counts.")
    stats_parser.add_argument("--manifest", required=True)
    stats_parser.add_argument("--json", action="store_true")
    stats_parser.set_defaults(func=cmd_stats)

    import_parser = subparsers.add_parser(
        "import-generated",
        help="Import manual generations from <source-dir>/<provider>/<category>/.",
    )
    import_parser.add_argument("--manifest", required=True)
    import_parser.add_argument("--root", default="data")
    import_parser.add_argument("--source-dir", required=True)
    import_parser.add_argument("--metadata-csv", default=None)
    import_parser.add_argument("--lock-test", action="store_true")
    import_parser.set_defaults(func=cmd_import_generated)

    normalize_parser = subparsers.add_parser(
        "normalize", help="Create metadata-stripped normalized copies of originals."
    )
    normalize_parser.add_argument("--manifest", required=True)
    normalize_parser.add_argument("--root", default="data")
    normalize_parser.add_argument("--output-dir", default="normalized")
    normalize_parser.add_argument("--max-side", type=int, default=1024)
    normalize_parser.add_argument("--quality", type=int, default=90)
    normalize_parser.add_argument("--format", choices=("jpeg", "png"), default="jpeg")
    normalize_parser.set_defaults(func=cmd_normalize)

    social_parser = subparsers.add_parser(
        "social", help="Derive social-media-style copies from test-split records only."
    )
    social_parser.add_argument("--manifest", required=True)
    social_parser.add_argument("--root", default="data")
    social_parser.add_argument("--output-dir", default="social")
    social_parser.add_argument(
        "--from-variant", choices=("original", "normalized"), default="normalized"
    )
    social_parser.add_argument("--max-side", type=int, default=1024)
    social_parser.add_argument("--quality", type=int, default=65)
    social_parser.set_defaults(func=cmd_social)

    split_parser = subparsers.add_parser(
        "split", help="Assign grouped train/validation/calibration/test splits."
    )
    split_parser.add_argument("--manifest", required=True)
    split_parser.add_argument("--seed", type=int, default=42)
    split_parser.add_argument("--val-fraction", type=float, default=0.15)
    split_parser.add_argument("--calibration-fraction", type=float, default=0.15)
    split_parser.add_argument("--test-fraction", type=float, default=0.15)
    split_parser.add_argument(
        "--holdout-provider",
        action="append",
        default=[],
        help="Provider/source name forced to test (repeatable).",
    )
    split_parser.set_defaults(func=cmd_split)

    dedupe_parser = subparsers.add_parser(
        "dedupe", help="Report perceptual near-duplicates using dHash."
    )
    dedupe_parser.add_argument("--manifest", required=True)
    dedupe_parser.add_argument("--root", default="data")
    dedupe_parser.add_argument("--variant", choices=VARIANTS, default="original")
    dedupe_parser.add_argument("--threshold", type=int, default=8)
    dedupe_parser.add_argument("--output", default=None)
    dedupe_parser.set_defaults(func=cmd_dedupe)

    export_parser = subparsers.add_parser(
        "export", help="Export one split/variant as real/ and synthetic/ folders."
    )
    export_parser.add_argument("--manifest", required=True)
    export_parser.add_argument("--root", default="data")
    export_parser.add_argument("--output", required=True)
    export_parser.add_argument("--split", required=True, choices=SPLITS)
    export_parser.add_argument("--variant", choices=VARIANTS, default="normalized")
    export_parser.add_argument("--mode", choices=("symlink", "copy"), default="symlink")
    export_parser.add_argument("--provider", default=None)
    export_parser.add_argument("--category", choices=CATEGORIES, default=None)
    export_parser.set_defaults(func=cmd_export)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
