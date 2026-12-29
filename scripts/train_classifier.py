#!/usr/bin/env python3
# scripts/train_classifier.py
#
# Fine-tunes a timm binary classifier (real vs. synthetic) and saves a
# checkpoint compatible with trueframe/pipeline/deep_learning.py.
#
# Manifest-driven mode (recommended):
#   python scripts/train_classifier.py \
#     --manifest data/manifest.jsonl --data-root data \
#     --train-split train --val-split validation --variant normalized \
#     --model-name repvit_m0_9 --output trueframe/models/detector.pt
#
# Legacy ImageFolder mode:
#   <train-dir>/real/*.jpg, <train-dir>/synthetic/*.jpg
#   <val-dir>/real/*.jpg,   <val-dir>/synthetic/*.jpg
#
# Training uses grouped splits already assigned by scripts/dataset.py; it never
# reads the test split. Temperature and threshold are fitted on validation data
# only. No dataset is downloaded by this script.
#
# Requirements: pip install -e ".[dl]"  (torch, torchvision, timm)
# Default uses pretrained timm weights, which require network access on the
# first run. Pass --no-pretrained to train from scratch offline.

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trueframe.datasets import read_manifest  # noqa: E402
from trueframe.detector import (  # noqa: E402
    manifest_fingerprint,
    samples_for_split,
    split_counts,
    split_fingerprint,
)
from trueframe.evaluation import collect_images  # noqa: E402
from trueframe.training import (  # noqa: E402
    dependency_status,
    train_binary_classifier,
)


def _parse_csv(value: Optional[str]) -> Optional[list[str]]:
    if not value:
        return None
    return [item.strip() for item in str(value).split(",") if item.strip()]


def _legacy_samples(directory: str | Path, split_name: str, limit: Optional[int]) -> list[dict]:
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Directory not found: {root}")
    samples: list[dict] = []
    for label_name, label in (("real", 0), ("synthetic", 1)):
        label_dir = root / label_name
        if not label_dir.is_dir():
            raise ValueError(
                f"Expected class folder '{label_name}' inside {root}"
            )
        files = collect_images(label_dir, limit=limit)
        if not files:
            raise ValueError(f"No images found in {label_dir}")
        for index, path in enumerate(files, start=1):
            samples.append(
                {
                    "id": f"legacy-{split_name}-{label_name}-{index:06d}",
                    "path": str(path),
                    "relative_path": str(path),
                    "label": label,
                    "label_name": label_name,
                    "provider": "legacy",
                    "category": "other",
                    "tier": "unknown",
                    "variant": "original",
                    "split": split_name,
                    "source_dataset": "imagefolder",
                    "sha256": None,
                }
            )
    return samples


def _legacy_records(samples: list[dict]) -> list[dict]:
    return [
        {
            "id": sample["id"],
            "path": sample["relative_path"],
            "sha256": sample["sha256"],
            "label": sample["label_name"],
            "provider": sample["provider"],
            "category": sample["category"],
            "variant": sample["variant"],
            "tier": sample["tier"],
            "split": sample["split"],
            "source_dataset": sample["source_dataset"],
        }
        for sample in samples
    ]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune a timm detector for TrueFrame using manifest splits or "
            "legacy real/synthetic ImageFolder directories."
        )
    )
    source = parser.add_argument_group("data")
    source.add_argument("--manifest", default=None, help="Manifest JSONL path.")
    source.add_argument(
        "--data-root", default="data",
        help="Root for manifest relative paths (default: data).",
    )
    source.add_argument("--train-split", default="train")
    source.add_argument("--val-split", default="validation")
    source.add_argument(
        "--variant", default="normalized",
        help="Manifest variant used for training (default: normalized).",
    )
    source.add_argument(
        "--providers", default=None,
        help="Optional comma-separated provider filter (manifest mode).",
    )
    source.add_argument(
        "--categories", default=None,
        help="Optional comma-separated category filter (manifest mode).",
    )
    source.add_argument("--limit-train", type=int, default=None)
    source.add_argument("--limit-val", type=int, default=None)
    source.add_argument("--train-dir", default=None, help="Legacy ImageFolder train root.")
    source.add_argument("--val-dir", default=None, help="Legacy ImageFolder val root.")

    model = parser.add_argument_group("training")
    model.add_argument(
        "--output", required=True, help="Checkpoint .pt destination."
    )
    model.add_argument("--model-name", default="efficientnet_b4")
    model.add_argument("--epochs", type=int, default=10)
    model.add_argument("--batch-size", type=int, default=16)
    model.add_argument("--lr", type=float, default=3e-4)
    model.add_argument(
        "--input-size", type=int, default=None,
        help="Override model input size (default: timm model data config).",
    )
    model.add_argument("--num-workers", type=int, default=4)
    model.add_argument("--patience", type=int, default=5)
    model.add_argument("--seed", type=int, default=42)
    model.add_argument("--device", default=None)
    model.add_argument(
        "--no-pretrained", action="store_true",
        help="Do not download/use pretrained backbone weights.",
    )
    model.add_argument(
        "--no-augment", action="store_true",
        help="Disable RandomResizedCrop/flip/color-jitter augmentation.",
    )
    model.add_argument(
        "--report", default=None,
        help="Optional path for the full JSON training report.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        manifest_mode = args.manifest is not None
        legacy_mode = args.train_dir is not None or args.val_dir is not None
        if manifest_mode and legacy_mode:
            print(
                "Error: use either --manifest or --train-dir/--val-dir, not both.",
                file=sys.stderr,
            )
            return 2
        if not manifest_mode and not legacy_mode:
            print(
                "Error: pass --manifest or both --train-dir and --val-dir.",
                file=sys.stderr,
            )
            return 2

        deps_ok, deps_reason = dependency_status()
        if not deps_ok:
            print(f"Error: {deps_reason}", file=sys.stderr)
            return 2

        if manifest_mode:
            manifest_path = Path(args.manifest)
            if not manifest_path.is_file():
                raise FileNotFoundError(f"Manifest not found: {manifest_path}")
            records = read_manifest(manifest_path)
            providers = _parse_csv(args.providers)
            categories = _parse_csv(args.categories)
            train_samples = samples_for_split(
                records,
                args.data_root,
                args.train_split,
                variant=args.variant,
                providers=providers,
                categories=categories,
                limit=args.limit_train,
            )
            val_samples = samples_for_split(
                records,
                args.data_root,
                args.val_split,
                variant=args.variant,
                providers=providers,
                categories=categories,
                limit=args.limit_val,
            )
            metadata = {
                "dataset_hash": manifest_fingerprint(records),
                "split_hash": split_fingerprint(
                    records, [args.train_split, args.val_split]
                ),
                "split_counts": split_counts(records),
                "train_split": args.train_split,
                "val_split": args.val_split,
                "variant": args.variant,
                "source": "manifest",
                "manifest": str(manifest_path),
            }
        else:
            if not args.train_dir or not args.val_dir:
                print(
                    "Error: legacy mode requires both --train-dir and --val-dir.",
                    file=sys.stderr,
                )
                return 2
            train_samples = _legacy_samples(
                args.train_dir, args.train_split, args.limit_train
            )
            val_samples = _legacy_samples(
                args.val_dir, args.val_split, args.limit_val
            )
            combined = _legacy_records(train_samples + val_samples)
            metadata = {
                "dataset_hash": manifest_fingerprint(combined),
                "split_hash": split_fingerprint(
                    combined, [args.train_split, args.val_split]
                ),
                "split_counts": {
                    args.train_split: len(train_samples),
                    args.val_split: len(val_samples),
                },
                "train_split": args.train_split,
                "val_split": args.val_split,
                "variant": "original",
                "source": "imagefolder",
                "train_dir": str(Path(args.train_dir)),
                "val_dir": str(Path(args.val_dir)),
            }

        def progress(entry: dict) -> None:
            auc = entry.get("val_auc")
            acc = entry.get("val_accuracy")
            auc_text = f"{auc:.4f}" if auc is not None else "n/a"
            acc_text = f"{acc:.4f}" if acc is not None else "n/a"
            print(
                f"epoch {entry['epoch']}  train_loss={entry['train_loss']:.4f}  "
                f"val_acc={acc_text}  val_auc={auc_text}"
            )

        report = train_binary_classifier(
            train_samples,
            val_samples,
            model_name=args.model_name,
            output_path=args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            input_size=args.input_size,
            pretrained=not args.no_pretrained,
            num_workers=args.num_workers,
            patience=args.patience,
            seed=args.seed,
            device=args.device,
            augment=not args.no_augment,
            metadata=metadata,
            progress=progress,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except ImportError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Error while training: {exc}", file=sys.stderr)
        return 1

    print(f"\nSaved checkpoint to {report['checkpoint']}")
    print(
        json.dumps(
            {
                "model_name": report["model_name"],
                "device": report["device"],
                "checkpoint_bytes": report["checkpoint_bytes"],
                "parameter_count": report["parameter_count"],
                "temperature": report["temperature"],
                "threshold": report["threshold"],
                "best_epoch": report["best_epoch"],
                "epochs_run": report["epochs_run"],
                "early_stopped": report["early_stopped"],
                "validation_overall": report["validation"]["overall"],
                "uncalibrated_validation_at_0.5": (
                    report["uncalibrated_validation_at_0.5"]
                ),
            },
            indent=2,
        )
    )
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, indent=2, default=str), encoding="utf-8"
        )
        print(f"Saved report to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
