#!/usr/bin/env python3
# scripts/benchmark_detectors.py
#
# Lightweight detector shortlist benchmark and fine-tuning workflow.
#
#   probe stage:    frozen-backbone linear probe for each candidate, with
#                   validation overall/sliced metrics, model size and
#                   CPU/MPS/CUDA latency at batch sizes 1/8/32.
#   finetune stage: fine-tunes the top-k lightweight candidates on the train
#                   split, calibrates temperature/threshold on validation only,
#                   saves checkpoints and ranks them against validation slices
#                   and latency/size.
#
# Typical use:
#   python scripts/benchmark_detectors.py --manifest data/manifest.jsonl \
#     --data-root data --stage all --top-k 2 \
#     --output-dir reports/detector_benchmark
#
# `--stage probe` writes the report; `--stage finetune` can then reuse it
# without re-running the probes. The locked test split is never read here.
#
# Requirements: pip install -e ".[dl]"  (torch, torchvision, timm).

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trueframe.datasets import read_manifest  # noqa: E402
from trueframe.detector import (  # noqa: E402
    candidate_backbones,
    manifest_fingerprint,
    rank_benchmark_results,
    samples_for_split,
    split_counts,
    split_fingerprint,
)
from trueframe.evaluation import worst_slice_auc  # noqa: E402
from trueframe.training import (  # noqa: E402
    dependency_status,
    run_linear_probe,
    select_device,
    train_binary_classifier,
)


def _parse_csv(value: Optional[str]) -> Optional[list[str]]:
    if not value:
        return None
    return [item.strip() for item in str(value).split(",") if item.strip()]


def _parse_ints(value: str) -> list[int]:
    parsed = [int(item.strip()) for item in str(value).split(",") if item.strip()]
    if not parsed or any(item <= 0 for item in parsed):
        raise ValueError("batch sizes must be positive integers")
    return parsed


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(value).strip().lower()).strip("-")
    return slug or "model"


def _resolve_latency_devices(value: str) -> list[str]:
    if value == "auto":
        devices = ["cpu"]
        try:
            import torch

            try:
                mps = getattr(torch.backends, "mps", None)
                if mps is not None and mps.is_available():
                    devices.append("mps")
            except Exception:
                pass
            try:
                if torch.cuda.is_available():
                    devices.append("cuda")
            except Exception:
                pass
        except Exception:
            pass
        return devices
    return _parse_csv(value) or []


def _latency_ms_per_image(latency: Optional[dict]) -> Optional[float]:
    if not latency:
        return None
    devices = list(latency.keys())
    if "cpu" in devices:
        devices.remove("cpu")
        devices.insert(0, "cpu")
    for device in devices:
        entries = latency.get(device) or []
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict) or "error" in entry:
                continue
            if entry.get("batch_size") == 1 and entry.get("latency_ms_per_image") is not None:
                return float(entry["latency_ms_per_image"])
    for device in devices:
        entries = latency.get(device) or []
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict) or "error" in entry:
                continue
            if entry.get("latency_ms_per_image") is not None:
                return float(entry["latency_ms_per_image"])
    return None


def _selection_metrics(
    validation_report: dict,
    latency: Optional[dict],
    model_bytes: Optional[int],
    *,
    min_slice_n: int,
) -> dict:
    overall_auc = ((validation_report or {}).get("overall") or {}).get("auc_roc")
    worst_provider = worst_slice_auc(
        validation_report or {}, "by_provider", min_n=min_slice_n
    )
    worst_category = worst_slice_auc(
        validation_report or {}, "by_category", min_n=min_slice_n
    )
    components = [value for value in (overall_auc, worst_provider) if value is not None]
    robust_auc = min(components) if components else None
    return {
        "robust_auc": robust_auc,
        "overall_val_auc": overall_auc,
        "worst_provider_auc": worst_provider,
        "worst_category_auc": worst_category,
        "latency_ms_per_image": _latency_ms_per_image(latency),
        "model_bytes": int(model_bytes) if model_bytes is not None else None,
        "min_slice_n": int(min_slice_n),
    }


def _json_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark lightweight timm detector backbones with frozen linear "
            "probes and fine-tune the top candidates on manifest splits."
        )
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--variant", default="normalized")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="validation")
    parser.add_argument("--providers", default=None)
    parser.add_argument("--categories", default=None)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)

    parser.add_argument(
        "--stage", choices=("probe", "finetune", "all"), default="all"
    )
    parser.add_argument(
        "--models", default=None,
        help="Optional comma-separated model names (default: shortlist).",
    )
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--probe-l2", type=float, default=1e-3)
    parser.add_argument("--probe-max-iter", type=int, default=200)
    parser.add_argument("--finetune-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--input-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-augment", action="store_true")

    parser.add_argument(
        "--latency-devices", default="auto",
        help="'auto' or comma-separated torch devices for latency measurement.",
    )
    parser.add_argument("--latency-batch-sizes", default="1,8,32")
    parser.add_argument("--latency-warmup", type=int, default=2)
    parser.add_argument("--latency-repeats", type=int, default=5)
    parser.add_argument("--no-latency", action="store_true")
    parser.add_argument("--min-slice-n", type=int, default=10)
    parser.add_argument(
        "--auc-tolerance", type=float, default=0.01,
        help="Robust-AUC tolerance when trading accuracy for latency/size.",
    )

    parser.add_argument(
        "--output-dir", default="reports/detector_benchmark",
        help="Directory for checkpoints and the benchmark report.",
    )
    parser.add_argument(
        "--report", default=None,
        help="Report JSON path (default: <output-dir>/benchmark.json).",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser


def _log(message: str, quiet: bool) -> None:
    if not quiet:
        print(message, file=sys.stderr)


def _load_data(args: argparse.Namespace) -> tuple[list[dict], list[dict], dict]:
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
        limit=args.max_train,
    )
    val_samples = samples_for_split(
        records,
        args.data_root,
        args.val_split,
        variant=args.variant,
        providers=providers,
        categories=categories,
        limit=args.max_val,
    )
    data_info = {
        "manifest": str(manifest_path),
        "data_root": str(Path(args.data_root)),
        "variant": args.variant,
        "train_split": args.train_split,
        "val_split": args.val_split,
        "dataset_hash": manifest_fingerprint(records),
        "split_hash": split_fingerprint(records, [args.train_split, args.val_split]),
        "split_counts": split_counts(records),
        "train_samples": len(train_samples),
        "validation_samples": len(val_samples),
        "train_by_provider": dict(
            sorted(Counter(sample["provider"] for sample in train_samples).items())
        ),
        "validation_by_provider": dict(
            sorted(Counter(sample["provider"] for sample in val_samples).items())
        ),
        "validation_by_category": dict(
            sorted(Counter(sample["category"] for sample in val_samples).items())
        ),
        "validation_by_variant": dict(
            sorted(Counter(sample["variant"] for sample in val_samples).items())
        ),
    }
    return train_samples, val_samples, data_info


def _run_probe_stage(
    args: argparse.Namespace,
    train_samples: list[dict],
    val_samples: list[dict],
) -> list[dict]:
    candidates = candidate_backbones(_parse_csv(args.models))
    latency_devices = [] if args.no_latency else _resolve_latency_devices(
        args.latency_devices
    )
    latency_batch_sizes = _parse_ints(args.latency_batch_sizes)
    results: list[dict] = []

    for candidate in candidates:
        name = candidate["name"]
        _log(f"[probe] {name} ({candidate['family']})", args.quiet)
        try:
            probe_result = run_linear_probe(
                train_samples,
                val_samples,
                model_name=name,
                pretrained=not args.no_pretrained,
                input_size=args.input_size,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                device=args.device,
                l2=args.probe_l2,
                max_iter=args.probe_max_iter,
                seed=args.seed,
                latency_devices=latency_devices or None,
                latency_batch_sizes=latency_batch_sizes,
                latency_warmup=args.latency_warmup,
                latency_repeats=args.latency_repeats,
            )
            selection = _selection_metrics(
                probe_result["validation"],
                probe_result.get("latency"),
                probe_result.get("model_bytes"),
                min_slice_n=args.min_slice_n,
            )
            result = {
                **candidate,
                **probe_result,
                "stage": "probe",
                "selection": selection,
            }
        except Exception as exc:
            _log(f"[probe] {name} failed: {exc}", args.quiet)
            result = {
                **candidate,
                "stage": "probe",
                "status": "error",
                "error": str(exc),
                "selection": {
                    "robust_auc": None,
                    "overall_val_auc": None,
                    "worst_provider_auc": None,
                    "worst_category_auc": None,
                    "latency_ms_per_image": None,
                    "model_bytes": None,
                    "min_slice_n": int(args.min_slice_n),
                },
            }
        results.append(result)
    return results


def _top_names(probe_results: list[dict], top_k: int, auc_tolerance: float) -> tuple[list[str], dict]:
    lightweight = [
        result for result in probe_results if result.get("role") != "upper_bound"
    ]
    ranking = rank_benchmark_results(lightweight, auc_tolerance=auc_tolerance)
    names = [
        entry["model"]
        for entry in ranking.get("ranking") or []
        if entry.get("model")
    ]
    return names[: max(0, int(top_k))], ranking


def _run_finetune_stage(
    args: argparse.Namespace,
    probe_results: list[dict],
    train_samples: list[dict],
    val_samples: list[dict],
    data_info: dict,
    output_dir: Path,
) -> tuple[list[dict], dict]:
    top_names, probe_ranking = _top_names(
        probe_results, args.top_k, args.auc_tolerance
    )
    if not top_names:
        raise ValueError(
            "No successful lightweight probe results are available for fine-tuning."
        )
    by_name = {result["model"]: result for result in probe_results}
    checkpoints_dir = output_dir / "checkpoints"
    fine_results: list[dict] = []

    metadata = {
        "dataset_hash": data_info["dataset_hash"],
        "split_hash": data_info["split_hash"],
        "split_counts": data_info["split_counts"],
        "train_split": args.train_split,
        "val_split": args.val_split,
        "variant": args.variant,
        "source": "manifest",
        "manifest": data_info["manifest"],
    }
    for name in top_names:
        probe_entry = by_name.get(name) or {}
        candidate = {
            key: probe_entry.get(key)
            for key in ("name", "model", "family", "role", "notes")
            if probe_entry.get(key) is not None
        }
        _log(f"[finetune] {name}", args.quiet)
        try:
            checkpoint_path = checkpoints_dir / f"{_slug(name)}.pt"

            def progress(entry: dict, model_name: str = name) -> None:
                if args.quiet:
                    return
                auc = entry.get("val_auc")
                auc_text = f"{auc:.4f}" if auc is not None else "n/a"
                print(
                    f"[finetune {model_name}] epoch {entry['epoch']} "
                    f"train_loss={entry['train_loss']:.4f} val_auc={auc_text}",
                    file=sys.stderr,
                )

            training_report = train_binary_classifier(
                train_samples,
                val_samples,
                model_name=name,
                output_path=checkpoint_path,
                epochs=args.finetune_epochs,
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
            latency = probe_entry.get("latency")
            model_bytes = training_report.get("checkpoint_bytes")
            selection = _selection_metrics(
                training_report["validation"],
                latency,
                model_bytes,
                min_slice_n=args.min_slice_n,
            )
            result = {
                **candidate,
                "model": name,
                "stage": "finetune",
                "status": "ok",
                "checkpoint": training_report["checkpoint"],
                "checkpoint_bytes": training_report["checkpoint_bytes"],
                "parameter_count": training_report["parameter_count"],
                "preprocessing": training_report["preprocessing"],
                "temperature": training_report["temperature"],
                "threshold": training_report["threshold"],
                "best_epoch": training_report["best_epoch"],
                "epochs_run": training_report["epochs_run"],
                "early_stopped": training_report["early_stopped"],
                "history": training_report["history"],
                "validation": training_report["validation"],
                "uncalibrated_validation_at_0.5": (
                    training_report["uncalibrated_validation_at_0.5"]
                ),
                "latency_source": "frozen probe backbone (identical architecture)",
                "latency": latency,
                "selection": selection,
            }
        except Exception as exc:
            _log(f"[finetune] {name} failed: {exc}", args.quiet)
            result = {
                **candidate,
                "model": name,
                "stage": "finetune",
                "status": "error",
                "error": str(exc),
                "selection": {
                    "robust_auc": None,
                    "overall_val_auc": None,
                    "worst_provider_auc": None,
                    "worst_category_auc": None,
                    "latency_ms_per_image": None,
                    "model_bytes": None,
                    "min_slice_n": int(args.min_slice_n),
                },
            }
        fine_results.append(result)

    ranking = rank_benchmark_results(
        fine_results, auc_tolerance=args.auc_tolerance
    )
    return fine_results, {"top_candidates": top_names, "probe_ranking": probe_ranking, "ranking": ranking}


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.top_k < 1:
            raise ValueError("--top-k must be >= 1")
        deps_ok, deps_reason = dependency_status()
        if not deps_ok:
            print(f"Error: {deps_reason}", file=sys.stderr)
            return 2

        output_dir = Path(args.output_dir)
        report_path = Path(args.report) if args.report else output_dir / "benchmark.json"
        existing_report: Optional[dict] = None
        if args.stage == "finetune":
            if not report_path.is_file():
                print(
                    f"Error: --stage finetune needs an existing probe report at "
                    f"{report_path}; run --stage probe first or use --stage all.",
                    file=sys.stderr,
                )
                return 2
            existing_report = json.loads(report_path.read_text(encoding="utf-8"))

        train_samples, val_samples, data_info = _load_data(args)
        if existing_report is not None:
            existing_split_hash = (existing_report.get("data") or {}).get("split_hash")
            if existing_split_hash and existing_split_hash != data_info["split_hash"]:
                raise ValueError(
                    "Existing probe report was generated from a different split "
                    "fingerprint; rerun the probe stage on the current manifest."
                )

        report: dict = {
            "format_version": 1,
            "selection_criterion": (
                "robust_auc = min(overall validation AUC, worst eligible provider "
                "AUC with n >= min_slice_n); recommendation is chosen within "
                "auc_tolerance of the best robust AUC by CPU batch-1 per-image "
                "latency, then model size."
            ),
            "config": {
                "stage": args.stage,
                "variant": args.variant,
                "train_split": args.train_split,
                "val_split": args.val_split,
                "top_k": args.top_k,
                "auc_tolerance": args.auc_tolerance,
                "min_slice_n": args.min_slice_n,
                "pretrained": not args.no_pretrained,
                "finetune_epochs": args.finetune_epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "seed": args.seed,
                "augment": not args.no_augment,
                "latency_devices": (
                    None if args.no_latency
                    else _resolve_latency_devices(args.latency_devices)
                ),
                "latency_batch_sizes": _parse_ints(args.latency_batch_sizes),
                "device": args.device or select_device(None),
            },
            "data": data_info,
        }

        if args.stage in ("probe", "all"):
            probe_results = _run_probe_stage(args, train_samples, val_samples)
            report["probe_results"] = probe_results
            report["probe_ranking"] = rank_benchmark_results(
                probe_results, auc_tolerance=args.auc_tolerance
            )
            _json_write(report_path, report)
        else:
            probe_results = existing_report.get("probe_results") or []
            report["probe_results"] = probe_results
            report["probe_ranking"] = existing_report.get("probe_ranking") or (
                rank_benchmark_results(probe_results, auc_tolerance=args.auc_tolerance)
            )
            existing_report.update(report)
            report = existing_report

        if args.stage in ("finetune", "all"):
            fine_results, finetune_summary = _run_finetune_stage(
                args,
                probe_results,
                train_samples,
                val_samples,
                data_info,
                output_dir,
            )
            report["finetune_results"] = fine_results
            report["finetune_summary"] = finetune_summary
            report["recommended"] = finetune_summary["ranking"].get("recommended")
            report["recommended_detail"] = finetune_summary["ranking"].get(
                "recommended_detail"
            )
            report["config"]["stage"] = args.stage
            _json_write(report_path, report)

        summary = {
            "report": str(report_path),
            "data": {
                "dataset_hash": data_info["dataset_hash"],
                "split_hash": data_info["split_hash"],
                "train_samples": data_info["train_samples"],
                "validation_samples": data_info["validation_samples"],
            },
            "probe_ranking": report.get("probe_ranking"),
        }
        if "finetune_results" in report:
            summary["finetune_summary"] = report.get("finetune_summary")
            summary["recommended"] = report.get("recommended")
            summary["recommended_detail"] = report.get("recommended_detail")
        print(json.dumps(summary, indent=2, default=str))
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except ImportError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Error while benchmarking: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
