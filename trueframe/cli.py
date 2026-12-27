# trueframe/cli.py
#
# TrueFrame command-line interface.
#
# Usage:
#   trueframe analyze path/to/image.jpg
#   trueframe analyze path/to/image.jpg --report
#   python -m trueframe.cli analyze path/to/image.jpg

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

from . import __version__
from .analyzer import analyze_image, serialize_report


def _fmt(value, digits: int = 3, missing: str = "n/a") -> str:
    if value is None:
        return missing
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def format_human_report(report: dict) -> str:
    lines: list[str] = []
    inp = report.get("input", {})
    size = inp.get("size")
    size_text = f"{size[0]}x{size[1]}" if size else "unknown"

    lines.append(f"TrueFrame {report.get('trueframe_version', '')}".rstrip())
    lines.append(f"File: {report.get('file', '?')}")
    lines.append(
        f"Input: {inp.get('format') or 'unknown format'}, {size_text}, "
        f"mode={inp.get('mode')}"
    )
    lines.append("")
    lines.append(
        f"Verdict: {report.get('verdict')}  "
        f"(score={_fmt(report.get('score'))}, "
        f"confidence={_fmt(report.get('confidence'), 2)}, "
        f"agreement={_fmt(report.get('agreement'), 2)})"
    )
    lines.append("")

    ensemble = report.get("ensemble") or {}
    breakdown = ensemble.get("module_breakdown") or []
    if breakdown:
        lines.append("Modules:")
        header = (
            f"  {'module':<15} {'status':<9} {'score':>7} {'conf':>6} "
            f"{'weight':>7}  direction"
        )
        lines.append(header)
        for entry in breakdown:
            status = "active" if entry.get("effective_weight", 0) > 0 else "disabled"
            direction = entry.get("direction", "-")
            lines.append(
                f"  {entry.get('module', '?'):<15} {status:<9} "
                f"{_fmt(entry.get('score'), 3):>7} "
                f"{_fmt(entry.get('confidence'), 2):>6} "
                f"{_fmt(entry.get('normalized_weight', 0.0), 2):>7}  {direction}"
            )
        lines.append("")

    explanation = report.get("explanation") or []
    if explanation:
        lines.append("Why:")
        for item in explanation:
            lines.append(f"  - {item}")
        lines.append("")

    warnings = report.get("warnings") or []
    if warnings:
        lines.append("Warnings:")
        for warning in warnings:
            lines.append(f"  - {warning}")
        lines.append("")

    lines.append(f"Elapsed: {report.get('elapsed_seconds', 0):.2f}s")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trueframe",
        description="TrueFrame — explainable AI-generated image detection.",
    )
    parser.add_argument("--version", action="version", version=f"trueframe {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Analyze a local image (Phase 1; URL fetching is Phase 2).",
        description="Run the full forensic pipeline on a local image.",
    )
    analyze_parser.add_argument("image", help="Path to the image to analyze.")
    analyze_parser.add_argument(
        "--report",
        action="store_true",
        help="Print the full JSON report (per-module features and explanations).",
    )
    analyze_parser.add_argument(
        "--models-dir",
        default=None,
        help="Directory containing BRISQUE/NIQE and optional DL weights.",
    )
    analyze_parser.add_argument(
        "--brisque-model", default=None, help="Path to BRISQUE allmodel file."
    )
    analyze_parser.add_argument(
        "--brisque-range", default=None, help="Path to BRISQUE allrange file."
    )
    analyze_parser.add_argument(
        "--niqe-model", default=None, help="Path to NIQE .mat model file."
    )
    analyze_parser.add_argument(
        "--dl-weights", default=None, help="Path to EfficientNet-B4 checkpoint."
    )
    analyze_parser.add_argument(
        "--no-dl",
        action="store_true",
        help="Skip the deep learning module even if a trained checkpoint is available.",
    )
    analyze_parser.add_argument(
        "--device", default=None, help="torch device for deep learning (cpu, mps, cuda)."
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "analyze":
        try:
            report = analyze_image(
                args.image,
                models_dir=args.models_dir,
                brisque_model_path=args.brisque_model,
                brisque_range_path=args.brisque_range,
                niqe_model_path=args.niqe_model,
                deep_learning_weights=args.dl_weights,
                device=args.device,
                enable_deep_learning=not args.no_dl,
            )
        except NotImplementedError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        except Exception as exc:
            print(f"Error while analyzing image: {exc}", file=sys.stderr)
            return 1

        if args.report:
            print(json.dumps(serialize_report(report), indent=2, ensure_ascii=False))
        else:
            print(format_human_report(report))
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
