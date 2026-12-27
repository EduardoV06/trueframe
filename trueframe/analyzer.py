# trueframe/analyzer.py
#
# Pipeline orchestrator: Input (file or in-memory PIL image) -> input assessment
# -> active modules -> ensemble -> verdict and explainable report.

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
from PIL import Image

from . import __version__
from .config import (
    DEFAULT_BRISQUE_MODEL,
    DEFAULT_BRISQUE_RANGE,
    DEFAULT_DL_WEIGHTS,
    DEFAULT_NIQE_MODEL,
)
from .pipeline.common import disabled_result
from .pipeline.dct_analysis import analyze_dct
from .pipeline.deep_learning import analyze_deep_learning
from .pipeline.ensemble import combine_module_results
from .pipeline.exif_forensics import analyze_exif
from .pipeline.fft_analysis import analyze_fft
from .pipeline.input_assessment import assess_input
from .pipeline.noise_analysis import analyze_noise

ImageSource = Union[str, Path, Image.Image]


def _existing_file(path: Optional[Union[str, Path]]) -> Optional[str]:
    if path is None:
        return None
    candidate = Path(path)
    return str(candidate) if candidate.is_file() else None


def _resolve_models(
    models_dir: Optional[Union[str, Path]],
    brisque_model_path: Optional[Union[str, Path]],
    brisque_range_path: Optional[Union[str, Path]],
    niqe_model_path: Optional[Union[str, Path]],
    deep_learning_weights: Optional[Union[str, Path]],
) -> tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    base = Path(models_dir) if models_dir is not None else None
    brisque = brisque_model_path or (
        base / "allmodel" if base else DEFAULT_BRISQUE_MODEL
    )
    brisque_range = brisque_range_path or (
        base / "allrange" if base else DEFAULT_BRISQUE_RANGE
    )
    niqe = niqe_model_path or (
        base / DEFAULT_NIQE_MODEL.name if base else DEFAULT_NIQE_MODEL
    )
    dl_weights = deep_learning_weights or (
        base / DEFAULT_DL_WEIGHTS.name if base else DEFAULT_DL_WEIGHTS
    )
    return (
        _existing_file(brisque),
        _existing_file(brisque_range),
        _existing_file(niqe),
        _existing_file(dl_weights),
    )


def _run_pipeline(
    image: Image.Image,
    *,
    image_path: Optional[str],
    display_name: str,
    brisque_model: Optional[str],
    brisque_range: Optional[str],
    niqe_model: Optional[str],
    deep_learning_weights: Optional[str],
    device: Optional[str],
    enable_deep_learning: bool = True,
) -> dict:
    started = time.perf_counter()
    pipeline_warnings: list[str] = []

    if brisque_model is None or brisque_range is None:
        pipeline_warnings.append(
            "BRISQUE model files not found — using heuristic quality score. "
            "Run `python -m trueframe.download_models` to download them."
        )
    if niqe_model is None:
        pipeline_warnings.append(
            "NIQE model file not found — using heuristic quality score."
        )

    assessment = assess_input(
        image,
        brisque_model_path=brisque_model,
        brisque_range_path=brisque_range,
        niqe_model_path=niqe_model,
    )

    module_results = {
        "fft": analyze_fft(image, assessment=assessment),
        "noise_srm": analyze_noise(image, assessment=assessment),
        "dct": analyze_dct(image, assessment=assessment),
        "exif": analyze_exif(image, assessment=assessment, image_path=image_path),
        "deep_learning": (
            analyze_deep_learning(
                image,
                assessment=assessment,
                model_path=deep_learning_weights,
                device=device,
            )
            if enable_deep_learning
            else disabled_result(
                "deep_learning", "Deep learning module disabled by caller."
            )
        ),
    }

    ensemble = combine_module_results(module_results, assessment=assessment)

    # Aggregate warnings without losing module context.
    for warning in assessment.get("warnings") or []:
        pipeline_warnings.append(f"input_assessment: {warning}")
    for warning in ensemble.get("warnings") or []:
        if warning not in pipeline_warnings:
            pipeline_warnings.append(warning)

    fmt = getattr(image, "format", None) or assessment.get("format")
    elapsed = round(time.perf_counter() - started, 3)

    return {
        "trueframe_version": __version__,
        "file": display_name,
        "input": {
            "format": fmt,
            "mode": image.mode,
            "size": list(image.size),
        },
        "verdict": ensemble["verdict"],
        "score": ensemble["score"],
        "confidence": ensemble["confidence"],
        "agreement": ensemble["agreement"],
        "explanation": ensemble["explanation"],
        "input_assessment": assessment,
        "modules": module_results,
        "ensemble": ensemble,
        "warnings": pipeline_warnings,
        "elapsed_seconds": elapsed,
    }


def analyze_image(
    source: ImageSource,
    *,
    models_dir: Optional[Union[str, Path]] = None,
    brisque_model_path: Optional[Union[str, Path]] = None,
    brisque_range_path: Optional[Union[str, Path]] = None,
    niqe_model_path: Optional[Union[str, Path]] = None,
    deep_learning_weights: Optional[Union[str, Path]] = None,
    device: Optional[str] = None,
    enable_deep_learning: bool = True,
) -> dict:
    """
    Runs the full TrueFrame pipeline on a local file or an in-memory PIL image.

    URL fetching is Phase 2; passing an HTTP(S) URL raises NotImplementedError.
    In-memory images are never written to disk.
    """
    if isinstance(source, str) and source.lower().startswith(("http://", "https://")):
        raise NotImplementedError(
            "URL fetching is planned for Phase 2 and is not available yet. "
            "Pass a local image file or an in-memory PIL image."
        )

    (
        brisque_model,
        brisque_range,
        niqe_model,
        dl_weights,
    ) = _resolve_models(
        models_dir,
        brisque_model_path,
        brisque_range_path,
        niqe_model_path,
        deep_learning_weights,
    )

    if isinstance(source, Image.Image):
        display_name = "<in-memory>"
        candidate = getattr(source, "filename", None)
        if candidate:
            display_name = Path(candidate).name
        return _run_pipeline(
            source,
            image_path=_existing_file(candidate) if candidate else None,
            display_name=display_name,
            brisque_model=brisque_model,
            brisque_range=brisque_range,
            niqe_model=niqe_model,
            deep_learning_weights=dl_weights,
            device=device,
            enable_deep_learning=enable_deep_learning,
        )

    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path) as img:
        img.load()
        return _run_pipeline(
            img,
            image_path=str(path),
            display_name=path.name,
            brisque_model=brisque_model,
            brisque_range=brisque_range,
            niqe_model=niqe_model,
            deep_learning_weights=dl_weights,
            device=device,
            enable_deep_learning=enable_deep_learning,
        )


# Convenience alias
analyze = analyze_image


# ---------------------------------------------------------------------------
# Report serialization
# ---------------------------------------------------------------------------

def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        if value.size > 64:
            return f"<ndarray shape={value.shape} dtype={value.dtype}>"
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def serialize_report(report: dict, include_visualizations: bool = False) -> dict:
    """Returns a JSON-safe copy of the report; large arrays are omitted by default."""
    output = dict(report)
    modules: dict[str, dict] = {}
    for name, result in (report.get("modules") or {}).items():
        module_copy = {k: v for k, v in result.items() if k != "visualizations"}
        module_copy["visualizations"] = (
            _jsonable(result.get("visualizations") or {})
            if include_visualizations
            else {}
        )
        modules[name] = module_copy
    output["modules"] = modules
    return _jsonable(output)
