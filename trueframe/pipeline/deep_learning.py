# trueframe/pipeline/deep_learning.py
#
# Deep Learning Classifier Module (timm backbone, checkpoint agnostic)
# --------------------------------------------------------------------
# Inference wrapper around a fine-tuned timm image classifier trained on
# real vs. synthetic images. Weights are NOT bundled with the repository and
# are never downloaded automatically: if the optional DL dependencies or the
# trained checkpoint are absent, the module reports itself as disabled so the
# ensemble can continue with the classical modules.
#
# Expected checkpoint (torch.save dict or raw state_dict):
#   {
#     'state_dict': ...,
#     'model_name': 'efficientnet_b4',   # optional, default efficientnet_b4
#     'num_classes': 1,                  # 1 (sigmoid) or 2 (softmax class 1)
#     'input_size': 380,                 # optional
#     'preprocessing': {
#         'resize': 'squash',            # or 'center_crop'
#         'mean': [...], 'std': [...],
#     },
#     'temperature': 1.0,                # optional validation-fit scaling
#     'calibrated': True,                # optional metadata flag
#     'threshold': 0.5,                  # optional decision threshold
#     'metrics': {...},                  # optional training metadata
#     'dataset_hash': '...', 'split_hash': '...',
#   }
#
# Output contract (Ensemble Layer): see common.make_result().
#
# Dependencies (optional): torch, timm (extra `trueframe[dl]`).

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from PIL import Image

try:
    from ..config import DEFAULT_DL_WEIGHTS
    from .common import disabled_result, make_result
except ImportError:  # direct script execution
    try:
        from trueframe.config import DEFAULT_DL_WEIGHTS  # type: ignore[no-redef]
    except ImportError:
        DEFAULT_DL_WEIGHTS = Path(__file__).resolve().parent.parent / "models" / (
            "efficientnet_b4_trueframe.pt"
        )
    from common import disabled_result, make_result  # type: ignore[no-redef]


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEFAULT_MODEL_NAME = "efficientnet_b4"
DEFAULT_INPUT_SIZE = 380
DEFAULT_THRESHOLD = 0.5
DEFAULT_TEMPERATURE = 1.0
DEFAULT_BATCH_SIZE = 8


# ---------------------------------------------------------------------------
# Availability checks
# ---------------------------------------------------------------------------

def dependency_status() -> tuple[bool, Optional[str]]:
    """Returns (available, reason_if_missing) for torch + timm."""
    try:
        import torch  # noqa: F401
    except Exception as exc:
        return False, f"PyTorch not available ({exc}); install trueframe[dl]"
    try:
        import timm  # noqa: F401
    except Exception as exc:
        return False, f"timm not available ({exc}); install trueframe[dl]"
    return True, None


def model_status(model_path: str | Path) -> tuple[bool, Optional[str]]:
    path = Path(model_path)
    if not path.is_file():
        return False, (
            f"No trained checkpoint found at {path}. "
            "Train/export weights with scripts/train_classifier.py or "
            "scripts/benchmark_detectors.py; no pretrained detector weights "
            "are bundled or invented."
        )
    return True, None


# ---------------------------------------------------------------------------
# Device selection and model loading (cached)
# ---------------------------------------------------------------------------

def _select_device(device: Optional[str]) -> str:
    """Explicit device override, otherwise automatic cuda -> mps -> cpu."""
    if device:
        return str(device)
    try:
        import torch

        try:
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        try:
            mps = getattr(torch.backends, "mps", None)
            if mps is not None and mps.is_available():
                return "mps"
        except Exception:
            pass
    except Exception:
        pass
    return "cpu"


@lru_cache(maxsize=2)
def _load_model(model_path: str, device_name: str):
    import timm
    import torch

    checkpoint = torch.load(model_path, map_location=device_name, weights_only=False)

    if isinstance(checkpoint, dict) and (
        "state_dict" in checkpoint or "model_state_dict" in checkpoint
    ):
        state_dict = checkpoint.get("state_dict") or checkpoint["model_state_dict"]
        metadata = {
            k: v for k, v in checkpoint.items()
            if k not in ("state_dict", "model_state_dict")
        }
    else:
        state_dict = checkpoint
        metadata = {}

    model_name = str(metadata.get("model_name", DEFAULT_MODEL_NAME))
    num_classes = int(metadata.get("num_classes", 1))
    if num_classes not in (1, 2):
        raise ValueError(f"Unsupported num_classes={num_classes} (expected 1 or 2)")

    preprocessing = metadata.get("preprocessing")
    if not isinstance(preprocessing, dict):
        preprocessing = {}
    input_size = int(
        metadata.get("input_size")
        or preprocessing.get("input_size")
        or DEFAULT_INPUT_SIZE
    )
    if input_size <= 0:
        raise ValueError(f"Unsupported input_size={input_size}")
    resize_mode = str(preprocessing.get("resize") or "squash").lower()
    if resize_mode not in ("squash", "center_crop"):
        resize_mode = "squash"

    mean = np.asarray(preprocessing.get("mean", IMAGENET_MEAN), dtype=np.float32)
    std = np.asarray(preprocessing.get("std", IMAGENET_STD), dtype=np.float32)
    if mean.shape != (3,) or std.shape != (3,) or np.any(std == 0):
        raise ValueError("Checkpoint preprocessing mean/std must be 3 values with non-zero std")

    temperature = float(metadata.get("temperature", DEFAULT_TEMPERATURE))
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"Unsupported temperature={temperature}")

    model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
    model.load_state_dict(state_dict)
    model.to(device_name)
    model.eval()

    config = {
        "model_name": model_name,
        "num_classes": num_classes,
        "input_size": input_size,
        "preprocessing": {
            "resize": resize_mode,
            "mean": mean.astype(float).tolist(),
            "std": std.astype(float).tolist(),
            "input_size": input_size,
        },
        "mean": mean,
        "std": std,
        "temperature": temperature,
        "threshold": float(metadata.get("threshold", DEFAULT_THRESHOLD)),
        "calibrated": bool(metadata.get("calibrated", False)),
        "metrics": metadata.get("metrics"),
        "dataset_hash": metadata.get("dataset_hash"),
        "split_hash": metadata.get("split_hash"),
    }
    return model, config


# ---------------------------------------------------------------------------
# Preprocessing and probability helpers
# ---------------------------------------------------------------------------

def _prepare_image(
    image: Image.Image, input_size: int, resize_mode: str = "squash"
) -> Image.Image:
    rgb = image.convert("RGB")
    if resize_mode == "center_crop":
        width, height = rgb.size
        scale = input_size / float(min(width, height))
        new_size = (max(input_size, int(round(width * scale))),
                    max(input_size, int(round(height * scale))))
        resized = rgb.resize(new_size, Image.BILINEAR)
        left = (resized.size[0] - input_size) // 2
        top = (resized.size[1] - input_size) // 2
        return resized.crop((left, top, left + input_size, top + input_size))
    return rgb.resize((input_size, input_size), Image.BILINEAR)


def _preprocess_batch(
    images: Sequence[Image.Image],
    input_size: int,
    mean: Optional[Sequence[float] | np.ndarray] = None,
    std: Optional[Sequence[float] | np.ndarray] = None,
    resize_mode: str = "squash",
):
    import torch

    mean_arr = (
        np.asarray(mean, dtype=np.float32)
        if mean is not None else IMAGENET_MEAN
    )
    std_arr = (
        np.asarray(std, dtype=np.float32)
        if std is not None else IMAGENET_STD
    )
    arrays = []
    for image in images:
        prepared = _prepare_image(image, input_size, resize_mode)
        arr = np.asarray(prepared, dtype=np.float32) / 255.0
        arr = (arr - mean_arr) / std_arr
        arrays.append(np.ascontiguousarray(arr.transpose(2, 0, 1)))
    stacked = np.stack(arrays, axis=0)
    return torch.from_numpy(stacked)


def _preprocess(
    image: Image.Image,
    input_size: int,
    mean: Optional[Sequence[float] | np.ndarray] = None,
    std: Optional[Sequence[float] | np.ndarray] = None,
    resize_mode: str = "squash",
):
    return _preprocess_batch([image], input_size, mean, std, resize_mode)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    out = np.empty_like(values, dtype=np.float64)
    positive = values >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    out[~positive] = exp_values / (1.0 + exp_values)
    return out


def _logits_to_probabilities(
    logits: np.ndarray, num_classes: int, temperature: float
) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    if num_classes == 1:
        return _sigmoid(scaled.reshape(-1))
    if num_classes == 2:
        if scaled.ndim != 2 or scaled.shape[1] != 2:
            raise ValueError(
                f"Expected (batch, 2) logits for num_classes=2, got {scaled.shape}"
            )
        shifted = scaled - np.max(scaled, axis=1, keepdims=True)
        exp_values = np.exp(shifted)
        return exp_values[:, 1] / np.sum(exp_values, axis=1)
    raise ValueError(f"Unsupported num_classes={num_classes}")


def _build_result(
    probability: float,
    raw_probability: float,
    *,
    config: dict,
    checkpoint_path: Path,
    device_name: str,
    ensemble_weight: float,
) -> dict:
    probability = float(np.clip(probability, 0.0, 1.0))
    raw_probability = float(np.clip(raw_probability, 0.0, 1.0))
    threshold = float(config["threshold"])
    predicted_label = "synthetic" if probability >= threshold else "real"

    module_warnings: list[str] = []
    # Heuristic uncertainty: confident far from 0.5, ambiguous near 0.5.
    confidence = float(np.clip(0.5 + abs(probability - 0.5), 0.5, 1.0))

    if abs(probability - threshold) < 0.10:
        module_warnings.append(
            f"Probability {probability:.3f} is close to decision threshold "
            f"{threshold:.2f}; low margin."
        )
    if config.get("calibrated"):
        module_warnings.append(
            "Temperature and threshold were fitted on validation data; "
            "confidence is derived from the probability margin, not a "
            "conformal guarantee."
        )
    else:
        module_warnings.append(
            "Deep learning confidence is heuristic (distance from 0.5) until the "
            "model is calibrated on a validation set."
        )

    return make_result(
        "deep_learning",
        enabled=True,
        score=probability,
        confidence=confidence,
        ensemble_weight=ensemble_weight,
        features={
            "probability_synthetic": round(probability, 6),
            "uncalibrated_probability_synthetic": round(raw_probability, 6),
            "predicted_label": predicted_label,
            "threshold": threshold,
            "temperature": float(config.get("temperature", DEFAULT_TEMPERATURE)),
            "calibrated": bool(config.get("calibrated", False)),
            "confidence_heuristic": True,
            "model": config["model_name"],
            "input_size": config["input_size"],
            "num_classes": config["num_classes"],
            "preprocessing": config.get("preprocessing"),
            "checkpoint": str(checkpoint_path),
            "device": device_name,
            "dataset_hash": config.get("dataset_hash"),
            "split_hash": config.get("split_hash"),
            "training_metrics": config.get("metrics"),
        },
        visualizations={},
        warnings=module_warnings,
    )


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def analyze_deep_learning_batch(
    images: Sequence[Image.Image],
    assessment: Optional[dict | Sequence[Optional[dict]]] = None,
    model_path: Optional[str | Path] = None,
    device: Optional[str] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[dict]:
    """
    Runs the checkpoint on a batch of images in chunks, returning one module
    result per input image in the original order. Missing dependencies or a
    missing checkpoint produce disabled results for every image.
    """
    image_list = list(images)
    if not image_list:
        return []
    if int(batch_size) <= 0:
        raise ValueError("batch_size must be >= 1")
    batch_size = int(batch_size)

    if isinstance(assessment, (list, tuple)):
        if len(assessment) != len(image_list):
            raise ValueError("assessment list must match images length")
        assessments: list[Optional[dict]] = list(assessment)
    else:
        assessments = [assessment] * len(image_list)

    results: list[Optional[dict]] = [None] * len(image_list)
    enabled_indices: list[int] = []
    weights: dict[int, float] = {}
    for index, item_assessment in enumerate(assessments):
        if item_assessment is not None and "deep_learning" not in (
            item_assessment.get("active_modules", ["deep_learning"])
        ):
            results[index] = disabled_result(
                "deep_learning", "deep_learning module disabled by input_assessment."
            )
            continue
        weight = 1.0
        if item_assessment is not None:
            weight = float(
                item_assessment.get("module_weights", {}).get("deep_learning", 1.0)
            )
        weights[index] = weight
        enabled_indices.append(index)

    if not enabled_indices:
        return [result for result in results if result is not None]

    def _disable_all(reason: str) -> list[dict]:
        return [
            existing if existing is not None
            else disabled_result("deep_learning", reason)
            for existing in results
        ]

    deps_ok, deps_reason = dependency_status()
    if not deps_ok:
        return _disable_all(deps_reason or "dependencies missing")

    checkpoint_path = Path(model_path) if model_path is not None else DEFAULT_DL_WEIGHTS
    weights_ok, weights_reason = model_status(checkpoint_path)
    if not weights_ok:
        return _disable_all(weights_reason or "checkpoint missing")

    device_name = _select_device(device)
    try:
        model, config = _load_model(str(checkpoint_path), device_name)
    except Exception as exc:
        return _disable_all(f"failed to load checkpoint {checkpoint_path}: {exc}")

    import torch

    for start in range(0, len(enabled_indices), batch_size):
        chunk_indices = enabled_indices[start:start + batch_size]
        try:
            tensor = _preprocess_batch(
                [image_list[i] for i in chunk_indices],
                config["input_size"],
                config.get("mean"),
                config.get("std"),
                (config.get("preprocessing") or {}).get("resize", "squash"),
            ).to(device_name)
            with torch.no_grad():
                logits_tensor = model(tensor)
            logits = logits_tensor.detach().float().cpu().numpy()
            if logits.shape[0] != len(chunk_indices):
                raise ValueError(
                    f"model returned {logits.shape[0]} logits for "
                    f"{len(chunk_indices)} images"
                )
            calibrated_probs = _logits_to_probabilities(
                logits, config["num_classes"], config["temperature"]
            )
            raw_probs = _logits_to_probabilities(
                logits, config["num_classes"], DEFAULT_TEMPERATURE
            )
            for offset, image_index in enumerate(chunk_indices):
                results[image_index] = _build_result(
                    float(calibrated_probs[offset]),
                    float(raw_probs[offset]),
                    config=config,
                    checkpoint_path=checkpoint_path,
                    device_name=device_name,
                    ensemble_weight=weights[image_index],
                )
        except Exception as exc:
            for image_index in chunk_indices:
                results[image_index] = disabled_result(
                    "deep_learning", f"inference failed: {exc}"
                )

    return [result if result is not None else disabled_result(
        "deep_learning", "inference did not produce a result"
    ) for result in results]


def analyze_deep_learning(
    image: Image.Image,
    assessment: Optional[dict] = None,
    model_path: Optional[str | Path] = None,
    device: Optional[str] = None,
) -> dict:
    """
    Runs the fine-tuned classifier when dependencies and a checkpoint are
    available; otherwise returns a disabled module result with an explicit
    reason (never a fabricated score).
    """
    return analyze_deep_learning_batch(
        [image],
        assessment=assessment,
        model_path=model_path,
        device=device,
        batch_size=1,
    )[0]


# Alias matching the other modules' naming style
analyze = analyze_deep_learning


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="TrueFrame - Deep Learning Classifier Module",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("image", help="Path to the image to analyze.")
    parser.add_argument("--weights", default=None, help="Path to trained checkpoint.")
    parser.add_argument("--device", default=None, help="torch device (cpu, cuda, mps).")
    args = parser.parse_args()

    img = Image.open(args.image)
    img.load()
    result = analyze_deep_learning(img, model_path=args.weights, device=args.device)
    print(json.dumps(result, indent=2, default=str))
