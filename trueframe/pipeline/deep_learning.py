# trueframe/pipeline/deep_learning.py
#
# Deep Learning Classifier Module (EfficientNet-B4 baseline)
# ----------------------------------------------------------
# Inference wrapper around a fine-tuned EfficientNet-B4 checkpoint trained on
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
#     'input_size': 380,                 # optional, default 380
#     'threshold': 0.5,                  # optional decision threshold
#     'metrics': {'auc_roc': ..., ...},  # optional training metadata
#   }
#
# Output contract (Ensemble Layer): see common.make_result().
#
# Dependencies (optional): torch, timm (extra `trueframe[dl]`).

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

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
            "Train/export weights with scripts/train_classifier.py; "
            "no pretrained detector weights are bundled or invented."
        )
    return True, None


# ---------------------------------------------------------------------------
# Model loading (cached)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=2)
def _load_model(model_path: str, device_name: str):
    import timm
    import torch

    checkpoint = torch.load(model_path, map_location=device_name, weights_only=False)

    if isinstance(checkpoint, dict) and (
        "state_dict" in checkpoint or "model_state_dict" in checkpoint
    ):
        state_dict = checkpoint.get("state_dict") or checkpoint["model_state_dict"]
        metadata = {k: v for k, v in checkpoint.items()
                    if k not in ("state_dict", "model_state_dict")}
    else:
        state_dict = checkpoint
        metadata = {}

    model_name = str(metadata.get("model_name", DEFAULT_MODEL_NAME))
    num_classes = int(metadata.get("num_classes", 1))
    if num_classes not in (1, 2):
        raise ValueError(f"Unsupported num_classes={num_classes} (expected 1 or 2)")

    model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
    model.load_state_dict(state_dict)
    model.to(device_name)
    model.eval()

    config = {
        "model_name": model_name,
        "num_classes": num_classes,
        "input_size": int(metadata.get("input_size", DEFAULT_INPUT_SIZE)),
        "threshold": float(metadata.get("threshold", DEFAULT_THRESHOLD)),
        "metrics": metadata.get("metrics"),
    }
    return model, config


def _preprocess(image: Image.Image, input_size: int):
    import torch

    rgb = image.convert("RGB").resize((input_size, input_size), Image.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
    return tensor.unsqueeze(0)


def _select_device(device: Optional[str]) -> str:
    if device:
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def analyze_deep_learning(
    image: Image.Image,
    assessment: Optional[dict] = None,
    model_path: Optional[str | Path] = None,
    device: Optional[str] = None,
) -> dict:
    """
    Runs the fine-tuned EfficientNet-B4 classifier when dependencies and a
    checkpoint are available; otherwise returns a disabled module result with
    an explicit reason (never a fabricated score).
    """
    module_warnings: list[str] = []
    ensemble_weight = 1.0

    if assessment is not None:
        if "deep_learning" not in assessment.get("active_modules", ["deep_learning"]):
            return disabled_result(
                "deep_learning", "deep_learning module disabled by input_assessment."
            )
        ensemble_weight = assessment.get("module_weights", {}).get("deep_learning", 1.0)

    deps_ok, deps_reason = dependency_status()
    if not deps_ok:
        return disabled_result("deep_learning", deps_reason or "dependencies missing")

    checkpoint_path = Path(model_path) if model_path is not None else DEFAULT_DL_WEIGHTS
    weights_ok, weights_reason = model_status(checkpoint_path)
    if not weights_ok:
        return disabled_result(
            "deep_learning", weights_reason or "checkpoint missing"
        )

    device_name = _select_device(device)
    try:
        model, config = _load_model(str(checkpoint_path), device_name)
    except Exception as exc:
        return disabled_result(
            "deep_learning", f"failed to load checkpoint {checkpoint_path}: {exc}"
        )

    try:
        import torch

        tensor = _preprocess(image, config["input_size"]).to(device_name)
        with torch.no_grad():
            logits = model(tensor)
            if config["num_classes"] == 1:
                probability = float(torch.sigmoid(logits).reshape(-1)[0].item())
            else:
                probability = float(torch.softmax(logits, dim=1)[0, 1].item())
    except Exception as exc:
        return disabled_result("deep_learning", f"inference failed: {exc}")

    probability = float(np.clip(probability, 0.0, 1.0))
    threshold = config["threshold"]
    predicted_label = "synthetic" if probability >= threshold else "real"

    # Heuristic uncertainty: confident far from 0.5, ambiguous near 0.5.
    # Replace with temperature/calibration once validation data is available.
    confidence = float(np.clip(0.5 + abs(probability - 0.5), 0.5, 1.0))

    if abs(probability - threshold) < 0.10:
        module_warnings.append(
            f"Probability {probability:.3f} is close to decision threshold "
            f"{threshold:.2f} — low margin."
        )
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
            "predicted_label": predicted_label,
            "threshold": threshold,
            "confidence_heuristic": True,
            "model": config["model_name"],
            "input_size": config["input_size"],
            "num_classes": config["num_classes"],
            "checkpoint": str(checkpoint_path),
            "device": device_name,
            "training_metrics": config.get("metrics"),
        },
        visualizations={},
        warnings=module_warnings,
    )


# Alias matching the other modules' naming style
analyze = analyze_deep_learning


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="TrueFrame — Deep Learning Classifier Module",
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
