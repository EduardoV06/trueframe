# trueframe/training.py
#
# Lazy PyTorch/timm runtime helpers for detector training, frozen linear
# probes, latency benchmarking and checkpoint export. Keeping torch imports
# inside functions lets the classical pipeline and test suite run without the
# optional deep-learning extra installed.

from __future__ import annotations

import copy
import random
import statistics
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from .detector import fit_linear_probe, linear_probe_logits
from .evaluation import (
    binary_metrics,
    evaluate_predictions,
    fit_temperature,
    select_threshold,
    temperature_probabilities,
    worst_slice_auc,
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def dependency_status() -> tuple[bool, Optional[str]]:
    """Returns (available, reason_if_missing) for torch, torchvision and timm."""
    for module_name in ("torch", "torchvision", "timm"):
        try:
            __import__(module_name)
        except Exception as exc:
            return False, (
                f"{module_name} not available ({exc}); "
                'install with: pip install -e ".[dl]"'
            )
    return True, None


def select_device(device: Optional[str] = None) -> str:
    """Explicit override, otherwise cuda -> mps -> cpu."""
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


def _seed_everything(seed: int) -> None:
    import torch

    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_preprocessing(
    model,
    model_name: Optional[str] = None,
    input_size: Optional[int] = None,
) -> dict:
    """Resolves input size / normalization from a timm model data config."""
    mean = list(IMAGENET_MEAN)
    std = list(IMAGENET_STD)
    config_input_size: Optional[int] = None
    try:
        import timm

        data_config = timm.data.resolve_model_data_config(model)
        raw_mean = data_config.get("mean")
        raw_std = data_config.get("std")
        raw_size = data_config.get("input_size")
        if raw_mean is not None and len(raw_mean) == 3:
            mean = [float(value) for value in raw_mean]
        if raw_std is not None and len(raw_std) == 3:
            std = [float(value) for value in raw_std]
        if raw_size is not None:
            config_input_size = int(list(raw_size)[-1])
    except Exception:
        pass

    if input_size is not None:
        resolved_size = int(input_size)
    elif config_input_size is not None:
        resolved_size = config_input_size
    elif model_name == "efficientnet_b4":
        resolved_size = 380
    else:
        resolved_size = 224
    if resolved_size <= 0:
        raise ValueError("input_size must be positive")
    if any(value == 0 for value in std):
        raise ValueError("preprocessing std values must be non-zero")
    return {
        "resize": "squash",
        "mean": [float(value) for value in mean],
        "std": [float(value) for value in std],
        "input_size": resolved_size,
    }


def build_transforms(preprocessing: dict, augment: bool = True):
    """Builds torchvision train/validation transforms matching inference."""
    from torchvision import transforms

    input_size = int(preprocessing["input_size"])
    mean = list(preprocessing["mean"])
    std = list(preprocessing["std"])
    normalize = transforms.Normalize(mean, std)

    train_ops: list = []
    if augment:
        train_ops.extend(
            [
                transforms.RandomResizedCrop(
                    input_size, scale=(0.75, 1.0), ratio=(0.85, 1.18)
                ),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(
                    brightness=0.10, contrast=0.10, saturation=0.08, hue=0.02
                ),
            ]
        )
    else:
        train_ops.append(transforms.Resize((input_size, input_size)))
    train_ops.extend([transforms.ToTensor(), normalize])

    val_tf = transforms.Compose(
        [
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return transforms.Compose(train_ops), val_tf


def make_dataset(samples: Sequence[dict], transform):
    """Creates a torch Dataset loading manifest-resolved image samples."""
    import torch
    from PIL import Image

    class _ManifestImageDataset(torch.utils.data.Dataset):
        def __init__(self, items: Sequence[dict], image_transform):
            self.items = list(items)
            self.image_transform = image_transform

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, index: int):
            item = self.items[index]
            with Image.open(item["path"]) as image:
                rgb = image.convert("RGB")
                tensor = self.image_transform(rgb)
            return tensor, int(item["label"])

    return _ManifestImageDataset(samples, transform)


def _squeeze_logits(output) -> "object":
    if isinstance(output, (tuple, list)):
        output = output[0]
    if output.ndim == 2:
        if output.shape[1] != 1:
            raise ValueError(
                f"Expected one logit per image, got shape {tuple(output.shape)}"
            )
        return output[:, 0]
    return output.reshape(-1)


def predict_logits(model, loader, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Runs deterministic inference and returns (logits, labels) arrays."""
    import torch

    model.eval()
    logits_out: list[float] = []
    labels_out: list[int] = []
    with torch.no_grad():
        for images, labels in loader:
            output = model(images.to(device))
            logits = _squeeze_logits(output)
            logits_out.extend(float(v) for v in logits.detach().cpu().numpy())
            labels_out.extend(int(v) for v in labels.tolist())
    return (
        np.asarray(logits_out, dtype=np.float64),
        np.asarray(labels_out, dtype=np.int64),
    )


def extract_features(model, loader, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Extracts pooled backbone features and labels without gradients."""
    import torch

    model.eval()
    chunks: list[np.ndarray] = []
    labels_out: list[int] = []
    with torch.no_grad():
        for images, labels in loader:
            output = model(images.to(device))
            if isinstance(output, (tuple, list)):
                output = output[0]
            if output.ndim > 2:
                output = output.reshape(output.shape[0], -1)
            chunks.append(output.detach().float().cpu().numpy())
            labels_out.extend(int(v) for v in labels.tolist())
    if not chunks:
        return np.empty((0, 0), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return (
        np.concatenate(chunks, axis=0).astype(np.float32),
        np.asarray(labels_out, dtype=np.int64),
    )


def _synchronize(device: str) -> None:
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device.startswith("mps"):
        try:
            torch.mps.synchronize()
        except Exception:
            pass


def measure_latency(
    model,
    input_size: int,
    device: str,
    *,
    batch_sizes: Sequence[int] = (1, 8, 32),
    warmup: int = 2,
    repeats: int = 5,
) -> list[dict]:
    """Measures average inference latency/throughput at several batch sizes."""
    import torch

    model.to(device)
    model.eval()
    results: list[dict] = []
    with torch.no_grad():
        for raw_batch_size in batch_sizes:
            batch_size = int(raw_batch_size)
            if batch_size <= 0:
                raise ValueError("batch sizes must be positive")
            inputs = torch.randn(batch_size, 3, input_size, input_size, device=device)
            for _ in range(max(0, int(warmup))):
                _ = model(inputs)
                _synchronize(device)
            timings: list[float] = []
            for _ in range(max(1, int(repeats))):
                _synchronize(device)
                started = time.perf_counter()
                _ = model(inputs)
                _synchronize(device)
                timings.append(time.perf_counter() - started)
            avg_seconds = statistics.median(timings)
            results.append(
                {
                    "batch_size": batch_size,
                    "latency_ms_per_batch": round(avg_seconds * 1000.0, 4),
                    "latency_ms_per_image": round(
                        avg_seconds * 1000.0 / batch_size, 4
                    ),
                    "throughput_img_s": round(batch_size / avg_seconds, 4)
                    if avg_seconds > 0 else None,
                    "warmup": int(warmup),
                    "repeats": max(1, int(repeats)),
                }
            )
    return results


def _check_two_classes(samples: Sequence[dict], split_name: str) -> None:
    if not samples:
        raise ValueError(f"{split_name} samples are empty")
    labels = {int(sample["label"]) for sample in samples}
    if labels != {0, 1}:
        raise ValueError(
            f"{split_name} split must contain both real (0) and synthetic (1) "
            f"samples, got labels {sorted(labels)}"
        )


def train_binary_classifier(
    train_samples: Sequence[dict],
    val_samples: Sequence[dict],
    *,
    model_name: str,
    output_path: str | Path,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 3e-4,
    input_size: Optional[int] = None,
    pretrained: bool = True,
    num_workers: int = 4,
    patience: int = 5,
    seed: int = 42,
    device: Optional[str] = None,
    augment: bool = True,
    metadata: Optional[dict] = None,
    progress: Optional[Callable[[dict], None]] = None,
) -> dict:
    """
    Fine-tunes a timm binary classifier with early stopping and validation-only
    temperature/threshold calibration, then saves a checkpoint compatible with
    trueframe/pipeline/deep_learning.py.
    """
    import timm
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    if int(epochs) < 1:
        raise ValueError("epochs must be >= 1")
    if int(batch_size) < 1:
        raise ValueError("batch_size must be >= 1")
    if int(patience) < 1:
        raise ValueError("patience must be >= 1")
    _check_two_classes(train_samples, "training")
    _check_two_classes(val_samples, "validation")

    _seed_everything(seed)
    device_name = select_device(device)
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=1)
    preprocessing = resolve_preprocessing(model, model_name, input_size)
    model.to(device_name)

    train_tf, val_tf = build_transforms(preprocessing, augment=augment)
    train_ds = make_dataset(train_samples, train_tf)
    val_ds = make_dataset(val_samples, val_tf)
    pin_memory = device_name.startswith("cuda")
    train_loader = DataLoader(
        train_ds,
        batch_size=int(batch_size),
        shuffle=True,
        num_workers=int(num_workers),
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=pin_memory,
    )

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(epochs))
    )

    best_state = None
    best_epoch: Optional[int] = None
    best_val_auc: Optional[float] = None
    no_improve = 0
    early_stopped = False
    history: list[dict] = []

    for epoch in range(1, int(epochs) + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            images = images.to(device_name)
            targets = labels.float().to(device_name)
            optimizer.zero_grad()
            logits = _squeeze_logits(model(images))
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            batch_count = int(images.shape[0])
            running_loss += float(loss.item()) * batch_count
            seen += batch_count
        scheduler.step()
        train_loss = running_loss / max(1, seen)

        val_logits, val_labels = predict_logits(model, val_loader, device_name)
        val_probs = temperature_probabilities(val_logits, 1.0)
        raw_metrics = binary_metrics(val_labels.tolist(), val_probs.tolist(), 0.5)
        val_auc = raw_metrics["auc_roc"]
        val_acc = raw_metrics["accuracy"]
        entry = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_auc": val_auc,
            "val_accuracy": val_acc,
        }
        history.append(entry)
        if progress is not None:
            progress(entry)

        if val_auc is not None and (
            best_val_auc is None or val_auc > best_val_auc + 1e-9
        ):
            best_val_auc = float(val_auc)
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= int(patience):
                early_stopped = True
                break

    if best_state is None:
        raise ValueError("validation set must contain both real and synthetic images")

    model.load_state_dict(best_state)
    model.to(device_name)
    val_logits, val_labels = predict_logits(model, val_loader, device_name)
    temperature = fit_temperature(val_logits, val_labels.tolist())
    raw_probs = temperature_probabilities(val_logits, 1.0)
    calibrated_probs = temperature_probabilities(val_logits, temperature)
    threshold = select_threshold(val_labels.tolist(), calibrated_probs.tolist())
    raw_metrics = binary_metrics(val_labels.tolist(), raw_probs.tolist(), 0.5)
    validation_report = evaluate_predictions(
        val_samples, calibrated_probs.tolist(), threshold=threshold
    )

    parameter_count = int(sum(param.numel() for param in model.parameters()))
    metrics = {
        "best_val_auc_roc": best_val_auc,
        "best_epoch": best_epoch,
        "epochs_requested": int(epochs),
        "epochs_run": len(history),
        "early_stopped": early_stopped,
        "temperature": temperature,
        "threshold": threshold,
        "calibrated_validation": validation_report["overall"],
        "uncalibrated_validation_at_0.5": raw_metrics,
        "worst_provider_auc": worst_slice_auc(
            validation_report, "by_provider", min_n=10
        ),
    }
    training_config = {
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "num_workers": int(num_workers),
        "patience": int(patience),
        "seed": int(seed),
        "augment": bool(augment),
        "pretrained": bool(pretrained),
        "device": device_name,
    }
    checkpoint = {
        "state_dict": best_state,
        "format_version": 2,
        "model_name": model_name,
        "num_classes": 1,
        "input_size": preprocessing["input_size"],
        "preprocessing": preprocessing,
        "threshold": threshold,
        "temperature": temperature,
        "calibrated": True,
        "class_to_idx": {"real": 0, "synthetic": 1},
        "metrics": metrics,
        "training": training_config,
        "created_by": "trueframe.training.train_binary_classifier",
    }
    if metadata:
        for key, value in metadata.items():
            if key not in checkpoint:
                checkpoint[key] = value

    resolved_output = Path(output_path)
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, resolved_output)

    return {
        "checkpoint": str(resolved_output),
        "checkpoint_bytes": resolved_output.stat().st_size,
        "model_name": model_name,
        "device": device_name,
        "parameter_count": parameter_count,
        "preprocessing": preprocessing,
        "temperature": temperature,
        "threshold": threshold,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "early_stopped": early_stopped,
        "history": history,
        "validation": validation_report,
        "uncalibrated_validation_at_0.5": raw_metrics,
        "metadata": copy.deepcopy(metadata or {}),
    }


def run_linear_probe(
    train_samples: Sequence[dict],
    val_samples: Sequence[dict],
    *,
    model_name: str,
    pretrained: bool = True,
    input_size: Optional[int] = None,
    batch_size: int = 16,
    num_workers: int = 4,
    device: Optional[str] = None,
    l2: float = 1e-3,
    max_iter: int = 200,
    seed: int = 42,
    latency_devices: Optional[Sequence[str]] = None,
    latency_batch_sizes: Sequence[int] = (1, 8, 32),
    latency_warmup: int = 2,
    latency_repeats: int = 5,
) -> dict:
    """Runs a frozen-backbone linear probe with deterministic preprocessing."""
    import timm
    from torch.utils.data import DataLoader

    _check_two_classes(train_samples, "training")
    _check_two_classes(val_samples, "validation")
    _seed_everything(seed)
    device_name = select_device(device)
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
    preprocessing = resolve_preprocessing(model, model_name, input_size)
    model.to(device_name)
    model.eval()

    _, eval_tf = build_transforms(preprocessing, augment=False)
    train_loader = DataLoader(
        make_dataset(train_samples, eval_tf),
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
    )
    val_loader = DataLoader(
        make_dataset(val_samples, eval_tf),
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
    )

    train_features, train_labels = extract_features(model, train_loader, device_name)
    val_features, _ = extract_features(model, val_loader, device_name)
    probe = fit_linear_probe(
        train_features, train_labels.tolist(), l2=l2, max_iter=max_iter
    )
    val_logits = linear_probe_logits(val_features, probe)
    val_probs = temperature_probabilities(val_logits, 1.0)
    validation_report = evaluate_predictions(
        val_samples, val_probs.tolist(), threshold=0.5
    )

    backbone_params = int(sum(p.numel() for p in model.parameters()))
    backbone_bytes = int(
        sum(p.numel() * p.element_size() for p in model.parameters())
    )
    head_params = int(len(probe["weights"]) + 1)
    feature_dim = int(val_features.shape[1]) if val_features.ndim == 2 else 0
    head_bytes = head_params * 8  # NumPy float64 parameters

    latency: dict[str, list[dict]] = {}
    if latency_devices:
        for latency_device in latency_devices:
            try:
                latency[latency_device] = measure_latency(
                    model,
                    preprocessing["input_size"],
                    latency_device,
                    batch_sizes=latency_batch_sizes,
                    warmup=latency_warmup,
                    repeats=latency_repeats,
                )
            except Exception as exc:
                latency[latency_device] = [{"error": str(exc)}]
        model.to(device_name)

    return {
        "status": "ok",
        "model": model_name,
        "pretrained": bool(pretrained),
        "device": device_name,
        "preprocessing": preprocessing,
        "feature_dim": feature_dim,
        "parameter_count": backbone_params + head_params,
        "model_bytes": backbone_bytes + head_bytes,
        "probe": {"l2": float(l2), "max_iter": int(max_iter)},
        "validation": validation_report,
        "latency": latency,
        "training_samples": len(train_samples),
        "validation_samples": len(val_samples),
    }
