from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from trueframe import detector, evaluation, training
from trueframe.pipeline import deep_learning
from trueframe.pipeline.common import MODULE_RESULT_KEYS


def _save_pattern(path: Path, seed: int, size: int = 32) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def _make_samples(root: Path, split: str, count: int, start_seed: int = 0) -> list[dict]:
    samples: list[dict] = []
    for index in range(count):
        label = index % 2
        provider = "flux" if label else "real:coco"
        relative = f"{split}/{provider}/{index:03d}.png"
        _save_pattern(root / relative, seed=start_seed + index)
        samples.append(
            {
                "id": f"{split}-{index}",
                "path": str(root / relative),
                "relative_path": relative,
                "label": label,
                "label_name": "synthetic" if label else "real",
                "provider": provider,
                "category": "scenes",
                "tier": "core" if label else "real",
                "variant": "normalized",
                "split": split,
                "source_dataset": "test",
                "sha256": None,
            }
        )
    return samples


# ---------------------------------------------------------------------------
# Metrics and calibration
# ---------------------------------------------------------------------------

def test_calibration_and_calibration_metrics():
    labels = [0, 0, 1, 1]
    probs = [0.1, 0.2, 0.8, 0.9]
    assert evaluation.brier_score(labels, probs) == pytest.approx(0.025)
    assert evaluation.expected_calibration_error(
        labels, probs, n_bins=2
    ) == pytest.approx(0.15)
    assert evaluation.tpr_at_fpr(
        [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 0.05
    ) == pytest.approx(1.0)
    assert evaluation.tpr_at_fpr(
        [0, 0, 1, 1], [0.6, 0.9, 0.7, 0.8], 0.05
    ) == pytest.approx(0.0)
    assert evaluation.tpr_at_fpr([0, 1], [0.5, 0.5], 0.05) == pytest.approx(0.0)
    assert evaluation.tpr_at_fpr([0, 0], [0.1, 0.2], 0.05) is None
    with pytest.raises(ValueError):
        evaluation.tpr_at_fpr([0, 1], [0.1, 0.9], 0.0)
    with pytest.raises(ValueError):
        evaluation.expected_calibration_error([0, 1], [0.1, 0.9], n_bins=0)

    metrics = evaluation.binary_metrics(labels, probs, threshold=0.5)
    assert metrics["auc_roc"] == 1.0
    assert metrics["brier"] == pytest.approx(0.025)
    assert metrics["ece"] == pytest.approx(0.15)
    assert metrics["tpr_at_1pct_fpr"] == pytest.approx(1.0)
    assert metrics["tpr_at_5pct_fpr"] == pytest.approx(1.0)

    assert training.dependency_status()[0] in (True, False)

    # Temperature scaling is monotonic and fit improves or preserves NLL.
    calibrated = evaluation.temperature_probabilities([-2.0, 0.0, 2.0], 2.0)
    assert calibrated[0] < calibrated[1] < calibrated[2]
    assert calibrated[1] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        evaluation.temperature_probabilities([1.0], 0.0)
    logits = [3.0, -3.0, -2.0, 2.0]
    fit_labels = [0, 1, 0, 1]
    temperature = evaluation.fit_temperature(logits, fit_labels)
    assert temperature > 0
    assert evaluation.fit_temperature([1.0, 2.0], [1, 1]) == 1.0
    from scipy.special import expit

    uncalibrated_nll = float(
        np.mean(
            np.logaddexp(0.0, np.asarray(logits))
            - np.asarray(fit_labels) * np.asarray(logits)
        )
    )
    calibrated_probs = evaluation.temperature_probabilities(logits, temperature)
    calibrated_nll = float(
        np.mean(
            -np.asarray(fit_labels) * np.log(calibrated_probs)
            - (1 - np.asarray(fit_labels)) * np.log(1 - calibrated_probs)
        )
    )
    assert calibrated_nll <= uncalibrated_nll + 1e-9
    assert np.allclose(expit(np.asarray(logits) / 2.0),
                       evaluation.temperature_probabilities(logits, 2.0))

    assert evaluation.select_threshold(
        [0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9]
    ) == pytest.approx(0.6)
    assert evaluation.select_threshold([0, 0], [0.1, 0.2]) == 0.5
    with pytest.raises(ValueError):
        evaluation.select_threshold([0, 1], [0.2])


def test_evaluate_predictions_slices_and_worst_slice():
    records = [
        {"label": "real", "provider": "real:coco", "category": "scenes",
         "variant": "original", "source_dataset": "openfake", "tier": "real"},
        {"label": "synthetic", "provider": "flux", "category": "scenes",
         "variant": "original", "source_dataset": "openfake", "tier": "core"},
        {"label": "real", "provider": "real:coco", "category": "people",
         "variant": "social", "source_dataset": "openfake", "tier": "real"},
        {"label": "synthetic", "provider": "flux", "category": "people",
         "variant": "social", "source_dataset": "openfake", "tier": "core"},
    ]
    scores = [0.1, 0.9, 0.2, 0.8]
    report = evaluation.evaluate_predictions(records, scores, threshold=0.5)
    assert report["overall"]["auc_roc"] == 1.0
    assert report["n_records"] == 4
    assert report["slices"]["by_provider"]["flux"]["n"] == 2
    assert report["slices"]["by_category"]["people"]["n"] == 2
    assert report["social_copy"]["n"] == 2
    assert report["social_copy"]["auc_roc"] == 1.0
    assert evaluation.worst_slice_auc(
        report, "by_provider", min_n=2
    ) is None  # each provider slice has only one class here
    assert evaluation.worst_slice_auc(
        report, "by_category", min_n=2
    ) == pytest.approx(1.0)
    assert evaluation.worst_slice_auc(report, "by_category", min_n=10) is None
    with pytest.raises(ValueError):
        evaluation.evaluate_predictions(records, scores[:-1])


# ---------------------------------------------------------------------------
# Detector registry, manifest samples, fingerprints, probes and ranking
# ---------------------------------------------------------------------------

def test_candidate_registry_and_ranking():
    candidates = detector.candidate_backbones()
    names = [entry["name"] for entry in candidates]
    assert "repvit_m0_9" in names
    assert "mobilenetv4_conv_small" in names
    assert "efficientvit_b0" in names
    assert "edgenext_xx_small" in names
    assert "efficientnet_b4" in names
    upper = [entry for entry in candidates if entry["name"] == "efficientnet_b4"]
    assert upper[0]["role"] == "upper_bound"
    custom = detector.candidate_backbones(["my-model"])
    assert custom[0]["family"] == "custom"

    results = [
        {"status": "ok", "model": "a", "role": "lightweight", "family": "A",
         "selection": {"robust_auc": 0.95, "latency_ms_per_image": 20.0,
                       "model_bytes": 1000}},
        {"status": "ok", "model": "b", "role": "lightweight", "family": "B",
         "selection": {"robust_auc": 0.945, "latency_ms_per_image": 5.0,
                       "model_bytes": 800}},
        {"status": "ok", "model": "c", "role": "lightweight", "family": "C",
         "selection": {"robust_auc": 0.90, "latency_ms_per_image": 1.0,
                       "model_bytes": 100}},
        {"status": "ok", "model": "upper", "role": "upper_bound", "family": "U",
         "selection": {"robust_auc": 0.99, "latency_ms_per_image": 100.0,
                       "model_bytes": 5000}},
        {"status": "error", "model": "bad", "role": "lightweight",
         "selection": {"robust_auc": None}},
    ]
    ranking = detector.rank_benchmark_results(results, auc_tolerance=0.01)
    assert ranking["recommended"] == "upper"
    assert [entry["model"] for entry in ranking["ranking"]] == [
        "upper", "a", "b", "c"
    ]
    lightweight = detector.rank_benchmark_results(
        results, auc_tolerance=0.01, roles=["lightweight"]
    )
    assert lightweight["recommended"] == "b"
    strict = detector.rank_benchmark_results(
        results, auc_tolerance=0.0, roles=["lightweight"]
    )
    assert strict["recommended"] == "a"
    assert detector.rank_benchmark_results([], roles=["lightweight"])[
        "recommended"
    ] is None


def test_manifest_samples_fingerprints_and_filters(tmp_path):
    root = tmp_path / "data"
    records = [
        {"id": "r1", "path": "raw/a.png", "sha256": "a" * 64, "label": "real",
         "provider": "real:coco", "category": "scenes", "variant": "normalized",
         "split": "train", "tier": "real", "source_dataset": "openfake"},
        {"id": "r2", "path": "raw/b.png", "sha256": "b" * 64,
         "label": "synthetic", "provider": "flux", "category": "people",
         "variant": "normalized", "split": "train", "tier": "core",
         "source_dataset": "openfake"},
        {"id": "r3", "path": "raw/c.png", "sha256": "c" * 64,
         "label": "synthetic", "provider": "z-image", "category": "scenes",
         "variant": "normalized", "split": "validation", "tier": "mid",
         "source_dataset": "manual"},
    ]
    for relative in ("raw/a.png", "raw/b.png", "raw/c.png"):
        _save_pattern(root / relative, seed=1)

    train = detector.samples_for_split(records, root, "train")
    assert [sample["id"] for sample in train] == ["r1", "r2"]
    assert train[0]["label"] == 0 and train[1]["label"] == 1
    assert train[0]["path"] == str(root / "raw/a.png")
    filtered = detector.samples_for_split(
        records, root, "train", providers=["flux"]
    )
    assert [sample["id"] for sample in filtered] == ["r2"]
    limited = detector.samples_for_split(records, root, "train", limit=1)
    assert len(limited) == 1
    with pytest.raises(ValueError, match="No manifest records"):
        detector.samples_for_split(records, root, "test")

    missing_records = [dict(records[0], path="raw/missing.png")]
    with pytest.raises(FileNotFoundError, match="missing"):
        detector.samples_for_split(missing_records, root, "train")

    fp_full = detector.manifest_fingerprint(records)
    fp_full_again = detector.manifest_fingerprint(list(reversed(records)))
    assert fp_full == fp_full_again
    fp_train = detector.split_fingerprint(records, ["train"])
    fp_train_val = detector.split_fingerprint(records, ["train", "validation"])
    assert fp_train != fp_train_val
    assert detector.manifest_fingerprint(
        [dict(record, split="test") for record in records]
    ) != fp_full
    assert detector.split_fingerprint(
        [dict(record, split="test") if record["id"] == "r3" else record
         for record in records], ["train"]
    ) == fp_train

    counts = detector.split_counts(records)
    assert counts == {"train": 2, "validation": 1}


def test_linear_probe_fit_and_predict():
    features = np.array([[-2.0, 0.0], [-1.0, 0.2], [1.0, -0.2], [2.0, 0.0]])
    labels = [0, 0, 1, 1]
    probe = detector.fit_linear_probe(features, labels, l2=1e-3)
    logits = detector.linear_probe_logits(features, probe)
    assert np.all(logits[2:] > logits[:2])
    assert (logits >= 0.5).astype(int).tolist() == [0, 0, 1, 1]
    probe_path = {
        "weights": probe["weights"],
        "bias": probe["bias"],
        "mean": probe["mean"],
        "scale": probe["scale"],
    }
    logits_path = detector.linear_probe_logits(features.astype(np.float32), probe_path)
    assert np.allclose(logits_path, logits, atol=1e-4)
    with pytest.raises(ValueError):
        detector.fit_linear_probe(features, [0, 0, 0, 0])
    with pytest.raises(ValueError):
        detector.fit_linear_probe(features, [0, 1])
    with pytest.raises(ValueError):
        detector.linear_probe_logits(np.ones((2, 3)), probe)
    with pytest.raises(ValueError):
        detector.fit_linear_probe(np.array([[0.0], [1.0]]), [0, 1], l2=-1)


# ---------------------------------------------------------------------------
# Deep-learning batched inference and device selection
# ---------------------------------------------------------------------------

def _fake_split_loader(config: dict):
    def loader(model_path: str, device_name: str):
        import torch

        class TinyModel(torch.nn.Module):
            def __init__(self, num_classes: int):
                super().__init__()
                self.proj = torch.nn.Linear(3, num_classes)

            def forward(self, x):
                pooled = x.mean(dim=(2, 3))
                return self.proj(pooled)

        model = TinyModel(config["num_classes"])
        with torch.no_grad():
            if config["num_classes"] == 1:
                model.proj.weight.copy_(torch.tensor([[1.0, -1.0, 0.0]]))
                model.proj.bias.zero_()
            else:
                model.proj.weight.copy_(torch.tensor([[0.0, 1.0, 0.0],
                                                      [1.0, 0.0, 0.0]]))
                model.proj.bias.zero_()
        model.to(device_name)
        model.eval()
        return model, config

    return loader


def _default_config(**overrides) -> dict:
    config = {
        "model_name": "tiny",
        "num_classes": 1,
        "input_size": 8,
        "preprocessing": {"resize": "squash", "mean": [0.0, 0.0, 0.0],
                          "std": [1.0, 1.0, 1.0], "input_size": 8},
        "mean": np.array([0.0, 0.0, 0.0], dtype=np.float32),
        "std": np.array([1.0, 1.0, 1.0], dtype=np.float32),
        "temperature": 2.0,
        "threshold": 0.5,
        "calibrated": True,
        "metrics": {"best_val_auc_roc": 0.9},
        "dataset_hash": "d" * 64,
        "split_hash": "s" * 64,
    }
    config.update(overrides)
    return config


def test_deep_learning_batch_inference_and_fallbacks(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    checkpoint = tmp_path / "tiny.pt"
    checkpoint.write_bytes(b"fake checkpoint placeholder")

    red = Image.new("RGB", (8, 8), (255, 0, 0))
    green = Image.new("RGB", (8, 8), (0, 255, 0))
    blue = Image.new("RGB", (8, 8), (0, 0, 255))
    images = [red, green, blue]

    config = _default_config()
    monkeypatch.setattr(deep_learning, "dependency_status", lambda: (True, None))
    monkeypatch.setattr(deep_learning, "_load_model", _fake_split_loader(config))

    results = deep_learning.analyze_deep_learning_batch(
        images, model_path=checkpoint, device="cpu", batch_size=2
    )
    assert len(results) == 3
    for result in results:
        assert tuple(result.keys()) == MODULE_RESULT_KEYS
        assert result["enabled"] is True
        assert result["score"] is not None
        assert result["features"]["temperature"] == 2.0
        assert result["features"]["calibrated"] is True
        assert result["features"]["device"] == "cpu"
        assert result["features"]["dataset_hash"] == "d" * 64
        assert result["features"]["threshold"] == 0.5
    raw_probs = [result["features"]["uncalibrated_probability_synthetic"]
                 for result in results]
    assert raw_probs[0] > raw_probs[2] > raw_probs[1]
    # Single-image entry point returns the same result as the batch path.
    single = deep_learning.analyze_deep_learning(
        red, model_path=checkpoint, device="cpu"
    )
    assert single["score"] == pytest.approx(results[0]["score"])
    assert len(single["warnings"]) >= 1

    # Per-image assessment list: one disabled, one weighted.
    assessment = {
        "active_modules": ["fft", "noise_srm", "dct", "exif", "deep_learning"],
        "module_weights": {"deep_learning": 0.25},
    }
    disabled_assessment = {
        "active_modules": [],
        "module_weights": {"deep_learning": 0.0},
    }
    mixed = deep_learning.analyze_deep_learning_batch(
        images[:2],
        assessment=[disabled_assessment, assessment],
        model_path=checkpoint,
        device="cpu",
        batch_size=4,
    )
    assert mixed[0]["enabled"] is False
    assert any("input_assessment" in warning for warning in mixed[0]["warnings"])
    assert mixed[1]["enabled"] is True
    assert mixed[1]["ensemble_weight"] == 0.25

    # Missing checkpoint, missing dependencies and bad batch size fail gracefully.
    missing = deep_learning.analyze_deep_learning_batch(
        images[:1], model_path=tmp_path / "missing.pt", device="cpu"
    )
    assert missing[0]["enabled"] is False and missing[0]["score"] is None
    monkeypatch.setattr(
        deep_learning, "dependency_status", lambda: (False, "timm missing")
    )
    unavailable = deep_learning.analyze_deep_learning_batch(
        images[:2], model_path=checkpoint, device="cpu"
    )
    assert all(result["enabled"] is False for result in unavailable)
    assert all("timm missing" in result["warnings"][0] for result in unavailable)
    monkeypatch.setattr(deep_learning, "dependency_status", lambda: (True, None))
    with pytest.raises(ValueError):
        deep_learning.analyze_deep_learning_batch(
            images, model_path=checkpoint, batch_size=0
        )
    with pytest.raises(ValueError):
        deep_learning.analyze_deep_learning_batch(
            images[:2],
            assessment=[assessment],
            model_path=checkpoint,
        )
    assert deep_learning.analyze_deep_learning_batch([], model_path=checkpoint) == []

    # Two-class softmax path.
    config2 = _default_config(
        num_classes=2, temperature=1.0,
        preprocessing={"resize": "center_crop", "mean": [0.0, 0.0, 0.0],
                       "std": [1.0, 1.0, 1.0], "input_size": 8},
    )
    monkeypatch.setattr(deep_learning, "_load_model", _fake_split_loader(config2))
    two_class = deep_learning.analyze_deep_learning_batch(
        [images[0], images[1]], model_path=checkpoint, device="cpu", batch_size=2
    )
    assert two_class[0]["score"] > 0.5
    assert two_class[1]["score"] < 0.5
    assert torch is not None


def test_device_selection_prefers_cuda_then_mps_then_cpu(monkeypatch):
    torch = pytest.importorskip("torch")
    original_mps = getattr(torch.backends, "mps", None)
    try:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        assert deep_learning._select_device(None) == "cuda"
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(
            torch.backends, "mps", types.SimpleNamespace(is_available=lambda: True)
        )
        assert deep_learning._select_device(None) == "mps"
        monkeypatch.setattr(
            torch.backends, "mps", types.SimpleNamespace(is_available=lambda: False)
        )
        assert deep_learning._select_device(None) == "cpu"
        assert deep_learning._select_device("cuda:0") == "cuda:0"
    finally:
        if original_mps is not None:
            torch.backends.mps = original_mps


def test_preprocessing_batch_shape_and_center_crop():
    torch = pytest.importorskip("torch")
    image = Image.new("RGB", (20, 10), (128, 128, 128))
    batch = deep_learning._preprocess_batch(
        [image, image], 8, mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0]
    )
    assert tuple(batch.shape) == (2, 3, 8, 8)
    assert torch.isfinite(batch).all()
    center = deep_learning._preprocess(image, 8, resize_mode="center_crop")
    assert tuple(center.shape) == (1, 3, 8, 8)


# ---------------------------------------------------------------------------
# Training / linear-probe runtime with a tiny fake timm module
# ---------------------------------------------------------------------------

def _install_fake_timm(monkeypatch):
    torch = pytest.importorskip("torch")

    class TinyBackbone(torch.nn.Module):
        def __init__(self, num_classes: int = 0):
            super().__init__()
            self.num_classes = num_classes
            self.conv = torch.nn.Conv2d(3, 4, kernel_size=3, padding=1)
            self.pool = torch.nn.AdaptiveAvgPool2d(1)
            self.head = torch.nn.Linear(4, 1) if num_classes == 1 else None

        def forward(self, x):
            features = torch.relu(self.conv(x))
            features = self.pool(features).flatten(1)
            if self.num_classes == 1:
                return self.head(features)
            return features

    fake_timm = types.ModuleType("timm")

    def create_model(model_name, pretrained=False, num_classes=1, **kwargs):
        return TinyBackbone(num_classes=int(num_classes))

    fake_timm.create_model = create_model
    monkeypatch.setitem(sys.modules, "timm", fake_timm)
    return fake_timm


def test_train_classifier_and_load_checkpoint(tmp_path, monkeypatch):
    _install_fake_timm(monkeypatch)
    root = tmp_path / "data"
    train_samples = _make_samples(root, "train", 12, start_seed=0)
    val_samples = _make_samples(root, "validation", 8, start_seed=100)
    checkpoint = tmp_path / "tiny.pt"
    history: list[dict] = []

    report = training.train_binary_classifier(
        train_samples,
        val_samples,
        model_name="tiny",
        output_path=checkpoint,
        epochs=2,
        batch_size=4,
        lr=1e-2,
        input_size=16,
        pretrained=False,
        num_workers=0,
        patience=2,
        seed=3,
        device="cpu",
        augment=False,
        metadata={
            "dataset_hash": "d" * 64,
            "split_hash": "s" * 64,
            "split_counts": {"train": 12, "validation": 8},
            "train_split": "train",
            "val_split": "validation",
            "variant": "normalized",
        },
        progress=history.append,
    )
    assert checkpoint.is_file()
    assert report["model_name"] == "tiny"
    assert report["checkpoint_bytes"] > 0
    assert report["parameter_count"] > 0
    assert report["epochs_run"] >= 1
    assert len(history) == report["epochs_run"]
    assert report["preprocessing"]["input_size"] == 16
    assert report["temperature"] > 0
    assert 0.0 <= report["threshold"] <= 1.0
    assert report["validation"]["overall"]["n"] == 8
    assert report["validation"]["overall"]["auc_roc"] is not None
    assert report["validation"]["slices"]["by_provider"]

    import torch

    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert saved["model_name"] == "tiny"
    assert saved["num_classes"] == 1
    assert saved["input_size"] == 16
    assert saved["preprocessing"]["input_size"] == 16
    assert saved["calibrated"] is True
    assert saved["temperature"] == report["temperature"]
    assert saved["threshold"] == report["threshold"]
    assert saved["dataset_hash"] == "d" * 64
    assert saved["split_hash"] == "s" * 64
    assert saved["split_counts"] == {"train": 12, "validation": 8}
    assert saved["metrics"]["best_val_auc_roc"] is not None
    assert saved["metrics"]["calibrated_validation"]["auc_roc"] is not None

    # The exported checkpoint loads through the inference module.
    deep_learning._load_model.cache_clear()
    result = deep_learning.analyze_deep_learning(
        Image.open(train_samples[0]["path"]),
        model_path=checkpoint,
        device="cpu",
    )
    assert result["enabled"] is True
    assert result["features"]["calibrated"] is True
    assert result["features"]["temperature"] == report["temperature"]
    assert result["features"]["threshold"] == report["threshold"]
    assert result["features"]["model"] == "tiny"
    assert result["features"]["dataset_hash"] == "d" * 64
    deep_learning._load_model.cache_clear()


def test_run_linear_probe_and_latency(tmp_path, monkeypatch):
    _install_fake_timm(monkeypatch)
    root = tmp_path / "data"
    train_samples = _make_samples(root, "train", 10, start_seed=10)
    val_samples = _make_samples(root, "validation", 6, start_seed=50)

    probe = training.run_linear_probe(
        train_samples,
        val_samples,
        model_name="tiny",
        pretrained=False,
        input_size=16,
        batch_size=4,
        num_workers=0,
        device="cpu",
        l2=1e-2,
        max_iter=50,
        seed=1,
        latency_devices=["cpu"],
        latency_batch_sizes=(1, 2),
        latency_warmup=0,
        latency_repeats=1,
    )
    assert probe["status"] == "ok"
    assert probe["model"] == "tiny"
    assert probe["feature_dim"] == 4
    assert probe["model_bytes"] > 0
    assert probe["validation"]["overall"]["n"] == 6
    assert probe["validation"]["overall"]["auc_roc"] is not None
    latency_entries = probe["latency"]["cpu"]
    assert [entry["batch_size"] for entry in latency_entries] == [1, 2]
    for entry in latency_entries:
        assert entry["latency_ms_per_batch"] >= 0
        assert entry["latency_ms_per_image"] >= 0
        assert entry["throughput_img_s"] is not None

    with pytest.raises(ValueError):
        training.train_binary_classifier(
            train_samples[:1], val_samples,
            model_name="tiny", output_path=tmp_path / "bad.pt",
            epochs=1, input_size=16, pretrained=False, num_workers=0,
            device="cpu",
        )
    with pytest.raises(ValueError):
        training.measure_latency(
            __import__("torch").nn.Identity(), 8, "cpu", batch_sizes=(0,)
        )


def test_training_and_benchmark_scripts_validate_inputs(tmp_path, capsys):
    train_script = Path(__file__).resolve().parent.parent / "scripts" / "train_classifier.py"
    benchmark_script = (
        Path(__file__).resolve().parent.parent / "scripts" / "benchmark_detectors.py"
    )
    import subprocess

    result = subprocess.run(
        [sys.executable, str(train_script), "--manifest", str(tmp_path / "missing.jsonl"),
         "--output", str(tmp_path / "x.pt")],
        capture_output=True, text=True, check=False,
    )
    # Either dependency error (if timm is missing) or manifest error; both are 2.
    assert result.returncode == 2
    assert result.stderr.strip()

    report_path = tmp_path / "missing_report.json"
    result = subprocess.run(
        [sys.executable, str(benchmark_script),
         "--manifest", str(tmp_path / "missing.jsonl"),
         "--stage", "finetune", "--report", str(report_path)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 2
    assert "Error:" in result.stderr
