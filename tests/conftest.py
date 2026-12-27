from __future__ import annotations

import numpy as np
import pytest
from PIL import Image


def make_photo_like_array(size: int = 256, seed: int = 0) -> np.ndarray:
    """Smooth gradients + sinusoidal texture + mild noise (not UI-like)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    base = (
        80
        + 60 * np.sin(x / 23.0) * np.cos(y / 31.0)
        + 30 * (x / size)
        + 20 * np.sin((x + y) / 17.0)
    )
    noise = rng.normal(0, 4.0, (size, size)).astype(np.float32)
    gray = np.clip(base + noise, 0, 255).astype(np.uint8)
    rgb = np.stack([
        gray,
        np.clip(gray.astype(np.float32) * 0.95 + 5, 0, 255).astype(np.uint8),
        np.clip(gray.astype(np.float32) * 0.85 + 12, 0, 255).astype(np.uint8),
    ], axis=-1)
    return rgb


@pytest.fixture
def photo_image() -> Image.Image:
    return Image.fromarray(make_photo_like_array(256), mode="RGB")


@pytest.fixture
def photo_jpeg(tmp_path) -> str:
    path = tmp_path / "photo.jpg"
    Image.fromarray(make_photo_like_array(256), mode="RGB").save(
        path, format="JPEG", quality=90
    )
    return str(path)


@pytest.fixture
def photo_png(tmp_path) -> str:
    path = tmp_path / "photo.png"
    Image.fromarray(make_photo_like_array(256), mode="RGB").save(path, format="PNG")
    return str(path)
