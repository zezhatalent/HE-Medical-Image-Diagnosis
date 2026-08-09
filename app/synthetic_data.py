"""Synthetic chest X-ray-like image generation (Module 1).

No real patient data is used anywhere in the project. Normal images contain
smooth elliptical "lung fields", a heart shadow and thin pseudo-vessel
lines; abnormal images additionally contain bright blurry "ground-glass
opacity" patches and occasionally a small dense nodule, mimicking the visual
signature of pneumonia / consolidation.
"""
from pathlib import Path

import numpy as np
import torch
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

from app.config import ARTIFACTS_DIR, DATASET, FIGURES_DIR, IMG_SIZE


# --------------------------------------------------------------------------
# Per-image generators
# --------------------------------------------------------------------------
def _smooth_ellipse(size: int, cx: float, cy: float, rx: float, ry: float,
                    value: float, sigma: float = 2.0) -> np.ndarray:
    """Gaussian-weighted ellipse mask on an (size, size) grid."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    d = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    return value * np.exp(-d / (2.0 * sigma))


def _random_vessels(size: int, rng: np.random.Generator,
                    n_lines: int = 14) -> np.ndarray:
    """Thin bright pseudo-vessel lines scattered over the image."""
    img = np.zeros((size, size), dtype=np.float32)
    for _ in range(n_lines):
        x0, y0 = rng.uniform(0.1, 0.9, 2) * size
        angle = rng.uniform(-0.6, 0.6)
        length = rng.uniform(0.15, 0.35) * size
        dx, dy = np.cos(angle), np.sin(angle)
        t = np.linspace(0.0, length, 14)
        xs = np.clip((x0 + dx * t).astype(int), 0, size - 1)
        ys = np.clip((y0 + dy * t).astype(int), 0, size - 1)
        img[ys, xs] += rng.uniform(0.08, 0.18)
    return img


def make_normal(size: int = IMG_SIZE, rng: np.random.Generator = None) -> np.ndarray:
    """Synthetic 'normal' chest X-ray-like image, values in [0, 1]."""
    rng = rng or np.random.default_rng()
    size = int(size)
    img = np.zeros((size, size), dtype=np.float32)
    # tissue background with mild noise
    img += rng.normal(0.04, 0.02, (size, size)).astype(np.float32)
    # two lung fields
    img += _smooth_ellipse(size, size * 0.38, size * 0.50,
                           size * 0.16, size * 0.30, 0.55).astype(np.float32)
    img += _smooth_ellipse(size, size * 0.62, size * 0.50,
                           size * 0.16, size * 0.30, 0.55).astype(np.float32)
    # heart shadow (bottom centre-left)
    img += _smooth_ellipse(size, size * 0.42, size * 0.72,
                           size * 0.13, size * 0.16, 0.30).astype(np.float32)
    img += _random_vessels(size, rng)
    return np.clip(img, 0.0, 1.0)


def make_abnormal(size: int = IMG_SIZE, rng: np.random.Generator = None) -> np.ndarray:
    """Synthetic 'abnormal' image: normal anatomy plus opacity / nodule."""
    rng = rng or np.random.default_rng()
    img = make_normal(size=size, rng=rng)
    # ground-glass opacity: a blurry bright patch inside a lung field
    cx = rng.uniform(0.32, 0.68) * size
    cy = rng.uniform(0.30, 0.70) * size
    rx = rng.uniform(0.05, 0.12) * size
    ry = rng.uniform(0.05, 0.12) * size
    img += _smooth_ellipse(size, cx, cy, rx, ry,
                           rng.uniform(0.40, 0.70), sigma=1.0).astype(np.float32)
    # sometimes a small dense nodule
    if rng.random() < 0.5:
        nx = rng.uniform(0.35, 0.65) * size
        ny = rng.uniform(0.40, 0.60) * size
        img += _smooth_ellipse(size, nx, ny, 2.2, 2.2, 0.95, sigma=0.4).astype(np.float32)
    return np.clip(img, 0.0, 1.0)


# --------------------------------------------------------------------------
# Dataset helpers
# --------------------------------------------------------------------------
def generate_dataset(n_train: int, n_test: int, size: int = IMG_SIZE,
                     seed: int = 42):
    """Generate balanced normal/abnormal datasets.

    Returns (X_train, y_train, X_test, y_test) with X shape (N, 1, 64, 64),
    float32 in [0, 1], and y int64 in {0, 1}.
    """
    rng = np.random.default_rng(seed)

    def make(n: int):
        images, labels = [], []
        for _ in range(n):
            abnormal = bool(rng.integers(0, 2))
            images.append(make_abnormal(size, rng) if abnormal else make_normal(size, rng))
            labels.append(1 if abnormal else 0)
        return (np.stack(images)[:, None, :, :].astype(np.float32),
                np.asarray(labels, dtype=np.int64))

    X_train, y_train = make(n_train)
    X_test, y_test = make(n_test)
    return X_train, y_train, X_test, y_test


def get_data(cache_path: Path = ARTIFACTS_DIR / "synthetic_data.npz",
             force: bool = False, n_train: int = None, n_test: int = None,
             size: int = IMG_SIZE, seed: int = DATASET["seed"]):
    """Generate (or load from cache) the synthetic dataset.

    Caching makes the server, training, and benchmarking all reuse the same
    images so numbers stay comparable. The cache filename encodes the dataset
    size and seed so different requests never silently reuse a mismatched set.
    """
    n_train = n_train or DATASET["n_train"]
    n_test = n_test or DATASET["n_test"]
    cache_path = Path(cache_path)
    cache_path = cache_path.with_name(
        f"{cache_path.stem}_{n_train}_{n_test}_s{seed}.npz")
    if cache_path.exists() and not force:
        with np.load(cache_path) as d:
            return (d["X_train"], d["y_train"], d["X_test"], d["y_test"])
    X_train, y_train, X_test, y_test = generate_dataset(n_train, n_test, size, seed)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, X_train=X_train, y_train=y_train,
                        X_test=X_test, y_test=y_test)
    return X_train, y_train, X_test, y_test


def get_loaders(batch_size: int = 64, shuffle_train: bool = True, **kwargs):
    """Return (train_loader, test_loader) over the synthetic dataset."""
    X_train, y_train, X_test, y_test = get_data(**kwargs)
    tr = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    te = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))
    return (DataLoader(tr, batch_size=batch_size, shuffle=shuffle_train),
            DataLoader(te, batch_size=batch_size, shuffle=False))


# --------------------------------------------------------------------------
# Visualisation
# --------------------------------------------------------------------------
def save_sample_figure(path: Path = FIGURES_DIR / "synthetic_samples.png",
                       size: int = IMG_SIZE, seed: int = 0) -> Path:
    """Save a montage of synthetic normal / abnormal images."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2, 6, figsize=(13.5, 4.6))
    for col in range(6):
        axes[0, col].imshow(make_normal(size, rng), cmap="gray")
        axes[1, col].imshow(make_abnormal(size, rng), cmap="gray")
        axes[0, col].set_title("Normal", fontsize=9)
        axes[1, col].set_title("Abnormal", fontsize=9)
        for ax in (axes[0, col], axes[1, col]):
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Synthetic chest X-ray-like images (64x64, no real patient data)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
