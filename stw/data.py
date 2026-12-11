"""Dataset and channel statistics."""
from __future__ import annotations

import os

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from . import lighting


def read_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class STWDataset(Dataset):
    """Full-image MST classification. Labels are returned 0-indexed (MST 1..10 -> 0..9).

    `path_column` holds image paths relative to `image_root` (adjust to match the Drive download).
    """

    def __init__(self, df: pd.DataFrame, image_root: str, transform=None, path_column: str = "paths",
                 label_column: str = "class", two_views: bool = False, light_strength: float = 1.0,
                 pre_transform=None):
        self.paths = [os.path.join(image_root, p) for p in df[path_column].tolist()]
        self.labels = (df[label_column].astype(int).to_numpy() - 1).astype(np.int64)
        self.tokens = df["new_tokens"].tolist() if "new_tokens" in df.columns else [None] * len(df)
        self.transform = transform
        self.two_views = two_views            # training with the lighting-consistency loss: also return a re-lit view
        self.light_strength = light_strength
        self.pre_transform = pre_transform    # applied to the raw uint8 RGB image (e.g. a fixed lighting preset)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        img = read_rgb(self.paths[i])
        if self.pre_transform is not None:
            img = self.pre_transform(img)
        if self.two_views:
            a = self.transform(image=img)["image"]
            b = self.transform(image=lighting.random_lighting(img, self.light_strength))["image"]
            return a, b, int(self.labels[i]), i
        if self.transform is not None:
            img = self.transform(image=img)["image"]
        return img, int(self.labels[i]), i


def compute_channel_stats(df: pd.DataFrame, image_root: str, path_column: str = "paths",
                          max_images: int = 5000, seed: int = 0) -> tuple[list[float], list[float]]:
    """Per-channel mean/std (RGB, 0..1) of the TRAINING images ('STW channel statistics')."""
    rng = np.random.default_rng(seed)
    paths = df[path_column].tolist()
    if len(paths) > max_images:
        paths = list(rng.choice(paths, size=max_images, replace=False))
    s = np.zeros(3); s2 = np.zeros(3); n = 0
    for p in paths:
        x = read_rgb(os.path.join(image_root, p)).astype(np.float64) / 255.0
        s += x.sum(axis=(0, 1)); s2 += (x ** 2).sum(axis=(0, 1)); n += x.shape[0] * x.shape[1]
    mean = s / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-12))
    return mean.tolist(), std.tolist()


def make_loader(ds: Dataset, batch_size: int, shuffle: bool, num_workers: int, sampler=None):
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=(shuffle and sampler is None),
                                       sampler=sampler, num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                                       drop_last=False, persistent_workers=num_workers > 0)
