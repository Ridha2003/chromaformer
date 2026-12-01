import glob
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .config import ModelConfig

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def rgb_to_l_ab(rgb_uint8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """rgb_uint8: (H, W, 3) uint8 in [0, 255]. Returns (L, ab) as float32,
    L in [0, 100], ab roughly in [-110, 110] (standard CIE Lab ranges)."""
    rgb_float = rgb_uint8.astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb_float, cv2.COLOR_RGB2Lab)
    L = lab[:, :, 0]
    ab = lab[:, :, 1:]
    return L, ab


def l_to_model_input(L: np.ndarray) -> np.ndarray:
    """Rescales L (which ranges from 0 to 100) down to roughly -1 to 1."""
    return (L - 50.0) / 50.0


def ab_to_unit(ab: np.ndarray) -> np.ndarray:
    """Rescales ab (which ranges roughly from -110 to 110) down to roughly -1 to 1."""
    return ab / 110.0


def unit_to_ab(ab_unit: np.ndarray) -> np.ndarray:
    return ab_unit * 110.0


def load_rgb(path: str, img_size: int) -> np.ndarray:
    bgr = cv2.imread(path)
    bgr = cv2.resize(bgr, (img_size, img_size), interpolation=cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb


def list_images(data_dir: str) -> list[str]:
    paths = []
    for ext in IMAGE_EXTENSIONS:
        paths += glob.glob(os.path.join(data_dir, "**", f"*{ext}"), recursive=True)
    return sorted(paths)


def encode_ab_to_soft_labels(ab: np.ndarray, bin_centers: np.ndarray, sigma: float = 5.0,
                             k_nearest: int = 5) -> np.ndarray:
    """Soft targets for the color-bin classification variant: each pixel's ab value is spread
    over its k nearest bin centers with a Gaussian kernel. ab: (H, W, 2), returns (H, W, K)."""
    H, W, _ = ab.shape
    flat = ab.reshape(-1, 2)
    d2 = ((flat[:, None, :] - bin_centers[None, :, :]) ** 2).sum(-1)
    nearest = np.argpartition(d2, k_nearest, axis=1)[:, :k_nearest]
    weights = np.exp(-np.take_along_axis(d2, nearest, axis=1) / (2 * sigma ** 2))
    weights /= weights.sum(axis=1, keepdims=True)
    soft = np.zeros((flat.shape[0], len(bin_centers)), dtype=np.float32)
    np.put_along_axis(soft, nearest, weights.astype(np.float32), axis=1)
    return soft.reshape(H, W, -1)


class ColorizationDataset(Dataset):
    """Self-supervised: every color photo gives its own input (L) and label (ab)."""

    def __init__(self, image_paths: list[str], cfg: ModelConfig, hflip_prob: float = 0.0):
        self.image_paths = image_paths
        self.cfg = cfg
        self.hflip_prob = hflip_prob

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        rgb = load_rgb(self.image_paths[idx], self.cfg.img_size)
        if random.random() < self.hflip_prob:
            rgb = np.ascontiguousarray(rgb[:, ::-1])
        L, ab = rgb_to_l_ab(rgb)
        l_input = l_to_model_input(L)[None, :, :].astype(np.float32)   # <- INPUT
        ab_unit = ab_to_unit(ab).astype(np.float32)                    # <- LABEL
        return {
            "L": torch.from_numpy(l_input),
            "ab": torch.from_numpy(ab_unit),
        }
