"""Colorize a photo with a trained checkpoint.

    python -m src.infer photo.jpg --out result.png --saturation 1.3
"""
import argparse

import cv2
import numpy as np
import torch

from .config import ModelConfig
from .data import l_to_model_input, rgb_to_l_ab, unit_to_ab
from .model import TransformerColorizer

DEFAULT_CHECKPOINT = "checkpoints/chromaformer.pt"


def load_model(checkpoint_path: str = DEFAULT_CHECKPOINT, device: str = "cpu"):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_cfg: ModelConfig = ckpt["model_cfg"]
    model = TransformerColorizer(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    bin_centers = ckpt.get("bin_centers")  # only present for the color-bin variant
    return model, model_cfg, bin_centers, device


def smooth_ab_edge_aware(ab_small: np.ndarray, L_small: np.ndarray) -> np.ndarray:
    guide = np.stack([ab_small[:, :, 0] / 110.0, ab_small[:, :, 1] / 110.0, L_small / 50.0 - 1.0], axis=-1)
    smoothed = cv2.bilateralFilter(guide.astype(np.float32), d=15, sigmaColor=0.4, sigmaSpace=25)
    smoothed = cv2.bilateralFilter(smoothed, d=15, sigmaColor=0.4, sigmaSpace=25)
    return smoothed[:, :, :2] * 110.0


def boost_saturation(ab: np.ndarray, factor: float) -> np.ndarray:
    return np.clip(ab * factor, -110.0, 110.0)


def colorize_image(image_path, model, model_cfg, bin_centers, device,
                   output_path="result.png", smooth=True, saturation_boost=1.0):
    bgr = cv2.imread(image_path)
    orig_h, orig_w = bgr.shape[:2]
    rgb_float = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    lab_full = cv2.cvtColor(rgb_float, cv2.COLOR_RGB2Lab)
    L_full = lab_full[:, :, 0]                                     # kept at the ORIGINAL size

    resized_bgr = cv2.resize(bgr, (model_cfg.img_size, model_cfg.img_size), interpolation=cv2.INTER_CUBIC)
    resized_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    L_small, _ = rgb_to_l_ab((resized_rgb * 255.0).astype(np.uint8))
    l_input = l_to_model_input(L_small)[None, None, :, :].astype(np.float32)
    l_tensor = torch.from_numpy(l_input).to(device)

    with torch.no_grad():
        output = model(l_tensor)
        ab_unit_small = output[0]
        ab_small = unit_to_ab(ab_unit_small.cpu().numpy())

    if smooth:
        ab_small = smooth_ab_edge_aware(ab_small, L_small)
    if saturation_boost != 1.0:
        ab_small = boost_saturation(ab_small, saturation_boost)

    ab_full = cv2.resize(ab_small, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    lab_out = np.zeros((orig_h, orig_w, 3), dtype=np.float32)
    lab_out[:, :, 0] = L_full           # the ORIGINAL-size brightness, not the shrunk one
    lab_out[:, :, 1:] = ab_full
    rgb_out = np.clip(cv2.cvtColor(lab_out, cv2.COLOR_Lab2RGB), 0, 1)
    bgr_out = cv2.cvtColor((rgb_out * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, bgr_out)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out", default="result.png")
    parser.add_argument("--saturation", type=float, default=1.0)
    parser.add_argument("--no-smooth", action="store_true")
    args = parser.parse_args()
    model, model_cfg, bin_centers, device = load_model(args.checkpoint)
    path = colorize_image(args.image, model, model_cfg, bin_centers, device, output_path=args.out,
                          smooth=not args.no_smooth, saturation_boost=args.saturation)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
