"""Train the colorizer.

    python -m src.train --data data/sample_subset --epochs 100
"""
import argparse
import os
import random
from dataclasses import asdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import ModelConfig, TrainConfig
from .data import ColorizationDataset, list_images
from .losses import regression_loss
from .model import TransformerColorizer, count_parameters


def main() -> None:
    train_cfg = TrainConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=train_cfg.data_dir)
    parser.add_argument("--epochs", type=int, default=train_cfg.epochs)
    parser.add_argument("--batch-size", type=int, default=train_cfg.batch_size)
    parser.add_argument("--lr", type=float, default=train_cfg.lr)
    parser.add_argument("--out", default=train_cfg.checkpoint_path)
    args = parser.parse_args()
    train_cfg.data_dir, train_cfg.epochs = args.data, args.epochs
    train_cfg.batch_size, train_cfg.lr, train_cfg.checkpoint_path = args.batch_size, args.lr, args.out

    random.seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    torch.manual_seed(train_cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model_cfg = ModelConfig.smoke_test()
    model = TransformerColorizer(model_cfg).to(device)
    print(f"Number of adjustable settings: {count_parameters(model):,}")

    paths = list_images(train_cfg.data_dir)
    if not paths:
        raise SystemExit(f"no images found in {train_cfg.data_dir}")
    random.shuffle(paths)
    n_val = max(1, int(len(paths) * train_cfg.val_fraction))
    train_set = ColorizationDataset(paths[n_val:], model_cfg, hflip_prob=train_cfg.hflip_prob)
    val_set = ColorizationDataset(paths[:n_val], model_cfg)
    train_loader = DataLoader(train_set, batch_size=train_cfg.batch_size, shuffle=True,
                              num_workers=train_cfg.num_workers)
    val_loader = DataLoader(val_set, batch_size=train_cfg.batch_size, num_workers=train_cfg.num_workers)
    print(f"{len(train_set)} training images, {len(val_set)} validation images, device {device}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)

    def compute_loss(batch):
        L = batch["L"].to(device)
        pred = model(L)
        target_ab = batch["ab"].to(device)
        loss = regression_loss(pred, target_ab, delta=train_cfg.huber_delta)
        return loss

    best_val = float("inf")
    for epoch in range(train_cfg.epochs):
        model.train()
        train_loss = 0.0
        for step, batch in enumerate(train_loader):
            loss = compute_loss(batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                val_loss += compute_loss(batch).item()
        val_loss /= len(val_loader)
        print(f"Round {epoch + 1:3d}:  train loss = {train_loss:.4f}   val loss = {val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            os.makedirs(os.path.dirname(train_cfg.checkpoint_path) or ".", exist_ok=True)
            torch.save({
                "model_cfg": model_cfg,
                "train_cfg": asdict(train_cfg),
                "model_state_dict": model.state_dict(),
                "epoch": epoch + 1,
                "val_loss": val_loss,
            }, train_cfg.checkpoint_path)

    print(f"best val loss {best_val:.4f}, saved to {train_cfg.checkpoint_path}")


if __name__ == "__main__":
    main()
