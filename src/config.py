from dataclasses import dataclass


@dataclass
class ModelConfig:
    img_size: int = 128
    patch_size: int = 16
    embed_dim: int = 192
    mlp_ratio: int = 4
    enc_depth: int = 6
    dec_depth: int = 4
    num_heads: int = 3
    k_bins: int = 64
    # "regression": the head predicts ab directly (2 channels per pixel), the version used by the app.
    # "classification": the head predicts a distribution over k_bins color bins (first attempt).
    mode: str = "regression"

    @property
    def grid_size(self) -> int:
        return self.img_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.grid_size ** 2

    @property
    def out_channels(self) -> int:
        return 2 if self.mode == "regression" else self.k_bins

    @staticmethod
    def smoke_test() -> "ModelConfig":
        return ModelConfig(img_size=128, patch_size=16, embed_dim=192, mlp_ratio=4,
                           enc_depth=6, dec_depth=4, num_heads=3, k_bins=64)

    @staticmethod
    def full_scale() -> "ModelConfig":
        return ModelConfig(img_size=224, patch_size=16, embed_dim=384, mlp_ratio=4,
                           enc_depth=12, dec_depth=6, num_heads=6, k_bins=313)


@dataclass
class TrainConfig:
    data_dir: str = "data/sample_subset"
    epochs: int = 100
    batch_size: int = 16
    lr: float = 1e-4
    weight_decay: float = 0.05
    val_fraction: float = 0.1
    huber_delta: float = 0.1
    hflip_prob: float = 0.5
    num_workers: int = 0
    seed: int = 0
    checkpoint_path: str = "checkpoints/chromaformer.pt"
