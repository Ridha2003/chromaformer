import math

import torch
import torch.nn as nn

from .config import ModelConfig


class PatchEmbed(nn.Module):
    def __init__(self, patch_size: int, embed_dim: int, in_channels: int = 1):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) -> (B, D, H/P, W/P) -> (B, N, D)
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


def sinusoidal_position_embedding(num_patches: int, embed_dim: int) -> torch.Tensor:
    position = torch.arange(num_patches).unsqueeze(1).float()
    div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim))
    pe = torch.zeros(num_patches, embed_dim)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.unsqueeze(0)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor, causal: bool = False) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                      # (B, heads, N, head_dim)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if causal:
            causal_mask = torch.triu(torch.ones(N, N, device=x.device, dtype=torch.bool), diagonal=1)
            attn = attn.masked_fill(causal_mask, float("-inf"))
        attn = attn.softmax(dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).reshape(B, N, D)
        return self.proj(out)


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.kv_proj = nn.Linear(embed_dim, embed_dim * 2)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, q_in: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        B, Nq, D = q_in.shape
        Nm = memory.shape[1]
        q = self.q_proj(q_in).reshape(B, Nq, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(memory).reshape(B, Nm, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = attn @ v
        return self.proj(out.transpose(1, 2).reshape(B, Nq, D))


class MLP(nn.Module):
    def __init__(self, embed_dim: int, mlp_ratio: int):
        super().__init__()
        hidden = embed_dim * mlp_ratio
        self.fc1 = nn.Linear(embed_dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class EncoderBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_ratio)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class DecoderBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.self_attn = MultiHeadSelfAttention(embed_dim, num_heads)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.cross_attn = MultiHeadCrossAttention(embed_dim, num_heads)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_ratio)

    def forward(self, q, memory):
        q = q + self.self_attn(self.norm1(q))            # squares compare notes with each other
        q = q + self.cross_attn(self.norm2(q), memory)    # then check the encoder's findings
        q = q + self.mlp(self.norm3(q))
        return q


class ColorizationHead(nn.Module):
    def __init__(self, embed_dim: int, patch_size: int, k_bins: int):
        super().__init__()
        self.patch_size = patch_size
        self.k_bins = k_bins
        self.proj = nn.Linear(embed_dim, patch_size * patch_size * k_bins)

    def forward(self, tokens: torch.Tensor, grid_size: int) -> torch.Tensor:
        B, N, _ = tokens.shape
        P, K = self.patch_size, self.k_bins
        x = self.proj(tokens)                                    # (B, N, P*P*K)
        x = x.view(B, grid_size, grid_size, P, P, K)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()              # (B, gh, P, gw, P, K)
        x = x.view(B, grid_size * P, grid_size * P, K)            # (B, H, W, K)
        return x


class TransformerColorizer(nn.Module):
    """Encoder-decoder Transformer: L channel in, per-pixel ab (or color-bin logits) out.

    The decoder is DETR-style: a fixed set of learned queries, one per patch, decoded in parallel.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        N, D = cfg.num_patches, cfg.embed_dim

        self.patch_embed = PatchEmbed(cfg.patch_size, D, in_channels=1)
        # Position tags start from the sinusoidal formula and are fine-tuned during training.
        self.pos_embed_enc = nn.Parameter(sinusoidal_position_embedding(N, D))
        self.pos_embed_dec = nn.Parameter(sinusoidal_position_embedding(N, D))

        self.encoder = nn.ModuleList(
            [EncoderBlock(D, cfg.num_heads, cfg.mlp_ratio) for _ in range(cfg.enc_depth)])
        self.encoder_norm = nn.LayerNorm(D)

        self.decoder_queries = nn.Parameter(torch.zeros(1, N, D))
        nn.init.trunc_normal_(self.decoder_queries, std=0.02)
        self.decoder = nn.ModuleList(
            [DecoderBlock(D, cfg.num_heads, cfg.mlp_ratio) for _ in range(cfg.dec_depth)])
        self.decoder_norm = nn.LayerNorm(D)

        self.head = ColorizationHead(D, cfg.patch_size, cfg.out_channels)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, l_channel, hint_ab=None, hint_mask=None):
        model_input = l_channel  # the black-and-white photo, hints are an optional extra not used here
        x = self.patch_embed(model_input) + self.pos_embed_enc
        for blk in self.encoder:
            x = blk(x)
        memory = self.encoder_norm(x)

        B = l_channel.shape[0]
        q = self.decoder_queries.expand(B, -1, -1) + self.pos_embed_dec
        for blk in self.decoder:
            q = blk(q, memory)
        q = self.decoder_norm(q)
        out = self.head(q, self.cfg.grid_size)
        return out


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
