import torch
import torch.nn.functional as F


def classification_loss(logits, soft_targets, class_weights):
    """Color-bin variant: weighted cross-entropy against soft bin targets (rare bins weigh more)."""
    log_probs = F.log_softmax(logits, dim=-1)
    per_pixel_weight = (soft_targets * class_weights).sum(dim=-1)
    ce = -(soft_targets * log_probs).sum(dim=-1)
    return (ce * per_pixel_weight).mean()


def regression_loss(pred_ab: torch.Tensor, target_ab: torch.Tensor, delta: float = 0.1) -> torch.Tensor:
    """Huber loss on ab. delta = 0.1 instead of 1.0 stops the model hedging toward grey-brown."""
    return F.huber_loss(pred_ab, target_ab, delta=delta)


def confidence_loss(pred_confidence, pred_ab, target_ab, tau: float = 0.15):
    """Only for the hint-conditioned experimental variant, not the main colorizer."""
    with torch.no_grad():
        err = (pred_ab.detach() - target_ab).abs().mean(dim=-1)
        target_confidence = torch.exp(-err / tau)
    return F.binary_cross_entropy(pred_confidence.clamp(1e-6, 1 - 1e-6), target_confidence)
