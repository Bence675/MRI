from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    return kl.mean()


def reconstruction_loss(prediction: torch.Tensor, target: torch.Tensor, mode: str = "l1") -> torch.Tensor:
    if mode == "l1":
        return F.l1_loss(prediction, target)
    if mode == "l2":
        return F.mse_loss(prediction, target)
    raise ValueError(f"Unsupported reconstruction loss: {mode}")


def ssim3d_loss(prediction: torch.Tensor, target: torch.Tensor, window_size: int = 3) -> torch.Tensor:
    padding = window_size // 2
    c1 = 0.01**2
    c2 = 0.03**2

    mu_x = F.avg_pool3d(prediction, kernel_size=window_size, stride=1, padding=padding)
    mu_y = F.avg_pool3d(target, kernel_size=window_size, stride=1, padding=padding)
    sigma_x = F.avg_pool3d(prediction * prediction, kernel_size=window_size, stride=1, padding=padding) - mu_x.pow(2)
    sigma_y = F.avg_pool3d(target * target, kernel_size=window_size, stride=1, padding=padding) - mu_y.pow(2)
    sigma_xy = F.avg_pool3d(prediction * target, kernel_size=window_size, stride=1, padding=padding) - mu_x * mu_y

    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x.pow(2) + mu_y.pow(2) + c1) * (sigma_x + sigma_y + c2)
    ssim = numerator / denominator.clamp_min(1e-8)
    return 1.0 - ssim.mean()


@dataclass(slots=True)
class AutoencoderLoss:
    reconstruction_mode: str = "l1"
    kl_weight: float = 1e-4
    ssim_weight: float = 0.0

    def __call__(
        self,
        reconstruction: torch.Tensor,
        target: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        rec = reconstruction_loss(reconstruction, target, mode=self.reconstruction_mode)
        kl = kl_divergence(mu, logvar)
        ssim = ssim3d_loss(reconstruction, target) if self.ssim_weight > 0 else torch.zeros_like(rec)
        total = rec + self.kl_weight * kl + self.ssim_weight * ssim
        metrics = {
            "loss": float(total.detach()),
            "reconstruction": float(rec.detach()),
            "kl": float(kl.detach()),
            "ssim": float(ssim.detach()),
        }
        return total, metrics