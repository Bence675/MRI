from __future__ import annotations

from pathlib import Path

import torch

from .data import VolumeTransformConfig, load_volume_tensor
from .diffusion import GaussianDiffusion
from .models import LatentAutoencoder3D, LatentDiffusionUNet3D
from .trainers import load_checkpoint


class LatentDiffusionInferencePipeline:
    def __init__(
        self,
        autoencoder: LatentAutoencoder3D,
        diffusion_model: LatentDiffusionUNet3D,
        diffusion: GaussianDiffusion,
        device: torch.device | None = None,
    ) -> None:
        self.autoencoder = autoencoder
        self.diffusion_model = diffusion_model
        self.diffusion = diffusion
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.autoencoder.to(self.device).eval()
        self.diffusion_model.to(self.device).eval()
        self.diffusion.to(self.device)

    @classmethod
    def from_checkpoints(
        cls,
        autoencoder_checkpoint: str | Path,
        diffusion_checkpoint: str | Path,
        latent_channels: int = 8,
        device: torch.device | None = None,
    ) -> "LatentDiffusionInferencePipeline":
        autoencoder = LatentAutoencoder3D(latent_channels=latent_channels)
        diffusion_model = LatentDiffusionUNet3D(latent_channels=latent_channels)
        load_checkpoint(autoencoder, autoencoder_checkpoint, device=device)
        load_checkpoint(diffusion_model, diffusion_checkpoint, device=device)
        diffusion = GaussianDiffusion()
        return cls(autoencoder=autoencoder, diffusion_model=diffusion_model, diffusion=diffusion, device=device)

    @torch.no_grad()
    def reconstruct(
        self,
        input_path: str | Path,
        target_shape: tuple[int, int, int] | None = None,
        start_timestep: int = 200,
    ) -> dict[str, torch.Tensor]:
        image = load_volume_tensor(input_path, VolumeTransformConfig(target_shape=target_shape)).unsqueeze(0).to(self.device)
        mu, logvar = self.autoencoder.encode(image)
        latent = self.autoencoder.reparameterize(mu, logvar)
        denoised_latent = self.diffusion.denoise_from_latent(self.diffusion_model, latent, start_timestep=start_timestep)
        reconstruction = self.autoencoder.decode(denoised_latent, output_shape=image.shape[2:])
        difference = (image - reconstruction).abs()
        return {
            "input": image.squeeze(0).cpu(),
            "reconstruction": reconstruction.squeeze(0).cpu(),
            "difference": difference.squeeze(0).cpu(),
            "latent": latent.squeeze(0).cpu(),
            "denoised_latent": denoised_latent.squeeze(0).cpu(),
        }

    @staticmethod
    def save_outputs(outputs: dict[str, torch.Tensor], output_dir: str | Path, stem: str) -> dict[str, Path]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        saved = {}
        for key, tensor in outputs.items():
            path = output_dir / f"{stem}_{key}.pt"
            torch.save(tensor, path)
            saved[key] = path
        return saved