from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from .diffusion import GaussianDiffusion
from .losses import AutoencoderLoss


@dataclass(slots=True)
class AutoencoderTrainingConfig:
    batch_size: int = 2
    epochs: int = 50
    learning_rate: float = 1e-4
    num_workers: int = 0
    weight_decay: float = 1e-5
    gradient_clip_norm: float | None = 1.0
    mixed_precision: bool = True


@dataclass(slots=True)
class DiffusionTrainingConfig:
    batch_size: int = 2
    epochs: int = 100
    learning_rate: float = 1e-4
    num_workers: int = 0
    weight_decay: float = 1e-5
    gradient_clip_norm: float | None = 1.0
    mixed_precision: bool = True


class AutoencoderTrainer:
    def __init__(
        self,
        model: nn.Module,
        loss_fn: AutoencoderLoss,
        config: AutoencoderTrainingConfig | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.loss_fn = loss_fn
        self.config = config or AutoencoderTrainingConfig()
        self.device = _require_cuda_device(device)
        self.model.to(self.device)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.config.mixed_precision)
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

    def fit(
        self,
        train_dataset,
        val_dataset=None,
        checkpoint_dir: str | Path = "checkpoints/autoencoder",
    ) -> list[dict[str, float]]:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        train_loader = self._build_loader(train_dataset, shuffle=True)
        val_loader = self._build_loader(val_dataset, shuffle=False) if val_dataset is not None else None

        history = []
        best_val = float("inf")
        for epoch in range(1, self.config.epochs + 1):
            train_metrics = self._run_autoencoder_epoch(train_loader, training=True, epoch=epoch)
            summary = {f"train_{key}": value for key, value in train_metrics.items()}

            if val_loader is not None:
                val_metrics = self._run_autoencoder_epoch(val_loader, training=False, epoch=epoch)
                summary.update({f"val_{key}": value for key, value in val_metrics.items()})
                monitored = val_metrics["loss"]
            else:
                monitored = train_metrics["loss"]

            history.append(summary)
            self._save_checkpoint(checkpoint_dir / "last_autoencoder.pt", epoch)
            if monitored < best_val:
                best_val = monitored
                self._save_checkpoint(checkpoint_dir / "best_autoencoder.pt", epoch)
        return history

    def fit_streaming(
        self,
        train_dataset_factory,
        val_dataset_factory=None,
        checkpoint_dir: str | Path = "checkpoints/autoencoder",
    ) -> list[dict[str, float]]:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        history = []
        best_val = float("inf")

        for epoch in range(1, self.config.epochs + 1):
            train_metrics = self._run_streaming_autoencoder_epoch(train_dataset_factory, training=True, epoch=epoch)
            summary = {f"train_{key}": value for key, value in train_metrics.items()}

            if val_dataset_factory is not None:
                val_metrics = self._run_streaming_autoencoder_epoch(val_dataset_factory, training=False, epoch=epoch)
                summary.update({f"val_{key}": value for key, value in val_metrics.items()})
                monitored = val_metrics["loss"]
            else:
                monitored = train_metrics["loss"]

            history.append(summary)
            self._save_checkpoint(checkpoint_dir / "last_autoencoder.pt", epoch)
            if monitored < best_val:
                best_val = monitored
                self._save_checkpoint(checkpoint_dir / "best_autoencoder.pt", epoch)
        return history

    def freeze(self) -> None:
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def _run_autoencoder_epoch(self, loader: DataLoader, training: bool, epoch: int) -> dict[str, float]:
        phase = "train" if training else "val"
        self.model.train(training)
        totals = {"loss": 0.0, "reconstruction": 0.0, "kl": 0.0, "ssim": 0.0}
        progress = tqdm(loader, desc=f"autoencoder:{phase}:epoch={epoch}", leave=False)

        for batch in progress:
            images = batch["image"].to(self.device)
            with torch.set_grad_enabled(training):
                with self._autocast_context():
                    reconstruction, mu, logvar, _ = self.model(images)
                    loss, metrics = self.loss_fn(reconstruction, images, mu, logvar)
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                    self.scaler.scale(loss).backward()
                    self._maybe_clip_gradients(self.model.parameters())
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

            for key in totals:
                totals[key] += metrics[key]
            progress.set_postfix(loss=f"{metrics['loss']:.4f}")

        return {key: value / max(len(loader), 1) for key, value in totals.items()}

    def _run_streaming_autoencoder_epoch(self, dataset_factory, training: bool, epoch: int) -> dict[str, float]:
        phase = "train" if training else "val"
        totals = {"loss": 0.0, "reconstruction": 0.0, "kl": 0.0, "ssim": 0.0}
        total_loaders = 0
        streaming_progress = tqdm(
            desc=f"autoencoder:{phase}:stream:epoch={epoch}",
            unit="dataset",
            leave=False,
        )

        try:
            dataset_iterable = dataset_factory() if callable(dataset_factory) else dataset_factory
            for dataset in dataset_iterable:
                loader = self._build_loader(dataset, shuffle=training)
                metrics = self._run_autoencoder_epoch(loader, training=training, epoch=epoch)
                for key in totals:
                    totals[key] += metrics[key]
                total_loaders += 1
                streaming_progress.update(1)
                streaming_progress.set_postfix(loss=f"{metrics['loss']:.4f}")
        finally:
            streaming_progress.close()

        return {key: value / max(total_loaders, 1) for key, value in totals.items()}

    def _build_loader(self, dataset, shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=shuffle,
            num_workers=self.config.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    def _save_checkpoint(self, path: Path, epoch: int) -> None:
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "training_config": asdict(self.config),
            },
            path,
        )

    def _maybe_clip_gradients(self, parameters) -> None:
        if self.config.gradient_clip_norm is not None:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, self.config.gradient_clip_norm)

    def _autocast_context(self):
        if self.config.mixed_precision:
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()


class DiffusionTrainer:
    def __init__(
        self,
        autoencoder: nn.Module,
        diffusion_model: nn.Module,
        diffusion: GaussianDiffusion,
        config: DiffusionTrainingConfig | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.autoencoder = autoencoder
        self.diffusion_model = diffusion_model
        self.diffusion = diffusion
        self.config = config or DiffusionTrainingConfig()
        self.device = _require_cuda_device(device)

        self.autoencoder.to(self.device)
        self.autoencoder.eval()
        for parameter in self.autoencoder.parameters():
            parameter.requires_grad_(False)

        self.diffusion_model.to(self.device)
        self.diffusion.to(self.device)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.config.mixed_precision)
        self.optimizer = AdamW(
            self.diffusion_model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

    def fit(self, train_dataset, val_dataset=None, checkpoint_dir: str | Path = "checkpoints/diffusion") -> list[dict[str, float]]:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        train_loader = self._build_loader(train_dataset, shuffle=True)
        val_loader = self._build_loader(val_dataset, shuffle=False) if val_dataset is not None else None

        history = []
        best_val = float("inf")
        for epoch in range(1, self.config.epochs + 1):
            train_metrics = self._run_diffusion_epoch(train_loader, training=True, epoch=epoch)
            summary = {f"train_{key}": value for key, value in train_metrics.items()}

            if val_loader is not None:
                val_metrics = self._run_diffusion_epoch(val_loader, training=False, epoch=epoch)
                summary.update({f"val_{key}": value for key, value in val_metrics.items()})
                monitored = val_metrics["loss"]
            else:
                monitored = train_metrics["loss"]

            history.append(summary)
            self._save_checkpoint(checkpoint_dir / "last_diffusion.pt", epoch)
            if monitored < best_val:
                best_val = monitored
                self._save_checkpoint(checkpoint_dir / "best_diffusion.pt", epoch)
        return history

    def fit_streaming(self, train_dataset_factory, val_dataset_factory=None, checkpoint_dir: str | Path = "checkpoints/diffusion") -> list[dict[str, float]]:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        history = []
        best_val = float("inf")

        for epoch in range(1, self.config.epochs + 1):
            train_metrics = self._run_streaming_diffusion_epoch(train_dataset_factory, training=True, epoch=epoch)
            summary = {f"train_{key}": value for key, value in train_metrics.items()}

            if val_dataset_factory is not None:
                val_metrics = self._run_streaming_diffusion_epoch(val_dataset_factory, training=False, epoch=epoch)
                summary.update({f"val_{key}": value for key, value in val_metrics.items()})
                monitored = val_metrics["loss"]
            else:
                monitored = train_metrics["loss"]

            history.append(summary)
            self._save_checkpoint(checkpoint_dir / "last_diffusion.pt", epoch)
            if monitored < best_val:
                best_val = monitored
                self._save_checkpoint(checkpoint_dir / "best_diffusion.pt", epoch)
        return history

    def _run_diffusion_epoch(self, loader: DataLoader, training: bool, epoch: int) -> dict[str, float]:
        phase = "train" if training else "val"
        self.diffusion_model.train(training)
        total_loss = 0.0
        progress = tqdm(loader, desc=f"diffusion:{phase}:epoch={epoch}", leave=False)

        for batch in progress:
            images = batch["image"].to(self.device)
            with torch.no_grad():
                with self._autocast_context():
                    mu, logvar = self.autoencoder.encode(images)
                    latent = self.autoencoder.reparameterize(mu, logvar)

            timesteps = self.diffusion.sample_timesteps(images.shape[0], device=self.device)
            noisy_latent, noise = self.diffusion.q_sample(latent, timesteps)

            with torch.set_grad_enabled(training):
                with self._autocast_context():
                    predicted_noise = self.diffusion_model(noisy_latent, timesteps)
                    loss = F.mse_loss(predicted_noise, noise)
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                    self.scaler.scale(loss).backward()
                    self._maybe_clip_gradients(self.diffusion_model.parameters())
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

            total_loss += float(loss.detach())
            progress.set_postfix(loss=f"{float(loss.detach()):.4f}")

        return {"loss": total_loss / max(len(loader), 1)}

    def _run_streaming_diffusion_epoch(self, dataset_factory, training: bool, epoch: int) -> dict[str, float]:
        total_loss = 0.0
        total_loaders = 0

        dataset_iterable = dataset_factory() if callable(dataset_factory) else dataset_factory
        for dataset in dataset_iterable:
            loader = self._build_loader(dataset, shuffle=training)
            metrics = self._run_diffusion_epoch(loader, training=training, epoch=epoch)
            total_loss += metrics["loss"]
            total_loaders += 1

        return {"loss": total_loss / max(total_loaders, 1)}

    def _build_loader(self, dataset, shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=shuffle,
            num_workers=self.config.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    def _save_checkpoint(self, path: Path, epoch: int) -> None:
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.diffusion_model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "training_config": asdict(self.config),
            },
            path,
        )

    def _maybe_clip_gradients(self, parameters) -> None:
        if self.config.gradient_clip_norm is not None:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, self.config.gradient_clip_norm)

    def _autocast_context(self):
        if self.config.mixed_precision:
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()


def load_checkpoint(model: nn.Module, checkpoint_path: str | Path, device: torch.device | None = None) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=device or "cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint


def _require_cuda_device(device: torch.device | None) -> torch.device:
    resolved = device or torch.device("cuda")
    resolved = torch.device(resolved)
    if resolved.type != "cuda":
        raise ValueError("Training is configured to require a CUDA device.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training but is not available in this environment.")
    return resolved