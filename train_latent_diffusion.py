#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Iterator, TypeAlias

os.environ.setdefault("TORCH_DISABLE_DYNAMO", "1")

import torch

from latent_diffusion.data import MRIVolumeDataset
from latent_diffusion.diffusion import GaussianDiffusion
from latent_diffusion.models import LatentAutoencoder3D, LatentDiffusionUNet3D
from latent_diffusion.streaming import FOMO300KBatchStreamer, discover_fomo_datasets
from latent_diffusion.trainers import (
    DiffusionTrainer,
    DiffusionTrainingConfig,
    load_checkpoint,
)


logger = logging.getLogger(__name__)

MemberKey: TypeAlias = tuple[str, str, str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2: stream FOMO300K into a temp PT cache and train latent diffusion on frozen autoencoder latents.")
    parser.add_argument("source_root", type=Path, help="Root FOMO300K directory, for example /mnt/d/FOMO300K")
    parser.add_argument("autoencoder_checkpoint", type=Path, help="Path to the trained Stage 1 autoencoder checkpoint")
    parser.add_argument("--tmp-dir", type=Path, required=True, help="Temporary directory used for staged unzip and .pt conversion")
    parser.add_argument("--datasets-per-batch", type=int, default=5, help="Number of top-level PT datasets to stage at once")
    parser.add_argument("--conversion-workers", type=int, default=4, help="Workers used for NIfTI to PT conversion")
    parser.add_argument("--target-shape", type=int, nargs=3, metavar=("D", "H", "W"), default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--latent-channels", type=int, default=8)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda", help="CUDA device to use, for example cuda or cuda:0")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/diffusion"))
    parser.add_argument(
        "--member-split-file",
        type=Path,
        default=Path("checkpoints/autoencoder/real_dataset_split_members.json"),
        help="JSON file produced by Stage 1 containing train/val member-key splits",
    )
    return parser.parse_args()


def _pt_to_member_key(
    path: Path,
    tmp_root: Path,
    nii_to_zip: dict[tuple[str, str], str],
) -> MemberKey | None:
    try:
        relative = path.resolve().relative_to(tmp_root.resolve()).as_posix()
    except ValueError:
        return None
    if not relative.endswith(".pt"):
        return None
    no_ext = relative[:-3]
    if "/" not in no_ext:
        return None
    dataset, nii_path = no_ext.split("/", 1)
    zip_path = nii_to_zip.get((dataset, nii_path))
    if zip_path is None:
        return None
    return (dataset, zip_path, nii_path)


def _load_member_split(
    split_file: Path,
    source_root: Path,
) -> tuple[set[MemberKey], set[MemberKey], dict[tuple[str, str], str]]:
    payload = json.loads(split_file.read_text())
    expected_source = str(source_root.expanduser().resolve())
    if payload.get("source_root") != expected_source:
        raise ValueError(
            f"Split source_root mismatch in {split_file}: expected {expected_source}, got {payload.get('source_root')}"
        )

    def to_key_set(raw_items: list) -> set[MemberKey]:
        out: set[MemberKey] = set()
        for item in raw_items:
            if isinstance(item, list) and len(item) == 3 and all(isinstance(part, str) for part in item):
                out.add((item[0], item[1], item[2]))
        return out

    train_set = to_key_set(payload.get("train_member_keys", []))
    val_set = to_key_set(payload.get("val_member_keys", []))
    if not train_set and not val_set:
        raise ValueError(f"No valid member keys found in split file: {split_file}")

    nii_to_zip: dict[tuple[str, str], str] = {}
    for dataset, zip_path, nii_path in train_set | val_set:
        nii_to_zip[(dataset, nii_path)] = zip_path

    return train_set, val_set, nii_to_zip


class StagedMRIDatasetStream:
    def __init__(
        self,
        streamer: FOMO300KBatchStreamer,
        dataset_dirs: list[Path],
        target_shape: tuple[int, int, int] | None,
        allowed_member_keys: set[MemberKey],
        nii_to_zip: dict[tuple[str, str], str],
    ) -> None:
        self.streamer = streamer
        self.dataset_dirs = dataset_dirs
        self.target_shape = target_shape
        self.allowed_member_keys = allowed_member_keys
        self.nii_to_zip = nii_to_zip

    def __iter__(self) -> Iterator[MRIVolumeDataset]:
        for staged_batch in self.streamer.iter_staged_batches(self.dataset_dirs, member_keys=self.allowed_member_keys):
            existing_paths = []
            missing = 0
            split_filtered = 0
            for path in staged_batch.paths:
                if not path.exists():
                    missing += 1
                    continue
                member_key = _pt_to_member_key(path, self.streamer.tmp_root, self.nii_to_zip)
                if member_key is None or member_key not in self.allowed_member_keys:
                    split_filtered += 1
                    continue
                existing_paths.append(path)
            if missing:
                logger.warning(
                    "Batch %s skipped %d missing staged files before dataset creation.",
                    ",".join(staged_batch.dataset_names),
                    missing,
                )
            if split_filtered:
                logger.info(
                    "Batch %s filtered %d files by train/val split membership.",
                    ",".join(staged_batch.dataset_names),
                    split_filtered,
                )
            if existing_paths:
                yield MRIVolumeDataset(existing_paths, target_shape=self.target_shape)


def main() -> None:
    args = parse_args()
    dataset_dirs = discover_fomo_datasets(args.source_root)
    target_shape = tuple(args.target_shape) if args.target_shape else None

    train_member_key_set, val_member_key_set, nii_to_zip = _load_member_split(args.member_split_file, args.source_root)

    streamer = FOMO300KBatchStreamer(
        source_root=args.source_root,
        tmp_root=args.tmp_dir,
        datasets_per_batch=args.datasets_per_batch,
        conversion_workers=args.conversion_workers,
    )

    autoencoder = LatentAutoencoder3D(latent_channels=args.latent_channels)
    load_checkpoint(autoencoder, args.autoencoder_checkpoint)

    diffusion_model = LatentDiffusionUNet3D(latent_channels=args.latent_channels)
    diffusion = GaussianDiffusion(timesteps=args.timesteps)
    trainer = DiffusionTrainer(
        autoencoder=autoencoder,
        diffusion_model=diffusion_model,
        diffusion=diffusion,
        config=DiffusionTrainingConfig(
            batch_size=args.batch_size,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            num_workers=args.num_workers,
        ),
        device=torch.device(args.device),
    )
    history = trainer.fit_streaming(
        train_dataset_factory=StagedMRIDatasetStream(
            streamer,
            dataset_dirs,
            target_shape,
            train_member_key_set,
            nii_to_zip,
        ),
        val_dataset_factory=StagedMRIDatasetStream(
            streamer,
            dataset_dirs,
            target_shape,
            val_member_key_set,
            nii_to_zip,
        ) if val_member_key_set else None,
        checkpoint_dir=args.checkpoint_dir,
    )
    summary_path = args.checkpoint_dir / "history.json"
    summary_path.write_text(json.dumps(history, indent=2))
    print(f"Trained diffusion model. Checkpoints saved under {args.checkpoint_dir}")
    print(f"Training history saved to {summary_path}")


if __name__ == "__main__":
    main()