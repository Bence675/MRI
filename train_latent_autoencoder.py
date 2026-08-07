#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Iterator, TypeAlias
import zipfile

os.environ.setdefault("TORCH_DISABLE_DYNAMO", "1")

import torch
from sklearn.model_selection import train_test_split

from latent_diffusion.data import MRIVolumeDataset
from latent_diffusion.losses import AutoencoderLoss
from latent_diffusion.models import LatentAutoencoder3D
from latent_diffusion.streaming import FOMO300KBatchStreamer, discover_fomo_datasets
from latent_diffusion.trainers import AutoencoderTrainer, AutoencoderTrainingConfig


logger = logging.getLogger(__name__)

MemberKey: TypeAlias = tuple[str, str, str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 1: stream FOMO300K into a temp PT cache and train a latent autoencoder.")
    parser.add_argument("source_root", type=Path, help="Root FOMO300K directory, for example /mnt/d/FOMO300K")
    parser.add_argument("--tmp-dir", type=Path, required=True, help="Temporary directory used for staged unzip and .pt conversion")
    parser.add_argument("--datasets-per-batch", type=int, default=5, help="Number of top-level PT datasets to stage at once")
    parser.add_argument("--conversion-workers", type=int, default=4, help="Workers used for NIfTI to PT conversion")
    parser.add_argument("--target-shape", type=int, nargs=3, metavar=("D", "H", "W"), default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--latent-channels", type=int, default=8)
    parser.add_argument("--kl-weight", type=float, default=1e-4)
    parser.add_argument("--ssim-weight", type=float, default=0.0)
    parser.add_argument("--reconstruction-loss", choices=("l1", "l2"), default="l1")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda", help="CUDA device to use, for example cuda or cuda:0")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/autoencoder"))
    return parser.parse_args()


def _remove_nifti_suffix(path_str: str) -> str:
    lower = path_str.lower()
    if lower.endswith(".nii.gz"):
        return path_str[:-7]
    if lower.endswith(".nii"):
        return path_str[:-4]
    return path_str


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


class StagedMRIDatasetStream:
    def __init__(
        self,
        streamer: FOMO300KBatchStreamer,
        dataset_dirs: list[Path],
        target_shape: tuple[int, int, int] | None,
        allowed_member_keys: set[MemberKey] | None = None,
        nii_to_zip: dict[tuple[str, str], str] | None = None,
    ) -> None:
        if allowed_member_keys is not None and nii_to_zip is None:
            raise ValueError("nii_to_zip must be provided when allowed_member_keys is used")
        self.streamer = streamer
        self.dataset_dirs = dataset_dirs
        self.target_shape = target_shape
        self.allowed_member_keys = allowed_member_keys
        self.nii_to_zip = nii_to_zip

    def __iter__(self) -> Iterator[MRIVolumeDataset]:
        staged_member_keys = self.allowed_member_keys if self.allowed_member_keys is not None else None
        for staged_batch in self.streamer.iter_staged_batches(self.dataset_dirs, member_keys=staged_member_keys):
            existing_paths = []
            missing = 0
            split_filtered = 0
            for path in staged_batch.paths:
                if not path.exists():
                    missing += 1
                    continue
                if self.allowed_member_keys is not None:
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


def _collect_real_nii_members(
    dataset_dirs: list[Path],
) -> tuple[list[MemberKey], dict[str, int], dict[tuple[str, str], str]]:
    counts_by_dataset: dict[str, int] = {}
    member_keys: list[MemberKey] = []
    nii_to_zip: dict[tuple[str, str], str] = {}
    nii_suffixes = (".nii", ".nii.gz")
    total_datasets = len(dataset_dirs)
    for index, dataset_dir in enumerate(dataset_dirs, start=1):
        nii_count = 0
        dataset_prefix = dataset_dir.name
        for archive in dataset_dir.rglob("*.zip"):
            try:
                with zipfile.ZipFile(archive, "r") as zf:
                    archive_rel_path = archive.relative_to(dataset_dir).as_posix()
                    for info in zf.filelist:
                        if info.is_dir():
                            continue
                        member_name = info.filename
                        if not member_name.lower().endswith(nii_suffixes):
                            continue
                        nii_count += 1
                        normalized = _remove_nifti_suffix(member_name).lstrip("/")
                        member_key: MemberKey = (dataset_prefix, archive_rel_path, normalized)
                        member_keys.append(member_key)
                        nii_to_zip[(dataset_prefix, normalized)] = archive_rel_path
            except (OSError, zipfile.BadZipFile):
                continue
        counts_by_dataset[dataset_dir.name] = nii_count
        print(f"[count {index}/{total_datasets}] {dataset_dir.name}: {nii_count} NIfTI files")
    return member_keys, counts_by_dataset, nii_to_zip


def _member_cache_path(checkpoint_dir: Path) -> Path:
    return checkpoint_dir / "real_dataset_members.json"


def _member_split_path(checkpoint_dir: Path) -> Path:
    return checkpoint_dir / "real_dataset_split_members.json"


def _save_member_cache(
    cache_path: Path,
    source_root: Path,
    member_keys: list[MemberKey],
    counts_by_dataset: dict[str, int],
    nii_to_zip: dict[tuple[str, str], str],
) -> None:
    payload = {
        "source_root": str(source_root.expanduser().resolve()),
        "member_keys": [list(item) for item in member_keys],
        "per_dataset_nii_files": counts_by_dataset,
        "nii_to_zip": [
            {
                "dataset": dataset,
                "nii_path": nii_path,
                "zip_path": zip_path,
            }
            for (dataset, nii_path), zip_path in nii_to_zip.items()
        ],
    }
    cache_path.write_text(json.dumps(payload, indent=2))


def _load_member_cache(
    cache_path: Path,
    source_root: Path,
) -> tuple[list[MemberKey], dict[str, int], dict[tuple[str, str], str]] | None:
    if not cache_path.exists():
        return None

    try:
        payload = json.loads(cache_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None

    expected_source = str(source_root.expanduser().resolve())
    if payload.get("source_root") != expected_source:
        return None

    raw_member_keys = payload.get("member_keys", [])
    member_keys: list[MemberKey] = []
    for item in raw_member_keys:
        if not isinstance(item, list) or len(item) != 3:
            continue
        dataset, zip_path, nii_path = item
        if not all(isinstance(part, str) for part in (dataset, zip_path, nii_path)):
            continue
        member_keys.append((dataset, zip_path, nii_path))

    if not member_keys:
        return None

    raw_counts = payload.get("per_dataset_nii_files", {})
    counts_by_dataset = {
        str(key): int(value)
        for key, value in raw_counts.items()
        if isinstance(key, str)
    }

    nii_to_zip: dict[tuple[str, str], str] = {}
    raw_nii_to_zip = payload.get("nii_to_zip", [])
    if isinstance(raw_nii_to_zip, list):
        for row in raw_nii_to_zip:
            if not isinstance(row, dict):
                continue
            dataset = row.get("dataset")
            nii_path = row.get("nii_path")
            zip_path = row.get("zip_path")
            if all(isinstance(value, str) for value in (dataset, nii_path, zip_path)):
                nii_to_zip[(dataset, nii_path)] = zip_path

    if not nii_to_zip:
        for dataset, zip_path, nii_path in member_keys:
            nii_to_zip[(dataset, nii_path)] = zip_path

    return member_keys, counts_by_dataset, nii_to_zip


def main() -> None:
    args = parse_args()
    dataset_dirs = discover_fomo_datasets(args.source_root)
    target_shape = tuple(args.target_shape) if args.target_shape else None
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    cache_path = _member_cache_path(args.checkpoint_dir)

    cached = _load_member_cache(cache_path, args.source_root)
    if cached is not None:
        print(f"Using cached real dataset members from {cache_path}")
        all_member_keys, all_nii_counts, nii_to_zip = cached
    else:
        print("Collecting real dataset NIfTI counts from archives (no unzip)...")
        all_member_keys, all_nii_counts, nii_to_zip = _collect_real_nii_members(dataset_dirs)
        _save_member_cache(cache_path, args.source_root, all_member_keys, all_nii_counts, nii_to_zip)
        print(f"Saved real dataset members cache to {cache_path}")

    all_nii_total = len(all_member_keys)
    if not all_member_keys:
        raise ValueError("No NIfTI members were found in archives under the provided source root.")

    if len(all_member_keys) == 1 or args.val_ratio <= 0:
        train_member_keys = list(all_member_keys)
        val_member_keys: list[MemberKey] = []
    else:
        train_member_keys, val_member_keys = train_test_split(
            all_member_keys,
            test_size=args.val_ratio,
            random_state=args.seed,
        )
    train_member_key_set = set(train_member_keys)
    val_member_key_set = set(val_member_keys)
    train_nii_total = len(train_member_key_set)
    val_nii_total = len(val_member_key_set)

    split_path = _member_split_path(args.checkpoint_dir)
    split_payload = {
        "source_root": str(args.source_root.expanduser().resolve()),
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "train_member_keys": [list(item) for item in sorted(train_member_key_set)],
        "val_member_keys": [list(item) for item in sorted(val_member_key_set)],
    }
    split_path.write_text(json.dumps(split_payload, indent=2))
    print(f"Saved train/val member split to {split_path}")

    print(f"Real dataset NIfTI files (all datasets): {all_nii_total}")
    print(f"Real dataset NIfTI files (train split): {train_nii_total}")
    print(f"Real dataset NIfTI files (val split): {val_nii_total}")

    real_dataset_summary_path = args.checkpoint_dir / "real_dataset_nii_counts.json"
    real_dataset_summary = {
        "source_root": str(args.source_root),
        "dataset_count": len(dataset_dirs),
        "train_dataset_count": len({key[0] for key in train_member_key_set}),
        "val_dataset_count": len({key[0] for key in val_member_key_set}),
        "nii_files_total": all_nii_total,
        "nii_files_train": train_nii_total,
        "nii_files_val": val_nii_total,
        "per_dataset_nii_files": all_nii_counts,
    }
    real_dataset_summary_path.write_text(json.dumps(real_dataset_summary, indent=2))
    print(f"Saved real dataset summary to {real_dataset_summary_path}")

    streamer = FOMO300KBatchStreamer(
        source_root=args.source_root,
        tmp_root=args.tmp_dir,
        datasets_per_batch=args.datasets_per_batch,
        conversion_workers=args.conversion_workers,
    )

    print(f"Discovered {len(dataset_dirs)} FOMO300K datasets under {args.source_root}")

    model = LatentAutoencoder3D(latent_channels=args.latent_channels)

    print(f"Training autoencoder with {args.latent_channels} latent channels, target shape {target_shape}, and reconstruction loss {args.reconstruction_loss}")

    loss_fn = AutoencoderLoss(
        reconstruction_mode=args.reconstruction_loss,
        kl_weight=args.kl_weight,
        ssim_weight=args.ssim_weight,
    )
    trainer = AutoencoderTrainer(
        model=model,
        loss_fn=loss_fn,
        config=AutoencoderTrainingConfig(
            batch_size=args.batch_size,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            num_workers=args.num_workers,
        ),
        device=torch.device(args.device),
    )

    print(f"Training autoencoder on {train_nii_total} training files and {val_nii_total} validation files")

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

    print(f"Trained autoencoder. Checkpoints saved under {args.checkpoint_dir}")

    summary_path = args.checkpoint_dir / "history.json"
    summary_path.write_text(json.dumps(history, indent=2))
    print(f"Trained autoencoder. Checkpoints saved under {args.checkpoint_dir}")
    print(f"Training history saved to {summary_path}")


if __name__ == "__main__":
    main()