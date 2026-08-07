#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from latent_diffusion.pipeline import LatentDiffusionInferencePipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3: reconstruct MRI volumes with latent diffusion and save difference maps.")
    parser.add_argument("input_path", type=Path, help="MRI volume path (.pt or .nii.gz)")
    parser.add_argument("autoencoder_checkpoint", type=Path)
    parser.add_argument("diffusion_checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/latent_diffusion"))
    parser.add_argument("--target-shape", type=int, nargs=3, metavar=("D", "H", "W"), default=None)
    parser.add_argument("--latent-channels", type=int, default=8)
    parser.add_argument("--start-timestep", type=int, default=200)
    parser.add_argument("--device", default="cuda", help="Device to use for inference")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = LatentDiffusionInferencePipeline.from_checkpoints(
        autoencoder_checkpoint=args.autoencoder_checkpoint,
        diffusion_checkpoint=args.diffusion_checkpoint,
        latent_channels=args.latent_channels,
        device=torch.device(args.device),
    )
    outputs = pipeline.reconstruct(
        input_path=args.input_path,
        target_shape=tuple(args.target_shape) if args.target_shape else None,
        start_timestep=args.start_timestep,
    )
    saved = pipeline.save_outputs(outputs, args.output_dir, args.input_path.stem)
    print("Saved outputs:")
    for key, path in saved.items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()