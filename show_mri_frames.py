#!/usr/bin/env python3
"""Show MRI volumes frame by frame.

Examples:
  python show_mri_frames.py /path/to/volume.pt --output /tmp/volume.gif
  python show_mri_frames.py /path/to/volume.nii.gz --show
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterator, Tuple

import imageio.v2 as imageio
import nibabel as nib
import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Display MRI volume frames as a GIF or interactively.")
    parser.add_argument("input", nargs="?", type=Path, help="Path to a .pt, .nii, or .nii.gz file")
    parser.add_argument("--output", type=Path, default=None, help="Optional output GIF path")
    parser.add_argument("--axis", type=int, default=2, choices=(0, 1, 2), help="Slice axis: 0, 1, or 2")
    parser.add_argument("--start", type=int, default=0, help="First frame index")
    parser.add_argument("--stop", type=int, default=None, help="Last frame index (exclusive)")
    parser.add_argument("--step", type=int, default=1, help="Frame step")
    parser.add_argument("--num-frames", type=int, default=None, help="Limit number of frames")
    parser.add_argument("--fps", type=int, default=8, help="GIF frame rate")
    parser.add_argument("--show", action="store_true", help="Open an interactive matplotlib viewer")
    parser.add_argument("--batch", action="store_true", help="Process all .pt files under the provided input directory")
    parser.add_argument("--glob", default="**/*.pt", help="Glob pattern used when --batch is enabled")
    return parser.parse_args()


def load_volume(path: Path) -> np.ndarray:
    if path.suffix == ".pt":
        obj = torch.load(path, map_location="cpu")
        if torch.is_tensor(obj):
            data = obj.detach().cpu().numpy()
        elif isinstance(obj, dict):
            for value in obj.values():
                if torch.is_tensor(value):
                    data = value.detach().cpu().numpy()
                    break
            else:
                raise ValueError(f"No tensor found in {path}")
        else:
            raise TypeError(f"Unsupported .pt content in {path}")
    elif path.suffix == ".nii" or path.suffixes[-2:] == [".nii", ".gz"] or path.suffix == ".gz":
        img = nib.load(path)
        data = img.get_fdata(dtype=np.float32)
    else:
        raise ValueError(f"Unsupported file type: {path}")

    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 4 and data.shape[0] == 1:
        data = data[0]
    elif data.ndim > 3:
        data = np.squeeze(data)

    if data.ndim != 3:
        raise ValueError(f"Expected a 3D volume, got shape {data.shape}")

    return data


def normalize(volume: np.ndarray) -> np.ndarray:
    volume = np.nan_to_num(volume, nan=0.0, posinf=0.0, neginf=0.0)
    low, high = np.percentile(volume, [1, 99])
    if high <= low:
        return np.zeros_like(volume, dtype=np.float32)
    normalized = (volume - low) / (high - low)
    return np.clip(normalized, 0.0, 1.0)


def get_frame(volume: np.ndarray, index: int, axis: int) -> np.ndarray:
    if axis == 0:
        frame = volume[index, :, :]
    elif axis == 1:
        frame = volume[:, index, :]
    else:
        frame = volume[:, :, index]

    frame = np.rot90(frame)
    frame = np.clip(frame, 0.0, 1.0)
    frame = (frame * 255).astype(np.uint8)
    return np.repeat(frame[:, :, None], 3, axis=2)


def collect_frames(volume: np.ndarray, axis: int, start: int, stop: int | None, step: int, num_frames: int | None) -> list[np.ndarray]:
    shape = volume.shape
    depth = shape[axis]
    if stop is None:
        stop = depth
    start = max(0, min(start, depth))
    stop = max(start, min(stop, depth))
    frames = []
    for idx in range(start, stop, step):
        frames.append(get_frame(volume, idx, axis))
        if num_frames is not None and len(frames) >= num_frames:
            break
    return frames


def save_gif(frames: list[np.ndarray], output_path: Path, fps: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(output_path, frames, fps=fps)
    print(f"Saved GIF to {output_path}")


def show_interactive(volume: np.ndarray, axis: int, start: int, stop: int | None, step: int) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("matplotlib is required for interactive mode. Install it with pip install matplotlib") from exc

    frames = collect_frames(volume, axis, start, stop, step, None)
    if not frames:
        raise SystemExit("No frames found to display")

    fig, ax = plt.subplots(figsize=(6, 6))
    current_index = 0

    def draw(index: int) -> None:
        ax.clear()
        ax.imshow(frames[index])
        ax.set_title(f"Frame {index + 1}/{len(frames)}")
        ax.axis("off")
        fig.canvas.draw_idle()

    def on_key(event) -> None:
        nonlocal current_index
        if event.key == "right":
            current_index = min(current_index + 1, len(frames) - 1)
        elif event.key == "left":
            current_index = max(current_index - 1, 0)
        elif event.key == "home":
            current_index = 0
        elif event.key == "end":
            current_index = len(frames) - 1
        else:
            return
        draw(current_index)

    fig.canvas.mpl_connect("key_press_event", on_key)
    draw(0)
    plt.show()


def iter_batch_inputs(input_path: Path, pattern: str) -> Iterator[Path]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    if input_path.is_file():
        yield input_path
        return
    for path in sorted(input_path.glob(pattern)):
        if path.is_file():
            yield path


def main() -> None:
    args = parse_args()
    if args.batch:
        if args.input is None:
            raise SystemExit("--batch requires an input directory or file")
        input_path = args.input.expanduser().resolve()
        paths = list(iter_batch_inputs(input_path, args.glob))
        if not paths:
            raise SystemExit(f"No matching files found under {input_path} with pattern {args.glob}")

        for path in paths:
            try:
                volume = load_volume(path)
                volume = normalize(volume)
                frames = collect_frames(volume, args.axis, args.start, args.stop, args.step, args.num_frames)
                if not frames:
                    print(f"Skipping {path}: no frames extracted")
                    continue
                output_path = args.output / path.with_suffix('.gif').name if args.output is not None else None
                if output_path is None:
                    output_path = path.with_suffix('.gif')
                save_gif(frames, output_path, args.fps)
            except Exception as exc:
                print(f"Failed for {path}: {exc}")
        return

    if args.input is None:
        raise SystemExit("An input file must be provided unless --batch is used")

    volume = load_volume(args.input)
    volume = normalize(volume)

    frames = collect_frames(volume, args.axis, args.start, args.stop, args.step, args.num_frames)
    if not frames:
        raise SystemExit("No frames were extracted from the input volume")

    if args.output is not None:
        save_gif(frames, args.output, args.fps)
    elif args.show:
        show_interactive(volume, args.axis, args.start, args.stop, args.step)
    else:
        print(f"Loaded volume with shape {volume.shape}")
        print(f"Generated {len(frames)} frames along axis {args.axis}")
        print("No output path was provided. Re-run with --output /path/to/file.gif or --show")


if __name__ == "__main__":
    main()
