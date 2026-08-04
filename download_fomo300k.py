#!/usr/bin/env python3
"""Download the FOMO300K dataset from Hugging Face."""

from __future__ import annotations

import argparse
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

DATASET_ID = "FOMO-MRI/FOMO300K"
MIN_HUGGINGFACE_HUB_VERSION = (1, 5, 0)


def check_huggingface_hub_version() -> None:
    try:
        installed_version = version("huggingface_hub")
    except PackageNotFoundError as error:
        raise RuntimeError(
            "huggingface_hub is not installed. Run: "
            "python -m pip install -r requirements.txt"
        ) from error

    installed_parts = tuple(
        int(part) for part in installed_version.split(".")[:3] if part.isdigit()
    )
    if installed_parts < MIN_HUGGINGFACE_HUB_VERSION:
        raise RuntimeError(
            f"huggingface_hub>={'.'.join(map(str, MIN_HUGGINGFACE_HUB_VERSION))} "
            f"is required; found {installed_version}. Run: "
            "python -m pip install --upgrade -r requirements.txt"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"Download the gated {DATASET_ID} dataset."
    )
    parser.add_argument(
        "output_dir",
        nargs="?",
        type=Path,
        default=Path("/mnt/d/FOMO300K"),
        help="Directory where the dataset will be stored (default: /mnt/d/FOMO300K).",
    )
    parser.add_argument(
        "--token",
        default=os.getenv("HF_TOKEN"),
        help="Hugging Face access token. Defaults to the HF_TOKEN environment variable.",
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        default=4,
        help="Maximum parallel file downloads (default: 4).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    check_huggingface_hub_version()
    from huggingface_hub import snapshot_download

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {DATASET_ID} to {output_dir}")
    snapshot_download(
        repo_id=DATASET_ID,
        repo_type="dataset",
        local_dir=output_dir,
        token=args.token,
        max_workers=args.max_workers,
    )
    print("Download complete.")


if __name__ == "__main__":
    main()