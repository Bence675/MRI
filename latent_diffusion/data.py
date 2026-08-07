from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset


SUPPORTED_EXTENSIONS = (".pt", ".nii", ".nii.gz")
MAX_QUANTILE_SAMPLES = 2_000_000


def discover_volume_paths(root: str | Path, pattern: str = "**/*") -> list[Path]:
    root_path = Path(root).expanduser().resolve()
    if not root_path.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root_path}")

    paths = []
    for path in root_path.glob(pattern):
        if path.is_file() and _is_supported_volume(path):
            paths.append(path)
    return sorted(paths)


def split_paths(
    paths: Iterable[str | Path],
    val_ratio: float = 0.001,
    seed: int = 42,
) -> tuple[list[Path], list[Path]]:
    normalized = [Path(path).expanduser().resolve() for path in paths]
    if not normalized:
        raise ValueError("No MRI volume paths were provided.")
    if len(normalized) == 1 or val_ratio <= 0:
        return normalized, []
    train_paths, val_paths = train_test_split(normalized, test_size=val_ratio, random_state=seed)
    return sorted(train_paths), sorted(val_paths)


@dataclass(slots=True)
class VolumeTransformConfig:
    target_shape: tuple[int, int, int] | None = None
    normalize: bool = True
    clamp_percentiles: tuple[float, float] | None = (1.0, 99.0)


class MRIVolumeDataset(Dataset[dict[str, torch.Tensor | str]]):
    def __init__(
        self,
        paths: Iterable[str | Path],
        target_shape: tuple[int, int, int] | None = None,
        normalize: bool = True,
        clamp_percentiles: tuple[float, float] | None = (1.0, 99.0),
        return_path: bool = False,
    ) -> None:
        self.paths = [Path(path).expanduser().resolve() for path in paths]
        self.transform = VolumeTransformConfig(
            target_shape=target_shape,
            normalize=normalize,
            clamp_percentiles=clamp_percentiles,
        )
        self.return_path = return_path
        if not self.paths:
            raise ValueError("MRIVolumeDataset received no paths.")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        path = self.paths[index]
        volume = load_volume_tensor(path, self.transform)
        sample: dict[str, torch.Tensor | str] = {"image": volume}
        if self.return_path:
            sample["path"] = str(path)
        return sample


def load_volume_tensor(path: str | Path, config: VolumeTransformConfig | None = None) -> torch.Tensor:
    path = Path(path).expanduser().resolve()
    volume = _read_volume(path)
    tensor = torch.as_tensor(volume, dtype=torch.float32)

    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim != 4:
        raise ValueError(f"Expected a 3D volume or single-channel 4D tensor, got shape {tuple(tensor.shape)}")

    tensor = torch.movedim(tensor, -1, 1).contiguous()

    if config is None:
        config = VolumeTransformConfig()

    if config.normalize:
        tensor = normalize_volume(tensor, config.clamp_percentiles)

    if config.target_shape is not None:
        tensor = resize_volume(tensor, config.target_shape)

    return tensor


def normalize_volume(tensor: torch.Tensor, clamp_percentiles: tuple[float, float] | None) -> torch.Tensor:
    tensor = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
    if clamp_percentiles is not None:
        low_q, high_q = clamp_percentiles
        flat = tensor.flatten()
        if flat.numel() > MAX_QUANTILE_SAMPLES:
            # Large 3D volumes can exceed torch.quantile internal limits; use a
            # deterministic-size random sample for robust percentile estimates.
            sample_idx = torch.randint(0, flat.numel(), (MAX_QUANTILE_SAMPLES,), device=flat.device)
            quantile_source = flat[sample_idx]
        else:
            quantile_source = flat

        low = torch.quantile(quantile_source, low_q / 100.0)
        high = torch.quantile(quantile_source, high_q / 100.0)
        if torch.isfinite(low) and torch.isfinite(high) and high > low:
            tensor = tensor.clamp(low.item(), high.item())

    tensor_min = tensor.amin()
    tensor_max = tensor.amax()
    if tensor_max <= tensor_min:
        return torch.zeros_like(tensor)
    return (tensor - tensor_min) / (tensor_max - tensor_min)


def resize_volume(tensor: torch.Tensor, target_shape: tuple[int, int, int]) -> torch.Tensor:
    resized = F.interpolate(
        tensor.unsqueeze(0),
        size=target_shape,
        mode="trilinear",
        align_corners=False,
    )
    return resized.squeeze(0)


def _read_volume(path: Path) -> np.ndarray:
    if path.suffix == ".pt":
        obj = torch.load(path, map_location="cpu", weights_only=False)
        if torch.is_tensor(obj):
            data = obj.detach().cpu().numpy()
        elif isinstance(obj, dict):
            data = _first_tensor_from_mapping(obj).detach().cpu().numpy()
        elif isinstance(obj, (list, tuple)):
            data = _first_tensor_from_sequence(obj).detach().cpu().numpy()
        else:
            raise TypeError(f"Unsupported .pt content in {path}: {type(obj)}")
    elif path.suffix == ".nii" or path.suffixes[-2:] == [".nii", ".gz"]:
        data = nib.load(path).get_fdata(dtype=np.float32)
    else:
        raise ValueError(f"Unsupported MRI file extension: {path}")
    return np.asarray(data, dtype=np.float32)


def _first_tensor_from_mapping(obj: dict) -> torch.Tensor:
    for value in obj.values():
        if torch.is_tensor(value):
            return value
    raise ValueError("No tensor value found in .pt mapping")


def _first_tensor_from_sequence(obj: list | tuple) -> torch.Tensor:
    for value in obj:
        if torch.is_tensor(value):
            return value
    raise ValueError("No tensor value found in .pt sequence")


def _is_supported_volume(path: Path) -> bool:
    if path.suffix == ".gz" and path.name.endswith(".nii.gz"):
        return True
    return path.suffix in SUPPORTED_EXTENSIONS