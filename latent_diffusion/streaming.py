from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import logging
import os
from pathlib import Path
import shutil
import sys
from typing import Iterable, Iterator, TypeAlias
import zipfile

from sklearn.model_selection import train_test_split


logger = logging.getLogger(__name__)

MemberKey: TypeAlias = tuple[str, str, str]


REPO_ROOT = Path(__file__).resolve().parents[1]
PT902_MODULE_PATH = (
    REPO_ROOT
    / "asparagus_preprocessing"
    / "asparagus_preprocessing"
    / "datasets_pretraining"
    / "PT902_FOMO300K_HF.py"
)
PREPROCESSING_REPO_ROOT = REPO_ROOT / "asparagus_preprocessing"


def discover_fomo_datasets(source_root: str | Path, dataset_prefix: str = "PT") -> list[Path]:
    source_root = Path(source_root).expanduser().resolve()
    if not source_root.exists():
        raise FileNotFoundError(f"FOMO300K source root does not exist: {source_root}")
    return sorted(path for path in source_root.iterdir() if path.is_dir() and path.name.startswith(dataset_prefix))


def split_dataset_dirs(
    dataset_dirs: Iterable[str | Path],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[Path], list[Path]]:
    normalized = [Path(path).expanduser().resolve() for path in dataset_dirs]
    if not normalized:
        raise ValueError("No FOMO300K dataset directories were provided.")
    if len(normalized) == 1 or val_ratio <= 0:
        return normalized, []
    train_dirs, val_dirs = train_test_split(normalized, test_size=val_ratio, random_state=seed)
    return sorted(train_dirs), sorted(val_dirs)


@dataclass(slots=True)
class StagedBatch:
    dataset_names: list[str]
    paths: list[Path]


class FOMO300KBatchStreamer:
    def __init__(
        self,
        source_root: str | Path,
        tmp_root: str | Path,
        datasets_per_batch: int = 5,
        conversion_workers: int = 4,
        keep_staged_files: bool = False,
    ) -> None:
        self.source_root = Path(source_root).expanduser().resolve()
        self.tmp_root = Path(tmp_root).expanduser().resolve()
        self.datasets_per_batch = datasets_per_batch
        self.conversion_workers = conversion_workers
        self.keep_staged_files = keep_staged_files
        self.pt902 = _load_pt902_module()

        self.saving_config = self.pt902.get_FOMO_saving_config(save_as_tensor=True)
        self.preprocessing_config = self.pt902.get_noresampling_preprocessing_config()

        if not self.source_root.exists():
            raise FileNotFoundError(f"FOMO300K source root does not exist: {self.source_root}")

    def iter_staged_batches(
        self,
        dataset_dirs: Iterable[str | Path],
        member_keys: Iterable[MemberKey] | None = None,
    ) -> Iterator[StagedBatch]:
        dataset_dirs = [Path(path).expanduser().resolve() for path in dataset_dirs]
        if member_keys is not None:
            yield from self._iter_staged_member_batches(dataset_dirs, member_keys)
            return
        for start in range(0, len(dataset_dirs), self.datasets_per_batch):
            batch_dirs = dataset_dirs[start : start + self.datasets_per_batch]
            self.tmp_root.mkdir(parents=True, exist_ok=True)
            paths = self._stage_batch(batch_dirs)
            staged = StagedBatch(dataset_names=[path.name for path in batch_dirs], paths=paths)
            try:
                yield staged
            finally:
                if not self.keep_staged_files:
                    self._cleanup_batch(batch_dirs)

    def _iter_staged_member_batches(
        self,
        dataset_dirs: list[Path],
        member_keys: Iterable[MemberKey],
    ) -> Iterator[StagedBatch]:
        dataset_names = [path.name for path in dataset_dirs]
        dataset_name_set = set(dataset_names)
        grouped: dict[str, list[MemberKey]] = {}
        for dataset, zip_path, nii_path in member_keys:
            if dataset not in dataset_name_set:
                continue
            grouped.setdefault(dataset, []).append((dataset, zip_path, nii_path))

        active_datasets = [name for name in dataset_names if name in grouped]
        if not active_datasets:
            return

        for start in range(0, len(active_datasets), self.datasets_per_batch):
            batch_dataset_names = active_datasets[start : start + self.datasets_per_batch]
            batch_member_keys: list[MemberKey] = []
            for dataset_name in batch_dataset_names:
                batch_member_keys.extend(grouped[dataset_name])

            self.tmp_root.mkdir(parents=True, exist_ok=True)
            paths = self._stage_member_batch(batch_member_keys)
            staged = StagedBatch(dataset_names=batch_dataset_names, paths=paths)
            try:
                yield staged
            finally:
                if not self.keep_staged_files:
                    self._cleanup_dataset_names(batch_dataset_names)

    def _stage_batch(self, batch_dirs: list[Path]) -> list[Path]:
        staged_paths: list[Path] = []
        missing_converted = 0
        for dataset_dir in batch_dirs:
            dataset_name = dataset_dir.name
            source_dir = self.source_root / dataset_name
            target_dir = self.tmp_root / dataset_name

            # Always stage into a clean target tree to avoid stale partial extracts
            # from previous interrupted runs.
            shutil.rmtree(target_dir, ignore_errors=True)
            target_dir.mkdir(parents=True, exist_ok=True)

            self.pt902.unzip_all(str(source_dir), str(target_dir))
            sub_datasets = self._discover_subdatasets(source_dir, target_dir)

            if sub_datasets:
                for sub_dataset in sub_datasets:
                    paths = self.pt902.process_dataset(
                        f"{dataset_name}/{sub_dataset}",
                        str(self.source_root),
                        str(self.tmp_root),
                        self.saving_config,
                        self.preprocessing_config,
                        self.conversion_workers,
                        False,
                    )
                    for path in paths:
                        candidate = Path(path)
                        if candidate.exists():
                            staged_paths.append(candidate)
                        else:
                            missing_converted += 1
            else:
                paths = self.pt902.process_dataset(
                    dataset_name,
                    str(self.source_root),
                    str(self.tmp_root),
                    self.saving_config,
                    self.preprocessing_config,
                    self.conversion_workers,
                    False,
                )
                for path in paths:
                    candidate = Path(path)
                    if candidate.exists():
                        staged_paths.append(candidate)
                    else:
                        missing_converted += 1

        if missing_converted:
            logger.warning(
                "Skipped %d converted outputs that were reported but missing on disk.",
                missing_converted,
            )

        return sorted(staged_paths)

    def _cleanup_batch(self, batch_dirs: list[Path]) -> None:
        for dataset_dir in batch_dirs:
            shutil.rmtree(self.tmp_root / dataset_dir.name, ignore_errors=True)

    def _cleanup_dataset_names(self, dataset_names: list[str]) -> None:
        for dataset_name in dataset_names:
            shutil.rmtree(self.tmp_root / dataset_name, ignore_errors=True)

    def _stage_member_batch(self, batch_member_keys: list[MemberKey]) -> list[Path]:
        staged_paths: list[Path] = []
        missing_archives = 0
        missing_members = 0
        missing_converted = 0

        # Ensure clean staging trees for involved datasets.
        dataset_names = sorted({dataset for dataset, _, _ in batch_member_keys})
        for dataset_name in dataset_names:
            target_dir = self.tmp_root / dataset_name
            shutil.rmtree(target_dir, ignore_errors=True)
            target_dir.mkdir(parents=True, exist_ok=True)

        grouped: dict[tuple[str, str], set[str]] = {}
        for dataset, zip_path, nii_path in batch_member_keys:
            grouped.setdefault((dataset, zip_path), set()).add(_normalize_member_path(nii_path))

        for (dataset_name, zip_rel_path), wanted_no_ext in grouped.items():
            source_zip = self.source_root / dataset_name / zip_rel_path
            target_dataset_dir = self.tmp_root / dataset_name

            if not source_zip.exists():
                missing_archives += 1
                continue

            found_no_ext: set[str] = set()
            try:
                with zipfile.ZipFile(source_zip, "r") as zf:
                    for info in zf.filelist:
                        if info.is_dir():
                            continue
                        name = _normalize_member_path(info.filename)
                        if not (name.lower().endswith(".nii") or name.lower().endswith(".nii.gz")):
                            continue
                        no_ext = _remove_nifti_extension(name)
                        if no_ext not in wanted_no_ext:
                            continue

                        zf.extract(info, str(target_dataset_dir))
                        extracted_path = target_dataset_dir / name
                        output_base = _remove_nifti_extension(str(extracted_path))
                        converted = self.pt902.convert_single_nifti((str(extracted_path), output_base, self.saving_config))
                        if converted is None:
                            missing_converted += 1
                        else:
                            converted_path = Path(converted)
                            if converted_path.exists():
                                staged_paths.append(converted_path)
                            else:
                                missing_converted += 1

                        if extracted_path.exists():
                            try:
                                print(f"Removing extracted NIfTI file: {extracted_path}")
                                os.remove(extracted_path)
                            except OSError:
                                pass

                        found_no_ext.add(no_ext)
            except (OSError, zipfile.BadZipFile):
                missing_archives += 1
                continue

            missing_members += len(wanted_no_ext - found_no_ext)

        if missing_archives:
            logger.warning("Skipped %d missing or unreadable archives in member-key staging.", missing_archives)
        if missing_members:
            logger.warning("Skipped %d requested NIfTI members not found in their archives.", missing_members)
        if missing_converted:
            logger.warning("Skipped %d requested NIfTI members that failed conversion.", missing_converted)

        return sorted(staged_paths)

    @staticmethod
    def _discover_subdatasets(source_dir: Path, target_dir: Path) -> list[str]:
        subdatasets = set()
        for root in (source_dir, target_dir):
            if not root.exists():
                continue
            for path in root.iterdir():
                if path.is_dir() and path.name.startswith("ds"):
                    subdatasets.add(path.name)
        return sorted(subdatasets)


def _load_pt902_module():
    if str(PREPROCESSING_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(PREPROCESSING_REPO_ROOT))
    spec = importlib.util.spec_from_file_location("pt902_fomo300k_hf", PT902_MODULE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load PT902 module from {PT902_MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _normalize_member_path(path: str) -> str:
    normalized = path.replace("\\", "/").lstrip("/")
    if normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def _remove_nifti_extension(path: str) -> str:
    lower = path.lower()
    if lower.endswith(".nii.gz"):
        return path[:-7]
    if lower.endswith(".nii"):
        return path[:-4]
    return path