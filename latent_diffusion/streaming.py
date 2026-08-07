from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import random
import shutil
import tarfile
import threading
from typing import Iterable, Iterator, TypeAlias
import zipfile

import nibabel as nib
import numpy as np
import torch
from sklearn.model_selection import train_test_split

from .data import MRIVolumeDataset


logger = logging.getLogger(__name__)

MemberKey: TypeAlias = tuple[str, str, str]


def discover_fomo_datasets(source_root: str | Path, dataset_prefix: str = "PT") -> list[Path]:
    source_root = Path(source_root).expanduser().resolve()
    if not source_root.exists():
        raise FileNotFoundError(f"FOMO300K source root does not exist: {source_root}")
    return sorted(path for path in source_root.iterdir() if path.is_dir() and path.name.startswith(dataset_prefix))


@dataclass(slots=True)
class StagedBatch:
    batch_index: int
    member_keys: list[MemberKey]
    paths: list[Path]
    batch_dir: Path


@dataclass(slots=True)
class SplitMemberDatasets:
    train_stream: "MemberKeyPrefetchDatasetStream"
    val_stream: "MemberKeyPrefetchDatasetStream | None"
    train_member_keys: list[MemberKey]
    val_member_keys: list[MemberKey]


class MemberKeyPrefetchDatasetStream:
    """Iterable stream of staged MRI datasets with async prefetch.

    Each iteration yields an MRIVolumeDataset prepared from one member-key batch.
    """

    def __init__(
        self,
        source_root: str | Path,
        tmp_root: str | Path,
        member_keys: Iterable[MemberKey],
        target_shape: tuple[int, int, int] | None,
        keys_per_batch: int = 32,
        prefetch_batches: int = 5,
        preparation_workers: int = 2,
        keep_staged_files: bool = False,
        stream_name: str = "train",
    ) -> None:
        self.source_root = Path(source_root).expanduser().resolve()
        self.tmp_root = Path(tmp_root).expanduser().resolve()
        self.target_shape = target_shape
        self.keys_per_batch = max(1, keys_per_batch)
        self.prefetch_batches = max(1, prefetch_batches)
        self.preparation_workers = max(1, preparation_workers)
        self.keep_staged_files = keep_staged_files
        self.stream_name = stream_name

        if not self.source_root.exists():
            raise FileNotFoundError(f"FOMO300K source root does not exist: {self.source_root}")

        self.member_keys = list(member_keys)
        self.batches: list[list[MemberKey]] = [
            self.member_keys[start : start + self.keys_per_batch]
            for start in range(0, len(self.member_keys), self.keys_per_batch)
        ]

        self._prepared: dict[int, StagedBatch] = {}
        self._failed: dict[int, str] = {}
        self._scheduled: set[int] = set()
        self._completed_index = -1
        self._work_queue: list[int] = []
        self._workers: list[threading.Thread] = []
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._stop = False

        (self.tmp_root / self.stream_name).mkdir(parents=True, exist_ok=True)
        self._start_workers()
        self._schedule_window(0)
        self._wait_for_initial_prefetch()

    def __iter__(self) -> Iterator[MRIVolumeDataset]:
        for batch_index in range(len(self.batches)):
            self._schedule_window(batch_index)
            batch = self._wait_for_batch(batch_index)
            if batch is None:
                continue

            if batch_index + 1 < len(self.batches) and not self._is_ready(batch_index + 1):
                logger.warning(
                    "Stream %s batch %d consumed while next batch %d is not ready yet.",
                    self.stream_name,
                    batch_index,
                    batch_index + 1,
                )

            try:
                yield MRIVolumeDataset(batch.paths, target_shape=self.target_shape)
            finally:
                self._mark_consumed(batch_index)

        self.close()

    def close(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()

        for worker in self._workers:
            worker.join(timeout=5.0)
        self._workers = []

        if not self.keep_staged_files:
            for idx in range(len(self.batches)):
                self._cleanup_batch_dir(idx)

    def _start_workers(self) -> None:
        if self._workers:
            return
        for idx in range(self.preparation_workers):
            worker = threading.Thread(
                target=self._worker_loop,
                name=f"member-prefetch-{self.stream_name}-{idx}",
                daemon=True,
            )
            worker.start()
            self._workers.append(worker)

    def _wait_for_initial_prefetch(self) -> None:
        if not self.batches:
            return
        target = min(self.prefetch_batches, len(self.batches))
        with self._cv:
            self._cv.wait_for(lambda: len(self._prepared) + len(self._failed) >= target)

    def _schedule_window(self, start_index: int) -> None:
        end_index = min(len(self.batches), start_index + self.prefetch_batches)
        with self._cv:
            for idx in range(start_index, end_index):
                if idx in self._prepared or idx in self._failed or idx in self._scheduled:
                    continue
                self._scheduled.add(idx)
                self._work_queue.append(idx)
            self._cv.notify_all()

    def _is_ready(self, batch_index: int) -> bool:
        with self._lock:
            return batch_index in self._prepared

    def _wait_for_batch(self, batch_index: int) -> StagedBatch | None:
        with self._cv:
            self._cv.wait_for(lambda: batch_index in self._prepared or batch_index in self._failed or self._stop)
            if batch_index in self._failed:
                logger.warning(
                    "Skipping stream %s batch %d due to preparation failure: %s",
                    self.stream_name,
                    batch_index,
                    self._failed[batch_index],
                )
                return None
            return self._prepared.get(batch_index)

    def _mark_consumed(self, batch_index: int) -> None:
        with self._cv:
            self._prepared.pop(batch_index, None)
            self._completed_index = max(self._completed_index, batch_index)

        if not self.keep_staged_files:
            self._cleanup_batch_dir(batch_index)

    def _worker_loop(self) -> None:
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._work_queue or self._stop)
                if self._stop:
                    return
                batch_index = self._work_queue.pop(0)

            try:
                prepared = self._prepare_batch(batch_index)
                with self._cv:
                    self._prepared[batch_index] = prepared
                    self._cv.notify_all()
            except Exception as exc:
                with self._cv:
                    self._failed[batch_index] = str(exc)
                    self._cv.notify_all()

    def _prepare_batch(self, batch_index: int) -> StagedBatch:
        member_keys = self.batches[batch_index]
        batch_dir = self.tmp_root / self.stream_name / f"batch_{batch_index:06d}"
        shutil.rmtree(batch_dir, ignore_errors=True)
        batch_dir.mkdir(parents=True, exist_ok=True)

        grouped: dict[tuple[str, str], set[str]] = {}
        for dataset, archive_rel, nii_no_ext in member_keys:
            grouped.setdefault((dataset, archive_rel), set()).add(_normalize_member_path(nii_no_ext))

        converted_paths: list[Path] = []
        for (dataset, archive_rel), wanted in grouped.items():
            archive_path = self.source_root / dataset / archive_rel
            if not archive_path.exists():
                logger.warning("Missing archive for stream %s: %s", self.stream_name, archive_path)
                continue

            archive_root = batch_dir / dataset / _archive_key(archive_rel)
            archive_root.mkdir(parents=True, exist_ok=True)

            if _is_zip(archive_path):
                converted_paths.extend(self._prepare_from_zip(archive_path, archive_root, wanted))
            elif _is_tar(archive_path):
                converted_paths.extend(self._prepare_from_tar(archive_path, archive_root, wanted))
            else:
                logger.warning("Unsupported archive type for stream %s: %s", self.stream_name, archive_path)

        return StagedBatch(
            batch_index=batch_index,
            member_keys=member_keys,
            paths=sorted(converted_paths),
            batch_dir=batch_dir,
        )

    def _prepare_from_zip(self, archive_path: Path, extract_root: Path, wanted_no_ext: set[str]) -> list[Path]:
        converted: list[Path] = []
        found: set[str] = set()
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.filelist:
                if info.is_dir():
                    continue
                member_path = _normalize_member_path(info.filename)
                if not _is_nifti_member(member_path):
                    continue
                no_ext = _remove_nifti_extension(member_path)
                if no_ext not in wanted_no_ext:
                    continue

                target_file = extract_root / member_path
                target_file.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, target_file.open("wb") as dst:
                    shutil.copyfileobj(src, dst)

                pt_path = _convert_nifti_to_pt(target_file)
                if pt_path is not None and pt_path.exists():
                    converted.append(pt_path)
                found.add(no_ext)

                if target_file.exists():
                    os.remove(target_file)

        missing = len(wanted_no_ext - found)
        if missing:
            logger.warning("Archive %s missing %d requested members", archive_path, missing)
        return converted

    def _prepare_from_tar(self, archive_path: Path, extract_root: Path, wanted_no_ext: set[str]) -> list[Path]:
        converted: list[Path] = []
        found: set[str] = set()
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                member_path = _normalize_member_path(member.name)
                if not _is_nifti_member(member_path):
                    continue
                no_ext = _remove_nifti_extension(member_path)
                if no_ext not in wanted_no_ext:
                    continue

                target_file = extract_root / member_path
                target_file.parent.mkdir(parents=True, exist_ok=True)
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                with extracted, target_file.open("wb") as dst:
                    shutil.copyfileobj(extracted, dst)

                pt_path = _convert_nifti_to_pt(target_file)
                if pt_path is not None and pt_path.exists():
                    converted.append(pt_path)
                found.add(no_ext)

                if target_file.exists():
                    os.remove(target_file)

        missing = len(wanted_no_ext - found)
        if missing:
            logger.warning("Archive %s missing %d requested members", archive_path, missing)
        return converted

    def _cleanup_batch_dir(self, batch_index: int) -> None:
        batch_dir = self.tmp_root / self.stream_name / f"batch_{batch_index:06d}"
        shutil.rmtree(batch_dir, ignore_errors=True)


def create_memberkey_train_val_datasets(
    source_root: str | Path,
    tmp_root: str | Path,
    member_keys: Iterable[MemberKey],
    target_shape: tuple[int, int, int] | None,
    val_ratio: float = 0.1,
    seed: int = 42,
    keys_per_batch: int = 32,
    prefetch_batches: int = 5,
    preparation_workers: int = 2,
    keep_staged_files: bool = False,
) -> SplitMemberDatasets:
    member_keys_list = list(member_keys)
    if not member_keys_list:
        raise ValueError("No member keys were provided.")

    random.Random(seed).shuffle(member_keys_list)

    if len(member_keys_list) == 1 or val_ratio <= 0:
        train_keys = member_keys_list
        val_keys: list[MemberKey] = []
    else:
        train_keys, val_keys = train_test_split(member_keys_list, test_size=val_ratio, random_state=seed)

    train_stream = MemberKeyPrefetchDatasetStream(
        source_root=source_root,
        tmp_root=tmp_root,
        member_keys=train_keys,
        target_shape=target_shape,
        keys_per_batch=keys_per_batch,
        prefetch_batches=prefetch_batches,
        preparation_workers=preparation_workers,
        keep_staged_files=keep_staged_files,
        stream_name="train",
    )

    val_stream = None
    if val_keys:
        val_stream = MemberKeyPrefetchDatasetStream(
            source_root=source_root,
            tmp_root=tmp_root,
            member_keys=val_keys,
            target_shape=target_shape,
            keys_per_batch=keys_per_batch,
            prefetch_batches=prefetch_batches,
            preparation_workers=preparation_workers,
            keep_staged_files=keep_staged_files,
            stream_name="val",
        )

    return SplitMemberDatasets(
        train_stream=train_stream,
        val_stream=val_stream,
        train_member_keys=train_keys,
        val_member_keys=val_keys,
    )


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


def _is_zip(path: Path) -> bool:
    return path.suffix.lower() == ".zip"


def _is_tar(path: Path) -> bool:
    lower = path.name.lower()
    return lower.endswith(".tar") or lower.endswith(".tar.gz") or lower.endswith(".tgz") or lower.endswith(".tar.bz2")


def _is_nifti_member(path: str) -> bool:
    lower = path.lower()
    return lower.endswith(".nii") or lower.endswith(".nii.gz")


def _archive_key(archive_rel_path: str) -> str:
    key = archive_rel_path.replace("\\", "/").strip("/").replace("/", "__")
    for suffix in (".tar.gz", ".tar.bz2", ".tgz", ".zip", ".tar"):
        if key.endswith(suffix):
            key = key[: -len(suffix)]
            break
    return key or "archive"


def _convert_nifti_to_pt(nifti_path: Path) -> Path | None:
    try:
        image = nib.load(str(nifti_path))
        data = np.asarray(image.dataobj, dtype=np.float32)[None]
        tensor = torch.from_numpy(data)
        output_path = Path(_remove_nifti_extension(str(nifti_path)) + ".pt")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(tensor, output_path)
        return output_path
    except Exception as exc:
        logger.warning("Failed to convert NIfTI to PT for %s: %s", nifti_path, exc)
        return None
