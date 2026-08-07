#!/usr/bin/env python3
"""Generic MRI dataset preprocessing wrapper.

This script mirrors the structure used by the PT001/PT020 preprocessing modules,
but accepts a dataset identifier, source directory, and task name at runtime.

Examples:
    python generic_preprocess_dataset.py --dataset-id PT020_HCP_Wu_Minn \
        --source-dir /mnt/d/FOMO300K/PT020_HCP_Wu_Minn \
        --subdir sub-0001 \
        --task-name PT020_HCP_Wu_Minn

    python generic_preprocess_dataset.py --dataset-id PT001_ClevelandCCF \
        --source-dir /mnt/d/FOMO300K/PT001_ClevelandCCF \
        --subdir ClevelandCCF \
        --task-name PT001_ClevelandCCF
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
import zipfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
PREPROCESSING_REPO = REPO_ROOT / "asparagus_preprocessing"
STAGING_ROOT = REPO_ROOT / ".preprocess_staging"
if not PREPROCESSING_REPO.exists():
    raise FileNotFoundError(f"Expected asparagus_preprocessing subrepo at {PREPROCESSING_REPO}")

if str(PREPROCESSING_REPO) not in sys.path:
    sys.path.insert(0, str(PREPROCESSING_REPO))


def _normalized_dataset_id(dataset_id: str) -> str:
    return dataset_id if dataset_id.startswith("PT") else f"PT{dataset_id}"


def _is_openneuro_dataset_root(path: Path) -> bool:
    return path.name.startswith("ds") and len(path.name) == 8 and path.name[2:].isdigit()


def get_output_task_dir(task_name: str) -> Path:
    return Path(os.environ.get("ASPARAGUS_DATA", str(REPO_ROOT / "asparagus_data"))) / task_name


def configure_environment(args: argparse.Namespace, task_name: str) -> None:
    os.environ["ASPARAGUS_SOURCE"] = args.source_dir

    default_data_dir = str(REPO_ROOT / "asparagus_data")
    default_labels_dir = str(REPO_ROOT / "asparagus_raw_labels")

    os.environ.setdefault("ASPARAGUS_DATA", default_data_dir)
    os.environ.setdefault("ASPARAGUS_RAW_LABELS", default_labels_dir)

    for var in ("ASPARAGUS_SOURCE", "ASPARAGUS_DATA", "ASPARAGUS_RAW_LABELS"):
        path = os.environ[var]
        Path(path).mkdir(parents=True, exist_ok=True)


def ensure_unzipped_source(args: argparse.Namespace) -> str:
    source_dir = Path(args.source_dir)
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")

    if args.subdir:
        source_dir = source_dir / args.subdir

    if not source_dir.exists():
        raise FileNotFoundError(f"Source subdirectory does not exist: {source_dir}")

    zip_files = sorted(source_dir.rglob("*.zip"))
    if not zip_files:
        return str(source_dir)

    dataset_id = _normalized_dataset_id(args.dataset_id)
    if dataset_id == "PT030_OpenNeuro" and _is_openneuro_dataset_root(source_dir):
        extract_root = STAGING_ROOT / dataset_id / source_dir.name
    else:
        extract_root = STAGING_ROOT / dataset_id / source_dir.name
    extract_root.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(zip_files)} zip archive(s) under {source_dir}", flush=True)
    print(f"Staging extracted inputs in: {extract_root}", flush=True)

    for archive in zip_files:
        relative_archive = archive.relative_to(source_dir)
        target_dir = extract_root / relative_archive.parent / archive.stem
        if target_dir.exists():
            continue
        print(f"Extracting {archive} -> {target_dir}", flush=True)
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(target_dir)

    return str(extract_root)


def resolve_module_source_args(module_name: str, resolved_source_dir: str) -> tuple[str, str]:
    resolved_path = Path(resolved_source_dir)

    if module_name == "PT030_OpenNeuro" and _is_openneuro_dataset_root(resolved_path):
        return str(resolved_path.parent.parent), resolved_path.parent.name

    return str(resolved_path.parent), resolved_path.name


def load_dataset_module(dataset_id: str):
    if not PREPROCESSING_REPO.exists():
        raise FileNotFoundError(f"asparagus_preprocessing subrepo is missing: {PREPROCESSING_REPO}")
    module_name = _normalized_dataset_id(dataset_id)

    module_path = PREPROCESSING_REPO / "asparagus_preprocessing" / "datasets_pretraining" / f"{module_name}.py"
    if not module_path.exists():
        raise FileNotFoundError(f"No preprocessing module found at {module_path}")

    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {module_path}")

    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # pragma: no cover - defensive error reporting
        raise RuntimeError(f"Failed to import preprocessing module {module_path}: {exc}") from exc
    return module


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a generic MRI dataset preprocessing workflow")
    parser.add_argument("--dataset-id", required=True, help="Dataset identifier such as PT001_ClevelandCCF or PT020_HCP_Wu_Minn")
    parser.add_argument("--source-dir", required=True, help="Root directory containing the dataset source files")
    parser.add_argument("--subdir", default="", help="Optional subdirectory inside the source root")
    parser.add_argument("--task-name", help="Optional output task name; defaults to the dataset id")
    parser.add_argument("--processes", type=int, default=4, help="Number of worker processes")
    parser.add_argument("--save-as-tensor", action="store_true", help="Save outputs as .pt tensors")
    parser.add_argument("--save-dset-metadata", action="store_true", help="Save dataset metadata")
    parser.add_argument("--bidsify", action="store_true", help="Create BIDS-style output layout")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    task_name = args.task_name or args.dataset_id
    configure_environment(args, task_name)
    output_task_dir = get_output_task_dir(task_name)

    module = load_dataset_module(args.dataset_id)
    resolved_source_dir = ensure_unzipped_source(args)
    module_path, module_subdir = resolve_module_source_args(module.__name__, resolved_source_dir)

    print(f"Using preprocessing module: {module.__name__}")
    print(f"Source root: {args.source_dir}")
    print(f"Subdir: {args.subdir or '(root)'}")
    print(f"Resolved source dir: {resolved_source_dir}")
    print(f"Module path: {module_path}")
    print(f"Module subdir: {module_subdir}")
    print(f"Output task: {task_name}")
    print(f"Output directory: {output_task_dir}")

    if not hasattr(module, "main"):
        raise RuntimeError(f"Module {module.__name__} does not expose a main() entrypoint")

    module.main(
        path=module_path,
        subdir=module_subdir,
        processes=args.processes,
        bidsify=args.bidsify,
        save_dset_metadata=args.save_dset_metadata,
        save_as_tensor=args.save_as_tensor,
    )


if __name__ == "__main__":
    main()
