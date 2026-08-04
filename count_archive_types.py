#!/usr/bin/env python3
"""Count MRI image types from zip archives without extracting them.

Example:
    python3 count_archive_types.py /mnt/d/FOMO300K/
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, Iterator, List


ALLOWED_SUFFIXES = (".nii", ".nii.gz", ".json", ".txt", ".bval", ".bvec")
PREFERRED_SUMMARY_KEYS = (
    "T1",
    "T1c",
    "T2",
    "FLAIR",
    "PDw",
    "other_dwi",
    "ADC",
    "angio",
    "CBF",
    "M0",
    "bval",
    "bvec",
    "other",
)

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable: Iterable, **_: object) -> Iterable:
        return iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Count MRI image types inside zip archives without extracting them")
    parser.add_argument("source", type=Path, help="Root directory or zip file to inspect")
    parser.add_argument("--pattern", default=r"(T1w|T2w|dwi|bval|bvec)", help="Regex used to classify filenames")
    parser.add_argument("--fallback-unzip", action="store_true", help="Fallback to temporary unzip if zip member names are insufficient")
    parser.add_argument("--json", action="store_true", help="Print JSON output instead of a compact text summary")
    parser.add_argument("--heartbeat-seconds", type=float, default=60.0, help="Emit a progress heartbeat line at least this often")
    return parser.parse_args()


class Heartbeat:
    def __init__(self, total_archives: int | None, interval_seconds: float) -> None:
        self.total_archives = total_archives
        self.interval_seconds = max(1.0, interval_seconds)
        self.start_time = time.monotonic()
        self.last_log_time = self.start_time

    def _emit(self, processed_archives: int, current_archive: Path, members_seen: int | None = None) -> None:
        elapsed = time.monotonic() - self.start_time
        rate = processed_archives / elapsed if elapsed > 0 else 0.0
        member_text = f", members={members_seen}" if members_seen is not None else ""
        if self.total_archives is None:
            progress_text = f"Heartbeat: {processed_archives} archives"
            eta_text = "unknown"
        else:
            remaining = self.total_archives - processed_archives
            eta_seconds = remaining / rate if rate > 0 else float("inf")
            eta_text = f"{eta_seconds:.0f}s" if eta_seconds != float("inf") else "unknown"
            progress_text = f"Heartbeat: {processed_archives}/{self.total_archives} archives"
        tqdm.write(
            (
                f"{progress_text}, "
                f"rate={rate:.2f}/s, eta={eta_text}, current={current_archive}{member_text}"
            )
        )
        self.last_log_time = time.monotonic()

    def maybe_emit(self, processed_archives: int, current_archive: Path, members_seen: int | None = None) -> None:
        now = time.monotonic()
        if now - self.last_log_time >= self.interval_seconds:
            self._emit(processed_archives, current_archive, members_seen)

    def emit_final(self, processed_archives: int, current_archive: Path, members_seen: int | None = None) -> None:
        self._emit(processed_archives, current_archive, members_seen)


def _iter_archive_paths(path: Path) -> Iterator[Path]:
    if path.is_file() and path.suffix == ".zip":
        yield path
        return

    if path.is_dir():
        for dirpath, dirnames, filenames in os.walk(path):
            dirnames[:] = sorted(name for name in dirnames if not name.startswith("."))
            for filename in sorted(filenames):
                if filename.endswith(".zip"):
                    yield Path(dirpath) / filename
        return

    raise FileNotFoundError(f"Unsupported path: {path}")


def _iter_archive_members(archive: Path) -> List[str]:
    try:
        with zipfile.ZipFile(archive, "r") as zf:
            return [info.filename for info in zf.infolist() if not info.is_dir()]
    except (OSError, zipfile.BadZipFile):
        return []


def iter_archive_members(path: Path) -> List[str]:
    members: List[str] = []
    archives = list(_iter_archive_paths(path))
    for archive in archives:
        members.extend(_iter_archive_members(archive))
    return members


def iter_archive_files(path: Path, fallback_unzip: bool = False) -> List[Path]:
    if path.is_file() and path.suffix == ".zip":
        if not fallback_unzip:
            return []
        temp_dir = Path(tempfile.mkdtemp(prefix="count_zip_", dir="/tmp"))
        try:
            with zipfile.ZipFile(path, "r") as zf:
                zf.extractall(temp_dir)
            return sorted(p for p in temp_dir.rglob("*") if p.is_file())
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    if path.is_dir():
        files: List[Path] = []
        for archive in _iter_archive_paths(path):
            if fallback_unzip:
                temp_dir = Path(tempfile.mkdtemp(prefix="count_zip_", dir="/tmp"))
                try:
                    with zipfile.ZipFile(archive, "r") as zf:
                        zf.extractall(temp_dir)
                    files.extend(p for p in temp_dir.rglob("*") if p.is_file())
                finally:
                    shutil.rmtree(temp_dir, ignore_errors=True)
            else:
                files.extend(Path(member) for member in _iter_archive_members(archive))
        return files

    raise FileNotFoundError(f"Unsupported path: {path}")


def classify_name(name: str, pattern: str) -> str:
    lower = name.lower()
    if lower.endswith(".bval"):
        return "bval"
    if lower.endswith(".bvec"):
        return "bvec"
    if "t1w" in lower:
        return "T1"
    if "t1c" in lower:
        return "T1c"
    if "t2w" in lower:
        return "T2"
    if "flair" in lower:
        return "FLAIR"
    if "pdw" in lower:
        return "PDw"
    if "dwi" in lower:
        return classify_dwi_bvalue(name)
    if "adc" in lower:
        return "ADC"
    if "angio" in lower:
        return "angio"
    if "cbf" in lower:
        return "CBF"
    if "m0scan" in lower:
        return "M0"
    if re.search(pattern, lower):
        return re.search(pattern, lower).group(1)
    label = canonicalize_label(other_label(name))
    if label and label != "unknown":
        return label
    return "other"


def other_label(name: str) -> str:
    lower = name.lower()
    if lower.endswith(".nii.gz"):
        stem = name[:-7]
    else:
        stem = Path(name).stem
    token = re.sub(r"[^A-Za-z0-9]+", "", stem.split("_")[-1])
    return token or "unknown"


def canonicalize_label(label: str) -> str:
    normalized = label.lower()
    aliases = {
        "t1w": "T1",
        "t1c": "T1c",
        "t2w": "T2",
        "flair": "FLAIR",
        "pdw": "PDw",
        "adc": "ADC",
        "angio": "angio",
        "cbf": "CBF",
        "m0scan": "M0",
        "m0": "M0",
        "bval": "bval",
        "bvec": "bvec",
    }
    if normalized in aliases:
        return aliases[normalized]
    if normalized.startswith("t") and len(normalized) > 1:
        return normalized[0].upper() + normalized[1:]
    return label


def classify_dwi_bvalue(name: str) -> str:
    match = re.search(r"dwi_bval(\d+)", name.lower())
    if not match:
        return "other_dwi"

    return f"DWI_bval{match.group(1)}"


def _count_sort_key(key: str) -> tuple[int, int | str, str]:
    if key in PREFERRED_SUMMARY_KEYS:
        return (0, PREFERRED_SUMMARY_KEYS.index(key), key)
    match = re.fullmatch(r"DWI_bval(\d+)", key)
    if match:
        return (1, int(match.group(1)), key)
    return (2, key, key)


def _count_archive_members(
    archive: Path,
    pattern: str,
    counter: Counter[str],
    other_counter: Counter[str] | None = None,
    heartbeat: Heartbeat | None = None,
    processed_archives: int = 0,
) -> int:
    try:
        with zipfile.ZipFile(archive, "r") as zf:
            members_seen = 0
            for info in zf.infolist():
                if info.is_dir():
                    continue
                members_seen += 1
                base = Path(info.filename).name
                if base.lower().endswith(ALLOWED_SUFFIXES):
                    category = classify_name(base, pattern)
                    counter[category] += 1
                    if category == "other" and other_counter is not None:
                        other_counter[other_label(base)] += 1
                if heartbeat is not None:
                    heartbeat.maybe_emit(processed_archives, archive, members_seen)
            return members_seen
    except (OSError, zipfile.BadZipFile):
        return 0


def _count_from_archives(
    archives: Iterable[Path],
    pattern: str,
    progress_label: str,
    show_progress: bool,
    heartbeat_seconds: float,
) -> Dict[str, int]:
    counter: Counter[str] = Counter()
    heartbeat = Heartbeat(total_archives=None, interval_seconds=heartbeat_seconds)
    archive_iter = tqdm(
        archives,
        desc=progress_label,
        unit="archive",
        disable=not show_progress,
    )
    last_archive: Path | None = None
    processed_archives = 0
    for index, archive in enumerate(archive_iter, start=1):
        last_archive = archive
        members_seen = _count_archive_members(
            archive,
            pattern,
            counter,
            other_counter=None,
            heartbeat=heartbeat,
            processed_archives=index - 1,
        )
        heartbeat.maybe_emit(index, archive, members_seen)
        processed_archives = index

    if last_archive is not None:
        heartbeat.emit_final(processed_archives, last_archive)

    if not counter:
        return {"other": 0}
    return dict(sorted(counter.items()))


def count_types(
    source: Path,
    pattern: str,
    fallback_unzip: bool = False,
    show_progress: bool = False,
    heartbeat_seconds: float = 60.0,
) -> Dict[str, int]:
    if source.is_file() and source.suffix == ".zip":
        return _count_from_archives(
            [source],
            pattern,
            progress_label="Scanning archive",
            show_progress=show_progress,
            heartbeat_seconds=heartbeat_seconds,
        )

    if source.is_dir():
        label = f"Scanning {source.name or str(source)}"
        return _count_from_archives(
            _iter_archive_paths(source),
            pattern,
            progress_label=label,
            show_progress=show_progress,
            heartbeat_seconds=heartbeat_seconds,
        )

    raise FileNotFoundError(f"Unsupported path: {source}")


def summarize_dataset_roots(
    root: Path,
    pattern: str,
    show_progress: bool = False,
    heartbeat_seconds: float = 60.0,
) -> Dict[str, Dict[str, int]]:
    details = summarize_dataset_details(root, pattern, show_progress=show_progress, heartbeat_seconds=heartbeat_seconds)
    normalized: Dict[str, Dict[str, int]] = {}
    for dataset_name, data in details.items():
        counts = data["counts"]
        if not counts:
            normalized[dataset_name] = {"other": 0}
        else:
            normalized[dataset_name] = dict(sorted(counts.items()))
    return normalized


def summarize_dataset_details(
    root: Path,
    pattern: str,
    show_progress: bool = False,
    heartbeat_seconds: float = 60.0,
) -> Dict[str, Dict[str, Counter[str]]]:
    summaries: Dict[str, Counter[str]] = {}
    other_summaries: Dict[str, Counter[str]] = {}
    heartbeat = Heartbeat(total_archives=None, interval_seconds=heartbeat_seconds)
    archive_iter = tqdm(_iter_archive_paths(root), desc="Scanning archives", unit="archive", disable=not show_progress)
    last_archive: Path | None = None
    processed_archives = 0
    for index, archive in enumerate(archive_iter, start=1):
        last_archive = archive
        relative_parts = archive.relative_to(root).parts
        dataset_name = relative_parts[0] if relative_parts else root.name
        dataset_counter = summaries.setdefault(dataset_name, Counter())
        other_counter = other_summaries.setdefault(dataset_name, Counter())
        members_seen = _count_archive_members(
            archive,
            pattern,
            dataset_counter,
            other_counter=other_counter,
            heartbeat=heartbeat,
            processed_archives=index - 1,
        )
        heartbeat.maybe_emit(index, archive, members_seen)
        processed_archives = index

    if last_archive is not None:
        heartbeat.emit_final(processed_archives, last_archive)

    normalized: Dict[str, Dict[str, Counter[str]]] = {}
    for dataset_name, counter in summaries.items():
        normalized[dataset_name] = {
            "counts": counter,
            "other_breakdown": other_summaries.get(dataset_name, Counter()),
        }
    return normalized


def _normalize_counts(counts: Dict[str, int]) -> Dict[str, int]:
    normalized = {key: int(counts.get(key, 0)) for key in PREFERRED_SUMMARY_KEYS}
    for key in sorted(counts):
        if key not in normalized:
            normalized[key] = int(counts[key])
    return normalized


def _format_counts(counts: Dict[str, int]) -> str:
    ordered_keys = [key for key in PREFERRED_SUMMARY_KEYS if counts.get(key, 0)]
    dynamic_keys = [key for key in counts if key not in PREFERRED_SUMMARY_KEYS and counts.get(key, 0)]
    ordered_keys.extend(sorted(dynamic_keys, key=_count_sort_key))
    return ", ".join(f"{key}={counts[key]}" for key in ordered_keys)


def _top_other_breakdown(counter: Counter[str], limit: int = 5) -> Dict[str, int]:
    return {name: count for name, count in counter.most_common(limit)}


def _build_summary_payload(source: Path, dataset_details: Dict[str, Dict[str, Counter[str]]]) -> Dict[str, object]:
    totals = Counter()
    total_other_breakdown = Counter()
    datasets: List[Dict[str, object]] = []
    for dataset_name, data in dataset_details.items():
        counts = dict(data["counts"])
        normalized = _normalize_counts(counts)
        total_matched = sum(normalized.values())
        totals.update(normalized)
        total_other_breakdown.update(data["other_breakdown"])
        datasets.append(
            {
                "dataset": dataset_name,
                "total": total_matched,
                "counts": normalized,
                "other_breakdown": _top_other_breakdown(data["other_breakdown"]),
            }
        )

    datasets.sort(key=lambda item: item["total"], reverse=True)
    return {
        "source": str(source),
        "datasets_scanned": len(datasets),
        "totals": _normalize_counts(dict(totals)),
        "other_breakdown": _top_other_breakdown(total_other_breakdown, limit=10),
        "datasets": datasets,
    }


def format_compact_summary(payload: Dict[str, object]) -> str:
    totals = payload["totals"]
    other_breakdown = payload.get("other_breakdown", {})
    lines = [
        f"Source: {payload['source']}",
        f"Datasets scanned: {payload['datasets_scanned']}",
        f"Totals: {_format_counts(totals)}",
    ]

    if other_breakdown:
        lines.append("Other breakdown: " + ", ".join(f"{name}={count}" for name, count in other_breakdown.items()))

    lines.append("Datasets:")

    for row in payload["datasets"]:
        counts = row["counts"]
        line = f"  - {row['dataset']}: total={row['total']} ({_format_counts(counts)})"
        row_other_breakdown = row.get("other_breakdown", {})
        if row_other_breakdown:
            line += " other_types=[" + ", ".join(f"{name}={count}" for name, count in row_other_breakdown.items()) + "]"
        lines.append(line)

    if not payload["datasets"]:
        lines.append("  - No datasets with zip archives were found.")

    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    if args.source.is_file() and args.source.suffix == ".zip":
        counts = count_types(
            args.source,
            args.pattern,
            args.fallback_unzip,
            show_progress=True,
            heartbeat_seconds=args.heartbeat_seconds,
        )
        payload = {
            "source": str(args.source),
            "datasets_scanned": 1,
            "totals": _normalize_counts(counts),
            "datasets": [{"dataset": args.source.name, "total": sum(_normalize_counts(counts).values()), "counts": _normalize_counts(counts)}],
        }
    elif args.source.is_dir():
        summaries = summarize_dataset_details(
            args.source,
            args.pattern,
            show_progress=True,
            heartbeat_seconds=args.heartbeat_seconds,
        )
        payload = _build_summary_payload(args.source, summaries)
    else:
        raise FileNotFoundError(f"Unsupported path: {args.source}")

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(format_compact_summary(payload))


if __name__ == "__main__":
    main()
