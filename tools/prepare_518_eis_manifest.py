import argparse
import csv
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "full_eis_manifest.csv"
GROUP_IDS = ("#1", "#2", "#3")

EIS_NAME_RE = re.compile(r"^(?P<sample_no>[3-7])\.(?P<replicate_no>[123])day(?P<day>\d+)-eis\.csv$", re.I)

MANIFEST_FIELDS = [
    "file_path",
    "file_name",
    "group_id",
    "sample_no",
    "replicate_no",
    "sample_label",
    "day",
    "date_folder",
    "mtime",
]


def configure_console() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def eis_csv_files(folder: Path) -> List[Path]:
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() == ".csv" and "eis" in p.name.lower()
    )


def parse_record(path: Path, group_id: str, date_folder: str, file_name: Optional[str] = None) -> Dict[str, str]:
    display_name = file_name or path.name
    match = EIS_NAME_RE.match(display_name)
    if not match:
        raise ValueError(f"Cannot parse EIS filename: {path}")

    sample_no = match.group("sample_no")
    replicate_no = match.group("replicate_no")
    day = int(match.group("day"))
    stat = path.stat()
    return {
        "file_path": str(path.resolve()),
        "file_name": display_name,
        "group_id": group_id,
        "sample_no": sample_no,
        "replicate_no": replicate_no,
        "sample_label": f"{sample_no}.{replicate_no}",
        "day": str(day),
        "date_folder": date_folder,
        "mtime": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
    }


def build_manifest_rows(data_root: Path, virtual_names: Optional[Dict[Path, str]] = None) -> List[Dict[str, str]]:
    rows = []
    bad_files = []
    date_folder = data_root.name
    virtual_names = virtual_names or {}

    for group_id in GROUP_IDS:
        folder = data_root / group_id
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing folder: {folder}")
        for path in eis_csv_files(folder):
            try:
                rows.append(parse_record(path, group_id, date_folder, virtual_names.get(path.resolve())))
            except ValueError:
                bad_files.append(str(path))

    if bad_files:
        raise ValueError("Unparseable EIS CSV files:\n" + "\n".join(bad_files))

    rows.sort(key=lambda r: (int(r["sample_no"]), int(r["replicate_no"]), int(r["day"])))
    return rows


def assert_manifest_integrity(rows: List[Dict[str, str]]) -> None:
    keys = [(row["sample_label"], row["day"]) for row in rows]
    duplicates = [key for key, count in Counter(keys).items() if count > 1]
    if duplicates:
        raise RuntimeError(f"Duplicate sample_label + day records: {duplicates}")

    counts = Counter(row["group_id"] for row in rows)
    print(f"manifest rows: {len(rows)}")
    print(f"group counts: {dict(sorted(counts.items()))}")

    sample_counts = Counter(row["sample_label"] for row in rows)
    print("sample counts:")
    for sample_label in sorted(sample_counts, key=lambda label: (int(label.split('.')[0]), int(label.split('.')[1]))):
        days = [int(row["day"]) for row in rows if row["sample_label"] == sample_label]
        print(f"  {sample_label}: count={sample_counts[sample_label]}, day_min={min(days)}, day_max={max(days)}")


def write_manifest(rows: List[Dict[str, str]], manifest_path: Path, dry_run: bool) -> None:
    print(f"{'[dry-run] ' if dry_run else ''}write manifest: {manifest_path}")
    if dry_run:
        return
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    configure_console()
    parser = argparse.ArgumentParser(description="Prepare the complete #1/#2/#3 EIS CSV manifest.")
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT), help="Path containing #1, #2, and #3")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Output manifest CSV path")
    parser.add_argument("--dry-run", action="store_true", help="Preview renames and manifest stats without writing")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    manifest_path = Path(args.manifest)
    if not data_root.is_absolute():
        data_root = PROJECT_ROOT / data_root
    if not manifest_path.is_absolute():
        manifest_path = PROJECT_ROOT / manifest_path
    data_root = data_root.resolve()
    manifest_path = manifest_path.resolve()

    rows = build_manifest_rows(data_root)
    assert_manifest_integrity(rows)
    write_manifest(rows, manifest_path, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
