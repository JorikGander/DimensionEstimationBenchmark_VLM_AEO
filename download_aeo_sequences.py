from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parent
SEQUENCES_ROOT = PROJECT_ROOT / "sequences"
DEFAULT_MANIFEST = PROJECT_ROOT.parent / "AEO_download_urls.json"
CHUNK_SIZE = 1024 * 1024

REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
}

GROUP_OUTPUT_FILES = {
    "mps": [
        "mps/slam/closed_loop_trajectory.csv",
        "mps/slam/online_calibration.jsonl",
        "mps/slam/semidense_points.csv.gz",
        "mps/slam/semidense_observations.csv.gz",
    ],
    "main_groundtruth": [
        "2d_bounding_box.csv",
        "3d_bounding_box.csv",
        "instances.json",
        "scene_objects.csv",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download AEO video, MPS, and ground-truth data into sequences/sequence_x/raw_data."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=f"Path to AEO_download_urls.json. Default: {DEFAULT_MANIFEST}",
    )
    parser.add_argument(
        "--sequences",
        nargs="*",
        type=int,
        help="Optional sequence numbers to download. Default: all sequences in the manifest.",
    )
    parser.add_argument(
        "--keep-archives",
        action="store_true",
        help="Keep downloaded zip archives after successful extraction.",
    )
    return parser.parse_args()


def sha1sum(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sequence_number(sequence_key: str) -> int:
    match = re.search(r"seq(\d+)", sequence_key)
    if not match:
        raise ValueError(f"Could not infer sequence number from manifest key: {sequence_key}")
    return int(match.group(1))


def migrate_existing_sequences() -> None:
    SEQUENCES_ROOT.mkdir(exist_ok=True)
    for path in PROJECT_ROOT.glob("sequence_*"):
        if not path.is_dir():
            continue
        destination = SEQUENCES_ROOT / path.name
        if destination.exists():
            print(f"Keeping existing {destination}; top-level {path.name} was not moved.")
            continue
        print(f"Moving {path.name} -> sequences/{path.name}")
        shutil.move(str(path), str(destination))


def download_file(url: str, destination: Path, expected_size: int, expected_sha1: str) -> None:
    if destination.exists():
        actual_size = destination.stat().st_size
        if actual_size == expected_size and sha1sum(destination) == expected_sha1:
            print(f"  ok: {destination.name}")
            return
        print(f"  replacing invalid file: {destination.name}")
        destination.unlink()

    temp_path = destination.with_suffix(destination.suffix + ".part")
    if temp_path.exists():
        temp_path.unlink()

    print(f"  downloading: {destination.name}")
    request = Request(url, headers=REQUEST_HEADERS)
    try:
        with urlopen(request, timeout=60) as response, temp_path.open("wb") as output:
            while True:
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                output.write(chunk)
    except (HTTPError, URLError, TimeoutError) as error:
        if temp_path.exists():
            temp_path.unlink()
        raise RuntimeError(f"Download failed for {destination.name}: {error}") from error

    actual_size = temp_path.stat().st_size
    if actual_size != expected_size:
        temp_path.unlink()
        raise RuntimeError(
            f"Downloaded size mismatch for {destination.name}: expected {expected_size}, got {actual_size}"
        )

    actual_sha1 = sha1sum(temp_path)
    if actual_sha1 != expected_sha1:
        temp_path.unlink()
        raise RuntimeError(
            f"SHA-1 mismatch for {destination.name}: expected {expected_sha1}, got {actual_sha1}"
        )

    temp_path.replace(destination)


def safe_extract(zip_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    destination_root = destination.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            member_path = (destination / member.filename).resolve()
            if destination_root not in [member_path, *member_path.parents]:
                raise RuntimeError(f"Unsafe path in zip archive {zip_path.name}: {member.filename}")
        archive.extractall(destination)


def find_extracted_file(extract_root: Path, expected_relative_path: str) -> Path | None:
    direct_path = extract_root / expected_relative_path
    if direct_path.exists():
        return direct_path

    normalized_tail = Path(expected_relative_path).as_posix()
    for candidate in extract_root.rglob(Path(expected_relative_path).name):
        if candidate.as_posix().endswith(normalized_tail):
            return candidate
    return None


def expected_outputs_exist(raw_data_folder: Path, group_name: str) -> bool:
    return all((raw_data_folder / Path(path).name).exists() for path in GROUP_OUTPUT_FILES[group_name])


def extract_group(zip_path: Path, raw_data_folder: Path, group_name: str) -> None:
    if expected_outputs_exist(raw_data_folder, group_name):
        print(f"  ok: {group_name} already extracted")
        return

    extract_root = raw_data_folder / "_extracted" / group_name
    if extract_root.exists():
        shutil.rmtree(extract_root)

    print(f"  extracting: {zip_path.name}")
    safe_extract(zip_path, extract_root)

    missing = []
    for expected_path in GROUP_OUTPUT_FILES[group_name]:
        source = find_extracted_file(extract_root, expected_path)
        if source is None:
            missing.append(expected_path)
            continue
        shutil.copy2(source, raw_data_folder / Path(expected_path).name)

    shutil.rmtree(extract_root)
    extracted_parent = raw_data_folder / "_extracted"
    if extracted_parent.exists() and not any(extracted_parent.iterdir()):
        extracted_parent.rmdir()

    if missing:
        raise RuntimeError(f"Missing expected files in {zip_path.name}: {', '.join(missing)}")


def download_sequence(sequence_key: str, sequence_data: dict, keep_archives: bool) -> None:
    number = sequence_number(sequence_key)
    sequence_folder = SEQUENCES_ROOT / f"sequence_{number}"
    raw_data_folder = sequence_folder / "raw_data"
    raw_data_folder.mkdir(parents=True, exist_ok=True)

    print(f"sequence_{number}")

    video = sequence_data["video_main_rgb"]
    video_path = raw_data_folder / f"AEO_sequence_{number}.mp4"
    download_file(video["download_url"], video_path, video["file_size_bytes"], video["sha1sum"])

    for group_name in ("mps", "main_groundtruth"):
        group = sequence_data[group_name]
        archive_path = raw_data_folder / group["filename"]
        if not expected_outputs_exist(raw_data_folder, group_name):
            download_file(group["download_url"], archive_path, group["file_size_bytes"], group["sha1sum"])
            extract_group(archive_path, raw_data_folder, group_name)
        else:
            print(f"  ok: {group_name} files")

        if archive_path.exists() and not keep_archives:
            archive_path.unlink()


def main() -> int:
    args = parse_args()
    manifest_path = args.manifest.resolve()
    if not manifest_path.exists():
        print(f"Manifest not found: {manifest_path}", file=sys.stderr)
        return 1

    migrate_existing_sequences()

    with manifest_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    selected = set(args.sequences) if args.sequences is not None else None
    sequences = sorted(
        manifest["sequences"].items(),
        key=lambda item: sequence_number(item[0]),
    )

    for sequence_key, sequence_data in sequences:
        number = sequence_number(sequence_key)
        if selected is not None and number not in selected:
            continue
        download_sequence(sequence_key, sequence_data, args.keep_archives)

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
