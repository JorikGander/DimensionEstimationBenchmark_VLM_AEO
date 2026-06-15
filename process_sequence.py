from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
SEQUENCES_ROOT = PROJECT_ROOT / "sequences"
STREAM_ID = "214-1"
TIMESTAMP_SOURCE = "auto"
FRAME_SAMPLE_RATE_FPS = 5
MAX_ANNOTATION_TIME_DIFFERENCE_S = 0.05
MAX_POSE_TIME_DIFFERENCE_S = 0.05
DELETE_EMPTY_FRAME_IMAGES = True


@dataclass(frozen=True)
class SequencePaths:
    sequence_num: int
    sequence_folder: Path
    raw_data_folder: Path
    video: Path
    bbox_2d: Path
    bbox_3d: Path
    scene_objects: Path
    instances: Path
    trajectory: Path
    frames_folder: Path
    frames_json: Path
    objects_json: Path


def ask_sequence_num() -> int:
    while True:
        value = input("Which sequence number should be processed? ").strip()
        if value.isdigit():
            return int(value)
        print("Please enter a whole number, for example 0.")


def ask_yes_no(question: str, default: bool = False) -> bool:
    suffix = " [Y/n] " if default else " [y/N] "
    while True:
        answer = input(question + suffix).strip().lower()
        if not answer:
            return default
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False
        print("Please answer yes or no.")


def make_paths(sequence_num: int) -> SequencePaths:
    sequence_folder = SEQUENCES_ROOT / f"sequence_{sequence_num}"
    raw_data_folder = sequence_folder / "raw_data"
    return SequencePaths(
        sequence_num=sequence_num,
        sequence_folder=sequence_folder,
        raw_data_folder=raw_data_folder,
        video=raw_data_folder / f"AEO_sequence_{sequence_num}.mp4",
        bbox_2d=raw_data_folder / "2d_bounding_box.csv",
        bbox_3d=raw_data_folder / "3d_bounding_box.csv",
        scene_objects=raw_data_folder / "scene_objects.csv",
        instances=raw_data_folder / "instances.json",
        trajectory=raw_data_folder / "closed_loop_trajectory.csv",
        frames_folder=sequence_folder / "frames",
        frames_json=sequence_folder / "frames.json",
        objects_json=sequence_folder / "objects.json",
    )


def validate_inputs(paths: SequencePaths) -> None:
    required_files = [
        paths.video,
        paths.bbox_2d,
        paths.bbox_3d,
        paths.scene_objects,
        paths.instances,
        paths.trajectory,
    ]
    missing_files = [path for path in required_files if not path.exists()]
    if missing_files:
        lines = ["Missing required raw-data files:"]
        lines.extend(f" - {path}" for path in missing_files)
        raise FileNotFoundError("\n".join(lines))


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: Path, data: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def prepare_output_choices(paths: SequencePaths) -> dict[str, bool]:
    replace = {
        "frames_folder": True,
        "frames_json": True,
        "objects_json": True,
    }

    if paths.frames_folder.exists() and any(paths.frames_folder.glob("frame_*.jpg")):
        replace["frames_folder"] = ask_yes_no(
            f"Existing frame images found in {paths.frames_folder}. Replace them?"
        )

    if paths.frames_json.exists():
        replace["frames_json"] = ask_yes_no(
            f"Existing frames.json found at {paths.frames_json}. Replace it?"
        )

    if paths.objects_json.exists():
        replace["objects_json"] = ask_yes_no(
            f"Existing objects.json found at {paths.objects_json}. Replace it?"
        )

    return replace


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Process AEO sequence data into frames.json and objects.json.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sequence", type=int, help="Sequence number to process.")
    group.add_argument("--all", action="store_true", help="Process every sequence folder under sequences/.")
    parser.add_argument(
        "--replace-existing",
        action="store_true",
        help="Replace existing frame images, frames.json, and objects.json without prompting.",
    )
    return parser.parse_args()


def extract_frames(video_path: Path, output_folder: Path) -> list[dict[str, Any]]:
    try:
        import cv2
    except ImportError as exc:
        ffmpeg_path = shutil.which("ffmpeg")
        if ffmpeg_path is None:
            raise ImportError(
                "OpenCV or ffmpeg is required to extract frames."
            ) from exc
        return extract_frames_with_ffmpeg(video_path, output_folder, ffmpeg_path)

    if output_folder.exists():
        shutil.rmtree(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = video.get(cv2.CAP_PROP_FPS)
    total_frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        video.release()
        raise RuntimeError("Could not read FPS from video.")

    duration_s = total_frame_count / fps
    extracted_frames = []
    sample_interval_s = 1 / FRAME_SAMPLE_RATE_FPS
    timestamp_s = 0.0
    frame_index = 1

    while timestamp_s <= duration_s:
        target_frame_number = round(timestamp_s * fps)
        if target_frame_number >= total_frame_count:
            break

        video.set(cv2.CAP_PROP_POS_FRAMES, target_frame_number)
        success, frame = video.read()
        if not success:
            timestamp_s += sample_interval_s
            continue

        file_name = f"frame_{frame_index:06d}.jpg"
        cv2.imwrite(str(output_folder / file_name), frame)
        extracted_frames.append(
            {
                "frame_index": frame_index,
                "file_name": file_name,
                "relative_timestamp_s": float(timestamp_s),
            }
        )

        frame_index += 1
        timestamp_s += sample_interval_s

    video.release()
    return extracted_frames


def extract_frames_with_ffmpeg(
    video_path: Path, output_folder: Path, ffmpeg_path: str
) -> list[dict[str, Any]]:
    if output_folder.exists():
        shutil.rmtree(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    output_pattern = output_folder / "frame_%06d.jpg"
    command = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-vf",
        f"fps={FRAME_SAMPLE_RATE_FPS}",
        str(output_pattern),
    ]
    subprocess.run(command, check=True)

    frame_paths = sorted(output_folder.glob("frame_*.jpg"))
    if not frame_paths:
        raise RuntimeError(f"No frames were extracted from {video_path}")

    return [
        {
            "frame_index": frame_index,
            "file_name": frame_path.name,
            "relative_timestamp_s": (frame_index - 1) / FRAME_SAMPLE_RATE_FPS,
        }
        for frame_index, frame_path in enumerate(frame_paths, start=1)
    ]


def infer_existing_frames(frames_folder: Path) -> list[dict[str, Any]]:
    frame_paths = sorted(frames_folder.glob("frame_*.jpg"))
    if not frame_paths:
        raise FileNotFoundError(f"No existing frame images found in {frames_folder}")

    frames = []
    for fallback_index, frame_path in enumerate(frame_paths, start=1):
        stem_number = frame_path.stem.removeprefix("frame_")
        frame_index = int(stem_number) if stem_number.isdigit() else fallback_index
        frames.append(
            {
                "frame_index": frame_index,
                "file_name": frame_path.name,
                "relative_timestamp_s": float(frame_index - 1),
            }
        )
    return frames


def get_extracted_frames(paths: SequencePaths, replace_frames_folder: bool) -> list[dict[str, Any]]:
    if replace_frames_folder or not paths.frames_folder.exists():
        return extract_frames(paths.video, paths.frames_folder)
    return infer_existing_frames(paths.frames_folder)


def build_frame_visibility(
    extracted_frames: list[dict[str, Any]],
    bbox_2d: pd.DataFrame,
    sequence_num: int,
    stream_id: str,
) -> dict[str, Any]:
    stream_data = bbox_2d[bbox_2d["stream_id"] == stream_id].copy()
    if stream_data.empty:
        available = sorted(bbox_2d["stream_id"].unique())
        raise ValueError(f"No rows found for stream_id '{stream_id}'. Available streams: {available}")

    first_timestamp_ns = int(stream_data["timestamp[ns]"].min())
    last_timestamp_ns = int(stream_data["timestamp[ns]"].max())
    objects_by_timestamp = (
        stream_data.groupby("timestamp[ns]")["object_uid"]
        .apply(lambda values: sorted(values.astype(int).unique().tolist()))
        .to_dict()
    )
    annotation_timestamps = np.array(sorted(objects_by_timestamp), dtype=np.int64)
    max_annotation_difference_ns = int(MAX_ANNOTATION_TIME_DIFFERENCE_S * 1_000_000_000)

    frames_output = []
    for frame in extracted_frames:
        relative_timestamp_s = float(frame["relative_timestamp_s"])
        timestamp_ns = int(first_timestamp_ns + round(relative_timestamp_s * 1_000_000_000))
        annotation_timestamp_ns, annotation_time_difference_ns = find_nearest_timestamp(
            timestamp_ns, annotation_timestamps
        )
        visible_objects = []
        if annotation_time_difference_ns <= max_annotation_difference_ns:
            visible_objects = objects_by_timestamp[annotation_timestamp_ns]
        frames_output.append(
            {
                "frame_index": int(frame["frame_index"]),
                "file_name": frame["file_name"],
                "relative_timestamp_s": relative_timestamp_s,
                "timestamp_ns": timestamp_ns,
                "annotation_timestamp_ns": annotation_timestamp_ns,
                "annotation_time_difference_s": annotation_time_difference_ns / 1_000_000_000,
                "visible_objects": visible_objects,
            }
        )

    return {
        "sequence_id": f"sequence_{sequence_num}",
        "stream_id": stream_id,
        "first_annotation_timestamp_ns": first_timestamp_ns,
        "last_annotation_timestamp_ns": last_timestamp_ns,
        "annotation_matching_threshold_s": MAX_ANNOTATION_TIME_DIFFERENCE_S,
        "frames": frames_output,
    }


def find_nearest_timestamp(target_timestamp_ns: int, timestamps: np.ndarray) -> tuple[int, int]:
    insertion_index = int(np.searchsorted(timestamps, target_timestamp_ns))
    candidate_indices = []
    if insertion_index < len(timestamps):
        candidate_indices.append(insertion_index)
    if insertion_index > 0:
        candidate_indices.append(insertion_index - 1)

    nearest_index = min(
        candidate_indices,
        key=lambda index: abs(int(timestamps[index]) - target_timestamp_ns),
    )
    nearest_timestamp_ns = int(timestamps[nearest_index])
    return nearest_timestamp_ns, abs(nearest_timestamp_ns - target_timestamp_ns)


def build_object_metadata(
    scene_objects: pd.DataFrame,
    bbox_3d: pd.DataFrame,
    instances: dict[str, Any],
    sequence_num: int,
) -> dict[str, Any]:
    scene_objects_unique = (
        scene_objects.sort_values("object_uid").drop_duplicates(subset=["object_uid"], keep="first")
    )
    bbox_3d_unique = bbox_3d.sort_values("object_uid").drop_duplicates(
        subset=["object_uid"], keep="first"
    )

    scene_by_id = {int(row["object_uid"]): row for _, row in scene_objects_unique.iterrows()}
    bbox_by_id = {int(row["object_uid"]): row for _, row in bbox_3d_unique.iterrows()}
    all_object_ids = sorted(
        set(scene_by_id)
        | set(bbox_by_id)
        | {int(object_id) for object_id in instances.keys()}
    )

    objects_output = {}
    for object_uid in all_object_ids:
        object_key = str(object_uid)
        instance_info = instances.get(object_key, {})
        scene_row = scene_by_id.get(object_uid)
        bbox_row = bbox_by_id.get(object_uid)

        midpoint = None
        if scene_row is not None:
            midpoint = {
                "x": float(scene_row["t_wo_x[m]"]),
                "y": float(scene_row["t_wo_y[m]"]),
                "z": float(scene_row["t_wo_z[m]"]),
            }

        dimensions = None
        if bbox_row is not None:
            dimensions = {
                "width": float(bbox_row["p_local_obj_xmax[m]"] - bbox_row["p_local_obj_xmin[m]"]),
                "height": float(bbox_row["p_local_obj_ymax[m]"] - bbox_row["p_local_obj_ymin[m]"]),
                "depth": float(bbox_row["p_local_obj_zmax[m]"] - bbox_row["p_local_obj_zmin[m]"]),
            }

        objects_output[object_key] = {
            "object_uid": object_uid,
            "category": instance_info.get("category"),
            "category_uid": instance_info.get("category_uid"),
            "instance_name": instance_info.get("instance_name"),
            "dimensions": dimensions,
            "midpoint": midpoint,
        }

    return {"sequence_id": f"sequence_{sequence_num}", "objects": objects_output}


def clean_frames(
    frames_json: dict[str, Any],
    objects_json: dict[str, Any],
    frames_folder: Path,
) -> tuple[dict[str, Any], dict[str, int]]:
    frames = frames_json["frames"]
    objects = objects_json["objects"]
    missing_frame_files = [
        frame["file_name"] for frame in frames if not (frames_folder / frame["file_name"]).exists()
    ]

    empty_frames = [frame for frame in frames if len(frame.get("visible_objects", [])) == 0]
    cleaned_frames = [frame for frame in frames if len(frame.get("visible_objects", [])) > 0]

    deleted_files = 0
    if DELETE_EMPTY_FRAME_IMAGES:
        for frame in empty_frames:
            frame_path = frames_folder / frame["file_name"]
            if frame_path.exists():
                frame_path.unlink()
                deleted_files += 1

    object_ids_in_objects_json = {int(object_id) for object_id in objects.keys()}
    visible_object_ids = set()
    non_integer_object_ids = 0
    unsorted_or_duplicate_frames = 0

    for frame in cleaned_frames:
        original_ids = frame["visible_objects"]
        normalized_ids = []
        for object_id in original_ids:
            try:
                normalized_ids.append(int(object_id))
            except (TypeError, ValueError):
                non_integer_object_ids += 1
        sorted_unique_ids = sorted(set(normalized_ids))
        if original_ids != sorted_unique_ids:
            unsorted_or_duplicate_frames += 1
        frame["visible_objects"] = sorted_unique_ids
        visible_object_ids.update(sorted_unique_ids)

    missing_object_ids = sorted(visible_object_ids - object_ids_in_objects_json)
    if missing_object_ids:
        raise ValueError(
            "Visible object IDs are missing from objects.json: "
            + ", ".join(str(object_id) for object_id in missing_object_ids[:50])
        )
    if non_integer_object_ids:
        raise ValueError(f"Found {non_integer_object_ids} non-integer visible object ID(s).")

    renumbered_files = renumber_cleaned_frame_files(cleaned_frames, frames_folder)

    cleaned_frames_json = dict(frames_json)
    cleaned_frames_json["frames"] = cleaned_frames
    cleaned_frames_json["cleaning"] = {
        "empty_frames_removed": len(empty_frames),
        "original_frame_count": len(frames),
        "cleaned_frame_count": len(cleaned_frames),
        "empty_frame_images_deleted": DELETE_EMPTY_FRAME_IMAGES,
        "empty_frame_image_files_deleted": deleted_files,
        "remaining_frame_files_renumbered": renumbered_files,
    }

    report = {
        "original_frames": len(frames),
        "cleaned_frames": len(cleaned_frames),
        "empty_frames_removed": len(empty_frames),
        "missing_frame_files_before_cleaning": len(missing_frame_files),
        "visible_object_ids_missing_in_objects_json": len(missing_object_ids),
        "frames_with_unsorted_or_duplicate_visible_objects": unsorted_or_duplicate_frames,
        "remaining_frame_files_renumbered": renumbered_files,
    }
    return cleaned_frames_json, report


def renumber_cleaned_frame_files(frames: list[dict[str, Any]], frames_folder: Path) -> int:
    temp_paths = []
    changed_files = 0

    for new_index, frame in enumerate(frames, start=1):
        source_path = frames_folder / frame["file_name"]
        target_name = f"frame_{new_index:06d}.jpg"
        target_path = frames_folder / target_name

        if not source_path.exists():
            raise FileNotFoundError(f"Missing kept frame image: {source_path}")

        temp_path = frames_folder / f".renumber_{new_index:06d}.tmp"
        source_path.replace(temp_path)
        temp_paths.append((temp_path, target_path, frame, target_name, new_index))

    for temp_path, target_path, frame, target_name, new_index in temp_paths:
        if target_path.exists():
            raise FileExistsError(f"Could not renumber frame because target exists: {target_path}")
        temp_path.replace(target_path)
        if frame["file_name"] != target_name or frame["frame_index"] != new_index:
            changed_files += 1
        frame["frame_index"] = new_index
        frame["file_name"] = target_name

    return changed_files


def get_frame_timestamps_ns(frames: list[dict[str, Any]]) -> np.ndarray:
    timestamps = []
    for frame in frames:
        if "timestamp_ns" not in frame:
            raise KeyError("Each frame must contain 'timestamp_ns'.")
        timestamps.append(int(frame["timestamp_ns"]))
    return np.array(timestamps, dtype=np.int64)


def add_timestamp_candidates(trajectory: pd.DataFrame) -> pd.DataFrame:
    trajectory = trajectory.copy()
    if "tracking_timestamp_us" in trajectory.columns:
        trajectory["tracking_timestamp_ns"] = trajectory["tracking_timestamp_us"].astype("int64") * 1000
    if "utc_timestamp_ns" in trajectory.columns:
        trajectory["utc_timestamp_ns"] = trajectory["utc_timestamp_ns"].astype("int64")
    return trajectory


def median_nearest_distance(
    frame_timestamps_ns: np.ndarray, candidate_timestamps_ns: np.ndarray
) -> float:
    candidate_timestamps_ns = np.sort(candidate_timestamps_ns.astype(np.int64))
    positions = np.searchsorted(candidate_timestamps_ns, frame_timestamps_ns)
    positions_left = np.clip(positions - 1, 0, len(candidate_timestamps_ns) - 1)
    positions_right = np.clip(positions, 0, len(candidate_timestamps_ns) - 1)
    left_distances = np.abs(frame_timestamps_ns - candidate_timestamps_ns[positions_left])
    right_distances = np.abs(frame_timestamps_ns - candidate_timestamps_ns[positions_right])
    return float(np.median(np.minimum(left_distances, right_distances)))


def choose_timestamp_column(
    frames: list[dict[str, Any]], trajectory: pd.DataFrame, timestamp_source: str = "auto"
) -> tuple[str, str]:
    frame_timestamps_ns = get_frame_timestamps_ns(frames)
    candidates = {}
    if "tracking_timestamp_ns" in trajectory.columns:
        candidates["tracking_timestamp_us"] = "tracking_timestamp_ns"
    if "utc_timestamp_ns" in trajectory.columns:
        candidates["utc_timestamp_ns"] = "utc_timestamp_ns"

    if not candidates:
        raise ValueError("No supported timestamp columns found in closed_loop_trajectory.csv.")

    if timestamp_source != "auto":
        if timestamp_source not in candidates:
            raise ValueError(
                f"TIMESTAMP_SOURCE='{timestamp_source}' is not available. "
                f"Available options: {sorted(candidates.keys())}"
            )
        return candidates[timestamp_source], timestamp_source

    scores = {
        source_name: median_nearest_distance(
            frame_timestamps_ns, trajectory[column_name].to_numpy(dtype=np.int64)
        )
        for source_name, column_name in candidates.items()
    }
    best_source = min(scores, key=scores.get)
    return candidates[best_source], best_source


def clean_float(value: Any) -> float | None:
    if pd.isna(value):
        return None
    return float(value)


def clean_int(value: Any) -> int | None:
    if pd.isna(value):
        return None
    return int(value)


def pose_from_row(
    row: pd.Series,
    matched_timestamp_ns: int,
    time_difference_ns: int,
    selected_timestamp_source: str,
) -> dict[str, Any]:
    pose = {
        "source": "closed_loop_trajectory.csv",
        "timestamp_source": selected_timestamp_source,
        "matched_timestamp_ns": int(matched_timestamp_ns),
        "time_difference_s": float(time_difference_ns / 1_000_000_000),
        "world_position_device_m": {
            "x": clean_float(row["tx_world_device"]),
            "y": clean_float(row["ty_world_device"]),
            "z": clean_float(row["tz_world_device"]),
        },
        "world_orientation_device_quaternion_xyzw": {
            "x": clean_float(row["qx_world_device"]),
            "y": clean_float(row["qy_world_device"]),
            "z": clean_float(row["qz_world_device"]),
            "w": clean_float(row["qw_world_device"]),
        },
        "device_linear_velocity_m_s": {
            "x": clean_float(row["device_linear_velocity_x_device"]),
            "y": clean_float(row["device_linear_velocity_y_device"]),
            "z": clean_float(row["device_linear_velocity_z_device"]),
        },
        "device_angular_velocity_rad_s": {
            "x": clean_float(row["angular_velocity_x_device"]),
            "y": clean_float(row["angular_velocity_y_device"]),
            "z": clean_float(row["angular_velocity_z_device"]),
        },
        "gravity_world_m_s2": {
            "x": clean_float(row["gravity_x_world"]),
            "y": clean_float(row["gravity_y_world"]),
            "z": clean_float(row["gravity_z_world"]),
        },
        "quality_score": clean_float(row["quality_score"]),
        "geo_available": bool(row["geo_available"]),
    }

    if "tracking_timestamp_us" in row.index:
        pose["tracking_timestamp_us"] = clean_int(row["tracking_timestamp_us"])
    if "utc_timestamp_ns" in row.index:
        pose["utc_timestamp_ns"] = clean_int(row["utc_timestamp_ns"])

    if bool(row.get("geo_available", False)):
        pose["ecef_position_device_m"] = {
            "x": clean_float(row["tx_ecef_device"]),
            "y": clean_float(row["ty_ecef_device"]),
            "z": clean_float(row["tz_ecef_device"]),
        }
        pose["ecef_orientation_device_quaternion_xyzw"] = {
            "x": clean_float(row["qx_ecef_device"]),
            "y": clean_float(row["qy_ecef_device"]),
            "z": clean_float(row["qz_ecef_device"]),
            "w": clean_float(row["qw_ecef_device"]),
        }

    return pose


def add_pose_to_frames(
    frames_json: dict[str, Any],
    trajectory: pd.DataFrame,
    trajectory_timestamp_column: str,
    selected_timestamp_source: str,
    trajectory_path: Path,
    max_time_difference_s: float | None,
) -> dict[str, Any]:
    trajectory_sorted = trajectory.sort_values(trajectory_timestamp_column).reset_index(drop=True)
    trajectory_times = trajectory_sorted[trajectory_timestamp_column].to_numpy(dtype=np.int64)

    output_data = dict(frames_json)
    output_data["trajectory_source"] = str(trajectory_path)
    output_data["trajectory_timestamp_source"] = selected_timestamp_source
    output_data["trajectory_timestamp_column_used"] = trajectory_timestamp_column
    output_data["pose_matching_method"] = "nearest trajectory timestamp"

    output_frames = []
    time_differences_ns = []

    for frame in frames_json["frames"]:
        frame_timestamp_ns = int(frame["timestamp_ns"])
        insert_position = np.searchsorted(trajectory_times, frame_timestamp_ns)
        candidate_indices = []
        if insert_position > 0:
            candidate_indices.append(insert_position - 1)
        if insert_position < len(trajectory_times):
            candidate_indices.append(insert_position)
        if not candidate_indices:
            raise RuntimeError("Could not find a trajectory sample for a frame.")

        best_index = min(
            candidate_indices,
            key=lambda index: abs(int(trajectory_times[index]) - frame_timestamp_ns),
        )
        matched_timestamp_ns = int(trajectory_times[best_index])
        time_difference_ns = abs(matched_timestamp_ns - frame_timestamp_ns)
        time_differences_ns.append(time_difference_ns)

        frame_output = dict(frame)
        frame_output["camera_pose"] = pose_from_row(
            row=trajectory_sorted.iloc[best_index],
            matched_timestamp_ns=matched_timestamp_ns,
            time_difference_ns=time_difference_ns,
            selected_timestamp_source=selected_timestamp_source,
        )
        output_frames.append(frame_output)

    output_data["frames"] = output_frames

    time_differences_s = np.array(time_differences_ns) / 1_000_000_000
    output_data["pose_matching_summary"] = {
        "frames_matched": len(output_frames),
        "max_time_difference_s": float(time_differences_s.max()),
        "median_time_difference_s": float(np.median(time_differences_s)),
        "mean_time_difference_s": float(time_differences_s.mean()),
    }

    if max_time_difference_s is not None:
        too_far_count = int((time_differences_s > max_time_difference_s).sum())
        output_data["pose_matching_summary"]["frames_above_threshold"] = too_far_count
        output_data["pose_matching_summary"]["threshold_s"] = float(max_time_difference_s)
        if too_far_count:
            raise ValueError(
                f"{too_far_count} frame(s) have a nearest camera pose more than "
                f"{max_time_difference_s:.3f} s away."
            )

    return output_data


def create_objects_json(paths: SequencePaths) -> dict[str, Any]:
    scene_objects = pd.read_csv(paths.scene_objects)
    bbox_3d = pd.read_csv(paths.bbox_3d)
    instances = load_json(paths.instances)
    return build_object_metadata(scene_objects, bbox_3d, instances, paths.sequence_num)


def create_frames_json(
    paths: SequencePaths,
    objects_json: dict[str, Any],
    replace_frames_folder: bool,
) -> tuple[dict[str, Any], dict[str, int]]:
    extracted_frames = get_extracted_frames(paths, replace_frames_folder)
    bbox_2d = pd.read_csv(paths.bbox_2d)
    frames_json = build_frame_visibility(extracted_frames, bbox_2d, paths.sequence_num, STREAM_ID)
    cleaned_frames_json, cleaning_report = clean_frames(
        frames_json, objects_json, paths.frames_folder
    )

    trajectory = add_timestamp_candidates(pd.read_csv(paths.trajectory))
    timestamp_column, selected_timestamp_source = choose_timestamp_column(
        cleaned_frames_json["frames"], trajectory, TIMESTAMP_SOURCE
    )
    frames_with_pose_json = add_pose_to_frames(
        frames_json=cleaned_frames_json,
        trajectory=trajectory,
        trajectory_timestamp_column=timestamp_column,
        selected_timestamp_source=selected_timestamp_source,
        trajectory_path=paths.trajectory,
        max_time_difference_s=MAX_POSE_TIME_DIFFERENCE_S,
    )
    return frames_with_pose_json, cleaning_report


def process_sequence(sequence_num: int, replace_existing: bool = False) -> None:
    paths = make_paths(sequence_num)
    validate_inputs(paths)
    replace = (
        {
            "frames_folder": True,
            "frames_json": True,
            "objects_json": True,
        }
        if replace_existing
        else prepare_output_choices(paths)
    )

    if replace["frames_folder"] and not replace["frames_json"]:
        raise ValueError(
            "Frame images were marked for replacement, but frames.json was kept. "
            "Replace frames.json too so the image list stays consistent."
        )

    if replace["objects_json"]:
        objects_json = create_objects_json(paths)
        save_json(paths.objects_json, objects_json)
    else:
        objects_json = load_json(paths.objects_json)

    cleaning_report = None
    if replace["frames_json"]:
        frames_json, cleaning_report = create_frames_json(
            paths, objects_json, replace["frames_folder"]
        )
        save_json(paths.frames_json, frames_json)
    elif not paths.frames_json.exists():
        raise FileNotFoundError(f"frames.json does not exist: {paths.frames_json}")

    frames_count = len(load_json(paths.frames_json)["frames"])
    objects_count = len(load_json(paths.objects_json)["objects"])
    removed = 0 if cleaning_report is None else cleaning_report["empty_frames_removed"]
    print(
        f"Done. sequence_{sequence_num}: {frames_count} frames, "
        f"{objects_count} objects, {removed} empty frames removed."
    )


def available_sequence_numbers() -> list[int]:
    sequence_numbers = []
    for path in SEQUENCES_ROOT.glob("sequence_*"):
        if not path.is_dir():
            continue
        suffix = path.name.removeprefix("sequence_")
        if suffix.isdigit():
            sequence_numbers.append(int(suffix))
    return sorted(sequence_numbers)


def main() -> None:
    args = parse_args()
    if args.all:
        sequence_numbers = available_sequence_numbers()
        if not sequence_numbers:
            raise FileNotFoundError(f"No sequence folders found in {SEQUENCES_ROOT}")
        for sequence_num in sequence_numbers:
            process_sequence(sequence_num, replace_existing=args.replace_existing)
        return

    sequence_num = args.sequence if args.sequence is not None else ask_sequence_num()
    process_sequence(sequence_num, replace_existing=args.replace_existing)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Error: {error}")
        raise SystemExit(1)
