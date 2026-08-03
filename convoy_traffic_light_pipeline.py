from __future__ import annotations

"""
Mapping driven traffic light annotation for cyclist convoy events.

This is a production pipeline, not a model comparison script.

Inputs
------
1. mapping.csv
2. data/cyclist_crossing_sequences.csv
3. YOLO detector CSV files configured through common.get_configs("data")
4. Clean source videos configured through common.get_configs("videos")

Processing
----------
1. Keep only convoy events whose mapping_id and source_video_id occur in mapping.csv.
2. Group nearby convoy events from the same detector segment into one approach.
3. Analyse an extended window before the first crossing so the controlling signal
   can be identified even when it later leaves the dashcam view.
4. Build YOLO traffic light tracks from class 9 detections.
5. Use Gemma E4B once per approach to select the signal controlling the ego car
   and classify the state for each convoy.
6. If YOLO missed the controlling signal, run one E4B full scene fallback.
7. Load Gemma 12B only after E4B has been released, and only for unresolved
   approaches.
8. Write one row per convoy and aggregate convoy and cyclist counts by signal state.

No command line parser is used. Project settings are read from common.py and the
constants below.
"""

import ast
import csv
import gc
import json
import math
import os
import re
import statistics
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Optional

import cv2
from PIL import Image, ImageDraw, ImageFont

import common
from utils.source_video import build_source_video_provider


# =============================================================================
# SETTINGS
# =============================================================================

PROJECT_ROOT = Path.cwd()

MAPPING_CSV = Path(str(common.get_configs("mapping")))
SEQUENCE_CSV = Path("data/cyclist_crossing_sequences.csv")

OUTPUT_DIRECTORY = Path("data/convoy_traffic_light_gemma")
RESULT_CSV = OUTPUT_DIRECTORY / "convoy_traffic_light_results.csv"
SUMMARY_CSV = OUTPUT_DIRECTORY / "convoy_traffic_light_summary.csv"
APPROACH_JSONL = OUTPUT_DIRECTORY / "approach_results.jsonl"

E4B_MODEL_ID = "google/gemma-4-E4B-it"
MODEL_12B_ID = "google/gemma-4-12B-it"
HF_TOKEN_ENVIRONMENT_VARIABLE = "HF_TOKEN"

# Analyse enough of the approach to see a signal that disappears near the car.
PRE_CROSSING_CONTEXT_SECONDS = 12.0
POST_CROSSING_CONTEXT_SECONDS = 2.0

# Nearby convoy events are analysed together and share one relevance decision.
APPROACH_GROUP_MAX_GAP_SECONDS = 8.0
APPROACH_GROUP_MAX_SPAN_SECONDS = 24.0

MAX_STORYBOARD_FRAMES = 10
STORYBOARD_COLUMNS = 5
DETAIL_FRAME_COUNT = 4

TRAFFIC_LIGHT_YOLO_CLASS = 9
DETECTOR_FRAME_COUNT_BASE = int(
    common.get_configs("detector_frame_count_base") or 1
)
MAX_CANDIDATES = 8
MIN_TRACK_OBSERVATIONS = 2
CANDIDATE_TEMPORAL_CROPS = 4
CROP_EXPANSION = 3.2

E4B_IMAGE_TOKEN_BUDGET = 720
MODEL_12B_IMAGE_TOKEN_BUDGET = 820
MAX_NEW_TOKENS = 1200

MIN_RELEVANCE_CONFIDENCE = 0.65
MIN_STATE_CONFIDENCE = 0.65

USE_E4B_FULL_SCENE_FALLBACK = True
USE_12B_FOR_UNRESOLVED = True

DOWNLOAD_MISSING_SOURCE_VIDEOS = True
FTP_READ_TIMEOUT_SECONDS = 300
FTP_DOWNLOAD_ATTEMPTS = 3
FTP_RETRY_WAIT_SECONDS = 10

# Existing rows are preserved and replaced by sequence_id when reprocessed.
RESUME_FROM_EXISTING_RESULTS = True

# Optional small test set. Empty means every mapping entry with a convoy event.
ONLY_VIDEO_IDS: set[str] = set()
MAX_APPROACHES: Optional[int] = None

CUDA_MODEL_DTYPE = "bfloat16"
CUDA_MEMORY_RESERVE_GIB = 1.0
CUDA_OFFLOAD_DIRECTORY = Path(".gemma4_cuda_offload")

VALID_STATES = {
    "red",
    "yellow",
    "red_yellow",
    "green",
    "off",
    "unknown",
}
VALID_DECISIONS = {
    "confident",
    "uncertain",
    "no_relevant_signal",
    "insufficient_resolution",
    "error",
}


# =============================================================================
# DATA TYPES
# =============================================================================


@dataclass(frozen=True)
class MappingEntry:
    mapping_id: str
    source_video_id: str
    city: str
    state: str
    country: str
    iso3: str


@dataclass(frozen=True)
class ConvoyEvent:
    sequence_id: str
    mapping_id: str
    source_video_id: str
    video_key: str
    csv_path: str
    cyclist_count: int
    detector_fps: float
    segment_start_seconds: float
    local_event_start_seconds: float
    local_event_end_seconds: float
    source_event_start_seconds: float
    source_event_end_seconds: float
    direction: str
    city: str
    state: str
    country: str
    iso3: str


@dataclass
class Approach:
    approach_id: str
    mapping_id: str
    source_video_id: str
    video_key: str
    csv_path: str
    events: list[ConvoyEvent]
    source_start_seconds: float
    source_end_seconds: float


@dataclass(frozen=True)
class DetectorSegment:
    path: Path
    source_video_id: str
    segment_start_seconds: float
    detector_fps: float
    csv_frame_base: int
    local_start_frame: int
    local_end_frame: int


@dataclass(frozen=True)
class Observation:
    frame_count: int
    source_seconds: float
    centre_x: float
    centre_y: float
    width: float
    height: float
    confidence: float
    track_id: str

    @property
    def box(self) -> tuple[float, float, float, float]:
        return (
            clamp(self.centre_x - self.width / 2.0, 0.0, 1.0),
            clamp(self.centre_y - self.height / 2.0, 0.0, 1.0),
            clamp(self.centre_x + self.width / 2.0, 0.0, 1.0),
            clamp(self.centre_y + self.height / 2.0, 0.0, 1.0),
        )


@dataclass
class Candidate:
    candidate_id: str
    track_id: str
    centre_x: float
    centre_y: float
    width: float
    height: float
    observation_count: int
    mean_confidence: float
    observations: list[Observation] = field(default_factory=list)

    @property
    def box(self) -> tuple[float, float, float, float]:
        width = max(self.width, 0.008)
        height = max(self.height, 0.015)
        return (
            clamp(self.centre_x - width / 2.0, 0.0, 1.0),
            clamp(self.centre_y - height / 2.0, 0.0, 1.0),
            clamp(self.centre_x + width / 2.0, 0.0, 1.0),
            clamp(self.centre_y + height / 2.0, 0.0, 1.0),
        )

    def nearest_observation(self, source_seconds: float) -> Optional[Observation]:
        if not self.observations:
            return None
        return min(
            self.observations,
            key=lambda item: abs(item.source_seconds - source_seconds),
        )


@dataclass
class Evidence:
    approach: Approach
    source_video: Path
    detector_csv: Optional[Path]
    candidates: list[Candidate]
    storyboard_path: Path
    detail_board_path: Path
    candidate_board_path: Optional[Path]
    frame_times: list[float]


@dataclass
class ApproachPrediction:
    approach_id: str
    method: str
    model_id: str
    decision: str
    candidate_source: str
    relevant_candidate_id: Optional[str]
    relevant_box_2d: Optional[list[float]]
    ego_manoeuvre: str
    relevance_confidence: float
    last_visible_state: str
    last_visible_offset_seconds: Optional[float]
    evidence: str
    convoy_states: dict[str, dict[str, Any]]
    raw_response: str
    runtime_device: str = "unknown"
    model_load_mode: str = "unknown"


# =============================================================================
# BASIC HELPERS
# =============================================================================


class ConsoleLogger:
    @staticmethod
    def info(message: str) -> None:
        print(f"  {message}")

    @staticmethod
    def warning(message: str) -> None:
        print(f"  Warning: {message}")

    @staticmethod
    def error(message: str) -> None:
        print(f"  Error: {message}")


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def finite_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def finite_int(value: Any, default: Optional[int] = None) -> Optional[int]:
    number = finite_float(value)
    return int(round(number)) if number is not None else default


def bool_value(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return default


def normalise_path(path: Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def as_path_list(value: Any) -> list[Path]:
    if value is None:
        return []
    values = value if isinstance(value, (list, tuple, set)) else [value]
    return [
        normalise_path(Path(str(item)))
        for item in values
        if str(item or "").strip()
    ]


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            serialised = {
                key: (
                    json.dumps(value, ensure_ascii=False)
                    if isinstance(value, (dict, list, tuple))
                    else value
                )
                for key, value in row.items()
            }
            writer.writerow(serialised)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def parse_videos_cell(value: Any) -> list[str]:
    text = str(value or "").strip()
    if not text or text.lower() in {"none", "nan", "null", "[]"}:
        return []

    try:
        parsed = ast.literal_eval(text)
    except Exception:
        parsed = None

    if isinstance(parsed, list):
        return [
            str(item).strip()
            for item in parsed
            if str(item).strip()
        ]

    text = text.strip().strip('"').strip("'")
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]

    return [
        part.strip().strip('"').strip("'")
        for part in text.split(",")
        if part.strip()
    ]


def parse_video_key(video_key: str) -> tuple[str, float, float]:
    try:
        source_id, start_text, fps_text = str(video_key).rsplit("_", 2)
        start_seconds = float(start_text)
        fps = float(fps_text)
    except Exception as exc:
        raise ValueError(
            f"Invalid video_key {video_key!r}; expected videoId_start_fps"
        ) from exc

    if not source_id or fps <= 0:
        raise ValueError(f"Invalid video_key: {video_key!r}")
    return source_id, start_seconds, fps


def first_json_object(text: str) -> dict[str, Any]:
    cleaned = str(text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    if start < 0:
        return {}

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(cleaned)):
        character = cleaned[index]
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue

        if character == '"':
            in_string = True
        elif character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                fragment = cleaned[start : index + 1]
                try:
                    parsed = json.loads(fragment)
                    return parsed if isinstance(parsed, dict) else {}
                except json.JSONDecodeError:
                    return {}
    return {}


# =============================================================================
# MAPPING AND CONVOY INPUT
# =============================================================================


def load_mapping_entries(path: Path) -> dict[tuple[str, str], MappingEntry]:
    path = normalise_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Mapping CSV not found: {path}")

    entries: dict[tuple[str, str], MappingEntry] = {}
    for row in read_csv_rows(path):
        mapping_id = str(row.get("id", "") or "").strip()
        for video_id in parse_videos_cell(row.get("videos")):
            if ONLY_VIDEO_IDS and video_id not in ONLY_VIDEO_IDS:
                continue
            entry = MappingEntry(
                mapping_id=mapping_id,
                source_video_id=video_id,
                city=str(row.get("city", row.get("locality", "")) or ""),
                state=str(row.get("state", "") or ""),
                country=str(row.get("country", "") or ""),
                iso3=str(row.get("iso3", "") or ""),
            )
            entries[(mapping_id, video_id)] = entry
    return entries


def event_local_window(row: dict[str, str], detector_fps: float) -> tuple[float, float]:
    first_crossing = finite_float(row.get("first_crossing_seconds"), 0.0) or 0.0
    last_crossing = finite_float(row.get("last_crossing_seconds"), first_crossing)
    if last_crossing is None:
        last_crossing = first_crossing

    road_start_frame = finite_float(row.get("road_occupancy_start_frame"))
    road_end_frame = finite_float(row.get("road_occupancy_end_frame"))

    start_seconds = first_crossing
    end_seconds = max(first_crossing, last_crossing)

    if road_start_frame is not None:
        start_seconds = min(start_seconds, road_start_frame / detector_fps)
    if road_end_frame is not None:
        end_seconds = max(end_seconds, road_end_frame / detector_fps)

    return max(0.0, start_seconds), max(start_seconds, end_seconds)


def load_convoy_events(
    sequence_path: Path,
    mapping_entries: dict[tuple[str, str], MappingEntry],
) -> list[ConvoyEvent]:
    sequence_path = normalise_path(sequence_path)
    if not sequence_path.is_file():
        raise FileNotFoundError(
            f"Confirmed convoy CSV not found: {sequence_path}\n"
            "Run analysis.py first to create data/cyclist_crossing_sequences.csv."
        )

    required = {
        "sequence_id",
        "mapping_id",
        "source_video_id",
        "video_key",
        "cyclist_count",
        "first_crossing_seconds",
        "last_crossing_seconds",
    }
    rows = read_csv_rows(sequence_path)
    if rows:
        missing = required - set(rows[0])
        if missing:
            raise ValueError(
                f"{sequence_path} is missing columns: {sorted(missing)}"
            )

    events: list[ConvoyEvent] = []
    for row in rows:
        mapping_id = str(row.get("mapping_id", "") or "").strip()
        source_video_id = str(row.get("source_video_id", "") or "").strip()
        entry = mapping_entries.get((mapping_id, source_video_id))
        if entry is None:
            continue

        video_key = str(row.get("video_key", "") or "").strip()
        parsed_source_id, segment_start_seconds, detector_fps = parse_video_key(
            video_key
        )
        if parsed_source_id != source_video_id:
            print(
                f"Skipping {row.get('sequence_id')}: video_key source "
                f"{parsed_source_id!r} differs from {source_video_id!r}"
            )
            continue

        local_start, local_end = event_local_window(row, detector_fps)
        events.append(
            ConvoyEvent(
                sequence_id=str(row.get("sequence_id", "") or "").strip(),
                mapping_id=mapping_id,
                source_video_id=source_video_id,
                video_key=video_key,
                csv_path=str(row.get("csv_path", "") or ""),
                cyclist_count=max(
                    1,
                    finite_int(row.get("cyclist_count"), 1) or 1,
                ),
                detector_fps=detector_fps,
                segment_start_seconds=segment_start_seconds,
                local_event_start_seconds=local_start,
                local_event_end_seconds=local_end,
                source_event_start_seconds=segment_start_seconds + local_start,
                source_event_end_seconds=segment_start_seconds + local_end,
                direction=str(row.get("direction", "unknown") or "unknown"),
                city=entry.city,
                state=entry.state,
                country=entry.country,
                iso3=entry.iso3,
            )
        )

    events.sort(
        key=lambda item: (
            item.mapping_id,
            item.source_video_id,
            item.video_key,
            item.source_event_start_seconds,
            item.sequence_id,
        )
    )
    return events


def group_approaches(events: list[ConvoyEvent]) -> list[Approach]:
    grouped: list[Approach] = []
    partitions: dict[tuple[str, str, str], list[ConvoyEvent]] = {}

    for event in events:
        key = (event.mapping_id, event.source_video_id, event.video_key)
        partitions.setdefault(key, []).append(event)

    for (mapping_id, source_id, video_key), partition in partitions.items():
        partition.sort(key=lambda item: item.source_event_start_seconds)
        runs: list[list[ConvoyEvent]] = []
        current: list[ConvoyEvent] = []

        for event in partition:
            if not current:
                current = [event]
                continue

            previous_end = max(item.source_event_end_seconds for item in current)
            proposed_start = current[0].source_event_start_seconds
            proposed_end = max(previous_end, event.source_event_end_seconds)
            gap = event.source_event_start_seconds - previous_end
            span = proposed_end - proposed_start

            if (
                gap <= APPROACH_GROUP_MAX_GAP_SECONDS
                and span <= APPROACH_GROUP_MAX_SPAN_SECONDS
            ):
                current.append(event)
            else:
                runs.append(current)
                current = [event]

        if current:
            runs.append(current)

        for index, run in enumerate(runs, start=1):
            source_start = max(
                0.0,
                min(item.source_event_start_seconds for item in run)
                - PRE_CROSSING_CONTEXT_SECONDS,
            )
            source_end = (
                max(item.source_event_end_seconds for item in run)
                + POST_CROSSING_CONTEXT_SECONDS
            )
            grouped.append(
                Approach(
                    approach_id=(
                        f"m{mapping_id}__{video_key}__approach_{index:03d}"
                    ),
                    mapping_id=mapping_id,
                    source_video_id=source_id,
                    video_key=video_key,
                    csv_path=run[0].csv_path,
                    events=run,
                    source_start_seconds=source_start,
                    source_end_seconds=source_end,
                )
            )

    grouped.sort(
        key=lambda item: (
            item.mapping_id,
            item.source_video_id,
            item.source_start_seconds,
        )
    )
    return grouped


# =============================================================================
# SOURCE VIDEO AND DETECTOR DATA
# =============================================================================


def build_video_provider() -> Any:
    roots = as_path_list(common.get_configs("videos"))
    provider = build_source_video_provider(
        [str(path) for path in roots],
        download_enabled=DOWNLOAD_MISSING_SOURCE_VIDEOS,
        logger=ConsoleLogger(),
    )
    provider.settings = replace(
        provider.settings,
        timeout_seconds=FTP_READ_TIMEOUT_SECONDS,
    )
    return provider


def resolve_source_video(
    source_video_id: str,
    provider: Any,
    cache: dict[str, Path],
) -> Path:
    cached = cache.get(source_video_id)
    if cached is not None and cached.is_file():
        return cached

    local_path = provider.find_local(source_video_id)
    if not local_path and DOWNLOAD_MISSING_SOURCE_VIDEOS:
        for attempt in range(1, FTP_DOWNLOAD_ATTEMPTS + 1):
            print(
                f"  Downloading {source_video_id}.mp4, "
                f"attempt {attempt}/{FTP_DOWNLOAD_ATTEMPTS}"
            )
            local_path = provider.download(source_video_id)
            if local_path:
                break
            if attempt < FTP_DOWNLOAD_ATTEMPTS:
                time.sleep(FTP_RETRY_WAIT_SECONDS)

    if not local_path:
        raise FileNotFoundError(
            f"Clean source video {source_video_id}.mp4 was not found or downloaded"
        )

    path = Path(local_path)
    cache[source_video_id] = path
    return path


def video_metadata(path: Path) -> tuple[float, int, int, int]:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()

    if not math.isfinite(fps) or fps <= 0 or frame_count <= 0:
        raise ValueError(f"Invalid video metadata: {path}")
    return fps, frame_count, width, height


def resolve_detector_csv(approach: Approach, data_roots: list[Path]) -> Optional[Path]:
    configured = Path(approach.csv_path).expanduser()
    if configured.is_file():
        return configured

    basename = configured.name or f"{approach.video_key}.csv"
    for root in data_roots:
        direct = root / basename
        if direct.is_file():
            return direct

    for root in data_roots:
        if not root.exists():
            continue
        matches = list(root.rglob(f"{approach.video_key}.csv"))
        if matches:
            return matches[0]

    return None


def detector_column(row: dict[str, str], names: Iterable[str]) -> str:
    lower_map = {str(key).lower(): key for key in row}
    for name in names:
        key = lower_map.get(str(name).lower())
        if key is not None:
            return str(row.get(key, "") or "")
    return ""


def make_detector_segment(
    approach: Approach,
    detector_csv: Path,
) -> DetectorSegment:
    _, segment_start_seconds, detector_fps = parse_video_key(approach.video_key)
    local_start = int(
        math.floor(
            (approach.source_start_seconds - segment_start_seconds)
            * detector_fps
        )
    ) + DETECTOR_FRAME_COUNT_BASE
    local_end = int(
        math.ceil(
            (approach.source_end_seconds - segment_start_seconds)
            * detector_fps
        )
    ) + DETECTOR_FRAME_COUNT_BASE

    return DetectorSegment(
        path=detector_csv,
        source_video_id=approach.source_video_id,
        segment_start_seconds=segment_start_seconds,
        detector_fps=detector_fps,
        csv_frame_base=DETECTOR_FRAME_COUNT_BASE,
        local_start_frame=max(DETECTOR_FRAME_COUNT_BASE, local_start),
        local_end_frame=max(DETECTOR_FRAME_COUNT_BASE, local_end),
    )


def yolo_observations(segment: DetectorSegment) -> list[Observation]:
    observations: list[Observation] = []
    with segment.path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            frame_count = finite_int(
                detector_column(
                    row,
                    ["frame-count", "frame_count", "frame"],
                )
            )
            if (
                frame_count is None
                or frame_count < segment.local_start_frame
                or frame_count > segment.local_end_frame
            ):
                continue

            class_id = finite_int(
                detector_column(
                    row,
                    ["yolo-id", "yolo_id", "class", "class_id"],
                )
            )
            if class_id != TRAFFIC_LIGHT_YOLO_CLASS:
                continue

            centre_x = finite_float(
                detector_column(
                    row,
                    ["x-center", "x_center", "centre_x"],
                )
            )
            centre_y = finite_float(
                detector_column(
                    row,
                    ["y-center", "y_center", "centre_y"],
                )
            )
            width = finite_float(detector_column(row, ["width", "w"]))
            height = finite_float(detector_column(row, ["height", "h"]))
            confidence = finite_float(
                detector_column(row, ["confidence", "conf"]),
                0.0,
            ) or 0.0
            track_id = detector_column(
                row,
                ["unique-id", "unique_id", "track_id"],
            ).strip()

            if (
                centre_x is None
                or centre_y is None
                or width is None
                or height is None
                or width <= 0
                or height <= 0
                or not 0.0 <= centre_x <= 1.0
                or not 0.0 <= centre_y <= 1.0
            ):
                continue

            source_seconds = segment.segment_start_seconds + (
                frame_count - segment.csv_frame_base
            ) / segment.detector_fps

            observations.append(
                Observation(
                    frame_count=frame_count,
                    source_seconds=source_seconds,
                    centre_x=centre_x,
                    centre_y=centre_y,
                    width=width,
                    height=height,
                    confidence=confidence,
                    track_id=track_id,
                )
            )
    return observations


# =============================================================================
# TRAFFIC LIGHT TRACKS
# =============================================================================


def spatial_distance(
    observation: Observation,
    cluster: list[Observation],
) -> float:
    centre_x = statistics.median(item.centre_x for item in cluster)
    centre_y = statistics.median(item.centre_y for item in cluster)
    return math.hypot(
        observation.centre_x - centre_x,
        observation.centre_y - centre_y,
    )


def cluster_untracked_observations(
    observations: list[Observation],
) -> list[list[Observation]]:
    clusters: list[list[Observation]] = []

    for observation in sorted(
        observations,
        key=lambda item: item.source_seconds,
    ):
        best_index: Optional[int] = None
        best_distance = float("inf")

        for index, cluster in enumerate(clusters):
            last_time = max(item.source_seconds for item in cluster)
            if observation.source_seconds - last_time > 2.0:
                continue

            median_width = statistics.median(item.width for item in cluster)
            median_height = statistics.median(item.height for item in cluster)
            allowed = max(
                0.035,
                2.5
                * max(
                    observation.width,
                    observation.height,
                    median_width,
                    median_height,
                ),
            )
            distance = spatial_distance(observation, cluster)
            if distance <= allowed and distance < best_distance:
                best_index = index
                best_distance = distance

        if best_index is None:
            clusters.append([observation])
        else:
            clusters[best_index].append(observation)

    return clusters


def make_candidates(observations: list[Observation]) -> list[Candidate]:
    if not observations:
        return []

    by_track: dict[str, list[Observation]] = {}
    untracked: list[Observation] = []

    for observation in observations:
        if observation.track_id and observation.track_id not in {"-1", "unknown"}:
            by_track.setdefault(observation.track_id, []).append(observation)
        else:
            untracked.append(observation)

    for index, cluster in enumerate(
        cluster_untracked_observations(untracked),
        start=1,
    ):
        by_track[f"spatial_{index}"] = cluster

    summaries: list[dict[str, Any]] = []
    for track_id, track in by_track.items():
        best_by_frame: dict[int, Observation] = {}
        for observation in track:
            previous = best_by_frame.get(observation.frame_count)
            if previous is None or observation.confidence > previous.confidence:
                best_by_frame[observation.frame_count] = observation

        track = sorted(
            best_by_frame.values(),
            key=lambda item: item.source_seconds,
        )
        if not track:
            continue

        summaries.append(
            {
                "track_id": track_id,
                "centre_x": statistics.median(
                    item.centre_x for item in track
                ),
                "centre_y": statistics.median(
                    item.centre_y for item in track
                ),
                "width": statistics.median(item.width for item in track),
                "height": statistics.median(item.height for item in track),
                "observation_count": len(track),
                "mean_confidence": statistics.fmean(
                    item.confidence for item in track
                ),
                "observations": track,
            }
        )

    supported = [
        item
        for item in summaries
        if item["observation_count"] >= MIN_TRACK_OBSERVATIONS
    ]
    if supported:
        summaries = supported

    summaries.sort(
        key=lambda item: (
            item["observation_count"],
            item["mean_confidence"],
            item["width"] * item["height"],
        ),
        reverse=True,
    )
    summaries = summaries[:MAX_CANDIDATES]

    summaries.sort(
        key=lambda item: (
            round(item["centre_y"] / 0.12),
            item["centre_x"],
        )
    )

    return [
        Candidate(candidate_id=f"TL{index}", **summary)
        for index, summary in enumerate(summaries, start=1)
    ]


# =============================================================================
# EVIDENCE IMAGES
# =============================================================================


def font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def to_pil(frame: Any) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def fit(image: Image.Image, width: int, height: int) -> Image.Image:
    resized = image.copy()
    resized.thumbnail((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), "white")
    canvas.paste(
        resized,
        ((width - resized.width) // 2, (height - resized.height) // 2),
    )
    return canvas


def read_frames_at_times(
    video: Path,
    times: list[float],
) -> tuple[list[Any], list[float]]:
    frames: list[Any] = []
    accepted: list[float] = []
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {video}")
        for timestamp in times:
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
            ok, frame = capture.read()
            if ok and frame is not None:
                frames.append(frame)
                accepted.append(timestamp)
    finally:
        capture.release()

    if not frames:
        raise ValueError(f"No readable frames were found in {video}")
    return frames, accepted


def select_storyboard_times(approach: Approach, duration: float) -> list[float]:
    first_start = min(
        event.source_event_start_seconds
        for event in approach.events
    )
    last_end = max(
        event.source_event_end_seconds
        for event in approach.events
    )

    times = [
        approach.source_start_seconds,
        max(approach.source_start_seconds, first_start - 9.0),
        max(approach.source_start_seconds, first_start - 6.0),
        max(approach.source_start_seconds, first_start - 4.0),
        max(approach.source_start_seconds, first_start - 2.0),
        max(approach.source_start_seconds, first_start - 0.5),
    ]

    for event in approach.events:
        times.extend(
            [
                event.source_event_start_seconds,
                (
                    event.source_event_start_seconds
                    + event.source_event_end_seconds
                )
                / 2.0,
                event.source_event_end_seconds,
            ]
        )

    times.extend(
        [
            min(approach.source_end_seconds, last_end + 1.0),
            approach.source_end_seconds,
        ]
    )

    unique = sorted(
        {
            round(clamp(value, 0.0, max(0.0, duration - 0.01)), 3)
            for value in times
        }
    )

    if len(unique) <= MAX_STORYBOARD_FRAMES:
        return unique

    # Preserve early approach frames and all crossing anchors, then fill evenly.
    important = {
        round(approach.source_start_seconds, 3),
        round(first_start - 6.0, 3),
        round(first_start - 2.0, 3),
        round(first_start, 3),
        round(last_end, 3),
        round(approach.source_end_seconds, 3),
    }
    selected = [
        value
        for value in unique
        if round(value, 3) in important
    ]
    selected = list(dict.fromkeys(selected))

    remaining = [
        value
        for value in unique
        if value not in selected
    ]
    while len(selected) < MAX_STORYBOARD_FRAMES and remaining:
        if len(selected) == 0:
            selected.append(remaining.pop(len(remaining) // 2))
            continue
        best = max(
            remaining,
            key=lambda value: min(abs(value - chosen) for chosen in selected),
        )
        selected.append(best)
        remaining.remove(best)

    return sorted(selected[:MAX_STORYBOARD_FRAMES])


def event_labels(approach: Approach, timestamp: float) -> str:
    labels: list[str] = []
    for event in approach.events:
        if (
            event.source_event_start_seconds - 0.15
            <= timestamp
            <= event.source_event_end_seconds + 0.15
        ):
            labels.append(event.sequence_id)
    return ", ".join(labels)


def make_storyboard(
    approach: Approach,
    frames: list[Any],
    times: list[float],
    output: Path,
) -> Path:
    columns = min(STORYBOARD_COLUMNS, max(1, len(frames)))
    rows = math.ceil(len(frames) / columns)
    tile_width = 600
    tile_height = 338
    caption_height = 72
    gap = 8

    board = Image.new(
        "RGB",
        (
            columns * tile_width + (columns - 1) * gap,
            rows * (tile_height + caption_height) + (rows - 1) * gap,
        ),
        "white",
    )
    draw = ImageDraw.Draw(board)
    first_crossing = min(
        event.source_event_start_seconds
        for event in approach.events
    )

    for index, (frame, timestamp) in enumerate(zip(frames, times)):
        row = index // columns
        column = index % columns
        x = column * (tile_width + gap)
        y = row * (tile_height + caption_height + gap)

        board.paste(
            fit(to_pil(frame), tile_width, tile_height),
            (x, y),
        )
        offset = timestamp - first_crossing
        label = event_labels(approach, timestamp)
        caption = (
            f"Frame {index + 1} | source {timestamp:.2f} s | "
            f"offset {offset:+.2f} s"
        )
        if label:
            caption += f"\ncyclist crossing: {label}"
        draw.multiline_text(
            (x + 8, y + tile_height + 5),
            caption,
            fill="black",
            font=font(19),
            spacing=2,
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    board.save(output, quality=95)
    return output


def detail_times(approach: Approach, duration: float) -> list[float]:
    first_crossing = min(
        event.source_event_start_seconds
        for event in approach.events
    )
    offsets = (-10.0, -7.0, -4.0, -1.5)
    return [
        clamp(first_crossing + offset, 0.0, max(0.0, duration - 0.01))
        for offset in offsets[:DETAIL_FRAME_COUNT]
    ]


def make_detail_board(
    approach: Approach,
    video: Path,
    duration: float,
    output: Path,
) -> Path:
    times = detail_times(approach, duration)
    frames, accepted = read_frames_at_times(video, times)
    tile_width = 960
    tile_height = 540
    caption_height = 58
    columns = 2
    rows = math.ceil(len(frames) / columns)

    board = Image.new(
        "RGB",
        (columns * tile_width, rows * (tile_height + caption_height)),
        "white",
    )
    draw = ImageDraw.Draw(board)
    first_crossing = min(
        event.source_event_start_seconds
        for event in approach.events
    )

    for index, (frame, timestamp) in enumerate(zip(frames, accepted)):
        x = (index % columns) * tile_width
        y = (index // columns) * (tile_height + caption_height)
        board.paste(fit(to_pil(frame), tile_width, tile_height), (x, y))
        draw.text(
            (x + 10, y + tile_height + 10),
            (
                f"source {timestamp:.2f} s | "
                f"offset {timestamp - first_crossing:+.2f} s"
            ),
            fill="black",
            font=font(23),
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    board.save(output, quality=95)
    return output


def normalised_box_to_pixels(
    box: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return (
        int(round(clamp(x1, 0.0, 1.0) * width)),
        int(round(clamp(y1, 0.0, 1.0) * height)),
        int(round(clamp(x2, 0.0, 1.0) * width)),
        int(round(clamp(y2, 0.0, 1.0) * height)),
    )


def expanded_box(
    box: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    centre_x = (x1 + x2) / 2.0
    centre_y = (y1 + y2) / 2.0
    width = max(0.04, (x2 - x1) * CROP_EXPANSION)
    height = max(0.08, (y2 - y1) * CROP_EXPANSION)
    return (
        clamp(centre_x - width / 2.0, 0.0, 1.0),
        clamp(centre_y - height / 2.0, 0.0, 1.0),
        clamp(centre_x + width / 2.0, 0.0, 1.0),
        clamp(centre_y + height / 2.0, 0.0, 1.0),
    )


def crop_observation(frame: Any, observation: Observation) -> Image.Image:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = normalised_box_to_pixels(
        expanded_box(observation.box),
        width,
        height,
    )
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return Image.new("RGB", (320, 220), "white")
    return to_pil(crop)


def quantile_observations(
    observations: list[Observation],
    count: int,
) -> list[Observation]:
    if not observations:
        return []
    ordered = sorted(
        observations,
        key=lambda item: item.source_seconds,
    )
    if len(ordered) == 1 or count <= 1:
        return [ordered[len(ordered) // 2]]

    indices = {
        int(round(index * (len(ordered) - 1) / (count - 1)))
        for index in range(count)
    }
    return [ordered[index] for index in sorted(indices)]


def make_candidate_board(
    approach: Approach,
    source_video: Path,
    candidates: list[Candidate],
    output: Path,
) -> Optional[Path]:
    if not candidates:
        return None

    first_crossing = min(
        event.source_event_start_seconds
        for event in approach.events
    )
    overview_time = max(
        approach.source_start_seconds,
        first_crossing - 4.0,
    )
    overview_frames, accepted = read_frames_at_times(
        source_video,
        [overview_time],
    )
    overview_frame = overview_frames[0]
    overview_time = accepted[0]

    palette = [
        (255, 80, 80),
        (80, 180, 255),
        (100, 220, 100),
        (230, 180, 60),
        (180, 100, 230),
        (60, 210, 210),
        (230, 120, 170),
        (150, 150, 255),
    ]

    labelled = overview_frame.copy()
    frame_height, frame_width = labelled.shape[:2]
    for index, candidate in enumerate(candidates):
        observation = candidate.nearest_observation(overview_time)
        box = observation.box if observation else candidate.box
        colour = palette[index % len(palette)]
        x1, y1, x2, y2 = normalised_box_to_pixels(
            box,
            frame_width,
            frame_height,
        )
        cv2.rectangle(labelled, (x1, y1), (x2, y2), colour, 3)
        cv2.putText(
            labelled,
            candidate.candidate_id,
            (max(0, x1), max(28, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            colour,
            2,
            cv2.LINE_AA,
        )

    overview = fit(to_pil(labelled), 1600, 900)

    label_width = 250
    crop_width = 350
    row_height = 255
    board_width = (
        label_width + CANDIDATE_TEMPORAL_CROPS * crop_width
    )
    crops_board = Image.new(
        "RGB",
        (board_width, len(candidates) * row_height),
        "white",
    )
    draw = ImageDraw.Draw(crops_board)

    for row_index, candidate in enumerate(candidates):
        y = row_index * row_height
        draw.multiline_text(
            (10, y + 12),
            (
                f"{candidate.candidate_id}\n"
                f"track: {candidate.track_id}\n"
                f"views: {candidate.observation_count}\n"
                f"mean confidence: {candidate.mean_confidence:.2f}"
            ),
            fill="black",
            font=font(20),
            spacing=4,
        )

        selected = quantile_observations(
            candidate.observations,
            CANDIDATE_TEMPORAL_CROPS,
        )

        for column_index in range(CANDIDATE_TEMPORAL_CROPS):
            x = label_width + column_index * crop_width
            if column_index >= len(selected):
                crop = Image.new(
                    "RGB",
                    (crop_width - 8, row_height - 8),
                    "white",
                )
            else:
                observation = selected[column_index]
                frames, _ = read_frames_at_times(
                    source_video,
                    [observation.source_seconds],
                )
                crop = fit(
                    crop_observation(frames[0], observation),
                    crop_width - 8,
                    row_height - 36,
                )
                crop_draw = ImageDraw.Draw(crop)
                crop_draw.text(
                    (8, crop.height - 28),
                    (
                        f"offset "
                        f"{observation.source_seconds - first_crossing:+.2f} s"
                    ),
                    fill="black",
                    font=font(17),
                )
            crops_board.paste(crop, (x, y))

    combined = Image.new(
        "RGB",
        (
            max(overview.width, crops_board.width),
            overview.height + 10 + crops_board.height,
        ),
        "white",
    )
    combined.paste(
        overview,
        ((combined.width - overview.width) // 2, 0),
    )
    combined.paste(crops_board, (0, overview.height + 10))

    output.parent.mkdir(parents=True, exist_ok=True)
    combined.save(output, quality=95)
    return output


def prepare_evidence(
    approach: Approach,
    provider: Any,
    source_cache: dict[str, Path],
    data_roots: list[Path],
) -> Evidence:
    source_video = resolve_source_video(
        approach.source_video_id,
        provider,
        source_cache,
    )
    source_fps, frame_count, _, _ = video_metadata(source_video)
    duration = frame_count / source_fps

    approach.source_start_seconds = clamp(
        approach.source_start_seconds,
        0.0,
        max(0.0, duration - 0.01),
    )
    approach.source_end_seconds = clamp(
        approach.source_end_seconds,
        approach.source_start_seconds + 0.01,
        duration,
    )

    times = select_storyboard_times(approach, duration)
    frames, times = read_frames_at_times(source_video, times)

    approach_dir = OUTPUT_DIRECTORY / "approaches" / approach.approach_id
    storyboard = make_storyboard(
        approach,
        frames,
        times,
        approach_dir / "storyboard.jpg",
    )
    detail_board = make_detail_board(
        approach,
        source_video,
        duration,
        approach_dir / "full_scene_detail.jpg",
    )

    detector_csv = resolve_detector_csv(approach, data_roots)
    candidates: list[Candidate] = []
    if detector_csv is not None:
        segment = make_detector_segment(approach, detector_csv)
        candidates = make_candidates(yolo_observations(segment))

    candidate_board = make_candidate_board(
        approach,
        source_video,
        candidates,
        approach_dir / "candidate_evidence.jpg",
    )

    print(
        f"  {approach.approach_id}: convoys={len(approach.events)}, "
        f"candidates={len(candidates)}, "
        f"window={approach.source_start_seconds:.2f} to "
        f"{approach.source_end_seconds:.2f} s"
    )

    return Evidence(
        approach=approach,
        source_video=source_video,
        detector_csv=detector_csv,
        candidates=candidates,
        storyboard_path=storyboard,
        detail_board_path=detail_board,
        candidate_board_path=candidate_board,
        frame_times=times,
    )


# =============================================================================
# PROMPTS
# =============================================================================


SYSTEM_PROMPT = """
You are a conservative traffic signal annotator for forward facing research
dashcam video.

The research question is whether cyclist convoys cross while the motor vehicle
signal controlling the ego car is red or green.

Several traffic lights can be visible. Select only the motor vehicle signal
that controls the ego car's current lane and movement. Exclude cross traffic,
opposing traffic, other turning lanes, pedestrian signals, bicycle signals,
public transport signals, advertisements and reflections.

The relevant signal can be visible several seconds before the convoy crossing
and then leave the camera view above, left or right. Use the chronological
evidence, lane alignment, stop line, junction geometry and ego trajectory.
Do not choose a signal merely because it is central, bright, stable or green.

If the signal is hidden at the crossing, use its earlier visible state only when
the temporal evidence supports that conclusion. Otherwise return unknown.
Never infer the signal state solely from cyclist or vehicle behaviour.

Return exactly one JSON object and no prose.
""".strip()


def event_prompt_rows(approach: Approach) -> str:
    first_crossing = min(
        event.source_event_start_seconds
        for event in approach.events
    )
    rows = []
    for event in approach.events:
        rows.append(
            {
                "sequence_id": event.sequence_id,
                "cyclist_count": event.cyclist_count,
                "crossing_start_offset_seconds": round(
                    event.source_event_start_seconds - first_crossing,
                    3,
                ),
                "crossing_end_offset_seconds": round(
                    event.source_event_end_seconds - first_crossing,
                    3,
                ),
            }
        )
    return json.dumps(rows, ensure_ascii=False)


def primary_prompt(approach: Approach, has_candidates: bool) -> str:
    candidate_text = (
        """
Image 2 contains numbered YOLO traffic light tracks. Select a numbered candidate
only if it controls the ego car. If the controlling signal is visible in Image 1
but absent from Image 2, set candidate_source to "missing_from_yolo",
relevant_candidate_id to null, and provide relevant_box_2d.
"""
        if has_candidates
        else
        """
No YOLO traffic light candidate was found. Use the full scene evidence and set
candidate_source to "missing_from_yolo" when a controlling signal is visible.
"""
    )

    return f"""
Image 1 is a chronological storyboard. Frame captions show source time, offset
from the first convoy start, and whether a convoy is crossing.
{candidate_text}

Convoy intervals:
{event_prompt_rows(approach)}

Return exactly:
{{
  "decision": "confident|uncertain|no_relevant_signal|insufficient_resolution",
  "candidate_source": "yolo_candidate|missing_from_yolo|no_relevant_signal",
  "relevant_candidate_id": "TL1|TL2|...|null",
  "relevant_box_2d": [y1, x1, y2, x2] or null,
  "ego_manoeuvre": "straight|left|right|stopped|unknown",
  "relevance_confidence": 0.0,
  "last_visible_state": "red|yellow|red_yellow|green|off|unknown",
  "last_visible_offset_seconds": number or null,
  "evidence": "one short visible evidence statement",
  "convoy_states": [
    {{
      "sequence_id": "exact sequence id",
      "state_at_start": "red|yellow|red_yellow|green|off|unknown",
      "state_at_end": "red|yellow|red_yellow|green|off|unknown",
      "dominant_state": "red|yellow|red_yellow|green|off|unknown",
      "state_changed": true,
      "signal_visible_at_start": true,
      "state_confidence": 0.0,
      "evidence": "one short statement"
    }}
  ]
}}

Coordinates are on a 0 to 1000 grid for Image 1. Return one convoy_states item
for every supplied sequence_id. Use unknown rather than guessing.
""".strip()


def full_scene_prompt(approach: Approach) -> str:
    return f"""
Image 1 is the chronological storyboard. Image 2 contains enlarged full scene
frames from before the first cyclist convoy. The relevant ego signal may have
been missed by YOLO or may leave the camera view before crossing.

Identify the motor vehicle traffic light controlling the ego car and determine
the state for every convoy interval.

Convoy intervals:
{event_prompt_rows(approach)}

Return exactly:
{{
  "decision": "confident|uncertain|no_relevant_signal|insufficient_resolution",
  "candidate_source": "missing_from_yolo|no_relevant_signal",
  "relevant_candidate_id": null,
  "relevant_box_2d": [y1, x1, y2, x2] or null,
  "ego_manoeuvre": "straight|left|right|stopped|unknown",
  "relevance_confidence": 0.0,
  "last_visible_state": "red|yellow|red_yellow|green|off|unknown",
  "last_visible_offset_seconds": number or null,
  "evidence": "one short visible evidence statement",
  "convoy_states": [
    {{
      "sequence_id": "exact sequence id",
      "state_at_start": "red|yellow|red_yellow|green|off|unknown",
      "state_at_end": "red|yellow|red_yellow|green|off|unknown",
      "dominant_state": "red|yellow|red_yellow|green|off|unknown",
      "state_changed": true,
      "signal_visible_at_start": true,
      "state_confidence": 0.0,
      "evidence": "one short statement"
    }}
  ]
}}

Coordinates are on a 0 to 1000 grid for Image 1. Do not force a red or green
answer when the signal disappeared too long before a convoy.
""".strip()



def escalation_prompt(approach: Approach, has_candidates: bool) -> str:
    candidate_instruction = (
        """
Image 3 contains numbered YOLO traffic light tracks. Select one only when it
controls the ego car. If the controlling signal is absent from Image 3, set
candidate_source to "missing_from_yolo" and relevant_candidate_id to null.
"""
        if has_candidates
        else
        """
No YOLO candidate board is available. Use the full scene images and set
candidate_source to "missing_from_yolo" when the signal is visible.
"""
    )

    return f"""
Image 1 is the chronological storyboard. Image 2 contains enlarged full scene
frames from before the first cyclist convoy.
{candidate_instruction}

Resolve the controlling motor vehicle signal conservatively and classify every
convoy interval.

Convoy intervals:
{event_prompt_rows(approach)}

Return exactly:
{{
  "decision": "confident|uncertain|no_relevant_signal|insufficient_resolution",
  "candidate_source": "yolo_candidate|missing_from_yolo|no_relevant_signal",
  "relevant_candidate_id": "TL1|TL2|...|null",
  "relevant_box_2d": [y1, x1, y2, x2] or null,
  "ego_manoeuvre": "straight|left|right|stopped|unknown",
  "relevance_confidence": 0.0,
  "last_visible_state": "red|yellow|red_yellow|green|off|unknown",
  "last_visible_offset_seconds": number or null,
  "evidence": "one short visible evidence statement",
  "convoy_states": [
    {{
      "sequence_id": "exact sequence id",
      "state_at_start": "red|yellow|red_yellow|green|off|unknown",
      "state_at_end": "red|yellow|red_yellow|green|off|unknown",
      "dominant_state": "red|yellow|red_yellow|green|off|unknown",
      "state_changed": true,
      "signal_visible_at_start": true,
      "state_confidence": 0.0,
      "evidence": "one short statement"
    }}
  ]
}}

Return one convoy_states item for every sequence_id. Use unknown rather than
inferring state from cyclist or ego behaviour.
""".strip()


# =============================================================================
# MODEL LOADING
# =============================================================================


def resolved_cuda_dtype(torch_module: Any) -> Any:
    if CUDA_MODEL_DTYPE.lower() in {"bfloat16", "bf16"}:
        if torch_module.cuda.is_bf16_supported():
            return torch_module.bfloat16
        return torch_module.float16
    if CUDA_MODEL_DTYPE.lower() in {"float16", "fp16"}:
        return torch_module.float16
    return torch_module.float32


def cuda_max_memory(torch_module: Any) -> dict[Any, str]:
    free_bytes, _ = torch_module.cuda.mem_get_info(0)
    free_gib = free_bytes / (1024 ** 3)
    usable_gpu_gib = max(1, int(free_gib - CUDA_MEMORY_RESERVE_GIB))

    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        available_pages = os.sysconf("SC_AVPHYS_PAGES")
        available_cpu_gib = page_size * available_pages / (1024 ** 3)
        usable_cpu_gib = max(4, int(available_cpu_gib * 0.85))
    except Exception:
        usable_cpu_gib = 32

    return {
        0: f"{usable_gpu_gib}GiB",
        "cpu": f"{usable_cpu_gib}GiB",
    }


def normalise_cuda_device(value: Any, torch_module: Any) -> Any:
    if isinstance(value, int):
        return torch_module.device(f"cuda:{value}")
    text = str(value)
    if text.isdigit():
        return torch_module.device(f"cuda:{text}")
    if text.startswith("cuda"):
        return torch_module.device(text)
    return None


def model_input_device(model: Any, torch_module: Any) -> Any:
    # Prefer the execution device chosen by Accelerate.
    for module in model.modules():
        device_map = getattr(module, "hf_device_map", None)
        if isinstance(device_map, dict):
            for value in device_map.values():
                device = normalise_cuda_device(value, torch_module)
                if device is not None:
                    return device

        hook = getattr(module, "_hf_hook", None)
        execution_device = getattr(hook, "execution_device", None)
        device = normalise_cuda_device(execution_device, torch_module)
        if device is not None:
            return device

    try:
        device = model.get_input_embeddings().weight.device
        if str(device) != "meta":
            return device
    except Exception:
        pass

    for parameter in model.parameters():
        if parameter.device.type == "cuda":
            return parameter.device

    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device

    raise RuntimeError("Could not determine a real model input device")


def load_model(model_id: str, *, large_model: bool) -> tuple[Any, Any]:
    try:
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor
    except ImportError as exc:
        raise RuntimeError(
            "Install torch, transformers and accelerate before running"
        ) from exc

    token = os.environ.get(HF_TOKEN_ENVIRONMENT_VARIABLE, "").strip() or None
    processor = AutoProcessor.from_pretrained(model_id, token=token)

    if torch.cuda.is_available():
        dtype = resolved_cuda_dtype(torch)
        print(
            f"{model_id}: CUDA {torch.cuda.get_device_name(0)}, "
            f"dtype={dtype}"
        )

        if large_model:
            offload_dir = (
                CUDA_OFFLOAD_DIRECTORY
                / model_id.replace("/", "__")
            )
            offload_dir.mkdir(parents=True, exist_ok=True)
            model = AutoModelForMultimodalLM.from_pretrained(
                model_id,
                dtype=dtype,
                device_map="auto",
                max_memory=cuda_max_memory(torch),
                offload_folder=str(offload_dir),
                offload_buffers=True,
                low_cpu_mem_usage=True,
                token=token,
            )
            load_mode = "cuda_with_cpu_offload"
        else:
            model = AutoModelForMultimodalLM.from_pretrained(
                model_id,
                dtype=dtype,
                device_map=None,
                low_cpu_mem_usage=False,
                token=token,
            )
            model = model.to("cuda:0")
            load_mode = "full_cuda_model"
    else:
        model = AutoModelForMultimodalLM.from_pretrained(
            model_id,
            dtype="auto",
            device_map=None,
            low_cpu_mem_usage=False,
            token=token,
        )
        load_mode = "cpu"

    model.eval()
    device = model_input_device(model, torch)
    setattr(model, "_pipeline_input_device", device)
    setattr(model, "_pipeline_load_mode", load_mode)
    print(f"{model_id}: load_mode={load_mode}, input_device={device}")
    return model, processor


def release_model(model: Any, processor: Any) -> tuple[None, None]:
    del model
    del processor
    gc.collect()

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass

    return None, None


# =============================================================================
# MODEL INFERENCE AND PARSING
# =============================================================================


def validated_images(paths: list[Path]) -> list[Path]:
    output: list[Path] = []
    for path in paths:
        path = Path(path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Gemma image does not exist: {path}")
        with Image.open(path) as image:
            image.verify()
        output.append(path)
    return output


def model_inputs_from_paths(
    processor: Any,
    image_paths: list[Path],
    prompt: str,
) -> Any:
    content = [
        {"type": "image", "url": str(path)}
        for path in image_paths
    ]
    content.append({"type": "text", "text": prompt})
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]

    try:
        return processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
        )


def model_inputs_from_pillow(
    processor: Any,
    image_paths: list[Path],
    prompt: str,
) -> Any:
    content = [{"type": "image"} for _ in image_paths]
    content.append({"type": "text", "text": prompt})
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]

    try:
        rendered = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        rendered = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    images: list[Image.Image] = []
    try:
        for path in image_paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB").copy())

        try:
            return processor(
                text=rendered,
                images=images,
                return_tensors="pt",
            )
        except (TypeError, ValueError):
            return processor(
                text=[rendered],
                images=[images],
                return_tensors="pt",
            )
    finally:
        for image in images:
            image.close()


def normalise_state(value: Any) -> str:
    state = str(value or "unknown").strip().lower()
    return state if state in VALID_STATES else "unknown"


def normalise_prediction(
    approach: Approach,
    candidates: list[Candidate],
    method: str,
    model_id: str,
    parsed: dict[str, Any],
    raw: str,
    runtime_device: str,
    load_mode: str,
) -> ApproachPrediction:
    decision = str(parsed.get("decision", "uncertain") or "uncertain").lower()
    if decision not in VALID_DECISIONS:
        decision = "uncertain"

    valid_candidate_ids = {
        candidate.candidate_id
        for candidate in candidates
    }
    candidate_id = str(
        parsed.get("relevant_candidate_id", "") or ""
    ).strip().upper() or None
    if candidate_id not in valid_candidate_ids:
        candidate_id = None

    candidate_source = str(
        parsed.get("candidate_source", "") or ""
    ).strip().lower()
    if candidate_id:
        candidate_source = "yolo_candidate"
    elif candidate_source not in {
        "missing_from_yolo",
        "no_relevant_signal",
    }:
        candidate_source = (
            "no_relevant_signal"
            if decision == "no_relevant_signal"
            else "missing_from_yolo"
        )

    box = parsed.get("relevant_box_2d")
    relevant_box: Optional[list[float]] = None
    if isinstance(box, list) and len(box) >= 4:
        values = [finite_float(item) for item in box[:4]]
        if all(item is not None for item in values):
            relevant_box = [
                round(clamp(float(item), 0.0, 1000.0), 2)
                for item in values
                if item is not None
            ]

    relevance_confidence = clamp(
        finite_float(parsed.get("relevance_confidence"), 0.0) or 0.0,
        0.0,
        1.0,
    )

    state_rows = parsed.get("convoy_states")
    state_rows = state_rows if isinstance(state_rows, list) else []
    state_by_id: dict[str, dict[str, Any]] = {}

    for state_row in state_rows:
        if not isinstance(state_row, dict):
            continue
        sequence_id = str(state_row.get("sequence_id", "") or "").strip()
        if sequence_id not in {
            event.sequence_id
            for event in approach.events
        }:
            continue

        state_by_id[sequence_id] = {
            "state_at_start": normalise_state(
                state_row.get("state_at_start")
            ),
            "state_at_end": normalise_state(
                state_row.get("state_at_end")
            ),
            "dominant_state": normalise_state(
                state_row.get("dominant_state")
            ),
            "state_changed": bool_value(
                state_row.get("state_changed"),
                False,
            ),
            "signal_visible_at_start": bool_value(
                state_row.get("signal_visible_at_start"),
                False,
            ),
            "state_confidence": round(
                clamp(
                    finite_float(
                        state_row.get("state_confidence"),
                        0.0,
                    )
                    or 0.0,
                    0.0,
                    1.0,
                ),
                4,
            ),
            "evidence": str(state_row.get("evidence", "") or ""),
        }

    for event in approach.events:
        state_by_id.setdefault(
            event.sequence_id,
            {
                "state_at_start": "unknown",
                "state_at_end": "unknown",
                "dominant_state": "unknown",
                "state_changed": False,
                "signal_visible_at_start": False,
                "state_confidence": 0.0,
                "evidence": "Model returned no result for this convoy",
            },
        )

    if decision in {
        "no_relevant_signal",
        "insufficient_resolution",
        "error",
    }:
        for row in state_by_id.values():
            row["state_at_start"] = "unknown"
            row["state_at_end"] = "unknown"
            row["dominant_state"] = "unknown"
            row["state_confidence"] = 0.0

    return ApproachPrediction(
        approach_id=approach.approach_id,
        method=method,
        model_id=model_id,
        decision=decision,
        candidate_source=candidate_source,
        relevant_candidate_id=candidate_id,
        relevant_box_2d=relevant_box,
        ego_manoeuvre=str(
            parsed.get("ego_manoeuvre", "unknown") or "unknown"
        ),
        relevance_confidence=round(relevance_confidence, 4),
        last_visible_state=normalise_state(
            parsed.get("last_visible_state")
        ),
        last_visible_offset_seconds=finite_float(
            parsed.get("last_visible_offset_seconds")
        ),
        evidence=str(parsed.get("evidence", "") or ""),
        convoy_states=state_by_id,
        raw_response=raw,
        runtime_device=runtime_device,
        model_load_mode=load_mode,
    )


def inference_error(
    approach: Approach,
    method: str,
    model_id: str,
    error: Exception,
    runtime_device: str,
    load_mode: str,
) -> ApproachPrediction:
    return ApproachPrediction(
        approach_id=approach.approach_id,
        method=method,
        model_id=model_id,
        decision="error",
        candidate_source="no_relevant_signal",
        relevant_candidate_id=None,
        relevant_box_2d=None,
        ego_manoeuvre="unknown",
        relevance_confidence=0.0,
        last_visible_state="unknown",
        last_visible_offset_seconds=None,
        evidence=str(error),
        convoy_states={
            event.sequence_id: {
                "state_at_start": "unknown",
                "state_at_end": "unknown",
                "dominant_state": "unknown",
                "state_changed": False,
                "signal_visible_at_start": False,
                "state_confidence": 0.0,
                "evidence": str(error),
            }
            for event in approach.events
        },
        raw_response="",
        runtime_device=runtime_device,
        model_load_mode=load_mode,
    )


def run_model(
    model: Any,
    processor: Any,
    model_id: str,
    method: str,
    evidence: Evidence,
    images: list[Path],
    prompt: str,
    token_budget: int,
) -> ApproachPrediction:
    runtime_device = str(
        getattr(model, "_pipeline_input_device", "unknown")
    )
    load_mode = str(
        getattr(model, "_pipeline_load_mode", "unknown")
    )

    try:
        image_processor = getattr(processor, "image_processor", None)
        if (
            image_processor is not None
            and hasattr(image_processor, "max_soft_tokens")
        ):
            image_processor.max_soft_tokens = token_budget

        paths = validated_images(images)
        try:
            inputs = model_inputs_from_paths(processor, paths, prompt)
        except Exception as path_error:
            print(
                f"  Local path preprocessing failed; using Pillow: "
                f"{path_error}"
            )
            inputs = model_inputs_from_pillow(processor, paths, prompt)

        device = getattr(model, "_pipeline_input_device")
        inputs = inputs.to(device)

        input_length = int(inputs["input_ids"].shape[-1])
        generated = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
        )
        raw = processor.decode(
            generated[0][input_length:],
            skip_special_tokens=True,
        ).strip()

        return normalise_prediction(
            evidence.approach,
            evidence.candidates,
            method,
            model_id,
            first_json_object(raw),
            raw,
            runtime_device,
            load_mode,
        )
    except Exception as exc:
        return inference_error(
            evidence.approach,
            method,
            model_id,
            exc,
            runtime_device,
            load_mode,
        )


def prediction_is_resolved(prediction: ApproachPrediction) -> bool:
    if prediction.decision != "confident":
        return False
    if prediction.relevance_confidence < MIN_RELEVANCE_CONFIDENCE:
        return False
    if prediction.candidate_source == "no_relevant_signal":
        return False

    for row in prediction.convoy_states.values():
        if row["dominant_state"] not in {
            "red",
            "green",
            "yellow",
            "red_yellow",
        }:
            return False
        if row["state_confidence"] < MIN_STATE_CONFIDENCE:
            return False
    return True


def needs_full_scene_fallback(prediction: ApproachPrediction) -> bool:
    return (
        prediction.candidate_source == "missing_from_yolo"
        or prediction.relevant_candidate_id is None
        or prediction.relevance_confidence < MIN_RELEVANCE_CONFIDENCE
        or prediction.decision != "confident"
    )


def choose_better_prediction(
    first: ApproachPrediction,
    second: ApproachPrediction,
) -> ApproachPrediction:
    first_resolved = prediction_is_resolved(first)
    second_resolved = prediction_is_resolved(second)

    if second_resolved and not first_resolved:
        return second
    if first_resolved and not second_resolved:
        return first

    first_state = statistics.fmean(
        row["state_confidence"]
        for row in first.convoy_states.values()
    )
    second_state = statistics.fmean(
        row["state_confidence"]
        for row in second.convoy_states.values()
    )
    first_score = first.relevance_confidence + first_state
    second_score = second.relevance_confidence + second_state
    return second if second_score > first_score else first


# =============================================================================
# OUTPUT
# =============================================================================


def analysis_group(state: str, changed: bool) -> str:
    if changed:
        return "transition"
    if state == "green":
        return "green"
    if state == "red":
        return "red"
    if state in {"yellow", "red_yellow"}:
        return "transition"
    return "unknown"


def prediction_rows(
    evidence: Evidence,
    prediction: ApproachPrediction,
) -> list[dict[str, Any]]:
    candidate_map = {
        candidate.candidate_id: candidate
        for candidate in evidence.candidates
    }
    selected_candidate = candidate_map.get(
        prediction.relevant_candidate_id or ""
    )

    rows: list[dict[str, Any]] = []
    for event in evidence.approach.events:
        state = prediction.convoy_states[event.sequence_id]
        dominant = state["dominant_state"]
        group = analysis_group(dominant, state["state_changed"])

        rows.append(
            {
                "sequence_id": event.sequence_id,
                "approach_id": evidence.approach.approach_id,
                "mapping_id": event.mapping_id,
                "source_video_id": event.source_video_id,
                "video_key": event.video_key,
                "city": event.city,
                "state": event.state,
                "country": event.country,
                "iso3": event.iso3,
                "direction": event.direction,
                "cyclist_count": event.cyclist_count,
                "crossing_start_source_seconds": round(
                    event.source_event_start_seconds,
                    4,
                ),
                "crossing_end_source_seconds": round(
                    event.source_event_end_seconds,
                    4,
                ),
                "analysis_state_group": group,
                "state_at_start": state["state_at_start"],
                "state_at_end": state["state_at_end"],
                "dominant_state": dominant,
                "state_changed_during_crossing": state["state_changed"],
                "signal_visible_at_crossing_start": (
                    state["signal_visible_at_start"]
                ),
                "state_confidence": state["state_confidence"],
                "state_evidence": state["evidence"],
                "decision": prediction.decision,
                "candidate_source": prediction.candidate_source,
                "relevant_candidate_id": (
                    prediction.relevant_candidate_id or ""
                ),
                "relevant_candidate_track_id": (
                    selected_candidate.track_id
                    if selected_candidate is not None
                    else ""
                ),
                "relevant_box_2d": prediction.relevant_box_2d or [],
                "ego_manoeuvre": prediction.ego_manoeuvre,
                "relevance_confidence": (
                    prediction.relevance_confidence
                ),
                "last_visible_state": prediction.last_visible_state,
                "last_visible_offset_seconds": (
                    prediction.last_visible_offset_seconds
                    if prediction.last_visible_offset_seconds is not None
                    else ""
                ),
                "relevance_evidence": prediction.evidence,
                "method": prediction.method,
                "model_id": prediction.model_id,
                "model_load_mode": prediction.model_load_mode,
                "runtime_device": prediction.runtime_device,
                "detector_csv": (
                    str(evidence.detector_csv)
                    if evidence.detector_csv is not None
                    else ""
                ),
                "yolo_candidate_count": len(evidence.candidates),
                "storyboard_path": str(evidence.storyboard_path),
                "candidate_board_path": (
                    str(evidence.candidate_board_path)
                    if evidence.candidate_board_path is not None
                    else ""
                ),
                "detail_board_path": str(evidence.detail_board_path),
                "review_required": (
                    group == "unknown"
                    or prediction.decision != "confident"
                    or prediction.relevance_confidence
                    < MIN_RELEVANCE_CONFIDENCE
                    or state["state_confidence"]
                    < MIN_STATE_CONFIDENCE
                ),
            }
        )
    return rows


def approach_payload(
    evidence: Evidence,
    prediction: ApproachPrediction,
) -> dict[str, Any]:
    return {
        "approach_id": evidence.approach.approach_id,
        "mapping_id": evidence.approach.mapping_id,
        "source_video_id": evidence.approach.source_video_id,
        "video_key": evidence.approach.video_key,
        "source_start_seconds": evidence.approach.source_start_seconds,
        "source_end_seconds": evidence.approach.source_end_seconds,
        "events": [
            {
                "sequence_id": event.sequence_id,
                "cyclist_count": event.cyclist_count,
                "source_event_start_seconds": (
                    event.source_event_start_seconds
                ),
                "source_event_end_seconds": (
                    event.source_event_end_seconds
                ),
            }
            for event in evidence.approach.events
        ],
        "detector_csv": (
            str(evidence.detector_csv)
            if evidence.detector_csv is not None
            else ""
        ),
        "candidates": [
            {
                "candidate_id": candidate.candidate_id,
                "track_id": candidate.track_id,
                "observation_count": candidate.observation_count,
                "mean_confidence": candidate.mean_confidence,
                "centre_x": candidate.centre_x,
                "centre_y": candidate.centre_y,
                "width": candidate.width,
                "height": candidate.height,
                "first_source_seconds": min(
                    observation.source_seconds
                    for observation in candidate.observations
                ),
                "last_source_seconds": max(
                    observation.source_seconds
                    for observation in candidate.observations
                ),
            }
            for candidate in evidence.candidates
        ],
        "prediction": {
            "method": prediction.method,
            "model_id": prediction.model_id,
            "decision": prediction.decision,
            "candidate_source": prediction.candidate_source,
            "relevant_candidate_id": prediction.relevant_candidate_id,
            "relevant_box_2d": prediction.relevant_box_2d,
            "ego_manoeuvre": prediction.ego_manoeuvre,
            "relevance_confidence": prediction.relevance_confidence,
            "last_visible_state": prediction.last_visible_state,
            "last_visible_offset_seconds": (
                prediction.last_visible_offset_seconds
            ),
            "evidence": prediction.evidence,
            "convoy_states": prediction.convoy_states,
            "runtime_device": prediction.runtime_device,
            "model_load_mode": prediction.model_load_mode,
            "raw_response": prediction.raw_response,
        },
    }


def existing_result_map(path: Path) -> dict[str, dict[str, Any]]:
    if not RESUME_FROM_EXISTING_RESULTS or not path.is_file():
        return {}
    return {
        str(row.get("sequence_id", "") or ""): row
        for row in read_csv_rows(path)
        if str(row.get("sequence_id", "") or "")
    }


def write_summary(rows: list[dict[str, Any]]) -> None:
    grouped: dict[str, dict[str, int]] = {
        "green": {"convoys": 0, "cyclists": 0},
        "red": {"convoys": 0, "cyclists": 0},
        "transition": {"convoys": 0, "cyclists": 0},
        "unknown": {"convoys": 0, "cyclists": 0},
    }

    for row in rows:
        group = str(row.get("analysis_state_group", "unknown") or "unknown")
        if group not in grouped:
            group = "unknown"
        grouped[group]["convoys"] += 1
        grouped[group]["cyclists"] += (
            finite_int(row.get("cyclist_count"), 0) or 0
        )

    summary_rows = [
        {
            "analysis_state_group": group,
            "convoy_count": values["convoys"],
            "cyclist_count": values["cyclists"],
        }
        for group, values in grouped.items()
    ]
    write_csv_rows(SUMMARY_CSV, summary_rows)


# =============================================================================
# MAIN
# =============================================================================


def main() -> None:
    started = time.time()
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    mapping_entries = load_mapping_entries(MAPPING_CSV)
    events = load_convoy_events(SEQUENCE_CSV, mapping_entries)
    approaches = group_approaches(events)

    if MAX_APPROACHES is not None:
        approaches = approaches[:MAX_APPROACHES]

    print(f"Mapping video entries: {len(mapping_entries)}")
    print(f"Confirmed convoy events: {len(events)}")
    print(f"Grouped approaches: {len(approaches)}")

    if not approaches:
        raise RuntimeError(
            "No confirmed convoy events matched mapping.csv entries"
        )

    existing = existing_result_map(RESULT_CSV)
    provider = build_video_provider()
    source_cache: dict[str, Path] = {}
    data_roots = as_path_list(common.get_configs("data"))

    evidence_by_id: dict[str, Evidence] = {}
    pending: list[Evidence] = []

    for approach in approaches:
        if all(event.sequence_id in existing for event in approach.events):
            continue
        print(f"Preparing {approach.approach_id}")
        try:
            evidence = prepare_evidence(
                approach,
                provider,
                source_cache,
                data_roots,
            )
        except Exception as exc:
            print(f"  Preparation failed: {exc}")
            continue
        evidence_by_id[approach.approach_id] = evidence
        pending.append(evidence)

    if not pending:
        rows = list(existing.values())
        write_csv_rows(RESULT_CSV, rows)
        write_summary(rows)
        print("All matching convoy events were already processed.")
        return

    predictions: dict[str, ApproachPrediction] = {}

    print(f"Loading {E4B_MODEL_ID}")
    e4b_model, e4b_processor = load_model(
        E4B_MODEL_ID,
        large_model=False,
    )

    for index, evidence in enumerate(pending, start=1):
        print(
            f"E4B {index}/{len(pending)}: "
            f"{evidence.approach.approach_id}"
        )
        images = [evidence.storyboard_path]
        if evidence.candidate_board_path is not None:
            images.append(evidence.candidate_board_path)

        primary = run_model(
            e4b_model,
            e4b_processor,
            E4B_MODEL_ID,
            "e4b_temporal_candidates",
            evidence,
            images,
            primary_prompt(
                evidence.approach,
                evidence.candidate_board_path is not None,
            ),
            E4B_IMAGE_TOKEN_BUDGET,
        )
        selected = primary

        if (
            USE_E4B_FULL_SCENE_FALLBACK
            and needs_full_scene_fallback(primary)
        ):
            print("Running E4B full scene fallback")
            fallback = run_model(
                e4b_model,
                e4b_processor,
                E4B_MODEL_ID,
                "e4b_full_scene_fallback",
                evidence,
                [
                    evidence.storyboard_path,
                    evidence.detail_board_path,
                ],
                full_scene_prompt(evidence.approach),
                E4B_IMAGE_TOKEN_BUDGET,
            )
            selected = choose_better_prediction(primary, fallback)

        predictions[evidence.approach.approach_id] = selected

    e4b_model, e4b_processor = release_model(
        e4b_model,
        e4b_processor,
    )

    unresolved = [
        evidence
        for evidence in pending
        if not prediction_is_resolved(
            predictions[evidence.approach.approach_id]
        )
    ]

    if USE_12B_FOR_UNRESOLVED and unresolved:
        print(
            f"Loading {MODEL_12B_ID} for "
            f"{len(unresolved)} unresolved approach(es)"
        )
        model_12b, processor_12b = load_model(
            MODEL_12B_ID,
            large_model=True,
        )

        for index, evidence in enumerate(unresolved, start=1):
            print(
                f"12B {index}/{len(unresolved)}: "
                f"{evidence.approach.approach_id}"
            )
            images = [
                evidence.storyboard_path,
                evidence.detail_board_path,
            ]
            if evidence.candidate_board_path is not None:
                images.append(evidence.candidate_board_path)

            twelve_b = run_model(
                model_12b,
                processor_12b,
                MODEL_12B_ID,
                "12b_unresolved_only",
                evidence,
                images,
                escalation_prompt(
                    evidence.approach,
                    evidence.candidate_board_path is not None,
                ),
                MODEL_12B_IMAGE_TOKEN_BUDGET,
            )
            current = predictions[evidence.approach.approach_id]
            predictions[evidence.approach.approach_id] = (
                choose_better_prediction(current, twelve_b)
            )

        model_12b, processor_12b = release_model(
            model_12b,
            processor_12b,
        )

    output_by_sequence = dict(existing)
    payloads: list[dict[str, Any]] = []

    for approach_id, prediction in predictions.items():
        evidence = evidence_by_id[approach_id]
        for row in prediction_rows(evidence, prediction):
            output_by_sequence[str(row["sequence_id"])] = row
        payloads.append(approach_payload(evidence, prediction))

    result_rows = sorted(
        output_by_sequence.values(),
        key=lambda row: (
            str(row.get("mapping_id", "")),
            str(row.get("source_video_id", "")),
            finite_float(
                row.get("crossing_start_source_seconds"),
                0.0,
            )
            or 0.0,
            str(row.get("sequence_id", "")),
        ),
    )
    write_csv_rows(RESULT_CSV, result_rows)
    write_summary(result_rows)

    for payload in payloads:
        approach_dir = (
            OUTPUT_DIRECTORY
            / "approaches"
            / str(payload["approach_id"])
        )
        approach_dir.mkdir(parents=True, exist_ok=True)
        (approach_dir / "result.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    all_payload_paths = sorted(
        (OUTPUT_DIRECTORY / "approaches").glob("*/result.json")
    )
    with APPROACH_JSONL.open("w", encoding="utf-8") as handle:
        for payload_path in all_payload_paths:
            handle.write(
                json.dumps(
                    json.loads(payload_path.read_text(encoding="utf-8")),
                    ensure_ascii=False,
                )
                + "\n"
            )

    state_counts = Counter(
        str(row.get("analysis_state_group", "unknown"))
        for row in result_rows
    )
    cyclist_counts = Counter()
    for row in result_rows:
        cyclist_counts[
            str(row.get("analysis_state_group", "unknown"))
        ] += finite_int(row.get("cyclist_count"), 0) or 0

    print(f"Convoy counts: {dict(state_counts)}")
    print(f"Cyclist counts: {dict(cyclist_counts)}")
    print(f"Results: {RESULT_CSV}")
    print(f"Summary: {SUMMARY_CSV}")
    print(f"Elapsed: {time.time() - started:.2f} seconds")


if __name__ == "__main__":
    main()
