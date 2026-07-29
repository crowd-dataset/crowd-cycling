from __future__ import annotations

"""
Compare the project traffic light result with Gemma 4.

Methods
=======
1. Existing crowd cycling traffic light output, when a matching context row exists.
2. Gemma 4 E4B using a clean full scene temporal storyboard.
3. Gemma 4 E4B using the storyboard plus numbered traffic light crops.
4. Gemma 4 12B using the storyboard plus numbered traffic light crops.

This version does not assume that generated context CSV files are under
``data``. It discovers project paths through ``common.get_configs`` and falls
back to the original YOLO detector CSVs when context outputs are unavailable.

This revision also handles Apple Silicon safely. Gemma 4 E4B is loaded
without Accelerate automatic device dispatch, fully materialised, and then
moved explicitly to MPS. This prevents residual meta tensors during
generation. A CPU fallback is available when MPS loading fails.

No command line parser is used. Edit the SETTINGS section below.
"""

import csv
import gc
import importlib
import json
import math
import os
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import cv2
from PIL import Image, ImageDraw, ImageFont


# =============================================================================
# SETTINGS
# =============================================================================

SCRIPT_DIRECTORY = Path(__file__).resolve().parent

# This path is interpreted relative to the discovered repository root when it is
# not absolute.
TARGET_VIDEO = Path(
    "data/cyclist_crossing_sequence_snippets/"
    "G4r3JRn7Pu0__f17ea06ce247__frames_28691-29081__annotated_car_approach_v13.mp4"
)

# False processes only TARGET_VIDEO. True processes every matching snippet.
PROCESS_ALL_SNIPPETS = False
SNIPPET_DIRECTORY = Path("data/cyclist_crossing_sequence_snippets")
SNIPPET_GLOB = "*.mp4"

# Optional explicit paths. Leave as None to use automatic discovery.
EXPLICIT_REPOSITORY_ROOT: Optional[Path] = None
EXPLICIT_SEQUENCE_CONTEXT_CSV: Optional[Path] = None
EXPLICIT_MEMBER_CONTEXT_CSV: Optional[Path] = None

# Additional roots can be added when a machine mounts data differently from the
# paths stored in config. Relative paths are resolved against the repository.
EXTRA_YOLO_CSV_ROOTS: list[Path] = []
EXTRA_SOURCE_VIDEO_ROOTS: list[Path] = []

GROUND_TRUTH_CSV = Path("traffic_light_ground_truth.csv")
OUTPUT_DIRECTORY = Path("data/gemma4_traffic_light_comparison")

E4B_MODEL_ID = "google/gemma-4-E4B-it"
MODEL_12B_ID = "google/gemma-4-12B-it"

RUN_CURRENT_ALGORITHM = True
RUN_E4B_FULL_SCENE = True
RUN_E4B_SCENE_PLUS_CROPS = True
RUN_12B_SCENE_PLUS_CROPS = True

STORYBOARD_FRAME_COUNT = 5
MAX_CANDIDATES = 8
CANDIDATE_TEMPORAL_CROPS = 3
CROP_EXPANSION = 3.0
FULL_SCENE_TOKEN_BUDGET = 560
CROP_TOKEN_BUDGET = 560
MAX_NEW_TOKENS = 420

# COCO traffic light class used by the generic YOLO tracker.
TRAFFIC_LIGHT_YOLO_CLASS = 9
DETECTOR_FRAME_COUNT_BASE_FALLBACK = 1
MIN_TRACK_OBSERVATIONS = 2
MAX_CANDIDATE_OBSERVATION_GAP_SECONDS = 2.0

# Annotated snippets leak the existing decision to Gemma. The runner therefore
# requires a clean source video unless this is explicitly changed for debugging.
ALLOW_ANNOTATED_FALLBACK = False
HF_TOKEN_ENVIRONMENT_VARIABLE = "HF_TOKEN"

# Apple Silicon model loading.
#
# Accelerate automatic device mapping can leave some E4B tensors on the meta
# device while the inputs are moved to MPS. The listed models are therefore
# fully loaded first and moved explicitly to MPS.
FORCE_EXPLICIT_MPS_MODEL_IDS = {E4B_MODEL_ID}
ALLOW_CPU_MODEL_FALLBACK = True
MPS_MODEL_DTYPE = "float16"

# Let PyTorch execute unsupported MPS operations on CPU rather than terminating
# inference. This must be set before torch is imported.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
VALID_STATES = {"red", "yellow", "red_yellow", "green", "off", "unknown"}
VALID_DECISIONS = {
    "confident",
    "uncertain",
    "no_relevant_signal",
    "insufficient_resolution",
    "error",
    "not_available",
}


# =============================================================================
# DATA TYPES
# =============================================================================


@dataclass(frozen=True)
class DetectorSegment:
    path: Path
    source_video_id: str
    segment_start_seconds: float
    detector_fps: float
    csv_frame_base: int
    local_start_frame: int
    local_end_frame: int
    rows_in_window: int
    traffic_light_rows_in_window: int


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
    raw_class: str = "traffic_light"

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
    centre_x: float
    centre_y: float
    width: float
    height: float
    observation_count: int
    mean_confidence: float
    raw_classes: list[str]
    source: str
    track_id: str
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
            key=lambda item: abs(float(item.source_seconds) - float(source_seconds)),
        )


@dataclass
class ProjectPaths:
    repository_root: Path
    configuration_source: str
    yolo_roots: list[Path]
    video_roots: list[Path]
    snippet_directory: Path
    output_directory: Path
    ground_truth_csv: Path
    detector_frame_count_base: int


@dataclass
class PreparedVideo:
    requested_video: Path
    source_video: Path
    source_video_fps: float
    source_start_frame: int
    source_end_frame: int
    source_start_seconds: float
    source_end_seconds: float
    clean_source_used: bool
    contaminated_input: bool
    source_resolution_method: str
    sequence_row: dict[str, str]
    member_rows: list[dict[str, str]]
    sequence_context_csv: Optional[Path]
    member_context_csv: Optional[Path]
    detector_segment: Optional[DetectorSegment]
    candidate_source: str
    candidates: list[Candidate]
    storyboard_path: Path
    candidate_board_path: Optional[Path]
    results: list[dict[str, Any]] = field(default_factory=list)


# =============================================================================
# GENERIC HELPERS
# =============================================================================


def finite_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def finite_int(value: Any, default: Optional[int] = None) -> Optional[int]:
    number = finite_float(value)
    return int(round(number)) if number is not None else default


def clamp(value: float, lower: float, upper: float) -> float:
    return max(float(lower), min(float(upper), float(value)))


def normalise_path(path: Path, root: Path) -> Path:
    expanded = Path(path).expanduser()
    if not expanded.is_absolute():
        expanded = root / expanded
    return expanded.resolve()


def as_path_list(value: Any) -> list[Path]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [Path(str(item)).expanduser() for item in value if str(item).strip()]
    text = str(value).strip()
    return [Path(text).expanduser()] if text else []


def deduplicate_paths(paths: Iterable[Path]) -> list[Path]:
    output: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        try:
            key = str(path.resolve())
        except OSError:
            key = str(path.absolute())
        if key not in seen:
            output.append(path)
            seen.add(key)
    return output


def read_rows(path: Optional[Path]) -> list[dict[str, str]]:
    if path is None or not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                    if isinstance(value, (dict, list, tuple))
                    else value
                    for key, value in row.items()
                }
            )


def parse_json(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def source_id_from_name(name: str) -> str:
    return str(name).split("__", 1)[0].strip()


def frame_range_from_name(name: str) -> tuple[Optional[int], Optional[int]]:
    marker = "__frames_"
    if marker not in name:
        return None, None
    text = name.split(marker, 1)[1].split("__", 1)[0]
    if "-" not in text:
        return None, None
    start_text, end_text = text.split("-", 1)
    return finite_int(start_text), finite_int(end_text)


def is_annotated(path: Path) -> bool:
    return "annotated_car_approach" in path.name.lower()


def video_metadata(path: Path) -> tuple[float, int, int, int]:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {path}")
        fps = finite_float(capture.get(cv2.CAP_PROP_FPS), 0.0) or 0.0
        frame_count = finite_int(capture.get(cv2.CAP_PROP_FRAME_COUNT), 0) or 0
        width = finite_int(capture.get(cv2.CAP_PROP_FRAME_WIDTH), 0) or 0
        height = finite_int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT), 0) or 0
        if fps <= 0 or frame_count <= 0 or width <= 0 or height <= 0:
            raise ValueError(f"Invalid video metadata: {path}")
        return float(fps), int(frame_count), int(width), int(height)
    finally:
        capture.release()


# =============================================================================
# PROJECT AND CONFIGURATION DISCOVERY
# =============================================================================


def discover_repository_root() -> Path:
    if EXPLICIT_REPOSITORY_ROOT is not None:
        return Path(EXPLICIT_REPOSITORY_ROOT).expanduser().resolve()

    starts = [Path.cwd().resolve(), SCRIPT_DIRECTORY.resolve()]
    candidates: list[Path] = []
    for start in starts:
        candidates.append(start)
        candidates.extend(start.parents)

    for candidate in deduplicate_paths(candidates):
        if (candidate / "common.py").exists() and (
            (candidate / "config").exists()
            or (candidate / "config.json").exists()
            or (candidate / "utils").exists()
        ):
            return candidate.resolve()

    return Path.cwd().resolve()


def load_json_configuration(root: Path) -> tuple[dict[str, Any], str]:
    candidates = [
        root / "config",
        root / "config.json",
        root / "configs" / "config.json",
    ]
    for path in candidates:
        if not path.exists() or not path.is_file():
            continue
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(parsed, dict):
            return parsed, str(path)
    return {}, "configuration unavailable"


def load_project_configuration(
    root: Path,
) -> tuple[dict[str, Any], Optional[Any], str]:
    common_module = None
    configuration: dict[str, Any] = {}
    source = "configuration unavailable"

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    try:
        common_module = importlib.import_module("common")
        source = f"common module: {getattr(common_module, '__file__', 'unknown')}"
    except Exception as exc:
        print(f"Could not import project common module: {exc}")

    json_configuration, json_source = load_json_configuration(root)
    configuration.update(json_configuration)
    if source == "configuration unavailable" and json_configuration:
        source = json_source

    if common_module is not None:
        for key in (
            "data",
            "videos",
            "detector_frame_count_base",
            "convoy_snippet_output_dir",
        ):
            try:
                value = common_module.get_configs(key)
            except Exception:
                continue
            if value is not None and value != "":
                configuration[key] = value

        module_root = getattr(common_module, "root_dir", None)
        if module_root:
            root = Path(str(module_root)).expanduser().resolve()

    configuration["__resolved_root__"] = str(root)
    return configuration, common_module, source


def resolve_configured_roots(
    root: Path,
    configured_value: Any,
    extras: list[Path],
) -> list[Path]:
    paths: list[Path] = []
    for path in [*as_path_list(configured_value), *extras]:
        candidate = path if path.is_absolute() else root / path
        paths.append(candidate.expanduser().resolve())
    return deduplicate_paths(paths)


def build_project_paths() -> ProjectPaths:
    discovered_root = discover_repository_root()
    configuration, _, configuration_source = load_project_configuration(discovered_root)
    root = Path(configuration.get("__resolved_root__", discovered_root)).resolve()

    yolo_roots = resolve_configured_roots(
        root,
        configuration.get("data"),
        EXTRA_YOLO_CSV_ROOTS,
    )
    video_roots = resolve_configured_roots(
        root,
        configuration.get("videos", "videos"),
        EXTRA_SOURCE_VIDEO_ROOTS,
    )

    configured_snippet_dir = configuration.get(
        "convoy_snippet_output_dir",
        SNIPPET_DIRECTORY,
    )
    snippet_directory = normalise_path(Path(str(configured_snippet_dir)), root)
    output_directory = normalise_path(OUTPUT_DIRECTORY, root)
    ground_truth_csv = normalise_path(GROUND_TRUTH_CSV, root)

    frame_base = finite_int(
        configuration.get("detector_frame_count_base"),
        DETECTOR_FRAME_COUNT_BASE_FALLBACK,
    )
    if frame_base not in {0, 1}:
        frame_base = DETECTOR_FRAME_COUNT_BASE_FALLBACK

    print(f"Repository root: {root}")
    print(f"Configuration: {configuration_source}")
    print("YOLO CSV roots:")
    for path in yolo_roots:
        print(f"  {path} {'[exists]' if path.exists() else '[missing]'}")
    print("Source video roots:")
    for path in video_roots:
        print(f"  {path} {'[exists]' if path.exists() else '[missing]'}")

    return ProjectPaths(
        repository_root=root,
        configuration_source=configuration_source,
        yolo_roots=yolo_roots,
        video_roots=video_roots,
        snippet_directory=snippet_directory,
        output_directory=output_directory,
        ground_truth_csv=ground_truth_csv,
        detector_frame_count_base=int(frame_base),
    )


# =============================================================================
# CONTEXT CSV DISCOVERY
# =============================================================================


def context_csv_candidates(root: Path, explicit: Optional[Path], pattern: str) -> list[Path]:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(normalise_path(explicit, root))

    conventional_directories = [
        root / "data",
        root,
        root / "outputs",
        root / "results",
    ]
    for directory in conventional_directories:
        if not directory.exists() or not directory.is_dir():
            continue
        candidates.extend(sorted(directory.glob(pattern)))

    # Search the repository only when conventional locations did not contain a
    # matching file. This avoids repeatedly walking large mounted data roots.
    if not candidates:
        try:
            candidates.extend(sorted(root.rglob(pattern)))
        except OSError:
            pass

    return [path for path in deduplicate_paths(candidates) if path.is_file()]


def find_sequence_row_in_files(
    video: Path,
    files: list[Path],
) -> tuple[dict[str, str], Optional[Path]]:
    source_id = source_id_from_name(video.name)
    snippet_start, snippet_end = frame_range_from_name(video.name)

    single_source_matches: list[tuple[dict[str, str], Path]] = []
    for path in files:
        for row in read_rows(path):
            snippet_name = Path(str(row.get("snippet_path", "") or "")).name
            if snippet_name == video.name:
                return row, path

            if str(row.get("source_video_id", "") or "").strip() != source_id:
                continue

            row_start = finite_int(row.get("snippet_start_source_frame"))
            row_end = finite_int(row.get("snippet_end_source_frame"))
            if (
                snippet_start is not None
                and snippet_end is not None
                and row_start == snippet_start
                and row_end == snippet_end
            ):
                return row, path
            single_source_matches.append((row, path))

    if len(single_source_matches) == 1:
        return single_source_matches[0]
    return {}, None


def find_member_rows_in_files(
    sequence_row: dict[str, str],
    files: list[Path],
) -> tuple[list[dict[str, str]], Optional[Path]]:
    sequence_id = str(sequence_row.get("sequence_id", "") or "").strip()
    convoy_id = str(sequence_row.get("candidate_convoy_id", "") or "").strip()
    if not sequence_id and not convoy_id:
        return [], None

    for path in files:
        matches = []
        for row in read_rows(path):
            if sequence_id and str(row.get("sequence_id", "") or "").strip() == sequence_id:
                matches.append(row)
            elif (
                not sequence_id
                and convoy_id
                and str(row.get("candidate_convoy_id", "") or "").strip() == convoy_id
            ):
                matches.append(row)
        if matches:
            return matches, path
    return [], None


# =============================================================================
# SOURCE VIDEO AND DETECTOR CSV DISCOVERY
# =============================================================================


def find_source_video(source_video_id: str, roots: list[Path]) -> Optional[Path]:
    exact_matches: list[Path] = []
    prefix_matches: list[Path] = []

    for root in roots:
        if not root.exists():
            continue
        if root.is_file():
            candidates = [root]
        else:
            candidates = []
            for extension in VIDEO_EXTENSIONS:
                candidates.extend(root.rglob(f"{source_video_id}{extension}"))
                candidates.extend(root.rglob(f"{source_video_id}{extension.upper()}"))
            if not candidates:
                candidates.extend(root.rglob(f"{source_video_id}*"))

        for path in candidates:
            if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            if path.stem == source_video_id:
                exact_matches.append(path.resolve())
            elif path.stem.startswith(source_video_id):
                prefix_matches.append(path.resolve())

    matches = deduplicate_paths([*exact_matches, *prefix_matches])
    if not matches:
        return None

    # Prefer exact names, then the largest file, which is usually the clean
    # source rather than a short derivative.
    matches.sort(
        key=lambda path: (
            path.stem == source_video_id,
            path.stat().st_size if path.exists() else 0,
        ),
        reverse=True,
    )
    return matches[0]


def parse_detector_filename(path: Path) -> Optional[tuple[str, float, float]]:
    try:
        source_id, start_text, fps_text = path.stem.rsplit("_", 2)
    except ValueError:
        return None
    start = finite_float(start_text)
    fps = finite_float(fps_text)
    if not source_id or start is None or fps is None or fps <= 0:
        return None
    return source_id, float(start), float(fps)


def detector_csv_candidates(source_video_id: str, roots: list[Path]) -> list[Path]:
    output: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        if root.is_file():
            candidates = [root]
        else:
            candidates = list(root.rglob(f"{source_video_id}_*_*.csv"))
        for path in candidates:
            parsed = parse_detector_filename(path)
            if parsed is not None and parsed[0] == source_video_id:
                output.append(path.resolve())
    return deduplicate_paths(output)


def detector_column(row: dict[str, str], names: Iterable[str]) -> str:
    lower_map = {str(key).lower(): key for key in row}
    for name in names:
        key = lower_map.get(str(name).lower())
        if key is not None:
            return str(row.get(key, "") or "")
    return ""


def inspect_detector_segment(
    path: Path,
    source_start_seconds: float,
    source_end_seconds: float,
    csv_frame_base: int,
) -> Optional[DetectorSegment]:
    parsed = parse_detector_filename(path)
    if parsed is None:
        return None
    source_id, segment_start_seconds, detector_fps = parsed

    local_start = int(
        math.floor((source_start_seconds - segment_start_seconds) * detector_fps)
    ) + int(csv_frame_base)
    local_end = int(
        math.ceil((source_end_seconds - segment_start_seconds) * detector_fps)
    ) + int(csv_frame_base)

    if local_end < csv_frame_base:
        return None
    local_start = max(int(csv_frame_base), local_start)

    rows_in_window = 0
    traffic_light_rows = 0
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                frame = finite_int(detector_column(row, ["frame-count", "frame_count", "frame"]))
                if frame is None or frame < local_start or frame > local_end:
                    continue
                rows_in_window += 1
                yolo_class = finite_int(detector_column(row, ["yolo-id", "yolo_id", "class", "class_id"]))
                if yolo_class == TRAFFIC_LIGHT_YOLO_CLASS:
                    traffic_light_rows += 1
    except (OSError, csv.Error) as exc:
        print(f"Could not inspect detector CSV {path}: {exc}")
        return None

    if rows_in_window == 0:
        return None

    return DetectorSegment(
        path=path,
        source_video_id=source_id,
        segment_start_seconds=segment_start_seconds,
        detector_fps=detector_fps,
        csv_frame_base=int(csv_frame_base),
        local_start_frame=int(local_start),
        local_end_frame=int(local_end),
        rows_in_window=int(rows_in_window),
        traffic_light_rows_in_window=int(traffic_light_rows),
    )


def choose_detector_segment(
    source_video_id: str,
    source_start_seconds: float,
    source_end_seconds: float,
    roots: list[Path],
    csv_frame_base: int,
) -> Optional[DetectorSegment]:
    paths = detector_csv_candidates(source_video_id, roots)
    if not paths:
        return None

    inspected = []
    for path in paths:
        parsed = parse_detector_filename(path)
        if parsed is None:
            continue
        _, segment_start, _ = parsed
        # Segments beginning after the requested interval cannot contain it.
        if segment_start > source_end_seconds:
            continue
        segment = inspect_detector_segment(
            path,
            source_start_seconds,
            source_end_seconds,
            csv_frame_base,
        )
        if segment is not None:
            inspected.append(segment)

    if not inspected:
        return None

    inspected.sort(
        key=lambda item: (
            item.traffic_light_rows_in_window,
            item.rows_in_window,
            item.segment_start_seconds,
        ),
        reverse=True,
    )
    return inspected[0]


# =============================================================================
# FRAME READING AND STORYBOARD CREATION
# =============================================================================


def read_frame_at_seconds(video: Path, source_seconds: float) -> Optional[Any]:
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            return None
        capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, source_seconds) * 1000.0)
        ok, frame = capture.read()
        return frame if ok and frame is not None else None
    finally:
        capture.release()


def read_sampled_frames(
    video: Path,
    start_seconds: float,
    end_seconds: float,
    count: int,
) -> tuple[list[Any], list[float]]:
    fps, frame_count, _, _ = video_metadata(video)
    duration = frame_count / fps
    start = clamp(start_seconds, 0.0, max(0.0, duration - 1.0 / fps))
    end = clamp(end_seconds, start + 1.0 / fps, duration)

    margin = min(0.25, max(0.0, (end - start) * 0.05))
    first = start + margin
    last = max(first, end - margin)
    if count <= 1:
        times = [(first + last) / 2.0]
    else:
        times = [
            first + (last - first) * index / (count - 1)
            for index in range(count)
        ]

    frames: list[Any] = []
    accepted_times: list[float] = []
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {video}")
        for timestamp in times:
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
            ok, frame = capture.read()
            if ok and frame is not None:
                frames.append(frame)
                accepted_times.append(timestamp)
    finally:
        capture.release()

    if not frames:
        raise ValueError(f"No readable frames in {video}")
    return frames, accepted_times


def font(size: int) -> ImageFont.ImageFont:
    paths = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Helvetica.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in paths:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def to_pil(frame: Any) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def fit(image: Image.Image, width: int, height: int) -> Image.Image:
    source = image.copy()
    source.thumbnail((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), "white")
    canvas.paste(source, ((width - source.width) // 2, (height - source.height) // 2))
    return canvas


def make_storyboard(
    frames: list[Any],
    times: list[float],
    output: Path,
) -> Path:
    tile_width = 480
    tile_height = 300
    caption_height = 40
    gap = 8
    board = Image.new(
        "RGB",
        (
            len(frames) * tile_width + max(0, len(frames) - 1) * gap,
            tile_height + caption_height,
        ),
        "white",
    )
    draw = ImageDraw.Draw(board)
    x = 0
    for index, frame in enumerate(frames):
        board.paste(fit(to_pil(frame), tile_width, tile_height), (x, 0))
        timestamp = times[index] if index < len(times) else 0.0
        draw.text(
            (x + 10, tile_height + 7),
            f"Frame {index + 1}, source time {timestamp:.2f} s",
            fill="black",
            font=font(20),
        )
        x += tile_width + gap
    output.parent.mkdir(parents=True, exist_ok=True)
    board.save(output, quality=95)
    return output


# =============================================================================
# CANDIDATES FROM CONTEXT OUTPUTS
# =============================================================================


def record_box(record: dict[str, Any]) -> Optional[tuple[float, float, float, float]]:
    bbox = parse_json(record.get("bbox"))
    if bbox is None and isinstance(record.get("bbox"), (dict, list, tuple)):
        bbox = record.get("bbox")

    values: Optional[list[Any]] = None
    if isinstance(bbox, dict):
        values = [bbox.get("x1"), bbox.get("y1"), bbox.get("x2"), bbox.get("y2")]
    elif isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        values = list(bbox[:4])
    elif all(key in record for key in ("x1", "y1", "x2", "y2")):
        values = [record.get("x1"), record.get("y1"), record.get("x2"), record.get("y2")]

    if values is not None:
        numbers = [finite_float(value) for value in values]
        if all(value is not None for value in numbers):
            x1, y1, x2, y2 = [float(value) for value in numbers if value is not None]
            image_width = finite_float(record.get("image_width", record.get("frame_width")))
            image_height = finite_float(record.get("image_height", record.get("frame_height")))
            if max(abs(x1), abs(x2)) > 2.0 and image_width and image_width > 0:
                x1, x2 = x1 / image_width, x2 / image_width
            if max(abs(y1), abs(y2)) > 2.0 and image_height and image_height > 0:
                y1, y2 = y1 / image_height, y2 / image_height
            if 0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0:
                return x1, y1, x2, y2

    centre_x = finite_float(record.get("centre_x"))
    centre_y = finite_float(record.get("centre_y"))
    width = finite_float(record.get("width"), 0.025) or 0.025
    height = finite_float(record.get("height"), 0.055) or 0.055
    if (
        centre_x is not None
        and centre_y is not None
        and 0.0 <= centre_x <= 1.0
        and 0.0 <= centre_y <= 1.0
    ):
        return (
            clamp(centre_x - width / 2.0, 0.0, 1.0),
            clamp(centre_y - height / 2.0, 0.0, 1.0),
            clamp(centre_x + width / 2.0, 0.0, 1.0),
            clamp(centre_y + height / 2.0, 0.0, 1.0),
        )
    return None


def collect_records(value: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []

    def visit(item: Any) -> None:
        if isinstance(item, dict):
            if record_box(item) is not None:
                found.append(item)
            for nested in item.values():
                if isinstance(nested, (dict, list, tuple)):
                    visit(nested)
        elif isinstance(item, (list, tuple)):
            for nested in item:
                visit(nested)

    visit(value)
    return found


def context_observations(
    sequence_row: dict[str, str],
    member_rows: list[dict[str, str]],
    source_video_fps: float,
) -> list[Observation]:
    records: list[dict[str, Any]] = []
    for row in [sequence_row, *member_rows]:
        for key in (
            "traffic_light_all_detections",
            "traffic_light_candidate_detections",
            "traffic_light_observations",
        ):
            parsed = parse_json(row.get(key))
            if parsed is not None:
                records.extend(collect_records(parsed))

        selected = parse_json(row.get("traffic_light_bbox"))
        if isinstance(selected, dict):
            selected = dict(selected)
            selected.setdefault("raw_class", row.get("traffic_light_raw_class", ""))
            selected.setdefault("confidence", row.get("traffic_light_confidence", 0))
            selected.setdefault("frame", row.get("traffic_light_frame", -1))
            records.append(selected)

    segment_start = finite_float(sequence_row.get("segment_start_seconds"), 0.0) or 0.0
    detector_fps = finite_float(sequence_row.get("fps"), source_video_fps) or source_video_fps
    csv_base = finite_int(sequence_row.get("csv_frame_base"), 1) or 1

    output: dict[tuple[Any, ...], Observation] = {}
    for record in records:
        box = record_box(record)
        if box is None:
            continue
        x1, y1, x2, y2 = box
        frame_count = finite_int(record.get("frame"), -1) or -1
        source_seconds = segment_start + (frame_count - csv_base) / detector_fps
        raw_class = str(
            record.get("raw_class", record.get("class_name", record.get("label", "traffic_light")))
            or "traffic_light"
        )
        track_id = str(record.get("track_id", record.get("cluster_id", "context")) or "context")
        observation = Observation(
            frame_count=frame_count,
            source_seconds=float(source_seconds),
            centre_x=(x1 + x2) / 2.0,
            centre_y=(y1 + y2) / 2.0,
            width=x2 - x1,
            height=y2 - y1,
            confidence=finite_float(record.get("confidence"), 0.0) or 0.0,
            track_id=track_id,
            raw_class=raw_class,
        )
        key = (
            frame_count,
            raw_class,
            round(observation.centre_x, 4),
            round(observation.centre_y, 4),
        )
        previous = output.get(key)
        if previous is None or observation.confidence > previous.confidence:
            output[key] = observation
    return list(output.values())


# =============================================================================
# CANDIDATES FROM ORIGINAL YOLO CSV
# =============================================================================


def yolo_observations(segment: DetectorSegment) -> list[Observation]:
    best_per_track_frame: dict[tuple[str, int], Observation] = {}
    with segment.path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            frame_count = finite_int(
                detector_column(row, ["frame-count", "frame_count", "frame"])
            )
            if (
                frame_count is None
                or frame_count < segment.local_start_frame
                or frame_count > segment.local_end_frame
            ):
                continue

            yolo_class = finite_int(
                detector_column(row, ["yolo-id", "yolo_id", "class", "class_id"])
            )
            if yolo_class != TRAFFIC_LIGHT_YOLO_CLASS:
                continue

            centre_x = finite_float(detector_column(row, ["x-center", "x_center", "centre_x"]))
            centre_y = finite_float(detector_column(row, ["y-center", "y_center", "centre_y"]))
            width = finite_float(detector_column(row, ["width", "w"]))
            height = finite_float(detector_column(row, ["height", "h"]))
            confidence = finite_float(detector_column(row, ["confidence", "conf"]), 0.0) or 0.0
            track_id = detector_column(row, ["unique-id", "unique_id", "track_id", "id"]).strip()

            if (
                centre_x is None
                or centre_y is None
                or width is None
                or height is None
                or width <= 0
                or height <= 0
                or not (0.0 <= centre_x <= 1.0)
                or not (0.0 <= centre_y <= 1.0)
            ):
                continue

            source_seconds = segment.segment_start_seconds + (
                frame_count - segment.csv_frame_base
            ) / segment.detector_fps
            observation = Observation(
                frame_count=int(frame_count),
                source_seconds=float(source_seconds),
                centre_x=float(centre_x),
                centre_y=float(centre_y),
                width=float(width),
                height=float(height),
                confidence=float(confidence),
                track_id=track_id or f"frame_{frame_count}",
                raw_class="generic_yolo_traffic_light",
            )
            key = (observation.track_id, observation.frame_count)
            previous = best_per_track_frame.get(key)
            if previous is None or observation.confidence > previous.confidence:
                best_per_track_frame[key] = observation

    return list(best_per_track_frame.values())


# =============================================================================
# TRACK CLUSTERING AND CANDIDATE BOARDS
# =============================================================================


def make_candidates(observations: list[Observation], source: str) -> list[Candidate]:
    if not observations:
        return []

    # Prefer project tracker IDs when present. Context observations without a
    # useful stable ID are spatially clustered below.
    grouped: dict[str, list[Observation]] = {}
    untracked: list[Observation] = []
    for observation in observations:
        track_id = str(observation.track_id or "").strip()
        if track_id and track_id not in {"context", "unknown", "-1"}:
            grouped.setdefault(track_id, []).append(observation)
        else:
            untracked.append(observation)

    spatial_clusters: list[list[Observation]] = []
    for observation in sorted(untracked, key=lambda item: item.source_seconds):
        best_index: Optional[int] = None
        best_distance = float("inf")
        for index, cluster in enumerate(spatial_clusters):
            centre_x = statistics.median(item.centre_x for item in cluster)
            centre_y = statistics.median(item.centre_y for item in cluster)
            scale = max(
                statistics.median(item.width for item in cluster),
                statistics.median(item.height for item in cluster),
                observation.width,
                observation.height,
                0.02,
            )
            distance = math.hypot(
                observation.centre_x - centre_x,
                observation.centre_y - centre_y,
            )
            allowed = max(0.035, 2.5 * scale)
            if distance <= allowed and distance < best_distance:
                best_index = index
                best_distance = distance
        if best_index is None:
            spatial_clusters.append([observation])
        else:
            spatial_clusters[best_index].append(observation)

    for index, cluster in enumerate(spatial_clusters):
        grouped[f"spatial_{index + 1}"] = cluster

    summaries: list[dict[str, Any]] = []
    for track_id, track in grouped.items():
        # Deduplicate frames and retain the most confident observation.
        best_by_frame: dict[int, Observation] = {}
        for observation in track:
            previous = best_by_frame.get(observation.frame_count)
            if previous is None or observation.confidence > previous.confidence:
                best_by_frame[observation.frame_count] = observation
        track = sorted(best_by_frame.values(), key=lambda item: item.source_seconds)
        if not track:
            continue

        summaries.append(
            {
                "centre_x": statistics.median(item.centre_x for item in track),
                "centre_y": statistics.median(item.centre_y for item in track),
                "width": statistics.median(item.width for item in track),
                "height": statistics.median(item.height for item in track),
                "observation_count": len(track),
                "mean_confidence": statistics.fmean(item.confidence for item in track),
                "raw_classes": [
                    value
                    for value, _ in Counter(item.raw_class for item in track).most_common()
                ],
                "source": source,
                "track_id": track_id,
                "observations": track,
            }
        )

    sufficiently_supported = [
        summary
        for summary in summaries
        if int(summary["observation_count"]) >= MIN_TRACK_OBSERVATIONS
    ]
    if sufficiently_supported:
        summaries = sufficiently_supported

    summaries.sort(
        key=lambda item: (
            int(item["observation_count"]),
            float(item["mean_confidence"]),
            float(item["width"]) * float(item["height"]),
        ),
        reverse=True,
    )
    summaries = summaries[:MAX_CANDIDATES]

    # IDs remain deterministic and correspond to visual reading order.
    summaries.sort(
        key=lambda item: (
            round(float(item["centre_y"]) / 0.12),
            float(item["centre_x"]),
        )
    )

    return [
        Candidate(candidate_id=f"TL{index + 1}", **summary)
        for index, summary in enumerate(summaries)
    ]


def normalised_box_to_pixels(
    box: tuple[float, float, float, float],
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return (
        int(round(clamp(x1, 0.0, 1.0) * frame_width)),
        int(round(clamp(y1, 0.0, 1.0) * frame_height)),
        int(round(clamp(x2, 0.0, 1.0) * frame_width)),
        int(round(clamp(y2, 0.0, 1.0) * frame_height)),
    )


def expanded_box(
    box: tuple[float, float, float, float],
    expansion: float,
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    centre_x = (x1 + x2) / 2.0
    centre_y = (y1 + y2) / 2.0
    width = max(0.035, (x2 - x1) * expansion)
    height = max(0.07, (y2 - y1) * expansion)
    return (
        clamp(centre_x - width / 2.0, 0.0, 1.0),
        clamp(centre_y - height / 2.0, 0.0, 1.0),
        clamp(centre_x + width / 2.0, 0.0, 1.0),
        clamp(centre_y + height / 2.0, 0.0, 1.0),
    )


def crop_observation(frame: Any, observation: Observation) -> Image.Image:
    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = normalised_box_to_pixels(
        expanded_box(observation.box, CROP_EXPANSION),
        frame_width,
        frame_height,
    )
    x1 = clamp(x1, 0, max(0, frame_width - 1))
    y1 = clamp(y1, 0, max(0, frame_height - 1))
    x2 = clamp(max(x1 + 1, x2), 1, frame_width)
    y2 = clamp(max(y1 + 1, y2), 1, frame_height)
    crop = frame[int(y1) : int(y2), int(x1) : int(x2)]
    return to_pil(crop) if crop.size else Image.new("RGB", (240, 180), "white")


def quantile_observations(
    observations: list[Observation],
    count: int,
) -> list[Observation]:
    if not observations:
        return []
    ordered = sorted(observations, key=lambda item: item.source_seconds)
    if count <= 1 or len(ordered) == 1:
        return [ordered[len(ordered) // 2]]
    indices = {
        int(round(index * (len(ordered) - 1) / (count - 1)))
        for index in range(count)
    }
    return [ordered[index] for index in sorted(indices)]


def make_candidate_board(
    source_video: Path,
    overview_frame: Any,
    overview_seconds: float,
    candidates: list[Candidate],
    output: Path,
) -> Optional[Path]:
    if not candidates:
        return None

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
        observation = candidate.nearest_observation(overview_seconds)
        box = observation.box if observation is not None else candidate.box
        colour = palette[index % len(palette)]
        x1, y1, x2, y2 = normalised_box_to_pixels(box, frame_width, frame_height)
        cv2.rectangle(labelled, (x1, y1), (x2, y2), colour, 3)
        cv2.putText(
            labelled,
            candidate.candidate_id,
            (max(0, x1), max(24, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            colour,
            2,
            cv2.LINE_AA,
        )

    overview = to_pil(labelled)
    overview.thumbnail((1600, 900), Image.Resampling.LANCZOS)

    label_width = 250
    crop_width = 360
    row_height = 270
    text_font = font(22)
    board_width = label_width + CANDIDATE_TEMPORAL_CROPS * crop_width
    crops_board = Image.new(
        "RGB",
        (board_width, len(candidates) * row_height),
        "white",
    )
    draw = ImageDraw.Draw(crops_board)

    for row_index, candidate in enumerate(candidates):
        y = row_index * row_height
        class_summary = ", ".join(candidate.raw_classes[:3]) or "unknown"
        draw.multiline_text(
            (10, y + 12),
            (
                f"{candidate.candidate_id}\n"
                f"source: {candidate.source}\n"
                f"track: {candidate.track_id}\n"
                f"views: {candidate.observation_count}\n"
                f"mean confidence: {candidate.mean_confidence:.2f}\n"
                f"{class_summary}"
            ),
            fill="black",
            font=text_font,
            spacing=3,
        )

        selected = quantile_observations(
            candidate.observations,
            CANDIDATE_TEMPORAL_CROPS,
        )
        for column_index in range(CANDIDATE_TEMPORAL_CROPS):
            x = label_width + column_index * crop_width
            if column_index >= len(selected):
                crop = Image.new("RGB", (crop_width - 8, row_height - 8), "white")
            else:
                observation = selected[column_index]
                frame = read_frame_at_seconds(source_video, observation.source_seconds)
                if frame is None:
                    crop = Image.new("RGB", (crop_width - 8, row_height - 8), "white")
                else:
                    crop = fit(
                        crop_observation(frame, observation),
                        crop_width - 8,
                        row_height - 34,
                    )
                    crop_draw = ImageDraw.Draw(crop)
                    crop_draw.text(
                        (8, crop.height - 28),
                        f"{observation.source_seconds:.2f} s",
                        fill="black",
                        font=font(18),
                    )
            crops_board.paste(crop, (x, y))

    combined = Image.new(
        "RGB",
        (max(board_width, overview.width), overview.height + 12 + crops_board.height),
        "white",
    )
    combined.paste(overview, ((combined.width - overview.width) // 2, 0))
    combined.paste(crops_board, (0, overview.height + 12))
    output.parent.mkdir(parents=True, exist_ok=True)
    combined.save(output, quality=95)
    return output


# =============================================================================
# EXISTING ALGORITHM BASELINE
# =============================================================================


def nearest_candidate_id(
    box: Optional[tuple[float, float, float, float]],
    candidates: list[Candidate],
) -> Optional[str]:
    if box is None or not candidates:
        return None
    centre_x = (box[0] + box[2]) / 2.0
    centre_y = (box[1] + box[3]) / 2.0
    return min(
        candidates,
        key=lambda item: math.hypot(
            centre_x - item.centre_x,
            centre_y - item.centre_y,
        ),
    ).candidate_id


def current_result(
    sequence_row: dict[str, str],
    member_rows: list[dict[str, str]],
    candidates: list[Candidate],
) -> dict[str, Any]:
    if not sequence_row and not member_rows:
        return result_error(
            "current_algorithm",
            "",
            "not_available",
            "No matching sequence context row was found",
        )

    known_rows = [
        row
        for row in member_rows
        if str(row.get("traffic_light_status", "") or "").strip() == "known"
        and str(row.get("traffic_light_state", "unknown") or "unknown").strip().lower()
        != "unknown"
    ]
    selected = known_rows[0] if known_rows else (member_rows[0] if member_rows else sequence_row)

    status = str(
        selected.get(
            "traffic_light_status",
            sequence_row.get("traffic_light_context_status", "unknown"),
        )
        or "unknown"
    ).strip()
    state = str(
        selected.get(
            "traffic_light_state",
            sequence_row.get("traffic_light_consensus_state", "unknown"),
        )
        or "unknown"
    ).strip().lower()
    if state not in VALID_STATES:
        state = "unknown"

    ambiguous = str(selected.get("traffic_light_ambiguous", "") or "").lower() in {
        "true",
        "1",
        "yes",
    }
    score = finite_float(selected.get("traffic_light_selected_score"), 0.0) or 0.0
    confidence = finite_float(selected.get("traffic_light_confidence"), 0.0) or 0.0
    margin = finite_float(selected.get("traffic_light_relevance_margin"), 0.0) or 0.0

    selected_bbox = parse_json(selected.get("traffic_light_bbox"))
    box = record_box(selected_bbox) if isinstance(selected_bbox, dict) else None

    if status == "known" and state != "unknown" and not ambiguous:
        decision = "confident"
    elif status in {"no_detection", "not_requested", "model_unavailable"}:
        decision = "no_relevant_signal"
    else:
        decision = "uncertain"

    return {
        "method": "current_algorithm",
        "model_id": "",
        "decision": decision,
        "relevant_candidate_id": nearest_candidate_id(box, candidates),
        "signal_state": state,
        "relevance_confidence": round(score, 4),
        "state_confidence": round(confidence, 4),
        "ego_manoeuvre": str(
            sequence_row.get("post_sequence_ego_manoeuvre", "unknown") or "unknown"
        ),
        "reason_category": str(
            selected.get("traffic_light_relevance", status) or status
        ),
        "evidence": (
            f"status={status}; selected_score={score:.4f}; "
            f"margin={margin:.4f}; ambiguous={ambiguous}"
        ),
        "raw_response": "",
    }


# =============================================================================
# GEMMA 4 INFERENCE
# =============================================================================


SYSTEM_PROMPT = """
You are a conservative traffic signal annotation model for forward facing
research dashcam video. Determine which motor vehicle traffic light controls the
ego vehicle's current approach and identify its visible state.

Never choose a signal merely because it is bright, central, stable or green.
Exclude cross traffic, opposing traffic, another turning lane, pedestrian,
bicycle and public transport signals, advertisements, reflections and signs.
Use only visible evidence and abstain whenever the signal or its state cannot be
resolved. Return exactly one JSON object and no prose.
""".strip()


FULL_PROMPT = """
The image is a chronological storyboard from a clean forward facing dashcam
video. Frames progress from left to right.

Identify the motor vehicle traffic light controlling the ego vehicle's current
approach. Estimate its state only when the lamp itself is visually resolvable.

Return exactly this JSON schema:
{
  "decision": "confident|uncertain|no_relevant_signal|insufficient_resolution",
  "relevant_candidate_id": null,
  "relevant_box_2d": [y1, x1, y2, x2] or null,
  "signal_state": "red|yellow|red_yellow|green|off|unknown",
  "relevance_confidence": 0.0,
  "state_confidence": 0.0,
  "ego_manoeuvre": "straight|left|right|stopped|unknown",
  "reason_category": "short_machine_readable_category",
  "evidence": "one short statement describing visible evidence"
}

Coordinates use a 0 to 1000 grid on the storyboard. Use unknown when colour is
not visibly resolved. Do not infer state solely from road user behaviour.
""".strip()


CROP_PROMPT = """
Image 1 is a chronological clean full scene storyboard. Image 2 shows numbered
traffic light candidates. The upper part shows candidate locations in one full
scene frame. Each lower row shows temporal crops for the same candidate.

Select only the motor vehicle signal controlling the ego vehicle's current
approach. A detected candidate is not necessarily relevant. Reject cross
traffic, opposing traffic, signals for a different turn lane, pedestrian,
bicycle and public transport signals, advertisements and reflections.

Return exactly this JSON schema:
{
  "decision": "confident|uncertain|no_relevant_signal|insufficient_resolution",
  "relevant_candidate_id": "TL1|TL2|...|null",
  "relevant_box_2d": null,
  "signal_state": "red|yellow|red_yellow|green|off|unknown",
  "relevance_confidence": 0.0,
  "state_confidence": 0.0,
  "ego_manoeuvre": "straight|left|right|stopped|unknown",
  "reason_category": "short_machine_readable_category",
  "evidence": "one short statement describing visible evidence"
}

Abstain when no candidate can be linked to the ego approach or when the lamp is
too small, blurred, occluded or inconsistent.
""".strip()


def result_error(
    method: str,
    model_id: str,
    decision: str,
    evidence: str,
) -> dict[str, Any]:
    return {
        "method": method,
        "model_id": model_id,
        "decision": decision,
        "relevant_candidate_id": None,
        "signal_state": "unknown",
        "relevance_confidence": 0.0,
        "state_confidence": 0.0,
        "ego_manoeuvre": "unknown",
        "reason_category": "not_run" if decision == "not_available" else "inference_error",
        "evidence": evidence,
        "raw_response": "",
    }


def _torch_mps_available(torch_module: Any) -> bool:
    backend = getattr(getattr(torch_module, "backends", None), "mps", None)
    if backend is None:
        return False
    try:
        return bool(backend.is_available())
    except Exception:
        return False


def _model_has_meta_tensors(model: Any) -> bool:
    try:
        if any(bool(getattr(parameter, "is_meta", False)) for parameter in model.parameters()):
            return True
        if any(bool(getattr(buffer, "is_meta", False)) for buffer in model.buffers()):
            return True
    except Exception:
        return True
    return False


def _resolved_mps_dtype(torch_module: Any) -> Any:
    normalised = str(MPS_MODEL_DTYPE).strip().lower()
    if normalised in {"float16", "fp16", "half"}:
        return torch_module.float16
    if normalised in {"float32", "fp32"}:
        return torch_module.float32
    raise ValueError(
        "MPS_MODEL_DTYPE must be either 'float16' or 'float32'"
    )


def _attach_runtime_metadata(
    model: Any,
    *,
    load_mode: str,
    input_device: Any,
) -> None:
    setattr(model, "_comparison_load_mode", str(load_mode))
    setattr(model, "_comparison_input_device", input_device)


def _load_explicit_mps_model(
    model_class: Any,
    model_id: str,
    token: Optional[str],
    torch_module: Any,
) -> Any:
    dtype = _resolved_mps_dtype(torch_module)

    # low_cpu_mem_usage=False deliberately avoids Accelerate's empty/meta model
    # initialisation. E4B is small enough to materialise on the CPU first.
    model = model_class.from_pretrained(
        model_id,
        dtype=dtype,
        device_map=None,
        low_cpu_mem_usage=False,
        token=token,
    )
    if _model_has_meta_tensors(model):
        raise RuntimeError(
            f"{model_id} still contains meta tensors after explicit loading"
        )

    device = torch_module.device("mps")
    model = model.to(device)
    if _model_has_meta_tensors(model):
        raise RuntimeError(
            f"{model_id} contains meta tensors after moving to MPS"
        )

    _attach_runtime_metadata(
        model,
        load_mode="explicit_mps_full_materialisation",
        input_device=device,
    )
    return model


def _load_cpu_model(
    model_class: Any,
    model_id: str,
    token: Optional[str],
    torch_module: Any,
) -> Any:
    model = model_class.from_pretrained(
        model_id,
        dtype="auto",
        device_map=None,
        low_cpu_mem_usage=False,
        token=token,
    )
    if _model_has_meta_tensors(model):
        raise RuntimeError(
            f"{model_id} contains meta tensors after CPU fallback loading"
        )

    device = torch_module.device("cpu")
    model = model.to(device)
    _attach_runtime_metadata(
        model,
        load_mode="cpu_fallback_full_materialisation",
        input_device=device,
    )
    return model


def load_model(model_id: str) -> tuple[Any, Any]:
    try:
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor
    except ImportError as exc:
        raise RuntimeError(
            "Install requirements_gemma4_comparison.txt before running this script"
        ) from exc

    token = os.environ.get(HF_TOKEN_ENVIRONMENT_VARIABLE, "").strip() or None
    processor = AutoProcessor.from_pretrained(model_id, token=token)

    mps_available = _torch_mps_available(torch)
    force_explicit_mps = (
        mps_available and model_id in FORCE_EXPLICIT_MPS_MODEL_IDS
    )

    if force_explicit_mps:
        try:
            model = _load_explicit_mps_model(
                AutoModelForMultimodalLM,
                model_id,
                token,
                torch,
            )
        except Exception as mps_exc:
            if not ALLOW_CPU_MODEL_FALLBACK:
                raise
            print(
                f"{model_id}: explicit MPS loading failed; "
                f"retrying on CPU: {mps_exc}"
            )
            gc.collect()
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
            model = _load_cpu_model(
                AutoModelForMultimodalLM,
                model_id,
                token,
                torch,
            )
    else:
        # Preserve the previously successful automatic path for CUDA and for
        # models that have already worked on this machine, such as the 12B run.
        model = AutoModelForMultimodalLM.from_pretrained(
            model_id,
            dtype="auto",
            device_map="auto",
            low_cpu_mem_usage=True,
            token=token,
        )

        if _model_has_meta_tensors(model):
            # Automatic dispatch is unusable when any parameter or buffer
            # remains on the meta device.
            del model
            gc.collect()

            if mps_available:
                try:
                    model = _load_explicit_mps_model(
                        AutoModelForMultimodalLM,
                        model_id,
                        token,
                        torch,
                    )
                except Exception as mps_exc:
                    if not ALLOW_CPU_MODEL_FALLBACK:
                        raise
                    print(
                        f"{model_id}: automatic loading left meta tensors and "
                        f"explicit MPS loading failed; retrying on CPU: {mps_exc}"
                    )
                    model = _load_cpu_model(
                        AutoModelForMultimodalLM,
                        model_id,
                        token,
                        torch,
                    )
            else:
                model = _load_cpu_model(
                    AutoModelForMultimodalLM,
                    model_id,
                    token,
                    torch,
                )
        else:
            try:
                input_device = model.get_input_embeddings().weight.device
            except Exception:
                try:
                    input_device = model.device
                except Exception:
                    input_device = next(model.parameters()).device
            _attach_runtime_metadata(
                model,
                load_mode="accelerate_device_map_auto",
                input_device=input_device,
            )

    model.eval()
    print(
        f"{model_id}: load_mode="
        f"{getattr(model, '_comparison_load_mode', 'unknown')}, "
        f"input_device="
        f"{getattr(model, '_comparison_input_device', 'unknown')}"
    )
    return model, processor


def release_model(model: Any, processor: Any) -> None:
    del model
    del processor
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except Exception:
        pass


def first_json_object(text: str) -> dict[str, Any]:
    start = text.find("{")
    if start < 0:
        raise ValueError("Model response contained no JSON object")

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if escaped:
            escaped = False
            continue
        if char == "\\" and in_string:
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                parsed = json.loads(text[start : index + 1])
                if not isinstance(parsed, dict):
                    raise ValueError("Model JSON was not an object")
                return parsed
    raise ValueError("Model response contained incomplete JSON")


def normalise_prediction(
    method: str,
    model_id: str,
    parsed: dict[str, Any],
    raw: str,
    candidates: list[Candidate],
) -> dict[str, Any]:
    decision = str(parsed.get("decision", "uncertain") or "uncertain").strip()
    if decision not in VALID_DECISIONS:
        decision = "uncertain"

    state = str(parsed.get("signal_state", "unknown") or "unknown").strip().lower()
    if state not in VALID_STATES:
        state = "unknown"

    candidate_value = parsed.get("relevant_candidate_id")
    candidate_id = (
        str(candidate_value).strip().upper()
        if candidate_value not in {None, "", "null", "None"}
        else None
    )
    valid_ids = {candidate.candidate_id for candidate in candidates}
    if candidate_id and candidate_id not in valid_ids:
        candidate_id = None

    if candidate_id is None:
        box_2d = parsed.get("relevant_box_2d")
        if isinstance(box_2d, (list, tuple)) and len(box_2d) >= 4:
            values = [finite_float(value) for value in box_2d[:4]]
            if all(value is not None for value in values):
                y1, x1, y2, x2 = [
                    clamp(float(value) / 1000.0, 0.0, 1.0)
                    for value in values
                    if value is not None
                ]
                candidate_id = nearest_candidate_id((x1, y1, x2, y2), candidates)

    relevance_confidence = clamp(
        finite_float(parsed.get("relevance_confidence"), 0.0) or 0.0,
        0.0,
        1.0,
    )
    state_confidence = clamp(
        finite_float(parsed.get("state_confidence"), 0.0) or 0.0,
        0.0,
        1.0,
    )

    if decision != "confident" and state_confidence < 0.5:
        state = "unknown"
    if decision in {"no_relevant_signal", "insufficient_resolution"}:
        candidate_id = None
        if decision == "no_relevant_signal":
            state = "unknown"

    return {
        "method": method,
        "model_id": model_id,
        "decision": decision,
        "relevant_candidate_id": candidate_id,
        "signal_state": state,
        "relevance_confidence": round(relevance_confidence, 4),
        "state_confidence": round(state_confidence, 4),
        "ego_manoeuvre": str(parsed.get("ego_manoeuvre", "unknown") or "unknown"),
        "reason_category": str(parsed.get("reason_category", "") or ""),
        "evidence": str(parsed.get("evidence", "") or ""),
        "raw_response": raw,
    }


def _validated_local_images(images: list[Path]) -> list[Path]:
    """Resolve and validate every local image before model preprocessing."""
    resolved: list[Path] = []
    for image_path in images:
        path = Path(image_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Gemma input image does not exist: {path}")
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as exc:
            raise ValueError(f"Gemma input image is unreadable: {path}: {exc}") from exc
        resolved.append(path)
    if not resolved:
        raise ValueError("At least one Gemma input image is required")
    return resolved


def _apply_chat_template_with_local_paths(
    processor: Any,
    image_paths: list[Path],
    prompt: str,
) -> Any:
    """Use plain absolute paths, not ``file://`` URIs.

    Hugging Face's image loader accepts HTTP URLs, local filesystem paths, or
    base64 data. A ``file://`` URI is neither a supported web URL nor a plain
    local path and can be misinterpreted as base64, producing an
    ``Incorrect padding`` error.
    """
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


def _apply_chat_template_with_pil_fallback(
    processor: Any,
    image_paths: list[Path],
    prompt: str,
) -> Any:
    """Preload local images with Pillow when the processor rejects path input."""
    template_content = [
        {"type": "image"}
        for _ in image_paths
    ]
    template_content.append({"type": "text", "text": prompt})
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": template_content},
    ]

    try:
        rendered_prompt = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        rendered_prompt = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    pil_images: list[Image.Image] = []
    try:
        for path in image_paths:
            with Image.open(path) as image:
                pil_images.append(image.convert("RGB").copy())

        try:
            return processor(
                text=rendered_prompt,
                images=pil_images,
                return_tensors="pt",
            )
        except (TypeError, ValueError):
            # Some processor versions expect an explicit batch dimension for
            # multiple images belonging to one conversation.
            return processor(
                text=[rendered_prompt],
                images=[pil_images],
                return_tensors="pt",
            )
    finally:
        for image in pil_images:
            image.close()


def run_model(
    model: Any,
    processor: Any,
    model_id: str,
    method: str,
    images: list[Path],
    prompt: str,
    candidates: list[Candidate],
    token_budget: int,
) -> dict[str, Any]:
    try:
        image_processor = getattr(processor, "image_processor", None)
        if image_processor is not None and hasattr(image_processor, "max_soft_tokens"):
            image_processor.max_soft_tokens = int(token_budget)

        image_paths = _validated_local_images(images)
        input_mode = "absolute_local_paths"

        try:
            inputs = _apply_chat_template_with_local_paths(
                processor,
                image_paths,
                prompt,
            )
        except Exception as path_exc:
            print(
                f"{method}: local path preprocessing failed; "
                f"retrying with Pillow images: {path_exc}"
            )
            inputs = _apply_chat_template_with_pil_fallback(
                processor,
                image_paths,
                prompt,
            )
            input_mode = "preloaded_pil_images"

        if _model_has_meta_tensors(model):
            raise RuntimeError(
                f"{model_id} contains meta tensors immediately before inference"
            )

        device = getattr(model, "_comparison_input_device", None)
        if device is None:
            try:
                device = model.get_input_embeddings().weight.device
            except Exception:
                try:
                    device = model.device
                except Exception:
                    device = next(model.parameters()).device

        if str(device) == "meta":
            raise RuntimeError(
                f"{model_id} input device resolved to meta instead of a real device"
            )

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
        result = normalise_prediction(
            method,
            model_id,
            first_json_object(raw),
            raw,
            candidates,
        )
        result["input_mode"] = input_mode
        result["model_load_mode"] = getattr(
            model,
            "_comparison_load_mode",
            "unknown",
        )
        result["runtime_device"] = str(device)
        return result
    except Exception as exc:
        result = result_error(method, model_id, "error", str(exc))
        result["input_mode"] = "failed"
        result["model_load_mode"] = getattr(
            model,
            "_comparison_load_mode",
            "unknown",
        )
        result["runtime_device"] = str(
            getattr(model, "_comparison_input_device", "unknown")
        )
        return result


# =============================================================================
# PREPARATION
# =============================================================================


def selected_videos(paths: ProjectPaths) -> list[Path]:
    if PROCESS_ALL_SNIPPETS:
        videos = sorted(paths.snippet_directory.glob(SNIPPET_GLOB))
    else:
        target = normalise_path(TARGET_VIDEO, paths.repository_root)
        videos = [target]

    missing = [path for path in videos if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing configured video files:\n" + "\n".join(str(path) for path in missing)
        )
    if not videos:
        raise FileNotFoundError(f"No snippets matched {paths.snippet_directory / SNIPPET_GLOB}")
    return videos


def resolve_source_and_window(
    requested_video: Path,
    sequence_row: dict[str, str],
    paths: ProjectPaths,
) -> tuple[Path, float, int, int, float, float, bool, str]:
    source_id = source_id_from_name(requested_video.name)
    snippet_start_frame, snippet_end_frame = frame_range_from_name(requested_video.name)

    context_video_text = str(sequence_row.get("video_path", "") or "").strip()
    if context_video_text:
        context_video = Path(context_video_text).expanduser()
        if context_video.exists():
            fps, frame_count, _, _ = video_metadata(context_video)
            start_frame = finite_int(
                sequence_row.get("snippet_start_source_frame"),
                snippet_start_frame,
            )
            end_frame = finite_int(
                sequence_row.get("snippet_end_source_frame"),
                snippet_end_frame,
            )
            if start_frame is not None and end_frame is not None:
                start_frame = max(0, min(start_frame, frame_count - 1))
                end_frame = max(start_frame, min(end_frame, frame_count - 1))
                return (
                    context_video.resolve(),
                    fps,
                    start_frame,
                    end_frame,
                    start_frame / fps,
                    (end_frame + 1) / fps,
                    True,
                    "sequence context video_path",
                )

    discovered = find_source_video(source_id, paths.video_roots)
    if discovered is not None:
        fps, frame_count, _, _ = video_metadata(discovered)
        if snippet_start_frame is None or snippet_end_frame is None:
            raise ValueError(
                "The snippet filename does not contain an absolute source frame range"
            )
        start_frame = max(0, min(snippet_start_frame, frame_count - 1))
        end_frame = max(start_frame, min(snippet_end_frame, frame_count - 1))
        return (
            discovered,
            fps,
            start_frame,
            end_frame,
            start_frame / fps,
            (end_frame + 1) / fps,
            True,
            "common.get_configs('videos') local search",
        )

    fps, frame_count, _, _ = video_metadata(requested_video)
    return (
        requested_video.resolve(),
        fps,
        0,
        frame_count - 1,
        0.0,
        frame_count / fps,
        False,
        "annotated snippet fallback",
    )


def prepare_video(
    requested_video: Path,
    paths: ProjectPaths,
    sequence_files: list[Path],
    member_files: list[Path],
) -> PreparedVideo:
    sequence_row, sequence_file = find_sequence_row_in_files(
        requested_video,
        sequence_files,
    )
    member_rows, member_file = find_member_rows_in_files(
        sequence_row,
        member_files,
    )

    (
        source_video,
        source_fps,
        source_start_frame,
        source_end_frame,
        source_start_seconds,
        source_end_seconds,
        clean_source,
        resolution_method,
    ) = resolve_source_and_window(requested_video, sequence_row, paths)

    contaminated = is_annotated(source_video) and not clean_source
    frames, times = read_sampled_frames(
        source_video,
        source_start_seconds,
        source_end_seconds,
        STORYBOARD_FRAME_COUNT,
    )

    context_candidates: list[Candidate] = []
    if sequence_row or member_rows:
        context_candidates = make_candidates(
            context_observations(sequence_row, member_rows, source_fps),
            source="context_state_detector",
        )

    detector_segment = choose_detector_segment(
        source_id_from_name(requested_video.name),
        source_start_seconds,
        source_end_seconds,
        paths.yolo_roots,
        paths.detector_frame_count_base,
    )

    yolo_candidates: list[Candidate] = []
    if detector_segment is not None:
        yolo_candidates = make_candidates(
            yolo_observations(detector_segment),
            source="generic_yolo_class_9",
        )

    if context_candidates:
        candidates = context_candidates
        candidate_source = "context_state_detector"
    else:
        candidates = yolo_candidates
        candidate_source = "generic_yolo_class_9" if yolo_candidates else "none"

    video_output = paths.output_directory / requested_video.stem
    storyboard = make_storyboard(frames, times, video_output / "storyboard.jpg")
    middle_index = len(frames) // 2
    candidate_board = make_candidate_board(
        source_video,
        frames[middle_index],
        times[middle_index],
        candidates,
        video_output / "candidate_evidence.jpg",
    )

    print(f"  Source video: {source_video}")
    print(f"  Source resolution: {resolution_method}")
    print(f"  Context CSV: {sequence_file or 'not found'}")
    print(f"  Detector CSV: {detector_segment.path if detector_segment else 'not found'}")
    print(f"  Candidate source: {candidate_source}; count={len(candidates)}")

    return PreparedVideo(
        requested_video=requested_video,
        source_video=source_video,
        source_video_fps=source_fps,
        source_start_frame=source_start_frame,
        source_end_frame=source_end_frame,
        source_start_seconds=source_start_seconds,
        source_end_seconds=source_end_seconds,
        clean_source_used=clean_source,
        contaminated_input=contaminated,
        source_resolution_method=resolution_method,
        sequence_row=sequence_row,
        member_rows=member_rows,
        sequence_context_csv=sequence_file,
        member_context_csv=member_file,
        detector_segment=detector_segment,
        candidate_source=candidate_source,
        candidates=candidates,
        storyboard_path=storyboard,
        candidate_board_path=candidate_board,
    )


# =============================================================================
# EVALUATION AND OUTPUT
# =============================================================================


def ground_truth_map(path: Path) -> dict[str, dict[str, str]]:
    return {
        str(row.get("video_name", "") or "").strip(): row
        for row in read_rows(path)
        if str(row.get("video_name", "") or "").strip()
    }


def add_scores(
    result: dict[str, Any],
    truth: Optional[dict[str, str]],
) -> dict[str, Any]:
    output = dict(result)
    if not truth:
        output.update(
            ground_truth_candidate_id="",
            ground_truth_state="",
            candidate_correct="",
            state_correct="",
            joint_correct="",
        )
        return output

    expected_candidate = str(truth.get("relevant_candidate_id", "") or "").upper()
    expected_state = str(truth.get("signal_state", "unknown") or "unknown").lower()
    predicted_candidate = str(result.get("relevant_candidate_id", "") or "").upper()
    predicted_state = str(result.get("signal_state", "unknown") or "unknown").lower()
    candidate_correct = predicted_candidate == expected_candidate
    state_correct = predicted_state == expected_state
    output.update(
        ground_truth_candidate_id=expected_candidate,
        ground_truth_state=expected_state,
        candidate_correct=candidate_correct,
        state_correct=state_correct,
        joint_correct=candidate_correct and state_correct,
    )
    return output


def candidate_payload(candidate: Candidate) -> dict[str, Any]:
    return {
        "candidate_id": candidate.candidate_id,
        "centre_x": candidate.centre_x,
        "centre_y": candidate.centre_y,
        "width": candidate.width,
        "height": candidate.height,
        "observation_count": candidate.observation_count,
        "mean_confidence": candidate.mean_confidence,
        "raw_classes": candidate.raw_classes,
        "source": candidate.source,
        "track_id": candidate.track_id,
        "first_source_seconds": (
            min(item.source_seconds for item in candidate.observations)
            if candidate.observations
            else None
        ),
        "last_source_seconds": (
            max(item.source_seconds for item in candidate.observations)
            if candidate.observations
            else None
        ),
    }


def main() -> None:
    started = time.time()
    paths = build_project_paths()
    paths.output_directory.mkdir(parents=True, exist_ok=True)

    sequence_files = context_csv_candidates(
        paths.repository_root,
        EXPLICIT_SEQUENCE_CONTEXT_CSV,
        "cyclist_crossing_sequence_context*.csv",
    )
    member_files = context_csv_candidates(
        paths.repository_root,
        EXPLICIT_MEMBER_CONTEXT_CSV,
        "cyclist_crossing_sequence_member_context*.csv",
    )

    if sequence_files:
        print("Sequence context files:")
        for path in sequence_files:
            print(f"  {path}")
    else:
        print("No sequence context CSV was found. YOLO fallback will be used.")

    prepared: list[PreparedVideo] = []
    for video in selected_videos(paths):
        print(f"Preparing: {video.name}")
        try:
            prepared.append(
                prepare_video(video, paths, sequence_files, member_files)
            )
        except Exception as exc:
            print(f"  Preparation failed: {exc}")

    if not prepared:
        raise RuntimeError("No video could be prepared")

    for item in prepared:
        if RUN_CURRENT_ALGORITHM:
            item.results.append(
                current_result(item.sequence_row, item.member_rows, item.candidates)
            )

    if RUN_E4B_FULL_SCENE or RUN_E4B_SCENE_PLUS_CROPS:
        try:
            print(f"Loading {E4B_MODEL_ID}")
            e4b_model, e4b_processor = load_model(E4B_MODEL_ID)
        except Exception as exc:
            e4b_model = None
            e4b_processor = None
            print(f"Could not load {E4B_MODEL_ID}: {exc}")

        for item in prepared:
            blocked = item.contaminated_input and not ALLOW_ANNOTATED_FALLBACK

            if RUN_E4B_FULL_SCENE:
                if blocked:
                    result = result_error(
                        "gemma4_e4b_full_scene",
                        E4B_MODEL_ID,
                        "not_available",
                        "Clean source video could not be resolved",
                    )
                elif e4b_model is None or e4b_processor is None:
                    result = result_error(
                        "gemma4_e4b_full_scene",
                        E4B_MODEL_ID,
                        "not_available",
                        "Model could not be loaded",
                    )
                else:
                    print(f"{item.requested_video.name}: Gemma 4 E4B full scene")
                    result = run_model(
                        e4b_model,
                        e4b_processor,
                        E4B_MODEL_ID,
                        "gemma4_e4b_full_scene",
                        [item.storyboard_path],
                        FULL_PROMPT,
                        item.candidates,
                        FULL_SCENE_TOKEN_BUDGET,
                    )
                item.results.append(result)

            if RUN_E4B_SCENE_PLUS_CROPS:
                if blocked:
                    result = result_error(
                        "gemma4_e4b_scene_plus_crops",
                        E4B_MODEL_ID,
                        "not_available",
                        "Clean source video could not be resolved",
                    )
                elif item.candidate_board_path is None:
                    result = result_error(
                        "gemma4_e4b_scene_plus_crops",
                        E4B_MODEL_ID,
                        "not_available",
                        "No traffic light candidates were found in context or YOLO class 9 output",
                    )
                elif e4b_model is None or e4b_processor is None:
                    result = result_error(
                        "gemma4_e4b_scene_plus_crops",
                        E4B_MODEL_ID,
                        "not_available",
                        "Model could not be loaded",
                    )
                else:
                    print(f"{item.requested_video.name}: Gemma 4 E4B scene plus crops")
                    result = run_model(
                        e4b_model,
                        e4b_processor,
                        E4B_MODEL_ID,
                        "gemma4_e4b_scene_plus_crops",
                        [item.storyboard_path, item.candidate_board_path],
                        CROP_PROMPT,
                        item.candidates,
                        CROP_TOKEN_BUDGET,
                    )
                item.results.append(result)

        if e4b_model is not None and e4b_processor is not None:
            release_model(e4b_model, e4b_processor)

    if RUN_12B_SCENE_PLUS_CROPS:
        try:
            print(f"Loading {MODEL_12B_ID}")
            model_12b, processor_12b = load_model(MODEL_12B_ID)
        except Exception as exc:
            model_12b = None
            processor_12b = None
            print(f"Could not load {MODEL_12B_ID}: {exc}")

        for item in prepared:
            blocked = item.contaminated_input and not ALLOW_ANNOTATED_FALLBACK
            if blocked:
                result = result_error(
                    "gemma4_12b_scene_plus_crops",
                    MODEL_12B_ID,
                    "not_available",
                    "Clean source video could not be resolved",
                )
            elif item.candidate_board_path is None:
                result = result_error(
                    "gemma4_12b_scene_plus_crops",
                    MODEL_12B_ID,
                    "not_available",
                    "No traffic light candidates were found in context or YOLO class 9 output",
                )
            elif model_12b is None or processor_12b is None:
                result = result_error(
                    "gemma4_12b_scene_plus_crops",
                    MODEL_12B_ID,
                    "not_available",
                    "Model could not be loaded",
                )
            else:
                print(f"{item.requested_video.name}: Gemma 4 12B scene plus crops")
                result = run_model(
                    model_12b,
                    processor_12b,
                    MODEL_12B_ID,
                    "gemma4_12b_scene_plus_crops",
                    [item.storyboard_path, item.candidate_board_path],
                    CROP_PROMPT,
                    item.candidates,
                    CROP_TOKEN_BUDGET,
                )
            item.results.append(result)

        if model_12b is not None and processor_12b is not None:
            release_model(model_12b, processor_12b)

    truth_by_video = ground_truth_map(paths.ground_truth_csv)
    all_rows: list[dict[str, Any]] = []

    for item in prepared:
        truth = truth_by_video.get(item.requested_video.name)
        scored = [add_scores(result, truth) for result in item.results]
        segment = item.detector_segment
        metadata = {
            "video_name": item.requested_video.name,
            "requested_video": str(item.requested_video),
            "source_video": str(item.source_video),
            "source_resolution_method": item.source_resolution_method,
            "source_start_frame": item.source_start_frame,
            "source_end_frame": item.source_end_frame,
            "source_start_seconds": round(item.source_start_seconds, 6),
            "source_end_seconds": round(item.source_end_seconds, 6),
            "clean_source_used": item.clean_source_used,
            "contaminated_input": item.contaminated_input,
            "sequence_context_csv": str(item.sequence_context_csv or ""),
            "member_context_csv": str(item.member_context_csv or ""),
            "detector_csv": str(segment.path if segment else ""),
            "detector_segment_start_seconds": (
                segment.segment_start_seconds if segment else ""
            ),
            "detector_fps": segment.detector_fps if segment else "",
            "detector_local_start_frame": segment.local_start_frame if segment else "",
            "detector_local_end_frame": segment.local_end_frame if segment else "",
            "candidate_source": item.candidate_source,
            "candidate_count": len(item.candidates),
        }
        rows = [{**metadata, **result} for result in scored]
        all_rows.extend(rows)

        video_output = paths.output_directory / item.requested_video.stem
        write_rows(video_output / "comparison.csv", rows)
        payload = {
            "video": metadata,
            "candidates": [candidate_payload(candidate) for candidate in item.candidates],
            "results": scored,
            "agreement": {
                "candidate_counts": dict(
                    Counter(str(row.get("relevant_candidate_id") or "none") for row in scored)
                ),
                "state_counts": dict(
                    Counter(str(row.get("signal_state") or "unknown") for row in scored)
                ),
            },
        }
        (video_output / "comparison.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    write_rows(paths.output_directory / "all_comparisons.csv", all_rows)
    print(f"Results written to: {paths.output_directory}")
    print(f"Completed in {(time.time() - started) / 60.0:.2f} minutes")


if __name__ == "__main__":
    main()
