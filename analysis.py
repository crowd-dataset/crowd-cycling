from __future__ import annotations

import ast
import os
from typing import Optional

import polars as pl
from tqdm import tqdm

import common
from custom_logger import CustomLogger
from logmod import logs
from utils.bicyclist_detect import Algorithm
from utils.convoy_context import (
    ConvoyContextAnnotator,
    ConvoyContextConfig,
    empty_member_context,
    empty_sequence_context,
)
from utils.cyclist_sequences import (
    SequenceConfig,
    build_cyclist_passage_candidates,
    empty_sequence_members,
    empty_sequence_summary,
    enrich_crossing_events,
    find_successive_sequences,
)
from utils.source_video import build_source_video_provider


logs(show_level=common.get_configs("logger_level"), show_color=True)
logger = CustomLogger(__name__)

algo = Algorithm()

MISC_FILES = {"DS_Store", ".DS_Store"}
OUTPUT_FILE_NAME = "cyclist_crossing_events.csv"
SEQUENCE_OUTPUT_FILE_NAME = "cyclist_crossing_sequences.csv"
SEQUENCE_MEMBERS_FILE_NAME = "cyclist_crossing_sequence_members.csv"
CONVOY_CANDIDATE_FILE_NAME = "cyclist_convoy_candidates.csv"
CONVOY_CANDIDATE_MEMBERS_FILE_NAME = "cyclist_convoy_candidate_members.csv"
CONVOY_CONTEXT_FILE_NAME = "cyclist_crossing_sequence_context.csv"
CONVOY_MEMBER_CONTEXT_FILE_NAME = "cyclist_crossing_sequence_member_context.csv"


def _cfg_float(key: str, default: float) -> float:
    """Read a numeric config value with a safe fallback."""
    try:
        value = common.get_configs(key)
        if value is None or value == "":
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def _cfg_int(key: str, default: int) -> int:
    """Read an integer config value with a safe fallback."""
    try:
        value = common.get_configs(key)
        if value is None or value == "":
            return int(default)
        return int(float(value))
    except Exception:
        return int(default)


def _cfg_bool(key: str, default: bool) -> bool:
    """Read a boolean config value with a safe fallback."""
    try:
        value = common.get_configs(key)
    except Exception:
        return bool(default)

    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalised = value.strip().lower()
        if normalised in {"true", "1", "yes", "y", "on"}:
            return True
        if normalised in {"false", "0", "no", "n", "off", ""}:
            return False
    return bool(default)


def _cfg_string(key: str, default: str) -> str:
    """Read a string config value with a safe fallback."""
    try:
        value = common.get_configs(key)
    except Exception:
        return str(default)
    if value is None or not str(value).strip():
        return str(default)
    return str(value).strip()


def _cfg_string_list(key: str, default: list[str]) -> list[str]:
    """Read a string-list config value with a safe fallback."""
    try:
        value = common.get_configs(key)
    except Exception:
        return list(default)
    if value is None:
        return list(default)
    if isinstance(value, (list, tuple, set)):
        result = [str(item).strip() for item in value if str(item).strip()]
        return result or list(default)
    text = str(value).strip()
    return [text] if text else list(default)


def _as_path_list(value) -> list[str]:
    """Normalise a config value into a list of folder paths."""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(v) for v in value if v is not None and str(v).strip()]
    text = str(value).strip()
    return [text] if text else []


def _repo_data_dir() -> str:
    """Return <repo_root>/data and create it if needed."""
    repo_root = getattr(common, "root_dir", None)
    if not repo_root:
        repo_root = os.path.dirname(os.path.abspath(__file__))

    out_dir = os.path.join(os.path.abspath(str(repo_root)), "data")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def _repo_path(path: str) -> str:
    """Resolve a config path against the repository root."""
    path = str(path or "").strip()
    if not path or os.path.isabs(path):
        return path
    repo_root = getattr(common, "root_dir", None) or os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(str(repo_root), path))


def _frame_count_base(configured_value: int) -> int:
    """Validate the explicit detector CSV frame-numbering convention."""
    value = int(configured_value)
    if value not in {0, 1}:
        raise ValueError("detector_frame_count_base must be either 0 or 1")
    return value


def _parse_videos_cell(value) -> list[str]:
    """
    Parse mapping.csv 'videos' cells.

    Handles:
      [abc]
      "[abc,def]"
      ["abc", "def"]
      []
    """
    if value is None:
        return []

    text = str(value).strip()
    if not text or text.lower() in {"none", "nan", "null"}:
        return []

    parsed = None
    try:
        parsed = ast.literal_eval(text)
    except Exception:
        parsed = None

    if isinstance(parsed, list):
        return [str(v).strip() for v in parsed if str(v).strip()]

    text = text.strip().strip('"').strip("'").strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]

    return [part.strip().strip('"').strip("'") for part in text.split(",") if part.strip()]


def _parse_nested_cell(value) -> list:
    """Parse list or nested-list cells from mapping.csv."""
    if value is None:
        return []

    text = str(value).strip()
    if not text or text.lower() in {"none", "nan", "null"}:
        return []

    try:
        parsed = ast.literal_eval(text)
    except Exception:
        try:
            return [float(text)]
        except Exception:
            return []

    if isinstance(parsed, list):
        return parsed

    return [parsed]


def _segment_values(values: list, video_index: int) -> list:
    """
    Get segment-level values for one video index from a mapping row.

    The mapping normally stores start_time as:
      [[start_a, start_b], [start_c]]
    where the outer list aligns with videos.
    """
    if not values:
        return []

    if len(values) > video_index and isinstance(values[video_index], list):
        return values[video_index]

    if len(values) > video_index and not any(isinstance(v, list) for v in values):
        return [values[video_index]]

    if len(values) == 1 and isinstance(values[0], list):
        return values[0]

    return []


def _number_or_none(value) -> Optional[float]:
    """Convert a value to float when possible."""
    try:
        if value is None:
            return None
        number = float(value)
        if number != number:
            return None
        return number
    except Exception:
        return None


def _row_value(row: dict, *names: str, default=""):
    """Return the first available mapping-row field."""
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return default


def _iter_mapping_segments(df_mapping: pl.DataFrame):
    """
    Yield one requested video segment at a time, driven by mapping.csv.

    Each yielded item contains video_id, segment start time and optional
    mapping metadata. The detector CSV is resolved later from the CSV index.
    """
    for row in df_mapping.iter_rows(named=True):
        videos = _parse_videos_cell(row.get("videos"))
        start_times = _parse_nested_cell(row.get("start_time"))
        end_times = _parse_nested_cell(row.get("end_time"))
        time_of_day = _parse_nested_cell(row.get("time_of_day"))
        vehicle_types = _parse_nested_cell(row.get("vehicle_type"))
        fps_values = _parse_nested_cell(row.get("fps_list"))

        for video_index, video_id in enumerate(videos):
            starts = _segment_values(start_times, video_index)
            ends = _segment_values(end_times, video_index)
            times = _segment_values(time_of_day, video_index)
            vehicles = _segment_values(vehicle_types, video_index)
            fps_for_video = _segment_values(fps_values, video_index)

            for segment_index, start_value in enumerate(starts):
                start_number = _number_or_none(start_value)
                if start_number is None:
                    continue

                end_number = None
                if segment_index < len(ends):
                    end_number = _number_or_none(ends[segment_index])

                fps_number = None
                if segment_index < len(fps_for_video):
                    fps_number = _number_or_none(fps_for_video[segment_index])

                yield {
                    "mapping_id": row.get("id"),
                    "video_id": str(video_id),
                    "segment_start_seconds": int(start_number),
                    "segment_end_seconds": end_number,
                    "time_of_day": times[segment_index] if segment_index < len(times) else "",
                    "vehicle_type": vehicles[segment_index] if segment_index < len(vehicles) else "",
                    "fps_from_mapping": fps_number,
                    "city": _row_value(row, "city", "locality", default=""),
                    "state": _row_value(row, "state", default=""),
                    "country": _row_value(row, "country", default=""),
                    "iso3": _row_value(row, "iso3", default=""),
                }


def _parse_csv_name(file_name: str) -> Optional[dict]:
    """
    Parse detector CSV names of the form:
      video_id_start_seconds_fps.csv
    """
    if not file_name.lower().endswith(".csv"):
        return None

    stem = os.path.splitext(os.path.basename(file_name))[0]
    try:
        video_id, start_text, fps_text = stem.rsplit("_", 2)
        start_seconds = int(float(start_text))
        fps = float(fps_text)
    except Exception:
        return None

    return {
        "video_key": stem,
        "video_id": video_id,
        "segment_start_seconds": start_seconds,
        "fps": fps,
    }


def _build_csv_index(data_roots: list[str]) -> dict[tuple[str, int], list[dict]]:
    """Index all detector CSV files under the configured data folders."""
    csv_index: dict[tuple[str, int], list[dict]] = {}

    for root in data_roots:
        if not os.path.exists(root):
            logger.warning(f"Data folder does not exist: {root}")
            continue

        for current_root, _, files in os.walk(root):
            for file_name in files:
                if file_name in MISC_FILES:
                    continue

                parsed = _parse_csv_name(file_name)
                if parsed is None:
                    continue

                full_path = os.path.join(current_root, file_name)
                key = (parsed["video_id"], parsed["segment_start_seconds"])
                csv_index.setdefault(key, []).append(
                    {
                        **parsed,
                        "file": file_name,
                        "path": full_path,
                    }
                )

    for matches in csv_index.values():
        matches.sort(key=lambda item: item["path"])

    return csv_index


def _read_detection_csv(path: str, min_confidence: float) -> Optional[pl.DataFrame]:
    """Read and clean one YOLO detection CSV."""
    try:
        df = pl.read_csv(path, infer_schema_length=10_000)
    except Exception as first_exc:
        # A repeated header or another malformed value can appear after Polars
        # has inferred a numeric schema. Retry as text so strict=False casts
        # below can turn only the malformed cells into nulls.
        try:
            df = pl.read_csv(path, infer_schema=False)
        except Exception as retry_exc:
            logger.warning(f"{path}: could not read CSV: {first_exc}; text retry failed: {retry_exc}")
            return None

    required_cols = {"yolo-id", "unique-id", "frame-count", "x-center", "y-center", "width", "height"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        logger.warning(f"{path}: skipping because required columns are missing: {sorted(missing_cols)}")
        return None

    def cast_numeric(column: str, dtype: pl.DataType) -> pl.Expr:
        expression = pl.col(column)
        current_dtype = df.schema[column]
        if current_dtype == pl.String or (
            dtype == pl.Int64 and current_dtype in {pl.Float32, pl.Float64, pl.Boolean}
        ):
            expression = expression.cast(pl.Utf8, strict=False).str.strip_chars()
        return expression.cast(dtype, strict=False).alias(column)

    cast_expressions = [
        cast_numeric("unique-id", pl.Int64),
        cast_numeric("yolo-id", pl.Int64),
        cast_numeric("frame-count", pl.Int64),
        cast_numeric("x-center", pl.Float64),
        cast_numeric("y-center", pl.Float64),
        cast_numeric("width", pl.Float64),
        cast_numeric("height", pl.Float64),
    ]
    if "confidence" in df.columns:
        cast_expressions.append(cast_numeric("confidence", pl.Float64))

    try:
        df = df.with_columns(cast_expressions).filter(
            (pl.col("unique-id").is_not_null())
            & (pl.col("unique-id") != -1)
            & pl.col("yolo-id").is_not_null()
            & pl.col("frame-count").is_not_null()
            & pl.col("x-center").is_not_null()
            & pl.col("x-center").is_finite()
            & pl.col("y-center").is_not_null()
            & pl.col("y-center").is_finite()
            & pl.col("width").is_not_null()
            & pl.col("width").is_finite()
            & pl.col("height").is_not_null()
            & pl.col("height").is_finite()
        )
        if "confidence" in df.columns:
            df = df.filter(
                pl.col("confidence").is_not_null()
                & pl.col("confidence").is_finite()
                & (pl.col("confidence") >= float(min_confidence))
            )
    except Exception as exc:
        logger.warning(f"{path}: could not clean detection rows: {exc}")
        return None

    if df.height == 0:
        logger.debug(f"{path}: no valid detection rows after type conversion; skipping.")

    return df


def _filter_to_candidate_bicycle_windows(
    detections: pl.DataFrame,
    candidate_lookup: pl.DataFrame,
    *,
    bicycle_class: int = 1,
) -> pl.DataFrame:
    """Keep all context rows but only candidate bicycle rows in their time windows."""
    required_candidate_columns = {
        "bicycle_id",
        "candidate_start_frame",
        "candidate_end_frame",
    }
    missing = required_candidate_columns - set(candidate_lookup.columns)
    if missing:
        raise ValueError(f"candidate lookup is missing columns: {sorted(missing)}")
    if detections.height == 0:
        return detections

    indexed = detections.with_row_index("__detection_row")
    windows = candidate_lookup.select(sorted(required_candidate_columns)).unique()
    allowed_bicycle_rows = (
        indexed.filter(pl.col("yolo-id") == int(bicycle_class))
        .join(
            windows,
            left_on="unique-id",
            right_on="bicycle_id",
            how="inner",
        )
        .filter(
            (pl.col("frame-count") >= pl.col("candidate_start_frame"))
            & (pl.col("frame-count") <= pl.col("candidate_end_frame"))
        )
        .get_column("__detection_row")
        .unique()
        .to_list()
    )
    return indexed.filter(
        (pl.col("yolo-id") != int(bicycle_class))
        | pl.col("__detection_row").is_in(allowed_bicycle_rows)
    ).drop("__detection_row")


def _associate_confirmed_events_to_candidates(
    anchored_events: pl.DataFrame,
    candidate_lookup: pl.DataFrame,
) -> pl.DataFrame:
    """Assign each confirmed crossing to its nearest overlapping candidate passage."""
    required_event_columns = {
        "bicycle_id",
        "start_frame",
        "end_frame",
        "crossing_frame_exact",
    }
    required_candidate_columns = {
        "bicycle_id",
        "candidate_convoy_id",
        "candidate_start_frame",
        "candidate_end_frame",
        "candidate_crossing_frame_exact",
    }
    missing_events = required_event_columns - set(anchored_events.columns)
    missing_candidates = required_candidate_columns - set(candidate_lookup.columns)
    if missing_events:
        raise ValueError(f"anchored events are missing columns: {sorted(missing_events)}")
    if missing_candidates:
        raise ValueError(f"candidate lookup is missing columns: {sorted(missing_candidates)}")
    if anchored_events.height == 0 or candidate_lookup.height == 0:
        return anchored_events.head(0)

    return (
        anchored_events.with_row_index("__confirmed_event_row")
        .join(candidate_lookup, on="bicycle_id", how="inner")
        .filter(
            (pl.col("end_frame") >= pl.col("candidate_start_frame"))
            & (pl.col("start_frame") <= pl.col("candidate_end_frame"))
        )
        .with_columns(
            (
                pl.col("crossing_frame_exact")
                - pl.col("candidate_crossing_frame_exact")
            )
            .abs()
            .alias("__candidate_passage_distance")
        )
        .sort(
            [
                "__confirmed_event_row",
                "__candidate_passage_distance",
                "candidate_convoy_id",
            ]
        )
        .unique(subset=["__confirmed_event_row"], keep="first", maintain_order=True)
        .sort("__confirmed_event_row")
        .drop(["__confirmed_event_row", "__candidate_passage_distance"])
    )


def _empty_output_frame() -> pl.DataFrame:
    """Stable empty output schema for the single combined CSV."""
    return pl.DataFrame(
        schema={
            "mapping_id": pl.Int64,
            "source_video_id": pl.Utf8,
            "video_key": pl.Utf8,
            "file": pl.Utf8,
            "csv_path": pl.Utf8,
            "segment_start_seconds": pl.Int64,
            "segment_end_seconds": pl.Float64,
            "fps": pl.Float64,
            "time_of_day": pl.Utf8,
            "vehicle_type": pl.Utf8,
            "city": pl.Utf8,
            "state": pl.Utf8,
            "country": pl.Utf8,
            "iso3": pl.Utf8,
            "video_id": pl.Utf8,
            "cyclist_id": pl.Int64,
            "bicycle_id": pl.Int64,
            "start_frame": pl.Int64,
            "end_frame": pl.Int64,
            "direction": pl.Utf8,
            "x_range": pl.Float64,
            "x_speed": pl.Float64,
            "road_frames": pl.Int64,
            "median_height": pl.Float64,
            "median_width": pl.Float64,
            "y_gross_motion": pl.Float64,
            "post_motion_state": pl.Utf8,
            "post_motion_reason": pl.Utf8,
            "post_motion_confidence": pl.Float64,
            "post_observation_seconds": pl.Float64,
            "post_forward_progress": pl.Float64,
            "post_reverse_progress": pl.Float64,
            "post_lateral_displacement": pl.Float64,
            "post_tail_speed": pl.Float64,
            "post_stationary_seconds": pl.Float64,
            "post_reached_exit": pl.Boolean,
        }
    )


def _initialise_dynamic_output(path: str) -> None:
    """Create the output CSV immediately, with headers, before processing starts."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    _empty_output_frame().write_csv(path)


def _normalise_dynamic_output(df: pl.DataFrame) -> pl.DataFrame:
    """Match the declared CSV schema and column order before appending rows."""
    expected = _empty_output_frame()
    missing = set(expected.columns) - set(df.columns)
    if missing:
        raise ValueError(f"Crossing events are missing output columns: {sorted(missing)}")
    return df.select(expected.columns).cast(expected.schema, strict=False)


def _append_dynamic_output(df: pl.DataFrame, path: str) -> None:
    """Append rows to the output CSV and flush them to disk immediately."""
    if df.height == 0:
        return

    # The file is normally initialised before processing starts. This fallback
    # keeps the helper safe if it is called independently.
    include_header = not os.path.exists(path) or os.path.getsize(path) == 0
    df = _normalise_dynamic_output(df)

    with open(path, "a", encoding="utf-8", newline="") as handle:
        df.write_csv(handle, include_header=include_header)
        handle.flush()
        os.fsync(handle.fileno())


def _append_typed_output(df: pl.DataFrame, path: str, expected: pl.DataFrame) -> None:
    """Append a dataframe using a stable schema and column order."""
    if df.height == 0:
        return
    missing = set(expected.columns) - set(df.columns)
    if missing:
        raise ValueError(f"Output rows are missing columns: {sorted(missing)}")
    normalised = df.select(expected.columns).cast(expected.schema, strict=False)
    include_header = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", encoding="utf-8", newline="") as handle:
        normalised.write_csv(handle, include_header=include_header)
        handle.flush()
        os.fsync(handle.fileno())


def main() -> None:
    """Run mapping-driven cyclist crossing detection."""
    logger.info("Cyclist crossing analysis started.")

    mapping_path = common.get_configs("mapping")
    df_mapping = pl.read_csv(
        mapping_path,
        schema_overrides={
            "literacy_rate": pl.Float64,
            "gmp": pl.Float64,
        },
    )

    countries_analyse = common.get_configs("countries_analyse")
    if countries_analyse:
        df_mapping = df_mapping.filter(pl.col("iso3").is_in(countries_analyse))

    data_roots = _as_path_list(common.get_configs("data"))
    csv_index = _build_csv_index(data_roots)

    logger.info(f"Indexed {sum(len(v) for v in csv_index.values())} detector CSV files.")

    min_confidence = _cfg_float("min_confidence", 0.0)
    boundary_left = _cfg_float("boundary_left", 0.40)
    boundary_right = _cfg_float("boundary_right", 0.60)
    detector_frame_count_base = _frame_count_base(
        _cfg_int("detector_frame_count_base", 1)
    )
    sequence_config = SequenceConfig(
        min_cyclists=_cfg_int("successive_crossing_min_cyclists", 2),
        max_headway_seconds=_cfg_float("successive_crossing_max_headway_seconds", 3.0),
        same_direction_only=_cfg_bool("successive_crossing_same_direction_only", True),
        post_motion_enabled=_cfg_bool("successive_crossing_post_motion_enabled", True),
        post_motion_window_seconds=_cfg_float("successive_crossing_post_motion_window_seconds", 3.0),
        post_motion_tail_window_seconds=_cfg_float("successive_crossing_post_motion_tail_window_seconds", 1.0),
        post_motion_min_observation_seconds=_cfg_float("successive_crossing_post_motion_min_observation_seconds", 1.0),
        post_motion_stationary_speed=_cfg_float("successive_crossing_post_motion_stationary_speed", 0.03),
        post_motion_min_stationary_seconds=_cfg_float("successive_crossing_post_motion_min_stationary_seconds", 1.25),
        post_motion_min_forward_progress=_cfg_float("successive_crossing_post_motion_min_forward_progress", 0.08),
        post_motion_continue_progress=_cfg_float("successive_crossing_post_motion_continue_progress", 0.15),
        post_motion_reverse_threshold=_cfg_float("successive_crossing_post_motion_reverse_threshold", 0.08),
        post_motion_turn_lateral_threshold=_cfg_float("successive_crossing_post_motion_turn_lateral_threshold", 0.10),
        post_motion_exit_margin=_cfg_float("successive_crossing_post_motion_exit_margin", 0.08),
        post_motion_min_confidence_for_split=_cfg_float(
            "successive_crossing_post_motion_min_confidence_for_split", 0.55
        ),
        post_motion_allow_unknown=_cfg_bool("successive_crossing_post_motion_allow_unknown", True),
    )
    sequence_config.validate()
    convoy_prefilter_enabled = _cfg_bool("convoy_prefilter_enabled", True)
    candidate_sequence_config = SequenceConfig(
        min_cyclists=sequence_config.min_cyclists,
        max_headway_seconds=sequence_config.max_headway_seconds,
        same_direction_only=sequence_config.same_direction_only,
        max_lateral_offset=_cfg_float("convoy_candidate_max_lateral_offset", 0.20),
        post_motion_enabled=False,
    )
    candidate_sequence_config.validate()
    convoy_context_enabled = _cfg_bool("convoy_context_enabled", True)
    convoy_snippets_enabled = _cfg_bool("convoy_snippets_enabled", False)
    convoy_video_stage_enabled = convoy_context_enabled or convoy_snippets_enabled
    try:
        configured_video_roots = common.get_configs("videos")
    except Exception:
        configured_video_roots = None
    video_roots = [
        _repo_path(path)
        for path in (_as_path_list(configured_video_roots) or ["videos"])
    ]
    default_model_paths = [
        "traffic-light-detection/model_weights/traffic_lights_yolov8x.pt",
        "traffic-light-detection/model_weights/traffic_lights_split_yolov8.pt",
    ]
    context_config = ConvoyContextConfig(
        enable_traffic_light=(
            convoy_context_enabled
            and _cfg_bool("convoy_context_traffic_light_enabled", True)
        ),
        enable_ego_motion=(
            convoy_context_enabled
            and _cfg_bool("convoy_context_ego_motion_enabled", True)
        ),
        enable_snippets=convoy_snippets_enabled,
        download_missing_videos=_cfg_bool(
            "convoy_context_download_missing_videos",
            True,
        ),
        video_roots=tuple(video_roots),
        snippet_output_dir=_repo_path(
            _cfg_string(
                "convoy_snippet_output_dir",
                "data/cyclist_crossing_sequence_snippets",
            )
        ),
        snippet_before_seconds=_cfg_float(
            "convoy_snippet_before_seconds",
            5.0,
        ),
        snippet_after_seconds=_cfg_float(
            "convoy_snippet_after_seconds",
            5.0,
        ),
        snippet_require_confident_traffic_light=_cfg_bool(
            "convoy_snippet_require_confident_traffic_light",
            True,
        ),
        snippet_min_traffic_light_detections=_cfg_int(
            "convoy_snippet_min_traffic_light_detections",
            3,
        ),
        traffic_light_model_paths=tuple(
            _repo_path(path)
            for path in _cfg_string_list(
                "convoy_context_traffic_light_model_paths",
                default_model_paths,
            )
        ),
        traffic_light_confidence=_cfg_float(
            "convoy_context_traffic_light_confidence",
            0.25,
        ),
        traffic_light_window_before_seconds=_cfg_float(
            "convoy_context_traffic_light_window_before_seconds",
            1.0,
        ),
        traffic_light_window_after_seconds=_cfg_float(
            "convoy_context_traffic_light_window_after_seconds",
            1.0,
        ),
        traffic_light_sample_period_seconds=_cfg_float(
            "convoy_context_traffic_light_sample_period_seconds",
            1.0 / 6.0,
        ),
        traffic_light_min_state_confidence=_cfg_float(
            "convoy_context_traffic_light_min_state_confidence",
            0.70,
        ),
        traffic_light_min_relevance_score=_cfg_float(
            "convoy_context_traffic_light_min_relevance_score",
            0.38,
        ),
        traffic_light_min_relevance_margin=_cfg_float(
            "convoy_context_traffic_light_min_relevance_margin",
            0.08,
        ),
        traffic_light_upper_y_ratio=_cfg_float(
            "convoy_context_traffic_light_upper_y_ratio",
            0.70,
        ),
        traffic_light_min_box_area_ratio=_cfg_float(
            "convoy_context_traffic_light_min_box_area_ratio",
            0.0,
        ),
        traffic_light_image_size=_cfg_int(
            "convoy_context_traffic_light_image_size",
            1280,
        ),
        traffic_light_selection_mode=_cfg_string(
            "convoy_context_traffic_light_selection_mode",
            "car_approach",
        ),
        traffic_light_lane_estimation_enabled=_cfg_bool(
            "convoy_context_traffic_light_lane_estimation_enabled",
            True,
        ),
        traffic_light_lane_estimation_max_frames=_cfg_int(
            "convoy_context_traffic_light_lane_estimation_max_frames",
            12,
        ),
        traffic_light_lane_estimation_resize_width=_cfg_int(
            "convoy_context_traffic_light_lane_estimation_resize_width",
            960,
        ),
        traffic_light_lane_alignment_sigma=_cfg_float(
            "convoy_context_traffic_light_lane_alignment_sigma",
            0.24,
        ),
        traffic_light_unknown_signal_type_score=_cfg_float(
            "convoy_context_traffic_light_unknown_signal_type_score",
            0.55,
        ),
        traffic_light_retry_enabled=_cfg_bool(
            "convoy_context_traffic_light_retry_enabled",
            True,
        ),
        traffic_light_retry_confidence=_cfg_float(
            "convoy_context_traffic_light_retry_confidence",
            0.08,
        ),
        traffic_light_retry_image_size=_cfg_int(
            "convoy_context_traffic_light_retry_image_size",
            1920,
        ),
        traffic_light_retry_tile_count=_cfg_int(
            "convoy_context_traffic_light_retry_tile_count",
            3,
        ),
        traffic_light_retry_tile_overlap=_cfg_float(
            "convoy_context_traffic_light_retry_tile_overlap",
            0.20,
        ),
        traffic_light_selection_after_crossing_seconds=_cfg_float(
            "convoy_context_traffic_light_selection_after_crossing_seconds",
            0.25,
        ),
        ego_lookahead_seconds=_cfg_float(
            "convoy_context_ego_lookahead_seconds",
            5.0,
        ),
        ego_sample_period_seconds=_cfg_float(
            "convoy_context_ego_sample_period_seconds",
            8.0 / 30.0,
        ),
        ego_max_frames=_cfg_int("convoy_context_ego_max_frames", 24),
        min_ego_confidence_for_tl_relevance=_cfg_float(
            "convoy_context_min_ego_confidence_for_tl_relevance",
            0.25,
        ),
    )
    context_annotator: Optional[ConvoyContextAnnotator] = None
    if convoy_video_stage_enabled:
        try:
            context_config.validate()
            source_video_provider = build_source_video_provider(
                video_roots,
                download_enabled=context_config.download_missing_videos,
                logger=logger,
            )
            context_annotator = ConvoyContextAnnotator(
                context_config,
                video_resolver=source_video_provider.find_local,
                video_downloader=source_video_provider.download,
            )
        except Exception as exc:
            convoy_context_enabled = False
            convoy_snippets_enabled = False
            convoy_video_stage_enabled = False
            logger.warning(
                "Convoy video-stage configuration is invalid; canonical crossing "
                f"and convoy stages will continue without context or snippets: {exc}"
            )

    data_dir = _repo_data_dir()
    output_path = os.path.join(data_dir, OUTPUT_FILE_NAME)
    sequence_output_path = os.path.join(data_dir, SEQUENCE_OUTPUT_FILE_NAME)
    sequence_members_path = os.path.join(data_dir, SEQUENCE_MEMBERS_FILE_NAME)
    convoy_candidate_path = os.path.join(data_dir, CONVOY_CANDIDATE_FILE_NAME)
    convoy_candidate_members_path = os.path.join(data_dir, CONVOY_CANDIDATE_MEMBERS_FILE_NAME)
    convoy_context_path = os.path.join(data_dir, CONVOY_CONTEXT_FILE_NAME)
    convoy_member_context_path = os.path.join(data_dir, CONVOY_MEMBER_CONTEXT_FILE_NAME)
    _initialise_dynamic_output(output_path)
    empty_sequence_summary().write_csv(sequence_output_path)
    empty_sequence_members().write_csv(sequence_members_path)
    empty_sequence_summary().write_csv(convoy_candidate_path)
    empty_sequence_members().write_csv(convoy_candidate_members_path)
    empty_sequence_context().write_csv(convoy_context_path)
    empty_member_context().write_csv(convoy_member_context_path)
    logger.info(f"Dynamic output CSV initialised at: {output_path}")
    logger.info(
        "Successive-crossing stage configured with "
        f"min_cyclists={sequence_config.min_cyclists}, "
        f"max_headway={sequence_config.max_headway_seconds:.2f}s, "
        f"same_direction_only={sequence_config.same_direction_only}, "
        f"post_motion={sequence_config.post_motion_enabled}, "
        f"convoy_prefilter_enabled={convoy_prefilter_enabled}, "
        f"convoy_context_enabled={convoy_context_enabled}, "
        f"convoy_snippets_enabled={convoy_snippets_enabled}."
    )

    processed_segments = 0
    missing_segments = 0
    confirmed_crossings = 0
    candidate_convoy_count = 0
    confirmed_convoy_count = 0
    confirmed_convoy_member_count = 0
    contextualised_convoy_count = 0
    contextualised_member_count = 0
    snippet_status_counts: dict[str, int] = {}

    segments = list(_iter_mapping_segments(df_mapping))

    for segment in tqdm(segments, desc="Processing mapping segments"):
        lookup_key = (segment["video_id"], int(segment["segment_start_seconds"]))
        matches = csv_index.get(lookup_key, [])

        if not matches:
            missing_segments += 1
            logger.debug(
                f"No detector CSV found for video_id={segment['video_id']} "
                f"start={segment['segment_start_seconds']}"
            )
            continue

        for csv_info in matches:
            df = _read_detection_csv(csv_info["path"], min_confidence=min_confidence)
            if df is None or df.height == 0:
                continue

            fps_value = csv_info.get("fps") or segment.get("fps_from_mapping") or 30.0
            processed_segments += 1
            candidate_lookup: Optional[pl.DataFrame] = None
            road_detection_df = df

            if convoy_prefilter_enabled:
                try:
                    def scale_frames(value: int, minimum: int = 1) -> int:
                        return Algorithm._scale_frames(
                            value,
                            float(fps_value),
                            30.0,
                            minimum=minimum,
                        )

                    # A moving bicycle track is a cheap, recall-oriented cyclist
                    # proxy. Person/rider association is deliberately left to the
                    # strict road-crossing stage after convoy formation.
                    bicycle_map = (
                        df.filter(pl.col("yolo-id") == 1)
                        .select("unique-id")
                        .unique()
                        .select(
                            [
                                pl.col("unique-id").alias("cyclist_id"),
                                pl.col("unique-id").alias("bicycle_id"),
                                pl.lit(1.0).alias("score"),
                            ]
                        )
                    )

                    event_metadata = {
                        "mapping_id": segment["mapping_id"],
                        "source_video_id": segment["video_id"],
                        "file": csv_info["file"],
                        "csv_path": csv_info["path"],
                        "segment_start_seconds": int(segment["segment_start_seconds"]),
                        "segment_end_seconds": segment["segment_end_seconds"],
                        "time_of_day": str(segment["time_of_day"]),
                        "vehicle_type": str(segment["vehicle_type"]),
                        "city": str(segment["city"]),
                        "state": str(segment["state"]),
                        "country": str(segment["country"]),
                        "iso3": str(segment["iso3"]),
                    }
                    candidate_events = build_cyclist_passage_candidates(
                        df,
                        bicycle_map,
                        video_key=csv_info["video_key"],
                        fps=float(fps_value),
                        boundary_left=boundary_left,
                        boundary_right=boundary_right,
                        event_metadata=event_metadata,
                        min_track_frames=scale_frames(6),
                        max_track_gap_frames=scale_frames(30, minimum=0),
                        track_class=1,
                    )
                    candidate_summary, candidate_members = find_successive_sequences(
                        candidate_events,
                        config=candidate_sequence_config,
                    )
                    if candidate_summary.height == 0:
                        logger.debug(f"{csv_info['file']}: no candidate cyclist convoy; skipping crossing stage.")
                        continue

                    candidate_summary = candidate_summary.with_columns(
                        pl.col("sequence_id").alias("candidate_convoy_id")
                    )
                    candidate_members = candidate_members.with_columns(
                        pl.col("sequence_id").alias("candidate_convoy_id")
                    )
                    _append_typed_output(
                        candidate_summary,
                        convoy_candidate_path,
                        empty_sequence_summary(),
                    )
                    _append_typed_output(
                        candidate_members,
                        convoy_candidate_members_path,
                        empty_sequence_members(),
                    )
                    candidate_convoy_count += candidate_summary.height

                    candidate_lookup = candidate_members.select(
                        [
                            "bicycle_id",
                            "candidate_convoy_id",
                            pl.col("start_frame").alias("candidate_start_frame"),
                            pl.col("end_frame").alias("candidate_end_frame"),
                            pl.col("crossing_frame_exact").alias(
                                "candidate_crossing_frame_exact"
                            ),
                        ]
                    )
                    candidate_ids = candidate_lookup.get_column("bicycle_id").unique().to_list()
                    # Keep every person and static-reference row. Only bicycle
                    # tracks are restricted to candidate member time windows.
                    road_detection_df = _filter_to_candidate_bicycle_windows(
                        df,
                        candidate_lookup,
                    )
                    logger.info(
                        f"{csv_info['file']}: bicycle_tracks={bicycle_map.height}, "
                        f"candidate_convoys={candidate_summary.height}, "
                        f"candidate_members={len(candidate_ids)}"
                    )
                except Exception as exc:
                    logger.warning(f"{csv_info['file']}: convoy candidate stage failed; skipping CSV: {exc}")
                    continue

            try:
                cyclist_ids, cyclist_candidate_ids, crossing_events = algo.cyclist_crossing(
                    dataframe=road_detection_df,
                    video_id=csv_info["video_key"],
                    df_mapping=df_mapping,
                    min_x=boundary_left,
                    max_x=boundary_right,
                    fps=float(fps_value),
                    return_details=True,
                )
            except Exception as exc:
                logger.warning(f"{csv_info['file']}: road-crossing stage failed; skipping CSV: {exc}")
                continue

            if crossing_events.height == 0:
                logger.info(
                    f"{csv_info['file']}: confirmed=0, "
                    f"candidates={len(cyclist_candidate_ids)}, ids=[]"
                )
                continue

            crossing_events = crossing_events.with_columns(
                [
                    pl.lit(segment["mapping_id"]).alias("mapping_id"),
                    pl.lit(segment["video_id"]).alias("source_video_id"),
                    pl.lit(csv_info["video_key"]).alias("video_key"),
                    pl.lit(csv_info["file"]).alias("file"),
                    pl.lit(csv_info["path"]).alias("csv_path"),
                    pl.lit(int(segment["segment_start_seconds"])).alias("segment_start_seconds"),
                    pl.lit(segment["segment_end_seconds"]).cast(pl.Float64).alias("segment_end_seconds"),
                    pl.lit(float(fps_value)).alias("fps"),
                    pl.lit(str(segment["time_of_day"])).alias("time_of_day"),
                    pl.lit(str(segment["vehicle_type"])).alias("vehicle_type"),
                    pl.lit(str(segment["city"])).alias("city"),
                    pl.lit(str(segment["state"])).alias("state"),
                    pl.lit(str(segment["country"])).alias("country"),
                    pl.lit(str(segment["iso3"])).alias("iso3"),
                ]
            )

            try:
                anchored_events = enrich_crossing_events(
                    crossing_events,
                    df,
                    boundary_left=boundary_left,
                    boundary_right=boundary_right,
                    sequence_config=sequence_config,
                )
                if candidate_lookup is not None:
                    anchored_events = _associate_confirmed_events_to_candidates(
                        anchored_events,
                        candidate_lookup,
                    )
                if anchored_events.height == 0:
                    logger.info(
                        f"{csv_info['file']}: strict_confirmed={len(cyclist_ids)}, "
                        "matched_candidate_crossings=0"
                    )
                    continue

                atomic_events = _normalise_dynamic_output(anchored_events)
                _append_dynamic_output(atomic_events, output_path)
                confirmed_crossings += atomic_events.height
                logger.info(
                    f"{csv_info['file']}: confirmed={atomic_events.height}, "
                    f"strict_confirmed={len(cyclist_ids)}, "
                    f"candidates={len(cyclist_candidate_ids)}, ids={cyclist_ids}"
                )
                logger.info(f"Appended {atomic_events.height} row(s) to: {output_path}")

                sequence_summary, sequence_members = find_successive_sequences(
                    anchored_events,
                    config=sequence_config,
                )
                _append_typed_output(
                    sequence_summary,
                    sequence_output_path,
                    empty_sequence_summary(),
                )
                _append_typed_output(
                    sequence_members,
                    sequence_members_path,
                    empty_sequence_members(),
                )
                confirmed_convoy_count += sequence_summary.height
                confirmed_convoy_member_count += sequence_members.height

                if context_annotator is not None and sequence_summary.height > 0:
                    try:
                        logger.info(
                            f"{csv_info['file']}: annotating traffic-light and "
                            f"post-convoy ego context for {sequence_summary.height} convoy(s)."
                        )
                        sequence_context, member_context = context_annotator.annotate(
                            sequence_summary,
                            sequence_members,
                            segment_start_seconds=int(segment["segment_start_seconds"]),
                            csv_frame_base=detector_frame_count_base,
                        )
                        _append_typed_output(
                            sequence_context,
                            convoy_context_path,
                            empty_sequence_context(),
                        )
                        _append_typed_output(
                            member_context,
                            convoy_member_context_path,
                            empty_member_context(),
                        )
                        contextualised_convoy_count += sequence_context.height
                        contextualised_member_count += member_context.height
                        if "snippet_status" in sequence_context.columns:
                            for status in sequence_context.get_column(
                                "snippet_status"
                            ).to_list():
                                key = str(status or "unknown")
                                snippet_status_counts[key] = (
                                    snippet_status_counts.get(key, 0) + 1
                                )
                        logger.info(
                            f"{csv_info['file']}: convoy context rows="
                            f"{sequence_context.height}, member context rows="
                            f"{member_context.height}"
                        )
                    except Exception as exc:
                        logger.warning(
                            f"{csv_info['file']}: convoy context stage failed; "
                            f"confirmed convoy outputs were preserved: {exc}"
                        )
            except Exception as exc:
                logger.warning(f"{csv_info['file']}: confirmed-convoy stage failed: {exc}")

    logger.info(f"Processed detector segments: {processed_segments}")
    logger.info(f"Mapping segments without detector CSV: {missing_segments}")
    logger.info(f"Confirmed cyclist crossings: {confirmed_crossings}")
    logger.info(f"Candidate cyclist convoys: {candidate_convoy_count}")
    logger.info(
        f"Confirmed cyclist convoys: {confirmed_convoy_count} "
        f"({confirmed_convoy_member_count} cyclist memberships)."
    )
    logger.info(
        f"Convoy context rows: {contextualised_convoy_count} "
        f"({contextualised_member_count} member context rows)."
    )
    logger.info(f"Single combined output written to: {output_path}")
    logger.info(f"Candidate convoy summaries written to: {convoy_candidate_path}")
    logger.info(f"Candidate convoy members written to: {convoy_candidate_members_path}")
    logger.info(f"Successive sequence summaries written to: {sequence_output_path}")
    logger.info(f"Successive sequence members written to: {sequence_members_path}")
    logger.info(f"Convoy sequence context written to: {convoy_context_path}")
    logger.info(f"Convoy member context written to: {convoy_member_context_path}")
    if convoy_snippets_enabled:
        formatted_statuses = ", ".join(
            f"{key}={snippet_status_counts[key]}"
            for key in sorted(snippet_status_counts)
        ) or "none"
        logger.info(f"Convoy snippet statuses: {formatted_statuses}")
        logger.info(f"Convoy snippet directory: {context_config.snippet_output_dir}")


if __name__ == "__main__":
    main()
