"""Annotate existing cyclist sequences with video context.

This is the standalone counterpart of the context stage in ``analysis.py``.
It reads the already-generated sequence and member CSVs, so detector tracking
and cyclist-crossing detection are not run again.
"""

from __future__ import annotations

from collections import Counter
import math
import os
import tempfile
from typing import Any

import polars as pl

import common
from custom_logger import CustomLogger
from logmod import logs
from utils.convoy_context import (
    ConvoyContextAnnotator,
    ConvoyContextConfig,
    empty_member_context,
    empty_sequence_context,
)
from utils.source_video import build_source_video_provider


logs(show_level=common.get_configs("logger_level"), show_color=True)
logger = CustomLogger(__name__)


SEQUENCE_OUTPUT_FILE_NAME = "cyclist_crossing_sequences.csv"
SEQUENCE_MEMBERS_FILE_NAME = "cyclist_crossing_sequence_members.csv"
CONVOY_CONTEXT_FILE_NAME = "cyclist_crossing_sequence_context.csv"
CONVOY_MEMBER_CONTEXT_FILE_NAME = "cyclist_crossing_sequence_member_context.csv"

DEFAULT_TRAFFIC_LIGHT_MODEL_PATHS = [
    "traffic-light-detection/model_weights/traffic_lights_yolov8x.pt",
    "traffic-light-detection/model_weights/traffic_lights_split_yolov8.pt",
]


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


def _as_path_list(value: Any) -> list[str]:
    """Normalise a config value into a list of folder paths."""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


def _repo_root() -> str:
    root = getattr(common, "root_dir", None)
    return os.path.abspath(str(root or os.path.dirname(os.path.abspath(__file__))))


def _repo_path(path: str) -> str:
    """Resolve a configured path against the repository root."""
    path = str(path or "").strip()
    if not path or os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(_repo_root(), path))


def _repo_data_dir() -> str:
    """Return ``<repo_root>/data`` and create it if needed."""
    data_dir = os.path.join(_repo_root(), "data")
    os.makedirs(data_dir, exist_ok=True)
    return data_dir


def _build_context_config() -> tuple[bool, ConvoyContextConfig, list[str]]:
    """Build the same convoy-context configuration used by ``analysis.py``."""
    try:
        configured_video_roots = common.get_configs("videos")
    except Exception:
        configured_video_roots = None
    video_roots = [
        _repo_path(path)
        for path in (_as_path_list(configured_video_roots) or ["videos"])
    ]
    context_enabled = _cfg_bool("convoy_context_enabled", True)
    snippets_enabled = _cfg_bool("convoy_snippets_enabled", False)

    config = ConvoyContextConfig(
        enable_traffic_light=(
            context_enabled
            and _cfg_bool("convoy_context_traffic_light_enabled", True)
        ),
        enable_ego_motion=(
            context_enabled
            and _cfg_bool("convoy_context_ego_motion_enabled", True)
        ),
        enable_snippets=snippets_enabled,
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
                DEFAULT_TRAFFIC_LIGHT_MODEL_PATHS,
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
    config.validate()
    return context_enabled or snippets_enabled, config, video_roots


def _parse_video_key(video_key: Any) -> tuple[str, int, float]:
    """Return source id, segment start, and FPS from a video key.

    ``rsplit`` is intentional: source identifiers may themselves contain
    underscores. Segment starts must be whole, non-negative seconds.
    """
    text = str(video_key or "").strip()
    parts = text.rsplit("_", 2)
    if len(parts) != 3 or not parts[0].strip():
        raise ValueError(f"invalid video_key {text!r}")

    try:
        start_value = float(parts[1])
        fps = float(parts[2])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid video_key {text!r}") from exc
    if not math.isfinite(start_value) or start_value < 0 or not start_value.is_integer():
        raise ValueError(f"video_key has invalid segment start: {text!r}")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"video_key has invalid fps: {text!r}")
    return parts[0].strip(), int(start_value), fps


def _first_text(frame: pl.DataFrame, column: str) -> str:
    if column not in frame.columns:
        return ""
    for value in frame.get_column(column).to_list():
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _initialise_typed_output(path: str, expected: pl.DataFrame) -> None:
    """Overwrite a sidecar with its typed, header-only representation."""
    with open(path, "w", encoding="utf-8", newline="") as handle:
        expected.write_csv(handle, include_header=True)
        handle.flush()
        os.fsync(handle.fileno())


def _append_typed_output(df: pl.DataFrame, path: str, expected: pl.DataFrame) -> None:
    """Append one completed group with stable types and durable progress."""
    if df.height == 0:
        return
    missing = set(expected.columns) - set(df.columns)
    if missing:
        raise ValueError(f"output rows are missing columns: {sorted(missing)}")
    normalised = df.select(expected.columns).cast(expected.schema, strict=False)
    with open(path, "a", encoding="utf-8", newline="") as handle:
        normalised.write_csv(handle, include_header=False)
        handle.flush()
        os.fsync(handle.fileno())


def _require_columns(frame: pl.DataFrame, required: set[str], label: str) -> None:
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing columns: {sorted(missing)}")


def _update_counts(counter: Counter[str], frame: pl.DataFrame, column: str) -> None:
    if column not in frame.columns:
        return
    counter.update(
        str(value) if value is not None and str(value) else "unknown"
        for value in frame.get_column(column).to_list()
    )


def _format_counts(counter: Counter[str]) -> str:
    if not counter:
        return "none"
    return ", ".join(f"{key}={counter[key]}" for key in sorted(counter))


def _merge_snippet_columns(
    existing: pl.DataFrame,
    generated: pl.DataFrame,
    expected: pl.DataFrame,
) -> pl.DataFrame:
    """Preserve prior context while replacing only snippet audit fields."""
    if existing.height == 0:
        return generated
    result = existing.head(1)
    generated_row = generated.head(1)
    for column, dtype in expected.schema.items():
        if column in result.columns and not column.startswith("snippet_"):
            continue
        value = (
            generated_row.get_column(column)[0]
            if generated_row.height and column in generated_row.columns
            else None
        )
        result = result.with_columns(pl.lit(value, dtype=dtype).alias(column))
    return result.select(expected.columns).cast(expected.schema, strict=False)


def main() -> None:
    """Annotate prior sequence outputs without rerunning cyclist detection."""
    logger.info("Standalone convoy-context pipeline started.")
    data_dir = _repo_data_dir()
    sequence_path = os.path.join(data_dir, SEQUENCE_OUTPUT_FILE_NAME)
    members_path = os.path.join(data_dir, SEQUENCE_MEMBERS_FILE_NAME)
    context_path = os.path.join(data_dir, CONVOY_CONTEXT_FILE_NAME)
    member_context_path = os.path.join(data_dir, CONVOY_MEMBER_CONTEXT_FILE_NAME)

    for path in (sequence_path, members_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"required pipeline input does not exist: {path}")

    sequence_summary = pl.read_csv(sequence_path)
    sequence_members = pl.read_csv(members_path)
    _require_columns(
        sequence_summary,
        {"sequence_id", "mapping_id", "source_video_id", "video_key"},
        SEQUENCE_OUTPUT_FILE_NAME,
    )
    _require_columns(
        sequence_members,
        {
            "sequence_id",
            "event_id",
            "sequence_position",
            "sequence_size",
            "cyclist_id",
            "bicycle_id",
            "crossing_frame_exact",
            "road_exit_frame",
            "fps",
        },
        SEQUENCE_MEMBERS_FILE_NAME,
    )

    logger.info(
        "Loaded existing crossing outputs: "
        f"sequences={sequence_summary.height}, members={sequence_members.height}."
    )

    # Validate the optional stage before replacing any previous context output.
    context_enabled, context_config, video_roots = _build_context_config()
    if not context_enabled:
        logger.info(
            "Convoy context and snippets are disabled; existing context sidecars "
            "were left unchanged."
        )
        return
    csv_frame_base = _cfg_int("detector_frame_count_base", 1)
    if csv_frame_base not in {0, 1}:
        raise ValueError("detector_frame_count_base must be either 0 or 1")

    expected_context = empty_sequence_context()
    expected_member_context = empty_member_context()
    snippet_only = (
        context_config.enable_snippets
        and not context_config.enable_traffic_light
        and not context_config.enable_ego_motion
    )
    existing_context = pl.DataFrame()
    existing_member_context = pl.DataFrame()
    if snippet_only and os.path.isfile(context_path):
        try:
            existing_context = pl.read_csv(context_path)
        except Exception as exc:
            logger.warning(
                f"Could not preserve existing convoy context while exporting "
                f"snippets: {exc}"
            )
    if snippet_only and os.path.isfile(member_context_path):
        try:
            existing_member_context = pl.read_csv(member_context_path)
        except Exception as exc:
            logger.warning(
                f"Could not preserve existing member context while exporting "
                f"snippets: {exc}"
            )
    temporary_dir = tempfile.mkdtemp(prefix=".convoy-context-", dir=data_dir)
    temporary_context_path = os.path.join(
        temporary_dir,
        CONVOY_CONTEXT_FILE_NAME,
    )
    temporary_member_context_path = os.path.join(
        temporary_dir,
        CONVOY_MEMBER_CONTEXT_FILE_NAME,
    )
    _initialise_typed_output(temporary_context_path, expected_context)
    _initialise_typed_output(temporary_member_context_path, expected_member_context)
    if sequence_summary.height == 0:
        os.replace(temporary_context_path, context_path)
        os.replace(temporary_member_context_path, member_context_path)
        os.rmdir(temporary_dir)
        logger.info("No crossing sequences to annotate; typed empty sidecars were written.")
        return

    source_video_provider = build_source_video_provider(
        video_roots,
        download_enabled=context_config.download_missing_videos,
        logger=logger,
    )
    annotator = ConvoyContextAnnotator(
        context_config,
        video_resolver=source_video_provider.find_local,
        video_downloader=source_video_provider.download,
    )

    processed = 0
    skipped = 0
    written_sequence_rows = 0
    written_member_rows = 0
    context_statuses: Counter[str] = Counter()
    video_statuses: Counter[str] = Counter()
    traffic_statuses: Counter[str] = Counter()
    ego_statuses: Counter[str] = Counter()
    snippet_statuses: Counter[str] = Counter()
    created_snippet_paths: set[str] = set()

    video_keys = sequence_summary.select("video_key").unique(maintain_order=True)
    for video_key_value in video_keys.get_column("video_key").to_list():
        if video_key_value is None:
            video_summary = sequence_summary.filter(pl.col("video_key").is_null())
        else:
            video_summary = sequence_summary.filter(
                pl.col("video_key") == video_key_value
            )
        try:
            parsed_source_id, segment_start_seconds, key_fps = _parse_video_key(
                video_key_value
            )
        except ValueError as exc:
            count = video_summary.select("sequence_id").n_unique()
            skipped += count
            logger.warning(f"Skipping video group {video_key_value!r}: {exc}")
            continue

        source_id = _first_text(video_summary, "source_video_id")
        if source_id and source_id != parsed_source_id:
            count = video_summary.select("sequence_id").n_unique()
            skipped += count
            logger.warning(
                f"Video key {video_key_value!r} encodes source {parsed_source_id!r}, "
                f"but sequence rows use {source_id!r}; skipping this video group."
            )
            continue

        sequence_ids = video_summary.select("sequence_id").unique(maintain_order=True)
        for sequence_id_value in sequence_ids.get_column("sequence_id").to_list():
            sequence_id = str(sequence_id_value or "").strip()
            if not sequence_id:
                skipped += 1
                logger.warning(f"Skipping an empty sequence id in {video_key_value!r}.")
                continue

            current_summary = video_summary.filter(
                pl.col("sequence_id") == sequence_id_value
            )
            if current_summary.height > 1:
                logger.warning(
                    f"Sequence {sequence_id!r} has {current_summary.height} summary rows; "
                    "using the first."
                )
                current_summary = current_summary.head(1)
            current_members = sequence_members.filter(
                pl.col("sequence_id") == sequence_id_value
            )
            if current_members.height == 0:
                skipped += 1
                logger.warning(f"Skipping sequence {sequence_id!r}: it has no member rows.")
                continue

            member_fps = current_members.get_column("fps").cast(
                pl.Float64,
                strict=False,
            ).drop_nulls()
            if member_fps.len() and any(
                not math.isclose(float(value), key_fps, rel_tol=1e-3, abs_tol=1e-3)
                for value in member_fps.to_list()
            ):
                logger.warning(
                    f"Sequence {sequence_id!r} member FPS differs from video_key FPS "
                    f"{key_fps:g}; member FPS remains authoritative for frame sampling."
                )

            try:
                sequence_context, member_context = annotator.annotate(
                    current_summary,
                    current_members,
                    segment_start_seconds=segment_start_seconds,
                    csv_frame_base=csv_frame_base,
                )
                if snippet_only and existing_context.height:
                    prior_sequence_context = existing_context.filter(
                        pl.col("sequence_id") == sequence_id
                    )
                    sequence_context = _merge_snippet_columns(
                        prior_sequence_context,
                        sequence_context,
                        expected_context,
                    )
                if snippet_only and existing_member_context.height:
                    prior_member_context = existing_member_context.filter(
                        pl.col("sequence_id") == sequence_id
                    )
                    if (
                        prior_member_context.height
                        and not (
                            set(expected_member_context.columns)
                            - set(prior_member_context.columns)
                        )
                    ):
                        member_context = prior_member_context.select(
                            expected_member_context.columns
                        ).cast(expected_member_context.schema, strict=False)
                if (
                    context_config.enable_snippets
                    and "snippet_status" in sequence_context.columns
                ):
                    for snippet_row in sequence_context.select(
                        ["snippet_status", "snippet_path"]
                    ).iter_rows(named=True):
                        if str(snippet_row.get("snippet_status") or "") != "created":
                            continue
                        snippet_path = os.path.abspath(
                            str(snippet_row.get("snippet_path") or "")
                        )
                        output_root = os.path.realpath(
                            context_config.snippet_output_dir
                        )
                        if (
                            snippet_path
                            and os.path.commonpath(
                                [os.path.realpath(snippet_path), output_root]
                            ) == output_root
                        ):
                            created_snippet_paths.add(snippet_path)
                _append_typed_output(
                    sequence_context,
                    temporary_context_path,
                    expected_context,
                )
                _append_typed_output(
                    member_context,
                    temporary_member_context_path,
                    expected_member_context,
                )
            except Exception as exc:
                skipped += 1
                logger.error(f"Context annotation failed for {sequence_id!r}: {exc}")
                continue

            processed += 1
            written_sequence_rows += sequence_context.height
            written_member_rows += member_context.height
            _update_counts(context_statuses, sequence_context, "context_status")
            _update_counts(video_statuses, sequence_context, "video_status")
            _update_counts(traffic_statuses, member_context, "traffic_light_status")
            _update_counts(ego_statuses, sequence_context, "post_sequence_ego_status")
            _update_counts(snippet_statuses, sequence_context, "snippet_status")
            status = (
                str(sequence_context.get_column("context_status")[0])
                if sequence_context.height
                else "no_output"
            )
            logger.info(
                f"Annotated {sequence_id}: members={member_context.height}, "
                f"frame_base={csv_frame_base}, status={status}."
            )

    if skipped:
        for snippet_path in sorted(created_snippet_paths):
            try:
                if os.path.isfile(snippet_path) and not os.path.islink(snippet_path):
                    os.unlink(snippet_path)
            except OSError as exc:
                logger.warning(
                    f"Could not remove rolled-back snippet {snippet_path}: {exc}"
                )
        for temporary_path in (
            temporary_context_path,
            temporary_member_context_path,
        ):
            if os.path.exists(temporary_path):
                os.unlink(temporary_path)
        os.rmdir(temporary_dir)
        raise RuntimeError(
            f"context annotation skipped {skipped} sequence(s); "
            "existing sidecars were left unchanged"
        )

    os.replace(temporary_context_path, context_path)
    os.replace(temporary_member_context_path, member_context_path)
    os.rmdir(temporary_dir)

    logger.info(
        "Standalone convoy-context pipeline finished: "
        f"processed={processed}, skipped={skipped}, "
        f"sequence_rows={written_sequence_rows}, member_rows={written_member_rows}."
    )
    logger.info(f"Context statuses: {_format_counts(context_statuses)}")
    logger.info(f"Video statuses: {_format_counts(video_statuses)}")
    logger.info(f"Traffic-light member statuses: {_format_counts(traffic_statuses)}")
    logger.info(f"Post-sequence ego statuses: {_format_counts(ego_statuses)}")
    if context_config.enable_snippets:
        logger.info(f"Snippet statuses: {_format_counts(snippet_statuses)}")
        logger.info(f"Snippet directory: {context_config.snippet_output_dir}")
    logger.info(f"Sequence context sidecar: {context_path}")
    logger.info(f"Member context sidecar: {member_context_path}")


if __name__ == "__main__":
    main()
