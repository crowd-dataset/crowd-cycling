"""Non-interactive traffic-light and ego-motion context for confirmed convoys.

This module deliberately writes sidecar context only. Automatic traffic-light
or ego-motion results never accept, reject, or change a confirmed convoy.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any, Callable, Optional

import cv2
import polars as pl

from utils.convoy_snippets import empty_snippet_result, export_convoy_snippet
from utils.ego_lane import calibrate_approach_estimate, estimate_car_approach
from utils.ego_motion import EgoMotionEstimator
from utils.source_video import valid_source_video_id
from utils.traffic_light_relevance import (
    select_relevant_traffic_light,
    select_sequence_relevant_traffic_light,
)


MEMBER_CONTEXT_SCHEMA = {
    "sequence_id": pl.Utf8,
    "candidate_convoy_id": pl.Utf8,
    "event_id": pl.Utf8,
    "mapping_id": pl.Int64,
    "source_video_id": pl.Utf8,
    "video_key": pl.Utf8,
    "file": pl.Utf8,
    "csv_path": pl.Utf8,
    "segment_start_seconds": pl.Int64,
    "csv_frame_base": pl.Int64,
    "fps": pl.Float64,
    "source_video_fps": pl.Float64,
    "sequence_position": pl.Int64,
    "sequence_size": pl.Int64,
    "cyclist_id": pl.Int64,
    "bicycle_id": pl.Int64,
    "crossing_frame": pl.Int64,
    "crossing_frame_exact": pl.Float64,
    "crossing_source_frame": pl.Int64,
    "crossing_source_seconds": pl.Float64,
    "video_path": pl.Utf8,
    "video_status": pl.Utf8,
    "frame_read_status": pl.Utf8,
    "traffic_light_status": pl.Utf8,
    "traffic_light_auto_attempted": pl.Boolean,
    "traffic_light_visible": pl.Boolean,
    "traffic_light_state": pl.Utf8,
    "traffic_light_raw_class": pl.Utf8,
    "traffic_light_confidence": pl.Float64,
    "traffic_light_frame": pl.Int64,
    "traffic_light_bbox": pl.Utf8,
    "traffic_light_detection_count": pl.Int64,
    "traffic_light_state_votes": pl.Utf8,
    "traffic_light_relevance": pl.Utf8,
    "traffic_light_notes": pl.Utf8,
    "traffic_light_all_detections": pl.Utf8,
    "traffic_light_selected_score": pl.Float64,
    "traffic_light_second_best_score": pl.Float64,
    "traffic_light_relevance_margin": pl.Float64,
    "traffic_light_ambiguous": pl.Boolean,
    "traffic_light_window_start_frame": pl.Int64,
    "traffic_light_window_end_frame": pl.Int64,
    "traffic_light_model_path": pl.Utf8,
    "ego_relevance_status": pl.Utf8,
    "ego_relevance_manoeuvre": pl.Utf8,
    "ego_relevance_confidence": pl.Float64,
}


SEQUENCE_CONTEXT_SCHEMA = {
    "sequence_id": pl.Utf8,
    "candidate_convoy_id": pl.Utf8,
    "mapping_id": pl.Int64,
    "source_video_id": pl.Utf8,
    "video_key": pl.Utf8,
    "file": pl.Utf8,
    "csv_path": pl.Utf8,
    "segment_start_seconds": pl.Int64,
    "csv_frame_base": pl.Int64,
    "fps": pl.Float64,
    "source_video_fps": pl.Float64,
    "cyclist_count": pl.Int64,
    "video_path": pl.Utf8,
    "video_status": pl.Utf8,
    "frame_read_status": pl.Utf8,
    "context_status": pl.Utf8,
    "traffic_light_context_status": pl.Utf8,
    "traffic_light_known_member_count": pl.Int64,
    "traffic_light_unknown_member_count": pl.Int64,
    "traffic_light_ambiguous_member_count": pl.Int64,
    "traffic_light_no_detection_member_count": pl.Int64,
    "traffic_light_consensus_state": pl.Utf8,
    "traffic_light_consensus_completeness": pl.Utf8,
    "first_member_traffic_light_state": pl.Utf8,
    "last_member_traffic_light_state": pl.Utf8,
    "traffic_light_state_changed_during_sequence": pl.Boolean,
    "post_sequence_ego_anchor_frame": pl.Int64,
    "post_sequence_ego_anchor_source_frame": pl.Int64,
    "post_sequence_ego_anchor_source_seconds": pl.Float64,
    "post_sequence_ego_window_end_frame": pl.Int64,
    "post_sequence_ego_status": pl.Utf8,
    "post_sequence_ego_manoeuvre": pl.Utf8,
    "post_sequence_ego_confidence": pl.Float64,
    "post_sequence_ego_frame_pairs": pl.Int64,
    "post_sequence_ego_feature_count": pl.Int64,
    "post_sequence_ego_median_dx": pl.Float64,
    "post_sequence_ego_median_magnitude": pl.Float64,
    "post_sequence_ego_notes": pl.Utf8,
    "traffic_light_model_path": pl.Utf8,
    "snippet_status": pl.Utf8,
    "snippet_path": pl.Utf8,
    "snippet_event_start_source_frame": pl.Int64,
    "snippet_event_end_source_frame": pl.Int64,
    "snippet_start_source_frame": pl.Int64,
    "snippet_end_source_frame": pl.Int64,
    "snippet_event_start_source_seconds": pl.Float64,
    "snippet_event_end_source_seconds": pl.Float64,
    "snippet_start_source_seconds": pl.Float64,
    "snippet_end_source_seconds": pl.Float64,
    "snippet_duration_seconds": pl.Float64,
    "snippet_notes": pl.Utf8,
    "context_notes": pl.Utf8,
}


def empty_member_context() -> pl.DataFrame:
    """Return a typed empty member-context table."""
    return pl.DataFrame(schema=MEMBER_CONTEXT_SCHEMA)


def empty_sequence_context() -> pl.DataFrame:
    """Return a typed empty sequence-context table."""
    return pl.DataFrame(schema=SEQUENCE_CONTEXT_SCHEMA)


@dataclass(frozen=True)
class ConvoyContextConfig:
    """Settings for automatic convoy context annotation."""

    enable_traffic_light: bool = True
    enable_ego_motion: bool = True
    enable_snippets: bool = False
    download_missing_videos: bool = False
    video_roots: tuple[str, ...] = ("videos",)
    snippet_output_dir: str = "data/cyclist_crossing_sequence_snippets"
    snippet_before_seconds: float = 5.0
    snippet_after_seconds: float = 5.0
    snippet_require_confident_traffic_light: bool = True
    snippet_min_traffic_light_detections: int = 3
    traffic_light_model_paths: tuple[str, ...] = ()
    traffic_light_confidence: float = 0.25
    traffic_light_window_before_seconds: float = 1.0
    traffic_light_window_after_seconds: float = 1.0
    traffic_light_sample_period_seconds: float = 1.0 / 6.0
    traffic_light_image_size: int = 1280
    traffic_light_upper_y_ratio: float = 0.70
    traffic_light_min_box_area_ratio: float = 0.0
    traffic_light_min_state_confidence: float = 0.70
    traffic_light_min_relevance_score: float = 0.38
    traffic_light_min_relevance_margin: float = 0.08
    traffic_light_selection_mode: str = "car_approach"
    traffic_light_lane_estimation_enabled: bool = True
    traffic_light_lane_estimation_max_frames: int = 12
    traffic_light_lane_estimation_resize_width: int = 960
    traffic_light_lane_alignment_sigma: float = 0.24
    traffic_light_unknown_signal_type_score: float = 0.55
    traffic_light_retry_enabled: bool = True
    traffic_light_retry_confidence: float = 0.08
    traffic_light_retry_image_size: int = 1920
    traffic_light_retry_tile_count: int = 3
    traffic_light_retry_tile_overlap: float = 0.20
    traffic_light_use_detector_proposals: bool = True
    traffic_light_proposal_class_id: int = 9
    traffic_light_proposal_min_confidence: float = 0.25
    traffic_light_proposal_max_per_frame: int = 6
    traffic_light_proposal_image_size: int = 960
    traffic_light_selection_after_crossing_seconds: float = 0.25
    ego_lookahead_seconds: float = 5.0
    ego_sample_period_seconds: float = 8.0 / 30.0
    ego_max_frames: int = 24
    min_ego_confidence_for_tl_relevance: float = 0.25

    def validate(self) -> None:
        numeric_non_negative: dict[str, float] = {}
        if self.enable_traffic_light:
            numeric_non_negative.update(
                traffic_light_confidence=self.traffic_light_confidence,
                traffic_light_window_before_seconds=(
                    self.traffic_light_window_before_seconds
                ),
                traffic_light_window_after_seconds=(
                    self.traffic_light_window_after_seconds
                ),
                traffic_light_min_box_area_ratio=(
                    self.traffic_light_min_box_area_ratio
                ),
                traffic_light_min_state_confidence=(
                    self.traffic_light_min_state_confidence
                ),
                traffic_light_min_relevance_score=(
                    self.traffic_light_min_relevance_score
                ),
                traffic_light_min_relevance_margin=(
                    self.traffic_light_min_relevance_margin
                ),
                traffic_light_lane_alignment_sigma=(
                    self.traffic_light_lane_alignment_sigma
                ),
                traffic_light_unknown_signal_type_score=(
                    self.traffic_light_unknown_signal_type_score
                ),
                traffic_light_retry_confidence=(
                    self.traffic_light_retry_confidence
                ),
                traffic_light_retry_tile_overlap=(
                    self.traffic_light_retry_tile_overlap
                ),
                traffic_light_proposal_min_confidence=(
                    self.traffic_light_proposal_min_confidence
                ),
                traffic_light_selection_after_crossing_seconds=(
                    self.traffic_light_selection_after_crossing_seconds
                ),
                min_ego_confidence_for_tl_relevance=(
                    self.min_ego_confidence_for_tl_relevance
                ),
            )
        if self.enable_ego_motion:
            numeric_non_negative["ego_lookahead_seconds"] = (
                self.ego_lookahead_seconds
            )
        if self.enable_snippets:
            numeric_non_negative.update(
                snippet_before_seconds=self.snippet_before_seconds,
                snippet_after_seconds=self.snippet_after_seconds,
            )
        for name, value in numeric_non_negative.items():
            if not math.isfinite(float(value)) or float(value) < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.enable_traffic_light and (
            not math.isfinite(float(self.traffic_light_sample_period_seconds))
            or float(self.traffic_light_sample_period_seconds) <= 0
        ):
            raise ValueError("traffic_light_sample_period_seconds must be positive")
        if self.enable_ego_motion and (
            not math.isfinite(float(self.ego_sample_period_seconds))
            or float(self.ego_sample_period_seconds) <= 0
        ):
            raise ValueError("ego_sample_period_seconds must be positive")
        if self.enable_traffic_light and int(self.traffic_light_image_size) <= 0:
            raise ValueError("traffic_light_image_size must be positive")
        if self.enable_traffic_light and int(self.traffic_light_retry_image_size) <= 0:
            raise ValueError("traffic_light_retry_image_size must be positive")
        if self.enable_traffic_light and int(self.traffic_light_retry_tile_count) < 1:
            raise ValueError("traffic_light_retry_tile_count must be at least 1")
        if self.enable_traffic_light and int(self.traffic_light_proposal_max_per_frame) < 1:
            raise ValueError("traffic_light_proposal_max_per_frame must be at least 1")
        if self.enable_traffic_light and int(self.traffic_light_proposal_image_size) <= 0:
            raise ValueError("traffic_light_proposal_image_size must be positive")
        if self.enable_traffic_light and int(self.traffic_light_lane_estimation_max_frames) < 1:
            raise ValueError("traffic_light_lane_estimation_max_frames must be at least 1")
        if self.enable_traffic_light and int(self.traffic_light_lane_estimation_resize_width) <= 0:
            raise ValueError("traffic_light_lane_estimation_resize_width must be positive")
        if self.enable_traffic_light and not 0.0 <= float(self.traffic_light_unknown_signal_type_score) <= 1.0:
            raise ValueError("traffic_light_unknown_signal_type_score must be between 0 and 1")
        if self.enable_traffic_light and not 0.0 <= float(self.traffic_light_retry_tile_overlap) < 1.0:
            raise ValueError("traffic_light_retry_tile_overlap must be in [0, 1)")
        if self.enable_traffic_light:
            mode = str(self.traffic_light_selection_mode or "").strip().lower()
            if mode != "car_approach":
                raise ValueError(
                    "traffic_light_selection_mode must be 'car_approach'"
                )
        if self.enable_ego_motion and int(self.ego_max_frames) < 2:
            raise ValueError("ego_max_frames must be at least 2")
        if self.enable_snippets and not str(self.snippet_output_dir or "").strip():
            raise ValueError("snippet_output_dir is required when snippets are enabled")
        if self.enable_snippets and int(self.snippet_min_traffic_light_detections) < 1:
            raise ValueError(
                "snippet_min_traffic_light_detections must be at least 1"
            )


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    return number if math.isfinite(number) else float(default)


def _int_or(value: Any, default: int = 0) -> int:
    return int(_finite_float(value, float(default)))


def _overlapping_tile_ranges(tile_count: int, overlap: float) -> list[tuple[float, float]]:
    """Return full width overlapping horizontal detector tiles."""
    count = max(1, int(tile_count))
    overlap_value = max(0.0, min(0.90, float(overlap)))
    if count == 1:
        return [(0.0, 1.0)]
    base_width = 1.0 / float(count)
    extension = overlap_value * base_width
    ranges: list[tuple[float, float]] = []
    for index in range(count):
        start = max(0.0, index * base_width - extension / 2.0)
        end = min(1.0, (index + 1) * base_width + extension / 2.0)
        ranges.append((start, end))
    return ranges


def _frames_near_target(
    frames: list[tuple[int, Any]],
    *,
    target_frame: int,
    maximum_count: int = 9,
) -> list[tuple[int, Any]]:
    """Keep a small, temporally balanced detector retry set."""
    valid = [
        (int(frame_number), frame)
        for frame_number, frame in frames
        if frame is not None
    ]
    ordered = sorted(
        valid,
        key=lambda item: (
            abs(int(item[0]) - int(target_frame)),
            int(item[0]),
        ),
    )
    selected = ordered[:max(1, int(maximum_count))]
    return sorted(selected, key=lambda item: int(item[0]))


def _ego_lane_retry_range(
    approach_estimate: dict[str, Any] | None,
) -> tuple[tuple[float, float], float, float]:
    """Return an adaptive high resolution retry crop around the ego approach."""
    estimate = calibrate_approach_estimate(approach_estimate)
    anchor_x = max(
        0.0,
        min(1.0, _finite_float(estimate.get("anchor_x"), 0.5)),
    )
    confidence = max(
        0.0,
        min(1.0, _finite_float(estimate.get("confidence"), 0.0)),
    )
    half_width = 0.20 + 0.08 * (1.0 - confidence)
    return (
        (
            max(0.0, anchor_x - half_width),
            min(1.0, anchor_x + half_width),
        ),
        anchor_x,
        confidence,
    )


def _merge_traffic_light_observations(
    existing: list[dict[str, Any]] | None,
    additional: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Merge detector passes while retaining the strongest duplicate."""
    deduplicated: dict[tuple[Any, ...], dict[str, Any]] = {}
    for observation in list(existing or []) + list(additional or []):
        if not isinstance(observation, dict):
            continue
        key = (
            _int_or(observation.get("frame"), -1),
            str(observation.get("raw_class") or ""),
            round(_finite_float(observation.get("centre_x"), 0.5), 3),
            round(_finite_float(observation.get("centre_y"), 0.5), 3),
        )
        current = deduplicated.get(key)
        if current is None or _finite_float(
            observation.get("confidence"), 0.0
        ) > _finite_float(current.get("confidence"), 0.0):
            deduplicated[key] = observation
    return list(deduplicated.values())


def _source_frame(
    csv_frame: int | float,
    *,
    segment_start_seconds: int,
    csv_frame_base: int,
    source_video_fps: float,
) -> int:
    return int(round(float(segment_start_seconds) * float(source_video_fps))) + int(
        round(float(csv_frame) - float(csv_frame_base))
    )


def _source_seconds(
    csv_frame: int | float,
    *,
    segment_start_seconds: int,
    csv_frame_base: int,
    source_video_fps: float,
) -> float:
    source_frame = _source_frame(
        csv_frame,
        segment_start_seconds=segment_start_seconds,
        csv_frame_base=csv_frame_base,
        source_video_fps=source_video_fps,
    )
    return float(source_frame) / float(source_video_fps)


def _frame_clusters(requested_frames: set[int], max_gap: int = 12) -> list[list[int]]:
    ordered = sorted(requested_frames)
    if not ordered:
        return []
    clusters: list[list[int]] = [[ordered[0]]]
    for frame in ordered[1:]:
        if frame - clusters[-1][-1] <= int(max_gap):
            clusters[-1].append(frame)
        else:
            clusters.append([frame])
    return clusters


def read_requested_video_frames(
    video_path: str,
    *,
    segment_start_seconds: int,
    fps: float,
    csv_frame_base: int,
    requested_frames: set[int],
) -> tuple[dict[int, Any], str, dict[str, float]]:
    """Read sparse CSV-frame requests while decoding short nearby ranges once."""
    if not video_path or not os.path.exists(video_path):
        return {}, "video_unavailable", {"source_video_fps": float(fps)}
    if not requested_frames:
        return {}, "no_frames_requested", {"source_video_fps": float(fps)}

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        capture.release()
        return {}, "open_failed", {"source_video_fps": float(fps)}

    try:
        source_video_fps = float(capture.get(cv2.CAP_PROP_FPS))
    except Exception:
        source_video_fps = float(fps)
    if not math.isfinite(source_video_fps) or source_video_fps <= 0:
        source_video_fps = float(fps)

    output: dict[int, Any] = {}
    seek_failed = False
    try:
        for cluster in _frame_clusters(requested_frames):
            start_frame = int(cluster[0])
            end_frame = int(cluster[-1])
            wanted = set(cluster)
            start_source_frame = _source_frame(
                start_frame,
                segment_start_seconds=segment_start_seconds,
                csv_frame_base=csv_frame_base,
                source_video_fps=source_video_fps,
            )
            if not capture.set(
                cv2.CAP_PROP_POS_FRAMES,
                max(0, start_source_frame),
            ):
                seek_failed = True
                continue
            for csv_frame in range(start_frame, end_frame + 1):
                ok, frame = capture.read()
                if not ok:
                    break
                if csv_frame in wanted:
                    output[csv_frame] = frame
    finally:
        capture.release()
    return (
        output,
        "seek_failed" if seek_failed else ("ok" if output else "frame_read_failed"),
        {"source_video_fps": source_video_fps},
    )


def _traffic_defaults() -> dict[str, Any]:
    return {
        "traffic_light_visible": False,
        "traffic_light_state": "unknown",
        "traffic_light_raw_class": "",
        "traffic_light_confidence": 0.0,
        "traffic_light_frame": -1,
        "traffic_light_bbox": "",
        "traffic_light_detection_count": 0,
        "traffic_light_state_votes": "{}",
        "traffic_light_relevance": "",
        "traffic_light_notes": "",
        "traffic_light_all_detections": "[]",
        "traffic_light_selected_score": 0.0,
        "traffic_light_second_best_score": 0.0,
        "traffic_light_relevance_margin": 0.0,
        "traffic_light_ambiguous": False,
    }


def _ego_defaults() -> dict[str, Any]:
    return {
        "ego_manoeuvre": "unknown",
        "ego_manoeuvre_confidence": 0.0,
        "ego_motion_frame_pairs": 0,
        "ego_motion_feature_count": 0,
        "ego_motion_median_dx": 0.0,
        "ego_motion_median_magnitude": 0.0,
        "ego_motion_notes": "",
    }



def _snippet_traffic_light_eligibility(
    member_rows: list[dict[str, Any]],
    config: ConvoyContextConfig,
) -> tuple[bool, str]:
    """Decide whether a sequence is reliable enough for snippet export.

    Snippets are intended to be auditable examples of a cyclist convoy together
    with the car traffic light that controls the ego approach. When traffic light
    selection is unresolved, exporting a cyclist-only clip is misleading because
    the filename and annotation stage imply that a relevant signal was found.
    """
    if not bool(config.snippet_require_confident_traffic_light):
        return True, "confidence gate disabled"

    if not bool(config.enable_traffic_light):
        return False, "traffic light context is disabled"

    if not member_rows:
        return False, "no traffic light member results are available"

    minimum_detections = max(
        1,
        int(config.snippet_min_traffic_light_detections),
    )

    failures: list[str] = []
    for index, row in enumerate(member_rows, start=1):
        status = str(row.get("traffic_light_status") or "unknown").strip().lower()
        state = str(row.get("traffic_light_state") or "unknown").strip().lower()
        visible = bool(row.get("traffic_light_visible", False))
        ambiguous = bool(row.get("traffic_light_ambiguous", True))
        detections = _int_or(row.get("traffic_light_detection_count"), 0)
        selected_score = _finite_float(
            row.get("traffic_light_selected_score"),
            0.0,
        )
        relevance_margin = _finite_float(
            row.get("traffic_light_relevance_margin"),
            0.0,
        )

        member_failures: list[str] = []
        if status != "known":
            member_failures.append(f"status={status}")
        if not visible:
            member_failures.append("not_visible")
        if state in {"", "unknown"}:
            member_failures.append(f"state={state or 'unknown'}")
        if ambiguous:
            member_failures.append("ambiguous")
        if detections < minimum_detections:
            member_failures.append(
                f"detections={detections}<{minimum_detections}"
            )
        if selected_score < float(config.traffic_light_min_relevance_score):
            member_failures.append(
                "selected_score="
                f"{selected_score:.4f}<"
                f"{float(config.traffic_light_min_relevance_score):.4f}"
            )
        if relevance_margin < float(config.traffic_light_min_relevance_margin):
            member_failures.append(
                "relevance_margin="
                f"{relevance_margin:.4f}<"
                f"{float(config.traffic_light_min_relevance_margin):.4f}"
            )

        if member_failures:
            failures.append(
                f"member_{index}[{', '.join(member_failures)}]"
            )

    if failures:
        return False, "; ".join(failures)[:500]

    return True, "all members have confident traffic light context"


class ConvoyContextAnnotator:
    """Annotate confirmed convoy DataFrames with automatic video context."""

    _video_extensions = {".mp4", ".mov", ".avi", ".mkv"}

    def __init__(
        self,
        config: ConvoyContextConfig,
        *,
        video_resolver: Optional[Callable[[str], str]] = None,
        video_downloader: Optional[Callable[[str], str]] = None,
        traffic_light_detector: Any = None,
        traffic_light_detector_factory: Optional[Callable[[], Any]] = None,
        ego_motion_estimator: Any = None,
        ego_motion_estimator_factory: Optional[Callable[[], Any]] = None,
        frame_reader: Optional[Callable[..., Any]] = None,
        snippet_writer: Optional[Callable[..., dict[str, Any]]] = None,
    ) -> None:
        config.validate()
        self.config = config
        self.video_resolver = video_resolver
        self.video_downloader = video_downloader
        self.traffic_light_detector = traffic_light_detector
        self.traffic_light_detector_factory = traffic_light_detector_factory
        self.ego_motion_estimator = ego_motion_estimator
        self.ego_motion_estimator_factory = ego_motion_estimator_factory
        self.frame_reader = frame_reader or read_requested_video_frames
        self.snippet_writer = snippet_writer or export_convoy_snippet
        self._video_cache: dict[str, tuple[str, str]] = {}
        self._video_index: Optional[dict[str, str]] = None
        self._traffic_proposal_cache: dict[str, pl.DataFrame] = {}
        self._detector_initialised = traffic_light_detector is not None
        self._ego_initialised = ego_motion_estimator is not None
        self._detector_error = ""

    def _build_video_index(self) -> dict[str, str]:
        index: dict[str, str] = {}
        for root in self.config.video_roots:
            root_path = os.path.abspath(str(root))
            if not os.path.exists(root_path):
                continue
            for current_root, dirs, files in os.walk(root_path):
                dirs.sort()
                for name in sorted(files):
                    stem, extension = os.path.splitext(name)
                    if extension.lower() not in self._video_extensions:
                        continue
                    index.setdefault(stem, os.path.join(current_root, name))
        return index

    def _resolve_video(self, source_video_id: str) -> tuple[str, str]:
        key = str(source_video_id)
        if key in self._video_cache:
            return self._video_cache[key]
        if not valid_source_video_id(key):
            self._video_cache[key] = ("", "invalid_source_video_id")
            return self._video_cache[key]

        path = ""
        status = "not_found"
        if self.video_resolver is not None:
            try:
                path = str(self.video_resolver(key) or "")
                if path and os.path.isfile(path):
                    path, status = os.path.abspath(path), "local"
                else:
                    path, status = "", "not_found"
            except Exception:
                path, status = "", "resolver_failed"
        else:
            if self._video_index is None:
                self._video_index = self._build_video_index()
            path = str(self._video_index.get(key, ""))
            status = "local" if path else "not_found"

        if (
            not path
            and self.config.download_missing_videos
            and self.video_downloader is not None
        ):
            try:
                downloaded_path = str(self.video_downloader(key) or "")
                if downloaded_path and os.path.isfile(downloaded_path):
                    path, status = os.path.abspath(downloaded_path), "downloaded"
                else:
                    path, status = "", "download_failed"
            except Exception:
                path, status = "", "download_failed"
        self._video_cache[key] = (path, status)
        return path, status

    def _get_detector(self) -> Any:
        if self._detector_initialised:
            return self.traffic_light_detector
        self._detector_initialised = True
        if not self.config.enable_traffic_light:
            return None
        if self.traffic_light_detector_factory is not None:
            try:
                self.traffic_light_detector = self.traffic_light_detector_factory()
                if self.traffic_light_detector is None:
                    self._detector_error = "traffic-light detector factory returned no detector"
            except Exception as exc:
                self.traffic_light_detector = None
                self._detector_error = f"traffic-light detector factory failed: {exc}"
            return self.traffic_light_detector

        attempted_paths: list[str] = []
        for model_path in self.config.traffic_light_model_paths:
            if not os.path.exists(model_path):
                continue
            attempted_paths.append(str(model_path))
            try:
                from utils.traffic_light_state import TrafficLightStateDetector

                self.traffic_light_detector = TrafficLightStateDetector(
                    model_path=model_path,
                    confidence=self.config.traffic_light_confidence,
                    upper_y_ratio=self.config.traffic_light_upper_y_ratio,
                    min_box_area_ratio=self.config.traffic_light_min_box_area_ratio,
                    min_state_confidence=self.config.traffic_light_min_state_confidence,
                    imgsz=self.config.traffic_light_image_size,
                    min_relevance_score=self.config.traffic_light_min_relevance_score,
                    min_relevance_margin=self.config.traffic_light_min_relevance_margin,
                )
                break
            except Exception as exc:
                self.traffic_light_detector = None
                self._detector_error = f"{model_path}: {exc}"
        if self.traffic_light_detector is None and not self._detector_error:
            if attempted_paths:
                self._detector_error = "configured traffic-light models could not be loaded"
            else:
                self._detector_error = "no configured traffic-light model file exists"
        return self.traffic_light_detector

    def _get_ego_estimator(self) -> Any:
        if self._ego_initialised:
            return self.ego_motion_estimator
        self._ego_initialised = True
        if not self.config.enable_ego_motion:
            return None
        try:
            if self.ego_motion_estimator_factory is not None:
                self.ego_motion_estimator = self.ego_motion_estimator_factory()
            else:
                self.ego_motion_estimator = EgoMotionEstimator()
        except Exception:
            self.ego_motion_estimator = None
        return self.ego_motion_estimator

    def _read_frames(
        self,
        video_path: str,
        *,
        segment_start_seconds: int,
        fps: float,
        csv_frame_base: int,
        requested_frames: set[int],
    ) -> tuple[dict[int, Any], str, dict[str, Any]]:
        result = self.frame_reader(
            video_path,
            segment_start_seconds=segment_start_seconds,
            fps=fps,
            csv_frame_base=csv_frame_base,
            requested_frames=requested_frames,
        )
        if isinstance(result, tuple) and len(result) == 3:
            frames, status, metadata = result
            return dict(frames or {}), str(status), dict(metadata or {})
        if isinstance(result, tuple) and len(result) == 2:
            frames, status = result
            return dict(frames or {}), str(status), {}
        return dict(result or {}), "ok" if result else "frame_read_failed", {}


    def _traffic_light_proposals(
        self,
        csv_path: str,
        *,
        requested_frames: set[int],
        approach_estimate: dict[str, Any] | None,
    ) -> dict[int, list[dict[str, Any]]]:
        """Return stable generic traffic light boxes from the detector CSV.

        The existing object detector already tracks COCO class 9 traffic
        lights. These tracks provide spatial proposals only. State and
        pictogram still come from the dedicated KASTEL model.
        """
        if (
            not self.config.traffic_light_use_detector_proposals
            or not requested_frames
        ):
            return {}
        path = os.path.abspath(str(csv_path or ""))
        if not path or not os.path.isfile(path):
            return {}

        class_id = int(self.config.traffic_light_proposal_class_id)
        cache_key = f"{path}::{class_id}"
        proposal_table = self._traffic_proposal_cache.get(cache_key)
        if proposal_table is None:
            required_columns = [
                "yolo-id",
                "x-center",
                "y-center",
                "width",
                "height",
                "unique-id",
                "confidence",
                "frame-count",
            ]
            try:
                table = pl.read_csv(
                    path,
                    columns=required_columns,
                    infer_schema_length=10000,
                )
                proposal_table = (
                    table.filter(
                        pl.col("yolo-id").cast(pl.Int64, strict=False)
                        == pl.lit(class_id)
                    )
                    .select(required_columns)
                )
            except Exception:
                return {}
            # Keep only a very small cache because detector CSVs can be large.
            if len(self._traffic_proposal_cache) >= 2:
                oldest_key = next(iter(self._traffic_proposal_cache))
                self._traffic_proposal_cache.pop(oldest_key, None)
            self._traffic_proposal_cache[cache_key] = proposal_table

        frame_values = sorted({int(frame) for frame in requested_frames})
        try:
            selected = proposal_table.filter(
                pl.col("frame-count")
                .cast(pl.Int64, strict=False)
                .is_in(frame_values)
                & (
                    pl.col("confidence").cast(pl.Float64, strict=False)
                    >= float(self.config.traffic_light_proposal_min_confidence)
                )
            )
        except Exception:
            return {}
        if selected.height == 0:
            return {}

        calibrated = calibrate_approach_estimate(approach_estimate)
        lane_anchor_x = max(
            0.0,
            min(1.0, _finite_float(calibrated.get("anchor_x"), 0.5)),
        )
        maximum_per_frame = max(
            1,
            int(self.config.traffic_light_proposal_max_per_frame),
        )
        grouped: dict[int, list[dict[str, Any]]] = {}
        for row in selected.iter_rows(named=True):
            frame_number = _int_or(row.get("frame-count"), -1)
            centre_x = _finite_float(row.get("x-center"), -1.0)
            centre_y = _finite_float(row.get("y-center"), -1.0)
            width = _finite_float(row.get("width"), 0.0)
            height = _finite_float(row.get("height"), 0.0)
            confidence = _finite_float(row.get("confidence"), 0.0)
            if (
                frame_number < 0
                or not 0.0 <= centre_x <= 1.0
                or not 0.0 <= centre_y <= 0.78
                or width <= 0.0
                or height <= 0.0
            ):
                continue
            x1 = max(0.0, centre_x - width / 2.0)
            y1 = max(0.0, centre_y - height / 2.0)
            x2 = min(1.0, centre_x + width / 2.0)
            y2 = min(1.0, centre_y + height / 2.0)
            if x2 <= x1 or y2 <= y1:
                continue
            lane_support = math.exp(
                -0.5 * ((centre_x - lane_anchor_x) / 0.32) ** 2
            )
            vertical_support = math.exp(
                -0.5 * ((centre_y - 0.42) / 0.28) ** 2
            )
            proposal_rank = (
                0.50 * confidence
                + 0.35 * lane_support
                + 0.15 * vertical_support
            )
            grouped.setdefault(frame_number, []).append(
                {
                    "track_id": _int_or(row.get("unique-id"), -1),
                    "confidence": float(confidence),
                    "rank_score": float(proposal_rank),
                    "bbox_norm": {
                        "x1": float(x1),
                        "y1": float(y1),
                        "x2": float(x2),
                        "y2": float(y2),
                    },
                }
            )

        return {
            frame_number: sorted(
                proposals,
                key=lambda item: float(item.get("rank_score", 0.0)),
                reverse=True,
            )[:maximum_per_frame]
            for frame_number, proposals in grouped.items()
            if proposals
        }


    @staticmethod
    def _proposal_fallback_observations(
        proposals_by_frame: dict[int, list[dict[str, Any]]],
        frames: list[tuple[int, Any]],
        *,
        minimum_track_frames: int = 3,
    ) -> list[dict[str, Any]]:
        """Convert stable generic detector tracks into state-unknown observations.

        The dedicated state model may fail on small or distant signal heads even
        when the generic detector has tracked the physical traffic light for many
        frames. In that case the generic box is retained for localisation only.
        It is explicitly marked as unclassified, so it can be visualised without
        being reported as a known green, yellow or red state.
        """
        if not proposals_by_frame or not frames:
            return []

        frame_shapes: dict[int, tuple[int, int]] = {}
        for frame_number, frame in frames:
            if frame is None:
                continue
            try:
                height, width = frame.shape[:2]
            except Exception:
                continue
            if int(width) > 0 and int(height) > 0:
                frame_shapes[int(frame_number)] = (int(width), int(height))

        track_frames: dict[int, set[int]] = {}
        for frame_number, proposals in proposals_by_frame.items():
            if int(frame_number) not in frame_shapes:
                continue
            for proposal in list(proposals or []):
                track_id = _int_or(proposal.get("track_id"), -1)
                if track_id < 0:
                    continue
                track_frames.setdefault(track_id, set()).add(int(frame_number))

        stable_track_ids = {
            track_id
            for track_id, observed_frames in track_frames.items()
            if len(observed_frames) >= max(1, int(minimum_track_frames))
        }
        if not stable_track_ids:
            return []

        observations: list[dict[str, Any]] = []
        for frame_number, proposals in proposals_by_frame.items():
            frame_number = int(frame_number)
            shape = frame_shapes.get(frame_number)
            if shape is None:
                continue
            width, height = shape
            image_area = max(float(width * height), 1.0)

            for proposal in list(proposals or []):
                track_id = _int_or(proposal.get("track_id"), -1)
                if track_id not in stable_track_ids:
                    continue
                bbox_norm = proposal.get("bbox_norm")
                if not isinstance(bbox_norm, dict):
                    continue
                try:
                    x1_norm = max(0.0, min(1.0, float(bbox_norm["x1"])))
                    y1_norm = max(0.0, min(1.0, float(bbox_norm["y1"])))
                    x2_norm = max(0.0, min(1.0, float(bbox_norm["x2"])))
                    y2_norm = max(0.0, min(1.0, float(bbox_norm["y2"])))
                except (KeyError, TypeError, ValueError):
                    continue
                if x2_norm <= x1_norm or y2_norm <= y1_norm:
                    continue

                x1 = x1_norm * float(width)
                y1 = y1_norm * float(height)
                x2 = x2_norm * float(width)
                y2 = y2_norm * float(height)
                box_width = x2 - x1
                box_height = y2 - y1
                box_area = box_width * box_height
                if box_width < 2.0 or box_height < 5.0 or box_area < 16.0:
                    continue

                proposal_confidence = max(
                    0.0,
                    min(1.0, _finite_float(proposal.get("confidence"), 0.0)),
                )
                # This confidence describes only physical traffic-light
                # localisation. It must not be interpreted as state confidence.
                localisation_confidence = max(
                    0.08,
                    min(0.45, 0.45 * proposal_confidence),
                )
                observations.append(
                    {
                        "frame": frame_number,
                        "raw_class": "traffic_light_unclassified",
                        "state": "unknown",
                        "signal_type": "car",
                        "confidence": localisation_confidence,
                        "score": localisation_confidence,
                        "bbox": {
                            "x1": round(x1, 2),
                            "y1": round(y1, 2),
                            "x2": round(x2, 2),
                            "y2": round(y2, 2),
                        },
                        "centre_x": round((x1_norm + x2_norm) / 2.0, 4),
                        "centre_y": round((y1_norm + y2_norm) / 2.0, 4),
                        "box_width_pixels": round(box_width, 3),
                        "box_height_pixels": round(box_height, 3),
                        "box_area_pixels": round(box_area, 3),
                        "box_area_ratio": round(box_area / image_area, 8),
                        "detection_pass": "generic_detector_proposal_fallback",
                        "proposal_only": True,
                        "proposal_track_id": track_id,
                        "proposal_confidence": round(proposal_confidence, 4),
                    }
                )
        return observations

    def _summarise_observations(
        self,
        detector: Any,
        observations: list[dict[str, Any]],
        *,
        target_frame: int,
        ego_manoeuvre: str,
        ego_confidence: float,
        approach_estimate: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if hasattr(detector, "summarise_observations"):
            return detector.summarise_observations(
                observations,
                target_frame=target_frame,
                ego_manoeuvre=ego_manoeuvre,
                ego_manoeuvre_confidence=ego_confidence,
            )
        return select_relevant_traffic_light(
            observations,
            ego_manoeuvre=ego_manoeuvre,
            ego_manoeuvre_confidence=ego_confidence,
            target_frame=target_frame,
            min_relevance_score=float(
                getattr(detector, "min_relevance_score", self.config.traffic_light_min_relevance_score)
            ),
            min_margin=float(
                getattr(detector, "min_relevance_margin", self.config.traffic_light_min_relevance_margin)
            ),
            min_state_confidence=float(
                getattr(detector, "min_state_confidence", self.config.traffic_light_min_state_confidence)
            ),
            selection_mode=self.config.traffic_light_selection_mode,
            approach_estimate=approach_estimate,
            lane_alignment_sigma=self.config.traffic_light_lane_alignment_sigma,
            unknown_signal_type_score=(
                self.config.traffic_light_unknown_signal_type_score
            ),
            crossing_active=True,
        )

    @staticmethod
    def _traffic_status(summary: dict[str, Any]) -> str:
        count = _int_or(summary.get("traffic_light_detection_count"), 0)
        state = str(summary.get("traffic_light_state") or "unknown")
        ambiguous = bool(summary.get("traffic_light_ambiguous", False))
        if count <= 0:
            return "no_detection"
        if ambiguous:
            return "ambiguous"
        if state in {"green", "non_green", "off"}:
            return "known"
        return "detected_unresolved"

    def annotate(
        self,
        sequence_summary: pl.DataFrame,
        sequence_members: pl.DataFrame,
        *,
        segment_start_seconds: int,
        csv_frame_base: int,
    ) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Return sequence and member context rows for confirmed convoys."""
        if sequence_summary.height == 0 or sequence_members.height == 0:
            return empty_sequence_context(), empty_member_context()

        required_summary = {"sequence_id", "mapping_id", "source_video_id", "video_key"}
        required_members = {
            "sequence_id",
            "event_id",
            "sequence_position",
            "sequence_size",
            "cyclist_id",
            "bicycle_id",
            "crossing_frame_exact",
            "road_exit_frame",
            "fps",
        }
        missing_summary = required_summary - set(sequence_summary.columns)
        missing_members = required_members - set(sequence_members.columns)
        if missing_summary:
            raise ValueError(f"sequence summary is missing columns: {sorted(missing_summary)}")
        if missing_members:
            raise ValueError(f"sequence members are missing columns: {sorted(missing_members)}")

        sequence_rows: list[dict[str, Any]] = []
        member_rows: list[dict[str, Any]] = []
        ordered_summary = sequence_summary.sort(["video_key", "sequence_id"])

        for summary in ordered_summary.iter_rows(named=True):
            sequence_id = str(summary.get("sequence_id") or "")
            members = sequence_members.filter(pl.col("sequence_id") == sequence_id).sort(
                "sequence_position"
            )
            if members.height == 0:
                continue
            member_dicts = list(members.iter_rows(named=True))
            fps = _finite_float(member_dicts[0].get("fps"), 0.0)
            if fps <= 0:
                raise ValueError(f"sequence {sequence_id!r} has invalid fps")

            source_video_id = str(
                summary.get("source_video_id")
                or member_dicts[0].get("source_video_id")
                or ""
            )
            video_requested = (
                self.config.enable_traffic_light
                or self.config.enable_ego_motion
                or self.config.enable_snippets
            )
            frame_context_requested = (
                self.config.enable_traffic_light or self.config.enable_ego_motion
            )
            if video_requested:
                video_path, video_status = self._resolve_video(source_video_id)
            else:
                video_path, video_status = "", "not_requested"
            crossing_targets = [
                max(
                    int(csv_frame_base),
                    int(round(_finite_float(member.get("crossing_frame_exact"), 0.0))),
                )
                for member in member_dicts
            ]
            road_exits = [
                _finite_float(member.get("road_exit_frame"), float(target))
                for member, target in zip(member_dicts, crossing_targets)
            ]
            road_entries = [
                _finite_float(member.get("road_entry_frame"), float(target))
                for member, target in zip(member_dicts, crossing_targets)
            ]
            ego_anchor = max(int(csv_frame_base), int(math.floor(max(road_exits))) + 1)

            tl_before = int(round(self.config.traffic_light_window_before_seconds * fps))
            tl_after = int(round(self.config.traffic_light_window_after_seconds * fps))
            tl_step = max(1, int(round(self.config.traffic_light_sample_period_seconds * fps)))
            tl_requests: list[set[int]] = []
            for target in crossing_targets:
                if not self.config.enable_traffic_light:
                    tl_requests.append(set())
                    continue
                start = max(int(csv_frame_base), int(target) - tl_before)
                end = max(start, int(target) + tl_after)
                requested = set(range(start, end + 1, tl_step))
                requested.add(int(target))
                tl_requests.append(requested)

            ego_end = max(
                ego_anchor + 1,
                ego_anchor + int(round(self.config.ego_lookahead_seconds * fps)),
            )
            ego_step = max(1, int(round(self.config.ego_sample_period_seconds * fps)))
            ego_requested = (
                set(range(ego_anchor, ego_end + 1, ego_step))
                if self.config.enable_ego_motion
                else set()
            )
            ego_requested = set(
                sorted(ego_requested)[: int(self.config.ego_max_frames)]
            )
            all_requested: set[int] = set().union(*tl_requests, ego_requested)

            frame_cache: dict[int, Any] = {}
            frame_status = "not_requested"
            frame_metadata: dict[str, Any] = {}
            if video_path and frame_context_requested:
                try:
                    frame_cache, frame_status, frame_metadata = self._read_frames(
                        video_path,
                        segment_start_seconds=int(segment_start_seconds),
                        fps=fps,
                        csv_frame_base=int(csv_frame_base),
                        requested_frames=all_requested,
                    )
                except Exception:
                    frame_cache, frame_status, frame_metadata = {}, "frame_read_failed", {}
            source_video_fps = _finite_float(
                frame_metadata.get("source_video_fps"),
                fps,
            )
            if source_video_fps <= 0:
                source_video_fps = fps

            # Snippet export is intentionally delayed until after traffic-light
            # selection so the saved video can draw the relevant light and all
            # confirmed cyclist tracks.
            snippet_result = empty_snippet_result()

            ego_summary = _ego_defaults()
            if not self.config.enable_ego_motion:
                ego_status = "not_requested"
            elif not video_path:
                ego_status = "video_unavailable"
                ego_summary["ego_motion_notes"] = video_status
            else:
                ego_frames = [(frame, frame_cache[frame]) for frame in sorted(ego_requested) if frame in frame_cache]
                if len(ego_frames) < 2:
                    ego_status = "frame_read_failed"
                    ego_summary["ego_motion_notes"] = frame_status
                else:
                    estimator = self._get_ego_estimator()
                    if estimator is None:
                        ego_status = "estimator_unavailable"
                    else:
                        try:
                            ego_summary.update(estimator.estimate(ego_frames) or {})
                            ego_status = (
                                "known"
                                if str(ego_summary.get("ego_manoeuvre") or "unknown") != "unknown"
                                else "insufficient_evidence"
                            )
                        except Exception as exc:
                            ego_status = "inference_failed"
                            ego_summary["ego_motion_notes"] = str(exc)

            ego_confidence = _finite_float(ego_summary.get("ego_manoeuvre_confidence"), 0.0)
            ego_hint = str(ego_summary.get("ego_manoeuvre") or "unknown")
            if ego_confidence < self.config.min_ego_confidence_for_tl_relevance:
                ego_hint = "unknown"

            detector = None
            detector_error = ""
            all_observations: Optional[list[dict[str, Any]]] = None
            tl_union = set().union(*tl_requests) if tl_requests else set()
            tl_frames = [
                (frame, frame_cache[frame])
                for frame in sorted(tl_union)
                if frame in frame_cache
            ]
            if self.config.enable_traffic_light and video_path and tl_frames:
                detector = self._get_detector()
                if detector is not None and hasattr(detector, "detect_frames"):
                    if tl_frames:
                        try:
                            all_observations = list(detector.detect_frames(tl_frames) or [])
                        except Exception as exc:
                            all_observations = None
                            detector_error = str(exc)

            # Estimate a local car approach from frames before and during the
            # cyclist crossing. This is image relative and needs no localisation.
            approach_frames = [
                (frame, frame_cache[frame])
                for frame in sorted(tl_union)
                if frame in frame_cache and int(frame) <= int(max(crossing_targets))
            ]
            if self.config.traffic_light_lane_estimation_enabled:
                try:
                    approach_estimate = estimate_car_approach(
                        approach_frames,
                        max_frames=self.config.traffic_light_lane_estimation_max_frames,
                        resize_width=self.config.traffic_light_lane_estimation_resize_width,
                    )
                except Exception as exc:
                    approach_estimate = {
                        "anchor_x": 0.5,
                        "vanishing_y": 0.45,
                        "confidence": 0.0,
                        "method": "lane_estimation_failed",
                        "notes": str(exc)[:300],
                    }
            else:
                approach_estimate = {
                    "anchor_x": 0.5,
                    "vanishing_y": 0.45,
                    "confidence": 0.0,
                    "method": "lane_estimation_disabled",
                }

            # Select one physical car traffic light for the complete sequence.
            # Bicycle, pedestrian, tram and bus signals are not eligible as the
            # primary signal. No fixed horizontal image corridor is used.
            sequence_tl_summary = _traffic_defaults()
            selected_traffic_observations: list[dict[str, Any]] = []
            sequence_tl_attempted = False
            sequence_tl_status = "not_requested"
            sequence_target = max(crossing_targets)

            if not self.config.enable_traffic_light:
                sequence_tl_status = "not_requested"
            elif not video_path:
                sequence_tl_status = "video_unavailable"
                sequence_tl_summary["traffic_light_notes"] = video_status
            elif not tl_frames:
                sequence_tl_status = "frame_read_failed"
                sequence_tl_summary["traffic_light_notes"] = frame_status
            elif detector is None:
                sequence_tl_status = "model_unavailable"
                sequence_tl_summary["traffic_light_notes"] = self._detector_error
            elif detector_error:
                sequence_tl_attempted = True
                sequence_tl_status = "inference_failed"
                sequence_tl_summary["traffic_light_notes"] = detector_error
            else:
                sequence_tl_attempted = True
                try:
                    if all_observations is None:
                        all_observations = list(detector.detect_frames(tl_frames) or [])

                    selection_end = sequence_target + int(
                        round(
                            self.config.traffic_light_selection_after_crossing_seconds
                            * fps
                        )
                    )
                    selection_frames = {
                        frame
                        for frame in tl_union
                        if int(frame) <= int(selection_end)
                    }

                    def select_from_current_observations() -> dict[str, Any]:
                        location = member_dicts[0] if member_dicts else {}
                        return select_sequence_relevant_traffic_light(
                            list(all_observations or []),
                            selection_frames=selection_frames,
                            target_frame=sequence_target,
                            ego_manoeuvre=ego_hint,
                            ego_manoeuvre_confidence=ego_confidence,
                            min_relevance_score=float(
                                getattr(
                                    detector,
                                    "min_relevance_score",
                                    self.config.traffic_light_min_relevance_score,
                                )
                            ),
                            min_margin=float(
                                getattr(
                                    detector,
                                    "min_relevance_margin",
                                    self.config.traffic_light_min_relevance_margin,
                                )
                            ),
                            min_state_confidence=float(
                                getattr(
                                    detector,
                                    "min_state_confidence",
                                    self.config.traffic_light_min_state_confidence,
                                )
                            ),
                            selection_mode=self.config.traffic_light_selection_mode,
                            approach_estimate=approach_estimate,
                            lane_alignment_sigma=(
                                self.config.traffic_light_lane_alignment_sigma
                            ),
                            unknown_signal_type_score=(
                                self.config.traffic_light_unknown_signal_type_score
                            ),
                            crossing_active=True,
                            country=str(location.get("country") or ""),
                            region=str(location.get("state") or ""),
                            iso3=str(location.get("iso3") or ""),
                        )

                    sequence_result = select_from_current_observations()

                    retry_supported = (
                        self.config.traffic_light_retry_enabled
                        and hasattr(detector, "detect_frames")
                        and self.config.traffic_light_retry_confidence
                        < self.config.traffic_light_confidence
                    )
                    retry_errors: list[str] = []
                    retry_notes: list[str] = []

                    retry_frames = _frames_near_target(
                        [
                            item
                            for item in tl_frames
                            if int(item[0]) in selection_frames
                        ]
                        or tl_frames,
                        target_frame=sequence_target,
                        maximum_count=9,
                    )

                    # Prefer the stable generic traffic light tracks already
                    # present in the detector CSV. KASTEL classifies crops
                    # around those boxes, so text overlays, cyclist regions and
                    # lane markings are never used as retry targets.
                    proposal_retry_required = (
                        retry_supported
                        and hasattr(detector, "detect_proposal_frames")
                        and bool(retry_frames)
                        and (
                            bool(
                                sequence_result.get(
                                    "traffic_light_ambiguous", False
                                )
                            )
                            or not bool(
                                sequence_result.get(
                                    "_selected_renderable", False
                                )
                            )
                            or _int_or(
                                sequence_result.get(
                                    "_selected_unique_frame_count"
                                ),
                                0,
                            )
                            < 3
                        )
                    )
                    if proposal_retry_required:
                        detector_csv_path = str(
                            member_dicts[0].get("csv_path")
                            or summary.get("csv_path")
                            or ""
                        )
                        proposal_map = self._traffic_light_proposals(
                            detector_csv_path,
                            requested_frames={
                                int(frame) for frame, _ in retry_frames
                            },
                            approach_estimate=approach_estimate,
                        )
                        if proposal_map:
                            try:
                                proposal_observations = list(
                                    detector.detect_proposal_frames(
                                        retry_frames,
                                        proposal_map,
                                        confidence_override=max(
                                            0.10,
                                            float(
                                                self.config.traffic_light_retry_confidence
                                            ),
                                        ),
                                        imgsz_override=int(
                                            self.config.traffic_light_proposal_image_size
                                        ),
                                        batch_size_override=2,
                                    )
                                    or []
                                )
                            except Exception as proposal_exc:
                                proposal_observations = []
                                retry_errors.append(str(proposal_exc))
                            proposal_fallback_observations = (
                                self._proposal_fallback_observations(
                                    proposal_map,
                                    retry_frames,
                                    minimum_track_frames=3,
                                )
                            )
                            combined_proposal_observations = [
                                *proposal_observations,
                                *proposal_fallback_observations,
                            ]
                            if combined_proposal_observations:
                                all_observations = (
                                    _merge_traffic_light_observations(
                                        all_observations,
                                        combined_proposal_observations,
                                    )
                                )
                                sequence_result = (
                                    select_from_current_observations()
                                )
                                if proposal_observations:
                                    retry_notes.append(
                                        "generic detector proposal crops classified by state model"
                                    )
                                if proposal_fallback_observations:
                                    retry_notes.append(
                                        "stable generic traffic light tracks retained as unclassified localisation fallback"
                                    )
                                retry_notes.append(
                                    "proposal_track_count="
                                    f"{len({item.get('proposal_track_id') for item in combined_proposal_observations})}"
                                )

                    # Only use an arbitrary lane-centred crop if proposal-guided
                    # state inference did not produce a renderable result.
                    lane_retry_range, lane_anchor_x, lane_confidence = (
                        _ego_lane_retry_range(approach_estimate)
                    )
                    focused_retry_required = (
                        retry_supported
                        and lane_confidence >= 0.25
                        and (
                            bool(
                                sequence_result.get(
                                    "_lane_focused_retry_required", False
                                )
                            )
                            or bool(
                                sequence_result.get(
                                    "traffic_light_ambiguous", False
                                )
                            )
                            or not bool(
                                sequence_result.get(
                                    "_selected_renderable", False
                                )
                            )
                            or _int_or(
                                sequence_result.get(
                                    "_selected_unique_frame_count"
                                ),
                                0,
                            )
                            < 3
                        )
                    )

                    if focused_retry_required and retry_frames:
                        focused_observations: list[dict[str, Any]] = []
                        try:
                            focused_observations = list(
                                detector.detect_frames(
                                    retry_frames,
                                    confidence_override=(
                                        self.config.traffic_light_retry_confidence
                                    ),
                                    roi_x_range=lane_retry_range,
                                    imgsz_override=(
                                        self.config.traffic_light_retry_image_size
                                    ),
                                    batch_size_override=2,
                                    detection_pass_override=(
                                        "ego_lane_focused_retry"
                                    ),
                                )
                                or []
                            )
                        except TypeError:
                            try:
                                focused_observations = list(
                                    detector.detect_frames(
                                        retry_frames,
                                        confidence_override=(
                                            self.config.traffic_light_retry_confidence
                                        ),
                                        roi_x_range=lane_retry_range,
                                        imgsz_override=(
                                            self.config.traffic_light_retry_image_size
                                        ),
                                    )
                                    or []
                                )
                            except Exception as retry_exc:
                                retry_errors.append(str(retry_exc))
                        except Exception as retry_exc:
                            retry_errors.append(str(retry_exc))

                        if focused_observations:
                            all_observations = _merge_traffic_light_observations(
                                all_observations,
                                focused_observations,
                            )
                            sequence_result = select_from_current_observations()
                            retry_notes.append(
                                "ego lane focused detector retry used"
                            )
                            retry_notes.append(
                                "focused_retry_range="
                                f"({lane_retry_range[0]:.3f},"
                                f"{lane_retry_range[1]:.3f})"
                            )
                            retry_notes.append(
                                f"focused_retry_anchor_x={lane_anchor_x:.3f}"
                            )
                            retry_notes.append(
                                f"focused_retry_lane_confidence={lane_confidence:.3f}"
                            )

                    # Use broad overlapping tiles only when the focused pass did
                    # not produce a reliable ego facing signal. Retry inference
                    # uses at most nine frames and a small batch to avoid the
                    # memory spike caused by one large 1920 pixel batch.
                    eligible_count = _int_or(
                        sequence_result.get("_eligible_candidate_count"), 0
                    )
                    broad_retry_required = (
                        retry_supported
                        and (
                            eligible_count < 2
                            or bool(
                                sequence_result.get(
                                    "traffic_light_ambiguous", False
                                )
                            )
                            or bool(
                                sequence_result.get(
                                    "_lane_focused_retry_required", False
                                )
                            )
                            or str(
                                sequence_result.get(
                                    "traffic_light_relevance"
                                )
                                or ""
                            )
                            in {
                                "no_traffic_light_detected",
                                "no_car_traffic_light_detected",
                                "detected_but_not_scoreable",
                                "low_car_approach_relevance_score",
                                "lane_focused_retry_required",
                            }
                        )
                    )

                    broad_observations: list[dict[str, Any]] = []
                    if broad_retry_required and retry_frames:
                        for retry_range in _overlapping_tile_ranges(
                            self.config.traffic_light_retry_tile_count,
                            self.config.traffic_light_retry_tile_overlap,
                        ):
                            try:
                                broad_observations.extend(
                                    list(
                                        detector.detect_frames(
                                            retry_frames,
                                            confidence_override=(
                                                self.config.traffic_light_retry_confidence
                                            ),
                                            roi_x_range=retry_range,
                                            imgsz_override=(
                                                self.config.traffic_light_retry_image_size
                                            ),
                                            batch_size_override=2,
                                            detection_pass_override=(
                                                "broad_tile_retry"
                                            ),
                                        )
                                        or []
                                    )
                                )
                            except TypeError:
                                try:
                                    broad_observations.extend(
                                        list(
                                            detector.detect_frames(
                                                retry_frames,
                                                confidence_override=(
                                                    self.config.traffic_light_retry_confidence
                                                ),
                                                roi_x_range=retry_range,
                                                imgsz_override=(
                                                    self.config.traffic_light_retry_image_size
                                                ),
                                            )
                                            or []
                                        )
                                    )
                                except Exception as retry_exc:
                                    retry_errors.append(str(retry_exc))
                            except Exception as retry_exc:
                                retry_errors.append(str(retry_exc))

                    if broad_observations:
                        all_observations = _merge_traffic_light_observations(
                            all_observations,
                            broad_observations,
                        )
                        sequence_result = select_from_current_observations()
                        retry_notes.extend(
                            [
                                "overlapping full width detector tile retry used",
                                (
                                    "retry_confidence="
                                    f"{self.config.traffic_light_retry_confidence:.3f}"
                                ),
                                (
                                    "retry_image_size="
                                    f"{self.config.traffic_light_retry_image_size}"
                                ),
                                (
                                    "retry_tile_count="
                                    f"{self.config.traffic_light_retry_tile_count}"
                                ),
                            ]
                        )

                    if retry_notes or retry_errors:
                        sequence_result["traffic_light_notes"] = "; ".join(
                            part
                            for part in (
                                str(
                                    sequence_result.get(
                                        "traffic_light_notes", ""
                                    )
                                ),
                                *retry_notes,
                                (
                                    "traffic light detector retry failed: "
                                    + " | ".join(retry_errors)
                                    if retry_errors
                                    else ""
                                ),
                            )
                            if part
                        )

                    sequence_result = dict(sequence_result or {})
                    selected_traffic_observations = [
                        observation
                        for observation in list(
                            sequence_result.pop("_selected_observations", []) or []
                        )
                        if isinstance(observation, dict)
                    ]
                    for private_key in (
                        "_eligible_candidate_count",
                        "_candidate_count",
                        "_selected_centre_x",
                        "_selected_centre_y",
                        "_selected_lane_offset",
                        "_selected_lane_alignment_score",
                        "_selected_approach_corridor_score",
                        "_selected_unique_frame_count",
                        "_selected_temporal_support",
                        "_lane_focused_retry_required",
                    ):
                        sequence_result.pop(private_key, None)
                    sequence_tl_summary.update(sequence_result)
                    sequence_tl_status = self._traffic_status(sequence_tl_summary)
                except Exception as exc:
                    sequence_tl_status = "inference_failed"
                    sequence_tl_summary["traffic_light_notes"] = str(exc)

            current_member_rows: list[dict[str, Any]] = []
            for member, target, requested in zip(member_dicts, crossing_targets, tl_requests):
                tl_summary = _traffic_defaults()
                attempted = sequence_tl_attempted

                if sequence_tl_status in {
                    "not_requested",
                    "video_unavailable",
                    "frame_read_failed",
                    "model_unavailable",
                    "inference_failed",
                }:
                    tl_summary.update(sequence_tl_summary)
                    tl_status = sequence_tl_status
                elif not selected_traffic_observations:
                    tl_summary.update(sequence_tl_summary)
                    tl_status = self._traffic_status(tl_summary)
                else:
                    member_observations = [
                        observation
                        for observation in selected_traffic_observations
                        if _int_or(observation.get("frame"), -1) in requested
                    ]
                    try:
                        # Summarise colour/state evidence only inside the one
                        # sequence level cluster. This cannot switch to a
                        # competing light because those observations are absent.
                        if member_observations:
                            member_result = self._summarise_observations(
                                detector,
                                member_observations,
                                target_frame=target,
                                ego_manoeuvre=ego_hint,
                                ego_confidence=ego_confidence,
                                approach_estimate=approach_estimate,
                            )
                            member_result = dict(member_result or {})
                            member_result.pop("_selected_observations", None)
                            member_result.pop("_eligible_candidate_count", None)
                            member_result.pop("_candidate_count", None)
                            tl_summary.update(member_result)
                        else:
                            # Keep the sequence choice when the locked light was
                            # not detected in this particular sparse member window.
                            tl_summary.update(sequence_tl_summary)

                        sequence_reason = str(
                            sequence_tl_summary.get("traffic_light_relevance")
                            or "unknown"
                        )
                        member_notes = str(
                            tl_summary.get("traffic_light_notes") or ""
                        ).strip()
                        sequence_notes = str(
                            sequence_tl_summary.get("traffic_light_notes") or ""
                        ).strip()
                        lock_note = (
                            "car traffic light selected from local approach geometry during cyclist crossing and locked for the complete sequence; "
                            f"sequence_target_frame={sequence_target}; "
                            f"sequence_selection={sequence_reason}"
                        )
                        tl_summary["traffic_light_notes"] = "; ".join(
                            part
                            for part in (lock_note, sequence_notes, member_notes)
                            if part
                        )
                        tl_summary["traffic_light_relevance"] = (
                            f"sequence_locked_{sequence_reason}"
                        )
                        tl_summary["traffic_light_selected_score"] = _finite_float(
                            sequence_tl_summary.get("traffic_light_selected_score"),
                            0.0,
                        )
                        tl_summary["traffic_light_second_best_score"] = _finite_float(
                            sequence_tl_summary.get("traffic_light_second_best_score"),
                            0.0,
                        )
                        tl_summary["traffic_light_relevance_margin"] = _finite_float(
                            sequence_tl_summary.get("traffic_light_relevance_margin"),
                            0.0,
                        )
                        tl_summary["traffic_light_ambiguous"] = bool(
                            sequence_tl_summary.get("traffic_light_ambiguous", False)
                        )
                        tl_summary["traffic_light_all_detections"] = str(
                            sequence_tl_summary.get("traffic_light_all_detections")
                            or "[]"
                        )
                        if tl_summary["traffic_light_ambiguous"]:
                            tl_summary["traffic_light_state"] = "unknown"
                        tl_status = self._traffic_status(tl_summary)
                    except Exception as exc:
                        tl_summary.update(sequence_tl_summary)
                        tl_summary["traffic_light_notes"] = (
                            "sequence level traffic light was selected, but member "
                            f"state summarisation failed: {exc}"
                        )
                        tl_status = "inference_failed"

                crossing_exact = _finite_float(member.get("crossing_frame_exact"), float(target))
                crossing_source_frame = _source_frame(
                    crossing_exact,
                    segment_start_seconds=int(segment_start_seconds),
                    csv_frame_base=int(csv_frame_base),
                    source_video_fps=source_video_fps,
                )
                model_path = str(getattr(detector, "model_path", "") or "")
                row = {
                    "sequence_id": sequence_id,
                    "candidate_convoy_id": str(
                        member.get("candidate_convoy_id")
                        or summary.get("candidate_convoy_id")
                        or ""
                    ),
                    "event_id": str(member.get("event_id") or ""),
                    "mapping_id": _int_or(member.get("mapping_id", summary.get("mapping_id")), -1),
                    "source_video_id": source_video_id,
                    "video_key": str(member.get("video_key") or summary.get("video_key") or ""),
                    "file": str(member.get("file") or summary.get("file") or ""),
                    "csv_path": str(member.get("csv_path") or summary.get("csv_path") or ""),
                    "segment_start_seconds": int(segment_start_seconds),
                    "csv_frame_base": int(csv_frame_base),
                    "fps": fps,
                    "source_video_fps": source_video_fps,
                    "sequence_position": _int_or(member.get("sequence_position"), 0),
                    "sequence_size": _int_or(member.get("sequence_size"), members.height),
                    "cyclist_id": _int_or(member.get("cyclist_id"), -1),
                    "bicycle_id": _int_or(member.get("bicycle_id"), -1),
                    "crossing_frame": _int_or(member.get("crossing_frame"), target),
                    "crossing_frame_exact": crossing_exact,
                    "crossing_source_frame": crossing_source_frame,
                    "crossing_source_seconds": _source_seconds(
                        crossing_exact,
                        segment_start_seconds=int(segment_start_seconds),
                        csv_frame_base=int(csv_frame_base),
                        source_video_fps=source_video_fps,
                    ),
                    "video_path": video_path,
                    "video_status": video_status,
                    "frame_read_status": frame_status,
                    "traffic_light_status": tl_status,
                    "traffic_light_auto_attempted": attempted,
                    **tl_summary,
                    "traffic_light_window_start_frame": min(requested) if requested else target,
                    "traffic_light_window_end_frame": max(requested) if requested else target,
                    "traffic_light_model_path": model_path,
                    "ego_relevance_status": ego_status,
                    "ego_relevance_manoeuvre": ego_hint,
                    "ego_relevance_confidence": ego_confidence,
                }
                current_member_rows.append(row)
                member_rows.append(row)

            if self.config.enable_snippets:
                snippet_allowed, snippet_gate_notes = (
                    _snippet_traffic_light_eligibility(
                        current_member_rows,
                        self.config,
                    )
                )
                if not snippet_allowed:
                    snippet_result.update(
                        snippet_status="skipped_unconfident_traffic_light",
                        snippet_path="",
                        snippet_notes=snippet_gate_notes,
                    )
                elif not video_path:
                    snippet_result.update(
                        snippet_status="video_unavailable",
                        snippet_notes=video_status,
                    )
                else:
                    base_snippet_kwargs = {
                        "video_path": video_path,
                        "output_dir": self.config.snippet_output_dir,
                        "sequence_id": sequence_id,
                        "source_video_id": source_video_id,
                        "segment_start_seconds": int(segment_start_seconds),
                        "csv_frame_base": int(csv_frame_base),
                        "first_event_frame": min(road_entries),
                        "last_event_frame": max(road_exits),
                        "before_seconds": self.config.snippet_before_seconds,
                        "after_seconds": self.config.snippet_after_seconds,
                    }
                    annotation_kwargs = {
                        "cyclist_members": member_dicts,
                        "traffic_light_observations": selected_traffic_observations,
                        "draw_annotations": True,
                    }
                    try:
                        try:
                            exported = self.snippet_writer(
                                **base_snippet_kwargs,
                                **annotation_kwargs,
                            )
                        except TypeError as exc:
                            # Preserve compatibility with an injected legacy writer
                            # that does not yet accept annotation arguments.
                            if "unexpected keyword argument" not in str(exc):
                                raise
                            exported = self.snippet_writer(**base_snippet_kwargs)
                        if isinstance(exported, dict):
                            for key in snippet_result:
                                if key in exported:
                                    snippet_result[key] = exported[key]
                            exported_fps = _finite_float(
                                exported.get("source_video_fps"),
                                source_video_fps,
                            )
                            if exported_fps > 0:
                                source_video_fps = exported_fps
                        else:
                            snippet_result.update(
                                snippet_status="write_failed",
                                snippet_notes="snippet writer returned no result",
                            )
                    except Exception as exc:
                        snippet_result.update(
                            snippet_status="write_failed",
                            snippet_notes=str(exc)[:500],
                        )

            tl_statuses = [str(row["traffic_light_status"]) for row in current_member_rows]
            known_rows = [row for row in current_member_rows if row["traffic_light_status"] == "known"]
            known_states = [str(row["traffic_light_state"]) for row in known_rows]
            distinct_states = set(known_states)
            if len(known_rows) == len(current_member_rows) and known_rows:
                completeness = "complete"
                consensus = known_states[0] if len(distinct_states) == 1 else "mixed"
                tl_context_status = "known_consistent" if len(distinct_states) == 1 else "mixed"
            elif known_rows:
                completeness = "partial"
                consensus = known_states[0] if len(distinct_states) == 1 else "mixed"
                tl_context_status = "partial"
            elif all(status == "not_requested" for status in tl_statuses):
                completeness, consensus, tl_context_status = "none", "unknown", "not_requested"
            elif all(status in {"video_unavailable", "model_unavailable"} for status in tl_statuses):
                completeness, consensus, tl_context_status = "none", "unknown", "unavailable"
            else:
                completeness, consensus, tl_context_status = "none", "unknown", "unknown"

            inference_failed = "inference_failed" in tl_statuses or ego_status == "inference_failed"
            semantic_tl = all(
                status in {"known", "ambiguous", "no_detection", "detected_unresolved"}
                for status in tl_statuses
            )
            any_semantic_tl = self.config.enable_traffic_light and any(
                status in {"known", "ambiguous", "no_detection", "detected_unresolved"}
                for status in tl_statuses
            )
            semantic_ego = ego_status in {"known", "insufficient_evidence"}
            enabled_components_complete = (
                (not self.config.enable_traffic_light or semantic_tl)
                and (not self.config.enable_ego_motion or semantic_ego)
            )
            any_enabled_evidence = any_semantic_tl or (
                self.config.enable_ego_motion and semantic_ego
            )
            if not self.config.enable_traffic_light and not self.config.enable_ego_motion:
                context_status = "not_requested"
            elif enabled_components_complete:
                context_status = "complete"
            elif any_enabled_evidence:
                context_status = "partial"
            elif inference_failed:
                context_status = "failed"
            else:
                context_status = "unavailable"

            first_state = str(current_member_rows[0].get("traffic_light_state") or "unknown")
            last_state = str(current_member_rows[-1].get("traffic_light_state") or "unknown")
            changed: Optional[bool] = None
            if len(distinct_states) > 1:
                changed = True
            elif completeness == "complete":
                changed = False
            sequence_rows.append(
                {
                    "sequence_id": sequence_id,
                    "candidate_convoy_id": str(summary.get("candidate_convoy_id") or ""),
                    "mapping_id": _int_or(summary.get("mapping_id"), -1),
                    "source_video_id": source_video_id,
                    "video_key": str(summary.get("video_key") or ""),
                    "file": str(summary.get("file") or ""),
                    "csv_path": str(summary.get("csv_path") or ""),
                    "segment_start_seconds": int(segment_start_seconds),
                    "csv_frame_base": int(csv_frame_base),
                    "fps": fps,
                    "source_video_fps": source_video_fps,
                    "cyclist_count": members.height,
                    "video_path": video_path,
                    "video_status": video_status,
                    "frame_read_status": frame_status,
                    "context_status": context_status,
                    "traffic_light_context_status": tl_context_status,
                    "traffic_light_known_member_count": len(known_rows),
                    "traffic_light_unknown_member_count": len(current_member_rows) - len(known_rows),
                    "traffic_light_ambiguous_member_count": tl_statuses.count("ambiguous"),
                    "traffic_light_no_detection_member_count": tl_statuses.count("no_detection"),
                    "traffic_light_consensus_state": consensus,
                    "traffic_light_consensus_completeness": completeness,
                    "first_member_traffic_light_state": first_state,
                    "last_member_traffic_light_state": last_state,
                    "traffic_light_state_changed_during_sequence": changed,
                    "post_sequence_ego_anchor_frame": ego_anchor,
                    "post_sequence_ego_anchor_source_frame": _source_frame(
                        ego_anchor,
                        segment_start_seconds=int(segment_start_seconds),
                        csv_frame_base=int(csv_frame_base),
                        source_video_fps=source_video_fps,
                    ),
                    "post_sequence_ego_anchor_source_seconds": _source_seconds(
                        ego_anchor,
                        segment_start_seconds=int(segment_start_seconds),
                        csv_frame_base=int(csv_frame_base),
                        source_video_fps=source_video_fps,
                    ),
                    "post_sequence_ego_window_end_frame": ego_end,
                    "post_sequence_ego_status": ego_status,
                    "post_sequence_ego_manoeuvre": str(ego_summary.get("ego_manoeuvre") or "unknown"),
                    "post_sequence_ego_confidence": ego_confidence,
                    "post_sequence_ego_frame_pairs": _int_or(ego_summary.get("ego_motion_frame_pairs"), 0),
                    "post_sequence_ego_feature_count": _int_or(ego_summary.get("ego_motion_feature_count"), 0),
                    "post_sequence_ego_median_dx": _finite_float(ego_summary.get("ego_motion_median_dx"), 0.0),
                    "post_sequence_ego_median_magnitude": _finite_float(
                        ego_summary.get("ego_motion_median_magnitude"), 0.0
                    ),
                    "post_sequence_ego_notes": str(ego_summary.get("ego_motion_notes") or ""),
                    "traffic_light_model_path": str(getattr(detector, "model_path", "") or ""),
                    **snippet_result,
                    "context_notes": (
                        "automatic ego-vehicle-relevant context; not cyclist-facing signal ground truth"
                    ),
                }
            )

        sequence_frame = (
            pl.from_dicts(sequence_rows, schema=SEQUENCE_CONTEXT_SCHEMA, strict=False)
            if sequence_rows
            else empty_sequence_context()
        )
        member_frame = (
            pl.from_dicts(member_rows, schema=MEMBER_CONTEXT_SCHEMA, strict=False)
            if member_rows
            else empty_member_context()
        )
        return sequence_frame, member_frame
