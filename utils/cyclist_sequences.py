"""Build successive-cyclist sequences from confirmed crossing events.

The crossing detector reports the lifetime of each visible cyclist track.  Those
track intervals commonly overlap, so they cannot tell us when cyclists actually
passed one after another.  This module derives a passage anchor at the centre of
the configured road band and groups adjacent anchors by their time headway.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from statistics import median
from typing import Any, Iterable, Optional

import polars as pl


PERSON_CLASS = 0


@dataclass(frozen=True)
class SequenceConfig:
    """Settings for the successive-crossing stage."""

    min_cyclists: int = 2
    max_headway_seconds: float = 3.0
    same_direction_only: bool = True
    duplicate_tolerance_seconds: float = 0.5
    max_lateral_offset: Optional[float] = None

    # Compare cyclist behaviour immediately after the passage anchor. This
    # prevents a cyclist who stops, turns, or reverses in front of the ego car
    # from being grouped with another cyclist who simply continues through.
    post_motion_enabled: bool = True
    post_motion_window_seconds: float = 3.0
    post_motion_tail_window_seconds: float = 1.0
    post_motion_min_observation_seconds: float = 1.0
    post_motion_stationary_speed: float = 0.03
    post_motion_min_stationary_seconds: float = 1.25
    post_motion_min_forward_progress: float = 0.08
    post_motion_continue_progress: float = 0.15
    post_motion_reverse_threshold: float = 0.08
    post_motion_turn_lateral_threshold: float = 0.10
    post_motion_exit_margin: float = 0.08
    post_motion_min_confidence_for_split: float = 0.55
    post_motion_allow_unknown: bool = True

    def validate(self) -> None:
        if int(self.min_cyclists) < 2:
            raise ValueError("min_cyclists must be at least 2")
        if float(self.max_headway_seconds) < 0:
            raise ValueError("max_headway_seconds must be non-negative")
        if float(self.duplicate_tolerance_seconds) < 0:
            raise ValueError("duplicate_tolerance_seconds must be non-negative")
        if self.max_lateral_offset is not None and float(self.max_lateral_offset) < 0:
            raise ValueError("max_lateral_offset must be non-negative when provided")

        non_negative_fields = {
            "post_motion_window_seconds": self.post_motion_window_seconds,
            "post_motion_tail_window_seconds": self.post_motion_tail_window_seconds,
            "post_motion_min_observation_seconds": self.post_motion_min_observation_seconds,
            "post_motion_stationary_speed": self.post_motion_stationary_speed,
            "post_motion_min_stationary_seconds": self.post_motion_min_stationary_seconds,
            "post_motion_min_forward_progress": self.post_motion_min_forward_progress,
            "post_motion_continue_progress": self.post_motion_continue_progress,
            "post_motion_reverse_threshold": self.post_motion_reverse_threshold,
            "post_motion_turn_lateral_threshold": self.post_motion_turn_lateral_threshold,
            "post_motion_exit_margin": self.post_motion_exit_margin,
            "post_motion_min_confidence_for_split": self.post_motion_min_confidence_for_split,
        }
        for name, value in non_negative_fields.items():
            if float(value) < 0:
                raise ValueError(f"{name} must be non-negative")
        if float(self.post_motion_exit_margin) >= 0.5:
            raise ValueError("post_motion_exit_margin must be below 0.5")


SEQUENCE_SUMMARY_SCHEMA = {
    "sequence_id": pl.Utf8,
    "candidate_convoy_id": pl.Utf8,
    "mapping_id": pl.Int64,
    "source_video_id": pl.Utf8,
    "video_key": pl.Utf8,
    "file": pl.Utf8,
    "csv_path": pl.Utf8,
    "direction": pl.Utf8,
    "cyclist_count": pl.Int64,
    "first_crossing_frame": pl.Float64,
    "last_crossing_frame": pl.Float64,
    "sequence_span_frames": pl.Float64,
    "first_crossing_seconds": pl.Float64,
    "last_crossing_seconds": pl.Float64,
    "sequence_span_seconds": pl.Float64,
    "mean_headway_seconds": pl.Float64,
    "median_headway_seconds": pl.Float64,
    "max_headway_seconds": pl.Float64,
    "road_occupancy_start_frame": pl.Float64,
    "road_occupancy_end_frame": pl.Float64,
    "has_overlapping_road_occupancy": pl.Boolean,
    "contains_simultaneous_passes": pl.Boolean,
    "post_motion_states": pl.Utf8,
    "post_motion_consistent": pl.Boolean,
}


SEQUENCE_MEMBER_SCHEMA = {
    "sequence_id": pl.Utf8,
    "candidate_convoy_id": pl.Utf8,
    "sequence_position": pl.Int64,
    "sequence_size": pl.Int64,
    "event_id": pl.Utf8,
    "mapping_id": pl.Int64,
    "source_video_id": pl.Utf8,
    "video_key": pl.Utf8,
    "file": pl.Utf8,
    "csv_path": pl.Utf8,
    "cyclist_id": pl.Int64,
    "bicycle_id": pl.Int64,
    "direction": pl.Utf8,
    "start_frame": pl.Int64,
    "end_frame": pl.Int64,
    "crossing_frame": pl.Int64,
    "crossing_frame_exact": pl.Float64,
    "crossing_time_seconds": pl.Float64,
    "road_entry_frame": pl.Float64,
    "road_exit_frame": pl.Float64,
    "anchor_method": pl.Utf8,
    "passage_y": pl.Float64,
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
    "gap_from_previous_frames": pl.Float64,
    "gap_from_previous_seconds": pl.Float64,
    "overlaps_previous_on_road": pl.Boolean,
    "fps": pl.Float64,
    "time_of_day": pl.Utf8,
    "vehicle_type": pl.Utf8,
    "city": pl.Utf8,
    "state": pl.Utf8,
    "country": pl.Utf8,
    "iso3": pl.Utf8,
}


def empty_sequence_summary() -> pl.DataFrame:
    """Return a typed, empty sequence-summary table."""
    return pl.DataFrame(schema=SEQUENCE_SUMMARY_SCHEMA)


def empty_sequence_members() -> pl.DataFrame:
    """Return a typed, empty sequence-membership table."""
    return pl.DataFrame(schema=SEQUENCE_MEMBER_SCHEMA)


def _finite_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _int_or(value: Any, default: int) -> int:
    number = _finite_float(value)
    return int(number) if number is not None else int(default)


def _safe_token(value: Any) -> str:
    token = re.sub(r"[^A-Za-z0-9_-]+", "-", str(value or "unknown")).strip("-")
    return token or "unknown"


def _interpolated_crossings(
    frames: list[float],
    xs: list[float],
    threshold: float,
    direction: str,
) -> list[float]:
    """Return direction-consistent crossings of one vertical threshold."""
    out: list[float] = []
    left_to_right = direction == "left_to_right"
    right_to_left = direction == "right_to_left"

    for index in range(1, min(len(frames), len(xs))):
        frame_0, frame_1 = float(frames[index - 1]), float(frames[index])
        x_0, x_1 = float(xs[index - 1]), float(xs[index])
        if not all(math.isfinite(v) for v in (frame_0, frame_1, x_0, x_1)):
            continue
        if frame_1 < frame_0 or x_1 == x_0:
            continue

        is_crossing = (
            left_to_right and x_0 <= threshold <= x_1 and x_1 > x_0
        ) or (
            right_to_left and x_0 >= threshold >= x_1 and x_1 < x_0
        )
        if not is_crossing and not (left_to_right or right_to_left):
            is_crossing = min(x_0, x_1) <= threshold <= max(x_0, x_1)
        if not is_crossing:
            continue

        ratio = (float(threshold) - x_0) / (x_1 - x_0)
        out.append(frame_0 + ratio * (frame_1 - frame_0))

    return out


def _nearest_frame(frames: list[float], xs: list[float], threshold: float) -> Optional[float]:
    candidates = [
        (abs(float(x) - float(threshold)), float(frame))
        for frame, x in zip(frames, xs)
        if math.isfinite(float(frame)) and math.isfinite(float(x))
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda item: (item[0], item[1]))[1]


def _value_at_frame(frames: list[float], values: list[float], target_frame: float) -> Optional[float]:
    """Linearly interpolate a track value at a fractional frame."""
    valid = [
        (float(frame), float(value))
        for frame, value in zip(frames, values)
        if math.isfinite(float(frame)) and math.isfinite(float(value))
    ]
    if not valid:
        return None
    valid.sort(key=lambda item: item[0])

    for index in range(1, len(valid)):
        frame_0, value_0 = valid[index - 1]
        frame_1, value_1 = valid[index]
        if frame_0 <= float(target_frame) <= frame_1:
            if frame_1 == frame_0:
                return value_0
            ratio = (float(target_frame) - frame_0) / (frame_1 - frame_0)
            return value_0 + ratio * (value_1 - value_0)

    return min(valid, key=lambda item: abs(item[0] - float(target_frame)))[1]


def _median_smooth(values: list[float], radius: int = 2) -> list[float]:
    """Return a small median-smoothed copy without requiring NumPy."""
    if not values:
        return []
    out: list[float] = []
    for index in range(len(values)):
        start = max(0, index - int(radius))
        end = min(len(values), index + int(radius) + 1)
        out.append(float(median(values[start:end])))
    return out


def _unknown_post_motion(reason: str) -> dict[str, Any]:
    return {
        "post_motion_state": "unknown",
        "post_motion_reason": str(reason),
        "post_motion_confidence": 0.0,
        "post_observation_seconds": 0.0,
        "post_forward_progress": 0.0,
        "post_reverse_progress": 0.0,
        "post_lateral_displacement": 0.0,
        "post_tail_speed": 0.0,
        "post_stationary_seconds": 0.0,
        "post_reached_exit": False,
    }


def _trailing_stationary_seconds(
    frames: list[float],
    xs: list[float],
    ys: list[float],
    *,
    fps: float,
    stationary_speed: float,
) -> float:
    """Estimate how long the track has remained near its final position."""
    if len(frames) < 2 or fps <= 0:
        return 0.0

    final_x = float(xs[-1])
    final_y = float(ys[-1])
    final_frame = float(frames[-1])
    best = 0.0

    for index in range(len(frames) - 1):
        duration = (final_frame - float(frames[index])) / float(fps)
        if duration <= 0:
            continue
        # The fixed floor absorbs ordinary detector jitter, while the speed
        # term allows slightly more spatial variation over a longer stop.
        radius = max(0.015, float(stationary_speed) * duration)
        maximum_distance = max(
            math.hypot(float(xs[position]) - final_x, float(ys[position]) - final_y)
            for position in range(index, len(frames))
        )
        if maximum_distance <= radius:
            best = max(best, duration)

    return float(best)


def _classify_post_crossing_motion(
    *,
    frames: list[float],
    xs: list[float],
    ys: list[float],
    crossing_frame: float,
    direction: str,
    fps: float,
    config: SequenceConfig,
) -> dict[str, Any]:
    """Classify short-term cyclist behaviour after crossing the road centre."""
    if not config.post_motion_enabled:
        return _unknown_post_motion("disabled")
    if len(frames) < 2 or len(xs) < 2:
        return _unknown_post_motion("insufficient_track")
    if fps <= 0:
        return _unknown_post_motion("invalid_fps")

    start_x = _value_at_frame(frames, xs, crossing_frame)
    start_y = _value_at_frame(frames, ys, crossing_frame) if ys else None
    if start_x is None:
        return _unknown_post_motion("missing_crossing_position")
    if start_y is None:
        start_y = 0.0

    window_end = float(crossing_frame) + float(config.post_motion_window_seconds) * float(fps)
    points = [
        (float(frame), float(x), float(y) if ys else float(start_y))
        for frame, x, y in zip(frames, xs, ys if ys else [start_y] * len(frames))
        if float(frame) > float(crossing_frame) and float(frame) <= window_end
    ]
    points.insert(0, (float(crossing_frame), float(start_x), float(start_y)))
    if len(points) < 2:
        return _unknown_post_motion("no_post_crossing_track")

    sampled_frames = [item[0] for item in points]
    raw_xs = [item[1] for item in points]
    raw_ys = [item[2] for item in points]
    smooth_xs = _median_smooth(raw_xs)
    smooth_ys = _median_smooth(raw_ys)

    observation_seconds = max(
        0.0,
        (float(sampled_frames[-1]) - float(crossing_frame)) / float(fps),
    )
    if observation_seconds <= 0:
        return _unknown_post_motion("zero_post_crossing_duration")

    sign = -1.0 if str(direction) == "right_to_left" else 1.0
    forward_positions = [sign * (float(x) - float(start_x)) for x in smooth_xs]
    maximum_forward = max(0.0, max(forward_positions))
    ending_forward = float(forward_positions[-1])
    reverse_progress = max(0.0, maximum_forward - ending_forward)
    lateral_displacement = max(abs(float(y) - float(start_y)) for y in smooth_ys)

    if sign > 0:
        reached_exit = max(raw_xs) >= 1.0 - float(config.post_motion_exit_margin)
    else:
        reached_exit = min(raw_xs) <= float(config.post_motion_exit_margin)

    tail_start_frame = max(
        float(crossing_frame),
        float(sampled_frames[-1]) - float(config.post_motion_tail_window_seconds) * float(fps),
    )
    tail_start_x = _value_at_frame(sampled_frames, smooth_xs, tail_start_frame)
    tail_start_y = _value_at_frame(sampled_frames, smooth_ys, tail_start_frame)
    tail_duration = max(
        0.0,
        (float(sampled_frames[-1]) - tail_start_frame) / float(fps),
    )
    if tail_duration > 0 and tail_start_x is not None and tail_start_y is not None:
        tail_speed = math.hypot(
            float(smooth_xs[-1]) - float(tail_start_x),
            float(smooth_ys[-1]) - float(tail_start_y),
        ) / tail_duration
    else:
        tail_speed = 0.0

    stationary_seconds = _trailing_stationary_seconds(
        sampled_frames,
        smooth_xs,
        smooth_ys,
        fps=float(fps),
        stationary_speed=float(config.post_motion_stationary_speed),
    )

    state = "unknown"
    reason = "insufficient_motion_evidence"
    confidence = min(1.0, observation_seconds / max(float(config.post_motion_window_seconds), 1e-9))

    if reached_exit:
        state = "continues"
        reason = "reached_directional_image_exit"
        confidence = max(confidence, 0.90)
    elif reverse_progress >= float(config.post_motion_reverse_threshold):
        state = "reverses"
        reason = "substantial_reverse_progress_after_crossing"
        confidence = min(1.0, 0.60 + reverse_progress / max(float(config.post_motion_reverse_threshold), 1e-9) * 0.20)
    elif (
        stationary_seconds >= float(config.post_motion_min_stationary_seconds)
        and maximum_forward >= float(config.post_motion_min_forward_progress)
    ):
        state = "stopped"
        reason = "sustained_stationary_tail_after_crossing"
        confidence = min(1.0, 0.55 + stationary_seconds / max(float(config.post_motion_min_stationary_seconds), 1e-9) * 0.20)
    elif (
        lateral_displacement >= float(config.post_motion_turn_lateral_threshold)
        and maximum_forward >= float(config.post_motion_min_forward_progress)
        and lateral_displacement >= 0.60 * max(maximum_forward, 1e-9)
    ):
        state = "turns"
        reason = "large_lateral_deviation_after_crossing"
        confidence = min(1.0, 0.55 + lateral_displacement / max(float(config.post_motion_turn_lateral_threshold), 1e-9) * 0.20)
    elif (
        maximum_forward >= float(config.post_motion_continue_progress)
        and (
            tail_speed > float(config.post_motion_stationary_speed)
            or observation_seconds < float(config.post_motion_min_stationary_seconds)
        )
    ):
        state = "continues"
        reason = "sustained_forward_progress_after_crossing"
        confidence = min(1.0, 0.55 + maximum_forward / max(float(config.post_motion_continue_progress), 1e-9) * 0.15)
    elif observation_seconds < float(config.post_motion_min_observation_seconds):
        reason = "short_post_crossing_observation"

    return {
        "post_motion_state": state,
        "post_motion_reason": reason,
        "post_motion_confidence": float(max(0.0, min(1.0, confidence))),
        "post_observation_seconds": float(observation_seconds),
        "post_forward_progress": float(maximum_forward),
        "post_reverse_progress": float(reverse_progress),
        "post_lateral_displacement": float(lateral_displacement),
        "post_tail_speed": float(tail_speed),
        "post_stationary_seconds": float(stationary_seconds),
        "post_reached_exit": bool(reached_exit),
    }


def _post_motion_compatible(
    first: dict[str, Any],
    second: dict[str, Any],
    *,
    config: SequenceConfig,
) -> bool:
    """Return whether adjacent cyclists exhibit compatible later behaviour."""
    if not config.post_motion_enabled:
        return True

    first_state = str(first.get("post_motion_state") or "unknown")
    second_state = str(second.get("post_motion_state") or "unknown")
    first_confidence = _finite_float(first.get("post_motion_confidence"), 0.0) or 0.0
    second_confidence = _finite_float(second.get("post_motion_confidence"), 0.0) or 0.0
    minimum_confidence = float(config.post_motion_min_confidence_for_split)
    if first_confidence < minimum_confidence or second_confidence < minimum_confidence:
        return True
    if first_state == second_state:
        return True
    if config.post_motion_allow_unknown and "unknown" in {first_state, second_state}:
        return True
    return False


def _track_for_event(
    detections: pl.DataFrame,
    event: dict[str, Any],
    *,
    track_class: int = PERSON_CLASS,
) -> pl.DataFrame:
    cyclist_id = _int_or(event.get("cyclist_id"), -1)
    start_frame = _int_or(event.get("start_frame"), 0)
    end_frame = _int_or(event.get("end_frame"), start_frame)
    track = detections.filter(
        (pl.col("yolo-id") == int(track_class))
        & (pl.col("unique-id") == cyclist_id)
        & (pl.col("frame-count") >= start_frame)
        & (pl.col("frame-count") <= end_frame)
    )
    if track.height == 0:
        return track

    if "confidence" in track.columns:
        track = track.sort(
            ["frame-count", "confidence"],
            descending=[False, True],
        )
    else:
        track = track.sort("frame-count")
    return track.unique(subset=["frame-count"], keep="first", maintain_order=True)


def enrich_crossing_events(
    events: pl.DataFrame,
    detections: pl.DataFrame,
    *,
    boundary_left: float,
    boundary_right: float,
    track_class: int = PERSON_CLASS,
    sequence_config: Optional[SequenceConfig] = None,
) -> pl.DataFrame:
    """Add precise passage anchors to confirmed crossing events.

    The returned frame contains every input column plus stable event/anchor
    fields used by :func:`find_successive_sequences`.
    """
    if events.height == 0:
        return events.with_columns(
            [
                pl.lit(None, dtype=pl.Utf8).alias("event_id"),
                pl.lit(None, dtype=pl.Int64).alias("crossing_frame"),
                pl.lit(None, dtype=pl.Float64).alias("crossing_frame_exact"),
                pl.lit(None, dtype=pl.Float64).alias("crossing_time_seconds"),
                pl.lit(None, dtype=pl.Float64).alias("road_entry_frame"),
                pl.lit(None, dtype=pl.Float64).alias("road_exit_frame"),
                pl.lit(None, dtype=pl.Utf8).alias("anchor_method"),
                pl.lit(None, dtype=pl.Float64).alias("passage_y"),
                pl.lit(None, dtype=pl.Utf8).alias("post_motion_state"),
                pl.lit(None, dtype=pl.Utf8).alias("post_motion_reason"),
                pl.lit(None, dtype=pl.Float64).alias("post_motion_confidence"),
                pl.lit(None, dtype=pl.Float64).alias("post_observation_seconds"),
                pl.lit(None, dtype=pl.Float64).alias("post_forward_progress"),
                pl.lit(None, dtype=pl.Float64).alias("post_reverse_progress"),
                pl.lit(None, dtype=pl.Float64).alias("post_lateral_displacement"),
                pl.lit(None, dtype=pl.Float64).alias("post_tail_speed"),
                pl.lit(None, dtype=pl.Float64).alias("post_stationary_seconds"),
                pl.lit(None, dtype=pl.Boolean).alias("post_reached_exit"),
            ]
        )

    required_detection_columns = {"yolo-id", "unique-id", "frame-count", "x-center"}
    missing = required_detection_columns - set(detections.columns)
    if missing:
        raise ValueError(f"detections is missing required columns: {sorted(missing)}")

    centre = (float(boundary_left) + float(boundary_right)) / 2.0
    motion_config = sequence_config or SequenceConfig(post_motion_enabled=False)
    motion_config.validate()
    rows: list[dict[str, Any]] = []

    for event in events.iter_rows(named=True):
        track = _track_for_event(detections, event, track_class=track_class)
        frames: list[float] = []
        xs: list[float] = []
        ys: list[float] = []
        if track.height > 0:
            frames = [float(value) for value in track.get_column("frame-count").to_list()]
            xs = [float(value) for value in track.get_column("x-center").to_list()]
            if "y-center" in track.columns:
                ys = [float(value) for value in track.get_column("y-center").to_list()]

        direction = str(event.get("direction") or "")
        centre_crossings = _interpolated_crossings(frames, xs, centre, direction)
        if centre_crossings:
            crossing_exact = float(centre_crossings[0])
            anchor_method = "center_interpolated"
        else:
            nearest = _nearest_frame(frames, xs, centre)
            if nearest is not None:
                crossing_exact = float(nearest)
                anchor_method = "nearest_center"
            else:
                start = _int_or(event.get("start_frame"), 0)
                end = _int_or(event.get("end_frame"), start)
                crossing_exact = (float(start) + float(end)) / 2.0
                anchor_method = "track_midpoint_fallback"

        if direction == "right_to_left":
            entry_threshold, exit_threshold = float(boundary_right), float(boundary_left)
        else:
            entry_threshold, exit_threshold = float(boundary_left), float(boundary_right)

        entries = _interpolated_crossings(frames, xs, entry_threshold, direction)
        exits = _interpolated_crossings(frames, xs, exit_threshold, direction)
        road_entry = entries[0] if entries else crossing_exact
        valid_exits = [value for value in exits if value >= road_entry]
        road_exit = valid_exits[0] if valid_exits else (exits[-1] if exits else crossing_exact)
        if road_exit < road_entry:
            road_entry, road_exit = min(road_entry, crossing_exact), max(road_exit, crossing_exact)

        fps = _finite_float(event.get("fps"))
        if fps is None or fps <= 0:
            raise ValueError(f"event has invalid fps for video_key={event.get('video_key')!r}")

        mapping_id = _int_or(event.get("mapping_id"), -1)
        video_key = str(event.get("video_key") or event.get("video_id") or "")
        cyclist_id = _int_or(event.get("cyclist_id"), -1)
        start_frame = _int_or(event.get("start_frame"), 0)
        end_frame = _int_or(event.get("end_frame"), start_frame)
        event_id = f"{mapping_id}:{video_key}:{cyclist_id}:{start_frame}:{end_frame}"
        passage_y = _value_at_frame(frames, ys, crossing_exact)
        post_motion = _classify_post_crossing_motion(
            frames=frames,
            xs=xs,
            ys=ys,
            crossing_frame=float(crossing_exact),
            direction=direction,
            fps=float(fps),
            config=motion_config,
        )

        rows.append(
            {
                **event,
                "event_id": event_id,
                "crossing_frame": int(round(crossing_exact)),
                "crossing_frame_exact": float(crossing_exact),
                "crossing_time_seconds": float(crossing_exact / fps),
                "road_entry_frame": float(road_entry),
                "road_exit_frame": float(road_exit),
                "anchor_method": anchor_method,
                "passage_y": passage_y,
                **post_motion,
            }
        )

    return pl.from_dicts(rows, infer_schema_length=None)


def _split_track_on_gaps(track: pl.DataFrame, max_gap_frames: int) -> list[pl.DataFrame]:
    if track.height == 0:
        return []
    frames = [_int_or(value, 0) for value in track.get_column("frame-count").to_list()]
    segments: list[pl.DataFrame] = []
    start_index = 0
    previous = frames[0]
    for index, frame in enumerate(frames[1:], start=1):
        if int(frame) - int(previous) > int(max_gap_frames):
            segments.append(track.slice(start_index, index - start_index))
            start_index = index
        previous = frame
    segments.append(track.slice(start_index, len(frames) - start_index))
    return segments


def build_cyclist_passage_candidates(
    detections: pl.DataFrame,
    cyclist_map: pl.DataFrame,
    *,
    video_key: str,
    fps: float,
    boundary_left: float,
    boundary_right: float,
    event_metadata: Optional[dict[str, Any]] = None,
    min_track_frames: int = 6,
    max_track_gap_frames: int = 30,
    min_x_range: float = 0.05,
    track_class: int = PERSON_CLASS,
) -> pl.DataFrame:
    """Build recall-oriented convoy candidates before strict road validation.

    The mapping can contain confirmed person/bicycle associations or lightweight
    moving-bicycle proxies. A trajectory must reach the road centre line, but
    this stage deliberately does not require the full left-road-right state
    sequence or apply camera-motion rejection; those checks remain in
    ``Algorithm.cyclist_crossing`` downstream.
    """
    if cyclist_map.height == 0 or detections.height == 0:
        return pl.DataFrame()
    required_map_columns = {"cyclist_id", "bicycle_id"}
    missing_map = required_map_columns - set(cyclist_map.columns)
    if missing_map:
        raise ValueError(f"cyclist_map is missing required columns: {sorted(missing_map)}")
    if _finite_float(fps) is None or float(fps) <= 0:
        raise ValueError("fps must be positive")

    metadata = dict(event_metadata or {})
    track_rows = detections.filter(pl.col("yolo-id") == int(track_class))
    if track_rows.height == 0:
        return pl.DataFrame()
    if "confidence" in track_rows.columns:
        track_rows = track_rows.sort(
            ["unique-id", "frame-count", "confidence"],
            descending=[False, False, True],
        )
    else:
        track_rows = track_rows.sort(["unique-id", "frame-count"])
    track_rows = track_rows.unique(
        subset=["unique-id", "frame-count"],
        keep="first",
        maintain_order=True,
    )
    track_partitions: dict[int, pl.DataFrame] = {}
    for key, partition in track_rows.partition_by("unique-id", as_dict=True).items():
        raw_key = key[0] if isinstance(key, tuple) else key
        track_partitions[_int_or(raw_key, -1)] = partition

    rows: list[dict[str, Any]] = []
    for cyclist in cyclist_map.iter_rows(named=True):
        cyclist_id = _int_or(cyclist.get("cyclist_id"), -1)
        bicycle_id = _int_or(cyclist.get("bicycle_id"), -1)
        track_id = bicycle_id if int(track_class) != PERSON_CLASS else cyclist_id
        track = track_partitions.get(track_id)
        if track is None or track.height == 0:
            continue
        track = track.sort("frame-count")
        for segment in _split_track_on_gaps(track, max_gap_frames=max_track_gap_frames):
            if segment.height < int(min_track_frames):
                continue

            frames = [_int_or(value, 0) for value in segment.get_column("frame-count").to_list()]
            xs = [float(value) for value in segment.get_column("x-center").to_list()]
            if not frames or not xs:
                continue
            x_range = max(xs) - min(xs)
            if float(x_range) < float(min_x_range):
                continue

            edge_count = max(1, min(5, len(xs) // 3))
            start_x = sum(xs[:edge_count]) / edge_count
            end_x = sum(xs[-edge_count:]) / edge_count
            if end_x == start_x:
                continue
            direction = "left_to_right" if end_x > start_x else "right_to_left"

            heights = [float(value) for value in segment.get_column("height").to_list()]
            widths = [float(value) for value in segment.get_column("width").to_list()]
            ys = [float(value) for value in segment.get_column("y-center").to_list()]
            duration = max(1, max(frames) - min(frames) + 1)
            road_frames = sum(
                1 for x in xs if float(boundary_left) <= float(x) <= float(boundary_right)
            )
            y_gross_motion = sum(abs(ys[index] - ys[index - 1]) for index in range(1, len(ys)))

            rows.append(
                {
                    **metadata,
                    "video_id": str(video_key),
                    "video_key": str(video_key),
                    "cyclist_id": cyclist_id,
                    "bicycle_id": bicycle_id,
                    "start_frame": min(frames),
                    "end_frame": max(frames),
                    "direction": direction,
                    "x_range": float(x_range),
                    "x_speed": float(x_range / duration),
                    "road_frames": int(road_frames),
                    "median_height": float(median(heights)) if heights else 0.0,
                    "median_width": float(median(widths)) if widths else 0.0,
                    "y_gross_motion": float(y_gross_motion),
                    "fps": float(fps),
                    "association_score": _finite_float(cyclist.get("score"), 0.0) or 0.0,
                }
            )

    if not rows:
        return pl.DataFrame()

    enriched = enrich_crossing_events(
        pl.from_dicts(rows, infer_schema_length=None),
        detections,
        boundary_left=boundary_left,
        boundary_right=boundary_right,
        track_class=track_class,
    )
    # A centre-line interpolation is a weak passage gate. Full road crossing
    # and all false-positive filters are intentionally deferred to the next stage.
    return enriched.filter(pl.col("anchor_method") == "center_interpolated")


def _intervals_overlap(first: dict[str, Any], second: dict[str, Any]) -> bool:
    first_start = _finite_float(first.get("start_frame"), 0.0) or 0.0
    first_end = _finite_float(first.get("end_frame"), first_start) or first_start
    second_start = _finite_float(second.get("start_frame"), 0.0) or 0.0
    second_end = _finite_float(second.get("end_frame"), second_start) or second_start
    return max(first_start, second_start) <= min(first_end, second_end)


def _deduplicate_partition(
    rows: Iterable[dict[str, Any]],
    *,
    tolerance_seconds: float,
) -> list[dict[str, Any]]:
    """Suppress duplicate person/bicycle tracks without globally removing reused IDs."""
    kept: list[dict[str, Any]] = []
    fingerprints: set[tuple[Any, ...]] = set()

    for row in rows:
        fingerprint = (
            row.get("event_id"),
            _finite_float(row.get("crossing_frame_exact")),
            row.get("cyclist_id"),
            row.get("bicycle_id"),
        )
        if fingerprint in fingerprints:
            continue

        crossing_time = _finite_float(row.get("crossing_time_seconds"), 0.0) or 0.0
        cyclist_id = _int_or(row.get("cyclist_id"), -1)
        bicycle_id = _int_or(row.get("bicycle_id"), -1)
        duplicate = False
        for previous in kept:
            previous_time = _finite_float(previous.get("crossing_time_seconds"), 0.0) or 0.0
            close_in_time = abs(crossing_time - previous_time) <= float(tolerance_seconds)
            same_cyclist = cyclist_id >= 0 and cyclist_id == _int_or(previous.get("cyclist_id"), -2)
            same_bicycle = bicycle_id >= 0 and bicycle_id == _int_or(previous.get("bicycle_id"), -2)
            if (same_cyclist or same_bicycle) and (close_in_time or _intervals_overlap(row, previous)):
                duplicate = True
                break

        if not duplicate:
            kept.append(row)
            fingerprints.add(fingerprint)

    return kept


def _partition_key(row: dict[str, Any]) -> tuple[int, str, str]:
    return (
        _int_or(row.get("mapping_id"), -1),
        str(row.get("video_key") or row.get("video_id") or ""),
        str(row.get("candidate_convoy_id") or ""),
    )


def _split_maximal_runs(
    rows: list[dict[str, Any]],
    *,
    config: SequenceConfig,
) -> list[list[dict[str, Any]]]:
    if not rows:
        return []

    runs: list[list[dict[str, Any]]] = []
    current = [rows[0]]

    for row in rows[1:]:
        previous = current[-1]
        current_time = _finite_float(row.get("crossing_time_seconds"), 0.0) or 0.0
        previous_time = _finite_float(previous.get("crossing_time_seconds"), 0.0) or 0.0
        headway = current_time - previous_time
        same_direction = str(row.get("direction") or "") == str(previous.get("direction") or "")
        direction_ok = not config.same_direction_only or same_direction
        gap_ok = -1e-9 <= headway <= float(config.max_headway_seconds) + 1e-9
        lateral_ok = True
        if config.max_lateral_offset is not None:
            current_y = _finite_float(row.get("passage_y"))
            previous_y = _finite_float(previous.get("passage_y"))
            lateral_ok = (
                current_y is not None
                and previous_y is not None
                and abs(current_y - previous_y) <= float(config.max_lateral_offset)
            )

        motion_ok = _post_motion_compatible(previous, row, config=config)

        if direction_ok and gap_ok and lateral_ok and motion_ok:
            current.append(row)
        else:
            runs.append(current)
            current = [row]

    runs.append(current)
    return runs


def _direction_for_run(run: list[dict[str, Any]]) -> str:
    directions = {str(row.get("direction") or "") for row in run}
    return directions.pop() if len(directions) == 1 else "mixed"


def _build_outputs(
    qualifying_runs: list[tuple[tuple[int, str, str], int, list[dict[str, Any]]]],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    summaries: list[dict[str, Any]] = []
    members: list[dict[str, Any]] = []

    for partition, sequence_number, run in qualifying_runs:
        mapping_id, video_key, candidate_convoy_id = partition
        direction = _direction_for_run(run)
        candidate_token = (
            f"__candidate-{_safe_token(candidate_convoy_id)}"
            if candidate_convoy_id
            else ""
        )
        sequence_id = (
            f"m{mapping_id}__{_safe_token(video_key)}__{_safe_token(direction)}"
            f"{candidate_token}__sequence_{sequence_number:03d}"
        )
        crossing_frames = [float(row["crossing_frame_exact"]) for row in run]
        crossing_times = [float(row["crossing_time_seconds"]) for row in run]
        headway_frames = [
            crossing_frames[index] - crossing_frames[index - 1]
            for index in range(1, len(run))
        ]
        headway_seconds = [
            crossing_times[index] - crossing_times[index - 1]
            for index in range(1, len(run))
        ]
        overlaps = [
            float(run[index]["road_entry_frame"]) <= float(run[index - 1]["road_exit_frame"])
            for index in range(1, len(run))
        ]
        road_entries = [float(row["road_entry_frame"]) for row in run]
        road_exits = [float(row["road_exit_frame"]) for row in run]
        first = run[0]

        summaries.append(
            {
                "sequence_id": sequence_id,
                "candidate_convoy_id": candidate_convoy_id,
                "mapping_id": mapping_id,
                "source_video_id": str(first.get("source_video_id") or ""),
                "video_key": video_key,
                "file": str(first.get("file") or ""),
                "csv_path": str(first.get("csv_path") or ""),
                "direction": direction,
                "cyclist_count": len(run),
                "first_crossing_frame": crossing_frames[0],
                "last_crossing_frame": crossing_frames[-1],
                "sequence_span_frames": crossing_frames[-1] - crossing_frames[0],
                "first_crossing_seconds": crossing_times[0],
                "last_crossing_seconds": crossing_times[-1],
                "sequence_span_seconds": crossing_times[-1] - crossing_times[0],
                "mean_headway_seconds": sum(headway_seconds) / len(headway_seconds),
                "median_headway_seconds": median(headway_seconds),
                "max_headway_seconds": max(headway_seconds),
                "road_occupancy_start_frame": min(road_entries),
                "road_occupancy_end_frame": max(road_exits),
                "has_overlapping_road_occupancy": any(overlaps),
                "contains_simultaneous_passes": any(gap <= 1.0 for gap in headway_frames),
                "post_motion_states": ",".join(
                    str(row.get("post_motion_state") or "unknown") for row in run
                ),
                "post_motion_consistent": len(
                    {str(row.get("post_motion_state") or "unknown") for row in run}
                ) <= 1,
            }
        )

        for index, row in enumerate(run):
            gap_frames = None if index == 0 else headway_frames[index - 1]
            gap_seconds = None if index == 0 else headway_seconds[index - 1]
            overlaps_previous = False if index == 0 else overlaps[index - 1]
            members.append(
                {
                    "sequence_id": sequence_id,
                    "candidate_convoy_id": candidate_convoy_id,
                    "sequence_position": index + 1,
                    "sequence_size": len(run),
                    "event_id": str(row.get("event_id") or ""),
                    "mapping_id": mapping_id,
                    "source_video_id": str(row.get("source_video_id") or ""),
                    "video_key": video_key,
                    "file": str(row.get("file") or ""),
                    "csv_path": str(row.get("csv_path") or ""),
                    "cyclist_id": _int_or(row.get("cyclist_id"), -1),
                    "bicycle_id": _int_or(row.get("bicycle_id"), -1),
                    "direction": str(row.get("direction") or ""),
                    "start_frame": _int_or(row.get("start_frame"), 0),
                    "end_frame": _int_or(row.get("end_frame"), 0),
                    "crossing_frame": _int_or(row.get("crossing_frame"), 0),
                    "crossing_frame_exact": float(row["crossing_frame_exact"]),
                    "crossing_time_seconds": float(row["crossing_time_seconds"]),
                    "road_entry_frame": float(row["road_entry_frame"]),
                    "road_exit_frame": float(row["road_exit_frame"]),
                    "anchor_method": str(row.get("anchor_method") or ""),
                    "passage_y": _finite_float(row.get("passage_y")),
                    "post_motion_state": str(row.get("post_motion_state") or "unknown"),
                    "post_motion_reason": str(row.get("post_motion_reason") or ""),
                    "post_motion_confidence": _finite_float(row.get("post_motion_confidence"), 0.0),
                    "post_observation_seconds": _finite_float(row.get("post_observation_seconds"), 0.0),
                    "post_forward_progress": _finite_float(row.get("post_forward_progress"), 0.0),
                    "post_reverse_progress": _finite_float(row.get("post_reverse_progress"), 0.0),
                    "post_lateral_displacement": _finite_float(row.get("post_lateral_displacement"), 0.0),
                    "post_tail_speed": _finite_float(row.get("post_tail_speed"), 0.0),
                    "post_stationary_seconds": _finite_float(row.get("post_stationary_seconds"), 0.0),
                    "post_reached_exit": bool(row.get("post_reached_exit", False)),
                    "gap_from_previous_frames": gap_frames,
                    "gap_from_previous_seconds": gap_seconds,
                    "overlaps_previous_on_road": overlaps_previous,
                    "fps": float(row["fps"]),
                    "time_of_day": str(row.get("time_of_day") or ""),
                    "vehicle_type": str(row.get("vehicle_type") or ""),
                    "city": str(row.get("city") or ""),
                    "state": str(row.get("state") or ""),
                    "country": str(row.get("country") or ""),
                    "iso3": str(row.get("iso3") or ""),
                }
            )

    summary = (
        pl.from_dicts(summaries, schema=SEQUENCE_SUMMARY_SCHEMA, strict=False)
        if summaries
        else empty_sequence_summary()
    )
    member_frame = (
        pl.from_dicts(members, schema=SEQUENCE_MEMBER_SCHEMA, strict=False)
        if members
        else empty_sequence_members()
    )
    return summary, member_frame


def find_successive_sequences(
    events: pl.DataFrame,
    *,
    config: SequenceConfig = SequenceConfig(),
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return sequence summaries and one membership row per qualifying cyclist.

    Sequences are maximal, adjacent runs within one ``(mapping_id, video_key)``.
    The maximum headway applies between neighbours, so chaining is transitive.
    When ``same_direction_only`` is enabled, an intervening cyclist travelling
    in the other direction breaks the run.
    """
    config.validate()
    if events.height == 0:
        return empty_sequence_summary(), empty_sequence_members()

    required = {
        "video_key",
        "cyclist_id",
        "bicycle_id",
        "direction",
        "start_frame",
        "end_frame",
        "crossing_frame_exact",
        "crossing_time_seconds",
        "road_entry_frame",
        "road_exit_frame",
        "fps",
    }
    if config.post_motion_enabled:
        required.add("post_motion_state")
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"events is missing required columns: {sorted(missing)}")

    partitions: dict[tuple[int, str, str], list[dict[str, Any]]] = {}
    for row in events.iter_rows(named=True):
        fps = _finite_float(row.get("fps"))
        if fps is None or fps <= 0:
            raise ValueError(f"event has invalid fps for video_key={row.get('video_key')!r}")
        partitions.setdefault(_partition_key(row), []).append(row)

    qualifying: list[tuple[tuple[int, str, str], int, list[dict[str, Any]]]] = []
    for partition in sorted(partitions, key=lambda item: (item[0], item[1], item[2])):
        ordered = sorted(
            partitions[partition],
            key=lambda row: (
                _finite_float(row.get("crossing_time_seconds"), 0.0),
                _int_or(row.get("cyclist_id"), -1),
                str(row.get("event_id") or ""),
            ),
        )
        deduplicated = _deduplicate_partition(
            ordered,
            tolerance_seconds=float(config.duplicate_tolerance_seconds),
        )
        sequence_number = 0
        for run in _split_maximal_runs(deduplicated, config=config):
            distinct_cyclists = {_int_or(row.get("cyclist_id"), -1) for row in run}
            if len(distinct_cyclists) < int(config.min_cyclists):
                continue
            sequence_number += 1
            qualifying.append((partition, sequence_number, run))

    return _build_outputs(qualifying)
