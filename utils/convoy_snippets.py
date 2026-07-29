"""Atomic video snippets for confirmed cyclist convoys."""

from __future__ import annotations

import hashlib
import math
import os
import re
import tempfile
from collections import defaultdict
from typing import Any

import cv2
import polars as pl

from utils.source_video import video_is_usable


SAFE_TOKEN_PATTERN = re.compile(r"[^A-Za-z0-9_-]+")


def empty_snippet_result(status: str = "not_requested") -> dict[str, Any]:
    """Return stable snippet fields for the convoy context output."""
    return {
        "snippet_status": str(status),
        "snippet_path": "",
        "snippet_event_start_source_frame": -1,
        "snippet_event_end_source_frame": -1,
        "snippet_start_source_frame": -1,
        "snippet_end_source_frame": -1,
        "snippet_event_start_source_seconds": -1.0,
        "snippet_event_end_source_seconds": -1.0,
        "snippet_start_source_seconds": -1.0,
        "snippet_end_source_seconds": -1.0,
        "snippet_duration_seconds": 0.0,
        "snippet_notes": "",
    }


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _video_metadata(video_path: str) -> tuple[float, int]:
    capture = cv2.VideoCapture(video_path)
    try:
        if not capture.isOpened():
            raise ValueError("source video could not be opened")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(round(float(capture.get(cv2.CAP_PROP_FRAME_COUNT))))
    finally:
        capture.release()
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("source video has invalid FPS")
    if frame_count <= 0:
        raise ValueError("source video has no readable frames")
    return fps, frame_count


def _clip_covers_duration(video_path: str, expected_seconds: float) -> bool:
    """Reject valid-looking clips that are truncated before the expected end."""
    try:
        fps, frame_count = _video_metadata(video_path)
    except Exception:
        return False
    actual_seconds = float(frame_count) / float(fps)
    tolerance = max(0.10, 2.0 / float(fps))
    return actual_seconds + tolerance >= float(expected_seconds)


def _safe_output_name(
    source_video_id: str,
    sequence_id: str,
    start_frame: int,
    end_frame: int,
    *,
    annotated: bool = False,
) -> str:
    source_token = SAFE_TOKEN_PATTERN.sub("_", str(source_video_id)).strip("_")
    source_token = source_token[:48] or "source"
    sequence_digest = hashlib.sha256(str(sequence_id).encode("utf-8")).hexdigest()[:12]
    annotation_token = "__annotated_car_approach_v13" if annotated else ""
    return (
        f"{source_token}__{sequence_digest}__"
        f"frames_{int(start_frame)}-{int(end_frame)}{annotation_token}.mp4"
    )


def _finite_int(value: Any) -> int | None:
    number = _finite_float(value)
    if number is None:
        return None
    return int(round(number))


def _normalised_box(row: dict[str, Any]) -> tuple[float, float, float, float] | None:
    values = [
        _finite_float(row.get("x-center")),
        _finite_float(row.get("y-center")),
        _finite_float(row.get("width")),
        _finite_float(row.get("height")),
    ]
    if any(value is None for value in values):
        return None
    centre_x, centre_y, width, height = [float(value) for value in values]
    if width <= 0 or height <= 0:
        return None
    return (
        centre_x - width / 2.0,
        centre_y - height / 2.0,
        centre_x + width / 2.0,
        centre_y + height / 2.0,
    )


def _box_to_pixels(
    bbox: tuple[float, float, float, float] | dict[str, Any],
    *,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int] | None:
    if isinstance(bbox, dict):
        values = [
            _finite_float(bbox.get("x1")),
            _finite_float(bbox.get("y1")),
            _finite_float(bbox.get("x2")),
            _finite_float(bbox.get("y2")),
        ]
        if any(value is None for value in values):
            return None
        x1, y1, x2, y2 = [float(value) for value in values]
    else:
        x1, y1, x2, y2 = [float(value) for value in bbox]

    # Detector CSV cyclist coordinates are normally normalised, while traffic
    # light coordinates are pixel values. Supporting both keeps the renderer
    # robust to either convention.
    if max(abs(x1), abs(x2)) <= 2.0 and max(abs(y1), abs(y2)) <= 2.0:
        x1 *= float(frame_width)
        x2 *= float(frame_width)
        y1 *= float(frame_height)
        y2 *= float(frame_height)

    left = max(0, min(frame_width - 1, int(round(min(x1, x2)))))
    right = max(0, min(frame_width - 1, int(round(max(x1, x2)))))
    top = max(0, min(frame_height - 1, int(round(min(y1, y2)))))
    bottom = max(0, min(frame_height - 1, int(round(max(y1, y2)))))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def _read_track_rows(csv_path: str) -> pl.DataFrame:
    required = {
        "yolo-id",
        "unique-id",
        "frame-count",
        "x-center",
        "y-center",
        "width",
        "height",
    }
    if not csv_path or not os.path.isfile(csv_path):
        return pl.DataFrame()
    try:
        frame = pl.read_csv(csv_path, infer_schema_length=10_000)
    except Exception:
        try:
            frame = pl.read_csv(csv_path, infer_schema=False)
        except Exception:
            return pl.DataFrame()
    if not required.issubset(frame.columns):
        return pl.DataFrame()

    expressions = [
        pl.col("yolo-id").cast(pl.Int64, strict=False),
        pl.col("unique-id").cast(pl.Int64, strict=False),
        pl.col("frame-count").cast(pl.Int64, strict=False),
        pl.col("x-center").cast(pl.Float64, strict=False),
        pl.col("y-center").cast(pl.Float64, strict=False),
        pl.col("width").cast(pl.Float64, strict=False),
        pl.col("height").cast(pl.Float64, strict=False),
    ]
    if "confidence" in frame.columns:
        expressions.append(pl.col("confidence").cast(pl.Float64, strict=False))
    try:
        return frame.with_columns(expressions).filter(
            pl.col("yolo-id").is_not_null()
            & pl.col("unique-id").is_not_null()
            & pl.col("frame-count").is_not_null()
            & pl.col("x-center").is_finite()
            & pl.col("y-center").is_finite()
            & pl.col("width").is_finite()
            & pl.col("height").is_finite()
        )
    except Exception:
        return pl.DataFrame()


def _cyclist_annotation_index(
    members: list[dict[str, Any]],
    *,
    segment_source_frame: int,
    csv_frame_base: int,
    start_source_frame: int,
    end_source_frame: int,
) -> dict[int, list[dict[str, Any]]]:
    if not members:
        return {}

    by_csv: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for member in members:
        csv_path = str(member.get("csv_path") or "")
        if csv_path:
            by_csv[csv_path].append(member)

    annotations: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for csv_path, csv_members in by_csv.items():
        detections = _read_track_rows(csv_path)
        if detections.height == 0:
            continue

        for member in csv_members:
            cyclist_id = _finite_int(member.get("cyclist_id"))
            bicycle_id = _finite_int(member.get("bicycle_id"))
            if cyclist_id is None:
                continue
            position = _finite_int(member.get("sequence_position")) or 0
            label = f"Cyclist {position}"
            conditions = (
                (pl.col("yolo-id") == 0)
                & (pl.col("unique-id") == int(cyclist_id))
            )
            if bicycle_id is not None and bicycle_id >= 0:
                conditions = conditions | (
                    (pl.col("yolo-id") == 1)
                    & (pl.col("unique-id") == int(bicycle_id))
                )
            track = detections.filter(conditions)
            if track.height == 0:
                continue

            confidence_column = "confidence" if "confidence" in track.columns else None
            if confidence_column:
                track = (
                    track.sort(
                        ["frame-count", "confidence"],
                        descending=[False, True],
                    )
                    .unique(subset=["yolo-id", "unique-id", "frame-count"], keep="first")
                )

            grouped: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)
            for row in track.iter_rows(named=True):
                csv_frame = _finite_int(row.get("frame-count"))
                bbox = _normalised_box(row)
                if csv_frame is None or bbox is None:
                    continue
                source_frame = int(segment_source_frame) + (
                    int(csv_frame) - int(csv_frame_base)
                )
                if start_source_frame <= source_frame <= end_source_frame:
                    grouped[source_frame].append(bbox)

            for source_frame, boxes in grouped.items():
                x1 = min(box[0] for box in boxes)
                y1 = min(box[1] for box in boxes)
                x2 = max(box[2] for box in boxes)
                y2 = max(box[3] for box in boxes)
                annotations[source_frame].append(
                    {
                        "bbox": (x1, y1, x2, y2),
                        "label": label,
                        "kind": "cyclist",
                    }
                )

    return dict(annotations)


def _traffic_light_annotation_index(
    observations: list[dict[str, Any]],
    *,
    segment_source_frame: int,
    csv_frame_base: int,
    source_fps: float,
    start_source_frame: int,
    end_source_frame: int,
) -> dict[int, list[dict[str, Any]]]:
    if not observations:
        return {}

    # Defence in depth: even if a caller accidentally supplies observations
    # from multiple signal heads, keep one coherent physical track. Prefer the
    # track with the strongest temporal support, then use recent evidence only
    # as a tie breaker. Future car motion does not steer signal selection.
    spatial_tracks: list[list[dict[str, Any]]] = []
    track_last_box: list[dict[str, Any]] = []
    for observation in sorted(
        observations,
        key=lambda item: _finite_int(item.get("frame")) or -1,
    ):
        if not bool(observation.get("_selection_renderable", True)):
            continue
        bbox = observation.get("bbox")
        if not isinstance(bbox, dict):
            continue
        keys = ("x1", "y1", "x2", "y2")
        if any(_finite_float(bbox.get(key)) is None for key in keys):
            continue
        cx = (float(bbox["x1"]) + float(bbox["x2"])) / 2.0
        cy = (float(bbox["y1"]) + float(bbox["y2"])) / 2.0
        scale = max(
            abs(float(bbox["x2"]) - float(bbox["x1"])),
            abs(float(bbox["y2"]) - float(bbox["y1"])),
        )

        best_track = None
        best_distance = float("inf")
        for index, previous_box in enumerate(track_last_box):
            previous_cx = (
                float(previous_box["x1"]) + float(previous_box["x2"])
            ) / 2.0
            previous_cy = (
                float(previous_box["y1"]) + float(previous_box["y2"])
            ) / 2.0
            previous_scale = max(
                abs(float(previous_box["x2"]) - float(previous_box["x1"])),
                abs(float(previous_box["y2"]) - float(previous_box["y1"])),
            )
            distance = math.hypot(cx - previous_cx, cy - previous_cy)
            allowed = max(60.0, 6.0 * max(scale, previous_scale))
            if distance <= allowed and distance < best_distance:
                best_track = index
                best_distance = distance

        if best_track is None:
            spatial_tracks.append([observation])
            track_last_box.append(dict(bbox))
        else:
            spatial_tracks[best_track].append(observation)
            track_last_box[best_track] = dict(bbox)

    if not spatial_tracks:
        return {}

    observations = max(
        spatial_tracks,
        key=lambda track: (
            len({_finite_int(item.get("frame")) for item in track}),
            len(track),
            max((_finite_int(item.get("frame")) or -1) for item in track),
        ),
    )

    best_by_frame: dict[int, dict[str, Any]] = {}
    for observation in observations:
        csv_frame = _finite_int(observation.get("frame"))
        bbox = observation.get("bbox")
        if csv_frame is None or not isinstance(bbox, dict):
            continue
        source_frame = int(segment_source_frame) + (
            int(csv_frame) - int(csv_frame_base)
        )
        if not start_source_frame <= source_frame <= end_source_frame:
            continue
        confidence = _finite_float(observation.get("confidence")) or 0.0
        previous = best_by_frame.get(source_frame)
        if previous is None or confidence > float(previous.get("confidence", 0.0)):
            best_by_frame[source_frame] = {
                "bbox": bbox,
                "confidence": confidence,
                "raw_class": str(
                    observation.get("_selection_raw_class")
                    or observation.get("raw_class")
                    or "traffic light"
                ),
                "state": str(
                    observation.get("_selection_state")
                    or observation.get("state")
                    or "unknown"
                ),
                "selection_ambiguous": bool(
                    observation.get("_selection_ambiguous", False)
                ),
                "selection_reason": str(
                    observation.get("_selection_reason") or ""
                ),
                "selection_renderable": bool(
                    observation.get("_selection_renderable", True)
                ),
            }

    if not best_by_frame:
        return {}

    known_frames = sorted(best_by_frame)
    hold_frames = max(1, int(round(float(source_fps) * 0.20)))
    max_interpolation_gap = max(1, int(round(float(source_fps) * 0.75)))
    expanded: dict[int, list[dict[str, Any]]] = defaultdict(list)

    def add(frame_number: int, bbox: dict[str, Any], item: dict[str, Any]) -> None:
        if not start_source_frame <= frame_number <= end_source_frame:
            return
        if not bool(item.get("selection_renderable", True)):
            return
        label_state = str(item.get("state") or "unknown")
        raw_class = str(item.get("raw_class") or "traffic light")
        if label_state == "unknown" and not bool(
            item.get("selection_ambiguous", False)
        ):
            return
        selection_reason = str(item.get("selection_reason") or "")
        is_unclassified_proposal = (
            raw_class == "traffic_light_unclassified"
            or "unclassified_proposal_candidate" in selection_reason
        )
        if is_unclassified_proposal:
            label = "Unclassified ego traffic light candidate"
        elif bool(item.get("selection_ambiguous", False)):
            label = f"Ambiguous car traffic light candidate: {label_state} ({raw_class})"
        else:
            label = f"Relevant car traffic light: {label_state} ({raw_class})"
        expanded[frame_number] = [
            {
                "bbox": bbox,
                "label": label,
                "kind": "traffic_light",
            }
        ]

    for frame_number in known_frames:
        item = best_by_frame[frame_number]
        for held_frame in range(frame_number - hold_frames, frame_number + hold_frames + 1):
            add(held_frame, item["bbox"], item)

    for left_frame, right_frame in zip(known_frames, known_frames[1:]):
        gap = right_frame - left_frame
        if gap <= 1 or gap > max_interpolation_gap:
            continue
        left = best_by_frame[left_frame]
        right = best_by_frame[right_frame]
        left_box = left.get("bbox", {})
        right_box = right.get("bbox", {})
        keys = ("x1", "y1", "x2", "y2")
        if any(_finite_float(left_box.get(key)) is None for key in keys):
            continue
        if any(_finite_float(right_box.get(key)) is None for key in keys):
            continue

        # Never interpolate between spatially different traffic lights. A
        # single physical light may move gradually due to ego motion, but a
        # jump of many box widths indicates a different signal head.
        left_cx = (float(left_box["x1"]) + float(left_box["x2"])) / 2.0
        left_cy = (float(left_box["y1"]) + float(left_box["y2"])) / 2.0
        right_cx = (float(right_box["x1"]) + float(right_box["x2"])) / 2.0
        right_cy = (float(right_box["y1"]) + float(right_box["y2"])) / 2.0
        centre_distance = math.hypot(right_cx - left_cx, right_cy - left_cy)
        left_scale = max(
            abs(float(left_box["x2"]) - float(left_box["x1"])),
            abs(float(left_box["y2"]) - float(left_box["y1"])),
        )
        right_scale = max(
            abs(float(right_box["x2"]) - float(right_box["x1"])),
            abs(float(right_box["y2"]) - float(right_box["y1"])),
        )
        maximum_same_light_jump = max(40.0, 4.0 * max(left_scale, right_scale))
        if centre_distance > maximum_same_light_jump:
            continue

        for frame_number in range(left_frame + 1, right_frame):
            ratio = (frame_number - left_frame) / float(gap)
            interpolated = {
                key: (1.0 - ratio) * float(left_box[key]) + ratio * float(right_box[key])
                for key in keys
            }
            add(frame_number, interpolated, left)

    return dict(expanded)


def _draw_annotation(
    frame_bgr: Any,
    annotation: dict[str, Any],
) -> None:
    frame_height, frame_width = frame_bgr.shape[:2]
    pixels = _box_to_pixels(
        annotation.get("bbox", {}),
        frame_width=frame_width,
        frame_height=frame_height,
    )
    if pixels is None:
        return
    x1, y1, x2, y2 = pixels
    kind = str(annotation.get("kind") or "")
    colour = (0, 255, 0) if kind == "cyclist" else (0, 0, 255)
    thickness = max(2, int(round(min(frame_width, frame_height) / 360.0)))
    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), colour, thickness)

    label = str(annotation.get("label") or "").strip()
    if not label:
        return
    font_scale = max(0.45, min(0.85, frame_width / 1500.0))
    text_thickness = max(1, thickness - 1)
    (text_width, text_height), baseline = cv2.getTextSize(
        label,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        text_thickness,
    )
    text_x = x1
    text_y = max(text_height + baseline + 4, y1 - 6)
    cv2.rectangle(
        frame_bgr,
        (text_x, text_y - text_height - baseline - 4),
        (min(frame_width - 1, text_x + text_width + 6), text_y + baseline),
        colour,
        -1,
    )
    cv2.putText(
        frame_bgr,
        label,
        (text_x + 3, text_y - 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        text_thickness,
        cv2.LINE_AA,
    )


def _render_clip(
    video_path: str,
    output_path: str,
    *,
    start_seconds: float,
    end_seconds: float,
    temporary_audio_path: str,
    start_source_frame: int,
    source_fps: float,
    cyclist_annotations: dict[int, list[dict[str, Any]]] | None = None,
    traffic_light_annotations: dict[int, list[dict[str, Any]]] | None = None,
) -> float:
    """Render one H.264 clip while preserving audio and drawing annotations."""
    from moviepy.video.io.VideoFileClip import VideoFileClip

    source_clip = VideoFileClip(video_path)
    snippet_clip = None
    rendered_clip = None
    cyclist_annotations = cyclist_annotations or {}
    traffic_light_annotations = traffic_light_annotations or {}
    try:
        source_duration = _finite_float(source_clip.duration)
        bounded_end = min(float(end_seconds), source_duration) if source_duration else end_seconds
        if bounded_end <= float(start_seconds):
            raise ValueError("snippet window is outside the source video duration")
        if hasattr(source_clip, "subclip"):
            snippet_clip = source_clip.subclip(
                float(start_seconds),
                float(bounded_end),
            )
        else:
            snippet_clip = source_clip.subclipped(
                float(start_seconds),
                float(bounded_end),
            )

        def annotate(get_frame, time_seconds):
            frame_rgb = get_frame(time_seconds)
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            source_frame = int(start_source_frame) + int(
                round(float(time_seconds) * float(source_fps))
            )
            for annotation in traffic_light_annotations.get(source_frame, []):
                _draw_annotation(frame_bgr, annotation)
            for annotation in cyclist_annotations.get(source_frame, []):
                _draw_annotation(frame_bgr, annotation)
            return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if cyclist_annotations or traffic_light_annotations:
            if hasattr(snippet_clip, "fl"):
                rendered_clip = snippet_clip.fl(annotate, apply_to=[])
            else:
                rendered_clip = snippet_clip.transform(annotate, apply_to=[])
        else:
            rendered_clip = snippet_clip

        has_audio = rendered_clip.audio is not None
        write_kwargs = {
            "codec": "libx264",
            "audio": has_audio,
            "audio_codec": "aac" if has_audio else None,
            "temp_audiofile": temporary_audio_path if has_audio else None,
            "remove_temp": True,
            "logger": None,
        }
        try:
            rendered_clip.write_videofile(
                output_path,
                verbose=False,
                **write_kwargs,
            )
        except TypeError as exc:
            if "unexpected keyword argument 'verbose'" not in str(exc):
                raise
            rendered_clip.write_videofile(output_path, **write_kwargs)
        return float(bounded_end)
    finally:
        if rendered_clip is not None and rendered_clip is not snippet_clip:
            rendered_clip.close()
        if snippet_clip is not None:
            snippet_clip.close()
        source_clip.close()


def export_convoy_snippet(
    *,
    video_path: str,
    output_dir: str,
    sequence_id: str,
    source_video_id: str,
    segment_start_seconds: int,
    csv_frame_base: int,
    first_event_frame: float,
    last_event_frame: float,
    before_seconds: float = 5.0,
    after_seconds: float = 5.0,
    cyclist_members: list[dict[str, Any]] | None = None,
    traffic_light_observations: list[dict[str, Any]] | None = None,
    draw_annotations: bool = True,
) -> dict[str, Any]:
    """Export one confirmed-convoy clip and return auditable metadata.

    Event frames are detector CSV frame positions. They are mapped to source
    frames with the same convention as the traffic-light/ego context stage.
    The first event is the earliest cyclist road-entry frame and the last event
    is the latest cyclist road-exit frame.
    """
    result = empty_snippet_result("failed")
    try:
        if not video_path or not os.path.isfile(video_path):
            result.update(
                snippet_status="video_unavailable",
                snippet_notes="source video is unavailable",
            )
            return result

        first_frame = _finite_float(first_event_frame)
        last_frame = _finite_float(last_event_frame)
        before = _finite_float(before_seconds)
        after = _finite_float(after_seconds)
        if (
            first_frame is None
            or last_frame is None
            or before is None
            or after is None
            or before < 0
            or after < 0
            or last_frame < first_frame
        ):
            result.update(
                snippet_status="invalid_window",
                snippet_notes="event frames and padding must define a finite window",
            )
            return result

        source_fps, source_frame_count = _video_metadata(video_path)
        segment_source_frame = int(round(float(segment_start_seconds) * source_fps))
        event_start_source_frame = segment_source_frame + int(
            round(first_frame - float(csv_frame_base))
        )
        event_end_source_frame = segment_source_frame + int(
            round(last_frame - float(csv_frame_base))
        )
        if (
            event_start_source_frame < 0
            or event_end_source_frame >= source_frame_count
        ):
            result.update(
                snippet_status="invalid_window",
                snippet_notes="cyclist event bounds fall outside the source video",
            )
            return result
        start_source_frame = max(
            0,
            event_start_source_frame - int(math.ceil(before * source_fps)),
        )
        end_source_frame = min(
            source_frame_count - 1,
            event_end_source_frame + int(math.ceil(after * source_fps)),
        )
        if start_source_frame > end_source_frame:
            result.update(
                snippet_status="invalid_window",
                snippet_notes="snippet window falls outside the source video",
            )
            return result

        start_seconds = float(start_source_frame) / source_fps
        end_seconds = float(end_source_frame + 1) / source_fps
        event_start_seconds = float(event_start_source_frame) / source_fps
        event_end_seconds = float(event_end_source_frame) / source_fps
        cyclist_annotations = {}
        traffic_light_annotations = {}
        if bool(draw_annotations):
            cyclist_annotations = _cyclist_annotation_index(
                list(cyclist_members or []),
                segment_source_frame=segment_source_frame,
                csv_frame_base=int(csv_frame_base),
                start_source_frame=start_source_frame,
                end_source_frame=end_source_frame,
            )
            traffic_light_annotations = _traffic_light_annotation_index(
                list(traffic_light_observations or []),
                segment_source_frame=segment_source_frame,
                csv_frame_base=int(csv_frame_base),
                source_fps=source_fps,
                start_source_frame=start_source_frame,
                end_source_frame=end_source_frame,
            )
        annotated = bool(cyclist_annotations or traffic_light_annotations)

        output_dir = os.path.abspath(str(output_dir))
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(
            output_dir,
            _safe_output_name(
                source_video_id,
                sequence_id,
                start_source_frame,
                end_source_frame,
                annotated=annotated,
            ),
        )
        result.update(
            snippet_path=output_path,
            snippet_event_start_source_frame=event_start_source_frame,
            snippet_event_end_source_frame=event_end_source_frame,
            snippet_start_source_frame=start_source_frame,
            snippet_end_source_frame=end_source_frame,
            snippet_event_start_source_seconds=event_start_seconds,
            snippet_event_end_source_seconds=event_end_seconds,
            snippet_start_source_seconds=start_seconds,
            snippet_end_source_seconds=end_seconds,
            snippet_duration_seconds=max(0.0, end_seconds - start_seconds),
            source_video_fps=source_fps,
        )
        if (
            os.path.isfile(output_path)
            and not os.path.islink(output_path)
            and video_is_usable(output_path)
            and _clip_covers_duration(
                output_path,
                result["snippet_duration_seconds"],
            )
        ):
            result["snippet_status"] = "existing"
            return result

        with tempfile.TemporaryDirectory(
            prefix=".convoy-snippet-",
            dir=output_dir,
        ) as temporary_dir:
            temporary_video_path = os.path.join(temporary_dir, "snippet.mp4")
            temporary_audio_path = os.path.join(temporary_dir, "audio.m4a")
            rendered_end_seconds = _render_clip(
                video_path,
                temporary_video_path,
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                temporary_audio_path=temporary_audio_path,
                start_source_frame=start_source_frame,
                source_fps=source_fps,
                cyclist_annotations=cyclist_annotations,
                traffic_light_annotations=traffic_light_annotations,
            )
            actual_end_seconds = _finite_float(rendered_end_seconds) or end_seconds
            if actual_end_seconds + (1.0 / source_fps) < event_end_seconds:
                raise ValueError(
                    "source duration ends before the last cyclist event"
                )
            expected_rendered_duration = max(
                0.0,
                actual_end_seconds - start_seconds,
            )
            if (
                not video_is_usable(temporary_video_path)
                or not _clip_covers_duration(
                    temporary_video_path,
                    expected_rendered_duration,
                )
            ):
                raise ValueError("rendered snippet is not a readable video")
            os.replace(temporary_video_path, output_path)

        if actual_end_seconds < end_seconds:
            actual_end_frame = max(
                start_source_frame,
                min(
                    end_source_frame,
                    int(math.floor(actual_end_seconds * source_fps)) - 1,
                ),
            )
            result.update(
                snippet_end_source_frame=actual_end_frame,
                snippet_end_source_seconds=actual_end_seconds,
                snippet_duration_seconds=max(
                    0.0,
                    actual_end_seconds - start_seconds,
                ),
                snippet_notes="clip end was clamped to the source duration",
            )
        result["snippet_status"] = "created"
        annotation_notes: list[str] = []
        if bool(draw_annotations) and cyclist_members and not cyclist_annotations:
            annotation_notes.append("cyclist boxes unavailable")
        if (
            bool(draw_annotations)
            and traffic_light_observations
            and not traffic_light_annotations
        ):
            annotation_notes.append("traffic-light boxes unavailable")
        if annotation_notes:
            existing_notes = str(result.get("snippet_notes") or "").strip()
            joined = "; ".join(annotation_notes)
            result["snippet_notes"] = f"{existing_notes}; {joined}".strip("; ")
        return result
    except Exception as exc:
        result.update(
            snippet_status="write_failed",
            snippet_path="",
            snippet_notes=str(exc)[:500],
        )
        return result
