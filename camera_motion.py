"""
Measure the camera's own motion around each gap candidate, from the video frames.

gap_check.py decides from the detector tracks alone whether a follower rides
through the leader's gap in traffic. When the camera car turns or drives, the
whole image moves: parked bicycles seem to cross and parked cars seem to move
in depth, so most of its false passes come from a moving camera (checked by eye
on 21 candidates, 2026-11-18). The detector tracks hold too few static objects
to measure this, so this script measures it from the frames.

For each candidate gap_check.py answers Q1 A (the follower takes the leader's
gap) or Q1 B (the follower demonstrably uses a different gap):

1. The window is the one the VLM sees: from SECONDS_BEFORE_FIRST_ENTRY before
   the first rider enters the road to SECONDS_AFTER_LAST_EXIT after the last
   one leaves (cyclist_following_vlm.sequence_timing).
2. Frames are sampled at SAMPLE_FPS and shrunk to ANALYSIS_WIDTH. Corner points
   are found outside every detector box (people, bicycles, vehicles: things
   that move by themselves) and followed to the next sample with Lucas-Kanade
   optical flow.
3. The camera's motion between two samples is the median displacement of those
   background points, in image widths per second. A still camera gives about
   zero; a turning camera moves every point the same way; a driving camera
   moves them outwards from the road ahead. Both give a large median.
4. A candidate's camera is "still" when the median over the window is at most
   MAX_STILL_MEDIAN and at most MAX_MOVING_FRACTION of the sample pairs move
   faster than MOVING_PAIR_RATE. Otherwise it is "turning" when the points
   move sideways on average by more than MAX_DRIVING_PAN (the camera car turns
   or pans), else "driving" (rolling straight ahead: the points spread out).
   On 21 candidates checked by eye (2026-11-18) both plausible ones came from a
   camera rolling straight up to the junction, while most false passes came
   from a turning camera, so only "turning" is dropped (keep == yes for the
   rest; "driving" cases still need a look).

Inputs: data/cyclist_gap_candidates.csv (gap_check.py), the candidate CSVs and
detector files, and the videos (local, or downloaded and deleted afterwards).
Output: data/cyclist_camera_motion.csv, one row per gap candidate; and an
annotated clip in data/cyclist_camera_motion/<sequence>/following.mp4 for every
kept candidate (camera still or driving straight), for review.

Reruns skip candidates already in the output CSV.

Timing: cyclist_following_vlm.decodable_video rescales the sequence timing to
the video's real frame rate (with_video_fps), so ``timing["fps"]`` here is the
video's (29.97, not the key's 30). Rows measured before 2026-11-24 used the
key's rate and looked up to ~2.5 s off on such videos.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import polars as pl

import common
import convoy_traffic_light_pipeline as ctl
import cyclist_following_vlm as cfv
from utils import source_video

# =============================================================================
# SETTINGS
# =============================================================================

OUTPUT_CSV = Path("data/cyclist_camera_motion.csv")
OUTPUT_DIRECTORY = Path("data/cyclist_camera_motion")
WRITE_CLIPS = True

SAMPLE_FPS = 5.0
ANALYSIS_WIDTH = 480
MAX_CORNERS = 400
MIN_POINTS = 12           # fewer tracked background points: motion unknown for that pair
BOX_PADDING = 0.15        # grow detector boxes by this fraction before masking them out

MOVING_PAIR_RATE = 0.03   # image widths per second: this pair of samples counts as moving
MAX_STILL_MEDIAN = 0.015  # image widths per second, median over the window
MAX_MOVING_FRACTION = 0.2
MAX_DRIVING_PAN = 0.03    # image widths per second, mean sideways motion; more is a turning camera

FIELDS = [
    "sequence_id", "video_key", "q1", "cyclist_count", "leader", "follower", "gap_seconds",
    "pairs", "median_rate", "p90_rate", "moving_fraction", "mean_pan", "mean_zoom",
    "camera", "keep", "clip", "note",
]


# =============================================================================
# MOTION
# =============================================================================


def detector_boxes(csv_path: str, first: float, last: float) -> dict[int, np.ndarray]:
    """{detector frame: N x 4 array of (x0, y0, x1, y1), normalised} for every detection."""
    path = Path(csv_path)
    if not path.is_file():
        for root in common.get_configs("data"):
            matches = list(Path(root).rglob(path.name))
            if matches:
                path = matches[0]
                break
    data = pl.read_parquet(path) if path.suffix.lower() == ".parquet" else pl.read_csv(path, infer_schema_length=0)
    data = data.select(["frame-count", "x-center", "y-center", "width", "height"]).with_columns(
        pl.all().cast(pl.Float64, strict=False)
    ).drop_nulls().filter(pl.col("frame-count").is_between(first, last))
    boxes: dict[int, list[tuple]] = {}
    for frame, x, y, w, h in data.iter_rows():
        w, h = w * (1 + BOX_PADDING), h * (1 + BOX_PADDING)
        boxes.setdefault(int(frame), []).append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    return {frame: np.asarray(rows) for frame, rows in boxes.items()}


def background_mask(shape: tuple[int, int], boxes: Optional[np.ndarray]) -> np.ndarray:
    height, width = shape
    mask = np.full((height, width), 255, np.uint8)
    if boxes is not None:
        for x0, y0, x1, y1 in boxes:
            cv2.rectangle(mask, (int(x0 * width), int(y0 * height)), (int(x1 * width), int(y1 * height)), 0, -1)
    return mask


def nearest_boxes(boxes: dict[int, np.ndarray], frame: int, max_gap: int) -> Optional[np.ndarray]:
    for offset in range(max_gap + 1):
        for candidate in (frame - offset, frame + offset):
            if candidate in boxes:
                return boxes[candidate]
    return None


def measure(video: Path, timing: dict[str, float], boxes: dict[int, np.ndarray]) -> dict[str, Any]:
    """Background motion over the sequence window, in image widths per second."""
    fps = timing["fps"]

    def video_seconds(frame: float) -> float:
        return timing["segment_start"] + (frame - cfv.DETECTOR_FRAME_COUNT_BASE) / fps

    start, end = video_seconds(timing["first_frame"]), video_seconds(timing["last_frame"])
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"cannot open {video.name}")
    rates: list[float] = []
    pans: list[float] = []
    zooms: list[float] = []
    max_gap = max(1, int(round(0.3 * fps)))
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, start) * 1000.0)
        previous: Optional[tuple[float, np.ndarray, np.ndarray]] = None
        next_sample = start
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            now = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if now > end:
                break
            if now + 1e-6 < next_sample:
                continue
            next_sample = now + 1.0 / SAMPLE_FPS
            scale = ANALYSIS_WIDTH / frame.shape[1]
            gray = cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2GRAY)
            detector_frame = int(round((now - timing["segment_start"]) * fps + cfv.DETECTOR_FRAME_COUNT_BASE))
            mask = background_mask(gray.shape, nearest_boxes(boxes, detector_frame, max_gap))
            if previous is not None:
                then, previous_gray, previous_mask = previous
                points = cv2.goodFeaturesToTrack(previous_gray, MAX_CORNERS, 0.01, 8, mask=previous_mask)
                if points is not None and len(points) >= MIN_POINTS:
                    moved, status, _error = cv2.calcOpticalFlowPyrLK(previous_gray, gray, points, None)
                    good = status.reshape(-1) == 1
                    if good.sum() >= MIN_POINTS:
                        before = points.reshape(-1, 2)[good]
                        after = moved.reshape(-1, 2)[good]
                        dt = max(now - then, 1e-3)
                        width = gray.shape[1]
                        flow = (after - before) / width / dt
                        rates.append(float(np.median(np.linalg.norm(flow, axis=1))))
                        pans.append(float(np.median(flow[:, 0])))
                        # Zoom: how much points spread out from their centre (driving forward > 0).
                        spread_before = np.median(np.linalg.norm(before - before.mean(axis=0), axis=1))
                        spread_after = np.median(np.linalg.norm(after - after.mean(axis=0), axis=1))
                        zooms.append(float((spread_after / max(spread_before, 1e-3) - 1) / dt))
            previous = (now, gray, mask)
    finally:
        capture.release()
    if not rates:
        return {"pairs": 0, "camera": "unknown", "keep": "no", "note": "no background points"}
    values = np.asarray(rates)
    median = float(np.median(values))
    moving = float(np.mean(values > MOVING_PAIR_RATE))
    pan = float(np.mean(pans))
    if median <= MAX_STILL_MEDIAN and moving <= MAX_MOVING_FRACTION:
        camera = "still"
    elif abs(pan) > MAX_DRIVING_PAN:
        camera = "turning"
    else:
        camera = "driving"
    return {
        "pairs": len(rates),
        "median_rate": round(median, 4),
        "p90_rate": round(float(np.percentile(values, 90)), 4),
        "moving_fraction": round(moving, 3),
        "mean_pan": round(pan, 4),
        "mean_zoom": round(float(np.mean(zooms)), 4),
        "camera": camera,
        "keep": "no" if camera == "turning" else "yes",
    }


# =============================================================================
# MAIN
# =============================================================================


def read_done() -> dict[str, dict[str, str]]:
    return {row["sequence_id"]: row for row in cfv.read_rows(OUTPUT_CSV)} if OUTPUT_CSV.is_file() else {}


def write_rows(rows: dict[str, dict[str, Any]]) -> None:
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT_CSV.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows.values())
    temporary.replace(OUTPUT_CSV)


def main() -> None:
    cfv.ONLY_STRICT = False  # every gap candidate, not only those that passed the strict checks
    cfv.GAP_Q1 = ("A", "B")
    gap = {row["sequence_id"]: row for row in cfv.read_rows(cfv.GAP_CSV) if row.get("q1") in cfv.GAP_Q1}
    sequences = cfv.load_sequences()
    mapping = ctl.load_mapping_entries(ctl.MAPPING_CSV)
    rows = read_done()
    for sequence_id, row in rows.items():
        row["q1"] = gap.get(sequence_id, {}).get("q1", row.get("q1", ""))
    todo = [s for s in sequences if s["sequence_id"] not in rows]
    print(f"{len(sequences)} gap candidates, {len(rows)} already measured, {len(todo)} to measure")
    todo.sort(key=lambda s: (cfv.sequence_timing(s)["video_id"], s["sequence_id"]))

    provider = ctl.build_video_provider()
    video_cache: dict[str, Path] = {}
    downloaded: set[Path] = set()
    for index, sequence in enumerate(todo):
        sequence_id = sequence["sequence_id"]
        found = gap.get(sequence_id, {})
        row: dict[str, Any] = {
            "sequence_id": sequence_id,
            "video_key": sequence.get("video_key", ""),
            "cyclist_count": len(sequence["members"]),
            **{key: found.get(key, "") for key in ("q1", "leader", "follower", "gap_seconds")},
        }
        timing = cfv.sequence_timing(sequence)
        out_dir = OUTPUT_DIRECTORY / cfv.safe_name(sequence_id)
        try:
            video, timing = cfv.decodable_video(provider, video_cache, timing, out_dir, downloaded)
            fps = timing["fps"]
            boxes = detector_boxes(sequence["csv_path"], timing["first_frame"] - fps, timing["last_frame"] + fps)
            row.update(measure(video, timing, boxes))
            if WRITE_CLIPS and row["keep"] == "yes":
                entry = mapping.get((str(sequence.get("mapping_id", "")), timing["video_id"]))
                tracks = cfv.load_tracks(Path(sequence["csv_path"]), sequence["members"])
                clip = out_dir / "following.mp4"
                title = f"{getattr(entry, 'city', '')}, {getattr(entry, 'country', '')}"
                if cfv.write_clip(video, tracks, timing, clip, title):
                    row["clip"] = str(clip)
        except Exception as error:  # noqa: BLE001 - one bad sequence must not stop the run
            row.update(camera="unknown", keep="no", note=f"{error}"[:200])
        (out_dir / "source_cut.mp4").unlink(missing_ok=True)
        rows[sequence_id] = row
        write_rows(rows)
        print(f"  {sequence_id}: {row.get('camera')} median {row.get('median_rate', '')} "
              f"moving {row.get('moving_fraction', '')} {row.get('note', '')}")
        next_video = cfv.sequence_timing(todo[index + 1])["video_id"] if index + 1 < len(todo) else None
        if next_video != timing["video_id"]:
            for path in list(downloaded):
                path.unlink(missing_ok=True)
                downloaded.discard(path)
            video_cache.pop(timing["video_id"], None)

    cameras = [str(r.get("camera", "")) for r in rows.values()]
    print(f"kept {sum(r.get('keep') == 'yes' for r in rows.values())} of {len(rows)}")
    print({c: cameras.count(c) for c in sorted(set(cameras))})


if __name__ == "__main__":
    common.get_configs("mapping")  # fail early when the config is missing
    # Keep local files OpenCV cannot decode (AV1); they are cut with ffmpeg.
    source_video.video_is_usable = cfv.video_is_usable
    main()
