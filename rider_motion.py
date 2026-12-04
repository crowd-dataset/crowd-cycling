"""
Check that each rider of a candidate pair moves relative to the scene.

When the camera car drives, parked bicycles slide across the image like
everything else and can pass gap_check.py and camera_motion.py ("driving"
camera) as riders crossing the road. By eye, the pairs that stayed close the
longest among the 66 kept candidates were mostly such parked bicycles
(2026-11-19). A parked bicycle moves exactly like the background around it;
a rider does not.

For each kept candidate (keep == yes in data/cyclist_camera_motion.csv) and
for its leader and follower:

1. Frames of the annotated clip camera_motion.py wrote are sampled at
   SAMPLE_FPS (no video download is needed). Clip time t shows detector frame
   first_crossing + (t - CLIP_SECONDS_BEFORE) * clip fps (the video's real
   frame rate, which the detector counts; not the key's rounded fps).
2. Between two samples, the rider's box moves by d_box (centre x, bottom y).
   Corner points around the box (within LOCAL_HEIGHTS box heights, outside
   every detector box and the caption bar) are followed with Lucas-Kanade
   optical flow; their median displacement d_bg is what a parked object there
   would do. Too few local points: points anywhere in the frame are used.
3. The rider's own speed is |d_box - d_bg| in box heights per second; the
   rider "moves" when the median over the samples is at least
   MIN_RIDER_SPEED.

Output: data/cyclist_rider_motion.csv, one row per candidate with both
riders' speeds and ``both_move`` (yes/no/unknown).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

import common
import camera_motion as cm
import cyclist_following_vlm as cfv

# =============================================================================
# SETTINGS
# =============================================================================

OUTPUT_CSV = Path("data/cyclist_rider_motion.csv")
SAMPLE_FPS = 5.0
ANALYSIS_WIDTH = 640
LOCAL_HEIGHTS = 1.5
MIN_LOCAL_POINTS = 8
MIN_SAMPLES = 3
CAPTION_FRACTION = 0.06   # top band of the clip holds the caption
MIN_RIDER_SPEED = 0.5     # box heights per second relative to the scene

FIELDS = [
    "sequence_id", "camera", "leader", "follower",
    "leader_speed", "leader_samples", "follower_speed", "follower_samples",
    "leader_moves", "follower_moves", "both_move", "note",
]


def own_speed(
    clip: Path,
    track: dict[int, tuple],
    boxes: dict[int, np.ndarray],
    first_crossing: float,
    fps: float,
) -> tuple[Optional[float], int]:
    """Median speed of the rider relative to the background around it (box heights/s)."""
    capture = cv2.VideoCapture(str(clip))
    if not capture.isOpened():
        raise ValueError(f"cannot open {clip}")
    try:
        clip_fps = capture.get(cv2.CAP_PROP_FPS) or fps
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        max_gap = max(1, int(round(0.3 * fps)))
        speeds: list[float] = []
        previous: Optional[tuple] = None
        step = max(1, int(round(clip_fps / SAMPLE_FPS)))
        for index in range(0, frame_count, step):
            # The detector counts the video's real frames, and the clip runs at the
            # video's frame rate (29.97 where the key says 30), so convert with clip_fps.
            detector_frame = int(round(first_crossing + (index / clip_fps - cfv.CLIP_SECONDS_BEFORE) * clip_fps))
            box = cfv.box_at(track, detector_frame, max_gap)
            if box is None:
                previous = None
                continue
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            scale = ANALYSIS_WIDTH / frame.shape[1]
            gray = cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2GRAY)
            height, width = gray.shape
            mask = cm.background_mask(gray.shape, cm.nearest_boxes(boxes, detector_frame, max_gap))
            mask[: int(CAPTION_FRACTION * height)] = 0
            now = index / clip_fps
            if previous is not None:
                then, previous_gray, previous_mask, (x0, y0, w0, h0) = previous
                x, y, w, h = box
                d_box = np.array([x - x0, (y + h / 2) - (y0 + h0 / 2)])
                # Points near the previous box position.
                local = np.zeros_like(previous_mask)
                reach = LOCAL_HEIGHTS * h0
                cv2.rectangle(local, (int((x0 - w0 / 2 - reach) * width), int((y0 - h0 / 2 - reach / 2) * height)),
                              (int((x0 + w0 / 2 + reach) * width), int((y0 + h0 / 2 + reach / 2) * height)), 255, -1)
                d_bg = None
                for region in (cv2.bitwise_and(previous_mask, local), previous_mask):
                    points = cv2.goodFeaturesToTrack(previous_gray, 300, 0.01, 6, mask=region)
                    if points is None or len(points) < MIN_LOCAL_POINTS:
                        continue
                    moved, status, _ = cv2.calcOpticalFlowPyrLK(previous_gray, gray, points, None)
                    good = status.reshape(-1) == 1
                    if good.sum() < MIN_LOCAL_POINTS:
                        continue
                    flow = (moved.reshape(-1, 2)[good] - points.reshape(-1, 2)[good]) / np.array([width, height])
                    d_bg = np.median(flow, axis=0)
                    break
                if d_bg is not None:
                    dt = max(now - then, 1e-3)
                    # In image units: x in widths, y in heights; express both in box heights.
                    relative = (d_box - d_bg) * np.array([width, height]) / (h0 * height)
                    speeds.append(float(np.linalg.norm(relative)) / dt)
            previous = (now, gray, mask, box)
        if len(speeds) < MIN_SAMPLES:
            return None, len(speeds)
        return float(np.median(speeds)), len(speeds)
    finally:
        capture.release()


def main() -> None:
    cfv.ONLY_STRICT = False
    cfv.GAP_Q1 = ("A", "B")
    kept = {r["sequence_id"]: r for r in cfv.read_rows(cm.OUTPUT_CSV) if r.get("keep") == "yes"}
    sequences = [s for s in cfv.load_sequences() if s["sequence_id"] in kept]
    rows: dict[str, dict[str, Any]] = {}
    for sequence in sequences:
        sequence_id = sequence["sequence_id"]
        found = kept[sequence_id]
        leader, follower = found.get("leader") or "A", found.get("follower") or "B"
        row: dict[str, Any] = {"sequence_id": sequence_id, "camera": found.get("camera", ""),
                               "leader": leader, "follower": follower}
        try:
            timing = cfv.sequence_timing(sequence)
            fps = timing["fps"]
            tracks = cfv.load_tracks(Path(sequence["csv_path"]), sequence["members"])
            crossings = [cfv.to_float(m.get("crossing_frame_exact")) for m in sequence["members"]]
            first_crossing = min(c for c in crossings if c is not None)
            boxes = cm.detector_boxes(sequence["csv_path"], timing["first_frame"] - 10 * fps,
                                      timing["last_frame"] + 10 * fps)
            for role, name in (("leader", leader), ("follower", follower)):
                speed, samples = own_speed(Path(found["clip"]), tracks.get(ord(name) - ord("A"), {}),
                                           boxes, first_crossing, fps)
                row[f"{role}_speed"] = "" if speed is None else round(speed, 3)
                row[f"{role}_samples"] = samples
                row[f"{role}_moves"] = "unknown" if speed is None else ("yes" if speed >= MIN_RIDER_SPEED else "no")
        except Exception as error:  # noqa: BLE001 - one bad candidate must not stop the run
            row["note"] = f"{error}"[:200]
        moves = (row.get("leader_moves"), row.get("follower_moves"))
        row["both_move"] = "yes" if moves == ("yes", "yes") else ("no" if "no" in moves else "unknown")
        rows[sequence_id] = row
        print(f"  {sequence_id}: {row.get('leader_speed')} / {row.get('follower_speed')} -> {row['both_move']}"
              f" {row.get('note', '')}")
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows.values())
    values = [r["both_move"] for r in rows.values()]
    print({v: values.count(v) for v in sorted(set(values))})


if __name__ == "__main__":
    common.get_configs("mapping")  # fail early when the config is missing
    main()
