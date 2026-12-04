"""
Check whether the rider boxes drawn in the review clips sit on the riders.

The clips (cyclist_following_vlm.write_clip) place each detector box by video
time: detector frame = (time - segment start) * fps + base. When the video's
frames do not line up with the detector's (an inaccurate seek, a 29.97 fps video
whose key says 30, another encode), the boxes run ahead of or behind the riders;
when the detector tied the wrong person to a bicycle, the box follows someone
else. In clip_001 of the ground-truth set (Toronto) the boxes trail the riders.

For every clip of the ground-truth set this script runs YOLO (person, bicycle,
motorcycle) on the clip's frames and compares the riders' detector boxes with
what is seen, at time shifts from -MAX_SHIFT to +MAX_SHIFT seconds:

- ``iou_at_0``: mean best IoU of the member boxes as drawn (shift 0)
- ``best_shift`` and ``iou_at_best``: the shift that lines them up best
- ``verdict``: ``ok`` (boxes on the riders as drawn), ``shifted`` (clearly better
  at another shift: a timing error, fixable by redrawing), ``poor`` (no shift
  puts the boxes on people or bicycles: wrong boxes or not visible)

Inputs: clips/ground_truth/videos/*.mp4 and clips/ground_truth_key.csv (copied
next to this script as ``gt_videos/`` and ``ground_truth_key.csv``), the
candidate CSVs and detector files (config ``data``).
Output: data/clip_alignment.csv.

``python clip_alignment.py redraw`` redraws every clip whose video runs at
another frame rate than its key says (29.97 for 30, ...) with
cyclist_following_vlm.with_video_fps (the video is downloaded again and deleted
afterwards), into ``gt_redrawn/``; ``python clip_alignment.py check-redrawn``
then checks those clips the same way (output data/clip_alignment_redrawn.csv).
``python clip_alignment.py pairs [clip ...]`` redraws the review-set clips with
only the leader and follower boxed (into ``gt_pair/``).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import common
import cyclist_following_vlm as cfv

# =============================================================================
# SETTINGS
# =============================================================================

KEY_CSV = Path("ground_truth_key.csv")
VIDEO_DIRECTORY = Path("gt_videos")
OUTPUT_CSV = Path("data/clip_alignment.csv")
MODEL = "yolo11x.pt"
SAMPLE_EVERY = 3  # clip frames
MAX_SHIFT = 2.5  # seconds
OK_IOU = 0.45
SHIFT_GAIN = 0.15  # IoU better at the best shift than at 0 to call it shifted
POOR_IOU = 0.3
FIELDS = ["clip", "sequence_id", "city", "clip_fps", "detector_fps", "leader_seconds", "samples",
          "iou_at_0", "best_shift", "iou_at_best", "verdict"]


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of box a (4,) against boxes b (N, 4), all (x0, y0, x1, y1)."""
    x0, y0 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    x1, y1 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return inter / np.maximum(area, 1e-9)


REDRAWN_DIRECTORY = Path("gt_redrawn")
REDRAWN_CSV = Path("data/clip_alignment_redrawn.csv")


def redraw() -> None:
    import convoy_traffic_light_pipeline as ctl
    import review_set
    from utils import source_video

    source_video.video_is_usable = cfv.video_is_usable
    checked = {r["clip"]: r for r in cfv.read_rows(OUTPUT_CSV)}
    cfv.GAP_CSV = Path("data/__no_gap_filter__.csv")
    sequences = {s["sequence_id"]: s for s in cfv.load_sequences()}
    provider = ctl.build_video_provider()
    REDRAWN_DIRECTORY.mkdir(exist_ok=True)
    for key in cfv.read_rows(KEY_CSV):
        row = checked.get(key["clip"], {})
        try:
            mismatch = abs(float(row["clip_fps"]) - float(row["detector_fps"])) > 1e-3
        except (KeyError, ValueError):
            mismatch = False
        target = REDRAWN_DIRECTORY / key["clip"]
        if not mismatch or target.is_file():
            continue
        sequence = sequences[key["sequence_id"]]
        work = Path("data/redraw_work") / cfv.safe_name(key["sequence_id"])
        downloaded: set[Path] = set()
        video_cache: dict[str, Path] = {}
        try:
            timing = cfv.sequence_timing(sequence)
            video, timing = cfv.decodable_video(provider, video_cache, timing, work, downloaded)
            tracks = cfv.load_tracks(Path(sequence["csv_path"]), sequence["members"])
            raw = work / "following.mp4"
            title = ", ".join(part for part in (key["city"], key["country"]) if part)
            if not cfv.write_clip(video, tracks, timing, raw, title) or not review_set.h264(raw, target):
                raise ValueError("no clip written")
            print(f"{key['clip']}: redrawn at {timing['fps']:.3f} fps", flush=True)
        except Exception as error:  # noqa: BLE001 - report and go on
            print(f"{key['clip']}: FAILED {error}", flush=True)
        finally:
            for path in downloaded:
                path.unlink(missing_ok=True)
            (work / "source_cut.mp4").unlink(missing_ok=True)


PAIR_DIRECTORY = Path("gt_pair")


def redraw_pairs(only: Optional[list[str]] = None) -> None:
    """Redraw every clip of the review set with only the judged pair boxed.

    The leader is drawn in red labelled ``Leader``, the follower in blue labelled
    ``Follower``; the other riders of the crossing run are not drawn (reviewers
    were confused by A, B, C, ... boxes, 2026-11-25). Timing uses the video's real
    frame rate (decodable_video). Output: gt_pair/<clip>.
    """
    import convoy_traffic_light_pipeline as ctl
    import review_set
    from utils import source_video

    source_video.video_is_usable = cfv.video_is_usable
    cfv.GAP_CSV = Path("data/__no_gap_filter__.csv")
    sequences = {s["sequence_id"]: s for s in cfv.load_sequences()}
    provider = ctl.build_video_provider()
    PAIR_DIRECTORY.mkdir(exist_ok=True)
    for key in cfv.read_rows(KEY_CSV):
        if key.get("in_review_set", "yes") != "yes" or (only and key["clip"] not in only):
            continue
        target = PAIR_DIRECTORY / key["clip"]
        if target.is_file():
            continue
        sequence = sequences[key["sequence_id"]]
        work = Path("data/redraw_work") / cfv.safe_name(key["sequence_id"])
        downloaded: set[Path] = set()
        try:
            timing = cfv.sequence_timing(sequence)
            video, timing = cfv.decodable_video(provider, {}, timing, work, downloaded)
            tracks = cfv.load_tracks(Path(sequence["csv_path"]), sequence["members"])
            leader = ord(key["leader"] or "A") - ord("A")
            follower = ord(key["follower"] or "B") - ord("A")
            pair = {0: tracks.get(leader, {}), 1: tracks.get(follower, {})}
            raw = work / "following.mp4"
            title = ", ".join(part for part in (key["city"], key["country"]) if part)
            if (not cfv.write_clip(video, pair, timing, raw, title, {0: "Leader", 1: "Follower"})
                    or not review_set.h264(raw, target)):
                raise ValueError("no clip written")
            print(f"{key['clip']}: pair redrawn at {timing['fps']:.3f} fps", flush=True)
        except Exception as error:  # noqa: BLE001 - report and go on
            print(f"{key['clip']}: FAILED {error}", flush=True)
        finally:
            for path in downloaded:
                path.unlink(missing_ok=True)
            for name in ("source_cut.mp4", "following.mp4"):
                (work / name).unlink(missing_ok=True)


def main(video_directory: Path = VIDEO_DIRECTORY, output_csv: Path = OUTPUT_CSV, corrected: bool = False) -> None:
    from ultralytics import YOLO

    model = YOLO(MODEL)
    cfv.GAP_CSV = Path("data/__no_gap_filter__.csv")
    sequences = {s["sequence_id"]: s for s in cfv.load_sequences()}
    rows = []
    for key in cfv.read_rows(KEY_CSV):
        out = {"clip": key["clip"], "sequence_id": key["sequence_id"], "city": key["city"]}
        sequence = sequences.get(key["sequence_id"])
        video = video_directory / key["clip"]
        if sequence is None or not video.is_file():
            if corrected:
                continue
            rows.append({**out, "verdict": "no_data"})
            continue
        timing = cfv.sequence_timing(sequence)
        tracks = cfv.load_tracks(Path(sequence["csv_path"]), sequence["members"])
        fps, base = timing["fps"], cfv.DETECTOR_FRAME_COUNT_BASE
        start = max(0.0, timing["first_crossing_seconds"] - cfv.CLIP_SECONDS_BEFORE)
        capture = cv2.VideoCapture(str(video))
        clip_fps = capture.get(cv2.CAP_PROP_FPS) or fps
        if corrected:  # drawn with the video's real frame rate
            timing = cfv.with_video_fps(timing, clip_fps)
            fps = timing["fps"]
            start = max(0.0, timing["first_crossing_seconds"] - cfv.CLIP_SECONDS_BEFORE)
        seen: list[tuple[float, np.ndarray]] = []  # (detector frame as drawn, YOLO boxes normalised)
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % SAMPLE_EVERY == 0:
                now = start + (index + 1) / clip_fps  # write_clip reads the time after each read
                drawn = (now - timing["segment_start"]) * fps + base
                result = model(frame, imgsz=960, conf=0.2, classes=[0, 1, 3], verbose=False)[0]
                h, w = frame.shape[:2]
                boxes = (
                    result.boxes.xyxy.cpu().numpy() / np.array([w, h, w, h]) if len(result.boxes) else np.zeros((0, 4))
                )
                seen.append((drawn, boxes))
            index += 1
        capture.release()

        def score(shift_frames: float) -> tuple[float, int]:
            values = []
            for drawn, boxes in seen:
                target = int(round(drawn + shift_frames))
                for member in tracks.values():
                    box = member.get(target)
                    if box is None:
                        continue
                    x, y, bw, bh = box
                    member_box = np.array([x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2])
                    values.append(float(iou(member_box, boxes).max()) if len(boxes) else 0.0)
            return (float(np.mean(values)) if values else 0.0), len(values)

        at_0, samples = score(0)
        step = fps / clip_fps
        shifts = np.arange(-MAX_SHIFT * fps, MAX_SHIFT * fps + step, step)
        scores = [score(s)[0] for s in shifts]
        best = int(np.argmax(scores))
        best_shift, at_best = shifts[best] / fps, scores[best]
        if samples == 0:
            verdict = "no_data"
        elif at_best < POOR_IOU:
            verdict = "poor"
        elif at_best - at_0 >= SHIFT_GAIN and abs(best_shift) > 0.15:
            verdict = "shifted"
        elif at_0 >= OK_IOU or abs(best_shift) <= 0.15:
            verdict = "ok"
        else:
            verdict = "poor"
        rows.append({**out, "clip_fps": round(clip_fps, 3), "detector_fps": fps,
                     "leader_seconds": round(timing["leader_seconds"], 1), "samples": samples,
                     "iou_at_0": round(at_0, 3), "best_shift": round(best_shift, 2),
                     "iou_at_best": round(at_best, 3), "verdict": verdict})
        print(f"{key['clip']}: {verdict} (IoU {at_0:.2f} at 0, {at_best:.2f} at {best_shift:+.2f} s)", flush=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    import sys

    common.get_configs("data")
    if sys.argv[1:] == ["redraw"]:
        redraw()
    elif sys.argv[1:2] == ["pairs"]:
        redraw_pairs(sys.argv[2:] or None)
    elif sys.argv[1:] == ["check-redrawn"]:
        main(REDRAWN_DIRECTORY, REDRAWN_CSV, corrected=True)
    else:
        main()
