"""
Check from the detector tracks whether a follower crosses in the leader's gap.

Cyclist following is a leader-follower relationship, as in pedestrian
following: the follower rides into the road through the same opening in
traffic as the leader, right behind the leader (Shadab, 2026-11-18). The VLM
cannot judge this well from a few frames, so this script decides it from the
tracks of the vehicles around the crossing.

For each candidate convoy (analysis.py) and each pair of successive members
(leader, follower):

1. The cyclists' crossing point is the centre band of the image
   (x from boundary_left to boundary_right of the config) at the leader's
   ground line: the bottom of its bicycle box (else person box) when it crosses.
2. A conflict vehicle is a car, motorcycle, bus or truck whose box covers that
   point and stands on the ground at the riders' depth or nearer (its bottom is
   not above the riders' ground line, so cars queued or parked beyond the
   crossing are ignored), while it moves mainly in depth (towards or away from the camera, on
   the road the cyclists cross). Vehicles moving sideways ride along the
   cyclists' road, and stopped ones (a red light for them, so a green phase for
   the cyclists) leave no gap to take: neither counts.
3. The pair passes when a conflict vehicle is at the crossing point at most
   GAP_BEFORE_MAX_SECONDS before the leader enters the centre band, another at
   most GAP_AFTER_MAX_SECONDS after the follower leaves it, and none in
   between: both riders went through the same gap.

4. Q1 of the cyclist-following 2x2 (Shadab, 2026-11-19): does the follower
   take the leader's traffic behaviour into consideration? ``q1`` is "A" when
   the pair passes step 3, and "B" when the follower demonstrably uses a
   different gap: a conflict vehicle crosses the riders' path after the
   leader has left the centre band and before the follower enters it. Pairs
   with neither (no traffic to find a gap in, or riders on the road at the
   same time without a clean gap) are "unclear". The best pair of a candidate
   is an A pair, else a B pair.

The camera car itself is not in its own video, so a gap in front of the
camera car is not seen here.

Inputs: data/cyclist_convoy_candidates.csv and ..._candidate_members.csv, and
the detector file of each candidate (``csv_path``, CSV or Parquet).
Output: data/cyclist_gap_candidates.csv, one row per candidate with the best
pair, the measured gap and ``takes_gap`` (yes/no).
"""

from __future__ import annotations

import csv
import math
from bisect import bisect_left, bisect_right
from pathlib import Path
from typing import Any, Optional

import polars as pl

import common

CANDIDATE_CSV = Path("data/cyclist_convoy_candidates.csv")
MEMBER_CSV = Path("data/cyclist_convoy_candidate_members.csv")
OUTPUT_CSV = Path("data/cyclist_gap_candidates.csv")

VEHICLE_CLASSES = (2, 3, 5, 7)  # COCO: car, motorcycle, bus, truck
# A vehicle at the crossing point this long before the leader enters, and
# another this long after the follower leaves, closes the gap on both sides.
GAP_BEFORE_MAX_SECONDS = 4.0
GAP_AFTER_MAX_SECONDS = 4.0
# Motion of a vehicle is measured over this window around each frame, from the
# median box of MOTION_SAMPLES frames at each end (box sizes jitter).
MOTION_WINDOW_SECONDS = 1.0
MOTION_SAMPLES = 5
# Moving in depth: box height changes by at least this share per second ...
MIN_DEPTH_RATE = 0.2
# ... while moving sideways by at most this many box widths per second.
MAX_LATERAL_WIDTHS_PER_SECOND = 0.8
# A vehicle's bottom may be this much (image share) above the riders' ground
# line and still count as at their depth.
GROUND_MARGIN = 0.03
PERSON_CLASS = 0
BICYCLE_CLASS = 1

FIELDS = [
    "sequence_id", "candidate_convoy_id", "video_key", "csv_path", "cyclist_count",
    "leader", "follower", "leader_entry_frame", "follower_exit_frame",
    "vehicle_before_seconds", "vehicle_after_seconds", "gap_seconds",
    "vehicles_between", "vehicles_between_riders", "conflict_vehicles", "takes_gap", "q1", "note",
]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def to_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def read_detections(path: str) -> pl.DataFrame:
    if path.lower().endswith(".parquet"):
        data = pl.read_parquet(path)
    else:
        data = pl.read_csv(path, infer_schema_length=10_000)
    return data.select(
        pl.col("yolo-id").cast(pl.Int64, strict=False),
        pl.col("unique-id").cast(pl.Float64, strict=False).cast(pl.Int64, strict=False),
        pl.col("frame-count").cast(pl.Int64, strict=False),
        pl.col("x-center", "y-center", "width", "height").cast(pl.Float64, strict=False),
    ).drop_nulls()


def ground_y(detections: pl.DataFrame, member: dict[str, str]) -> Optional[float]:
    """Image y of the rider's ground contact (bottom of its box) when it crosses."""
    crossing = to_float(member.get("crossing_frame_exact"))
    if crossing is None:
        return None
    for class_id, column in ((BICYCLE_CLASS, "bicycle_id"), (PERSON_CLASS, "cyclist_id")):
        track_id = to_float(member.get(column))
        if track_id is None or track_id < 0:
            continue
        track = detections.filter(
            (pl.col("yolo-id") == class_id) & (pl.col("unique-id") == int(track_id))
        )
        if track.height:
            nearest = track.with_columns(
                (pl.col("frame-count") - crossing).abs().alias("distance")
            ).sort("distance").row(0, named=True)
            return nearest["y-center"] + nearest["height"] / 2
    return None


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def conflict_frames(
    vehicles: pl.DataFrame, fps: float, band: tuple[float, float], ground: float
) -> dict[int, list[int]]:
    """{frame: [vehicle ids]} where a vehicle moving in depth covers the crossing point."""
    half = max(1, int(round(MOTION_WINDOW_SECONDS * fps / 2)))
    occupied: dict[int, list[int]] = {}
    for (track_id,), track in vehicles.group_by("unique-id"):
        track = track.sort("frame-count")
        frames = track["frame-count"].to_list()
        xs, ys = track["x-center"].to_list(), track["y-center"].to_list()
        ws, hs = track["width"].to_list(), track["height"].to_list()
        for i, frame in enumerate(frames):
            left, right = xs[i] - ws[i] / 2, xs[i] + ws[i] / 2
            top, bottom = ys[i] - hs[i] / 2, ys[i] + hs[i] / 2
            if right < band[0] or left > band[1]:
                continue
            if not (top <= ground and bottom >= ground - GROUND_MARGIN):
                continue
            lo, hi = bisect_left(frames, frame - half), bisect_right(frames, frame + half)
            early = list(range(lo, min(i + 1, lo + MOTION_SAMPLES)))
            late = list(range(max(i, hi - MOTION_SAMPLES), hi))
            if not early or not late:
                continue
            seconds = (_median([frames[j] for j in late]) - _median([frames[j] for j in early])) / fps
            h0, h1 = _median([hs[j] for j in early]), _median([hs[j] for j in late])
            if seconds < MOTION_WINDOW_SECONDS / 2 or h0 <= 0 or h1 <= 0:
                continue
            depth_rate = abs(math.log(h1 / h0)) / seconds
            x0, x1 = _median([xs[j] for j in early]), _median([xs[j] for j in late])
            lateral_rate = abs(x1 - x0) / max(ws[i], 1e-3) / seconds
            if depth_rate >= MIN_DEPTH_RATE and lateral_rate <= MAX_LATERAL_WIDTHS_PER_SECOND:
                occupied.setdefault(int(frame), []).append(int(track_id))
    return occupied


def check_pair(
    leader: dict[str, str], follower: dict[str, str], occupied: dict[int, list[int]], fps: float
) -> dict[str, Any]:
    entry = to_float(leader.get("road_entry_frame")) or to_float(leader.get("crossing_frame_exact"))
    exit_ = to_float(follower.get("road_exit_frame")) or to_float(follower.get("crossing_frame_exact"))
    before = [f for f in occupied if f < entry]
    after = [f for f in occupied if f > exit_]
    between = {v for f, ids in occupied.items() if entry <= f <= exit_ for v in ids}
    # Q1 B: a vehicle passes after the leader has left and before the follower enters.
    leader_exit = to_float(leader.get("road_exit_frame")) or to_float(leader.get("crossing_frame_exact"))
    follower_entry = to_float(follower.get("road_entry_frame")) or to_float(follower.get("crossing_frame_exact"))
    between_riders = (
        {v for f, ids in occupied.items() if leader_exit < f < follower_entry for v in ids}
        if leader_exit is not None and follower_entry is not None and follower_entry > leader_exit
        else set()
    )
    vehicle_before = (entry - max(before)) / fps if before else None
    vehicle_after = (min(after) - exit_) / fps if after else None
    takes_gap = (
        vehicle_before is not None and vehicle_before <= GAP_BEFORE_MAX_SECONDS
        and vehicle_after is not None and vehicle_after <= GAP_AFTER_MAX_SECONDS
        and not between
    )
    gap = (min(after) - max(before)) / fps if before and after else None
    return {
        "leader_entry_frame": round(entry, 1),
        "follower_exit_frame": round(exit_, 1),
        "vehicle_before_seconds": "" if vehicle_before is None else round(vehicle_before, 2),
        "vehicle_after_seconds": "" if vehicle_after is None else round(vehicle_after, 2),
        "gap_seconds": "" if gap is None else round(gap, 2),
        "vehicles_between": len(between),
        "vehicles_between_riders": len(between_riders),
        "takes_gap": "yes" if takes_gap else "no",
        "q1": "A" if takes_gap else ("B" if between_riders else "unclear"),
    }


def pair_score(result: dict[str, Any]) -> tuple:
    """Q1 A pairs first, then Q1 B pairs, then the tightest gap around the two riders."""
    before = to_float(result["vehicle_before_seconds"])
    after = to_float(result["vehicle_after_seconds"])
    closeness = (before if before is not None else 99) + (after if after is not None else 99)
    order = {"A": 0, "B": 1}.get(result.get("q1", ""), 2)
    return (order, result["vehicles_between"], closeness)


def main() -> None:
    boundary_left = float(common.get_configs("boundary_left"))
    boundary_right = float(common.get_configs("boundary_right"))
    members: dict[str, list[dict[str, str]]] = {}
    for row in read_rows(MEMBER_CSV):
        members.setdefault(row["sequence_id"], []).append(row)
    candidates = read_rows(CANDIDATE_CSV)
    by_file: dict[str, list[dict[str, str]]] = {}
    for candidate in candidates:
        by_file.setdefault(candidate["csv_path"], []).append(candidate)

    rows: list[dict[str, Any]] = []
    for number, (csv_path, group) in enumerate(sorted(by_file.items()), start=1):
        try:
            detections = read_detections(csv_path)
        except Exception as error:  # noqa: BLE001 - one bad file must not stop the run
            for candidate in group:
                rows.append({**candidate, "takes_gap": "no", "q1": "unclear", "note": f"no detections: {error}"[:120]})
            continue
        vehicles = detections.filter(pl.col("yolo-id").is_in(list(VEHICLE_CLASSES)))
        for candidate in group:
            sequence = sorted(
                members.get(candidate["sequence_id"], []),
                key=lambda m: to_float(m.get("crossing_frame_exact")) or 0.0,
            )
            fps = to_float(sequence[0].get("fps")) if sequence else None
            base = {k: candidate.get(k, "") for k in ("sequence_id", "candidate_convoy_id", "video_key", "csv_path")}
            base["cyclist_count"] = len(sequence)
            if len(sequence) < 2 or not fps:
                rows.append({**base, "takes_gap": "no", "q1": "unclear", "note": "fewer than 2 members or no fps"})
                continue
            first = to_float(sequence[0].get("road_entry_frame")) or 0.0
            last = to_float(sequence[-1].get("road_exit_frame")) or first
            margin = int((max(GAP_BEFORE_MAX_SECONDS, GAP_AFTER_MAX_SECONDS) + 2) * fps)
            window = vehicles.filter(
                pl.col("frame-count").is_between(int(first) - margin, int(last) + margin)
            )
            best: Optional[dict[str, Any]] = None
            conflict_ids: set[int] = set()
            for i in range(len(sequence) - 1):
                leader, follower = sequence[i], sequence[i + 1]
                ground = ground_y(detections, leader)
                if ground is None:
                    continue
                occupied = conflict_frames(window, fps, (boundary_left, boundary_right), ground)
                conflict_ids |= {v for ids in occupied.values() for v in ids}
                result = check_pair(leader, follower, occupied, fps)
                result.update(leader=chr(ord("A") + i), follower=chr(ord("A") + i + 1))
                if best is None or pair_score(result) < pair_score(best):
                    best = result
            rows.append({**base, **(best or {"takes_gap": "no", "q1": "unclear", "note": "no leader track"}),
                         "conflict_vehicles": len(conflict_ids)})
        if number % 200 == 0:
            print(f"{number}/{len(by_file)} files, {sum(r['takes_gap'] == 'yes' for r in rows)} pass")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    passed = sum(row["takes_gap"] == "yes" for row in rows)
    q1 = [str(row.get("q1", "unclear")) for row in rows]
    print(f"{len(rows)} candidates, {passed} take the leader's gap -> {OUTPUT_CSV}")
    print({value: q1.count(value) for value in sorted(set(q1))})


if __name__ == "__main__":
    main()
