"""
Judge Q2 of the cyclist-following 2x2: do the leader and follower know each other?

Cyclist following is judged per leader-follower pair with two questions
(Shadab, 2026-11-19):

- Q1: does the follower appear to take the leader's traffic behaviour into
  consideration? (A yes, B no)
- Q2: do they appear to know each other? (A yes, B no)

Q1 A with Q2 B is cyclist following; Q1 A with Q2 A is riding as a unit;
Q1 B with Q2 A independently cautious friends; Q1 B with Q2 B incidental
co-presence. gap_check.py judges Q1 (column q1: A takes the leader's gap, B
uses a different gap) and camera_motion.py drops turning cameras (keep ==
yes in data/cyclist_camera_motion.csv). This script judges Q2 for those
candidates.
Pairs where either rider does not move relative to the scene
(rider_motion.py, both_move != yes: mostly parked bicycles seen from a
driving camera) get category "not_riding" and no Q2.

Sources for Q2:

1. The tracks of the pair (detector boxes): how long both are in view, how
   close they stay (centre distance in body heights), and how often they ride
   side by side (about the same position along the crossing, different
   depth). Companions arrive, cross and leave together; strangers meet only at
   the crossing.
2. Only with USE_MODEL: Gemma 4 12B, asked only about companionship cues (talking or looking at
   each other, riding side by side, arriving together, an adult with a child,
   matching outfits or bikes), on frames of the annotated clip that
   camera_motion.py wrote (no video download is needed): one full frame at
   the leader's crossing and crops around the two riders.

   On the 66 kept candidates (2026-11-19) 12B called every pair strangers,
   the Munich group ride too, with no cues, so it is off by default.

Rule (q2): A when the riders stay within CLOSE_HEIGHTS body heights for at
least MIN_CLOSE_FRACTION of at least MIN_TOGETHER_SECONDS in view together, or
ride side by side for at least MIN_SIDE_BY_SIDE of that time; else B. With
USE_MODEL, the model's yes or no wins over the tracks. Category: from q1 and
q2.

Output: data/cyclist_companion_check.csv, one row per candidate, and the raw
replies in data/cyclist_companion_check/raw.jsonl. Reruns skip done rows.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import ImageDraw

import common
import convoy_traffic_light_pipeline as ctl
import cyclist_following_vlm as cfv

# =============================================================================
# SETTINGS
# =============================================================================

CAMERA_CSV = Path("data/cyclist_camera_motion.csv")
OUTPUT_CSV = Path("data/cyclist_companion_check.csv")
OUTPUT_DIRECTORY = Path("data/cyclist_companion_check")
RAW_JSONL = OUTPUT_DIRECTORY / "raw.jsonl"
RIDER_CSV = Path("data/cyclist_rider_motion.csv")
MODEL_ID = ctl.MODEL_12B_ID
USE_MODEL = False

CROP_COUNT = 6
CLIP_SECONDS_BEFORE = cfv.CLIP_SECONDS_BEFORE  # camera_motion.py clips start this long before the first crossing

CLOSE_HEIGHTS = 1.5
MIN_CLOSE_FRACTION = 0.8
MIN_TOGETHER_SECONDS = 3.0
MIN_SIDE_BY_SIDE = 0.3

FIELDS = [
    "sequence_id", "city", "country", "leader", "follower", "both_move", "q1",
    "together_seconds", "median_distance_heights", "close_fraction", "side_by_side_fraction",
    "headway_seconds", "vlm_know_each_other", "vlm_confidence", "vlm_cues", "vlm_evidence",
    "q2", "category", "clip", "status",
]

CATEGORIES = {
    ("A", "A"): "riding_as_a_unit",
    ("A", "B"): "cyclist_following",
    ("B", "A"): "independently_cautious_friends",
    ("B", "B"): "incidental_co_presence",
}

PROMPT = """These images come from a dashcam video. Two cyclists are marked with boxes and letters:
{leader} crosses the road first and {follower} crosses right after. Image 1 is the full view
when {leader} crosses; the others are close-ups over time (t = seconds from {leader}'s crossing).
Other boxed letters are other riders; ignore them.

Question: do {leader} and {follower} appear to KNOW EACH OTHER (riding together as companions),
or are they strangers who just happen to cross one after the other?

Look for these cues and answer each with "yes", "no" or "unclear":
- talking: they talk to or look at each other
- side_by_side: they ride next to each other at some point (not only one behind the other)
- arrive_together: they are already together before the crossing
- leave_together: they stay together after the crossing
- adult_with_child: an adult riding with a child
- matching: matching outfits, bikes, or delivery/sports gear of the same group

Reply with one JSON object:
{{"talking": "...", "side_by_side": "...", "arrive_together": "...", "leave_together": "...",
"adult_with_child": "...", "matching": "...",
"know_each_other": "yes" | "no" | "unclear", "confidence": 0.0-1.0,
"evidence": "one sentence on what you saw"}}"""

CUES = ("talking", "side_by_side", "arrive_together", "leave_together", "adult_with_child", "matching")


# =============================================================================
# TRACKS
# =============================================================================


def pair_features(leader: dict[int, tuple], follower: dict[int, tuple], fps: float) -> dict[str, Any]:
    """How long, how close and how often side by side the pair rides while both are in view."""
    common_frames = sorted(set(leader) & set(follower))
    if not common_frames:
        return {"together_seconds": 0.0}
    distances, side = [], []
    for frame in common_frames:
        (xa, ya, wa, ha), (xb, yb, wb, hb) = leader[frame], follower[frame]
        height = max((ha + hb) / 2, 1e-6)
        distances.append(math.hypot(xa - xb, (ya + ha / 2) - (yb + hb / 2)) / height)
        # Side by side: about the same place along the crossing, different depth.
        side.append(abs(xa - xb) < 0.5 * (wa + wb) / 2 and abs((ya + ha / 2) - (yb + hb / 2)) > 0.05 * height)
    values = np.asarray(distances)
    return {
        "together_seconds": round(len(common_frames) / fps, 2),
        "median_distance_heights": round(float(np.median(values)), 2),
        "close_fraction": round(float(np.mean(values <= CLOSE_HEIGHTS)), 3),
        "side_by_side_fraction": round(float(np.mean(side)), 3),
    }


# =============================================================================
# IMAGES FROM THE ANNOTATED CLIP
# =============================================================================


def clip_images(
    clip: Path,
    pair_tracks: dict[int, dict[int, tuple]],
    first_crossing_frame: float,
    leader_frame: float,
    fps: float,
    out_dir: Path,
) -> list[Path]:
    """One full frame at the leader's crossing and CROP_COUNT crops around the pair.

    Clip time t shows detector frame first_crossing_frame + (t - CLIP_SECONDS_BEFORE) * fps.
    """
    capture = cv2.VideoCapture(str(clip))
    if not capture.isOpened():
        raise ValueError(f"cannot open {clip}")
    try:
        clip_fps = capture.get(cv2.CAP_PROP_FPS) or fps
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        def clip_index(detector_frame: float) -> int:
            seconds = CLIP_SECONDS_BEFORE + (detector_frame - first_crossing_frame) / fps
            return int(min(max(0, round(seconds * clip_fps)), frame_count - 1))

        frames = sorted({f for boxes in pair_tracks.values() for f in boxes})
        lo = max(frames[0], first_crossing_frame - CLIP_SECONDS_BEFORE * fps)
        hi = min(frames[-1], first_crossing_frame + (frame_count / clip_fps - CLIP_SECONDS_BEFORE) * fps)
        if hi <= lo:
            raise ValueError("the pair is not in view during the clip")
        wanted = [leader_frame] + [lo + (hi - lo) * i / max(1, CROP_COUNT - 1) for i in range(CROP_COUNT)]
        left, top, right, bottom = cfv.crop_region(pair_tracks, int(lo), int(hi))
        out_dir.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        for position, detector_frame in enumerate(wanted):
            capture.set(cv2.CAP_PROP_POS_FRAMES, clip_index(detector_frame))
            ok, frame = capture.read()
            if not ok or frame is None:
                raise ValueError("cannot read a clip frame")
            image = ctl.to_pil(frame)
            relative = (detector_frame - leader_frame) / fps
            if position == 0:
                image.thumbnail((1280, 1280))
            else:
                w, h = image.size
                image = image.crop((int(left * w), int(top * h), int(right * w), int(bottom * h)))
                draw = ImageDraw.Draw(image)
                caption_font = ctl.font(max(14, image.width // 30))
                draw.rectangle([0, 0, image.width, caption_font.size + 10], fill=(0, 0, 0))
                draw.text((6, 3), f"t = {relative:+.1f} s", fill=(255, 255, 255), font=caption_font)
            path = out_dir / f"{position:02d}.jpg"
            image.save(path, quality=90)
            paths.append(path)
        return paths
    finally:
        capture.release()


# =============================================================================
# ANSWER
# =============================================================================


def parse(raw: str) -> dict[str, Any]:
    start, end = raw.find("{"), raw.rfind("}")
    try:
        data = json.loads(raw[start:end + 1]) if start >= 0 and end > start else {}
    except json.JSONDecodeError:
        data = {}
    know = cfv.answer_value(data.get("know_each_other"))
    if know not in ("yes", "no"):
        know = "unclear"
    try:
        confidence = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    cues = [cue for cue in CUES if cfv.answer_value(data.get(cue)) == "yes"]
    return {
        "vlm_know_each_other": know,
        "vlm_confidence": round(confidence, 2),
        "vlm_cues": ";".join(cues),
        "vlm_evidence": str(data.get("evidence", ""))[:300],
    }


def decide_q2(row: dict[str, Any]) -> str:
    if USE_MODEL and row.get("vlm_know_each_other") in ("yes", "no"):
        return "A" if row["vlm_know_each_other"] == "yes" else "B"
    together = float(row.get("together_seconds") or 0.0)
    close = float(row.get("close_fraction") or 0.0)
    side = float(row.get("side_by_side_fraction") or 0.0)
    if together >= MIN_TOGETHER_SECONDS and close >= MIN_CLOSE_FRACTION:
        return "A"
    if together > 0 and side >= MIN_SIDE_BY_SIDE:
        return "A"
    return "B"


# =============================================================================
# MAIN
# =============================================================================


def write_rows(rows: dict[str, dict[str, Any]]) -> None:
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT_CSV.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows.values())
    temporary.replace(OUTPUT_CSV)


def main() -> None:
    cfv.ONLY_STRICT = False
    cfv.GAP_Q1 = ("A", "B")
    q1_of = {r["sequence_id"]: r.get("q1", "") for r in cfv.read_rows(cfv.GAP_CSV)}
    kept = {r["sequence_id"]: r for r in cfv.read_rows(CAMERA_CSV) if r.get("keep") == "yes"}
    sequences = [s for s in cfv.load_sequences() if s["sequence_id"] in kept]
    mapping = ctl.load_mapping_entries(ctl.MAPPING_CSV)
    rows = {r["sequence_id"]: r for r in cfv.read_rows(OUTPUT_CSV)} if OUTPUT_CSV.is_file() else {}
    todo = [s for s in sequences if s["sequence_id"] not in rows]
    print(f"{len(sequences)} candidates (Q1 A or B, camera not turning), {len(rows)} done, {len(todo)} to check")
    if not todo:
        return

    moving = {r["sequence_id"]: r.get("both_move", "unknown") for r in cfv.read_rows(RIDER_CSV)}
    model, processor = cfv.load_model(MODEL_ID) if USE_MODEL else (None, None)
    try:
        for sequence in todo:
            sequence_id = sequence["sequence_id"]
            found = kept[sequence_id]
            leader_letter, follower_letter = found.get("leader") or "A", found.get("follower") or "B"
            timing = cfv.sequence_timing(sequence)
            entry = mapping.get((str(sequence.get("mapping_id", "")), timing["video_id"]))
            row: dict[str, Any] = {
                "sequence_id": sequence_id,
                "city": getattr(entry, "city", ""),
                "country": getattr(entry, "country", ""),
                "leader": leader_letter,
                "follower": follower_letter,
                "both_move": moving.get(sequence_id, "unknown"),
                "q1": q1_of.get(sequence_id, "A"),
                "clip": found.get("clip", ""),
            }
            try:
                tracks = cfv.load_tracks(Path(sequence["csv_path"]), sequence["members"])
                lead, follow = ord(leader_letter) - ord("A"), ord(follower_letter) - ord("A")
                pair = {lead: tracks.get(lead, {}), follow: tracks.get(follow, {})}
                fps = timing["fps"]
                row.update(pair_features(pair[lead], pair[follow], fps))
                crossings = [cfv.to_float(m.get("crossing_frame_exact")) for m in sequence["members"]]
                row["headway_seconds"] = (
                    round((crossings[follow] - crossings[lead]) / fps, 2)
                    if None not in (crossings[lead], crossings[follow]) else ""
                )
                if USE_MODEL:
                    first_crossing = min(c for c in crossings if c is not None)
                    images = clip_images(Path(found["clip"]), pair, first_crossing, timing["leader_frame"],
                                         fps, OUTPUT_DIRECTORY / cfv.safe_name(sequence_id))
                    raw = cfv.ask(model, processor, images,
                                  PROMPT.format(leader=leader_letter, follower=follower_letter))
                    RAW_JSONL.parent.mkdir(parents=True, exist_ok=True)
                    with RAW_JSONL.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps({"sequence_id": sequence_id, "raw": raw}, ensure_ascii=False) + "\n")
                    row.update(parse(raw))
                row["status"] = "ok"
            except Exception as error:  # noqa: BLE001 - one bad candidate must not stop the run
                row.update(status=f"error: {error}"[:200])
            if row["both_move"] != "yes":
                row.update(q1="none", q2="", category="not_riding")
            else:
                row["q2"] = decide_q2(row)
                row["category"] = CATEGORIES.get((row["q1"], row["q2"]), "unclear")
            rows[sequence_id] = row
            write_rows(rows)
            print(f"  {sequence_id}: {row['category']} (vlm {row.get('vlm_know_each_other', '')}, "
                  f"together {row.get('together_seconds', '')} s, close {row.get('close_fraction', '')})")
    finally:
        if model is not None:
            ctl.release_model(model, processor)

    categories = [str(r.get("category", "")) for r in rows.values()]
    print({c: categories.count(c) for c in sorted(set(categories))})


if __name__ == "__main__":
    common.get_configs("mapping")  # fail early when the config is missing
    main()
