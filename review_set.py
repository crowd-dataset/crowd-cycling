"""
Build a blind set of clips for human reviewers to check cyclist following.

Reviewers answer two questions per leader-follower pair (Shadab, 2026-11-19):
Q1, does the follower take the leader's traffic behaviour into consideration
(A yes, B no), and Q2, do the riders appear to know each other (A yes, B no).
Cyclist following is Q1 A with Q2 B; Q1 A with Q2 A is riding as a unit,
Q1 B with Q2 A independently cautious friends, Q1 B with Q2 B incidental
co-presence. The pipeline only judges Q1: its answer is A for a candidate that
passes gap_check.py (the follower rides through the leader's gap in traffic)
and camera_motion.py (the camera does not turn). This script mixes such clips
with B clips, so a reviewer cannot tell the pipeline's answer from the set:

- Q1 A: up to N_YES candidates with keep == yes in data/cyclist_camera_motion.csv
- Q1 B, turning camera: up to N_TURNING candidates that passed the gap check but
  were dropped for a turning camera
- Q1 B, no gap: up to N_NO_GAP candidates that failed the gap check (those that
  passed analysis.py's strict crossing checks first, so they show real
  crossings)

Clips are shuffled and named clip_01.mp4, clip_02.mp4, ... (H.264, CLIP_WIDTH
wide). Boxes carry letters (A crossed first, then B, ...).

Outputs (data/review_set/, copy to the repo's clips/ folder to share):
- reviewer/clip_NN.mp4, reviewer/review_form.csv, reviewer/README.md: the
  folder to give reviewers (no pipeline answers in it), with the
  2x2 instructions
- review_key.csv: the pipeline's Q1 answer and why, per clip (keep it from the
  reviewers until they are done)

``python review_set.py kept`` instead makes a blind set of every pair kept by
the camera check (data/cyclist_companion_check.csv) from camera_motion.py's
clips, with the pipeline's Q1, Q2 and category in data/review_set_kept/
review_key.csv.

Candidates whose video cannot be read are skipped and replaced from the same
group when more are available.
"""

from __future__ import annotations

import csv
import random
import shutil
import subprocess
from pathlib import Path
from typing import Any

import common
import convoy_traffic_light_pipeline as ctl
import cyclist_following_vlm as cfv
from utils import source_video

# =============================================================================
# SETTINGS
# =============================================================================

CAMERA_CSV = Path("data/cyclist_camera_motion.csv")
OUTPUT_DIRECTORY = Path("data/review_set")
REVIEWER_DIRECTORY = OUTPUT_DIRECTORY / "reviewer"
KEY_CSV = OUTPUT_DIRECTORY / "review_key.csv"
WORK_DIRECTORY = OUTPUT_DIRECTORY / "work"

N_YES = 30
N_TURNING = 15
N_NO_GAP = 15
SEED = 20261118
CLIP_WIDTH = 960
TITLE_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
KEPT_MAPPING_CSV = Path("mapping-2026-10-28.csv")  # crowd-city's mapping, which the detector files come from

KEY_FIELDS = [
    "clip", "pipeline_q1", "reason", "sequence_id", "city", "country", "cyclist_count", "leader",
    "follower", "gap_seconds", "camera", "passed_strict_checks",
]
FORM_FIELDS = ["clip", "leader", "follower", "q1_follower_considers_leader", "q2_know_each_other", "notes"]

README = """# Cyclist following: review clips

Please watch each clip and fill in `review_form.csv`, one row per clip.

Riders are boxed and labelled A, B, C, ... in the order they cross. The time at
the top of the clip is relative to A's crossing.

## For each clip

1. Pick the **leader** (the rider who goes first) and the **follower** (the
   rider behind them), by letter. If a clip shows more than one such pair, add
   a row per pair with the same clip name.
   - If there is no pair of riders crossing one after the other (parked bikes,
     riders not crossing, a box on something else), write `none` in
     `leader` and leave the rest empty.
2. **Q1. The leader's traffic behaviour.** Answer `A`, `B` or `unsure`:
   - **A**: the follower appears to take the leader's traffic behaviour into
     consideration. Examples: the follower goes when the leader goes, goes
     through the same gap in traffic right behind the leader, takes the
     leader's path, or waits while the leader waits.
   - **B**: the follower appears NOT to take it into consideration. The
     follower decides on their own (for example everyone goes because the
     light turns green, or the follower picks a different moment or gap).
3. **Q2. The relationship between the riders.** Answer `A`, `B` or `unsure`:
   - **A**: they appear to know each other (they talk, ride side by side,
     arrive and leave together, wait for each other, an adult with a child).
   - **B**: they appear NOT to know each other (strangers who happen to be
     there at the same time).
4. **notes**: anything else, for example what you based your answers on.

## What the answers mean

|                      | Q2 A: know each other            | Q2 B: do not know each other |
|----------------------|----------------------------------|------------------------------|
| **Q1 A: follower considers leader** | Riding as a unit                 | **Cyclist following**        |
| **Q1 B: follower does not**         | Independently cautious friends   | Incidental co-presence       |

You do not need to fill in the category; it follows from Q1 and Q2.

Please judge each clip on its own; the clips are in random order.
"""


# =============================================================================
# MAIN
# =============================================================================


def pick(rows: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """All rows in random order: the first ones are used, the rest are spares."""
    rows = list(rows)
    rng.shuffle(rows)
    return rows


def h264(source: Path, target: Path, title: str = "") -> bool:
    """Re-encode to H.264; ``title`` (city, country) replaces the clip's own place label in the top bar."""
    target.parent.mkdir(parents=True, exist_ok=True)
    video_filter = f"scale={CLIP_WIDTH}:-2"
    title_file = target.with_suffix(".txt")
    if title:
        # ffmpeg 6.1's drawtext drops one glyph at the end per extra UTF-8 byte (München, German): pad with spaces
        title = title.replace("%", "")
        title_file.write_text(title + " " * (len(title.encode("utf-8")) - len(title)), encoding="utf-8")
        video_filter += (f",drawbox=x=0:y=0:w=32:h=26:color=black:t=fill,drawtext=fontfile={TITLE_FONT}"
                         f":textfile={title_file}:fontcolor=white:fontsize=18:x=w-tw-30:y=5")
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
         "-vf", video_filter, "-an", "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)],
        timeout=600,
    )
    title_file.unlink(missing_ok=True)
    return result.returncode == 0 and target.is_file() and target.stat().st_size > 1000


def main() -> None:
    rng = random.Random(SEED)
    gap = {r["sequence_id"]: r for r in cfv.read_rows(cfv.GAP_CSV)}
    camera = {r["sequence_id"]: r for r in cfv.read_rows(CAMERA_CSV)}
    strict = {r.get("candidate_convoy_id") for r in cfv.read_rows(cfv.CONFIRMED_SEQUENCE_CSV)}

    # Every candidate sequence, not only those that passed the gap check.
    cfv.GAP_CSV = Path("data/__no_gap_filter__.csv")
    sequences = {s["sequence_id"]: s for s in cfv.load_sequences()}

    yes = [dict(r, pipeline_q1="A", reason="takes_gap_camera_ok") for r in camera.values()
           if r.get("keep") == "yes" and r.get("q1", "A") == "A"]
    turning = [dict(r, pipeline_q1="B", reason="camera_turning") for r in camera.values()
               if r.get("camera") == "turning" and r.get("q1", "A") == "A"]
    no_gap = [
        dict(r, pipeline_q1="B", reason="no_gap_in_traffic")
        for r in gap.values()
        if r.get("takes_gap") == "no" and r.get("candidate_convoy_id") in strict and r["sequence_id"] in sequences
    ]
    groups = [(pick(yes, rng), N_YES), (pick(turning, rng), N_TURNING), (pick(no_gap, rng), N_NO_GAP)]
    print(f"available: {len(yes)} yes, {len(turning)} turning, {len(no_gap)} no gap")

    mapping = ctl.load_mapping_entries(ctl.MAPPING_CSV)
    provider = ctl.build_video_provider()
    video_cache: dict[str, Path] = {}
    chosen: list[dict[str, Any]] = []
    for rows, count in groups:
        made = 0
        for row in rows:
            if made >= count:
                break
            sequence = sequences.get(row["sequence_id"])
            if sequence is None:
                continue
            work = WORK_DIRECTORY / cfv.safe_name(row["sequence_id"])
            raw_clip = work / "following.mp4"
            existing = Path(row.get("clip") or "")
            downloaded: set[Path] = set()
            video_id = None
            try:
                timing = cfv.sequence_timing(sequence)
                video_id = timing["video_id"]
                entry = mapping.get((str(sequence.get("mapping_id", "")), timing["video_id"]))
                row["city"] = getattr(entry, "city", "")
                row["country"] = getattr(entry, "country", "")
                if existing.is_file():
                    raw_clip = existing  # written by camera_motion.py
                else:
                    video, timing = cfv.decodable_video(provider, video_cache, timing, work, downloaded)
                    tracks = cfv.load_tracks(Path(sequence["csv_path"]), sequence["members"])
                    if not cfv.write_clip(video, tracks, timing, raw_clip, f"{row['city']}, {row['country']}"):
                        raise ValueError("no clip written")
                h264_clip = work / "clip_h264.mp4"
                if not h264(raw_clip, h264_clip):
                    raise ValueError("H.264 re-encode failed")
            except Exception as error:  # noqa: BLE001 - skip and take a spare
                print(f"  skip {row['sequence_id']}: {error}")
                continue
            finally:
                for path in downloaded:
                    path.unlink(missing_ok=True)
                video_cache.pop(video_id, None)
                (work / "source_cut.mp4").unlink(missing_ok=True)
            row.update(
                h264=h264_clip,
                cyclist_count=len(sequence["members"]),
                passed_strict_checks="yes" if sequence.get("candidate_convoy_id") in strict else "no",
                camera=row.get("camera", camera.get(row["sequence_id"], {}).get("camera", "")),
            )
            chosen.append(row)
            made += 1
            print(f"  Q1 {row['pipeline_q1']} ({row['reason']}): {row['sequence_id']}")
        print(f"made {made} of {count}")

    rng.shuffle(chosen)
    if REVIEWER_DIRECTORY.exists():
        shutil.rmtree(REVIEWER_DIRECTORY)
    REVIEWER_DIRECTORY.mkdir(parents=True)
    keys = []
    for number, row in enumerate(chosen, start=1):
        name = f"clip_{number:02d}.mp4"
        shutil.copy2(row["h264"], REVIEWER_DIRECTORY / name)
        keys.append({**row, "clip": name})
    with KEY_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=KEY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(keys)
    with (REVIEWER_DIRECTORY / "review_form.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FORM_FIELDS)
        writer.writeheader()
        writer.writerows({"clip": k["clip"]} for k in keys)
    (REVIEWER_DIRECTORY / "README.md").write_text(README, encoding="utf-8")
    print(f"{len(keys)} clips -> {REVIEWER_DIRECTORY}, key -> {KEY_CSV}")


COMPANION_CSV = Path("data/cyclist_companion_check.csv")
KEPT_DIRECTORY = Path("data/review_set_kept")
KEPT_KEY_FIELDS = [
    "clip", "pipeline_q1", "pipeline_q2", "pipeline_category", "both_move", "sequence_id", "city", "country",
    "leader", "follower", "together_seconds", "median_distance_heights", "close_fraction",
    "side_by_side_fraction", "headway_seconds",
]


def kept_set() -> None:
    """Blind clips of every pair kept by the camera check (rows of COMPANION_CSV).

    The clips written by camera_motion.py are re-encoded, shuffled and named
    clip_001.mp4, ...; the pipeline's Q1, Q2 and category go to the key only.
    """
    rng = random.Random(SEED)
    rows = cfv.read_rows(COMPANION_CSV)
    rng.shuffle(rows)
    mapping = ctl.load_mapping_entries(KEPT_MAPPING_CSV)
    cfv.GAP_CSV = Path("data/__no_gap_filter__.csv")
    sequences = {s["sequence_id"]: s for s in cfv.load_sequences()}
    reviewer = KEPT_DIRECTORY / "reviewer"
    if reviewer.exists():
        shutil.rmtree(reviewer)
    reviewer.mkdir(parents=True)
    keys = []
    for row in rows:
        source = Path(row.get("clip") or "")
        if not source.is_file():
            source = cm_clip(row["sequence_id"])
        sequence = sequences.get(row["sequence_id"])
        if sequence is not None and not row.get("city"):
            entry = mapping.get((str(sequence.get("mapping_id", "")), cfv.sequence_timing(sequence)["video_id"]))
            row["city"], row["country"] = getattr(entry, "city", ""), getattr(entry, "country", "")
        title = ", ".join(part for part in (row.get("city"), row.get("country")) if part)
        name = f"clip_{len(keys) + 1:03d}.mp4"
        if not source.is_file() or not h264(source, reviewer / name, title):
            print(f"  skip {row['sequence_id']}: no clip")
            continue
        keys.append({**row, "clip": name, "pipeline_q1": row.get("q1", ""), "pipeline_q2": row.get("q2", ""),
                     "pipeline_category": row.get("category", "")})
    with (KEPT_DIRECTORY / "review_key.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=KEPT_KEY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(keys)
    with (reviewer / "review_form.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FORM_FIELDS)
        writer.writeheader()
        writer.writerows({"clip": k["clip"]} for k in keys)
    (reviewer / "README.md").write_text(README, encoding="utf-8")
    print(f"{len(keys)} of {len(rows)} clips -> {reviewer}, key -> {KEPT_DIRECTORY / 'review_key.csv'}")


def cm_clip(sequence_id: str) -> Path:
    return Path("data/cyclist_camera_motion") / cfv.safe_name(sequence_id) / "following.mp4"


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["kept"]:
        kept_set()
        sys.exit(0)
    common.get_configs("mapping")  # fail early when the config is missing
    source_video.video_is_usable = cfv.video_is_usable
    main()
