"""
Check candidate cyclist-following events with a vision-language model.

The aim is to show that the behaviour exists. Cyclist following is a
leader-follower relationship, as in pedestrian following: a leader crosses and
the follower's crossing depends on the leader. The evidence used here is that
the follower takes the leader's gap: it rides into the road through the same
opening in traffic, along the same path, right behind the leader, without
choosing its own moment. Any crossing counts (on red, through a traffic gap,
mid-block). Not following: riders who all start because the light turns green
or traffic stops for them (a common cause), and riders one behind another in a
stream with no traffic to find a gap in (Shadab, 2026-11-18; this replaces the
2026-11-17 rule that bike-lane streams count).

``analysis.py`` finds candidates from box tracks alone (two or more cyclists
crossing in the same direction within a few seconds). Box tracks cannot tell
whether the second cyclist takes the leader's gap. This stage looks at the
video and keeps only the clear cases, each with an annotated clip as evidence.

Inputs
------
- data/cyclist_crossing_sequences.csv and data/cyclist_crossing_sequence_members.csv
  (written by analysis.py)
- the detector CSV of each sequence (``csv_path``), to draw the members' boxes
- the source videos (configured ``videos``; downloaded when missing)

Processing, per sequence
------------------------
1. Read frames from a few seconds before the first member enters the road
   until shortly after the last one leaves it. Videos OpenCV cannot decode
   (AV1) are cut to that window and re-encoded to H.264 with ffmpeg first.
2. Draw each member's box with a letter (A = first to cross, B = next, ...).
   The model sees one full frame for context and a series of crops around
   the members, with the time relative to A's crossing on every image.
3. Gemma 4 12B answers fixed questions and gives a verdict. It was the best
   of E4B, Qwen3-VL-8B and 12B on hand-labelled candidates
   (following_model_test.py, Shadab, 2026-11-17). Set SECOND_MODEL_ID to send
   unclear or low-confidence answers to a second model.
4. Kept sequences (``verdict == "following"``) get an annotated clip.

Outputs (data/cyclist_following_vlm/)
-------------------------------------
- following_results.csv: one row per sequence with the answers and verdict
- following_raw.jsonl: the model's raw replies, for audit
- <sequence>/images/*.jpg: what the model saw
- <sequence>/following.mp4: annotated clip, for kept sequences only

Reruns skip sequences already in following_results.csv.

No command line parser is used: settings are the constants below and the
project config (common.py), as in convoy_traffic_light_pipeline.py, whose model
and video helpers this script reuses.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import polars as pl
from PIL import Image, ImageDraw

import common
import convoy_traffic_light_pipeline as ctl
from utils import source_video


# =============================================================================
# SETTINGS
# =============================================================================

# "sequences": convoys that passed analysis.py's strict crossing checks.
# "candidates": every candidate convoy before those checks (more cases, and the
# model then does the checking; the strict result is kept for comparison).
INPUT_STAGE = "candidates"
CONFIRMED_SEQUENCE_CSV = Path("data/cyclist_crossing_sequences.csv")
if INPUT_STAGE == "candidates":
    SEQUENCE_CSV = Path("data/cyclist_convoy_candidates.csv")
    MEMBER_CSV = Path("data/cyclist_convoy_candidate_members.csv")
    OUTPUT_DIRECTORY = Path("data/cyclist_following_vlm_candidates")
else:
    SEQUENCE_CSV = CONFIRMED_SEQUENCE_CSV
    MEMBER_CSV = Path("data/cyclist_crossing_sequence_members.csv")
    OUTPUT_DIRECTORY = Path("data/cyclist_following_vlm")
# Written by gap_check.py: when present, only candidates whose follower takes
# the leader's gap in traffic are checked (and, with ONLY_STRICT, only those that
# also pass analysis.py's strict checks, which catch parked bicycles swept across
# the image by a turning camera).
GAP_CSV = Path("data/cyclist_gap_candidates.csv")
ONLY_STRICT = True
# Which gap_check.py Q1 answers to load (A: follower takes the leader's gap;
# B: follower demonstrably uses a different gap).
GAP_Q1 = ("A",)
if GAP_CSV.is_file():
    OUTPUT_DIRECTORY = Path("data/cyclist_following_gap")
RESULT_CSV = OUTPUT_DIRECTORY / "following_results.csv"
RAW_JSONL = OUTPUT_DIRECTORY / "following_raw.jsonl"

FIRST_MODEL_ID = ctl.MODEL_12B_ID
# None: no second pass. Otherwise a first-pass answer below this confidence,
# or "unclear", goes to this model.
SECOND_MODEL_ID: Optional[str] = None
SECOND_PASS_BELOW_CONFIDENCE = 0.6

# Frame window around the sequence, in seconds.
SECONDS_BEFORE_FIRST_ENTRY = 4.0
SECONDS_AFTER_LAST_EXIT = 2.0
CROP_FRAME_COUNT = 8
# Crop around all members' boxes over the window: expand the union box by this
# factor, and never crop smaller than this share of the frame.
CROP_EXPANSION = 1.6
CROP_MIN_FRACTION = 0.35
IMAGE_TOKEN_BUDGET = 280
# Qwen-VL: largest image area in pixels (640 x 640 is about 400 image tokens).
QWEN_MAX_IMAGE_PIXELS = 640 * 640
# Memory left to other jobs on unified-memory machines (GiB).
UNIFIED_MEMORY_RESERVE_GIB = 24
MAX_NEW_TOKENS = 512

CLIP_SECONDS_BEFORE = 5.0
CLIP_SECONDS_AFTER = 4.0
CLIP_MAX_WIDTH = 1280
# Seconds of margin around the window when an undecodable video is cut with ffmpeg.
CUT_MARGIN_SECONDS = 1.0

MEMBER_COLOURS = [
    (230, 40, 40),
    (40, 110, 240),
    (30, 170, 60),
    (230, 150, 20),
    (170, 60, 200),
    (20, 180, 190),
]

DETECTOR_FRAME_COUNT_BASE = ctl.DETECTOR_FRAME_COUNT_BASE
PERSON_CLASS = 0
BICYCLE_CLASS = 1

RESULT_FIELDS = [
    "sequence_id",
    "mapping_id",
    "source_video_id",
    "city",
    "country",
    "direction",
    "cyclist_count",
    "first_crossing_video_seconds",
    "last_crossing_video_seconds",
    "max_headway_seconds",
    "passed_strict_checks",
    "model_id",
    "member_states",
    "member_crosses",
    "riders_crossing",
    "camera_turning",
    "riding_together",
    "cross_traffic",
    "signal_start",
    "leader",
    "follower",
    "follower_takes_leaders_gap",
    "verdict",
    "confidence",
    "evidence",
    "status",
    "clip",
]

SYSTEM_PROMPT = (
    "You review dashcam footage for a traffic study. You answer only from what "
    "is visible in the images and reply with one JSON object and nothing else."
)


# =============================================================================
# INPUT
# =============================================================================


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def to_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def load_sequences() -> list[dict[str, Any]]:
    """Return sequences with their members, ordered by crossing time."""
    members: dict[str, list[dict[str, str]]] = {}
    for row in read_rows(MEMBER_CSV):
        members.setdefault(row["sequence_id"], []).append(row)

    gap = (
        {r["sequence_id"]: r for r in read_rows(GAP_CSV)
         if r.get("q1", "A" if r.get("takes_gap") == "yes" else "") in GAP_Q1}
        if GAP_CSV.is_file()
        else None
    )
    strict = (
        {r.get("candidate_convoy_id") for r in read_rows(CONFIRMED_SEQUENCE_CSV)}
        if ONLY_STRICT and gap is not None and CONFIRMED_SEQUENCE_CSV.is_file()
        else None
    )
    sequences = []
    for row in read_rows(SEQUENCE_CSV):
        if gap is not None and row["sequence_id"] not in gap:
            continue
        if strict is not None and row.get("candidate_convoy_id") not in strict:
            continue
        rows = members.get(row["sequence_id"], [])
        if len(rows) < 2:
            continue
        rows.sort(key=lambda m: to_float(m.get("crossing_time_seconds")) or 0.0)
        sequences.append({**row, "members": rows})
    return sequences


def load_tracks(csv_path: Path, members: list[dict[str, str]]) -> dict[int, dict[int, tuple]]:
    """Return {member index: {frame: (x, y, w, h)}} using the person track.

    The bicycle track fills frames where the person track is missing.
    Coordinates are normalised to the image size, as in the detector CSV.
    """
    if not csv_path.is_file():
        # Detector files copied from another machine: look them up by name.
        for root in common.get_configs("data"):
            matches = list(Path(root).rglob(csv_path.name))
            if matches:
                csv_path = matches[0]
                break
    if csv_path.suffix.lower() == ".parquet":
        data = pl.read_parquet(csv_path)
    else:
        data = pl.read_csv(csv_path, infer_schema_length=0)
    data = data.select(
        ["yolo-id", "unique-id", "frame-count", "x-center", "y-center", "width", "height"]
    ).with_columns(pl.all().cast(pl.Float64, strict=False))

    tracks: dict[int, dict[int, tuple]] = {}
    for index, member in enumerate(members):
        boxes: dict[int, tuple] = {}
        for class_id, track_id in (
            (BICYCLE_CLASS, member.get("bicycle_id")),
            (PERSON_CLASS, member.get("cyclist_id")),
        ):
            track = to_float(track_id)
            if track is None or track < 0:
                continue
            rows = data.filter(
                (pl.col("yolo-id") == class_id) & (pl.col("unique-id") == track)
            ).iter_rows()
            for _, _, frame, x, y, w, h in rows:
                if None not in (frame, x, y, w, h):
                    # Person boxes overwrite bicycle boxes for the same frame.
                    boxes[int(frame)] = (x, y, w, h)
        tracks[index] = boxes
    return tracks


# =============================================================================
# IMAGES
# =============================================================================


def letter(index: int) -> str:
    return chr(ord("A") + index)


def box_at(boxes: dict[int, tuple], frame: int, max_gap: int) -> Optional[tuple]:
    if frame in boxes:
        return boxes[frame]
    for offset in range(1, max_gap + 1):
        for candidate in (frame - offset, frame + offset):
            if candidate in boxes:
                return boxes[candidate]
    return None


def draw_members(
    image: Image.Image,
    tracks: dict[int, dict[int, tuple]],
    detector_frame: int,
    max_gap: int,
    caption: str,
    labels: Optional[dict[int, str]] = None,
) -> Image.Image:
    """Draw each member's box, labelled with ``labels[index]`` (default A, B, C, ...)."""
    image = image.copy()
    draw = ImageDraw.Draw(image)
    width, height = image.size
    line = max(2, width // 400)
    label_font = ctl.font(max(16, width // 45))
    for index, boxes in tracks.items():
        box = box_at(boxes, detector_frame, max_gap)
        if box is None:
            continue
        x, y, w, h = box
        left, top = (x - w / 2) * width, (y - h / 2) * height
        right, bottom = (x + w / 2) * width, (y + h / 2) * height
        colour = MEMBER_COLOURS[index % len(MEMBER_COLOURS)]
        draw.rectangle([left, top, right, bottom], outline=colour, width=line)
        draw.text((left, max(0, top - label_font.size - 4)), (labels or {}).get(index, letter(index)),
                  fill=colour, font=label_font)
    caption_font = ctl.font(max(16, width // 50))
    draw.rectangle([0, 0, width, caption_font.size + 12], fill=(0, 0, 0))
    draw.text((8, 4), caption, fill=(255, 255, 255), font=caption_font)
    return image


def crop_region(tracks: dict[int, dict[int, tuple]], first: int, last: int) -> tuple[float, float, float, float]:
    """Normalised (left, top, right, bottom) around all members in the window."""
    lefts, tops, rights, bottoms = [], [], [], []
    for boxes in tracks.values():
        for frame, (x, y, w, h) in boxes.items():
            if first <= frame <= last:
                lefts.append(x - w / 2)
                tops.append(y - h / 2)
                rights.append(x + w / 2)
                bottoms.append(y + h / 2)
    if not lefts:
        return 0.0, 0.0, 1.0, 1.0
    cx, cy = (min(lefts) + max(rights)) / 2, (min(tops) + max(bottoms)) / 2
    half_w = max((max(rights) - min(lefts)) * CROP_EXPANSION, CROP_MIN_FRACTION) / 2
    half_h = max((max(bottoms) - min(tops)) * CROP_EXPANSION, CROP_MIN_FRACTION) / 2
    left, right = max(0.0, cx - half_w), min(1.0, cx + half_w)
    top, bottom = max(0.0, cy - half_h), min(1.0, cy + half_h)
    return left, top, right, bottom


def sequence_timing(sequence: dict[str, Any]) -> dict[str, float]:
    """Detector frames and video seconds of the window and of A's crossing."""
    video_id, segment_start, fps = ctl.parse_video_key(sequence["video_key"])
    members = sequence["members"]
    entries = [to_float(m.get("road_entry_frame")) for m in members]
    exits = [to_float(m.get("road_exit_frame")) for m in members]
    crossings = [to_float(m.get("crossing_frame_exact")) for m in members]
    first_entry = min(f for f in entries + crossings if f is not None)
    last_exit = max(f for f in exits + crossings if f is not None)
    leader_crossing = crossings[0] if crossings[0] is not None else first_entry

    def video_seconds(frame: float) -> float:
        return segment_start + (frame - DETECTOR_FRAME_COUNT_BASE) / fps

    return {
        "fps": fps,
        "video_id": video_id,
        "first_frame": max(DETECTOR_FRAME_COUNT_BASE, first_entry - SECONDS_BEFORE_FIRST_ENTRY * fps),
        "last_frame": last_exit + SECONDS_AFTER_LAST_EXIT * fps,
        "leader_frame": leader_crossing,
        "leader_seconds": video_seconds(leader_crossing),
        "first_crossing_seconds": video_seconds(min(c for c in crossings if c is not None)),
        "last_crossing_seconds": video_seconds(max(c for c in crossings if c is not None)),
        "segment_start": segment_start,
    }


def build_images(
    sequence: dict[str, Any],
    video: Path,
    tracks: dict[int, dict[int, tuple]],
    timing: dict[str, float],
    out_dir: Path,
) -> list[Path]:
    fps = timing["fps"]
    first, last = timing["first_frame"], timing["last_frame"]
    step = (last - first) / max(1, CROP_FRAME_COUNT - 1)
    detector_frames = [int(round(first + i * step)) for i in range(CROP_FRAME_COUNT)]
    leader = int(round(timing["leader_frame"]))

    def video_seconds(frame: float) -> float:
        return timing["segment_start"] + (frame - DETECTOR_FRAME_COUNT_BASE) / fps

    wanted = [leader] + detector_frames
    # A window that runs past the end of the video reads its last frames instead.
    capture = cv2.VideoCapture(str(video))
    try:
        video_fps = capture.get(cv2.CAP_PROP_FPS) or fps
        duration = capture.get(cv2.CAP_PROP_FRAME_COUNT) / video_fps
    finally:
        capture.release()
    times = [video_seconds(f) for f in wanted]
    if duration > 0:
        times = [min(t, duration - 2.0 / video_fps) for t in times]
    frames, accepted = ctl.read_frames_at_times(video, times)
    if len(frames) != len(wanted):
        raise ValueError(f"read {len(frames)} of {len(wanted)} frames")
    del accepted

    max_gap = max(1, int(round(0.3 * fps)))
    left, top, right, bottom = crop_region(tracks, int(first), int(last))
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for position, (frame_number, frame) in enumerate(zip(wanted, frames)):
        relative = (frame_number - timing["leader_frame"]) / fps
        if position == 0:
            caption = "Full view at A's crossing (t = 0.0 s)"
            image = draw_members(ctl.to_pil(frame), tracks, frame_number, max_gap, caption)
            image.thumbnail((1280, 1280))
        else:
            caption = f"{position}/{CROP_FRAME_COUNT}  t = {relative:+.1f} s"
            full = ctl.to_pil(frame)
            image = draw_members(full, tracks, frame_number, max_gap, "")
            w, h = image.size
            image = image.crop((int(left * w), int(top * h), int(right * w), int(bottom * h)))
            draw = ImageDraw.Draw(image)
            caption_font = ctl.font(max(14, image.width // 30))
            draw.rectangle([0, 0, image.width, caption_font.size + 10], fill=(0, 0, 0))
            draw.text((6, 3), caption, fill=(255, 255, 255), font=caption_font)
        path = out_dir / f"{position:02d}.jpg"
        image.save(path, quality=90)
        paths.append(path)
    return paths


# =============================================================================
# MODEL
# =============================================================================


MEMBER_STATES = ("riding", "parked_bicycle", "walking_or_standing", "no_person", "unclear")


def prompt_for(sequence: dict[str, Any]) -> str:
    count = len(sequence["members"])
    letters = [letter(i) for i in range(count)]
    member_example = ", ".join(
        f'"{name}": {{"state": "...", "crosses_in_front": "..."}}' for name in letters
    )
    return f"""The images come from a camera on a car or bicycle. The first image is the
full view at one moment (t = 0). The next {CROP_FRAME_COUNT} images are crops of the same
area in time order; "t" is seconds relative to that moment.

Coloured boxes with letters ({", ".join(letters)}) mark objects that an automatic
detector picked as possible cyclists. The detector is often wrong: boxes are often on
parked bicycles, on bicycles leaning against walls or racks, on pedestrians, or on
empty pavement. When the camera turns or drives past, parked bicycles seem to move
across the image even though they stand still. Judge each box from what it shows.

We look for cyclist FOLLOWING, a leader-follower relationship like pedestrians who
cross because someone else crossed: a leader cyclist goes into the road, and a
follower cyclist rides through the SAME gap in traffic, along the same path, right
behind the leader, instead of choosing its own moment. Riders who merely ride one
behind another are not enough.

First, for each letter, say what the box holds over the frames:
- state: "riding" (a person riding a moving bicycle), "parked_bicycle" (a bicycle
  with nobody riding it), "walking_or_standing" (a person not riding), "no_person"
  (nothing, background), or "unclear".
- crosses_in_front: "yes" if that rider crosses the road in front of the camera from
  one side towards the other, "no" if not (riding towards or away from the camera,
  along the pavement, or not moving), "unknown" if you cannot tell.

Then:
- camera_turning: "yes" if the camera turns noticeably during the frames, else "no".
- cross_traffic: "yes" if cars, buses or other vehicles move across or along the
  riders' path during the frames, so a rider must pick a moment or gap to cross;
  "no" if the riders' path is free of traffic; "unknown".
- signal_start: "yes" if the riders start crossing because a traffic light turns
  green for them or traffic stops to let them go (everyone leaves together for the
  same reason); "no" if not; "unknown".
- riding_together: "yes" if the riders travel together as a pair or group (side by
  side, talking, a parent with a child, a club ride), "no", "unknown".
- leader: the letter of the cyclist who goes first, or "" if none.
- follower: the letter of the cyclist who follows the leader, or "" if none.
- follower_takes_leaders_gap: "yes" if the follower enters the road through the same
  opening in traffic, along the leader's path, close behind the leader, without
  stopping to choose its own moment; "no" if the follower waits for its own gap,
  takes another path, or there is no gap to take (free path, continuous stream);
  "unknown".
- verdict: "following" only if the leader and the follower are both riding and cross
  in front of the camera, follower_takes_leaders_gap is "yes", and signal_start is
  not "yes"; "not_following" otherwise; "unclear" if the images do not show it.
- confidence: 0 to 1, how sure you are of the verdict.
- evidence: one or two short sentences: what the leader does, what the follower does,
  and the traffic gap.

Reply with one JSON object of this form, replacing every "..." with your answer:
{{"members": {{{member_example}}}, "camera_turning": "...", "cross_traffic": "...",
"signal_start": "...", "riding_together": "...", "leader": "...", "follower": "...",
"follower_takes_leaders_gap": "...", "verdict": "...", "confidence": 0.0,
"evidence": "..."}}"""


def max_memory(torch: Any) -> dict[Any, str]:
    """GPU and CPU memory limits for loading.

    On unified-memory machines (the DGX Spark's GB10) the GPU uses system
    memory, and torch reports as free only memory not held by the page cache,
    which the kernel would give back. There, use the system's available memory.
    """
    limits = ctl.cuda_max_memory(torch)
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            info = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in handle}
    except OSError:
        return limits
    unified = abs(total_bytes - info.get("MemTotal", 0)) < 8 * 1024 ** 3
    if unified and info.get("MemAvailable", 0) > free_bytes:
        usable = int(info["MemAvailable"] / 1024 ** 3 - UNIFIED_MEMORY_RESERVE_GIB)
        limits[0] = f"{max(1, usable)}GiB"
    return limits


def load_model(model_id: str) -> tuple[Any, Any]:
    """Load a Gemma 4 or Qwen-VL model in 4-bit on the GPU (or on the CPU without one).

    Newer transformers versions (5.22 on the Spark) refuse the ``sdpa``
    attention for Gemma 4's audio tower, which this script never uses; the
    model is then loaded again with ``eager`` attention.
    """
    import torch
    from transformers import (
        AutoModelForImageTextToText,
        AutoModelForMultimodalLM,
        AutoProcessor,
        BitsAndBytesConfig,
    )

    token = os.environ.get(ctl.HF_TOKEN_ENVIRONMENT_VARIABLE, "").strip() or None
    processor = AutoProcessor.from_pretrained(model_id, token=token)
    is_gemma = "gemma" in model_id.lower()
    model_class = AutoModelForMultimodalLM if is_gemma else AutoModelForImageTextToText
    image_processor = getattr(processor, "image_processor", None)
    if not is_gemma and isinstance(getattr(image_processor, "size", None), dict):
        # Qwen-VL sizes images by pixel count; cap it near Gemma's image size.
        image_processor.size = {**image_processor.size, "longest_edge": QWEN_MAX_IMAGE_PIXELS}
    cuda = torch.cuda.is_available()
    dtype = ctl.resolved_cuda_dtype(torch) if cuda else torch.float32
    options: dict[str, Any] = {"token": token, "low_cpu_mem_usage": True}
    if cuda:
        options.update(
            dtype=dtype,
            device_map="auto",
            max_memory=max_memory(torch),
            quantization_config=ctl.make_4bit_quantisation_config(torch, BitsAndBytesConfig),
        )
    model = None
    for attention in ("sdpa", "eager"):
        try:
            model = model_class.from_pretrained(
                model_id, attn_implementation=attention, **options
            )
            break
        except ValueError as error:
            if attention == "eager" or "attention implementation" not in str(error):
                raise
            print(f"{model_id}: sdpa refused, loading with eager attention")
    model.eval()
    setattr(model, "_pipeline_input_device", ctl.model_input_device(model, torch))
    setattr(model, "_pipeline_compute_dtype", dtype)
    print(f"{model_id}: loaded, {'cuda 4-bit' if cuda else 'cpu'}, attention={attention}")
    return model, processor


def ask(model: Any, processor: Any, images: list[Path], prompt: str) -> str:
    import torch

    if hasattr(getattr(processor, "image_processor", None), "max_soft_tokens"):
        ctl.set_image_token_budget(processor, IMAGE_TOKEN_BUDGET)
    content: list[dict[str, Any]] = [{"type": "image"} for _ in images]
    content.append({"type": "text", "text": prompt})
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]
    try:
        rendered = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    pictures = [Image.open(path).convert("RGB") for path in images]
    try:
        try:
            inputs = processor(text=rendered, images=pictures, return_tensors="pt")
        except (TypeError, ValueError):
            inputs = processor(text=[rendered], images=[pictures], return_tensors="pt")
    finally:
        for picture in pictures:
            picture.close()

    inputs = ctl.move_inputs_to_model(inputs, model)
    input_length = int(inputs["input_ids"].shape[-1])
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    raw = processor.decode(generated[0][input_length:], skip_special_tokens=True).strip()
    ctl.clear_inference_memory(inputs, generated)
    return raw


def answer_value(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    text = str(value if value is not None else "unknown").strip().lower()
    return {"true": "yes", "false": "no"}.get(text, text or "unknown")


def parse_answer(raw: str) -> dict[str, Any]:
    parsed = ctl.first_json_object(raw)
    verdict = str(parsed.get("verdict", "")).strip().lower()
    if verdict not in {"following", "not_following", "unclear"}:
        verdict = "unclear"
    confidence = to_float(parsed.get("confidence"))
    confidence = 0.0 if confidence is None else min(1.0, max(0.0, confidence))

    members = parsed.get("members") if isinstance(parsed.get("members"), dict) else {}
    states, crossing = [], []
    for name in sorted(members):
        item = members[name] if isinstance(members[name], dict) else {}
        state = str(item.get("state", "unclear")).strip().lower()
        state = state if state in MEMBER_STATES else "unclear"
        crosses = answer_value(item.get("crosses_in_front"))
        states.append(f"{name}={state}")
        crossing.append(f"{name}={crosses}")
    riders_crossing = sum(
        1
        for name in members
        if isinstance(members[name], dict)
        and str(members[name].get("state", "")).strip().lower() == "riding"
        and answer_value(members[name].get("crosses_in_front")) == "yes"
    )
    riding_together = answer_value(parsed.get("riding_together"))
    signal_start = answer_value(parsed.get("signal_start"))
    takes_gap = answer_value(parsed.get("follower_takes_leaders_gap"))
    leader = str(parsed.get("leader", "")).strip().upper()
    follower = str(parsed.get("follower", "")).strip().upper()

    def rides_across(name: str) -> bool:
        item = members.get(name)
        return (
            isinstance(item, dict)
            and str(item.get("state", "")).strip().lower() == "riding"
            and answer_value(item.get("crosses_in_front")) == "yes"
        )

    # The verdict must agree with the answers it rests on.
    if verdict == "following" and not (
        leader and follower and leader != follower
        and rides_across(leader) and rides_across(follower)
        and takes_gap == "yes" and signal_start != "yes"
    ):
        verdict = "not_following" if members else "unclear"

    return {
        "member_states": ";".join(states),
        "member_crosses": ";".join(crossing),
        "riders_crossing": riders_crossing,
        "camera_turning": answer_value(parsed.get("camera_turning")),
        "riding_together": riding_together,
        "cross_traffic": answer_value(parsed.get("cross_traffic")),
        "signal_start": signal_start,
        "leader": leader,
        "follower": follower,
        "follower_takes_leaders_gap": takes_gap,
        "verdict": verdict,
        "confidence": round(confidence, 2),
        "evidence": " ".join(str(parsed.get("evidence", "")).split())[:400],
        "status": "answered" if parsed else "unparsed",
    }


def needs_second_pass(answer: dict[str, Any]) -> bool:
    return answer["verdict"] == "unclear" or float(answer["confidence"]) < SECOND_PASS_BELOW_CONFIDENCE


# =============================================================================
# CLIP
# =============================================================================


def write_clip(
    video: Path,
    tracks: dict[int, dict[int, tuple]],
    timing: dict[str, float],
    path: Path,
    title: str,
    labels: Optional[dict[int, str]] = None,
) -> bool:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        return False
    try:
        video_fps = capture.get(cv2.CAP_PROP_FPS) or timing["fps"]
        start = max(0.0, timing["first_crossing_seconds"] - CLIP_SECONDS_BEFORE)
        end = timing["last_crossing_seconds"] + CLIP_SECONDS_AFTER
        capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
        writer = None
        max_gap = max(1, int(round(0.3 * timing["fps"])))
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            now = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if now > end:
                break
            detector_frame = int(round(
                (now - timing["segment_start"]) * timing["fps"] + DETECTOR_FRAME_COUNT_BASE
            ))
            relative = now - timing["leader_seconds"]
            image = draw_members(
                ctl.to_pil(frame), tracks, detector_frame, max_gap, f"{title}   t = {relative:+.1f} s", labels
            )
            if image.width > CLIP_MAX_WIDTH:
                image = image.resize(
                    (CLIP_MAX_WIDTH, int(image.height * CLIP_MAX_WIDTH / image.width))
                )
            bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
            if writer is None:
                path.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(
                    str(path), cv2.VideoWriter_fourcc(*"mp4v"), video_fps, (bgr.shape[1], bgr.shape[0])
                )
            writer.write(bgr)
        if writer is not None:
            writer.release()
            return True
        return False
    finally:
        capture.release()


def opencv_can_decode(path: Path) -> bool:
    capture = cv2.VideoCapture(str(path))
    try:
        ok, frame = capture.read() if capture.isOpened() else (False, None)
        return bool(ok and frame is not None)
    finally:
        capture.release()


def ffmpeg_can_read(path: str) -> bool:
    """True when the file has a video stream ffprobe can read (AV1 included)."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None or not os.path.isfile(path) or os.path.getsize(path) <= 0:
        return False
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name",
         "-of", "csv=p=0", path],
        capture_output=True, text=True, timeout=60,
    )
    return result.returncode == 0 and bool(result.stdout.strip())


_opencv_video_is_usable = source_video.video_is_usable


def video_is_usable(path: str) -> bool:
    """Source-video check for this script: OpenCV, or else ffmpeg (cut later)."""
    return _opencv_video_is_usable(path) or ffmpeg_can_read(path)


def find_video_file(provider: Any, video_id: str) -> Optional[Path]:
    """The source video by name, whether or not OpenCV can decode it."""
    settings = provider.settings
    for root in dict.fromkeys((settings.download_dir, *settings.video_roots)):
        for current_root, _dirs, files in os.walk(root):
            for name in files:
                stem, extension = os.path.splitext(name)
                if stem == video_id and extension.lower() in (".mp4", ".mkv", ".webm", ".mov"):
                    return Path(current_root) / name
    return None


def cut_window(source: Path, timing: dict[str, float], target: Path) -> tuple[Path, float]:
    """Re-encode the sequence window to H.264; returns the cut and its start in the source."""
    fps = timing["fps"]

    def video_seconds(frame: float) -> float:
        return timing["segment_start"] + (frame - DETECTOR_FRAME_COUNT_BASE) / fps

    start = max(0.0, min(video_seconds(timing["first_frame"]),
                         timing["first_crossing_seconds"] - CLIP_SECONDS_BEFORE) - CUT_MARGIN_SECONDS)
    end = max(video_seconds(timing["last_frame"]),
              timing["last_crossing_seconds"] + CLIP_SECONDS_AFTER) + CUT_MARGIN_SECONDS
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError("ffmpeg is needed to cut a video OpenCV cannot decode")
    target.parent.mkdir(parents=True, exist_ok=True)
    for _attempt in range(2):
        if target.is_file() and opencv_can_decode(target):
            return target, start
        subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{start:.3f}",
             "-i", str(source), "-t", f"{end - start:.3f}", "-an", "-c:v", "libx264",
             "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(target)],
            check=True, timeout=600,
        )
    if target.is_file() and opencv_can_decode(target):
        return target, start
    raise ValueError(f"ffmpeg cut of {source.name} is not readable")


def shift_timing(timing: dict[str, float], offset: float) -> dict[str, float]:
    """Timing for a cut that starts ``offset`` seconds into the source video."""
    shifted = dict(timing)
    for key in ("segment_start", "leader_seconds", "first_crossing_seconds", "last_crossing_seconds"):
        shifted[key] = timing[key] - offset
    return shifted


def probe_fps(path: Path) -> Optional[float]:
    """The video's real frame rate (e.g. 29.97), from ffprobe, else OpenCV."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is not None:
        result = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
             "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=60,
        )
        numerator, _, denominator = result.stdout.strip().partition("/")
        try:
            fps = float(numerator) / float(denominator or 1)
            if fps > 0:
                return fps
        except ValueError:
            pass
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()
    return fps or None


def with_video_fps(timing: dict[str, float], video_fps: Optional[float]) -> dict[str, float]:
    """Timing whose seconds use the video's real frame rate instead of the rounded one in the key.

    The detector counts the video's own frames, but the video key gives a rounded
    rate (30 for 29.97, 60 for 59.94, 24 for 23.976). Converting frames to seconds
    with the rounded rate puts the boxes ahead of the riders by about 0.1 % of the
    time into the segment: 1.2 s twenty minutes in (Toronto, clip_001 of the
    ground-truth set, 2026-11-24; 57 of 164 review clips were off by 0.2-2.5 s).
    """
    if not video_fps or abs(video_fps - timing["fps"]) < 1e-3:
        return timing
    fixed = dict(timing)
    scale = timing["fps"] / video_fps
    segment_start = timing["segment_start"]
    for key in ("leader_seconds", "first_crossing_seconds", "last_crossing_seconds"):
        fixed[key] = segment_start + (timing[key] - segment_start) * scale
    fixed["fps"] = video_fps
    return fixed


def decodable_video(
    provider: Any,
    video_cache: dict[str, Path],
    timing: dict[str, float],
    out_dir: Path,
    downloaded: set[Path],
) -> tuple[Path, dict[str, float]]:
    """A video OpenCV can read for this sequence, and the timing that goes with it.

    A local file OpenCV cannot decode is cut with ffmpeg rather than downloaded
    again (the download would be rejected by the same check). A video this run
    downloads is cut as well, so it can be deleted once its sequences are done;
    its path is added to ``downloaded``.
    """
    source = find_video_file(provider, timing["video_id"])
    if source is None:
        source = ctl.resolve_source_video(timing["video_id"], provider, video_cache)
        downloaded.add(source)
    timing = with_video_fps(timing, probe_fps(source))
    if opencv_can_decode(source) and source not in downloaded:
        return source, timing
    cut, offset = cut_window(source, timing, out_dir / "source_cut.mp4")
    return cut, shift_timing(timing, offset)


# =============================================================================
# MAIN
# =============================================================================


def read_done() -> dict[str, dict[str, str]]:
    if not RESULT_CSV.is_file():
        return {}
    return {row["sequence_id"]: row for row in read_rows(RESULT_CSV)}


def write_results(rows: dict[str, dict[str, Any]]) -> None:
    RESULT_CSV.parent.mkdir(parents=True, exist_ok=True)
    temporary = RESULT_CSV.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows.values():
            writer.writerow(row)
    temporary.replace(RESULT_CSV)


def append_raw(record: dict[str, Any]) -> None:
    RAW_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with RAW_JSONL.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def safe_name(value: str) -> str:
    return ctl.safe_filename(value)[:150]


def prepare(
    sequence: dict[str, Any],
    mapping: dict,
    confirmed: set,
    provider: Any,
    video_cache: dict[str, Path],
    downloaded: set[Path],
) -> dict[str, Any]:
    """Result row, video and images of one sequence (no images on failure)."""
    sequence_id = sequence["sequence_id"]
    timing = sequence_timing(sequence)
    entry = mapping.get((str(sequence.get("mapping_id", "")), timing["video_id"]))
    row: dict[str, Any] = {
        "sequence_id": sequence_id,
        "mapping_id": sequence.get("mapping_id", ""),
        "source_video_id": timing["video_id"],
        "city": getattr(entry, "city", ""),
        "country": getattr(entry, "country", ""),
        "direction": sequence.get("direction", ""),
        "cyclist_count": len(sequence["members"]),
        "first_crossing_video_seconds": round(timing["first_crossing_seconds"], 2),
        "last_crossing_video_seconds": round(timing["last_crossing_seconds"], 2),
        "max_headway_seconds": sequence.get("max_headway_seconds", ""),
        "passed_strict_checks": "yes" if sequence.get("candidate_convoy_id") in confirmed else "no",
    }
    out_dir = OUTPUT_DIRECTORY / safe_name(sequence_id)
    item: dict[str, Any] = {"sequence": sequence, "row": row, "timing": timing,
                            "base_timing": timing, "out_dir": out_dir}
    try:
        video, timing = decodable_video(provider, video_cache, timing, out_dir, downloaded)
        tracks = load_tracks(Path(sequence["csv_path"]), sequence["members"])
        images = build_images(sequence, video, tracks, timing, out_dir / "images")
    except Exception as error:  # noqa: BLE001 - one bad sequence must not stop the run
        row.update(verdict="unclear", status=f"no_images: {error}"[:200])
        print(f"  {sequence_id}: no images ({error})")
        return item
    item.update(video=video, timing=timing, tracks=tracks, images=images)
    return item


def ask_model(item: dict[str, Any], model: Any, processor: Any, model_id: str) -> None:
    """Ask one model about one sequence; a second answer replaces the first only when decisive."""
    try:
        raw = ask(model, processor, item["images"], prompt_for(item["sequence"]))
    except Exception as error:  # noqa: BLE001
        raw = ""
        print(f"  {item['row']['sequence_id']}: model error {error}")
    answer = parse_answer(raw)
    append_raw({"sequence_id": item["row"]["sequence_id"], "model_id": model_id, "raw": raw})
    if item.get("answer") is None or answer["verdict"] != "unclear":
        item["answer"] = answer
        item["row"].update(answer, model_id=model_id)
    print(f"  {item['row']['sequence_id']}: {answer['verdict']} ({answer['confidence']})")


def add_clip(item: dict[str, Any]) -> None:
    row = item["row"]
    clip = item["out_dir"] / "following.mp4"
    if write_clip(item["video"], item["tracks"], item["timing"], clip, f"{row['city']}, {row['country']}"):
        row["clip"] = str(clip)


def main() -> None:
    sequences = load_sequences()
    mapping = ctl.load_mapping_entries(ctl.MAPPING_CSV)
    done = read_done()
    confirmed = (
        {row.get("candidate_convoy_id") for row in read_rows(CONFIRMED_SEQUENCE_CSV)}
        if CONFIRMED_SEQUENCE_CSV.is_file()
        else set()
    )
    results: dict[str, dict[str, Any]] = dict(done)
    todo = [s for s in sequences if s["sequence_id"] not in done]
    print(f"{len(sequences)} sequences, {len(done)} already checked, {len(todo)} to check")
    if not todo:
        return

    provider = ctl.build_video_provider()
    video_cache: dict[str, Path] = {}
    downloaded: set[Path] = set()
    # Candidates that passed the strict checks first; within that, one video at a
    # time, so a downloaded video can be deleted after its sequences.
    todo.sort(key=lambda s: (s.get("candidate_convoy_id") not in confirmed,
                             sequence_timing(s)["video_id"], s["sequence_id"]))
    answered: list[dict[str, Any]] = []
    model, processor = load_model(FIRST_MODEL_ID)
    try:
        for index, sequence in enumerate(todo):
            item = prepare(sequence, mapping, confirmed, provider, video_cache, downloaded)
            row = item["row"]
            results[row["sequence_id"]] = row
            if item.get("images"):
                ask_model(item, model, processor, FIRST_MODEL_ID)
                # Gap mode checks few candidates: write every clip for review.
                if row.get("verdict") == "following" or GAP_CSV.is_file():
                    add_clip(item)
                answered.append(item)
            write_results(results)
            next_video = sequence_timing(todo[index + 1])["video_id"] if index + 1 < len(todo) else None
            if next_video != item["timing"]["video_id"]:
                for path in list(downloaded):
                    path.unlink(missing_ok=True)
                    downloaded.discard(path)
                    video_cache.pop(item["timing"]["video_id"], None)
    finally:
        ctl.release_model(model, processor)

    if SECOND_MODEL_ID:
        batch = [item for item in answered if needs_second_pass(item["answer"])]
        if batch:
            print(f"{SECOND_MODEL_ID}: {len(batch)} sequences")
            model, processor = load_model(SECOND_MODEL_ID)
            try:
                for item in batch:
                    was_following = item["row"].get("verdict") == "following"
                    ask_model(item, model, processor, SECOND_MODEL_ID)
                    if item["row"].get("verdict") == "following" and not was_following:
                        item["video"], item["timing"] = decodable_video(
                            provider, video_cache, item["base_timing"], item["out_dir"], downloaded
                        )
                        add_clip(item)
                    write_results(results)
            finally:
                ctl.release_model(model, processor)
                for path in downloaded:
                    path.unlink(missing_ok=True)

    verdicts = [str(r.get("verdict", "")) for r in results.values()]
    print({v: verdicts.count(v) for v in sorted(set(verdicts))})


if __name__ == "__main__":
    common.get_configs("mapping")  # fail early when the config is missing
    # Keep downloads and local files OpenCV cannot decode (AV1); they are cut with ffmpeg.
    source_video.video_is_usable = video_is_usable
    main()
