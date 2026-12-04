"""
Ask a large vision-language model both questions of the cyclist-following 2x2.

Per leader-follower pair (Shadab, 2026-11-19):

- Q1: does the follower appear to take the leader's traffic behaviour into
  consideration? (A yes, B no)
- Q2: do they appear to know each other? (A yes, B no)

Q1 A with Q2 B is cyclist following; Q1 A with Q2 A riding as a unit; Q1 B
with Q2 A independently cautious friends; Q1 B with Q2 B incidental
co-presence. The track-based pipeline (gap_check.py, camera_motion.py,
rider_motion.py, companion_check.py) already gives an answer per candidate;
Gemma 4 12B was no use for either question (2026-11-19). This script asks a
larger model (Gemma 4 31B or Qwen3.8-27B, 4-bit, served with vLLM on the RTX
5090) and compares its answers with the pipeline's.

The work is split in three steps, because the images are made where the tracks
and the annotated clips are (the Spark) and the model runs on another machine:

1. ``python vlm_2x2.py prepare`` (where companion_check.py ran): for every row of
   data/cyclist_companion_check.csv, frames of the annotated clip that
   camera_motion.py wrote: the full view when the leader crosses, the full view
   when the follower crosses, and CROP_COUNT close-ups around the pair over
   time. Writes data/vlm_2x2/<sequence>/NN.jpg and data/vlm_2x2/requests.jsonl.
2. ``python3 vlm_2x2.py ask --base-url http://127.0.0.1:8000 --model gemma4-31b``
   (next to the vLLM server; needs only the Python standard library): sends
   every request not answered yet and appends the replies to
   data/vlm_2x2/answers.jsonl.
Review set (ground-truth clips, only the pair boxed as Leader and Follower; Shadab, 2026-11-25):
``prepare-review`` (Spark, needs gt_pair/ and ground_truth_key.csv), ``ask --review`` (wsl5090),
``collect-review --model ...`` -> data/cyclist_vlm_2x2_review_<model>.csv.

3. ``python vlm_2x2.py collect``: parses the replies and writes
   data/cyclist_vlm_2x2_<model>.csv, one row per candidate with the model's and the
   pipeline's answers side by side, and prints how often they agree.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# =============================================================================
# SETTINGS
# =============================================================================

COMPANION_CSV = Path("data/cyclist_companion_check.csv")
WORK_DIRECTORY = Path("data/vlm_2x2")
REQUESTS_JSONL = WORK_DIRECTORY / "requests.jsonl"
ANSWERS_JSONL = WORK_DIRECTORY / "answers.jsonl"
OUTPUT_PATTERN = "data/cyclist_vlm_2x2_{model}.csv"   # one file per served model name

CROP_COUNT = 6
FULL_VIEW_MAX_SIDE = 1280
MAX_ANSWER_TOKENS = 700      # the server's context is 4k: 8 images take ~2.3k, the prompt ~0.8k
PARALLEL_REQUESTS = 4
REQUEST_TIMEOUT_SECONDS = 900

CATEGORIES = {
    ("A", "A"): "riding_as_a_unit",
    ("A", "B"): "cyclist_following",
    ("B", "A"): "independently_cautious_friends",
    ("B", "B"): "incidental_co_presence",
}
RIDER_STATES = ["riding", "parked_bicycle", "walking_or_standing", "no_person", "unclear"]
ANSWERS = ["A", "B", "unclear"]

PROMPT = """These images come from a dashcam video. Cyclists are marked with boxes and letters, in the
order they cross the road. Image 1 is the full view when {leader} crosses; image 2 the full view when
{follower} crosses; images 3-{last} are close-ups around {leader} and {follower} over time
(t = seconds from {leader}'s crossing). Boxes come from an automatic detector and can be wrong.
Other boxed letters are other road users; ignore them except as context.

Look at {leader} (the leader, crossing first) and {follower} (the follower, crossing after).

1. For each of the two boxes, is it a person riding a bicycle ("riding"), a bicycle that is parked or
   standing ("parked_bicycle"), a person walking or standing ("walking_or_standing"), no person at all
   ("no_person"), or "unclear"?
2. Q1: does {follower} appear to take {leader}'s traffic behaviour into consideration?
   - "A": yes. {follower} goes when {leader} goes, goes through the same gap in traffic right behind
     {leader}, takes {leader}'s path, or waits while {leader} waits.
   - "B": no. {follower} decides on their own: for example everyone goes because the light turns green,
     or {follower} picks a different moment, gap or path.
   - "unclear": the images do not show it.
3. Q2: do {leader} and {follower} appear to know each other?
   - "A": yes. They talk or look at each other, ride side by side, arrive and leave together, wait for
     each other, or an adult rides with a child.
   - "B": no. Strangers who happen to be there at the same time.
   - "unclear": the images do not show it.

Reply with one JSON object only:
{{"leader_state": "...", "follower_state": "...", "q1": "A" | "B" | "unclear",
"q1_confidence": 0.0-1.0, "q1_evidence": "one sentence", "q2": "A" | "B" | "unclear",
"q2_confidence": 0.0-1.0, "q2_evidence": "one sentence"}}"""

REVIEW_KEY_CSV = Path("ground_truth_key.csv")
REVIEW_CLIPS = Path("gt_pair")
REVIEW_WORK_DIRECTORY = Path("data/vlm_2x2_review")
REVIEW_OUTPUT_PATTERN = "data/cyclist_vlm_2x2_review_{model}.csv"
REVIEW_INTRO = """These images come from a dashcam video. Two cyclists are marked: a red box labelled "Leader"
(the cyclist who crosses the road first) and a blue box labelled "Follower" (the one who crosses after).
Image 1 is the full view when the Leader crosses; image 2 the full view when the Follower crosses; images
3-{last} are close-ups around both over time (t = seconds from the Leader's crossing). Boxes come from an
automatic detector and can be wrong. Other people and vehicles are not boxed; use them as context.

"""


SCHEMA = {
    "type": "object",
    "properties": {
        "leader_state": {"type": "string", "enum": RIDER_STATES},
        "follower_state": {"type": "string", "enum": RIDER_STATES},
        "q1": {"type": "string", "enum": ANSWERS},
        "q1_confidence": {"type": "number"},
        "q1_evidence": {"type": "string"},
        "q2": {"type": "string", "enum": ANSWERS},
        "q2_confidence": {"type": "number"},
        "q2_evidence": {"type": "string"},
    },
    "required": ["leader_state", "follower_state", "q1", "q1_confidence", "q1_evidence",
                 "q2", "q2_confidence", "q2_evidence"],
    "additionalProperties": False,
}

OUTPUT_FIELDS = [
    "sequence_id", "city", "country", "leader", "follower",
    "pipeline_q1", "pipeline_q2", "pipeline_category",
    "model_leader_state", "model_follower_state", "model_q1", "model_q1_confidence", "model_q2",
    "model_q2_confidence", "model_category", "q1_agrees", "q2_agrees", "category_agrees",
    "model_q1_evidence", "model_q2_evidence", "clip", "status",
]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# =============================================================================
# 1. PREPARE (needs the tracks and the annotated clips)
# =============================================================================


def pair_images(
    clip: Path,
    pair_tracks: dict[int, dict[int, tuple]],
    first_crossing_frame: float,
    leader_frame: float,
    follower_frame: float,
    fps: float,
    out_dir: Path,
) -> list[Path]:
    """Full views at both crossings, then CROP_COUNT close-ups around the pair.

    Clip time t shows detector frame first_crossing_frame + (t - CLIP_SECONDS_BEFORE) * fps.
    """
    import cv2
    from PIL import ImageDraw

    import convoy_traffic_light_pipeline as ctl
    import cyclist_following_vlm as cfv

    capture = cv2.VideoCapture(str(clip))
    if not capture.isOpened():
        raise ValueError(f"cannot open {clip}")
    try:
        clip_fps = capture.get(cv2.CAP_PROP_FPS) or fps
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        def clip_index(detector_frame: float) -> int:
            seconds = cfv.CLIP_SECONDS_BEFORE + (detector_frame - first_crossing_frame) / fps
            return int(min(max(0, round(seconds * clip_fps)), frame_count - 1))

        frames = sorted({f for boxes in pair_tracks.values() for f in boxes})
        lo = max(frames[0], first_crossing_frame - cfv.CLIP_SECONDS_BEFORE * fps)
        hi = min(frames[-1], first_crossing_frame + (frame_count / clip_fps - cfv.CLIP_SECONDS_BEFORE) * fps)
        if hi <= lo:
            raise ValueError("the pair is not in view during the clip")
        crops = [lo + (hi - lo) * i / max(1, CROP_COUNT - 1) for i in range(CROP_COUNT)]
        left, top, right, bottom = cfv.crop_region(pair_tracks, int(lo), int(hi))
        out_dir.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        for position, detector_frame in enumerate([leader_frame, follower_frame] + crops):
            capture.set(cv2.CAP_PROP_POS_FRAMES, clip_index(detector_frame))
            ok, frame = capture.read()
            if not ok or frame is None:
                raise ValueError("cannot read a clip frame")
            image = ctl.to_pil(frame)
            if position < 2:
                image.thumbnail((FULL_VIEW_MAX_SIDE, FULL_VIEW_MAX_SIDE))
            else:
                w, h = image.size
                image = image.crop((int(left * w), int(top * h), int(right * w), int(bottom * h)))
                draw = ImageDraw.Draw(image)
                caption_font = ctl.font(max(14, image.width // 30))
                draw.rectangle([0, 0, image.width, caption_font.size + 10], fill=(0, 0, 0))
                relative = (detector_frame - leader_frame) / fps
                draw.text((6, 3), f"t = {relative:+.1f} s", fill=(255, 255, 255), font=caption_font)
            path = out_dir / f"{position:02d}.jpg"
            image.save(path, quality=90)
            paths.append(path)
        return paths
    finally:
        capture.release()


def prepare() -> None:
    import common
    import cyclist_following_vlm as cfv

    common.get_configs("mapping")  # fail early when the config is missing
    cfv.ONLY_STRICT = False
    cfv.GAP_Q1 = ("A", "B")
    candidates = {r["sequence_id"]: r for r in read_rows(COMPANION_CSV)}
    sequences = {s["sequence_id"]: s for s in cfv.load_sequences() if s["sequence_id"] in candidates}
    requests_out = []
    for sequence_id, row in candidates.items():
        sequence = sequences.get(sequence_id)
        if sequence is None or not row.get("clip"):
            print(f"  skip {sequence_id}: no sequence or clip")
            continue
        leader_letter, follower_letter = row.get("leader") or "A", row.get("follower") or "B"
        lead, follow = ord(leader_letter) - ord("A"), ord(follower_letter) - ord("A")
        try:
            timing = cfv.sequence_timing(sequence)
            fps = timing["fps"]
            tracks = cfv.load_tracks(Path(sequence["csv_path"]), sequence["members"])
            pair = {lead: tracks.get(lead, {}), follow: tracks.get(follow, {})}
            crossings = [cfv.to_float(m.get("crossing_frame_exact")) for m in sequence["members"]]
            first_crossing = min(c for c in crossings if c is not None)
            leader_frame = crossings[lead] if crossings[lead] is not None else timing["leader_frame"]
            follower_frame = crossings[follow] if crossings[follow] is not None else leader_frame
            images = pair_images(Path(row["clip"]), pair, first_crossing, leader_frame, follower_frame, fps,
                                 WORK_DIRECTORY / cfv.safe_name(sequence_id))
        except Exception as error:  # noqa: BLE001 - one bad candidate must not stop the run
            print(f"  skip {sequence_id}: {error}")
            continue
        requests_out.append({
            "sequence_id": sequence_id,
            "images": [str(p.relative_to(WORK_DIRECTORY)) for p in images],
            "prompt": PROMPT.format(leader=leader_letter, follower=follower_letter, last=len(images)),
        })
    WORK_DIRECTORY.mkdir(parents=True, exist_ok=True)
    with REQUESTS_JSONL.open("w", encoding="utf-8") as handle:
        for item in requests_out:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"{len(requests_out)} of {len(candidates)} candidates -> {REQUESTS_JSONL}")


def review_prompt(image_count: int) -> str:
    body = PROMPT[PROMPT.index("Look at {leader}"):]
    return REVIEW_INTRO.format(last=image_count) + body.format(leader="Leader", follower="Follower",
                                                               last=image_count)


def prepare_review() -> None:
    """Requests for the ground-truth review clips (only the pair boxed, labelled Leader and Follower).

    Request ids are clip names. Clip time t shows detector frame
    first_crossing + (t - CLIP_SECONDS_BEFORE) * the video's real fps (the clips were drawn with
    cyclist_following_vlm.with_video_fps).
    """
    import cv2

    import common
    import cyclist_following_vlm as cfv

    common.get_configs("data")
    cfv.GAP_CSV = Path("data/__no_gap_filter__.csv")
    sequences = {s["sequence_id"]: s for s in cfv.load_sequences()}
    requests_out = []
    keys = [k for k in read_rows(REVIEW_KEY_CSV) if k.get("in_review_set", "yes") == "yes"]
    for key in keys:
        clip = REVIEW_CLIPS / key["clip"]
        sequence = sequences.get(key["sequence_id"])
        if sequence is None or not clip.is_file():
            print(f"  skip {key['clip']}: no sequence or clip")
            continue
        lead = ord(key["leader"] or "A") - ord("A")
        follow = ord(key["follower"] or "B") - ord("A")
        try:
            capture = cv2.VideoCapture(str(clip))
            clip_fps = capture.get(cv2.CAP_PROP_FPS)
            capture.release()
            timing = cfv.with_video_fps(cfv.sequence_timing(sequence), clip_fps)
            tracks = cfv.load_tracks(Path(sequence["csv_path"]), sequence["members"])
            pair = {0: tracks.get(lead, {}), 1: tracks.get(follow, {})}
            crossings = [cfv.to_float(m.get("crossing_frame_exact")) for m in sequence["members"]]
            first_crossing = min(c for c in crossings if c is not None)
            leader_frame = crossings[lead] if crossings[lead] is not None else timing["leader_frame"]
            follower_frame = crossings[follow] if crossings[follow] is not None else leader_frame
            images = pair_images(clip, pair, first_crossing, leader_frame, follower_frame, timing["fps"],
                                 REVIEW_WORK_DIRECTORY / key["clip"].removesuffix(".mp4"))
        except Exception as error:  # noqa: BLE001 - one bad clip must not stop the run
            print(f"  skip {key['clip']}: {error}")
            continue
        requests_out.append({
            "sequence_id": key["clip"],
            "images": [str(p.relative_to(REVIEW_WORK_DIRECTORY)) for p in images],
            "prompt": review_prompt(len(images)),
        })
    REVIEW_WORK_DIRECTORY.mkdir(parents=True, exist_ok=True)
    with (REVIEW_WORK_DIRECTORY / "requests.jsonl").open("w", encoding="utf-8") as handle:
        for item in requests_out:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"{len(requests_out)} of {len(keys)} review clips -> {REVIEW_WORK_DIRECTORY / 'requests.jsonl'}")


def collect_review(model: str) -> None:
    """The model's 2x2 answer per review clip next to the pipeline's (from the key)."""
    answers = {r["sequence_id"]: r for r in read_jsonl(REVIEW_WORK_DIRECTORY / "answers.jsonl")
               if r.get("model") == model and not r.get("error")}
    rows = []
    for key in read_rows(REVIEW_KEY_CSV):
        if key.get("in_review_set", "yes") != "yes":
            continue
        row: dict[str, Any] = {"clip": key["clip"], "sequence_id": key["sequence_id"], "city": key["city"],
                               "country": key["country"], "leader": key["leader"], "follower": key["follower"],
                               "pipeline_q1": key["pipeline_q1"], "pipeline_q2": key["pipeline_q2"],
                               "pipeline_category": key["pipeline_category"]}
        record = answers.get(key["clip"])
        data = parse(record.get("text", "")) if record else {}
        if not data:
            row["status"] = "no answer" if record is None else "unparsed"
            rows.append(row)
            continue
        states = (data.get("leader_state"), data.get("follower_state"))
        q1, q2 = data.get("q1", "unclear"), data.get("q2", "unclear")
        category = "not_riding" if states != ("riding", "riding") else CATEGORIES.get((q1, q2), "unclear")
        row.update(model_leader_state=states[0], model_follower_state=states[1], model_q1=q1,
                   model_q1_confidence=data.get("q1_confidence", ""), model_q2=q2,
                   model_q2_confidence=data.get("q2_confidence", ""), model_category=category,
                   model_q1_evidence=str(data.get("q1_evidence", ""))[:300],
                   model_q2_evidence=str(data.get("q2_evidence", ""))[:300], status="ok")
        row["q1_agrees"] = "yes" if q1 == row["pipeline_q1"] else "no"
        row["q2_agrees"] = "yes" if q2 == row["pipeline_q2"] else "no"
        pipeline_category = row["pipeline_category"].replace("not_cyclist_following", "")
        row["category_agrees"] = "yes" if category == pipeline_category else "no"
        rows.append(row)
    output_csv = Path(REVIEW_OUTPUT_PATTERN.format(model=model))
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["clip"] + [f for f in OUTPUT_FIELDS if f != "clip"]
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    answered = [r for r in rows if r.get("status") == "ok"]
    print(f"{len(answered)} of {len(rows)} answered -> {output_csv}")
    table: dict[tuple[str, str], int] = {}
    for r in answered:
        cell = (r["pipeline_category"], r["model_category"])
        table[cell] = table.get(cell, 0) + 1
    for (pipeline_category, model_category), count in sorted(table.items()):
        print(f"  {pipeline_category} -> {model_category}: {count}")


# =============================================================================
# 2. ASK (standard library only, next to the vLLM server)
# =============================================================================


def ask_one(item: dict[str, Any], base_url: str, model: str) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    for name in item["images"]:
        data = base64.b64encode((WORK_DIRECTORY / name).read_bytes()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}})
    content.append({"type": "text", "text": item["prompt"]})
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "seed": 0,
        "max_tokens": MAX_ANSWER_TOKENS,
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "cyclist_2x2", "schema": SCHEMA, "strict": True}},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(f"{base_url}/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    record: dict[str, Any] = {"sequence_id": item["sequence_id"], "model": model}
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            data = json.loads(response.read().decode("utf-8"))
        record.update(text=data["choices"][0]["message"]["content"] or "",
                      finish_reason=data["choices"][0].get("finish_reason"), usage=data.get("usage", {}))
    except Exception as error:  # noqa: BLE001 - recorded, and asked again on the next run
        record["error"] = f"{error}"[:300]
    record["seconds"] = round(time.perf_counter() - started, 2)
    return record


def ask(base_url: str, model: str) -> None:
    items = read_jsonl(REQUESTS_JSONL)
    done = {r["sequence_id"] for r in read_jsonl(ANSWERS_JSONL) if r.get("model") == model and not r.get("error")}
    todo = [item for item in items if item["sequence_id"] not in done]
    print(f"{len(items)} requests, {len(done)} answered, {len(todo)} to ask", flush=True)
    with ThreadPoolExecutor(max_workers=PARALLEL_REQUESTS) as pool, ANSWERS_JSONL.open("a", encoding="utf-8") as out:
        for number, record in enumerate(pool.map(lambda i: ask_one(i, base_url, model), todo), start=1):
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"  [{number}/{len(todo)}] {record['sequence_id']}: "
                  f"{record.get('error') or record.get('text', '')[:120]} ({record['seconds']} s)", flush=True)


# =============================================================================
# 3. COLLECT
# =============================================================================


def parse(text: str) -> dict[str, Any]:
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start:end + 1]) if start >= 0 and end > start else {}
    except json.JSONDecodeError:
        data = {}
    return data if isinstance(data, dict) else {}


def collect(model: str) -> None:
    answers = {r["sequence_id"]: r for r in read_jsonl(ANSWERS_JSONL)
               if r.get("model") == model and not r.get("error")}
    rows = []
    for pipeline in read_rows(COMPANION_CSV):
        sequence_id = pipeline["sequence_id"]
        row: dict[str, Any] = {
            key: pipeline.get(key, "") for key in ("sequence_id", "city", "country", "leader", "follower", "clip")
        }
        row.update(pipeline_q1=pipeline.get("q1", ""), pipeline_q2=pipeline.get("q2", ""),
                   pipeline_category=pipeline.get("category", ""))
        record = answers.get(sequence_id)
        if record is None:
            row["status"] = "no answer"
            rows.append(row)
            continue
        data = parse(record.get("text", ""))
        states = (data.get("leader_state"), data.get("follower_state"))
        q1, q2 = data.get("q1", "unclear"), data.get("q2", "unclear")
        if states != ("riding", "riding"):
            category = "not_riding"
        else:
            category = CATEGORIES.get((q1, q2), "unclear")
        row.update(
            model_leader_state=states[0], model_follower_state=states[1],
            model_q1=q1, model_q1_confidence=data.get("q1_confidence", ""),
            model_q2=q2, model_q2_confidence=data.get("q2_confidence", ""),
            model_category=category,
            model_q1_evidence=str(data.get("q1_evidence", ""))[:300],
            model_q2_evidence=str(data.get("q2_evidence", ""))[:300],
            status="ok" if data else "unparsed",
        )
        if row["pipeline_category"] != "not_riding" and category != "not_riding":
            row["q1_agrees"] = "yes" if q1 == row["pipeline_q1"] else "no"
            row["q2_agrees"] = "yes" if q2 == row["pipeline_q2"] else "no"
        row["category_agrees"] = "yes" if category == row["pipeline_category"] else "no"
        rows.append(row)
    output_csv = Path(OUTPUT_PATTERN.format(model=model))
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    answered = [r for r in rows if r.get("status") == "ok"]
    print(f"{len(answered)} of {len(rows)} answered -> {output_csv}")
    table: dict[tuple[str, str], int] = {}
    for r in answered:
        key = (r["pipeline_category"], r["model_category"])
        table[key] = table.get(key, 0) + 1
    print("pipeline category -> model category: count")
    for (pipeline_category, model_category), count in sorted(table.items()):
        print(f"  {pipeline_category} -> {model_category}: {count}")
    for question in ("q1", "q2"):
        votes = [r.get(f"{question}_agrees") for r in answered if r.get(f"{question}_agrees")]
        if votes:
            print(f"{question}: model agrees with the pipeline on {votes.count('yes')} of {len(votes)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("step", choices=["prepare", "ask", "collect", "prepare-review", "collect-review"])
    parser.add_argument("--review", action="store_true", help="ask: the review-set requests")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="gemma4-31b", help="served model name")
    args = parser.parse_args()
    global WORK_DIRECTORY, REQUESTS_JSONL, ANSWERS_JSONL
    if args.review:
        WORK_DIRECTORY = REVIEW_WORK_DIRECTORY
        REQUESTS_JSONL, ANSWERS_JSONL = WORK_DIRECTORY / "requests.jsonl", WORK_DIRECTORY / "answers.jsonl"
    if args.step == "prepare":
        prepare()
    elif args.step == "prepare-review":
        prepare_review()
    elif args.step == "collect-review":
        collect_review(args.model)
    elif args.step == "ask":
        ask(args.base_url.rstrip("/"), args.model)
    else:
        collect(args.model)


if __name__ == "__main__":
    sys.exit(main())
