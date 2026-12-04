"""
Compare vision-language models on hand-labelled cyclist-following candidates.

Every model sees the same images that ``cyclist_following_vlm.py`` already
wrote (``<OUTPUT_DIRECTORY>/<sequence>/images/*.jpg``) with the same prompt,
and its verdict is compared with a hand label.

Inputs
------
- LABEL_CSV: columns ``sequence_id``, ``label`` (following, not_following,
  unclear, or unlabelled to only collect answers) and ``note``
- the candidate CSVs and image folders used by cyclist_following_vlm.py

Outputs (data/following_model_test/)
------------------------------------
- answers_<model>.csv: one row per labelled sequence with the parsed answer
- raw_<model>.jsonl: the model's raw replies
- summary.csv: per model, how its verdicts match the labels

Reruns skip models whose answers file already covers every label.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import cyclist_following_vlm as vlm


MODELS = [
    "google/gemma-4-12B-it",
]
# One folder per prompt version: data/following_model_test held the 2026-11-17
# "riders cross one after another" prompt; this one the leader-gap prompt.
TEST_DIRECTORY = Path("data/following_model_test_gap")
LABEL_CSV = TEST_DIRECTORY / "labels.csv"

ANSWER_FIELDS = [
    "sequence_id",
    "label",
    "model_id",
    "verdict",
    "confidence",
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
    "evidence",
    "status",
]


def model_slug(model_id: str) -> str:
    return model_id.split("/")[-1]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def image_paths(sequence_id: str) -> list[Path]:
    folder = vlm.OUTPUT_DIRECTORY / vlm.safe_name(sequence_id) / "images"
    return sorted(folder.glob("*.jpg"))


def run_model(model_id: str, labels: list[dict[str, str]], sequences: dict[str, dict]) -> list[dict]:
    answers_csv = TEST_DIRECTORY / f"answers_{model_slug(model_id)}.csv"
    if answers_csv.is_file():
        done = read_csv(answers_csv)
        if {row["sequence_id"] for row in done} >= {row["sequence_id"] for row in labels}:
            print(f"{model_id}: already done")
            return done

    model, processor = vlm.load_model(model_id)
    rows = []
    try:
        for label in labels:
            sequence_id = label["sequence_id"]
            images = image_paths(sequence_id)
            if sequence_id not in sequences or not images:
                print(f"  {sequence_id}: no sequence or images, skipped")
                continue
            try:
                raw = vlm.ask(model, processor, images, vlm.prompt_for(sequences[sequence_id]))
            except Exception as error:  # noqa: BLE001 - keep testing the other sequences
                raw = ""
                print(f"  {sequence_id}: model error {error}")
            answer = vlm.parse_answer(raw)
            with (TEST_DIRECTORY / f"raw_{model_slug(model_id)}.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"sequence_id": sequence_id, "raw": raw}, ensure_ascii=False) + "\n")
            row = {"sequence_id": sequence_id, "label": label["label"], "model_id": model_id, **answer}
            rows.append(row)
            print(f"  {sequence_id[:60]}: label={label['label']} verdict={answer['verdict']} "
                  f"states={answer['member_states']}")
    finally:
        vlm.ctl.release_model(model, processor)

    with answers_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=ANSWER_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def summarise(model_id: str, rows: list[dict]) -> dict:
    pairs = Counter((row["label"], row["verdict"]) for row in rows)
    clear = [row for row in rows if row["label"] in {"following", "not_following"}]
    correct = sum(1 for row in clear if row["verdict"] == row["label"])
    return {
        "model_id": model_id,
        "labelled": len(rows),
        "clear_labels": len(clear),
        "correct_on_clear": correct,
        "following_called_following": pairs[("following", "following")],
        "following_missed": pairs[("following", "not_following")] + pairs[("following", "unclear")],
        "not_following_called_following": pairs[("not_following", "following")],
        "not_following_called_not_following": pairs[("not_following", "not_following")],
        "not_following_called_unclear": pairs[("not_following", "unclear")],
        "unparsed": sum(1 for row in rows if row["status"] != "answered"),
    }


def main() -> None:
    labels = read_csv(LABEL_CSV)
    sequences = {s["sequence_id"]: s for s in vlm.load_sequences()}
    summaries = []
    for model_id in MODELS:
        print(f"== {model_id}")
        summaries.append(summarise(model_id, run_model(model_id, labels, sequences)))
        print(summaries[-1])
    with (TEST_DIRECTORY / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    main()
