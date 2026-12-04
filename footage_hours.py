"""
Footage covered by a run, per country (Shadab, 2026-12-04).

    python footage_hours.py MAPPING_CSV (--data DIR | --names FILE) [--out CSV]

Counts, per country, the segments of the mapping that have a detector file, their hours (end minus start of
each segment), the videos and the cities, split by time of day (0 day, 1 night) and vehicle type as the mapping
codes them. --data takes a folder of detector files (CSV or Parquet, named video_start_fps); --names a text file
with one such file name per line (for a folder on another machine: ls DIR > names.txt).
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

import polars as pl

import analysis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("mapping", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path)
    source.add_argument("--names", type=Path)
    parser.add_argument("--out", type=Path, default=Path("footage_hours.csv"))
    args = parser.parse_args()

    names = (os.listdir(args.data) if args.data else
             [line.strip() for line in args.names.read_text(encoding="utf-8").splitlines() if line.strip()])
    available = set()
    for name in names:
        parsed = analysis._parse_csv_name(name)
        if parsed:
            available.add((parsed["video_id"], int(parsed["segment_start_seconds"])))

    rows: dict[str, dict] = defaultdict(lambda: {"segments": 0, "hours": 0.0, "videos": set(), "cities": set(),
                                                 "day_hours": 0.0, "night_hours": 0.0, "iso3": "", "continent": ""})
    mapping = pl.read_csv(args.mapping, infer_schema_length=0)
    continent = {r["id"]: r.get("continent", "") for r in mapping.iter_rows(named=True)}
    for segment in analysis._iter_mapping_segments(mapping):
        if (segment["video_id"], int(segment["segment_start_seconds"])) not in available:
            continue
        end = segment["segment_end_seconds"]
        hours = max(0.0, (float(end) - segment["segment_start_seconds"]) / 3600) if end is not None else 0.0
        row = rows[segment["country"]]
        row["segments"] += 1
        row["hours"] += hours
        row["videos"].add(segment["video_id"])
        row["cities"].add(segment["city"])
        row["iso3"] = segment["iso3"]
        row["continent"] = continent.get(segment["mapping_id"], "")
        key = "night_hours" if str(segment["time_of_day"]).strip() == "1" else "day_hours"
        row[key] += hours

    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["country", "iso3", "continent", "segments", "hours", "day_hours", "night_hours",
                         "videos", "cities"])
        for country, r in sorted(rows.items(), key=lambda item: -item[1]["hours"]):
            writer.writerow([country, r["iso3"], r["continent"], r["segments"], round(r["hours"], 2),
                             round(r["day_hours"], 2), round(r["night_hours"], 2), len(r["videos"]), len(r["cities"])])
    total = sum(r["hours"] for r in rows.values())
    segments = sum(r["segments"] for r in rows.values())
    print(f"{len(rows)} countries, {segments:,} segments, {total:,.1f} h -> {args.out}")


if __name__ == "__main__":
    main()
