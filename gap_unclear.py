"""
Why gap_check.py leaves Q1 unclear for most candidate pairs (Shadab, 2026-12-04).

gap_check.py decides Q1 (does the follower take the leader's traffic behaviour into account?) only when the tracks
show a gap in crossing traffic: A when both riders go through the same gap, B when a vehicle passes between them.
This script sorts every candidate by why it got its answer, from the columns gap_check.py writes:

- decided_A / decided_B: Q1 decided.
- no crossing traffic seen: no vehicle moving in depth covers the riders' crossing point at any time
  (conflict_vehicles == 0). The camera car itself is never seen, so a gap in front of it is not counted.
- vehicle while riders on road: a vehicle covers the crossing point while the riders are on the road, but not
  between the two riders, so there is no clean gap.
- traffic, but none within 4 s either side: crossing traffic exists, but not close enough to close a gap.
- traffic on one side only: a vehicle closes the gap on one side; the other side is open.

It prints the shares overall, by continent and for the countries with the most candidates, and the median
headway and group size per reason.

Inputs (run folder): data/cyclist_gap_candidates.csv, data/cyclist_convoy_candidates.csv and the mapping CSV
(MAPPING_CSV, for country and continent).
"""

from __future__ import annotations

import csv
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

GAP_CSV = Path("data/cyclist_gap_candidates.csv")
CANDIDATE_CSV = Path("data/cyclist_convoy_candidates.csv")
MAPPING_CSV = Path("mapping-2026-10-28.csv")
GAP_SECONDS = 4.0  # gap_check.GAP_BEFORE_MAX_SECONDS / GAP_AFTER_MAX_SECONDS
TOP_COUNTRIES = 15


def to_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def reason(row: dict[str, str]) -> str:
    if row.get("q1") in ("A", "B"):
        return "decided_" + row["q1"]
    if row.get("note"):
        return "error or no data"
    if int(row.get("conflict_vehicles") or 0) == 0:
        return "no crossing traffic seen"
    if int(row.get("vehicles_between") or 0) > 0:
        return "vehicle while riders on road"
    before, after = to_float(row.get("vehicle_before_seconds")), to_float(row.get("vehicle_after_seconds"))
    near_before = before is not None and before <= GAP_SECONDS
    near_after = after is not None and after <= GAP_SECONDS
    if not near_before and not near_after:
        return f"traffic, but none within {GAP_SECONDS:g} s either side"
    return "traffic on one side only"


def one_sided(row: dict[str, str]) -> str:
    """Secondary Q1 rule for pairs with traffic on one side only (Shadab, 2026-12-04; not the main Q1 rule).

    Both riders crossed in one opening in crossing traffic, with no vehicle between them, but the opening is
    closed by a vehicle on one side only: "after a vehicle" when a vehicle passed at most GAP_SECONDS before the
    leader entered (the riders went as soon as it had passed), "before a vehicle" when one arrived at most
    GAP_SECONDS after the follower left. Empty for every other pair.
    """
    if reason(row) != "traffic on one side only":
        return ""
    before = to_float(row.get("vehicle_before_seconds"))
    return "after a vehicle" if before is not None and before <= GAP_SECONDS else "before a vehicle"


def main() -> None:
    csv.field_size_limit(10**9)
    with GAP_CSV.open(encoding="utf-8") as handle:
        gaps = list(csv.DictReader(handle))
    with CANDIDATE_CSV.open(encoding="utf-8") as handle:
        candidates = {r["sequence_id"]: r for r in csv.DictReader(handle)}
    with MAPPING_CSV.open(encoding="utf-8") as handle:
        mapping = {r["id"]: r for r in csv.DictReader(handle)}

    rows = []
    for gap in gaps:
        candidate = candidates.get(gap["sequence_id"], {})
        place = mapping.get(candidate.get("mapping_id", ""), {})
        rows.append({
            "reason": reason(gap),
            "continent": place.get("continent", "?"),
            "country": place.get("country", "?"),
            "size": int(gap.get("cyclist_count") or 0),
            "headway": to_float(candidate.get("median_headway_seconds")),
        })

    total = len(rows)
    counts = Counter(r["reason"] for r in rows)
    print(f"{total} candidates")
    for name, count in counts.most_common():
        print(f"  {count:5d} {100 * count / total:5.1f}%  {name}")

    def group_table(key: str, limit: int | None = None) -> None:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            groups[r[key]].append(r)
        print(f"\nby {key}: candidates, decided A, decided B, share decided, share with no crossing traffic")
        for name, members in sorted(groups.items(), key=lambda item: -len(item[1]))[:limit]:
            a = sum(r["reason"] == "decided_A" for r in members)
            b = sum(r["reason"] == "decided_B" for r in members)
            none = sum(r["reason"] == "no crossing traffic seen" for r in members)
            n = len(members)
            print(f"  {name:20s} {n:5d}  A {a:4d}  B {b:3d}  decided {100 * (a + b) / n:5.1f}%  "
                  f"no traffic {100 * none / n:5.1f}%")
        decided = sum(any(r["reason"].startswith("decided") for r in m) for m in groups.values())
        print(f"  {len(groups)} {key} values, {decided} with at least one decided pair")

    group_table("continent")
    group_table("country", TOP_COUNTRIES)

    sides = Counter(one_sided(g) for g in gaps)
    print("\nsecondary rule, traffic on one side only (Q1 yes, one-sided):")
    for side in ("after a vehicle", "before a vehicle"):
        print(f"  {sides[side]:5d}  {side}")
    decided = sum(counts[r] for r in ("decided_A", "decided_B"))
    with_one_sided = decided + sides["after a vehicle"] + sides["before a vehicle"]
    share = 100 * with_one_sided / total
    print(f"  Q1 decided with the secondary rule: {with_one_sided:,} of {total:,} ({share:.1f}%)")

    print("\nmedian headway (s) and group size per reason")
    for name in counts:
        members = [r for r in rows if r["reason"] == name]
        headways = [r["headway"] for r in members if r["headway"] is not None]
        headway = statistics.median(headways) if headways else float("nan")
        size = statistics.median(r["size"] for r in members)
        print(f"  {name:40s} headway {headway:5.2f}  size {size:.0f}")


if __name__ == "__main__":
    main()
