"""
Analysis of the ground-truth review, as fixed in docs/ground_truth/analysis_plan.md (written 2026-12-04, before
any answer; Shadab).

    python ground_truth_analysis.py EXPORT_CSV [--consensus CONSENSUS_CSV] [--key KEY_CSV] [--out DIR]
    python ground_truth_analysis.py --simulate [--out DIR]      # test run on made-up answers

Inputs:
- EXPORT_CSV: the review form's export (/export.csv): clip, city, country and, per reviewer N,
  reviewer_N_q1, reviewer_N_q1_comment, reviewer_N_q2, reviewer_N_q2_comment, reviewer_N_cell.
- KEY_CSV (default clips/ground_truth_key.csv, kept out of git): review_clip, pipeline_q1 (A, B or none),
  pipeline_q2 (A, B or empty), pipeline_category and in_review_set. Q1 A = the follower considers the leader
  (yes); Q2 A = they know each other (yes).
- CONSENSUS_CSV (optional, after the reviewers have discussed their disagreements): clip, q1, q2 (yes, no or
  empty when unresolved) and excluded (yes when the reviewers found that a box is not on a person riding a
  bicycle, or that the two do not cross one after the other). Without it, only clips on which the two agree
  have a reference answer.

Outputs in DIR (default data/ground_truth_analysis): summary.json and summary.md (every number of the plan),
reference.csv (one row per clip) and agreement.pdf (the figure of the manuscript).

Plan, section 4: Cohen's kappa and percent agreement per question and for the derived cell, with 95% intervals
from 10,000 bootstrap resamples of clips (seed 20261204), and each reviewer's share of yes. Section 5: the
reference label. Section 6: exclusions. Section 7: the pipeline against the reference for Q1 (all clips with a
pipeline Q1), Q2 (all clips with a pipeline Q2) and the cell, with Wilson 95% intervals; the primary measure is
the share of the pipeline's cyclist-following clips (Q1 yes, Q2 no) whose reference cell is cyclist following.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Optional

KEY_CSV = Path("clips/ground_truth_key.csv")
OUT_DIR = Path("data/ground_truth_analysis")
SEED = 20261204
BOOTSTRAP = 10_000
REVIEWERS = ("1", "2")
QUESTIONS = ("q1", "q2")
CELLS = {("yes", "no"): "cyclist following", ("yes", "yes"): "riding as a unit",
         ("no", "yes"): "independently cautious friends", ("no", "no"): "incidental co-presence"}
PIPELINE = {"A": "yes", "B": "no"}


def cell(q1: str, q2: str) -> str:
    return CELLS.get((q1, q2), "")


# =============================================================================
# STATISTICS
# =============================================================================


def cohen_kappa(a: list[str], b: list[str]) -> Optional[float]:
    """Cohen's kappa for two raters over the same items (None when there are no items or no variation)."""
    n = len(a)
    if n == 0:
        return None
    labels = sorted(set(a) | set(b))
    observed = sum(x == y for x, y in zip(a, b)) / n
    expected = sum((a.count(c) / n) * (b.count(c) / n) for c in labels)
    if expected >= 1.0:
        return None
    return (observed - expected) / (1 - expected)


def bootstrap_kappa(a: list[str], b: list[str], rng: random.Random) -> tuple[Optional[float], Optional[float]]:
    n = len(a)
    if n == 0:
        return None, None
    values = []
    for _ in range(BOOTSTRAP):
        idx = [rng.randrange(n) for _ in range(n)]
        k = cohen_kappa([a[i] for i in idx], [b[i] for i in idx])
        if k is not None:
            values.append(k)
    if not values:
        return None, None
    values.sort()
    return values[int(0.025 * len(values))], values[min(len(values) - 1, int(0.975 * len(values)))]


def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[Optional[float], Optional[float]]:
    if n == 0:
        return None, None
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def proportion(successes: int, n: int) -> dict:
    low, high = wilson(successes, n)
    return {"k": successes, "n": n, "share": successes / n if n else None, "ci95": [low, high]}


# =============================================================================
# DATA
# =============================================================================


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def load_key(path: Path) -> dict[str, dict[str, str]]:
    return {r["review_clip"]: r for r in read_csv(path) if r.get("in_review_set") == "yes" and r.get("review_clip")}


def simulate(key: dict[str, dict[str, str]], rng: random.Random) -> list[dict[str, str]]:
    """Made-up answers for testing: each reviewer copies the pipeline with noise."""
    rows = []
    for clip, k in sorted(key.items()):
        row = {"clip": clip}
        for r in REVIEWERS:
            q1 = PIPELINE.get(k.get("pipeline_q1", ""), rng.choice(["yes", "no"]))
            q2 = PIPELINE.get(k.get("pipeline_q2", ""), "no")
            if rng.random() < 0.25:
                q1 = "no" if q1 == "yes" else "yes"
            if rng.random() < 0.1:
                q2 = "no" if q2 == "yes" else "yes"
            row[f"reviewer_{r}_q1"], row[f"reviewer_{r}_q2"] = q1, q2
        rows.append(row)
    return rows


# =============================================================================
# ANALYSIS
# =============================================================================


def analyse(export: list[dict[str, str]], key: dict[str, dict[str, str]],
            consensus: Optional[dict[str, dict[str, str]]]) -> tuple[dict, list[dict]]:
    rng = random.Random(SEED)
    answers = {r["clip"]: r for r in export if r.get("clip") in key}
    summary: dict = {"clips_in_set": len(key), "clips_in_export": len(answers), "seed": SEED, "bootstrap": BOOTSTRAP}

    # Section 4: agreement between the reviewers (first answers only)
    agreement = {}
    for item in (*QUESTIONS, "cell"):
        pairs = []
        for row in answers.values():
            values = []
            for r in REVIEWERS:
                q1, q2 = row.get(f"reviewer_{r}_q1", ""), row.get(f"reviewer_{r}_q2", "")
                values.append(cell(q1, q2) if item == "cell" else (q1 if item == "q1" else q2))
            if all(values):
                pairs.append(values)
        a, b = [p[0] for p in pairs], [p[1] for p in pairs]
        low, high = bootstrap_kappa(a, b, rng)
        agreement[item] = {
            "n": len(pairs),
            "percent_agreement": 100 * sum(x == y for x, y in pairs) / len(pairs) if pairs else None,
            "kappa": cohen_kappa(a, b), "kappa_ci95": [low, high],
            "share_yes": ({f"reviewer_{r}": (sum(v == "yes" for v in col) / len(col) if col else None)
                           for r, col in zip(REVIEWERS, (a, b))} if item != "cell" else None),
        }
    summary["agreement"] = agreement

    # Sections 5 and 6: reference label and exclusions
    reference = []
    for clip, k in sorted(key.items()):
        row = answers.get(clip, {})
        ref = {"clip": clip, "pipeline_q1": PIPELINE.get(k.get("pipeline_q1", ""), ""),
               "pipeline_q2": PIPELINE.get(k.get("pipeline_q2", ""), ""), "excluded": "no"}
        for q in QUESTIONS:
            given = [row.get(f"reviewer_{r}_{q}", "") for r in REVIEWERS]
            agreed = given[0] if given[0] and given[0] == given[1] else ""
            if consensus is not None and clip in consensus:
                agreed = consensus[clip].get(q, "") or agreed
            ref[f"reference_{q}"] = agreed
        if consensus is not None and consensus.get(clip, {}).get("excluded", "").lower() == "yes":
            ref["excluded"] = "yes"
        ref["pipeline_cell"] = cell(ref["pipeline_q1"], ref["pipeline_q2"])
        ref["reference_cell"] = cell(ref["reference_q1"], ref["reference_q2"])
        reference.append(ref)
    used = [r for r in reference if r["excluded"] == "no"]
    summary["excluded"] = sum(r["excluded"] == "yes" for r in reference)
    summary["unresolved"] = {q: sum(not r[f"reference_{q}"] for r in used) for q in QUESTIONS}

    # Section 7: the pipeline against the reference
    pipeline = {}
    for q in QUESTIONS:
        rows = [r for r in used if r[f"pipeline_{q}"] and r[f"reference_{q}"]]
        table = {f"pipeline_{p}_reference_{t}": sum(r[f"pipeline_{q}"] == p and r[f"reference_{q}"] == t for r in rows)
                 for p in ("yes", "no") for t in ("yes", "no")}
        pipeline[q] = {
            "n": len(rows), "table": table,
            "accuracy": proportion(sum(r[f"pipeline_{q}"] == r[f"reference_{q}"] for r in rows), len(rows)),
            "kappa": cohen_kappa([r[f"pipeline_{q}"] for r in rows], [r[f"reference_{q}"] for r in rows]),
            "yes_confirmed": proportion(table["pipeline_yes_reference_yes"],
                                        table["pipeline_yes_reference_yes"] + table["pipeline_yes_reference_no"]),
            "no_confirmed": proportion(table["pipeline_no_reference_no"],
                                       table["pipeline_no_reference_no"] + table["pipeline_no_reference_yes"]),
        }
    rows = [r for r in used if r["pipeline_cell"] and r["reference_cell"]]
    cells = list(CELLS.values())
    pipeline["cell"] = {
        "n": len(rows),
        "table": {p: {t: sum(r["pipeline_cell"] == p and r["reference_cell"] == t for r in rows) for t in cells}
                  for p in cells},
        "accuracy": proportion(sum(r["pipeline_cell"] == r["reference_cell"] for r in rows), len(rows)),
    }
    following = [r for r in rows if r["pipeline_cell"] == "cyclist following"]
    pipeline["primary_following_confirmed"] = proportion(
        sum(r["reference_cell"] == "cyclist following" for r in following), len(following))
    not_riding = [r for r in reference if not r["pipeline_q1"]]
    pipeline["pipeline_not_riding"] = [
        {k: r[k] for k in ("clip", "reference_q1", "reference_q2", "excluded")} for r in not_riding
    ]
    summary["pipeline"] = pipeline
    return summary, reference


# =============================================================================
# OUTPUT
# =============================================================================


def fmt(x: Optional[float], digits: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def write_markdown(summary: dict, path: Path) -> None:
    a, p = summary["agreement"], summary["pipeline"]
    lines = [f"# Ground-truth review: results ({summary['clips_in_export']} of {summary['clips_in_set']} clips)", "",
             "## Agreement between the reviewers (first answers)", "",
             "| | n | agreement | kappa (95% CI) | yes, reviewer 1 / 2 |", "|---|---:|---:|---|---|"]
    for item in (*QUESTIONS, "cell"):
        x = a[item]
        yes = "" if not x["share_yes"] else " / ".join(fmt(v) for v in x["share_yes"].values())
        lines.append(f"| {item} | {x['n']} | {fmt(x['percent_agreement'], 1)}% | {fmt(x['kappa'])} "
                     f"({fmt(x['kappa_ci95'][0])} to {fmt(x['kappa_ci95'][1])}) | {yes} |")
    lines += ["", f"Excluded: {summary['excluded']}; unresolved: Q1 {summary['unresolved']['q1']}, "
                  f"Q2 {summary['unresolved']['q2']}.", "", "## The pipeline against the reference", ""]
    for q in QUESTIONS:
        x = p[q]
        lines.append(f"- {q}: accuracy {x['accuracy']['k']}/{x['n']} = {fmt(x['accuracy']['share'])} "
                     f"({fmt(x['accuracy']['ci95'][0])} to {fmt(x['accuracy']['ci95'][1])}), kappa {fmt(x['kappa'])}; "
                     f"pipeline yes confirmed {x['yes_confirmed']['k']}/{x['yes_confirmed']['n']}, "
                     f"pipeline no confirmed {x['no_confirmed']['k']}/{x['no_confirmed']['n']}")
    c, prim = p["cell"], p["primary_following_confirmed"]
    lines += [f"- cell: accuracy {c['accuracy']['k']}/{c['n']} = {fmt(c['accuracy']['share'])}",
              f"- **primary**: pipeline cyclist following confirmed {prim['k']}/{prim['n']} = {fmt(prim['share'])} "
              f"({fmt(prim['ci95'][0])} to {fmt(prim['ci95'][1])})", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def plot(summary: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.2), gridspec_kw={"width_ratios": [1.0, 0.8, 0.8]})
    ax = axes[0]
    items = ["q1", "q2", "cell"]
    labels = ["Q1", "Q2", "Cell"]
    for i, item in enumerate(items):
        x = summary["agreement"][item]
        if x["kappa"] is None:
            continue
        low, high = x["kappa_ci95"]
        ax.errorbar(i, x["kappa"], yerr=[[x["kappa"] - low], [high - x["kappa"]]], fmt="o", color="#1d4ed8", capsize=3)
    ax.axhline(0.6, ls="--", lw=0.8, color="#a3a3a3")
    ax.set_xticks(range(3), labels)
    ax.set_ylim(-0.1, 1.0)
    ax.set_ylabel("Cohen's kappa (95% CI)")
    ax.set_title("a  Reviewer agreement", loc="left", fontweight="bold")
    panels = ((axes[1], "q1", "b  Q1"), (axes[2], "q2", "c  Q2"))
    for ax, q, title in panels:
        t = summary["pipeline"][q]["table"]
        m = [[t["pipeline_yes_reference_yes"], t["pipeline_yes_reference_no"]],
             [t["pipeline_no_reference_yes"], t["pipeline_no_reference_no"]]]
        ax.imshow(m, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, m[i][j], ha="center", va="center", fontsize=9)
        ax.set_xticks([0, 1], ["yes", "no"])
        ax.set_yticks([0, 1], ["yes", "no"])
        ax.set_xlabel("Reference")
        ax.set_ylabel("Pipeline")
        ax.set_title(title, loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("export", nargs="?", type=Path)
    parser.add_argument("--consensus", type=Path)
    parser.add_argument("--key", type=Path, default=KEY_CSV)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--simulate", action="store_true", help="made-up answers, to test the code")
    args = parser.parse_args()
    key = load_key(args.key)
    if args.simulate:
        export = simulate(key, random.Random(1))
    elif args.export:
        export = read_csv(args.export)
    else:
        parser.error("give EXPORT_CSV or --simulate")
    consensus = {r["clip"]: r for r in read_csv(args.consensus)} if args.consensus else None
    summary, reference = analyse(export, key, consensus)
    summary["simulated"] = bool(args.simulate)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    write_markdown(summary, args.out / "summary.md")
    with (args.out / "reference.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(reference[0]))
        writer.writeheader()
        writer.writerows(reference)
    plot(summary, args.out / "agreement.pdf")
    print((args.out / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
