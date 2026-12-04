"""Figures of the manuscript that are drawn here (Shadab, 2026-12-04).

    uv run --no-project --with matplotlib python paper_figures.py

Writes paper/figures/q1_concept.pdf (how Q1 is judged, drawn) and paper/figures/pairs_distributions.pdf (time
between the riders, gap sizes and group sizes) from figures/pairs.csv: one row per candidate pair of the
2026-11-23 run, without identifiers, written by `readme_figures.py export` on the machine with the run folder.
The funnel, the map and the continent bars are the README figures (readme_figures.py plot); the example frames
come from example_frames.py.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

OUT = Path("paper/figures")
DATA = Path("figures/pairs.csv")
LEADER, FOLLOWER, VEHICLE, GAP = "#dc2626", "#2563eb", "#52525b", "#16a34a"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "legend.frameon": False, "pdf.fonttype": 42,
})


def concept() -> None:
    """Three timelines at the riders' crossing point: same gap, a vehicle between them, no traffic."""
    cases = [
        ("a  Q1 yes: same gap", [(-4.6, -3.2), (6.4, 7.8)], (-1.6, 0.4), (0.6, 2.6), True),
        ("b  Q1 no: a vehicle between them", [(-4.6, -3.2), (1.0, 2.4), (8.6, 10.0)], (-1.6, 0.4), (3.6, 5.6),
         False),
        ("c  Unclear: no crossing traffic", [], (-1.6, 0.4), (0.6, 2.6), False),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.75), sharey=True)
    rows = {"Vehicles at the\ncrossing point": 2, "Leader in the band": 1, "Follower in the band": 0}
    for ax, (title, vehicles, leader, follower, gap) in zip(axes, cases):
        for start, end in vehicles:
            ax.add_patch(Rectangle((start, 1.72), end - start, 0.56, color=VEHICLE))
        ax.add_patch(Rectangle((leader[0], 0.72), leader[1] - leader[0], 0.56, color=LEADER))
        ax.add_patch(Rectangle((follower[0], -0.28), follower[1] - follower[0], 0.56, color=FOLLOWER))
        if gap:
            before, after = vehicles[0][1], vehicles[1][0]
            ax.annotate("", xy=(leader[0], 2.55), xytext=(before, 2.55),
                        arrowprops=dict(arrowstyle="<->", color=GAP, lw=0.9))
            ax.text((before + leader[0]) / 2, 2.72, r"$\leq$4 s", color=GAP, ha="center", fontsize=7)
            ax.annotate("", xy=(after, 2.55), xytext=(follower[1], 2.55),
                        arrowprops=dict(arrowstyle="<->", color=GAP, lw=0.9))
            ax.text((after + follower[1]) / 2, 2.72, r"$\leq$4 s", color=GAP, ha="center", fontsize=7)
            ax.axvspan(before, after, ymin=0.0, ymax=1.0, color=GAP, alpha=0.08, lw=0)
        ax.set_title(title, loc="left")
        ax.set_xlim(-6, 11)
        ax.set_ylim(-0.6, 3.1)
        ax.set_xlabel("Time (s)")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(list(rows.values()), list(rows.keys()))
    fig.tight_layout(w_pad=1.0)
    fig.savefig(OUT / "q1_concept.pdf")
    plt.close(fig)


def distributions() -> None:
    with DATA.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    def values(column: str, reasons: tuple[str, ...]) -> list[float]:
        return [float(r[column]) for r in rows if r["reason"] in reasons and r[column] not in ("", None)]

    groups = [
        ("Q1 yes (same gap)", ("decided_A",), FOLLOWER),
        ("Q1 no (different gaps)", ("decided_B",), LEADER),
        ("Unclear", tuple(sorted({r["reason"] for r in rows} - {"decided_A", "decided_B"})), "#a3a3a3"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.0))

    ax = axes[0]
    bins = [i * 0.25 for i in range(13)]
    for label, reasons, colour in groups:
        data = values("median_headway_seconds", reasons)
        ax.hist(data, bins=bins, density=True, histtype="step", lw=1.3, color=colour,
                label=f"{label}, n = {len(data):,}")
    ax.set_xlabel("Median time between neighbouring riders (s)")
    ax.set_ylabel("Density")
    ax.set_title("a  Headway in the sequence", loc="left")
    ax.set_ylim(0, 1.25)
    ax.legend(fontsize=6.3, loc="upper right")

    ax = axes[1]
    gaps = values("gap_seconds", ("decided_A",))
    ax.hist(gaps, bins=range(0, 13), color=GAP, alpha=0.75, edgecolor="white")
    ax.set_xlabel("Gap in crossing traffic (s)")
    ax.set_ylabel("Pairs")
    ax.set_title(f"b  Gap taken by Q1-yes pairs (n = {len(gaps)})", loc="left")

    ax = axes[2]
    sizes: dict[str, dict[int, int]] = {}
    for label, reasons, _ in groups[:2] + [("All candidates", tuple({r["reason"] for r in rows}), "#a3a3a3")]:
        counts: dict[int, int] = {}
        for r in rows:
            if r["reason"] in reasons:
                n = min(int(r["cyclist_count"] or 0), 6)
                counts[n] = counts.get(n, 0) + 1
        sizes[label] = counts
    xs = [2, 3, 4, 5, 6]
    width = 0.27
    for k, (label, colour) in enumerate(zip(sizes, [FOLLOWER, LEADER, "#a3a3a3"])):
        total = sum(sizes[label].values())
        ax.bar([x + (k - 1) * width for x in xs], [100 * sizes[label].get(x, 0) / total for x in xs], width,
               color=colour, label=label)
    ax.set_xticks(xs, ["2", "3", "4", "5", "6+"])
    ax.set_xlabel("Cyclists in the sequence")
    ax.set_ylabel("% of pairs")
    ax.set_title("c  Size of the crossing run", loc="left")
    ax.legend(fontsize=6.5)

    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "pairs_distributions.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    concept()
    distributions()
    print(f"{OUT}/q1_concept.pdf, {OUT}/pairs_distributions.pdf")
