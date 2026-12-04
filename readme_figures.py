"""
Figures for the README (Shadab, 2026-12-04).

    python readme_figures.py export   # on the machine with the run folder: writes figures/q1_by_country.csv
    python readme_figures.py plot     # anywhere: the interactive figures (HTML, Plotly embedded) and PNGs
    python readme_figures.py gif      # anywhere: figures/q1_idea.gif, a drawn animation of Q1 (no footage)

`export` uses gap_unclear.py's reasons on data/cyclist_gap_candidates.csv and writes one row per country
(counts only), the pipeline funnel in figures/pipeline_funnel.csv and one row per candidate pair without
identifiers in figures/pairs.csv (for paper_figures.py). `plot` reads those two files, so
the figures can be rebuilt from the repository alone. The HTML files embed Plotly (include_plotlyjs=True) so
that they also open through htmlpreview.github.io.
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

FIGURES = Path("figures")
COUNTRY_CSV = FIGURES / "q1_by_country.csv"
FUNNEL_CSV = FIGURES / "pipeline_funnel.csv"
REASONS = [
    "decided_A",
    "decided_B",
    "vehicle while riders on road",
    "traffic on one side only",
    "traffic, but none within 4 s either side",
    "no crossing traffic seen",
    "error or no data",
]
REASON_LABELS = {
    "decided_A": "Decided: same gap (Q1 yes)",
    "decided_B": "Decided: different gaps (Q1 no)",
    "vehicle while riders on road": "Vehicle while riders on the road",
    "traffic on one side only": "Traffic on one side only",
    "traffic, but none within 4 s either side": "Traffic, none within 4 s",
    "no crossing traffic seen": "No crossing traffic seen",
    "error or no data": "No data",
}
# decided in blues, the reasons for "unclear" in greys and a warm tone for the largest one
REASON_COLOURS = {
    "decided_A": "#1d4ed8",
    "decided_B": "#60a5fa",
    "vehicle while riders on road": "#a3a3a3",
    "traffic on one side only": "#737373",
    "traffic, but none within 4 s either side": "#d4d4d4",
    "no crossing traffic seen": "#f59e0b",
    "error or no data": "#e5e5e5",
}
MIN_MAP_CANDIDATES = 20  # countries with fewer candidate pairs are drawn grey on the map
FONT = dict(family="Open Sans, Arial, sans-serif", size=14)


# =============================================================================
# EXPORT (run folder)
# =============================================================================


def export() -> None:
    import gap_unclear as g

    csv.field_size_limit(10**9)
    with g.GAP_CSV.open(encoding="utf-8") as handle:
        gaps = list(csv.DictReader(handle))
    with g.CANDIDATE_CSV.open(encoding="utf-8") as handle:
        candidates = {r["sequence_id"]: r for r in csv.DictReader(handle)}
    with g.MAPPING_CSV.open(encoding="utf-8") as handle:
        mapping = {r["id"]: r for r in csv.DictReader(handle)}
    counts: dict[tuple[str, str, str], dict[str, int]] = defaultdict(lambda: dict.fromkeys(REASONS, 0))
    for gap in gaps:
        place = mapping.get(candidates.get(gap["sequence_id"], {}).get("mapping_id", ""), {})
        key = (place.get("country", "?"), place.get("iso3", ""), place.get("continent", "?"))
        counts[key][g.reason(gap)] += 1
    FIGURES.mkdir(exist_ok=True)
    with COUNTRY_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["country", "iso3", "continent", "candidates", *REASONS])
        for (country, iso3, continent), row in sorted(counts.items()):
            writer.writerow([country, iso3, continent, sum(row.values()), *(row[r] for r in REASONS)])

    # one row per candidate pair, without identifiers, for paper_figures.py
    with (FIGURES / "pairs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["reason", "continent", "cyclist_count", "median_headway_seconds", "gap_seconds",
                         "vehicle_before_seconds", "vehicle_after_seconds", "conflict_vehicles"])
        for gap in gaps:
            candidate = candidates.get(gap["sequence_id"], {})
            place = mapping.get(candidate.get("mapping_id", ""), {})
            writer.writerow([g.reason(gap), place.get("continent", ""), gap.get("cyclist_count", ""),
                             candidate.get("median_headway_seconds", ""), gap.get("gap_seconds", ""),
                             gap.get("vehicle_before_seconds", ""), gap.get("vehicle_after_seconds", ""),
                             gap.get("conflict_vehicles", "")])

    def count(path: str, column: str) -> int:
        with open(path, encoding="utf-8") as handle:
            return sum(r.get(column) == "yes" for r in csv.DictReader(handle))

    funnel = [
        ("Candidate leader-follower pairs", len(gaps)),
        ("Q1 decided from the tracks", sum(sum(v[r] for r in REASONS[:2]) for v in counts.values())),
        ("Camera not turning", count("data/cyclist_camera_motion.csv", "keep")),
        ("Both riders move against the scene", count("data/cyclist_rider_motion.csv", "both_move")),
    ]
    with FUNNEL_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "pairs"])
        writer.writerows(funnel)
    print(f"{len(counts)} countries -> {COUNTRY_CSV}; funnel -> {FUNNEL_CSV}")


# =============================================================================
# PLOT
# =============================================================================


def read_countries() -> list[dict]:
    with COUNTRY_CSV.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ("candidates", *REASONS):
            row[key] = int(row[key])
        row["decided"] = row["decided_A"] + row["decided_B"]
    return rows


def save(figure, name: str, width: int = 1000, height: int = 520) -> None:
    figure.update_layout(font=FONT, template="plotly_white", margin=dict(l=20, r=20, t=70, b=20))
    figure.write_html(FIGURES / f"{name}.html", include_plotlyjs=True, full_html=True)
    figure.write_image(FIGURES / f"{name}.png", width=width, height=height, scale=2)
    print(f"figures/{name}.html, .png")


def plot() -> None:
    import plotly.graph_objects as go

    rows = read_countries()
    with FUNNEL_CSV.open(encoding="utf-8") as handle:
        funnel = [(r["step"], int(r["pairs"])) for r in csv.DictReader(handle)]

    # 1. Pipeline funnel
    figure = go.Figure(go.Funnel(
        y=[s for s, _ in funnel], x=[n for _, n in funnel],
        texttemplate="%{value:,}<br>%{percentInitial:.1%}",
        marker=dict(color=["#93c5fd", "#3b82f6", "#1d4ed8", "#1e3a8a"]),
        hovertemplate="%{y}<br>%{x:,} pairs<br>%{percentInitial:.1%} of all candidates<extra></extra>",
    ))
    figure.update_layout(title="From candidate pairs to judged pairs (run of 2026-11-23)")
    save(figure, "pipeline_funnel", height=420)

    # 2. Why Q1 is unclear, by continent (shares)
    continents: dict[str, dict[str, int]] = defaultdict(lambda: dict.fromkeys(REASONS, 0))
    for row in rows:
        for reason in REASONS:
            continents[row["continent"]][reason] += row[reason]
    order = sorted(continents, key=lambda c: sum(continents[c].values()))
    figure = go.Figure()
    for reason in REASONS:
        if not any(continents[c][reason] for c in order):
            continue
        totals = [sum(continents[c].values()) for c in order]
        figure.add_bar(
            y=[f"{c} ({t:,})" for c, t in zip(order, totals)],
            x=[100 * continents[c][reason] / t for c, t in zip(order, totals)],
            customdata=[continents[c][reason] for c in order],
            name=REASON_LABELS[reason], orientation="h", marker_color=REASON_COLOURS[reason],
            hovertemplate="%{y}<br>" + REASON_LABELS[reason] + ": %{customdata:,} pairs (%{x:.1f}%)<extra></extra>",
        )
    figure.update_layout(
        barmode="stack", title="Why Q1 is decided or unclear, by continent (share of candidate pairs)",
        xaxis=dict(title="% of candidate pairs", range=[0, 100], ticksuffix="%"),
        legend=dict(orientation="h", y=-0.18, x=0), height=520,
    )
    save(figure, "q1_reasons_by_continent", height=560)

    # 3. Map: candidates per country, coloured by the share with Q1 decided (only countries with enough pairs
    # are coloured, so a handful of pairs cannot look like a high share)
    mapped = [r for r in rows if r["iso3"] and r["candidates"] >= MIN_MAP_CANDIDATES]
    few = [r for r in rows if r["iso3"] and r["candidates"] < MIN_MAP_CANDIDATES]
    figure = go.Figure(go.Choropleth(
        locations=[r["iso3"] for r in few], z=[0] * len(few), showscale=False,
        colorscale=[[0, "#d4d4d4"], [1, "#d4d4d4"]], marker_line_color="white", marker_line_width=0.5,
        customdata=[[r["country"], r["candidates"], r["decided"]] for r in few],
        hovertemplate=("<b>%{customdata[0]}</b><br>%{customdata[1]:,} candidate pairs (too few to colour)<br>"
                       "Q1 decided: %{customdata[2]:,}<extra></extra>"),
    ))
    figure.add_trace(go.Choropleth(
        locations=[r["iso3"] for r in mapped],
        z=[100 * r["decided"] / r["candidates"] for r in mapped],
        customdata=[[r["country"], r["candidates"], r["decided"], r["no crossing traffic seen"]] for r in mapped],
        colorscale="Blues", zmin=0, zmax=20, marker_line_color="white", marker_line_width=0.5,
        colorbar=dict(title="Q1 decided", ticksuffix="%"),
        hovertemplate=("<b>%{customdata[0]}</b><br>%{customdata[1]:,} candidate pairs<br>"
                       "Q1 decided: %{customdata[2]:,} (%{z:.1f}%)<br>"
                       "No crossing traffic seen: %{customdata[3]:,}<extra></extra>"),
    ))
    figure.update_geos(showframe=False, showcoastlines=False, projection_type="natural earth",
                       showcountries=True, countrycolor="#e5e5e5", landcolor="#f5f5f5", showland=True)
    figure.update_layout(title=f"Share of candidate pairs whose Q1 the tracks can decide ({len(mapped)} countries "
                               f"with at least {MIN_MAP_CANDIDATES} pairs; grey: fewer)")
    save(figure, "q1_decided_map", height=540)


# =============================================================================
# GIF: the Q1 idea, drawn
# =============================================================================


def gif() -> None:
    from PIL import Image, ImageDraw, ImageFont

    width, height, frames, fps = 900, 340, 96, 16
    panel = width // 2
    road_top, road_bottom = 120, 230
    leader_colour, follower_colour, car_colour = (220, 38, 38), (37, 99, 235), (82, 82, 91)

    def font(size: int):
        for name in ("Arial.ttf", "DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue
        return ImageFont.load_default()

    title_font, label_font = font(19), font(14)

    # cars drive left to right; the front of a car is at x = start + speed * frame (panel coordinates), and
    # a car covers the crossing point (x = panel / 2) while its front is between panel / 2 and panel / 2 + 70
    def cars(scenario: str) -> tuple[list[float], float]:
        speed = 9.0
        if scenario == "same":
            return [79, -297, -700], speed  # the crossing is free from frame 25 to 57: both riders cross in it
        return [79, -225, -585], speed  # a car passes the crossing at frames 50-58, between the riders

    def rider_y(frame: int, start: int) -> float:
        # waits below the road, then crosses upwards in 16 frames
        if frame < start:
            return road_bottom + 38
        t = min(1.0, (frame - start) / 16)
        return road_bottom + 38 - t * (road_bottom - road_top + 76)

    scenarios = [
        ("same", "Q1 yes: the Follower takes the Leader's gap", 28, 36),
        ("different", "Q1 no: a car passes between them", 28, 64),
    ]
    images = []
    for frame in range(frames):
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        for index, (scenario, title, leader_start, follower_start) in enumerate(scenarios):
            x0 = index * panel
            draw.rectangle([x0, road_top, x0 + panel - 1, road_bottom], fill=(229, 231, 235))
            for x in range(x0 + 10, x0 + panel, 40):
                for y in (road_top + 8, road_bottom - 8):
                    draw.line([x, y, x + 20, y], fill="white", width=3)
            starts, speed = cars(scenario)
            for start in starts:
                front = start + speed * frame
                left, right = max(x0, x0 + front - 70), min(x0 + panel - 1, x0 + front)
                if right - left > 2:  # the part of the car inside this panel
                    middle = (road_top + road_bottom) // 2
                    draw.rounded_rectangle([left, middle - 18, right, middle + 18], radius=6, fill=car_colour)
            crossing_x = x0 + panel // 2
            for label, colour, start, dx, anchor in (("Leader", leader_colour, leader_start, -17, "rm"),
                                                     ("Follower", follower_colour, follower_start, 17, "lm")):
                y = rider_y(frame, start)
                x = crossing_x + dx
                draw.ellipse([x - 9, y - 9, x + 9, y + 9], fill=colour)
                draw.rectangle([x - 15, y - 15, x + 15, y + 15], outline=colour, width=2)
                if y > road_bottom + 20 or y < road_top - 20:
                    draw.text((x + (-20 if anchor == "rm" else 20), y), label, fill=colour, font=label_font,
                              anchor=anchor)
            draw.text((x0 + 16, 18), title, fill=(28, 31, 36), font=title_font)
            draw.text((x0 + 16, height - 32), "cars drive left to right; riders cross upwards",
                      fill=(115, 115, 115), font=label_font)
            if index == 0:
                draw.line([panel, 0, panel, height], fill=(229, 231, 235), width=2)
        images.append(image)
    FIGURES.mkdir(exist_ok=True)
    images[0].save(FIGURES / "q1_idea.gif", save_all=True, append_images=images[1:],
                   duration=int(1000 / fps), loop=0, optimize=True)
    print("figures/q1_idea.gif")


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    {"export": export, "plot": plot, "gif": gif}.get(step, lambda: sys.exit(__doc__))()
