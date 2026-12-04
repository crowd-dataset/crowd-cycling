# crowd-cycling: do cyclists follow each other across the road?

[![Python Version](https://img.shields.io/badge/python-3.11.9-blue.svg)](https://www.python.org/downloads/release/python-3119/)
[![Package Manager: uv](https://img.shields.io/badge/package%20manager-uv-green)](https://docs.astral.sh/uv/)
[![Lint](https://github.com/crowd-dataset/crowd-cycling/actions/workflows/linter.yml/badge.svg)](https://github.com/crowd-dataset/crowd-cycling/actions/workflows/linter.yml)

When two cyclists cross a road one after the other, does the second one simply go when the first one goes?
This repository finds such pairs in dashcam footage from cities around the world (the
[CROWD](https://github.com/crowd-dataset) dataset) and judges each pair on two questions:

- **Q1.** Does the Follower appear to take the Leader's traffic behaviour into consideration?
- **Q2.** Do the two cyclists appear to know each other?

![Q1: the Follower takes the Leader's gap, or a car passes between them](figures/q1_idea.gif)

*Q1 from the tracks: the Follower rides through the same gap in crossing traffic as the Leader (left), or a
vehicle passes between the two (right). Drawn illustration, not footage.*

> **Figures are clickable.** Each chart below opens an interactive version (hover for counts, zoom, toggle
> series in the legend).

## Contents

- [The question: a 2x2 of following](#the-question-a-2x2-of-following)
- [How the pipeline works](#how-the-pipeline-works)
- [Where it stands](#where-it-stands)
- [Ground truth](#ground-truth)
- [Getting started](#getting-started)
- [Running the pipeline](#running-the-pipeline)
- [Configuration](#configuration)
- [Repository layout](#repository-layout)
- [Citation and contact](#citation-and-contact)

## The question: a 2x2 of following

The two answers put each Leader-Follower pair in one cell:

|                                        | **Know each other (Q2 yes)**     | **Do not know each other (Q2 no)** |
|----------------------------------------|----------------------------------|------------------------------------|
| **Follower considers the Leader (Q1 yes)** | riding as a unit                 | **cyclist following**              |
| **Follower decides on their own (Q1 no)**  | independently cautious friends   | incidental co-presence             |

*Cyclist following* is the cell of interest: a stranger taking their crossing decision from the cyclist in
front. Q1 is about the decision to cross (when and through which gap), not about riding close behind: two
cyclists in a bike-lane stream are not following each other in this sense.

## How the pipeline works

```mermaid
flowchart LR
    A["YOLO detector tracks<br/>(CROWD Parquet / CSV)"] --> B["analysis.py<br/>crossing runs and<br/>candidate pairs"]
    B --> C["gap_check.py<br/>Q1 from the gaps<br/>in crossing traffic"]
    C --> D["camera_motion.py<br/>drop turning cameras,<br/>write clips"]
    D --> E["rider_motion.py<br/>both riders move<br/>against the scene"]
    E --> F["companion_check.py<br/>Q2 from the tracks,<br/>2x2 cell"]
    B -.-> G["convoy_traffic_light_pipeline.py<br/>signal state at each crossing"]
    C -.-> H["gap_unclear.py<br/>why Q1 is unclear"]
```

<details>
<summary><b>What each stage does</b> (click to expand)</summary>

1. **`analysis.py`** cleans the detector rows, finds bicycle tracks that cross the road's centre band, groups
   cyclists who cross in the same direction one after the other (successive crossings), confirms each crossing
   (person-bicycle association, full road crossing, camera and static-object checks) and writes candidate
   pairs and confirmed crossing sequences to `data/`.
2. **`gap_check.py`** decides **Q1** from the vehicles around the crossing point: *A* when a vehicle closes
   the gap shortly before the Leader enters and shortly after the Follower leaves, with none in between (both
   went through the same gap); *B* when a vehicle passes between the two; otherwise *unclear*.
3. **`camera_motion.py`** measures the camera's own motion and drops pairs filmed while the camera car turns
   (parked bicycles then look like crossing riders). It writes an annotated clip of each kept pair.
4. **`rider_motion.py`** checks that both riders move against the scene, not just against the moving camera.
5. **`companion_check.py`** decides **Q2** from the tracks (time in view together, distance in body heights,
   riding side by side) and assigns the 2x2 cell. An optional vision-language-model check of companionship
   cues exists but is off: on test pairs it called every pair strangers.
6. **`convoy_traffic_light_pipeline.py`** adds the traffic-light state at each crossing (YOLO signal tracks,
   colour along the crossing timeline, Gemma only for unresolved stretches).
7. **`gap_unclear.py`** sorts the candidates by why Q1 is decided or unclear (figures below).

`cyclist_following_vlm.py` holds the helpers shared by stages 3 to 5, including frame-to-time conversion with
the video's true frame rate (the video key rounds 29.97 to 30, which put boxes up to ~2.5 s off late in long
videos).

</details>

## Where it stands

Run of 2026-11-23 over 28,794 detector files. Most candidate pairs cannot be judged on Q1 from the tracks:

[![Pipeline funnel](figures/pipeline_funnel.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-cycling/blob/main/figures/pipeline_funnel.html)

For **58%** of the 5,226 candidate pairs the tracks show no vehicle crossing the riders' path at all, so there
is no gap to take; the camera car itself is never in its own video, so a gap in front of it is not seen.
Another 22% have traffic on one side only. This holds on every continent:

[![Why Q1 is decided or unclear, by continent](figures/q1_reasons_by_continent.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-cycling/blob/main/figures/q1_reasons_by_continent.html)

The share of pairs whose Q1 can be decided differs between countries (1% in Japan, 15% in Bangladesh), so
comparisons between countries compare places where gaps are visible:

[![Share of pairs with Q1 decided, by country](figures/q1_decided_map.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-cycling/blob/main/figures/q1_decided_map.html)

<details>
<summary><b>The numbers behind the figures</b></summary>

| Why Q1 is decided or unclear | Pairs | Share |
|---|---:|---:|
| No crossing traffic seen | 3,047 | 58.3% |
| Traffic on one side only | 1,166 | 22.3% |
| Traffic, but none within 4 s of the riders | 495 | 9.5% |
| A vehicle while the riders are on the road | 187 | 3.6% |
| **Decided: same gap (Q1 A)** | 239 | 4.6% |
| **Decided: different gaps (Q1 B)** | 92 | 1.8% |

Per country: [`figures/q1_by_country.csv`](figures/q1_by_country.csv). Rebuild the figures with
`python readme_figures.py plot` (and `export` on the machine with the run folder; `gif` for the animation).

</details>

## Ground truth

Two reviewers judge 98 short clips (about 11 s each, the Leader boxed in red and the Follower in blue)
independently, in a web form that asks only Q1 and Q2 (yes or no, each with an optional comment). The form
never mentions the matrix or "cyclist following", each reviewer has a private link, and neither sees the
pipeline's labels or the other reviewer's answers. The 2x2 cell is derived from their answers afterwards.

- Analysis plan, written before any answer: [`docs/ground_truth/analysis_plan.md`](docs/ground_truth/analysis_plan.md)
  (reviewer agreement as Cohen's kappa per question, the reference label, the pipeline scored against it, what
  the set cannot show, and SHA-256 hashes of the frozen inputs).
- Review form: [`review/review_form.py`](review/review_form.py) (standard-library server) and
  [`review/review_form.html`](review/review_form.html).
- How the 98 clips were selected (it holds the pipeline's labels) is added once both reviewers have finished.

<details>
<summary><b>Tools used to build and check the review set</b></summary>

- `review_set.py`: builds a shuffled, blind folder of clips with a separate key.
- `clip_alignment.py`: checks the drawn boxes against YOLO on the clip frames, and redraws clips with the
  video's true frame rate or with only the Leader and Follower boxed.
- `vlm_2x2.py`: asks a vision-language model (Gemma 4 31B, Qwen3.8-27B via vLLM) Q1 and Q2 and compares with
  the pipeline. In tests so far the models were not reliable enough to serve as a judge.
- `following_model_test.py`: compares vision-language models on hand-labelled pairs.

</details>

## Getting started

Tested with **Python 3.11.9** and the [`uv`](https://docs.astral.sh/uv/) package manager.

```bash
git clone https://github.com/crowd-dataset/crowd-cycling.git
cd crowd-cycling
uv python install 3.11.9
uv sync --frozen
source .venv/bin/activate
```

On Windows activate with `.\.venv\Scripts\Activate.ps1` (PowerShell) or `.\.venv\Scripts\activate.bat` (cmd).

<details>
<summary><b>Installing uv, and fixing a permission error</b></summary>

Install `uv`:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows (PowerShell): `irm https://astral.sh/uv/install.ps1 | iex`. With Python and pip already
installed: `pip install uv`. Check with `uv --version`.

If `uv` reports `failed to create directory ... Permission denied (os error 13)`, the folder
`~/.local/share/uv` (macOS/Linux) or `%LOCALAPPDATA%\uv` (Windows) was created by another user (for example
with `sudo`). Take it back:

```bash
mkdir -p ~/.local/share/uv
chown -R "$(id -un)":"$(id -gn)" ~/.local/share/uv
chmod -R u+rwX ~/.local/share/uv
```

On Windows: `icacls "$env:LOCALAPPDATA\uv" /grant "$($env:UserName):(OI)(CI)F"`.

</details>

## Running the pipeline

Put the CROWD mapping (`mapping.csv`) and the detector output in the folders named in `config` (see
[Configuration](#configuration)), then run the stages in order:

```bash
python analysis.py                          # crossing runs, candidate pairs, confirmed sequences
python gap_check.py                         # Q1
python camera_motion.py                     # turning cameras, clips (downloads the videos it needs)
python rider_motion.py                      # both riders moving
python companion_check.py                   # Q2 and the 2x2 cell
python gap_unclear.py                       # why Q1 is unclear
```

`python run_pipeline.py` runs `analysis.py` and then `convoy_traffic_light_pipeline.py`. Every stage writes
CSV files to `data/`. `camera_motion.py` (the slow stage: it reads the videos) and `companion_check.py` skip
pairs already in their output, so a stopped run can be started again.

<details>
<summary><b>Output files</b></summary>

| File | Written by | One row per |
|---|---|---|
| `data/cyclist_convoy_candidates.csv`, `..._candidate_members.csv` | `analysis.py` | candidate group / member |
| `data/cyclist_crossing_events.csv` | `analysis.py` | confirmed crossing |
| `data/cyclist_crossing_sequences.csv`, `..._sequence_members.csv` | `analysis.py` | confirmed sequence / member |
| `data/cyclist_gap_candidates.csv` | `gap_check.py` | candidate, with Q1 and the measured gap |
| `data/cyclist_camera_motion.csv` and `data/cyclist_camera_motion/` | `camera_motion.py` | candidate, with `keep`; annotated clips |
| `data/cyclist_rider_motion.csv` | `rider_motion.py` | kept candidate, with `both_move` |
| `data/cyclist_companion_check.csv` | `companion_check.py` | kept candidate, with Q2 and the cell |

</details>

## Configuration

Settings are read from `config` (JSON); `default.config` shows the structure and is used when there is no
`config`. Server credentials go in `secret` (structure in `default.secret`) and never in `config`.

<details>
<summary><b>All settings</b></summary>

- **`mapping`**: CSV with the cities, countries and videos of the dataset.
- **`data`**: list of folders with the detector output (YOLO tracks, CSV or Parquet).
- **`videos`**: folder with the source videos (missing ones are downloaded from the file server when needed).
- **`ftp_base_url`**: base URL of the file server that holds the videos.
- **`countries_analyse`**: countries to include; empty for all.
- **`min_confidence`**: minimum YOLO confidence.
- **`boundary_left`**, **`boundary_right`**: horizontal limits (image share) of the road-crossing band.
- **`detector_frame_count_base`**: `1` for one-based detector frame counts (the project default), `0` for
  zero-based.
- **`successive_crossing_min_cyclists`**: minimum number of cyclists in a sequence.
- **`successive_crossing_max_headway_seconds`**: maximum time between neighbouring cyclists' crossings. It
  applies between neighbours, so A-B and B-C can form one sequence even if A-C is longer.
- **`successive_crossing_same_direction_only`**: if `true`, a crossing in the opposite direction breaks a
  sequence.
- **`convoy_prefilter_enabled`**: if `true`, form candidate groups before the strict crossing checks.
- **`convoy_candidate_max_lateral_offset`**: maximum vertical distance (image share) between neighbouring
  candidate tracks where they pass the centre line.
- **`successive_crossing_post_motion_*`**: how each cyclist moves after leaving the road (continue, turn,
  stop, reverse) and when that splits a sequence: `enabled`, the observation `window_seconds` and
  `tail_window_seconds`, `min_observation_seconds`, `exit_margin`, `min_forward_progress`,
  `continue_progress`, `turn_lateral_threshold`, `reverse_threshold`, `stationary_speed`,
  `min_stationary_seconds`, `min_confidence_for_split` and `allow_unknown`.
- **`logger_level`**: `debug`, `info`, `warning` or `error`.

</details>

## Repository layout

<details>
<summary><b>Files and folders</b></summary>

| Path | What it is |
|---|---|
| `analysis.py`, `utils/` | crossing detection and candidate pairs |
| `gap_check.py`, `camera_motion.py`, `rider_motion.py`, `companion_check.py` | the cyclist-following stages |
| `cyclist_following_vlm.py` | helpers shared by the stages (sequences, timing, clips) |
| `convoy_traffic_light_pipeline.py`, `run_pipeline.py` | traffic-light state at each crossing |
| `gap_unclear.py`, `footage_hours.py` | why Q1 is unclear (and the one-sided rule); footage per country |
| `readme_figures.py`, `paper_figures.py`, `example_frames.py` | README and paper figures; blurred example frames |
| `ground_truth_analysis.py` | analysis of the two-reviewer ground truth, as fixed in the plan |
| `review/` | the ground-truth review form |
| `review_set.py`, `clip_alignment.py`, `vlm_2x2.py`, `following_model_test.py` | tools for the review set |
| `docs/ground_truth/`, `docs/registered_report.md` | the analysis plan of the ground truth; Registered Report decision note |
| `figures/` | README figures: PNG, interactive HTML, and the data behind them |
| `common.py`, `custom_logger.py`, `logmod.py` | configuration and logging |

</details>

## Citation and contact

If you use this work for academic work please cite the following paper:

>

The code is open source and free to use. It is aimed for, but not limited to, academic research. We welcome
forks, pull requests and any contributions in the spirit of open science and open-source code. For inquiries
about collaboration, contact Md Shadab Alam (md_shadab_alam@outlook.com) or Pavlo Bazilinskyy
(pavlo.bazilinskyy@gmail.com).
