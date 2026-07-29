"""Map free car traffic light relevance for cyclist crossing analysis.

The camera is assumed to be mounted on a car. The selected signal is therefore
the motor vehicle traffic light most likely to control the ego car approach at
the cyclist crossing. Selection uses a local image space car approach estimate,
signal type, pictogram, timing and temporal consistency. It does not require
GPS, vehicle localisation, an HD map, or a fixed image crop. A soft adaptive
approach corridor is used to suppress signals that are likely to control cross
traffic while retaining an explicit ``unknown`` outcome when evidence is weak.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from typing import Any, Iterable

try:
    from utils.ego_lane import calibrate_approach_estimate
except Exception:  # pragma: no cover
    from ego_lane import calibrate_approach_estimate  # type: ignore


NON_CAR_SIGNAL_KEYWORDS = {
    "bicycle": ("bicycle", "bike", "cycle", "cyclist"),
    "pedestrian": ("pedestrian", "walking", "walk", "person"),
    "public_transport": ("tram", "bus", "transit", "rail"),
}
CAR_SIGNAL_KEYWORDS = (
    "circle",
    "arrow",
    "straight",
    "left",
    "right",
    "red",
    "green",
    "yellow",
    "off",
    "traffic_light",
    "trafficlight",
)


def simplify_state(class_name: str) -> str:
    name = str(class_name or "").lower()
    if not name:
        return "unknown"
    if name == "off" or name.endswith("_off"):
        return "off"
    if "red_yellow" in name:
        return "red_yellow"
    if "green" in name:
        return "green"
    if "yellow" in name:
        return "yellow"
    if "red" in name:
        return "red"
    return "unknown"


def collapse_state_to_control_state(state: str) -> str:
    """Collapse detailed colours into the project level control state."""
    name = str(state or "").lower().strip()
    if name in {"red", "yellow", "red_yellow"}:
        return "non_green"
    if name == "green":
        return "green"
    if name == "off":
        return "off"
    return "unknown"


def raw_class_to_control_state(raw_class: str) -> str:
    return collapse_state_to_control_state(simplify_state(raw_class))


def classify_signal_type(raw_class: str) -> str:
    """Classify a detector class into a broad road user signal type.

    KASTEL car signal classes such as ``circle_red`` and ``arrow_left_green``
    are treated as car signals. Explicit bicycle, pedestrian, tram and bus
    classes are excluded from primary relevance selection.
    """
    name = str(raw_class or "").lower().replace("-", "_").strip()
    if not name:
        return "unknown"
    for signal_type, keywords in NON_CAR_SIGNAL_KEYWORDS.items():
        if any(keyword in name for keyword in keywords):
            return signal_type
    if any(keyword in name for keyword in CAR_SIGNAL_KEYWORDS):
        return "car"
    return "unknown"


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    return number if math.isfinite(number) else float(default)


def _centre_distance(a: dict, b: dict) -> float:
    ax = _safe_float(a.get("centre_x"), 0.5)
    ay = _safe_float(a.get("centre_y"), 0.5)
    bx = _safe_float(b.get("centre_x"), 0.5)
    by = _safe_float(b.get("centre_y"), 0.5)
    return math.hypot(ax - bx, ay - by)


def _empty_result(
    *,
    visible: bool,
    reason: str,
    notes: str,
    observations: Iterable[dict] = (),
    all_candidates: list[dict] | None = None,
) -> dict:
    observation_list = list(observations)
    return {
        "traffic_light_visible": bool(visible),
        "traffic_light_state": "unknown",
        "traffic_light_raw_class": "",
        "traffic_light_confidence": 0.0,
        "traffic_light_frame": -1,
        "traffic_light_bbox": "",
        "traffic_light_detection_count": len(observation_list),
        "traffic_light_state_votes": "{}",
        "traffic_light_relevance": str(reason),
        "traffic_light_notes": str(notes),
        "traffic_light_all_detections": json.dumps(
            all_candidates if all_candidates is not None else observation_list,
            sort_keys=True,
        ),
        "traffic_light_selected_score": 0.0,
        "traffic_light_second_best_score": 0.0,
        "traffic_light_relevance_margin": 0.0,
        "traffic_light_ambiguous": True,
        "_selected_observations": [],
        "_eligible_candidate_count": 0,
        "_candidate_count": len(all_candidates or []),
    }


def car_pictogram_score(raw_class: str) -> tuple[float, str]:
    """Return a normalised compatibility score for a car approach signal."""
    raw = str(raw_class or "").lower()
    if raw.startswith("circle_") or raw in {"red", "green", "yellow", "off"}:
        return 1.0, "car_circle_or_state_signal"
    if "straight" in raw:
        return 0.95, "car_straight_arrow_signal"
    if "left" in raw or "right" in raw:
        return 0.55, "car_turn_arrow_signal"
    if classify_signal_type(raw) == "car":
        return 0.75, "other_car_signal"
    return 0.50, "unknown_pictogram"


def forward_pictogram_score(raw_class: str) -> tuple[float, str]:
    """Backward compatible pictogram bonus used by older callers."""
    score, reason = car_pictogram_score(raw_class)
    return (score - 0.75) * 0.40, reason


def pictogram_match_score(raw_class: str, ego_manoeuvre: str) -> tuple[float, str]:
    """Backward compatible wrapper; future ego manoeuvre is not used."""
    _ = ego_manoeuvre
    return forward_pictogram_score(raw_class)


def cluster_observations(
    observations: list[dict],
    *,
    distance_threshold: float = 0.075,
) -> list[list[dict]]:
    """Cluster repeated detections of the same physical signal in image space."""
    clusters: list[list[dict]] = []
    centres: list[dict] = []
    ordered = sorted(
        observations,
        key=lambda item: (
            int(item.get("frame", -1) or -1),
            -_safe_float(item.get("confidence"), 0.0),
        ),
    )
    for observation in ordered:
        assigned_index: int | None = None
        best_distance = float("inf")
        for index, centre in enumerate(centres):
            distance = _centre_distance(observation, centre)
            if distance <= float(distance_threshold) and distance < best_distance:
                assigned_index = index
                best_distance = distance
        if assigned_index is None:
            clusters.append([observation])
            centres.append(
                {
                    "centre_x": _safe_float(observation.get("centre_x"), 0.5),
                    "centre_y": _safe_float(observation.get("centre_y"), 0.5),
                }
            )
            continue

        clusters[assigned_index].append(observation)
        weights = [
            max(0.05, _safe_float(item.get("confidence"), 0.0))
            for item in clusters[assigned_index]
        ]
        total = sum(weights) or 1.0
        centres[assigned_index]["centre_x"] = sum(
            weight * _safe_float(item.get("centre_x"), 0.5)
            for item, weight in zip(clusters[assigned_index], weights)
        ) / total
        centres[assigned_index]["centre_y"] = sum(
            weight * _safe_float(item.get("centre_y"), 0.5)
            for item, weight in zip(clusters[assigned_index], weights)
        ) / total
    return clusters


def _weighted_geometry(cluster: list[dict]) -> tuple[float, float, float]:
    weights = [
        max(0.05, _safe_float(observation.get("confidence"), 0.0))
        for observation in cluster
    ]
    total = sum(weights) or 1.0
    centre_x = sum(
        weight * _safe_float(observation.get("centre_x"), 0.5)
        for observation, weight in zip(cluster, weights)
    ) / total
    centre_y = sum(
        weight * _safe_float(observation.get("centre_y"), 0.5)
        for observation, weight in zip(cluster, weights)
    ) / total
    area = sum(
        weight * _safe_float(observation.get("box_area_ratio"), 0.0)
        for observation, weight in zip(cluster, weights)
    ) / total
    return centre_x, centre_y, area


def _approach_values(approach_estimate: dict[str, Any] | None) -> tuple[float, float, str]:
    estimate = calibrate_approach_estimate(approach_estimate)
    anchor_x = _safe_float(estimate.get("anchor_x"), 0.5)
    confidence = max(0.0, min(1.0, _safe_float(estimate.get("confidence"), 0.0)))
    method = str(estimate.get("method") or "camera_centre_fallback")
    return anchor_x, confidence, method


def _approach_diagnostics(approach_estimate: dict[str, Any] | None) -> dict[str, float]:
    estimate = calibrate_approach_estimate(approach_estimate)
    return {
        "raw_anchor_x": _safe_float(estimate.get("raw_anchor_x"), 0.5),
        "raw_confidence": max(
            0.0, min(1.0, _safe_float(estimate.get("raw_confidence"), 0.0))
        ),
        "optical_axis_prior_score": max(
            0.0,
            min(
                1.0,
                _safe_float(estimate.get("optical_axis_prior_score"), 1.0),
            ),
        ),
    }


def infer_signal_placement_regime(
    *,
    country: str = "",
    region: str = "",
    iso3: str = "",
    configured: str = "auto",
) -> str:
    """Return a conservative signal placement prior for known jurisdictions.

    This is deliberately a small, auditable list rather than an assumed global
    classification. Unknown locations stay ``auto`` so geometry and temporal
    evidence remain decisive. Callers may explicitly provide ``near_side``,
    ``far_side`` or ``mixed`` when a local standard is available.
    """
    requested = str(configured or "auto").strip().lower().replace("-", "_")
    aliases = {
        "near": "near_side",
        "far": "far_side",
        "near_side": "near_side",
        "far_side": "far_side",
        "mixed": "mixed",
        "auto": "auto",
        "unknown": "auto",
    }
    if requested not in aliases:
        raise ValueError(
            "signal placement regime must be auto, near_side, far_side or mixed"
        )
    requested = aliases[requested]
    if requested != "auto":
        return requested

    code = str(iso3 or "").strip().upper()
    country_name = str(country or "").strip().lower()
    region_name = str(region or "").strip().lower()

    if code == "NLD" or country_name in {"netherlands", "the netherlands"}:
        return "near_side"
    if code == "GBR" or country_name in {
        "united kingdom",
        "great britain",
        "england",
        "scotland",
        "wales",
    }:
        return "mixed"
    if code == "USA" or country_name in {"united states", "united states of america"}:
        return "far_side"
    if (code == "CAN" or country_name == "canada") and region_name in {
        "on",
        "ontario",
    }:
        return "far_side"
    return "auto"


def _pictogram_family(raw_class: str) -> str:
    name = str(raw_class or "").lower().replace("-", "_")
    if "bicycle" in name or "bike" in name or "cycle" in name:
        return "bicycle"
    if "left" in name:
        return "left"
    if "right" in name:
        return "right"
    if "straight" in name:
        return "straight"
    if "circle" in name or name in {"red", "yellow", "green", "off"}:
        return "circle"
    return "unknown"


def _candidate_state_history(candidate: dict) -> dict[int, str]:
    """Return the strongest control-state observation for every sampled frame."""
    strongest: dict[int, tuple[float, str]] = {}
    for observation in candidate.get("observations") or []:
        frame = int(observation.get("frame", -1) or -1)
        raw_class = str(observation.get("raw_class") or "")
        state = collapse_state_to_control_state(
            str(observation.get("state") or simplify_state(raw_class))
        )
        confidence = _safe_float(
            observation.get("confidence", observation.get("score", 0.0)),
            0.0,
        )
        current = strongest.get(frame)
        if current is None or confidence > current[0]:
            strongest[frame] = (confidence, state)
    return {frame: value[1] for frame, value in strongest.items()}


def _compatible_signal_pair_score(
    first: dict,
    second: dict,
    *,
    anchor_x: float,
    placement_regime: str,
) -> tuple[float, str]:
    """Score evidence that two boxes are duplicate heads for one approach.

    Duplicate heads must have a plausible bounded separation. The previous
    monotonic separation reward incorrectly treated opposite-corner cross
    traffic signals as a strong pair on wide North American intersections.
    """
    if first is second:
        return 0.0, "same_candidate"
    if first.get("signal_type") != "car" or second.get("signal_type") != "car":
        return 0.0, "non_car_candidate"
    if first.get("state") not in {"green", "non_green", "off"}:
        return 0.0, "unknown_state"
    if first.get("state") != second.get("state"):
        return 0.0, "different_control_state"
    if first.get("raw_state") != second.get("raw_state"):
        return 0.0, "different_raw_state"

    first_family = _pictogram_family(str(first.get("raw_class") or ""))
    second_family = _pictogram_family(str(second.get("raw_class") or ""))
    if (
        first_family != second_family
        and "unknown" not in {first_family, second_family}
    ):
        return 0.0, "different_pictogram"

    first_x = _safe_float(first.get("centre_x"), 0.5)
    second_x = _safe_float(second.get("centre_x"), 0.5)
    first_y = _safe_float(first.get("centre_y"), 0.5)
    second_y = _safe_float(second.get("centre_y"), 0.5)
    horizontal_separation = abs(first_x - second_x)
    vertical_separation = abs(first_y - second_y)

    regime = str(placement_regime or "auto")
    minimum_separation = {
        "near_side": 0.10,
        "mixed": 0.12,
        "auto": 0.12,
        "far_side": 0.12,
    }.get(regime, 0.12)
    maximum_separation = {
        "near_side": 0.38,
        "mixed": 0.46,
        "auto": 0.44,
        "far_side": 0.50,
    }.get(regime, 0.44)
    expected_separation = {
        "near_side": 0.20,
        "mixed": 0.25,
        "auto": 0.24,
        "far_side": 0.28,
    }.get(regime, 0.24)
    separation_sigma = {
        "near_side": 0.10,
        "mixed": 0.13,
        "auto": 0.12,
        "far_side": 0.14,
    }.get(regime, 0.12)

    if vertical_separation > 0.09:
        return 0.0, "implausible_pair_vertical_separation"
    if horizontal_separation < minimum_separation:
        return 0.0, "pair_heads_too_close"
    if horizontal_separation > maximum_separation:
        return 0.0, "pair_heads_too_far_apart"

    first_history = _candidate_state_history(first)
    second_history = _candidate_state_history(second)
    common_frames = set(first_history).intersection(second_history)
    if common_frames:
        agreement = sum(
            first_history[frame] == second_history[frame]
            for frame in common_frames
        ) / len(common_frames)
        if agreement < 0.80:
            return 0.0, "state_history_disagreement"
        history_score = float(agreement)
        history_reason = "overlapping_state_history"
    else:
        history_score = 0.45
        history_reason = "matching_state_without_overlap"

    vertical_score = math.exp(-0.5 * (vertical_separation / 0.055) ** 2)
    separation_score = math.exp(
        -0.5
        * ((horizontal_separation - expected_separation) / separation_sigma) ** 2
    )
    left_x, right_x = sorted((first_x, second_x))
    pair_midpoint = (left_x + right_x) / 2.0
    midpoint_distance = abs(pair_midpoint - float(anchor_x))
    midpoint_score = math.exp(-0.5 * (midpoint_distance / 0.18) ** 2)

    left_distance = abs(float(anchor_x) - left_x)
    right_distance = abs(right_x - float(anchor_x))
    balance_score = math.exp(-abs(left_distance - right_distance) / 0.18)
    if left_x <= float(anchor_x) <= right_x:
        span_score = 1.0
    else:
        distance_to_span = min(
            abs(float(anchor_x) - left_x),
            abs(float(anchor_x) - right_x),
        )
        span_score = math.exp(-distance_to_span / 0.12)

    union_frames = set(first_history).union(second_history)
    temporal_score = min(1.0, len(union_frames) / 6.0)

    pair_score = (
        0.30 * history_score
        + 0.18 * vertical_score
        + 0.20 * separation_score
        + 0.14 * midpoint_score
        + 0.08 * balance_score
        + 0.05 * span_score
        + 0.05 * temporal_score
    )
    regime_multiplier = {
        "far_side": 1.00,
        "mixed": 0.90,
        "auto": 0.75,
        "near_side": 0.35,
    }.get(regime, 0.75)
    pair_score *= regime_multiplier
    reason = (
        f"{history_reason};placement={regime};"
        f"dx={horizontal_separation:.4f};dy={vertical_separation:.4f};"
        f"expected_dx={expected_separation:.4f};"
        f"pair_midpoint={pair_midpoint:.4f};"
        f"midpoint_distance={midpoint_distance:.4f};"
        f"straddles_anchor={left_x <= float(anchor_x) <= right_x}"
    )
    return max(0.0, min(1.0, pair_score)), reason


def _apply_signal_group_evidence(
    candidates: list[dict],
    *,
    anchor_x: float,
    placement_regime: str,
) -> None:
    """Attach the strongest compatible duplicate-head evidence to each candidate."""
    group_weight = {
        "far_side": 0.10,
        "mixed": 0.08,
        "auto": 0.06,
        "near_side": 0.03,
    }.get(str(placement_regime), 0.06)

    for index, candidate in enumerate(candidates):
        best_partner_index = -1
        best_pair_score = 0.0
        best_pair_reason = "no_compatible_signal_pair"
        for partner_index, partner in enumerate(candidates):
            if partner_index == index:
                continue
            pair_score, pair_reason = _compatible_signal_pair_score(
                candidate,
                partner,
                anchor_x=anchor_x,
                placement_regime=placement_regime,
            )
            if pair_score > best_pair_score:
                best_partner_index = partner_index
                best_pair_score = pair_score
                best_pair_reason = pair_reason

        base_score = _safe_float(candidate.get("score"), 0.0)
        candidate["base_score"] = round(base_score, 4)
        candidate["group_support_score"] = round(best_pair_score, 4)
        candidate["group_support_reason"] = best_pair_reason
        candidate["group_partner_index"] = best_partner_index
        if best_partner_index >= 0:
            partner = candidates[best_partner_index]
            candidate["group_partner_centre_x"] = round(
                _safe_float(partner.get("centre_x"), 0.5), 4
            )
            candidate["group_partner_centre_y"] = round(
                _safe_float(partner.get("centre_y"), 0.5), 4
            )
            candidate["group_partner_unique_frame_count"] = int(
                partner.get("unique_frame_count", 0) or 0
            )
        else:
            candidate["group_partner_centre_x"] = None
            candidate["group_partner_centre_y"] = None
            candidate["group_partner_unique_frame_count"] = 0
        candidate["score"] = round(
            (
                (1.0 - group_weight) * base_score
                + group_weight * best_pair_score
            )
            if best_partner_index >= 0
            else base_score,
            4,
        )


def score_cluster(
    cluster: list[dict],
    *,
    ego_manoeuvre: str = "unknown",
    ego_manoeuvre_confidence: float = 0.0,
    target_frame: int | None,
    selection_mode: str = "car_approach",
    approach_estimate: dict[str, Any] | None = None,
    lane_alignment_sigma: float = 0.24,
    unknown_signal_type_score: float = 0.55,
    crossing_active: bool = False,
    **_: Any,
) -> dict:
    if not cluster:
        return {}

    mode = str(selection_mode or "car_approach").strip().lower()
    raw_state_scores: dict[str, float] = defaultdict(float)
    raw_state_counts: Counter[str] = Counter()
    control_scores: dict[str, float] = defaultdict(float)
    control_counts: Counter[str] = Counter()
    raw_counts: Counter[str] = Counter()
    signal_type_counts: Counter[str] = Counter()

    best_observation = max(
        cluster,
        key=lambda item: _safe_float(
            item.get("confidence", item.get("score", 0.0)), 0.0
        ),
    )
    centre_x, centre_y, area = _weighted_geometry(cluster)
    frames = sorted({int(item.get("frame", -1)) for item in cluster})
    unique_frame_count = len(frames)
    stability = min(1.0, len(frames) / 6.0)
    vertical_score = math.exp(-0.5 * ((centre_y - 0.36) / 0.25) ** 2)
    size_score = min(1.0, max(0.0, area) * 2500.0)
    detection_confidence = min(
        1.0,
        max(_safe_float(item.get("confidence"), 0.0) for item in cluster),
    )
    geometry_weights = [
        max(0.05, _safe_float(item.get("confidence"), 0.0))
        for item in cluster
    ]
    geometry_weight_total = sum(geometry_weights) or 1.0
    box_width_pixels = sum(
        weight * _safe_float(item.get("box_width_pixels"), 0.0)
        for item, weight in zip(cluster, geometry_weights)
    ) / geometry_weight_total
    box_height_pixels = sum(
        weight * _safe_float(item.get("box_height_pixels"), 0.0)
        for item, weight in zip(cluster, geometry_weights)
    ) / geometry_weight_total
    box_area_pixels = sum(
        weight * _safe_float(item.get("box_area_pixels"), 0.0)
        for item, weight in zip(cluster, geometry_weights)
    ) / geometry_weight_total

    anchor_x, lane_confidence, lane_method = _approach_values(approach_estimate)
    approach_diagnostics = _approach_diagnostics(approach_estimate)
    configured_sigma = max(0.08, float(lane_alignment_sigma))
    effective_sigma = configured_sigma * (1.20 - 0.35 * lane_confidence)
    lane_offset = abs(float(centre_x) - float(anchor_x))
    lane_alignment_score = math.exp(
        -0.5 * (lane_offset / max(effective_sigma, 1e-6)) ** 2
    )

    # This is a soft, anchor-relative corridor rather than a fixed image crop.
    # It remains useful when the lane estimator falls back to the camera centre,
    # and becomes narrower as lane confidence improves.
    corridor_sigma = 0.24 - 0.05 * lane_confidence
    approach_corridor_score = math.exp(
        -0.5 * (lane_offset / max(corridor_sigma, 1e-6)) ** 2
    )

    # Signals at the extreme edge of the frame are often directed towards
    # perpendicular traffic. This is only a soft prior and never removes a box.
    image_edge_distance = min(max(float(centre_x), 0.0), max(1.0 - float(centre_x), 0.0))
    edge_soft_start = 0.07
    edge_full_support = 0.20
    if image_edge_distance <= edge_soft_start:
        image_edge_score = 0.0
    elif image_edge_distance >= edge_full_support:
        image_edge_score = 1.0
    else:
        image_edge_score = (
            (image_edge_distance - edge_soft_start)
            / (edge_full_support - edge_soft_start)
        )

    if target_frame is None or not frames:
        target_proximity = 0.5
        closest_target_distance = -1
    else:
        closest_target_distance = min(abs(frame - int(target_frame)) for frame in frames)
        target_proximity = math.exp(-float(closest_target_distance) / 30.0)

    for observation in cluster:
        raw_class = str(observation.get("raw_class") or "")
        signal_type = str(
            observation.get("signal_type") or classify_signal_type(raw_class)
        )
        signal_type_counts[signal_type] += 1
        raw_state = str(observation.get("state") or simplify_state(raw_class))
        control_state = collapse_state_to_control_state(raw_state)
        base = _safe_float(
            observation.get("confidence", observation.get("score", 0.0)),
            0.0,
        )
        if target_frame is None:
            time_weight = 1.0
        else:
            distance = abs(int(observation.get("frame", target_frame)) - int(target_frame))
            time_weight = max(0.25, math.exp(-float(distance) / 36.0))
        weighted = max(0.0, base * time_weight)
        raw_state_scores[raw_state] += weighted
        raw_state_counts[raw_state] += 1
        control_scores[control_state] += weighted
        control_counts[control_state] += 1
        raw_counts[raw_class] += 1

    selected_signal_type = (
        signal_type_counts.most_common(1)[0][0] if signal_type_counts else "unknown"
    )
    if selected_signal_type == "car":
        signal_type_score = 1.0
        eligible = True
    elif selected_signal_type == "unknown":
        signal_type_score = max(0.0, min(1.0, float(unknown_signal_type_score)))
        eligible = True
    else:
        signal_type_score = 0.0
        eligible = False

    if control_scores:
        selected_control_state = max(control_scores, key=control_scores.get)
        total_control_score = sum(control_scores.values())
        control_confidence = (
            control_scores[selected_control_state] / total_control_score
            if total_control_score > 0
            else 0.0
        )
    else:
        selected_control_state = "unknown"
        control_confidence = 0.0

    if raw_state_scores:
        selected_raw_state = max(raw_state_scores, key=raw_state_scores.get)
        total_raw_score = sum(raw_state_scores.values())
        raw_state_confidence = (
            raw_state_scores[selected_raw_state] / total_raw_score
            if total_raw_score > 0
            else 0.0
        )
    else:
        selected_raw_state = "unknown"
        raw_state_confidence = 0.0

    selected_raw_class = (
        raw_counts.most_common(1)[0][0]
        if raw_counts
        else str(best_observation.get("raw_class") or "")
    )
    raw_class_consistency = (
        raw_counts[selected_raw_class] / float(sum(raw_counts.values()))
        if raw_counts and sum(raw_counts.values()) > 0
        else 0.0
    )
    pictogram_score, pictogram_reason = car_pictogram_score(selected_raw_class)

    # A stop during an active cyclist crossing is not evidence that the selected
    # signal is red: the cyclist may be the reason the ego car remains stopped.
    # Outside a crossing the stopped-car cue remains deliberately weak.
    stopped_confidence = max(0.0, min(1.0, float(ego_manoeuvre_confidence)))
    if bool(crossing_active):
        state_motion_score = 0.50
        state_motion_reason = "neutralised_during_cyclist_crossing"
    elif str(ego_manoeuvre or "").lower() == "stopped" and stopped_confidence >= 0.50:
        if selected_control_state == "non_green":
            state_motion_score = 1.0
        elif selected_control_state == "green":
            state_motion_score = 0.35
        else:
            state_motion_score = 0.50
        state_motion_reason = "weak_stopped_car_state_consistency"
    else:
        state_motion_score = 0.50
        state_motion_reason = "neutral_no_directional_future_motion"

    # Geometry must remain strong enough to distinguish the ego approach from
    # perpendicular traffic. Temporal repetition is useful evidence, but it no
    # longer outweighs a large lateral mismatch by itself.
    weights = {
        "lane": 0.16 + 0.10 * lane_confidence,
        "approach_corridor": 0.14,
        "image_edge": 0.06,
        "signal_type": 0.14,
        "pictogram": 0.08,
        "temporal": 0.12,
        "detector": 0.08,
        "target": 0.10,
        "state_motion": 0.02,
        "vertical": 0.03,
        "size": 0.02,
        "state_consistency": 0.05,
    }
    weight_total = sum(weights.values()) or 1.0
    cluster_score = (
        weights["lane"] * lane_alignment_score
        + weights["approach_corridor"] * approach_corridor_score
        + weights["image_edge"] * image_edge_score
        + weights["signal_type"] * signal_type_score
        + weights["pictogram"] * pictogram_score
        + weights["temporal"] * stability
        + weights["detector"] * detection_confidence
        + weights["target"] * target_proximity
        + weights["state_motion"] * state_motion_score
        + weights["vertical"] * vertical_score
        + weights["size"] * size_score
        + weights["state_consistency"] * control_confidence
    ) / weight_total

    return {
        "score": round(float(cluster_score), 4),
        "state": selected_control_state,
        "state_confidence": round(float(control_confidence), 4),
        "raw_state": selected_raw_state,
        "raw_state_confidence": round(float(raw_state_confidence), 4),
        "raw_class": selected_raw_class,
        "signal_type": selected_signal_type,
        "signal_type_score": round(float(signal_type_score), 4),
        "signal_type_eligible": bool(eligible),
        "frame": int(best_observation.get("frame", -1) or -1),
        "bbox": dict(best_observation.get("bbox") or {}),
        "centre_x": round(float(centre_x), 4),
        "centre_y": round(float(centre_y), 4),
        "detection_count": len(cluster),
        "unique_frame_count": int(unique_frame_count),
        "state_votes": dict(control_counts),
        "control_state_votes": dict(control_counts),
        "raw_state_votes": dict(raw_state_counts),
        "raw_votes": dict(raw_counts),
        "signal_type_votes": dict(signal_type_counts),
        "stability": round(float(stability), 4),
        "size_score": round(float(size_score), 4),
        "box_width_pixels": round(float(box_width_pixels), 3),
        "box_height_pixels": round(float(box_height_pixels), 3),
        "box_area_pixels": round(float(box_area_pixels), 3),
        "raw_class_consistency": round(float(raw_class_consistency), 4),
        "vertical_score": round(float(vertical_score), 4),
        "detection_confidence": round(float(detection_confidence), 4),
        "target_proximity": round(float(target_proximity), 4),
        "closest_target_distance_frames": int(closest_target_distance),
        "pictogram_score": round(float(pictogram_score), 4),
        "pictogram_reason": pictogram_reason,
        "state_motion_score": round(float(state_motion_score), 4),
        "state_motion_reason": state_motion_reason,
        "lane_anchor_x": round(float(anchor_x), 4),
        "lane_confidence": round(float(lane_confidence), 4),
        "raw_lane_anchor_x": round(
            float(approach_diagnostics["raw_anchor_x"]), 4
        ),
        "raw_lane_confidence": round(
            float(approach_diagnostics["raw_confidence"]), 4
        ),
        "optical_axis_prior_score": round(
            float(approach_diagnostics["optical_axis_prior_score"]), 4
        ),
        "lane_method": lane_method,
        "lane_offset": round(float(lane_offset), 4),
        "lane_alignment_sigma": round(float(effective_sigma), 4),
        "lane_alignment_score": round(float(lane_alignment_score), 4),
        "approach_corridor_sigma": round(float(corridor_sigma), 4),
        "approach_corridor_score": round(float(approach_corridor_score), 4),
        "image_edge_distance": round(float(image_edge_distance), 4),
        "image_edge_score": round(float(image_edge_score), 4),
        "selection_mode": mode,
        "future_ego_manoeuvre_recorded_only": str(ego_manoeuvre or "unknown"),
        "future_ego_confidence_recorded_only": round(
            float(ego_manoeuvre_confidence), 4
        ),
        "crossing_active": bool(crossing_active),
        "observations": list(cluster),
    }


def select_relevant_traffic_light(
    observations: list[dict],
    *,
    ego_manoeuvre: str = "unknown",
    ego_manoeuvre_confidence: float = 0.0,
    target_frame: int | None = None,
    min_relevance_score: float = 0.38,
    min_margin: float = 0.08,
    min_state_confidence: float = 0.55,
    selection_mode: str = "car_approach",
    approach_estimate: dict[str, Any] | None = None,
    lane_alignment_sigma: float = 0.24,
    unknown_signal_type_score: float = 0.55,
    crossing_active: bool = False,
    min_unique_frames: int = 3,
    country: str = "",
    region: str = "",
    iso3: str = "",
    signal_placement_regime: str = "auto",
    **legacy_options: Any,
) -> dict:
    """Select the best temporally reliable car signal or signal group."""
    _ = legacy_options
    if not observations:
        return _empty_result(
            visible=False,
            reason="no_traffic_light_detected",
            notes="no traffic light detected in the sampled crossing window",
        )

    placement_regime = infer_signal_placement_regime(
        country=country,
        region=region,
        iso3=iso3,
        configured=signal_placement_regime,
    )
    clusters = cluster_observations(observations)
    scored = [
        score_cluster(
            cluster,
            ego_manoeuvre=ego_manoeuvre,
            ego_manoeuvre_confidence=ego_manoeuvre_confidence,
            target_frame=target_frame,
            selection_mode=selection_mode,
            approach_estimate=approach_estimate,
            lane_alignment_sigma=lane_alignment_sigma,
            unknown_signal_type_score=unknown_signal_type_score,
            crossing_active=crossing_active,
        )
        for cluster in clusters
    ]
    scored = [candidate for candidate in scored if candidate]
    anchor_x, _, _ = _approach_values(approach_estimate)
    _apply_signal_group_evidence(
        scored,
        anchor_x=anchor_x,
        placement_regime=placement_regime,
    )
    minimum_frames = max(1, int(min_unique_frames))
    for candidate in scored:
        unique_frames = int(candidate.get("unique_frame_count", 0) or 0)
        partner_frames = int(
            candidate.get("group_partner_unique_frame_count", 0) or 0
        )
        group_support = _safe_float(candidate.get("group_support_score"), 0.0)

        direct_temporal_support = min(1.0, unique_frames / float(minimum_frames))
        partner_temporal_support = min(
            1.0,
            partner_frames / float(minimum_frames),
        )
        grouped_temporal_support = group_support * partner_temporal_support
        temporal_support = max(
            direct_temporal_support,
            0.75 * grouped_temporal_support,
        )

        if unique_frames >= minimum_frames:
            reliability_tier = 2
            reliability_reason = "stable_temporal_track"
        elif grouped_temporal_support >= 0.65:
            reliability_tier = 1
            reliability_reason = "supported_by_plausible_duplicate_head"
        elif unique_frames >= min(2, minimum_frames):
            reliability_tier = 1
            reliability_reason = "limited_but_usable_temporal_track"
        else:
            reliability_tier = 0
            reliability_reason = "single_frame_or_weak_temporal_support"

        pre_temporal_score = _safe_float(candidate.get("score"), 0.0)
        # Temporal stability is already represented inside score_cluster().
        # Applying a second large multiplier double penalised small, distant
        # ego facing lights that were detected in only two sampled frames.
        # Keep only a mild reliability adjustment here.
        temporal_multiplier = 0.96 + 0.04 * temporal_support
        candidate["pre_temporal_score"] = round(pre_temporal_score, 4)
        candidate["direct_temporal_support"] = round(direct_temporal_support, 4)
        candidate["grouped_temporal_support"] = round(grouped_temporal_support, 4)
        candidate["temporal_support_score"] = round(temporal_support, 4)
        candidate["temporal_score_multiplier"] = round(temporal_multiplier, 4)
        candidate["score"] = round(pre_temporal_score * temporal_multiplier, 4)
        candidate["temporal_reliability_tier"] = reliability_tier
        candidate["temporal_reliability_reason"] = reliability_reason
        candidate["minimum_unique_frames"] = minimum_frames

    # Temporal support is now continuous evidence rather than a lexicographic
    # gate. A stable but laterally implausible signal can no longer exclude a
    # geometrically stronger two-frame candidate before score comparison.
    scored.sort(
        key=lambda candidate: _safe_float(candidate.get("score"), 0.0),
        reverse=True,
    )
    public_scored = [
        {
            key: value
            for key, value in candidate.items()
            if key not in {"observations", "group_partner_index"}
        }
        for candidate in scored
    ]
    if not scored:
        return _empty_result(
            visible=True,
            reason="detected_but_not_scoreable",
            notes="traffic lights were detected but candidate clusters could not be scored",
            observations=observations,
        )

    car_candidates = [
        candidate for candidate in scored if candidate.get("signal_type") == "car"
    ]
    unknown_candidates = [
        candidate for candidate in scored if candidate.get("signal_type") == "unknown"
    ]
    if car_candidates:
        type_eligible = car_candidates
        type_fallback = False
    elif unknown_candidates:
        type_eligible = unknown_candidates
        type_fallback = True
    else:
        return _empty_result(
            visible=True,
            reason="no_car_traffic_light_detected",
            notes=(
                "traffic lights were detected, but all classified candidates were "
                "bicycle, pedestrian, tram or bus signals"
            ),
            observations=observations,
            all_candidates=public_scored,
        )

    eligible = sorted(
        type_eligible,
        key=lambda candidate: _safe_float(candidate.get("score"), 0.0),
        reverse=True,
    )
    best = eligible[0]
    second = eligible[1] if len(eligible) > 1 else None
    second_score = _safe_float(second.get("score"), 0.0) if second else 0.0
    best_score = _safe_float(best.get("score"), 0.0)
    margin = best_score - second_score
    state_confidence = _safe_float(best.get("state_confidence"), 0.0)
    selected_unique_frames = int(best.get("unique_frame_count", 0) or 0)
    selected_box_width = _safe_float(best.get("box_width_pixels"), 0.0)
    selected_box_height = _safe_float(best.get("box_height_pixels"), 0.0)
    selected_box_area = _safe_float(best.get("box_area_pixels"), 0.0)
    raw_class_consistency = _safe_float(
        best.get("raw_class_consistency"), 0.0
    )
    physical_box_valid = (
        selected_box_width >= 2.5
        and selected_box_height >= 6.0
        and selected_box_area >= 20.0
    )
    strong_two_frame_support = (
        selected_unique_frames >= 2
        and _safe_float(best.get("detection_confidence"), 0.0) >= 0.20
        and state_confidence >= max(0.70, float(min_state_confidence))
        and raw_class_consistency >= 0.67
        and selected_box_area >= 24.0
        and (
            int(best.get("closest_target_distance_frames", -1) or -1) < 0
            or int(best.get("closest_target_distance_frames", -1) or -1) <= 45
        )
    )
    insufficient_temporal_support = (
        selected_unique_frames < minimum_frames
        and _safe_float(best.get("grouped_temporal_support"), 0.0) < 0.65
        and not strong_two_frame_support
    )

    same_supported_control_group = False
    if second is not None:
        partner_x = best.get("group_partner_centre_x")
        partner_y = best.get("group_partner_centre_y")
        same_supported_control_group = (
            best.get("state") == second.get("state")
            and best.get("raw_state") == second.get("raw_state")
            and _safe_float(best.get("group_support_score"), 0.0) >= 0.65
            and partner_x is not None
            and partner_y is not None
            and abs(_safe_float(partner_x, -1.0) - _safe_float(second.get("centre_x"), 2.0)) <= 0.03
            and abs(_safe_float(partner_y, -1.0) - _safe_float(second.get("centre_y"), 2.0)) <= 0.03
        )

    anchor_x, lane_confidence, lane_method = _approach_values(approach_estimate)
    approach_diagnostics = _approach_diagnostics(approach_estimate)

    # A modest final score margin can still be decisive when the leading
    # candidate is substantially better aligned with the estimated ego
    # approach in every geometric measure. This prevents a temporally stable
    # cross traffic signal from forcing an unknown result when a smaller
    # ego facing signal has clearly stronger approach geometry.
    geometry_dominant = False
    axis_regularisation_dominant = False
    pre_temporal_advantage = 0.0
    lane_alignment_advantage = 0.0
    corridor_advantage = 0.0
    lane_offset_advantage = 0.0
    optical_axis_advantage = 0.0
    target_proximity_advantage = 0.0
    detector_confidence_advantage = 0.0
    vertical_advantage = 0.0
    if second is not None:
        pre_temporal_advantage = (
            _safe_float(best.get("pre_temporal_score"), best_score)
            - _safe_float(second.get("pre_temporal_score"), second_score)
        )
        lane_alignment_advantage = (
            _safe_float(best.get("lane_alignment_score"), 0.0)
            - _safe_float(second.get("lane_alignment_score"), 0.0)
        )
        corridor_advantage = (
            _safe_float(best.get("approach_corridor_score"), 0.0)
            - _safe_float(second.get("approach_corridor_score"), 0.0)
        )
        lane_offset_advantage = (
            _safe_float(second.get("lane_offset"), 0.0)
            - _safe_float(best.get("lane_offset"), 0.0)
        )
        optical_axis_advantage = (
            abs(_safe_float(second.get("centre_x"), 0.5) - 0.5)
            - abs(_safe_float(best.get("centre_x"), 0.5) - 0.5)
        )
        target_proximity_advantage = (
            _safe_float(best.get("target_proximity"), 0.0)
            - _safe_float(second.get("target_proximity"), 0.0)
        )
        detector_confidence_advantage = (
            _safe_float(best.get("detection_confidence"), 0.0)
            - _safe_float(second.get("detection_confidence"), 0.0)
        )
        vertical_advantage = (
            _safe_float(best.get("vertical_score"), 0.0)
            - _safe_float(second.get("vertical_score"), 0.0)
        )
        geometry_dominant = (
            physical_box_valid
            and not insufficient_temporal_support
            and state_confidence >= float(min_state_confidence)
            and pre_temporal_advantage >= 0.04
            and lane_alignment_advantage >= 0.15
            and corridor_advantage >= 0.20
            and lane_offset_advantage >= 0.08
        )
        axis_regularisation_dominant = (
            physical_box_valid
            and not insufficient_temporal_support
            and state_confidence >= float(min_state_confidence)
            and approach_diagnostics["optical_axis_prior_score"] <= 0.55
            and pre_temporal_advantage >= 0.03
            and lane_offset_advantage >= 0.03
            and optical_axis_advantage >= 0.08
            and (
                target_proximity_advantage >= 0.12
                or detector_confidence_advantage >= 0.15
                or vertical_advantage >= 0.12
            )
        )

    ambiguous = False
    reason = (
        "unknown_signal_type_fallback"
        if type_fallback
        else "car_approach_relevance_selection"
    )
    adaptive_maximum_lane_offset = 0.36 + 0.04 * (1.0 - lane_confidence)
    outside_approach = (
        _safe_float(best.get("lane_offset"), 0.0) > adaptive_maximum_lane_offset
        and _safe_float(best.get("approach_corridor_score"), 0.0) < 0.30
        and _safe_float(best.get("image_edge_score"), 0.0) < 0.50
    )

    # A small signal can win on colour and detector confidence even though it
    # is not sufficiently close to the estimated ego approach. Do not finalise
    # such a low support candidate before a higher resolution lane centred
    # detector retry has been attempted.
    focused_retry_lane_offset = 0.12 + 0.06 * (1.0 - lane_confidence)
    lane_focused_retry_required = (
        lane_confidence >= 0.45
        and selected_unique_frames < max(3, minimum_frames)
        and _safe_float(best.get("lane_offset"), 0.0) > focused_retry_lane_offset
        and _safe_float(best.get("lane_alignment_score"), 0.0) < 0.82
        and _safe_float(best.get("approach_corridor_score"), 0.0) < 0.82
    )

    if not physical_box_valid:
        ambiguous = True
        reason = "invalid_detection_geometry"
    elif best_score < float(min_relevance_score):
        ambiguous = True
        reason = "low_car_approach_relevance_score"
    elif outside_approach:
        ambiguous = True
        reason = "outside_adaptive_ego_approach_corridor"
    elif lane_focused_retry_required:
        ambiguous = True
        reason = "lane_focused_retry_required"
    elif insufficient_temporal_support:
        ambiguous = True
        reason = "insufficient_temporal_support"
    elif state_confidence < float(min_state_confidence):
        ambiguous = True
        reason = "ambiguous_state_vote"
    elif (
        len(eligible) > 1
        and margin < float(min_margin)
        and not same_supported_control_group
        and not geometry_dominant
        and not axis_regularisation_dominant
    ):
        ambiguous = True
        reason = "ambiguous_car_traffic_lights"
    elif geometry_dominant:
        reason = "car_approach_geometry_dominant_selection"
    elif axis_regularisation_dominant:
        reason = "optical_axis_fusion_dominant_selection"

    selected_state = str(best.get("state") or "unknown")
    if ambiguous:
        selected_state = "unknown"

    renderable_candidate = (
        physical_box_valid
        and not insufficient_temporal_support
        and state_confidence >= float(min_state_confidence)
        and reason
        not in {
            "invalid_detection_geometry",
            "low_car_approach_relevance_score",
            "outside_adaptive_ego_approach_corridor",
            "lane_focused_retry_required",
            "insufficient_temporal_support",
            "ambiguous_state_vote",
        }
    )

    notes = "; ".join(
        [
            "selection objective=car signal controlling ego approach during cyclist crossing",
            "soft adaptive ego corridor; no fixed image crop",
            "stopped-car colour cue disabled during an active cyclist crossing"
            if crossing_active
            else "stopped-car colour cue is weak outside an active crossing",
            f"signal_placement_regime={placement_regime}",
            f"signal_type={best.get('signal_type', 'unknown')}",
            f"selected_raw={best.get('raw_class')}",
            f"control_state={best.get('state', 'unknown')}",
            f"score={best_score:.3f}",
            f"margin={margin:.3f}",
            (
                "centre=("
                f"{float(best.get('centre_x', 0.5)):.3f},"
                f"{float(best.get('centre_y', 0.5)):.3f})"
            ),
            f"raw_lane_anchor_x={approach_diagnostics['raw_anchor_x']:.3f}",
            f"raw_lane_confidence={approach_diagnostics['raw_confidence']:.3f}",
            (
                "optical_axis_prior_score="
                f"{approach_diagnostics['optical_axis_prior_score']:.3f}"
            ),
            f"lane_anchor_x={anchor_x:.3f}",
            f"lane_confidence={lane_confidence:.3f}",
            f"lane_method={lane_method}",
            f"lane_alignment={float(best.get('lane_alignment_score', 0.0)):.3f}",
            f"approach_corridor={float(best.get('approach_corridor_score', 0.0)):.3f}",
            f"image_edge_score={float(best.get('image_edge_score', 0.0)):.3f}",
            f"box_width_pixels={selected_box_width:.2f}",
            f"box_height_pixels={selected_box_height:.2f}",
            f"box_area_pixels={selected_box_area:.2f}",
            f"physical_box_valid={physical_box_valid}",
            f"raw_class_consistency={raw_class_consistency:.3f}",
            f"strong_two_frame_support={strong_two_frame_support}",
            f"renderable_candidate={renderable_candidate}",
            f"adaptive_maximum_lane_offset={adaptive_maximum_lane_offset:.3f}",
            f"focused_retry_lane_offset={focused_retry_lane_offset:.3f}",
            f"lane_focused_retry_required={lane_focused_retry_required}",
            f"geometry_dominant={geometry_dominant}",
            f"axis_regularisation_dominant={axis_regularisation_dominant}",
            f"pre_temporal_advantage={pre_temporal_advantage:.3f}",
            f"lane_alignment_advantage={lane_alignment_advantage:.3f}",
            f"corridor_advantage={corridor_advantage:.3f}",
            f"lane_offset_advantage={lane_offset_advantage:.3f}",
            f"optical_axis_advantage={optical_axis_advantage:.3f}",
            f"target_proximity_advantage={target_proximity_advantage:.3f}",
            (
                "detector_confidence_advantage="
                f"{detector_confidence_advantage:.3f}"
            ),
            f"vertical_advantage={vertical_advantage:.3f}",
            f"unique_frames={int(best.get('unique_frame_count', 0) or 0)}",
            f"temporal_support={float(best.get('temporal_support_score', 0.0)):.3f}",
            f"temporal_reliability={best.get('temporal_reliability_reason')}",
            f"group_support={float(best.get('group_support_score', 0.0)):.3f}",
            f"same_supported_control_group={same_supported_control_group}",
            (
                "group_partner=("
                f"{best.get('group_partner_centre_x')},"
                f"{best.get('group_partner_centre_y')})"
            ),
            f"pictogram={best.get('pictogram_reason')}",
            f"recorded_future_ego_manoeuvre={ego_manoeuvre}",
        ]
    )

    selected_observations: list[dict[str, Any]] = []
    if renderable_candidate:
        for observation in list(best.get("observations") or []):
            if not isinstance(observation, dict):
                continue
            annotated_observation = dict(observation)
            annotated_observation["_selection_ambiguous"] = bool(ambiguous)
            annotated_observation["_selection_reason"] = str(reason)
            annotated_observation["_selection_score"] = round(best_score, 4)
            annotated_observation["_selection_state"] = str(selected_state)
            annotated_observation["_selection_raw_class"] = str(
                best.get("raw_class") or ""
            )
            annotated_observation["_selection_renderable"] = True
            selected_observations.append(annotated_observation)

    return {
        "traffic_light_visible": True,
        "traffic_light_state": selected_state,
        "traffic_light_raw_class": str(best.get("raw_class") or ""),
        "traffic_light_confidence": round(state_confidence, 4),
        "traffic_light_frame": int(best.get("frame", -1) or -1),
        "traffic_light_bbox": json.dumps(best.get("bbox", {}), sort_keys=True),
        "traffic_light_detection_count": int(best.get("detection_count", 0) or 0),
        "traffic_light_state_votes": json.dumps(best.get("state_votes", {}), sort_keys=True),
        "traffic_light_relevance": reason,
        "traffic_light_notes": notes,
        "traffic_light_all_detections": json.dumps(public_scored, sort_keys=True),
        "traffic_light_selected_score": round(best_score, 4),
        "traffic_light_second_best_score": round(second_score, 4),
        "traffic_light_relevance_margin": round(float(margin), 4),
        "traffic_light_ambiguous": bool(ambiguous),
        # Keep the best physical candidate for visual diagnostics even when
        # its state remains ambiguous. The ambiguity flag is carried on every
        # observation so the renderer can label it as a candidate rather than
        # silently removing the traffic light box.
        "_selected_observations": selected_observations,
        "_eligible_candidate_count": len(eligible),
        "_candidate_count": len(scored),
        "_selected_centre_x": round(_safe_float(best.get("centre_x"), 0.5), 4),
        "_selected_centre_y": round(_safe_float(best.get("centre_y"), 0.5), 4),
        "_selected_lane_offset": round(
            _safe_float(best.get("lane_offset"), 0.0), 4
        ),
        "_selected_lane_alignment_score": round(
            _safe_float(best.get("lane_alignment_score"), 0.0), 4
        ),
        "_selected_approach_corridor_score": round(
            _safe_float(best.get("approach_corridor_score"), 0.0), 4
        ),
        "_selected_unique_frame_count": selected_unique_frames,
        "_selected_temporal_support": round(
            _safe_float(best.get("temporal_support_score"), 0.0), 4
        ),
        "_selected_physical_box_valid": bool(physical_box_valid),
        "_selected_strong_two_frame_support": bool(strong_two_frame_support),
        "_selected_renderable": bool(renderable_candidate),
        "_lane_focused_retry_required": bool(lane_focused_retry_required),
    }


def select_sequence_relevant_traffic_light(
    observations: list[dict],
    *,
    terminal_frames: set[int] | list[int] | tuple[int, ...] | None = None,
    selection_frames: set[int] | list[int] | tuple[int, ...] | None = None,
    ego_manoeuvre: str = "unknown",
    ego_manoeuvre_confidence: float = 0.0,
    target_frame: int | None = None,
    min_relevance_score: float = 0.38,
    min_margin: float = 0.08,
    min_state_confidence: float = 0.55,
    cluster_distance_threshold: float = 0.075,
    selection_mode: str = "car_approach",
    approach_estimate: dict[str, Any] | None = None,
    lane_alignment_sigma: float = 0.24,
    unknown_signal_type_score: float = 0.55,
    crossing_active: bool = True,
    min_unique_frames: int = 3,
    country: str = "",
    region: str = "",
    iso3: str = "",
    signal_placement_regime: str = "auto",
    **legacy_options: Any,
) -> dict:
    """Select and lock one physical car traffic light for the full sequence."""
    _ = terminal_frames, legacy_options
    frame_set = (
        {int(frame) for frame in selection_frames}
        if selection_frames is not None
        else set()
    )
    selection_observations = [
        observation
        for observation in observations
        if not frame_set or int(observation.get("frame", -1)) in frame_set
    ]
    if not selection_observations:
        selection_observations = list(observations)

    selection_result = select_relevant_traffic_light(
        selection_observations,
        ego_manoeuvre=ego_manoeuvre,
        ego_manoeuvre_confidence=ego_manoeuvre_confidence,
        target_frame=target_frame,
        min_relevance_score=min_relevance_score,
        min_margin=min_margin,
        min_state_confidence=min_state_confidence,
        selection_mode=selection_mode,
        approach_estimate=approach_estimate,
        lane_alignment_sigma=lane_alignment_sigma,
        unknown_signal_type_score=unknown_signal_type_score,
        crossing_active=crossing_active,
        min_unique_frames=min_unique_frames,
        country=country,
        region=region,
        iso3=iso3,
        signal_placement_regime=signal_placement_regime,
    )
    selected = list(selection_result.get("_selected_observations") or [])
    if not selected:
        return selection_result

    anchor_x, anchor_y, _ = _weighted_geometry(selected)
    anchor = {"centre_x": anchor_x, "centre_y": anchor_y}
    full_clusters = cluster_observations(
        observations,
        distance_threshold=cluster_distance_threshold,
    )
    matching_cluster: list[dict] = []
    best_distance = float("inf")
    for cluster in full_clusters:
        centre_x, centre_y, _ = _weighted_geometry(cluster)
        distance = _centre_distance(
            anchor,
            {"centre_x": centre_x, "centre_y": centre_y},
        )
        if distance < best_distance:
            best_distance = distance
            matching_cluster = cluster

    if (
        not matching_cluster
        or best_distance > max(0.12, float(cluster_distance_threshold) * 1.75)
    ):
        return selection_result

    locked_result = select_relevant_traffic_light(
        matching_cluster,
        ego_manoeuvre=ego_manoeuvre,
        ego_manoeuvre_confidence=ego_manoeuvre_confidence,
        target_frame=target_frame,
        min_relevance_score=min_relevance_score,
        min_margin=0.0,
        min_state_confidence=min_state_confidence,
        selection_mode=selection_mode,
        approach_estimate=approach_estimate,
        lane_alignment_sigma=lane_alignment_sigma,
        unknown_signal_type_score=unknown_signal_type_score,
        crossing_active=crossing_active,
        min_unique_frames=1,
        country=country,
        region=region,
        iso3=iso3,
        signal_placement_regime=signal_placement_regime,
    )
    selection_reason = str(
        selection_result.get("traffic_light_relevance") or "unknown"
    )
    while selection_reason.startswith("sequence_locked_"):
        selection_reason = selection_reason[len("sequence_locked_"):]
    locked_result["traffic_light_relevance"] = "sequence_locked_" + selection_reason
    locked_result["traffic_light_ambiguous"] = bool(
        selection_result.get("traffic_light_ambiguous", False)
    )
    # State, class and confidence belong to the sequence-level decision. The
    # re-scored physical cluster may contain frame-local colour fluctuations,
    # which must not overwrite the final sequence result.
    for key in (
        "traffic_light_state",
        "traffic_light_raw_class",
        "traffic_light_confidence",
        "traffic_light_selected_score",
        "traffic_light_second_best_score",
        "traffic_light_relevance_margin",
        "traffic_light_all_detections",
    ):
        if key in selection_result:
            locked_result[key] = selection_result[key]
    if locked_result["traffic_light_ambiguous"]:
        locked_result["traffic_light_state"] = "unknown"

    # Preserve the sequence level uncertainty on the observations used by the
    # snippet renderer. The locked single cluster is re-scored with min_margin
    # zero, so without this propagation it would incorrectly appear certain.
    propagated_observations: list[dict[str, Any]] = []
    for observation in list(locked_result.get("_selected_observations") or []):
        if not isinstance(observation, dict):
            continue
        propagated = dict(observation)
        propagated["_selection_ambiguous"] = bool(
            locked_result["traffic_light_ambiguous"]
        )
        propagated["_selection_reason"] = str(
            selection_result.get("traffic_light_relevance") or "unknown"
        )
        propagated["_selection_state"] = str(
            selection_result.get("traffic_light_state") or "unknown"
        )
        propagated["_selection_raw_class"] = str(
            selection_result.get("traffic_light_raw_class") or ""
        )
        propagated["_selection_renderable"] = bool(
            selection_result.get("_selected_renderable", False)
        )
        if propagated["_selection_renderable"]:
            propagated_observations.append(propagated)
    locked_result["_selected_observations"] = propagated_observations

    locked_result["traffic_light_notes"] = "; ".join(
        part
        for part in (
            "one physical car signal locked for complete cyclist sequence",
            f"selected_cluster_centre=({anchor_x:.4f},{anchor_y:.4f})",
            f"full_cluster_match_distance={best_distance:.4f}",
            str(selection_result.get("traffic_light_notes") or ""),
            str(locked_result.get("traffic_light_notes") or ""),
        )
        if part
    )
    for key in (
        "traffic_light_second_best_score",
        "traffic_light_relevance_margin",
        "traffic_light_all_detections",
        "_eligible_candidate_count",
        "_candidate_count",
        "_selected_centre_x",
        "_selected_centre_y",
        "_selected_lane_offset",
        "_selected_lane_alignment_score",
        "_selected_approach_corridor_score",
        "_selected_unique_frame_count",
        "_selected_temporal_support",
        "_selected_physical_box_valid",
        "_selected_strong_two_frame_support",
        "_selected_renderable",
        "_lane_focused_retry_required",
    ):
        locked_result[key] = selection_result.get(key, locked_result.get(key))
    return locked_result
