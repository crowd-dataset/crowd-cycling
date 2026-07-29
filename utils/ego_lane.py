"""Map free local car approach estimation from dashcam frames.

The estimator works in image coordinates only. It does not require GPS, vehicle
localisation, an HD map, or repeated visits to the same junction. Its purpose is
to provide a soft geometric prior for traffic light relevance, not a calibrated
3D lane reconstruction.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    return number if math.isfinite(number) else float(default)


def _weighted_median(values: list[float], weights: list[float]) -> float:
    if not values:
        return 0.5
    pairs = sorted(zip(values, weights), key=lambda item: item[0])
    total = sum(max(0.0, float(weight)) for _, weight in pairs)
    if total <= 0:
        return float(np.median(np.asarray(values, dtype=np.float64)))
    threshold = total / 2.0
    cumulative = 0.0
    for value, weight in pairs:
        cumulative += max(0.0, float(weight))
        if cumulative >= threshold:
            return float(value)
    return float(pairs[-1][0])


def calibrate_approach_estimate(
    estimate: dict[str, Any] | None,
    *,
    optical_axis_x: float = 0.5,
    optical_axis_sigma: float = 0.28,
) -> dict[str, Any]:
    """Fuse a monocular lane estimate with the dashcam optical axis prior.

    Hough line intersections can be stable but wrong at wide urban junctions,
    especially when building edges, kerbs or turning lanes converge near one
    side of the image. The raw estimate is retained for diagnostics, while the
    effective anchor and confidence are softly regularised towards the camera
    optical axis. This is not a fixed traffic light crop or hard boundary.
    """
    source = dict(estimate or {})
    raw_anchor = _finite_float(
        source.get("raw_anchor_x", source.get("anchor_x", optical_axis_x)),
        optical_axis_x,
    )
    raw_confidence = max(
        0.0,
        min(
            1.0,
            _finite_float(
                source.get("raw_confidence", source.get("confidence", 0.0)),
                0.0,
            ),
        ),
    )
    axis_x = max(0.0, min(1.0, float(optical_axis_x)))
    sigma = max(0.08, float(optical_axis_sigma))
    axis_offset = abs(float(raw_anchor) - axis_x)
    axis_prior_score = math.exp(-0.5 * (axis_offset / sigma) ** 2)
    effective_confidence = raw_confidence * axis_prior_score
    fused_anchor = axis_x + effective_confidence * (float(raw_anchor) - axis_x)

    source["raw_anchor_x"] = float(raw_anchor)
    source["raw_confidence"] = float(raw_confidence)
    source["optical_axis_x"] = float(axis_x)
    source["optical_axis_sigma"] = float(sigma)
    source["optical_axis_prior_score"] = float(axis_prior_score)
    source["anchor_x"] = max(0.0, min(1.0, float(fused_anchor)))
    source["confidence"] = max(0.0, min(1.0, float(effective_confidence)))

    method = str(source.get("method") or "camera_centre_fallback")
    if (
        raw_confidence > 0.0
        and abs(float(fused_anchor) - float(raw_anchor)) > 1e-4
        and not method.endswith("_optical_axis_fused")
    ):
        method = f"{method}_optical_axis_fused"
    source["method"] = method
    return source


def _line_intersection(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> tuple[float, float] | None:
    x1, y1, x2, y2 = first
    x3, y3, x4, y4 = second
    denominator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denominator) < 1e-8:
        return None
    determinant_first = x1 * y2 - y1 * x2
    determinant_second = x3 * y4 - y3 * x4
    px = (
        determinant_first * (x3 - x4)
        - (x1 - x2) * determinant_second
    ) / denominator
    py = (
        determinant_first * (y3 - y4)
        - (y1 - y2) * determinant_second
    ) / denominator
    if not math.isfinite(px) or not math.isfinite(py):
        return None
    return float(px), float(py)


def _resize_gray(frame: Any, resize_width: int) -> tuple[np.ndarray, float] | None:
    if frame is None:
        return None
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    except Exception:
        return None
    height, width = gray.shape[:2]
    if width <= 0 or height <= 0:
        return None
    scale = 1.0
    if resize_width > 0 and width > resize_width:
        scale = float(resize_width) / float(width)
        gray = cv2.resize(
            gray,
            (int(resize_width), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return gray, scale


def _frame_vanishing_point(
    frame: Any,
    *,
    resize_width: int,
) -> dict[str, Any] | None:
    converted = _resize_gray(frame, resize_width)
    if converted is None:
        return None
    gray, _ = converted
    height, width = gray.shape[:2]

    equalised = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blurred = cv2.GaussianBlur(equalised, (5, 5), 0)
    median_intensity = float(np.median(blurred))
    lower = int(max(25.0, 0.66 * median_intensity))
    upper = int(min(220.0, max(lower + 25.0, 1.33 * median_intensity)))
    edges = cv2.Canny(blurred, lower, upper)

    mask = np.zeros_like(edges)
    polygon = np.array(
        [
            [0, int(round(0.34 * height))],
            [width - 1, int(round(0.34 * height))],
            [width - 1, height - 1],
            [0, height - 1],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [polygon], 255)
    edges = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180.0,
        threshold=max(28, int(round(width * 0.035))),
        minLineLength=max(35, int(round(width * 0.055))),
        maxLineGap=max(15, int(round(width * 0.025))),
    )
    if lines is None:
        return None

    negative: list[tuple[tuple[float, float, float, float], float, float]] = []
    positive: list[tuple[tuple[float, float, float, float], float, float]] = []
    single_line_horizon_x: list[float] = []
    single_line_weights: list[float] = []
    reference_y = 0.43 * float(height)

    for raw_line in lines[:, 0, :]:
        x1, y1, x2, y2 = [float(value) for value in raw_line]
        dx = x2 - x1
        dy = y2 - y1
        length = math.hypot(dx, dy)
        if length <= 0:
            continue
        angle = abs(math.degrees(math.atan2(dy, dx)))
        acute_angle = min(angle, abs(180.0 - angle))
        if acute_angle < 20.0 or acute_angle > 88.0:
            continue
        if max(y1, y2) < 0.48 * float(height):
            continue
        if abs(dx) < 1e-6:
            slope = math.copysign(1e6, dy if dy else 1.0)
            x_at_reference = (x1 + x2) / 2.0
        else:
            slope = dy / dx
            x_at_reference = x1 + (reference_y - y1) / slope
        if -0.35 * width <= x_at_reference <= 1.35 * width:
            single_line_horizon_x.append(float(x_at_reference))
            single_line_weights.append(float(length))
        entry = ((x1, y1, x2, y2), float(length), float(acute_angle))
        if slope < 0:
            negative.append(entry)
        else:
            positive.append(entry)

    intersections_x: list[float] = []
    intersections_y: list[float] = []
    intersection_weights: list[float] = []
    for left_line, left_length, left_angle in negative:
        for right_line, right_length, right_angle in positive:
            intersection = _line_intersection(left_line, right_line)
            if intersection is None:
                continue
            px, py = intersection
            if not (-0.25 * width <= px <= 1.25 * width):
                continue
            if not (-0.20 * height <= py <= 0.76 * height):
                continue
            angle_separation = abs(left_angle - right_angle)
            geometry_weight = max(0.15, math.sin(math.radians(max(10.0, angle_separation))))
            weight = math.sqrt(left_length * right_length) * geometry_weight
            intersections_x.append(px)
            intersections_y.append(py)
            intersection_weights.append(weight)

    if intersections_x:
        centre_x = _weighted_median(intersections_x, intersection_weights)
        centre_y = _weighted_median(intersections_y, intersection_weights)
        absolute_deviation = [abs(value - centre_x) for value in intersections_x]
        dispersion = _weighted_median(absolute_deviation, intersection_weights) / max(
            float(width), 1.0
        )
        support = len(intersections_x)
        confidence = min(1.0, support / 18.0) * math.exp(-dispersion / 0.12)
        method = "paired_lane_lines"
    elif single_line_horizon_x:
        centre_x = _weighted_median(single_line_horizon_x, single_line_weights)
        centre_y = reference_y
        absolute_deviation = [abs(value - centre_x) for value in single_line_horizon_x]
        dispersion = _weighted_median(absolute_deviation, single_line_weights) / max(
            float(width), 1.0
        )
        support = len(single_line_horizon_x)
        confidence = 0.35 * min(1.0, support / 12.0) * math.exp(-dispersion / 0.18)
        method = "single_lane_line_extrapolation"
    else:
        return None

    return {
        "vanishing_x": float(centre_x) / max(float(width), 1.0),
        "vanishing_y": float(centre_y) / max(float(height), 1.0),
        "confidence": max(0.0, min(1.0, float(confidence))),
        "support": int(support),
        "dispersion": float(dispersion),
        "method": method,
    }


def estimate_car_approach(
    frames: list[tuple[int, Any]],
    *,
    max_frames: int = 12,
    resize_width: int = 960,
) -> dict[str, Any]:
    """Estimate the ego car approach direction in normalised image coordinates.

    The returned ``anchor_x`` is a soft lane direction prior. A confidence of
    zero means the caller should treat it only as the neutral camera centre
    fallback and should not reject edge mounted traffic lights.
    """
    valid = [(int(frame_number), frame) for frame_number, frame in frames if frame is not None]
    if not valid:
        return calibrate_approach_estimate({
            "anchor_x": 0.5,
            "vanishing_y": 0.45,
            "confidence": 0.0,
            "method": "camera_centre_fallback",
            "support_frames": 0,
            "line_support": 0,
            "dispersion": 1.0,
        })

    requested = max(1, int(max_frames))
    if len(valid) > requested:
        indices = np.linspace(0, len(valid) - 1, requested).round().astype(int)
        selected = [valid[int(index)] for index in sorted(set(indices.tolist()))]
    else:
        selected = valid

    estimates: list[dict[str, Any]] = []
    for _, frame in selected:
        estimate = _frame_vanishing_point(frame, resize_width=int(resize_width))
        if estimate is not None:
            estimates.append(estimate)

    if not estimates:
        return calibrate_approach_estimate({
            "anchor_x": 0.5,
            "vanishing_y": 0.45,
            "confidence": 0.0,
            "method": "camera_centre_fallback",
            "support_frames": 0,
            "line_support": 0,
            "dispersion": 1.0,
        })

    weights = [max(0.02, _finite_float(item.get("confidence"), 0.0)) for item in estimates]
    anchor_x = _weighted_median(
        [_finite_float(item.get("vanishing_x"), 0.5) for item in estimates],
        weights,
    )
    vanishing_y = _weighted_median(
        [_finite_float(item.get("vanishing_y"), 0.45) for item in estimates],
        weights,
    )
    frame_deviation = [
        abs(_finite_float(item.get("vanishing_x"), anchor_x) - anchor_x)
        for item in estimates
    ]
    dispersion = _weighted_median(frame_deviation, weights)
    frame_fraction = len(estimates) / max(float(len(selected)), 1.0)
    mean_confidence = sum(
        weight * _finite_float(item.get("confidence"), 0.0)
        for item, weight in zip(estimates, weights)
    ) / max(sum(weights), 1e-9)
    confidence = frame_fraction * mean_confidence * math.exp(-dispersion / 0.15)
    confidence = max(0.0, min(1.0, confidence))
    methods = [str(item.get("method") or "unknown") for item in estimates]
    dominant_method = max(set(methods), key=methods.count)

    return calibrate_approach_estimate(
        {
            "anchor_x": max(-0.25, min(1.25, float(anchor_x))),
            "vanishing_y": max(-0.20, min(0.80, float(vanishing_y))),
            "confidence": float(confidence),
            "method": str(dominant_method),
            "support_frames": int(len(estimates)),
            "line_support": int(
                sum(int(item.get("support", 0) or 0) for item in estimates)
            ),
            "dispersion": float(dispersion),
        }
    )
