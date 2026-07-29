"""Ego motion estimation for dashcam cyclist crossing validation.

This module implements a lightweight, map free approximation inspired by
motion based traffic light to lane assignment: infer whether the dashcam vehicle
continues straight, turns left, turns right, is stopped, or is unknown by using
optical flow in frames after the crossing event.

It is intended for offline video analysis. It deliberately avoids old tl2la
runtime dependencies and works with the current crowd cycling environment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class EgoMotionConfig:
    min_feature_count: int = 40
    min_pair_count: int = 2
    stopped_flow_threshold: float = 0.0018
    turn_flow_threshold: float = 0.0045
    max_frames_used: int = 24
    resize_width: int = 640


class EgoMotionEstimator:
    """Estimate coarse dashcam vehicle manoeuvre from sparse optical flow.

    Output manoeuvres:
    - straight: visible motion but weak horizontal yaw cue
    - left: image content drifts right, consistent with vehicle/camera turning left
    - right: image content drifts left, consistent with vehicle/camera turning right
    - stopped: very small optical flow magnitude
    - unknown: insufficient reliable features

    This is a heuristic for offline relevance selection, not a calibrated
    vehicle odometry estimator.
    """

    def __init__(self, config: EgoMotionConfig | None = None) -> None:
        self.config = config or EgoMotionConfig()

    @staticmethod
    def _to_gray(frame: Any, resize_width: int) -> np.ndarray | None:
        if frame is None:
            return None
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        except Exception:
            return None
        h, w = gray.shape[:2]
        if w > resize_width > 0:
            scale = resize_width / float(w)
            gray = cv2.resize(gray, (resize_width, max(1, int(round(h * scale)))))
        return gray

    @staticmethod
    def _mask_static_dashboard(gray: np.ndarray) -> np.ndarray:
        """Keep the forward scene and remove very bottom dashboard/bonnet area."""
        h, w = gray.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        y1 = int(round(0.12 * h))
        y2 = int(round(0.82 * h))
        x1 = int(round(0.08 * w))
        x2 = int(round(0.92 * w))
        mask[y1:y2, x1:x2] = 255
        return mask

    def estimate(self, frames: list[tuple[int, Any]]) -> dict:
        if not frames or len(frames) < 2:
            return self._unknown("not enough ego motion frames")

        cfg = self.config
        selected = frames[: max(2, int(cfg.max_frames_used))]
        grays: list[tuple[int, np.ndarray]] = []
        for csv_frame, frame in selected:
            gray = self._to_gray(frame, cfg.resize_width)
            if gray is not None:
                grays.append((int(csv_frame), gray))

        if len(grays) < 2:
            return self._unknown("could not convert enough frames to grayscale")

        pair_dx: list[float] = []
        pair_mag: list[float] = []
        pair_feature_counts: list[int] = []

        lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )

        for (_f0, g0), (_f1, g1) in zip(grays[:-1], grays[1:]):
            mask = self._mask_static_dashboard(g0)
            pts0 = cv2.goodFeaturesToTrack(
                g0,
                maxCorners=400,
                qualityLevel=0.01,
                minDistance=8,
                mask=mask,
                blockSize=7,
            )
            if pts0 is None or len(pts0) < int(cfg.min_feature_count):
                continue

            pts1, status, _err = cv2.calcOpticalFlowPyrLK(g0, g1, pts0, None, **lk_params)
            if pts1 is None or status is None:
                continue

            valid = status.reshape(-1).astype(bool)
            if int(valid.sum()) < int(cfg.min_feature_count):
                continue

            p0 = pts0.reshape(-1, 2)[valid]
            p1 = pts1.reshape(-1, 2)[valid]
            flow = p1 - p0

            h, w = g0.shape[:2]
            dx_norm = flow[:, 0] / max(float(w), 1.0)
            mag_norm = np.linalg.norm(flow, axis=1) / max(float(w), 1.0)

            # Robustly remove very large outliers caused by moving objects.
            if dx_norm.size > 10:
                q_low, q_high = np.quantile(dx_norm, [0.10, 0.90])
                keep = (dx_norm >= q_low) & (dx_norm <= q_high)
                dx_norm = dx_norm[keep]
                mag_norm = mag_norm[keep]

            if dx_norm.size == 0:
                continue

            pair_dx.append(float(np.median(dx_norm)))
            pair_mag.append(float(np.median(mag_norm)))
            pair_feature_counts.append(int(dx_norm.size))

        if len(pair_dx) < int(cfg.min_pair_count):
            return self._unknown("insufficient reliable optical flow pairs")

        median_dx = float(np.median(np.asarray(pair_dx, dtype=float)))
        median_mag = float(np.median(np.asarray(pair_mag, dtype=float)))
        total_features = int(sum(pair_feature_counts))

        if median_mag < float(cfg.stopped_flow_threshold):
            manoeuvre = "stopped"
            confidence = min(1.0, max(0.0, 1.0 - median_mag / max(float(cfg.stopped_flow_threshold), 1e-9)))
            reason = "very_low_forward_scene_flow"
        elif median_dx > float(cfg.turn_flow_threshold):
            manoeuvre = "left"
            confidence = min(1.0, abs(median_dx) / (float(cfg.turn_flow_threshold) * 3.0))
            reason = "image_flow_right_consistent_with_left_turn"
        elif median_dx < -float(cfg.turn_flow_threshold):
            manoeuvre = "right"
            confidence = min(1.0, abs(median_dx) / (float(cfg.turn_flow_threshold) * 3.0))
            reason = "image_flow_left_consistent_with_right_turn"
        else:
            manoeuvre = "straight"
            # Confidence is higher when there is motion but little lateral yaw cue.
            lateral_ratio = abs(median_dx) / max(float(cfg.turn_flow_threshold), 1e-9)
            motion_strength = min(1.0, median_mag / max(float(cfg.stopped_flow_threshold) * 5.0, 1e-9))
            confidence = max(0.0, min(1.0, motion_strength * (1.0 - 0.5 * min(lateral_ratio, 1.0))))
            reason = "forward_motion_with_weak_lateral_yaw"

        return {
            "ego_manoeuvre": manoeuvre,
            "ego_manoeuvre_confidence": round(float(confidence), 4),
            "ego_motion_frame_pairs": int(len(pair_dx)),
            "ego_motion_feature_count": total_features,
            "ego_motion_median_dx": round(median_dx, 6),
            "ego_motion_median_magnitude": round(median_mag, 6),
            "ego_motion_notes": reason,
        }

    @staticmethod
    def _unknown(reason: str) -> dict:
        return {
            "ego_manoeuvre": "unknown",
            "ego_manoeuvre_confidence": 0.0,
            "ego_motion_frame_pairs": 0,
            "ego_motion_feature_count": 0,
            "ego_motion_median_dx": 0.0,
            "ego_motion_median_magnitude": 0.0,
            "ego_motion_notes": str(reason),
        }
