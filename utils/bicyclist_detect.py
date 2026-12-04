from typing import Optional

import numpy as np
import polars as pl
from typing import List, Any

# YOLO class IDs used by the project.
PERSON_CLASS = 0
BICYCLE_CLASS = 1


class Algorithm:
    def __init__(self) -> None:
        pass

    # ------------------------------------------------------------------
    # Generic helpers copied/adapted from utils.crossing.detection.Detection
    # ------------------------------------------------------------------
    @staticmethod
    def _first_float(value, default: Optional[float] = None) -> Optional[float]:
        """Return the first positive float found in a scalar, list-like value, or string."""
        if value is None:
            return default

        if isinstance(value, (list, tuple)):
            for item in value:
                found = Algorithm._first_float(item, None)
                if found is not None and found > 0:
                    return found
            return default

        try:
            found = float(value)
            if found > 0:
                return found
        except Exception:
            pass

        text = str(value)
        for ch in "[](){}'\"":
            text = text.replace(ch, " ")
        text = text.replace(",", " ")
        for token in text.split():
            try:
                found = float(token)
                if found > 0:
                    return found
            except Exception:
                continue
        return default

    @staticmethod
    def _fps_from_video_key(video_id: str, default: Optional[float] = None) -> Optional[float]:
        """Extract FPS from keys like videoId_startSeconds_fps, e.g. abc_31_30."""
        try:
            parts = str(video_id).rsplit("_", 2)
            if len(parts) == 3:
                return Algorithm._first_float(parts[-1], default)
        except Exception:
            pass
        return default

    @staticmethod
    def _resolve_fps(fps: Optional[float], df_mapping, video_id: str, default: float = 30.0) -> float:
        """Resolve FPS from an explicit value, video key suffix, or common mapping columns."""
        value = Algorithm._first_float(fps, None)
        if value is not None and value > 0:
            return float(value)

        value = Algorithm._fps_from_video_key(video_id, None)
        if value is not None and value > 0:
            return float(value)

        # Standalone fallback: try a few common mapping column names if available.
        try:
            if df_mapping is not None and hasattr(df_mapping, "columns"):
                columns = list(df_mapping.columns)
                fps_cols = [c for c in columns if str(c).lower() in {"fps", "fps_list", "video_fps"}]
                video_cols = [c for c in columns if str(c).lower() in {"video", "videos", "video_id", "video-id"}]
                if fps_cols and video_cols:
                    video_col = video_cols[0]
                    fps_col = fps_cols[0]
                    rows = df_mapping.filter(pl.col(video_col).cast(pl.Utf8, strict=False).str.contains(str(video_id)))
                    if rows.height > 0:
                        value = Algorithm._first_float(rows.get_column(fps_col)[0], None)
                        if value is not None and value > 0:
                            return float(value)
        except Exception:
            pass

        return float(default)

    @staticmethod
    def _scale_frames(value: int, fps: float, base_fps: float = 30.0, minimum: int = 1) -> int:
        """Scale a 30 fps calibrated frame threshold to the current FPS."""
        try:
            scaled = int(round(float(value) * float(fps) / float(base_fps)))
        except Exception:
            scaled = int(value)
        return max(int(minimum), int(scaled))

    @staticmethod
    def _dedup_per_frame(df: pl.DataFrame) -> pl.DataFrame:
        """Keep highest-confidence detection per (yolo-id, unique-id, frame-count)."""
        if "confidence" not in df.columns:
            return df.unique(subset=["yolo-id", "unique-id", "frame-count"], keep="first")

        return (
            df.sort(
                ["yolo-id", "unique-id", "frame-count", "confidence"],
                descending=[False, False, False, True],
            )
            .unique(subset=["yolo-id", "unique-id", "frame-count"], keep="first")
        )

    @staticmethod
    def _longest_frame_run(frames, *, gap_allow: int = 2) -> int:
        """Return the longest near-continuous run of frame numbers."""
        try:
            values = sorted({int(f) for f in frames})
        except Exception:
            return 0

        if not values:
            return 0

        max_run = 1
        cur_run = 1
        max_gap = max(int(gap_allow), 0) + 1
        prev = values[0]

        for frame in values[1:]:
            if int(frame) - int(prev) <= max_gap:
                cur_run += 1
            else:
                max_run = max(max_run, cur_run)
                cur_run = 1
            prev = frame

        return max(max_run, cur_run)

    # ------------------------------------------------------------------
    # Bicycle rider identification
    # ------------------------------------------------------------------
    @staticmethod
    def classify_bicyclist(
        df: pl.DataFrame,
        person_id,
        *,
        avg_height: Optional[float] = None,
        min_shared_frames: int = 4,
        min_continuous_shared_frames: int = 12,
        shared_run_gap_allow: int = 2,
        min_vehicle_width_ratio: float = 0.50,
        min_vehicle_width_ratio_frames: float = 0.65,
        dist_rel_thresh: float = 0.8,
        prox_req: float = 0.7,
        alpha_x: float = 0.75,
        beta_y: float = 0.08,
        gamma_y: float = 1.4,
        coloc_req: float = 0.7,
        sim_thresh: float = 0.4,
        sim_req: float = 0.5,
        min_motion_steps: int = 3,
        motion_coloc_min: float = 0.5,
        short_shared_frames: int = 8,
        short_sim_req: float = 0.8,
        short_disp_req: float = 0.12,
        eps: float = 1e-9,
        person_class: int = PERSON_CLASS,
        bicycle_class: int = BICYCLE_CLASS,
        pooled_min_coverage: float = 0.40,
        pooled_min_person_motion: float = 0.30,
        pooled_max_motion_mismatch: float = 0.50,
        pooled_max_offset_std: float = 0.25,
        pooled_min_seated_share: float = 0.35,
    ) -> dict:
        """
        Classify whether a person track is associated with a bicycle.

        This keeps the current detection.py rider thresholds, but only searches
        for YOLO bicycle detections. Motorcycles, cars, buses and trucks are not
        considered at all.
        """
        empty = {
            "is_bicyclist": False,
            "is_rider": False,
            "rider_type": None,
            "role": None,
            "vehicle_id": None,
            "score": 0.0,
            "shared_frames": 0,
            "longest_shared_run": 0,
        }

        if avg_height is not None:
            try:
                if float(avg_height) <= 0.0:
                    return empty.copy()
            except Exception:
                return empty.copy()

        df = Algorithm._dedup_per_frame(df)

        p = (
            df.filter((pl.col("yolo-id") == person_class) & (pl.col("unique-id") == person_id))
            .sort("frame-count")
        )
        if p.height == 0:
            return empty.copy()

        p_frames = p.get_column("frame-count").to_numpy()
        if p_frames.size < min_shared_frames:
            return empty.copy()

        first_frame = int(p_frames.min())
        last_frame = int(p_frames.max())

        bicycles = df.filter(
            (pl.col("frame-count") >= first_frame)
            & (pl.col("frame-count") <= last_frame)
            & (pl.col("yolo-id") == bicycle_class)
        )
        if bicycles.height == 0:
            return empty.copy()

        bicycle_ids = bicycles.select("unique-id").unique().to_series().to_list()
        p1 = p.unique(subset=["frame-count"], keep="first")

        best = None

        for bicycle_id in bicycle_ids:
            v = bicycles.filter(pl.col("unique-id") == bicycle_id).sort("frame-count")
            if v.height == 0:
                continue

            v1 = v.unique(subset=["frame-count"], keep="first")
            j = p1.join(v1, on="frame-count", how="inner", suffix="_v")
            shared = j.height
            if shared < min_shared_frames:
                continue

            longest_shared_run = Algorithm._longest_frame_run(
                j.get_column("frame-count").to_list(),
                gap_allow=shared_run_gap_allow,
            )
            if longest_shared_run < int(min_continuous_shared_frames):
                continue

            p_xy = j.select(["x-center", "y-center"]).to_numpy()
            v_xy = j.select(["x-center_v", "y-center_v"]).to_numpy()

            p_w = j.get_column("width").to_numpy()
            p_h = j.get_column("height").to_numpy()
            v_w = j.get_column("width_v").to_numpy()

            vehicle_width_ratio_arr = v_w / np.maximum(p_w, eps)
            vehicle_width_ratio = float(np.median(vehicle_width_ratio_arr))
            vehicle_width_ratio_pass_ratio = float(
                (vehicle_width_ratio_arr >= float(min_vehicle_width_ratio)).mean()
            )
            if vehicle_width_ratio_pass_ratio < float(min_vehicle_width_ratio_frames):
                continue

            dist = np.linalg.norm(p_xy - v_xy, axis=1)
            dist_rel = dist / np.maximum(p_h, eps)

            prox = dist_rel < dist_rel_thresh
            prox_ratio = float(prox.mean())
            if prox_ratio < prox_req:
                continue

            relx = v_xy[:, 0] - p_xy[:, 0]
            rely = v_xy[:, 1] - p_xy[:, 1]

            spatial = (
                (np.abs(relx) < alpha_x * p_w)
                & (rely > beta_y * p_h)
                & (rely < gamma_y * p_h)
            )

            coloc = prox & spatial
            coloc_ratio = float(coloc.mean())

            p_mov = np.diff(p_xy, axis=0)
            v_mov = np.diff(v_xy, axis=0)

            sim_ratio = 0.0
            if p_mov.shape[0] > 0:
                na = np.linalg.norm(p_mov, axis=1)
                nb = np.linalg.norm(v_mov, axis=1)
                move_mask = (na > eps) & (nb > eps)

                cos = np.zeros_like(na, dtype=float)
                cos[move_mask] = (
                    (p_mov[move_mask] * v_mov[move_mask]).sum(axis=1)
                    / (na[move_mask] * nb[move_mask])
                )

                prox_steps = prox[1:]
                m = min(len(prox_steps), len(cos), len(move_mask))
                prox_steps = prox_steps[:m]
                cos = cos[:m]
                move_mask = move_mask[:m]

                denom_mask = prox_steps & move_mask
                denom = int(denom_mask.sum())
                if denom >= min_motion_steps:
                    sim_ratio = float(((cos > sim_thresh) & denom_mask).sum() / denom)

            if shared < short_shared_frames:
                if shared > 1:
                    p_disp = float(np.linalg.norm(p_xy[-1] - p_xy[0]))
                    p_disp_rel = p_disp / float(np.maximum(np.mean(p_h), eps))
                else:
                    p_disp_rel = 0.0

                if not (sim_ratio >= short_sim_req or p_disp_rel >= short_disp_req):
                    continue

            ok = (coloc_ratio >= coloc_req) or (sim_ratio >= sim_req and coloc_ratio >= motion_coloc_min)
            if not ok:
                continue

            score = 0.7 * coloc_ratio + 0.2 * prox_ratio + 0.1 * float(sim_ratio)
            cand = {
                "is_bicyclist": True,
                "is_rider": True,
                "rider_type": "bicycle",
                "role": "rider",
                "vehicle_id": bicycle_id,
                "score": float(score),
                "shared_frames": int(shared),
                "longest_shared_run": int(longest_shared_run),
                "vehicle_width_ratio": float(vehicle_width_ratio),
                "vehicle_width_ratio_pass_ratio": float(vehicle_width_ratio_pass_ratio),
                "prox_ratio": prox_ratio,
                "coloc_ratio": coloc_ratio,
                "sim_ratio": float(sim_ratio),
            }

            if best is None or cand["score"] > best["score"]:
                best = cand

        if best is None:
            # crowd-city 32dccaf: the rider's body often hides the bicycle, so
            # YOLO sees it only intermittently and the tracker splits it across
            # ids; no single id then passes the continuous-run test above.
            # Pool the bicycle detections under the person instead.
            pooled = Algorithm._pooled_two_wheeler_association(
                p.unique(subset=["frame-count"], keep="first"),
                bicycles,
                min_shared_frames=min_shared_frames,
                min_continuous_shared_frames=min_continuous_shared_frames,
                min_vehicle_width_ratio=min_vehicle_width_ratio,
                dist_rel_thresh=dist_rel_thresh,
                alpha_x=alpha_x,
                beta_y=beta_y,
                gamma_y=gamma_y,
                min_coverage=pooled_min_coverage,
                min_person_motion=pooled_min_person_motion,
                max_motion_mismatch=pooled_max_motion_mismatch,
                max_offset_std=pooled_max_offset_std,
                min_seated_share=pooled_min_seated_share,
                bicycle_class=bicycle_class,
                eps=eps,
            )
            if pooled is None:
                return empty.copy()
            pooled["is_bicyclist"] = True
            pooled["pooled_vehicle_id_list"] = pooled.get("vehicle_id")
            pooled["vehicle_id"] = pooled["dominant_vehicle_id"]
            return pooled

        return best

    @staticmethod
    def _pooled_two_wheeler_association(
        person: pl.DataFrame,
        two_wheelers: pl.DataFrame,
        *,
        min_shared_frames: int,
        min_continuous_shared_frames: int,
        min_vehicle_width_ratio: float,
        dist_rel_thresh: float,
        alpha_x: float,
        beta_y: float,
        gamma_y: float,
        min_coverage: float,
        min_person_motion: float,
        max_motion_mismatch: float,
        max_offset_std: float,
        min_seated_share: float,
        bicycle_class: int,
        eps: float,
    ) -> Optional[dict]:
        """Detect a rider from two-wheeler detections pooled across tracker ids.

        Copied from crowd-city utils/crossing/detection.py (origin/main c4913e8,
        added in 32dccaf); keep the two in step.

        ``person`` holds one row per frame. In every frame the two-wheeler
        nearest the person's centre is kept if it sits in the rider position
        (below the torso, horizontally overlapping, at least half as wide);
        the frames that qualify are then judged together:

        - they must number at least ``min_shared_frames`` and span at least
          ``min_coverage`` of the person's track, so a few coincidental
          frames at one end of a crossing are not enough;
        - if the person moved noticeably over that span, the vehicle must have
          moved with them, which separates a ridden vehicle from a pedestrian
          walking past a parked one;
        - if the person barely moved, co-movement cannot be judged, so the
          vehicle must instead be present for ``min_continuous_shared_frames``
          frames in total;
        - the vehicle's horizontal offset from the person must stay steady
          (standard deviation at most ``max_offset_std`` person widths), and
          of the frames with any two-wheeler near the person, at least
          ``min_seated_share`` must have it in the rider position. A cyclist
          overtaking a pedestrian passes through the rider position briefly
          while sweeping across the pedestrian's box; a ridden vehicle stays
          put beneath its rider.
        """
        if person.height == 0 or two_wheelers.height == 0:
            return None

        joined = person.select(
            ["frame-count", "x-center", "y-center", "width", "height"]
        ).join(
            two_wheelers.select(
                ["frame-count", "unique-id", "yolo-id", "x-center", "y-center", "width", "height"]
            ),
            on="frame-count",
            how="inner",
            suffix="_v",
        )
        if joined.height == 0:
            return None

        joined = joined.with_columns(
            (pl.col("x-center_v") - pl.col("x-center")).alias("_relx"),
            (pl.col("y-center_v") - pl.col("y-center")).alias("_rely"),
        ).with_columns(
            (
                (pl.col("_relx") ** 2 + pl.col("_rely") ** 2).sqrt()
                / pl.max_horizontal(pl.col("height"), pl.lit(eps))
            ).alias("_dist_rel"),
        )
        seated = joined.filter(
            (pl.col("_dist_rel") < dist_rel_thresh)
            & (pl.col("_relx").abs() < alpha_x * pl.col("width"))
            & (pl.col("_rely") > beta_y * pl.col("height"))
            & (pl.col("_rely") < gamma_y * pl.col("height"))
            & (pl.col("width_v") >= min_vehicle_width_ratio * pl.col("width"))
        )
        if seated.height == 0:
            return None

        near_frames = joined.filter(
            pl.col("_dist_rel") < 1.25 * dist_rel_thresh
        ).get_column("frame-count").n_unique()

        seated = (
            seated.sort(["frame-count", "_dist_rel"])
            .unique(subset=["frame-count"], keep="first")
            .sort("frame-count")
        )
        shared = seated.height
        if shared < int(min_shared_frames):
            return None

        seated_share = float(shared) / float(max(near_frames, 1))
        if seated_share < float(min_seated_share):
            return None

        offset_std = float(
            (seated.get_column("_relx") / seated.get_column("width").clip(lower_bound=eps)).std() or 0.0
        )
        if offset_std > float(max_offset_std):
            return None

        person_frames = person.get_column("frame-count").to_numpy()
        person_span = float(person_frames.max() - person_frames.min() + 1)
        seated_frames = seated.get_column("frame-count").to_numpy()
        coverage = float(seated_frames.max() - seated_frames.min() + 1) / max(person_span, 1.0)
        if coverage < float(min_coverage):
            return None

        first = seated.row(0, named=True)
        last = seated.row(-1, named=True)
        person_disp = np.array(
            [last["x-center"] - first["x-center"], last["y-center"] - first["y-center"]]
        )
        vehicle_disp = np.array(
            [last["x-center_v"] - first["x-center_v"], last["y-center_v"] - first["y-center_v"]]
        )
        median_height = float(max(seated.get_column("height").median() or 0.0, eps))
        person_motion = float(np.linalg.norm(person_disp)) / median_height

        if person_motion >= float(min_person_motion):
            mismatch = float(np.linalg.norm(vehicle_disp - person_disp)) / max(
                float(np.linalg.norm(person_disp)), eps
            )
            if mismatch > float(max_motion_mismatch):
                return None
        else:
            mismatch = float("nan")
            if shared < int(min_continuous_shared_frames):
                return None

        vehicle_classes = seated.get_column("yolo-id").to_list()
        majority_class = max(set(vehicle_classes), key=vehicle_classes.count)
        vehicle_ids = seated.get_column("unique-id").unique().to_list()
        # crowd-cycling change: the convoy steps follow one bicycle track, so
        # also name the id seen most often under the rider.
        id_counts = seated.get_column("unique-id").value_counts(sort=True)
        dominant_vehicle_id = id_counts.row(0)[0]
        return {
            "dominant_vehicle_id": dominant_vehicle_id,
            "is_rider": True,
            "rider_type": "bicycle" if int(majority_class) == int(bicycle_class) else "motorcycle",
            "role": "rider",
            "vehicle_id": vehicle_ids[0] if len(vehicle_ids) == 1 else vehicle_ids,
            "score": float(min(1.0, coverage)),
            "shared_frames": int(shared),
            "longest_shared_run": int(
                Algorithm._longest_frame_run(seated_frames.tolist(), gap_allow=0)
            ),
            "pooled": True,
            "pooled_vehicle_ids": len(vehicle_ids),
            "coverage": coverage,
            "person_motion": person_motion,
            "motion_mismatch": mismatch,
            "seated_share": seated_share,
            "offset_std": offset_std,
        }

    @staticmethod
    def classify_rider_type(*args, **kwargs) -> dict:
        """
        Backwards-compatible alias.

        This file is bicycle-only, so the only possible positive rider type is bicycle.
        """
        return Algorithm.classify_bicyclist(*args, **kwargs)

    @staticmethod
    def is_rider_id(
        df: pl.DataFrame,
        id,
        avg_height: Optional[float] = None,
        min_shared_frames: int = 4,
        min_continuous_shared_frames: int = 12,
        shared_run_gap_allow: int = 2,
        min_vehicle_width_ratio: float = 0.50,
        min_vehicle_width_ratio_frames: float = 0.65,
        dist_rel_thresh: float = 0.8,
        prox_req: float = 0.7,
        alpha_x: float = 0.75,
        beta_y: float = 0.08,
        gamma_y: float = 1.4,
        coloc_req: float = 0.7,
        sim_thresh: float = 0.4,
        sim_req: float = 0.5,
        min_motion_steps: int = 3,
        motion_coloc_min: float = 0.5,
        short_shared_frames: int = 8,
        short_sim_req: float = 0.8,
        short_disp_req: float = 0.12,
        eps: float = 1e-9,
    ) -> bool:
        """Return True only when the person is associated with a bicycle."""
        res = Algorithm.classify_bicyclist(
            df,
            id,
            avg_height=avg_height,
            min_shared_frames=min_shared_frames,
            min_continuous_shared_frames=min_continuous_shared_frames,
            shared_run_gap_allow=shared_run_gap_allow,
            min_vehicle_width_ratio=min_vehicle_width_ratio,
            min_vehicle_width_ratio_frames=min_vehicle_width_ratio_frames,
            dist_rel_thresh=dist_rel_thresh,
            prox_req=prox_req,
            alpha_x=alpha_x,
            beta_y=beta_y,
            gamma_y=gamma_y,
            coloc_req=coloc_req,
            sim_thresh=sim_thresh,
            sim_req=sim_req,
            min_motion_steps=min_motion_steps,
            motion_coloc_min=motion_coloc_min,
            short_shared_frames=short_shared_frames,
            short_sim_req=short_sim_req,
            short_disp_req=short_disp_req,
            eps=eps,
        )
        return bool(res.get("is_bicyclist"))

    def is_bicyclist(
        self,
        df: pl.DataFrame,
        person_id,
        *,
        avg_height: Optional[float] = None,
        min_shared_frames: int = 4,
        min_continuous_shared_frames: int = 12,
        shared_run_gap_allow: int = 2,
        min_vehicle_width_ratio: float = 0.50,
        min_vehicle_width_ratio_frames: float = 0.65,
        dist_rel_thresh: float = 0.8,
        prox_req: float = 0.7,
        alpha_x: float = 0.75,
        beta_y: float = 0.08,
        gamma_y: float = 1.4,
        coloc_req: float = 0.7,
        sim_thresh: float = 0.4,
        sim_req: float = 0.5,
        min_motion_steps: int = 3,
        motion_coloc_min: float = 0.5,
        short_shared_frames: int = 8,
        short_sim_req: float = 0.8,
        short_disp_req: float = 0.12,
        eps: float = 1e-9,
        person_class: int = PERSON_CLASS,
        bicycle_class: int = BICYCLE_CLASS,
    ) -> bool:
        """Return True only when the person is associated with a bicycle."""
        res = Algorithm.classify_bicyclist(
            df,
            person_id,
            avg_height=avg_height,
            min_shared_frames=min_shared_frames,
            min_continuous_shared_frames=min_continuous_shared_frames,
            shared_run_gap_allow=shared_run_gap_allow,
            min_vehicle_width_ratio=min_vehicle_width_ratio,
            min_vehicle_width_ratio_frames=min_vehicle_width_ratio_frames,
            dist_rel_thresh=dist_rel_thresh,
            prox_req=prox_req,
            alpha_x=alpha_x,
            beta_y=beta_y,
            gamma_y=gamma_y,
            coloc_req=coloc_req,
            sim_thresh=sim_thresh,
            sim_req=sim_req,
            min_motion_steps=min_motion_steps,
            motion_coloc_min=motion_coloc_min,
            short_shared_frames=short_shared_frames,
            short_sim_req=short_sim_req,
            short_disp_req=short_disp_req,
            eps=eps,
            person_class=person_class,
            bicycle_class=bicycle_class,
        )
        return bool(res.get("is_bicyclist"))

    # ------------------------------------------------------------------
    # Camera/static-reference validation copied/adapted from detection.py
    # ------------------------------------------------------------------
    @staticmethod
    def static_reference_motion_stats(
        df: pl.DataFrame,
        person_id,
        STATIC_CLASS_IDS=(9, 10, 11, 12, 13),
        MIN_SHARED_FRAMES: int = 8,
        Q: float = 0.05,
        EPS: float = 1e-9,
    ) -> dict:
        """Return motion statistics between a person track and the best available static reference."""
        empty = {
            "has_reference": False,
            "static_id": None,
            "static_class": None,
            "shared_frames": 0,
            "person_x_range": 0.0,
            "static_x_range": 0.0,
            "relative_x_range": 0.0,
            "static_to_person_ratio": 0.0,
        }

        if df.height == 0:
            return empty

        if "confidence" in df.columns:
            df = Algorithm._dedup_per_frame(df)

        p = (
            df.filter((pl.col("yolo-id") == PERSON_CLASS) & (pl.col("unique-id") == person_id))
            .sort("frame-count")
        )
        if p.height == 0:
            return empty

        p = p.unique(subset=["frame-count"], keep="first")
        first_frame = int(p.get_column("frame-count").min())
        last_frame = int(p.get_column("frame-count").max())

        refs = df.filter(
            (pl.col("frame-count") >= first_frame)
            & (pl.col("frame-count") <= last_frame)
            & (pl.col("yolo-id").is_in(STATIC_CLASS_IDS))
        )
        if refs.height == 0:
            return empty

        def robust_range(values) -> float:
            arr = np.asarray(values, dtype=float)
            arr = arr[np.isfinite(arr)]
            if arr.size == 0:
                return 0.0
            lo = float(np.quantile(arr, float(Q)))
            hi = float(np.quantile(arr, 1.0 - float(Q)))
            return max(0.0, hi - lo)

        best = None
        for ref_id in refs.select("unique-id").unique().to_series().to_list():
            r = refs.filter(pl.col("unique-id") == ref_id).sort("frame-count")
            if r.height == 0:
                continue

            r = r.unique(subset=["frame-count"], keep="first")
            joined = p.join(r, on="frame-count", how="inner", suffix="_ref")
            shared = joined.height
            if shared < int(MIN_SHARED_FRAMES):
                continue

            person_x = joined.get_column("x-center").cast(pl.Float64, strict=False).to_numpy()
            ref_x = joined.get_column("x-center_ref").cast(pl.Float64, strict=False).to_numpy()

            person_x_range = robust_range(person_x)
            static_x_range = robust_range(ref_x)
            relative_x_range = robust_range(person_x - ref_x)
            ratio = static_x_range / max(person_x_range, float(EPS))

            ref_class = None
            try:
                ref_class = int(r.get_column("yolo-id")[0])
            except Exception:
                ref_class = None

            cand = {
                "has_reference": True,
                "static_id": ref_id,
                "static_class": ref_class,
                "shared_frames": int(shared),
                "person_x_range": float(person_x_range),
                "static_x_range": float(static_x_range),
                "relative_x_range": float(relative_x_range),
                "static_to_person_ratio": float(ratio),
            }

            if best is None or (cand["shared_frames"], cand["static_x_range"]) > (
                best["shared_frames"], best["static_x_range"]
            ):
                best = cand

        return best if best is not None else empty

    @staticmethod
    def is_valid_crossing(
        df: pl.DataFrame,
        person_id,
        ratio_thresh: float = 0.6,
        STATIC_CLASS_IDS=(9, 10, 11, 12, 13),
        MIN_SHARED_FRAMES: int = 8,
        RELX_MIN: float = 0.01,
        Q: float = 0.05,
        EPS: float = 1e-9,
    ) -> bool:
        """Reject apparent road crossings mostly caused by camera/static scene motion."""
        stats = Algorithm.static_reference_motion_stats(
            df,
            person_id,
            STATIC_CLASS_IDS=STATIC_CLASS_IDS,
            MIN_SHARED_FRAMES=MIN_SHARED_FRAMES,
            Q=Q,
            EPS=EPS,
        )

        if not bool(stats.get("has_reference")):
            return True

        person_x_range = float(stats.get("person_x_range", 0.0) or 0.0)
        static_x_range = float(stats.get("static_x_range", 0.0) or 0.0)
        relative_x_range = float(stats.get("relative_x_range", 0.0) or 0.0)

        if person_x_range <= float(EPS):
            return False

        ratio = static_x_range / max(person_x_range, float(EPS))

        # Same decision rule as detection.py:
        # A. Tiny relative motion means the person moves with the background.
        # B. High camera-dominance plus weak relative motion is also invalid.
        if relative_x_range < float(RELX_MIN):
            return False

        if ratio >= float(ratio_thresh) and relative_x_range < (2.0 * float(RELX_MIN)):
            return False

        return True

    # ------------------------------------------------------------------
    # Cyclist crossing detection
    # ------------------------------------------------------------------

    @staticmethod
    def identify_bicyclists(
        df: pl.DataFrame,
        *,
        avg_height: Optional[float] = None,
        min_shared_frames: int = 4,
        min_continuous_shared_frames: int = 12,
        shared_run_gap_allow: int = 2,
        min_vehicle_width_ratio: float = 0.50,
        min_vehicle_width_ratio_frames: float = 0.65,
        score_thresh: float = 0.0,
        enforce_unique_bicycle: bool = True,
        person_class: int = PERSON_CLASS,
        bicycle_class: int = BICYCLE_CLASS,
    ) -> pl.DataFrame:
        """Return a person to bicycle mapping for confirmed bicyclists only.

        Output columns:
        - cyclist_id: person track id
        - bicycle_id: associated YOLO bicycle track id
        - score, shared_frames, longest_shared_run, vehicle_width_ratio,
          vehicle_width_ratio_pass_ratio
        """
        schema = {
            "cyclist_id": pl.Int64,
            "bicycle_id": pl.Int64,
            "score": pl.Float64,
            "shared_frames": pl.Int64,
            "longest_shared_run": pl.Int64,
            "vehicle_width_ratio": pl.Float64,
            "vehicle_width_ratio_pass_ratio": pl.Float64,
        }

        if df.height == 0:
            return pl.DataFrame(schema=schema)

        df = Algorithm._dedup_per_frame(df)
        person_ids = (
            df.filter(pl.col("yolo-id") == int(person_class))
            .select("unique-id")
            .unique()
            .to_series()
            .to_list()
        )

        rows: list[dict] = []
        for pid in person_ids:
            res = Algorithm.classify_bicyclist(
                df,
                pid,
                avg_height=avg_height,
                min_shared_frames=min_shared_frames,
                min_continuous_shared_frames=min_continuous_shared_frames,
                shared_run_gap_allow=shared_run_gap_allow,
                min_vehicle_width_ratio=min_vehicle_width_ratio,
                min_vehicle_width_ratio_frames=min_vehicle_width_ratio_frames,
                person_class=person_class,
                bicycle_class=bicycle_class,
            )
            if not bool(res.get("is_bicyclist")):
                continue
            if float(res.get("score", 0.0) or 0.0) < float(score_thresh):
                continue
            if res.get("vehicle_id") is None:
                continue

            rows.append(
                {
                    "cyclist_id": int(pid),
                    "bicycle_id": int(res["vehicle_id"]),
                    "score": float(res.get("score", 0.0) or 0.0),
                    "shared_frames": int(res.get("shared_frames", 0) or 0),
                    "longest_shared_run": int(res.get("longest_shared_run", 0) or 0),
                    "vehicle_width_ratio": float(res.get("vehicle_width_ratio", 0.0) or 0.0),
                    "vehicle_width_ratio_pass_ratio": float(res.get("vehicle_width_ratio_pass_ratio", 0.0) or 0.0),
                }
            )

        if not rows:
            return pl.DataFrame(schema=schema)

        out = pl.DataFrame(rows)

        # Trackers sometimes assign several person IDs to one bicycle. Keep the
        # strongest person association for each bicycle to avoid double counting.
        if bool(enforce_unique_bicycle) and out.height > 0:
            out = (
                out.sort(
                    [
                        "bicycle_id",
                        "longest_shared_run",
                        "shared_frames",
                        "vehicle_width_ratio_pass_ratio",
                        "score",
                    ],
                    descending=[False, True, True, True, True],
                )
                .unique(subset=["bicycle_id"], keep="first")
            )

        return out

    @staticmethod
    def _empty_crossing_events() -> pl.DataFrame:
        """Return an empty crossing-event table with stable schema."""
        return pl.DataFrame(
            schema={
                "video_id": pl.Utf8,
                "cyclist_id": pl.Int64,
                "bicycle_id": pl.Int64,
                "start_frame": pl.Int64,
                "end_frame": pl.Int64,
                "direction": pl.Utf8,
                "x_range": pl.Float64,
                "x_speed": pl.Float64,
                "road_frames": pl.Int64,
                "median_height": pl.Float64,
                "median_width": pl.Float64,
                "y_gross_motion": pl.Float64,
            }
        )

    def cyclist_crossing(
        self,
        dataframe: pl.DataFrame,
        video_id: str,
        df_mapping,
        min_x: float,
        max_x: float,
        person_id=PERSON_CLASS,
        tol: float = 0.00,
        min_track_frames: int = 10,
        min_road_frames: int = 3,
        max_track_gap_frames: int = 30,
        min_crossing_x_range: float = 0.14,
        max_crossing_speed_per_frame: Optional[float] = None,
        weak_crossing_x_range: float = 0.64,
        low_x_range: float = 0.30,
        low_x_min_road_frames: int = 20,
        tiny_long_track_x_range: float = 0.36,
        tiny_long_track_height: float = 0.12,
        tiny_long_track_road_frames: int = 50,
        slender_track_width: float = 0.05,
        slender_track_height: float = 0.26,
        slender_track_min_road_frames: int = 5,
        slender_track_max_road_frames: int = 49,
        strong_static_relx: float = 0.155,
        heavy_camera_static_frames: int = 80,
        heavy_camera_static_sx: float = 0.02,
        large_lateral_x_range: float = 0.56,
        large_lateral_tiny_height: float = 0.105,
        camera_static_sx: float = 0.25,
        camera_static_ratio: float = 0.60,
        camera_static_relx: float = 0.18,
        camera_static_height: float = 0.15,
        camera_static_tiny_relx: float = 0.12,
        camera_static_tiny_relx_height: float = 0.19,
        weak_y_jitter_x_range: float = 0.50,
        weak_y_jitter_motion: float = 0.30,
        weak_y_jitter_height: float = 0.22,
        no_static_slender_height: float = 0.24,
        no_static_slender_max_road_frames: int = 20,
        tiny_no_static_height: float = 0.12,
        tiny_no_static_width: float = 0.026,
        tiny_no_static_min_road_frames: int = 10,
        no_static_tiny_min_road_frames: int = 5,
        no_static_tiny_fast_speed: float = 0.006,
        slender_static_relx_min: float = 0.13,
        camera_tiny_height: float = 0.15,
        fps: Optional[float] = None,
        base_fps: float = 30.0,
        min_static_shared_frames: int = 8,
        long_weak_road_frames: int = 90,
        jitter_road_frames: int = 40,
        camera_min_road_frames: int = 5,
        avg_height: Optional[float] = None,
        bicycle_class: int = BICYCLE_CLASS,
        return_details: bool = False,
    ):
        """Detect bicyclists who cross the road in front of the dashcam.

        Logic:
        1. Use the person track as the cyclist/rider track.
        2. Confirm the person is associated with a YOLO bicycle only.
        3. Apply the same left/road/right road-state crossing logic and the
           same false-positive filters used by the pedestrian crossing detector.

        Returns by default:
            (cyclist_ids, cyclist_candidate_ids)

        If return_details=True:
            (cyclist_ids, cyclist_candidate_ids, crossing_events)
        """
        fps_value = Algorithm._resolve_fps(fps, df_mapping, video_id, default=float(base_fps))
        base_fps_value = max(float(base_fps), 1e-9)

        # All *_frames inputs are calibrated for 30 fps by default. Scale them
        # so the real-time duration stays equivalent across FPS values.
        min_track_frames_s = Algorithm._scale_frames(min_track_frames, fps_value, base_fps_value, minimum=1)
        min_road_frames_s = Algorithm._scale_frames(min_road_frames, fps_value, base_fps_value, minimum=1)
        max_track_gap_frames_s = Algorithm._scale_frames(max_track_gap_frames, fps_value, base_fps_value, minimum=0)
        low_x_min_road_frames_s = Algorithm._scale_frames(low_x_min_road_frames, fps_value, base_fps_value, minimum=1)
        tiny_long_track_road_frames_s = Algorithm._scale_frames(
            tiny_long_track_road_frames, fps_value, base_fps_value, minimum=1
        )
        slender_track_min_road_frames_s = Algorithm._scale_frames(
            slender_track_min_road_frames, fps_value, base_fps_value, minimum=1
        )
        slender_track_max_road_frames_s = Algorithm._scale_frames(
            slender_track_max_road_frames, fps_value, base_fps_value, minimum=1
        )
        no_static_slender_max_road_frames_s = Algorithm._scale_frames(
            no_static_slender_max_road_frames, fps_value, base_fps_value, minimum=1
        )
        tiny_no_static_min_road_frames_s = Algorithm._scale_frames(
            tiny_no_static_min_road_frames, fps_value, base_fps_value, minimum=1
        )
        no_static_tiny_min_road_frames_s = Algorithm._scale_frames(
            no_static_tiny_min_road_frames, fps_value, base_fps_value, minimum=1
        )
        min_static_shared_frames_s = Algorithm._scale_frames(
            min_static_shared_frames, fps_value, base_fps_value, minimum=1
        )
        long_weak_road_frames_s = Algorithm._scale_frames(long_weak_road_frames, fps_value, base_fps_value, minimum=1)
        jitter_road_frames_s = Algorithm._scale_frames(jitter_road_frames, fps_value, base_fps_value, minimum=1)
        camera_min_road_frames_s = Algorithm._scale_frames(
            camera_min_road_frames, fps_value, base_fps_value, minimum=1
        )

        rider_min_shared_frames_s = Algorithm._scale_frames(4, fps_value, base_fps_value, minimum=1)
        rider_min_continuous_shared_frames_s = Algorithm._scale_frames(12, fps_value, base_fps_value, minimum=1)
        rider_shared_run_gap_allow_s = Algorithm._scale_frames(2, fps_value, base_fps_value, minimum=0)
        rider_min_motion_steps_s = Algorithm._scale_frames(3, fps_value, base_fps_value, minimum=1)
        rider_short_shared_frames_s = Algorithm._scale_frames(8, fps_value, base_fps_value, minimum=1)

        crossed_df = dataframe.filter(pl.col("yolo-id") == int(person_id))
        if crossed_df.height == 0:
            if return_details:
                return [], [], Algorithm._empty_crossing_events()
            return [], []

        crossed_df = Algorithm._dedup_per_frame(crossed_df)

        tracks = (
            crossed_df.select(["unique-id", "frame-count", "x-center", "y-center", "width", "height"])
            .sort(["unique-id", "frame-count"])
        )
        if tracks.height == 0:
            if return_details:
                return [], [], Algorithm._empty_crossing_events()
            return [], []

        left_hard = float(min_x) - float(tol)
        left_soft = float(min_x) + float(tol)
        right_soft = float(max_x) - float(tol)
        right_hard = float(max_x) + float(tol)

        def split_segments(track: pl.DataFrame) -> List[pl.DataFrame]:
            """Split one tracker id into near-continuous temporal segments."""
            if track.height == 0:
                return []

            frames = track.get_column("frame-count").cast(pl.Int64, strict=False).to_list()
            if not frames:
                return []

            segments: List[pl.DataFrame] = []
            start_idx = 0
            prev_frame = int(frames[0])
            max_gap = max(int(max_track_gap_frames_s), 0)

            for idx in range(1, len(frames)):
                frame = int(frames[idx])
                if frame - prev_frame > max_gap:
                    segments.append(track.slice(start_idx, idx - start_idx))
                    start_idx = idx
                prev_frame = frame

            segments.append(track.slice(start_idx, len(frames) - start_idx))
            return segments

        def build_states(x: np.ndarray) -> np.ndarray:
            states = np.empty(x.size, dtype=np.int8)
            if x.size == 0:
                return states

            x0 = float(x[0])
            if x0 < float(min_x):
                s = 0
            elif x0 > float(max_x):
                s = 2
            else:
                s = 1
            states[0] = s

            for i in range(1, x.size):
                xi = float(x[i])

                if xi <= left_hard:
                    s = 0
                elif xi >= right_hard:
                    s = 2
                elif left_soft <= xi <= right_soft:
                    s = 1
                else:
                    # Buffer region: keep previous state to suppress boundary flicker.
                    s = s

                states[i] = s

            return states

        def segment_is_candidate(seg: pl.DataFrame) -> bool:
            if seg.height < int(min_track_frames_s):
                return False

            x = seg.get_column("x-center").cast(pl.Float64, strict=False).to_numpy()
            if x.size == 0:
                return False

            states = build_states(x)

            is_left = states == 0
            is_road = states == 1
            is_right = states == 2

            if int(is_road.sum()) < int(min_road_frames_s):
                return False

            left_before = np.maximum.accumulate(is_left)
            right_before = np.maximum.accumulate(is_right)
            left_after = np.maximum.accumulate(is_left[::-1])[::-1]
            right_after = np.maximum.accumulate(is_right[::-1])[::-1]

            crossing_mask = is_road & ((left_before & right_after) | (right_before & left_after))
            return bool(crossing_mask.any())

        uids = tracks.select("unique-id").unique().to_series().to_list()

        candidate_segments: List[dict[str, Any]] = []
        cyclist_candidate_ids: List[Any] = []

        for uid in uids:
            tr = tracks.filter(pl.col("unique-id") == uid).sort("frame-count")
            if tr.height < int(min_track_frames_s):
                continue

            for seg in split_segments(tr):
                if not segment_is_candidate(seg):
                    continue

                frames = seg.get_column("frame-count").cast(pl.Int64, strict=False).to_numpy()
                x = seg.get_column("x-center").cast(pl.Float64, strict=False).to_numpy()
                if frames.size == 0 or x.size == 0:
                    continue

                start_frame = int(frames.min())
                end_frame = int(frames.max())
                segment_df = dataframe.filter(
                    (pl.col("frame-count") >= int(start_frame))
                    & (pl.col("frame-count") <= int(end_frame))
                )

                rider_res = Algorithm.classify_bicyclist(
                    segment_df,
                    uid,
                    avg_height=avg_height,
                    min_shared_frames=rider_min_shared_frames_s,
                    min_continuous_shared_frames=rider_min_continuous_shared_frames_s,
                    shared_run_gap_allow=rider_shared_run_gap_allow_s,
                    min_motion_steps=rider_min_motion_steps_s,
                    short_shared_frames=rider_short_shared_frames_s,
                    person_class=int(person_id),
                    bicycle_class=int(bicycle_class),
                )
                if not bool(rider_res.get("is_bicyclist")):
                    continue

                duration = max(1, end_frame - start_frame + 1)
                x_range = float(np.nanmax(x) - np.nanmin(x))
                x_speed = float(x_range / duration)

                states = build_states(x)
                road_frames = int((states == 1).sum())

                height = seg.get_column("height").cast(pl.Float64, strict=False).to_numpy()
                median_height = float(np.nanmedian(height)) if height.size > 0 else 0.0

                width = seg.get_column("width").cast(pl.Float64, strict=False).to_numpy()
                median_width = float(np.nanmedian(width)) if width.size > 0 else 0.0

                y = seg.get_column("y-center").cast(pl.Float64, strict=False).to_numpy()
                y_gross_motion = float(np.nansum(np.abs(np.diff(y)))) if y.size > 1 else 0.0

                direction = "left_to_right" if float(x[-1]) > float(x[0]) else "right_to_left"

                candidate_segments.append(
                    {
                        "uid": uid,
                        "bicycle_id": rider_res.get("vehicle_id"),
                        "start_frame": start_frame,
                        "end_frame": end_frame,
                        "direction": direction,
                        "x_range": x_range,
                        "x_speed": x_speed,
                        "road_frames": road_frames,
                        "median_height": median_height,
                        "median_width": median_width,
                        "y_gross_motion": y_gross_motion,
                    }
                )
                if uid not in cyclist_candidate_ids:
                    cyclist_candidate_ids.append(uid)

        cyclist_ids: List[Any] = []
        event_rows: list[dict] = []

        for cand in candidate_segments:
            uid = cand["uid"]
            start_frame = int(cand["start_frame"])
            end_frame = int(cand["end_frame"])
            x_range = float(cand["x_range"])
            x_speed = float(cand["x_speed"])
            road_frames = int(cand["road_frames"])
            median_height = float(cand["median_height"])
            median_width = float(cand["median_width"])
            y_gross_motion = float(cand["y_gross_motion"])

            segment_df = dataframe.filter(
                (pl.col("frame-count") >= int(start_frame))
                & (pl.col("frame-count") <= int(end_frame))
            )

            static_stats = Algorithm.static_reference_motion_stats(
                segment_df, uid, MIN_SHARED_FRAMES=min_static_shared_frames_s
            )
            static_shared = int(static_stats.get("shared_frames", 0) or 0)
            static_sx_range = float(static_stats.get("static_x_range", 0.0) or 0.0)
            static_relx_range = float(static_stats.get("relative_x_range", 0.0) or 0.0)
            static_ratio = float(static_stats.get("static_to_person_ratio", 0.0) or 0.0)

            if x_range < float(min_crossing_x_range):
                continue

            if x_range < float(low_x_range) and road_frames < int(low_x_min_road_frames_s):
                continue

            if x_range < float(weak_crossing_x_range) and road_frames > int(long_weak_road_frames_s):
                continue

            if x_range < 0.56 and road_frames > int(jitter_road_frames_s) and y_gross_motion > 0.30:
                continue

            if (
                x_range < float(weak_y_jitter_x_range)
                and y_gross_motion > float(weak_y_jitter_motion)
                and median_height < float(weak_y_jitter_height)
            ):
                continue

            if (
                x_range < float(tiny_long_track_x_range)
                and median_height < float(tiny_long_track_height)
                and road_frames >= int(tiny_long_track_road_frames_s)
            ):
                continue

            if (
                static_shared < int(min_static_shared_frames_s)
                and median_height <= float(tiny_no_static_height)
                and median_width <= float(tiny_no_static_width)
                and (
                    road_frames >= int(tiny_no_static_min_road_frames_s)
                    or road_frames >= int(no_static_tiny_min_road_frames_s)
                    or x_speed >= float(no_static_tiny_fast_speed)
                )
            ):
                continue

            if static_sx_range >= float(camera_static_sx) and static_ratio >= float(camera_static_ratio):
                if median_height <= float(camera_tiny_height) and road_frames >= int(camera_min_road_frames_s):
                    continue
                if (static_relx_range <= float(camera_static_tiny_relx)
                        and median_height <= float(camera_static_tiny_relx_height)):
                    continue
                if static_relx_range <= float(camera_static_relx) and median_height <= float(camera_static_height):
                    continue

            if (
                median_width <= float(slender_track_width)
                and median_height < float(slender_track_height)
                and int(slender_track_min_road_frames_s) <= road_frames <= int(slender_track_max_road_frames_s)
            ):
                if static_shared < int(min_static_shared_frames_s):
                    if (median_height < float(no_static_slender_height)
                            and road_frames <= int(no_static_slender_max_road_frames_s)):
                        continue
                else:
                    if static_relx_range < float(slender_static_relx_min):
                        continue
                    if (
                        static_sx_range >= float(camera_static_sx)
                        and static_ratio >= float(camera_static_ratio)
                        and median_height <= float(camera_tiny_height)
                    ):
                        continue

            if (
                x_range > float(large_lateral_x_range)
                and median_height < float(large_lateral_tiny_height)
                and road_frames >= int(camera_min_road_frames_s)
                and static_sx_range >= float(camera_static_sx)
                and static_ratio >= float(camera_static_ratio)
                and static_relx_range < 0.20
            ):
                continue

            if max_crossing_speed_per_frame is not None and x_speed > float(max_crossing_speed_per_frame):
                continue

            if not Algorithm.is_valid_crossing(segment_df, uid, MIN_SHARED_FRAMES=min_static_shared_frames_s):
                continue

            if uid not in cyclist_ids:
                cyclist_ids.append(uid)

            try:
                cyclist_id_int = int(uid)
            except Exception:
                cyclist_id_int = uid
            try:
                bicycle_id_int = int(cand.get("bicycle_id")) if cand.get("bicycle_id") is not None else -1
            except Exception:
                bicycle_id_int = -1

            event_rows.append(
                {
                    "video_id": str(video_id),
                    "cyclist_id": cyclist_id_int,
                    "bicycle_id": bicycle_id_int,
                    "start_frame": int(start_frame),
                    "end_frame": int(end_frame),
                    "direction": str(cand["direction"]),
                    "x_range": float(x_range),
                    "x_speed": float(x_speed),
                    "road_frames": int(road_frames),
                    "median_height": float(median_height),
                    "median_width": float(median_width),
                    "y_gross_motion": float(y_gross_motion),
                }
            )

        if return_details:
            events = pl.DataFrame(event_rows) if event_rows else Algorithm._empty_crossing_events()
            return cyclist_ids, cyclist_candidate_ids, events

        return cyclist_ids, cyclist_candidate_ids

    # Alias with previous naming style.
    bicyclist_crossing = cyclist_crossing
