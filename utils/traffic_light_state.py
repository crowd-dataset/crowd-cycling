"""KASTEL traffic light detection for car approach relevance selection.

All detections retain full frame coordinates. Relevance is decided separately
using signal type, local car approach geometry and temporal evidence.
"""

from __future__ import annotations

from typing import Any

try:
    from ultralytics import YOLO
except Exception:  # pragma: no cover
    YOLO = None  # type: ignore[assignment]

try:
    from utils.traffic_light_relevance import (
        classify_signal_type,
        select_relevant_traffic_light,
        simplify_state,
    )
except Exception:  # pragma: no cover
    from traffic_light_relevance import (  # type: ignore
        classify_signal_type,
        select_relevant_traffic_light,
        simplify_state,
    )


class TrafficLightStateDetector:
    """Wrapper around a pretrained KASTEL traffic light state model."""

    def __init__(
        self,
        model_path: str,
        *,
        confidence: float = 0.25,
        upper_y_ratio: float = 0.70,
        min_box_area_ratio: float = 0.0,
        min_state_confidence: float = 0.55,
        anchor_frame_tolerance: int = 12,
        max_anchor_centre_distance: float = 0.18,
        min_anchor_iou: float = 0.01,
        imgsz: int = 1280,
        min_relevance_score: float = 0.38,
        min_relevance_margin: float = 0.08,
        batch_size: int = 2,
        min_box_width_pixels: float = 2.5,
        min_box_height_pixels: float = 6.0,
        min_box_area_pixels: float = 20.0,
        retry_min_box_width_pixels: float = 3.0,
        retry_min_box_height_pixels: float = 7.0,
        retry_min_box_area_pixels: float = 24.0,
    ) -> None:
        if YOLO is None:
            raise ImportError("ultralytics is not installed. Run: uv add ultralytics")

        self.model_path = str(model_path)
        self.confidence = float(confidence)
        self.upper_y_ratio = float(upper_y_ratio)
        self.min_box_area_ratio = float(min_box_area_ratio)
        self.min_state_confidence = float(min_state_confidence)
        self.anchor_frame_tolerance = int(anchor_frame_tolerance)
        self.max_anchor_centre_distance = float(max_anchor_centre_distance)
        self.min_anchor_iou = float(min_anchor_iou)
        self.imgsz = int(imgsz)
        self.min_relevance_score = float(min_relevance_score)
        self.min_relevance_margin = float(min_relevance_margin)
        self.batch_size = max(1, int(batch_size))
        self.min_box_width_pixels = max(0.0, float(min_box_width_pixels))
        self.min_box_height_pixels = max(0.0, float(min_box_height_pixels))
        self.min_box_area_pixels = max(0.0, float(min_box_area_pixels))
        self.retry_min_box_width_pixels = max(
            self.min_box_width_pixels,
            float(retry_min_box_width_pixels),
        )
        self.retry_min_box_height_pixels = max(
            self.min_box_height_pixels,
            float(retry_min_box_height_pixels),
        )
        self.retry_min_box_area_pixels = max(
            self.min_box_area_pixels,
            float(retry_min_box_area_pixels),
        )
        self.model = YOLO(self.model_path)

    def _observations_from_result(
        self,
        result: Any,
        *,
        csv_frame: int,
        offset_x: int = 0,
        offset_y: int = 0,
        full_width: int | None = None,
        full_height: int | None = None,
        detection_pass: str = "full_frame",
    ) -> list[dict]:
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        orig_shape = getattr(result, "orig_shape", None)
        if orig_shape and len(orig_shape) >= 2:
            result_height = int(orig_shape[0])
            result_width = int(orig_shape[1])
        else:
            result_height = 1
            result_width = 1

        image_width = int(full_width or result_width)
        image_height = int(full_height or result_height)
        image_area = max(float(image_width * image_height), 1.0)
        names = getattr(result, "names", None) or getattr(self.model, "names", {}) or {}
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confidences = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy().astype(int)

        observations: list[dict] = []
        for bbox, confidence, class_id in zip(xyxy, confidences, classes):
            crop_x1, crop_y1, crop_x2, crop_y2 = [float(value) for value in bbox]
            x1 = crop_x1 + float(offset_x)
            y1 = crop_y1 + float(offset_y)
            x2 = crop_x2 + float(offset_x)
            y2 = crop_y2 + float(offset_y)

            box_width = max(0.0, x2 - x1)
            box_height = max(0.0, y2 - y1)
            box_area_pixels = box_width * box_height
            box_area_ratio = box_area_pixels / image_area

            # Low confidence tiled and proposal retries magnify arbitrary image
            # texture. A state prediction from a one by three pixel region is
            # not physically resolvable and must never become a traffic light
            # candidate, irrespective of lane alignment.
            is_retry_pass = str(detection_pass) != "full_frame"
            minimum_width = (
                self.retry_min_box_width_pixels
                if is_retry_pass
                else self.min_box_width_pixels
            )
            minimum_height = (
                self.retry_min_box_height_pixels
                if is_retry_pass
                else self.min_box_height_pixels
            )
            minimum_area = (
                self.retry_min_box_area_pixels
                if is_retry_pass
                else self.min_box_area_pixels
            )
            if (
                box_width < minimum_width
                or box_height < minimum_height
                or box_area_pixels < minimum_area
                or box_area_ratio < self.min_box_area_ratio
            ):
                continue

            centre_pixel_x = (x1 + x2) / 2.0
            centre_pixel_y = (y1 + y2) / 2.0
            centre_x = centre_pixel_x / max(float(image_width), 1.0)
            centre_y = centre_pixel_y / max(float(image_height), 1.0)

            if centre_pixel_y > self.upper_y_ratio * float(image_height):
                continue

            raw_class = str(names.get(int(class_id), int(class_id)))
            state = simplify_state(raw_class)
            size_weight = min(1.35, max(0.75, 1.0 + box_area_ratio * 80.0))
            score = float(confidence) * size_weight

            observations.append(
                {
                    "frame": int(csv_frame),
                    "raw_class": raw_class,
                    "state": state,
                    "signal_type": classify_signal_type(raw_class),
                    "confidence": float(confidence),
                    "score": float(score),
                    "bbox": {
                        "x1": round(x1, 2),
                        "y1": round(y1, 2),
                        "x2": round(x2, 2),
                        "y2": round(y2, 2),
                    },
                    "centre_x": round(float(centre_x), 4),
                    "centre_y": round(float(centre_y), 4),
                    "box_width_pixels": round(float(box_width), 3),
                    "box_height_pixels": round(float(box_height), 3),
                    "box_area_pixels": round(float(box_area_pixels), 3),
                    "box_area_ratio": round(float(box_area_ratio), 8),
                    "detection_pass": str(detection_pass),
                }
            )

        return observations

    def detect_frame(
        self,
        frame: Any,
        *,
        csv_frame: int,
        confidence_override: float | None = None,
    ) -> list[dict]:
        if frame is None:
            return []
        confidence = (
            self.confidence
            if confidence_override is None
            else float(confidence_override)
        )
        results = self.model.predict(
            frame,
            conf=confidence,
            imgsz=self.imgsz,
            verbose=False,
        )
        if not results:
            return []
        height, width = frame.shape[:2]
        return self._observations_from_result(
            results[0],
            csv_frame=int(csv_frame),
            full_width=int(width),
            full_height=int(height),
        )

    def detect_frames(
        self,
        frames: list[tuple[int, Any]],
        *,
        confidence_override: float | None = None,
        roi_x_range: tuple[float, float] | None = None,
        imgsz_override: int | None = None,
        batch_size_override: int | None = None,
        detection_pass_override: str | None = None,
    ) -> list[dict]:
        """Detect lights in full frames or an arbitrary horizontal image tile.

        Tiled retries improve small signal recall across the complete frame. All
        returned boxes are mapped back to original full frame coordinates.
        """
        valid_frames = [
            (int(csv_frame), frame)
            for csv_frame, frame in frames
            if frame is not None
        ]
        if not valid_frames:
            return []

        confidence = (
            self.confidence
            if confidence_override is None
            else float(confidence_override)
        )
        images: list[Any] = []
        metadata: list[tuple[int, int, int, int, int, str]] = []

        for csv_frame, frame in valid_frames:
            height, width = frame.shape[:2]
            if roi_x_range is None:
                images.append(frame)
                metadata.append(
                    (csv_frame, 0, 0, int(width), int(height), "full_frame")
                )
                continue

            minimum_x = max(0.0, min(1.0, float(roi_x_range[0])))
            maximum_x = max(0.0, min(1.0, float(roi_x_range[1])))
            if maximum_x <= minimum_x:
                continue
            pixel_x1 = max(0, min(width - 1, int(round(minimum_x * width))))
            pixel_x2 = max(pixel_x1 + 1, min(width, int(round(maximum_x * width))))
            crop = frame[:, pixel_x1:pixel_x2]
            if crop is None or crop.size == 0:
                continue
            images.append(crop)
            metadata.append(
                (
                    csv_frame,
                    pixel_x1,
                    0,
                    int(width),
                    int(height),
                    str(detection_pass_override or "full_width_tile_retry"),
                )
            )

        if not images:
            return []

        inference_size = (
            self.imgsz if imgsz_override is None else int(imgsz_override)
        )
        requested_batch_size = (
            self.batch_size
            if batch_size_override is None
            else max(1, int(batch_size_override))
        )
        observations: list[dict] = []
        for start_index in range(0, len(images), requested_batch_size):
            batch_images = images[start_index:start_index + requested_batch_size]
            batch_metadata = metadata[
                start_index:start_index + requested_batch_size
            ]
            results = self.model.predict(
                batch_images,
                conf=confidence,
                imgsz=inference_size,
                verbose=False,
            )
            for result, meta in zip(results, batch_metadata):
                csv_frame, offset_x, offset_y, width, height, detection_pass = meta
                observations.extend(
                    self._observations_from_result(
                        result,
                        csv_frame=csv_frame,
                        offset_x=offset_x,
                        offset_y=offset_y,
                        full_width=width,
                        full_height=height,
                        detection_pass=detection_pass,
                    )
                )
            del results
        return observations


    def detect_proposal_frames(
        self,
        frames: list[tuple[int, Any]],
        proposals_by_frame: dict[int, list[dict[str, Any]]],
        *,
        confidence_override: float | None = None,
        imgsz_override: int | None = None,
        batch_size_override: int | None = None,
    ) -> list[dict]:
        """Classify traffic light state inside generic detector proposals.

        The project detector CSV already contains stable COCO traffic light
        tracks. These boxes are used only as spatial proposals. The KASTEL
        model still determines the state and pictogram, but it no longer scans
        arbitrary text, road markings or cyclist regions during this retry.
        """
        if not frames or not proposals_by_frame:
            return []

        confidence = (
            self.confidence
            if confidence_override is None
            else float(confidence_override)
        )
        inference_size = (
            self.imgsz if imgsz_override is None else int(imgsz_override)
        )
        batch_size = (
            self.batch_size
            if batch_size_override is None
            else max(1, int(batch_size_override))
        )

        images: list[Any] = []
        metadata: list[tuple[int, int, int, int, int, dict[str, Any]]] = []
        for csv_frame, frame in frames:
            if frame is None:
                continue
            frame_number = int(csv_frame)
            frame_proposals = list(proposals_by_frame.get(frame_number) or [])
            if not frame_proposals:
                continue
            height, width = frame.shape[:2]
            for proposal in frame_proposals:
                bbox_norm = proposal.get("bbox_norm")
                if not isinstance(bbox_norm, dict):
                    continue
                try:
                    x1 = float(bbox_norm["x1"]) * float(width)
                    y1 = float(bbox_norm["y1"]) * float(height)
                    x2 = float(bbox_norm["x2"]) * float(width)
                    y2 = float(bbox_norm["y2"]) * float(height)
                except (KeyError, TypeError, ValueError):
                    continue
                x1 = max(0.0, min(float(width - 1), x1))
                y1 = max(0.0, min(float(height - 1), y1))
                x2 = max(x1 + 1.0, min(float(width), x2))
                y2 = max(y1 + 1.0, min(float(height), y2))
                proposal_width = x2 - x1
                proposal_height = y2 - y1
                if proposal_width <= 0.0 or proposal_height <= 0.0:
                    continue

                # Include housing context while making small distant heads large
                # enough for state classification.
                crop_width = max(56.0, proposal_width * 3.0)
                crop_height = max(84.0, proposal_height * 1.8)
                centre_x = (x1 + x2) / 2.0
                centre_y = (y1 + y2) / 2.0
                crop_x1 = max(0, int(round(centre_x - crop_width / 2.0)))
                crop_x2 = min(width, int(round(centre_x + crop_width / 2.0)))
                crop_y1 = max(0, int(round(centre_y - crop_height / 2.0)))
                crop_y2 = min(height, int(round(centre_y + crop_height / 2.0)))
                if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
                    continue
                crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
                if crop is None or crop.size == 0:
                    continue
                images.append(crop)
                metadata.append(
                    (
                        frame_number,
                        crop_x1,
                        crop_y1,
                        int(width),
                        int(height),
                        {
                            **dict(proposal),
                            "bbox_pixels": {
                                "x1": float(x1),
                                "y1": float(y1),
                                "x2": float(x2),
                                "y2": float(y2),
                            },
                        },
                    )
                )

        observations: list[dict] = []
        for start_index in range(0, len(images), batch_size):
            batch_images = images[start_index:start_index + batch_size]
            batch_metadata = metadata[start_index:start_index + batch_size]
            results = self.model.predict(
                batch_images,
                conf=confidence,
                imgsz=inference_size,
                verbose=False,
            )
            for result, meta in zip(results, batch_metadata):
                csv_frame, offset_x, offset_y, width, height, proposal = meta
                proposal_box = dict(proposal.get("bbox_pixels") or {})
                proposal_width = max(
                    1.0,
                    float(proposal_box.get("x2", 0.0))
                    - float(proposal_box.get("x1", 0.0)),
                )
                proposal_height = max(
                    1.0,
                    float(proposal_box.get("y2", 0.0))
                    - float(proposal_box.get("y1", 0.0)),
                )
                proposal_centre_x = (
                    float(proposal_box.get("x1", 0.0))
                    + float(proposal_box.get("x2", 0.0))
                ) / 2.0
                proposal_centre_y = (
                    float(proposal_box.get("y1", 0.0))
                    + float(proposal_box.get("y2", 0.0))
                ) / 2.0
                retry_observations = self._observations_from_result(
                    result,
                    csv_frame=csv_frame,
                    offset_x=offset_x,
                    offset_y=offset_y,
                    full_width=width,
                    full_height=height,
                    detection_pass="generic_detector_proposal_retry",
                )
                for observation in retry_observations:
                    bbox = dict(observation.get("bbox") or {})
                    try:
                        observation_centre_x = (
                            float(bbox["x1"]) + float(bbox["x2"])
                        ) / 2.0
                        observation_centre_y = (
                            float(bbox["y1"]) + float(bbox["y2"])
                        ) / 2.0
                    except (KeyError, TypeError, ValueError):
                        continue
                    allowed_x = max(8.0, 0.90 * proposal_width)
                    allowed_y = max(10.0, 0.55 * proposal_height)
                    if (
                        abs(observation_centre_x - proposal_centre_x) > allowed_x
                        or abs(observation_centre_y - proposal_centre_y) > allowed_y
                    ):
                        continue
                    observation["proposal_track_id"] = proposal.get("track_id")
                    observation["proposal_confidence"] = float(
                        proposal.get("confidence", 0.0) or 0.0
                    )
                    observation["proposal_bbox"] = proposal_box
                    observations.append(observation)
            del results
        return observations

    def summarise_frames(
        self,
        frames: list[tuple[int, Any]],
        *,
        target_frame: int | None = None,
        ego_manoeuvre: str = "unknown",
        ego_manoeuvre_confidence: float = 0.0,
        crossing_active: bool = False,
        country: str = "",
        region: str = "",
        iso3: str = "",
        signal_placement_regime: str = "auto",
    ) -> dict:
        observations = self.detect_frames(frames)
        return select_relevant_traffic_light(
            observations,
            ego_manoeuvre=ego_manoeuvre,
            ego_manoeuvre_confidence=float(ego_manoeuvre_confidence),
            target_frame=target_frame,
            min_relevance_score=self.min_relevance_score,
            min_margin=self.min_relevance_margin,
            min_state_confidence=self.min_state_confidence,
            selection_mode="car_approach",
            crossing_active=crossing_active,
            country=country,
            region=region,
            iso3=iso3,
            signal_placement_regime=signal_placement_regime,
        )
