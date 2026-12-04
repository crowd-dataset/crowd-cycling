"""
Example frames of leader-follower pairs for the manuscript, with heads and number plates blurred (Shadab,
2026-12-04).

    python example_frames.py OUT.png "LABEL|CLIP|T1,T2,T3|X0,Y0,X1,Y1" ["LABEL|CLIP|..." ...]

Each argument is one row of the figure: a label, a clip (annotated clip with the leader and follower boxed), the
clip times in seconds of the frames to show, and the crop as image shares (x0, y0, x1, y1). On every frame YOLO
(yolo11x.pt, next to this script or in the working folder) finds people and vehicles; the top HEAD_SHARE of each
person box and the lower PLATE_SHARE of each vehicle box are blurred before cropping. Check the result by eye:
small or partly hidden faces and plates can be missed.
"""

from __future__ import annotations

import sys

import cv2
import numpy as np

MODEL = "yolo11x.pt"
PERSON, VEHICLES = 0, (2, 3, 5, 7)
HEAD_SHARE = 0.32
PLATE_SHARE = 0.4
MIN_CONFIDENCE = 0.15
FRAME_HEIGHT = 300  # pixels of each cropped frame in the figure


def blur_region(image: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
    h, w = image.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    region = image[y0:y1, x0:x1]
    k = max(3, (min(x1 - x0, y1 - y0) // 2) | 1)
    image[y0:y1, x0:x1] = cv2.GaussianBlur(region, (k, k), 0)


def anonymise(image: np.ndarray, model) -> np.ndarray:
    out = image.copy()
    result = model(image, verbose=False, conf=MIN_CONFIDENCE)[0]
    for box, cls in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy()):
        x0, y0, x1, y1 = (int(v) for v in box)
        if int(cls) == PERSON:
            blur_region(out, x0, y0, x1, y0 + int(HEAD_SHARE * (y1 - y0)) + 1)
        elif int(cls) in VEHICLES:
            blur_region(out, x0, y1 - int(PLATE_SHARE * (y1 - y0)), x1, y1)
    return out


def frame_at(path: str, seconds: float) -> np.ndarray:
    capture = cv2.VideoCapture(path)
    capture.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise ValueError(f"no frame at {seconds} s in {path}")
    return frame


def main() -> None:
    from ultralytics import YOLO

    out_path, rows = sys.argv[1], sys.argv[2:]
    model = YOLO(MODEL)
    figure_rows = []
    for row in rows:
        label, clip, times, crop = row.split("|")
        x0, y0, x1, y1 = (float(v) for v in crop.split(","))
        tiles = []
        for t in (float(v) for v in times.split(",")):
            frame = anonymise(frame_at(clip, t), model)
            h, w = frame.shape[:2]
            tile = frame[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
            scale = FRAME_HEIGHT / tile.shape[0]
            tile = cv2.resize(tile, (int(tile.shape[1] * scale), FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tile, (0, 0), (tile.shape[1] - 1, tile.shape[0] - 1), (255, 255, 255), 2)
            tiles.append(tile)
        strip = np.hstack(tiles)
        header = np.full((34, strip.shape[1], 3), 255, np.uint8)
        cv2.putText(header, label, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2, cv2.LINE_AA)
        figure_rows.append(np.vstack([header, strip]))
    width = max(r.shape[1] for r in figure_rows)
    figure_rows = [np.hstack([r, np.full((r.shape[0], width - r.shape[1], 3), 255, np.uint8)]) for r in figure_rows]
    cv2.imwrite(out_path, np.vstack(figure_rows))
    print(out_path)


if __name__ == "__main__":
    main()
