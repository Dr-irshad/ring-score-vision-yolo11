"""Stage 1 — YOLO11-Pose inference with letterbox removal and COCO-17 keypoints."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

COCO_KEYPOINT_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

NUM_KEYPOINTS = 17

# Public Ultralytics pose checkpoint. The library downloads it on first use.
DEFAULT_POSE_WEIGHTS = "yolo11s-pose.pt"


@dataclass
class PoseInstance:
    """One person in the native source frame."""

    xy: np.ndarray
    scores: np.ndarray
    bbox_xyxy: np.ndarray
    confidence: float
    cx_norm: float
    cy_norm: float

    @property
    def association_score(self) -> float:
        """Prefer large, confident bodies when several people share the frame."""
        x1, y1, x2, y2 = (float(v) for v in self.bbox_xyxy)
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        return area * (0.25 + float(np.mean(self.scores)))


def letterbox_gain_pad(orig_h: int, orig_w: int, imgsz: int) -> tuple[float, tuple[float, float]]:
    """Square letterbox gain and (pad_x, pad_y) used by Ultralytics preprocessing."""
    height = max(int(orig_h), 1)
    width = max(int(orig_w), 1)
    gain = min(imgsz / height, imgsz / width)
    pad_x = (imgsz - width * gain) / 2.0
    pad_y = (imgsz - height * gain) / 2.0
    return gain, (pad_x, pad_y)


def strip_letterbox(xy: np.ndarray, orig_h: int, orig_w: int, imgsz: int) -> np.ndarray:
    """Map coordinates on the padded square canvas back to native source pixels."""
    gain, (pad_x, pad_y) = letterbox_gain_pad(orig_h, orig_w, imgsz)
    out = np.asarray(xy, dtype=np.float32).copy()
    if gain <= 0.0:
        return out
    out[:, 0] = (out[:, 0] - pad_x) / gain
    out[:, 1] = (out[:, 1] - pad_y) / gain
    out[:, 0] = np.clip(out[:, 0], 0.0, float(max(orig_w, 0)))
    out[:, 1] = np.clip(out[:, 1], 0.0, float(max(orig_h, 0)))
    return out


def _coords_in_native_frame(xy: np.ndarray, orig_w: int, orig_h: int) -> bool:
    if xy.size == 0:
        return True
    return (
        float(xy[:, 0].max()) <= orig_w + 1.5
        and float(xy[:, 1].max()) <= orig_h + 1.5
        and float(xy[:, 0].min()) >= -1.5
        and float(xy[:, 1].min()) >= -1.5
    )


def _looks_like_letterbox(xy: np.ndarray, orig_h: int, orig_w: int, imgsz: int) -> bool:
    """True when keypoints still sit on the padded inference canvas rather than the source frame."""
    if xy.size == 0:
        return False
    max_x = float(xy[:, 0].max())
    max_y = float(xy[:, 1].max())
    inside_canvas = max_x <= imgsz + 1.5 and max_y <= imgsz + 1.5
    native_larger = orig_w > imgsz + 1 or orig_h > imgsz + 1
    return inside_canvas and native_larger


def keypoints_to_native(xy: np.ndarray, orig_h: int, orig_w: int, imgsz: int) -> np.ndarray:
    """Return COCO keypoints in native pixels, stripping letterbox padding when it is still present."""
    coords = np.asarray(xy, dtype=np.float32)
    if _looks_like_letterbox(coords, orig_h, orig_w, imgsz):
        unpadded = strip_letterbox(coords, orig_h, orig_w, imgsz)
        if _coords_in_native_frame(unpadded, orig_w, orig_h):
            return unpadded
    if _coords_in_native_frame(coords, orig_w, orig_h):
        return coords
    unpadded = strip_letterbox(coords, orig_h, orig_w, imgsz)
    if _coords_in_native_frame(unpadded, orig_w, orig_h):
        return unpadded
    return coords


def xy_from_normalized(xyn: np.ndarray, orig_w: int, orig_h: int) -> np.ndarray:
    """Ultralytics normalized keypoints (0–1 on the source frame) to native pixels."""
    out = np.asarray(xyn, dtype=np.float32).copy()
    out[:, 0] = np.clip(out[:, 0] * float(orig_w), 0.0, float(max(orig_w, 0)))
    out[:, 1] = np.clip(out[:, 1] * float(orig_h), 0.0, float(max(orig_h, 0)))
    return out


class PoseDetector:
    """Thin wrapper around Ultralytics YOLO11-Pose.

    ``weights`` accepts a public checkpoint name such as ``yolo11s-pose.pt``
    or a relative path supplied on the command line. No local machine path is assumed.
    """

    def __init__(
        self,
        weights: str = DEFAULT_POSE_WEIGHTS,
        conf: float = 0.25,
        iou: float = 0.50,
        imgsz: int = 640,
        device: str | None = None,
        max_det: int = 10,
    ) -> None:
        if not weights or not str(weights).strip():
            raise ValueError("Pose weights must be a public checkpoint name or a path.")
        self.weights = str(weights)
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.device = device
        self.max_det = int(max_det)
        self._model = None

    def _resolve_device(self) -> str:
        if self.device:
            return str(self.device)
        import torch

        return "0" if torch.cuda.is_available() else "cpu"

    def _load(self):
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.weights)
        return self._model

    def detect(self, frame_bgr: np.ndarray) -> list[PoseInstance]:
        """Run pose inference and return COCO-17 instances in native pixels."""
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return []

        model = self._load()
        results = model.predict(
            frame_bgr,
            conf=self.conf,
            iou=self.iou,
            max_det=self.max_det,
            imgsz=self.imgsz,
            verbose=False,
            device=self._resolve_device(),
        )
        if not results:
            return []
        return self._parse_result(results[0])

    def _parse_result(self, result) -> list[PoseInstance]:
        import torch

        keypoints = result.keypoints
        boxes = result.boxes
        if keypoints is None or boxes is None or len(keypoints.data) == 0:
            return []

        orig_h, orig_w = result.orig_shape[:2]
        box_xyxy = boxes.xyxy.detach().cpu().numpy()
        box_conf = boxes.conf.detach().cpu().numpy()
        instances: list[PoseInstance] = []
        count = min(len(keypoints.data), len(box_xyxy))

        for index in range(count):
            raw_xy = keypoints.data[index, :, :2].detach().cpu().numpy().astype(np.float32)
            scores = keypoints.data[index, :, 2].detach().cpu().numpy().astype(np.float32)
            normalized = keypoints.xyn[index]
            if isinstance(normalized, torch.Tensor):
                normalized = normalized.detach().cpu().numpy()
            normalized = np.asarray(normalized, dtype=np.float32)

            if raw_xy.shape[0] != NUM_KEYPOINTS or scores.shape[0] != NUM_KEYPOINTS:
                continue

            # Normalized keypoints are already on the source frame. Raw xy is
            # remapped only when it is still expressed on the letterbox canvas.
            if _looks_like_letterbox(raw_xy, orig_h, orig_w, self.imgsz):
                xy = keypoints_to_native(raw_xy, orig_h, orig_w, self.imgsz)
            else:
                xy = xy_from_normalized(normalized, orig_w, orig_h)
                if not _coords_in_native_frame(xy, orig_w, orig_h):
                    xy = keypoints_to_native(raw_xy, orig_h, orig_w, self.imgsz)

            box = box_xyxy[index].astype(np.float32)
            x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
            frame_w = max(int(orig_w), 1)
            frame_h = max(int(orig_h), 1)
            confidence = float(box_conf[index]) if index < len(box_conf) else float(np.mean(scores))
            instances.append(
                PoseInstance(
                    xy=xy.astype(np.float32),
                    scores=scores.astype(np.float32),
                    bbox_xyxy=box,
                    confidence=confidence,
                    cx_norm=((x1 + x2) * 0.5) / frame_w,
                    cy_norm=((y1 + y2) * 0.5) / frame_h,
                )
            )
        return instances
