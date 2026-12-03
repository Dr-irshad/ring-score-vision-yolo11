"""End-to-end demo: pose extraction, slot tracking, kinematic features, classification.

Example:
    python demo.py --source clip.mp4 --weights yolo11s-pose.pt --conf 0.25 --save-vis
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from src.classifier import SequenceClassifier
from src.kinematics import LSTM_WINDOW, STGCN_WINDOW, LimbSpeedGate, TemporalWindow
from src.pose_detector import COCO_KEYPOINT_NAMES, PoseDetector, PoseInstance
from src.slot_tracker import LOCK_MAX_DRIFT, SubjectObservation, SlotTracker

COCO_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)

SLOT_COLORS = (
    (255, 180, 40),
    (40, 180, 255),
)
IMAGE_SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the four-stage spatiotemporal pose action pipeline on a video, image, or camera."
    )
    parser.add_argument("--source", required=True, help="Video path, image path, or camera index such as 0.")
    parser.add_argument(
        "--weights",
        default="yolo11s-pose.pt",
        help="Public Ultralytics pose weights (default: yolo11s-pose.pt).",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Pose detection confidence.")
    parser.add_argument("--save-vis", action="store_true", help="Write an annotated preview under outputs/.")
    parser.add_argument("--classifier", choices=("stgcn", "lstm"), default="stgcn")
    parser.add_argument(
        "--classifier-weights",
        default=None,
        help="Optional trained classifier checkpoint. Omit to run a randomly initialized network.",
    )
    parser.add_argument("--device", default=None, help="Inference device, for example cpu or 0.")
    parser.add_argument("--imgsz", type=int, default=640, help="Pose model input size.")
    parser.add_argument(
        "--max-drift",
        type=float,
        default=LOCK_MAX_DRIFT,
        help="Normalized center-drift gate for slot identity (default: 0.28).",
    )
    parser.add_argument(
        "--min-speed",
        type=float,
        default=1.4,
        help="Minimum wrist/elbow speed in m/s before a full window is classified.",
    )
    parser.add_argument("--window", type=int, default=None, help="Temporal window length in frames.")
    parser.add_argument("--cooldown", type=int, default=15, help="Frames to wait before the same slot can emit again.")
    parser.add_argument("--output", default=None, help="Visualization path. Defaults to outputs/demo_vis.mp4 or .jpg.")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after this many frames. 0 means the whole source.")
    return parser.parse_args(argv)


def open_source(source: str) -> tuple[cv2.VideoCapture | None, np.ndarray | None, float]:
    if source.isdigit():
        capture = cv2.VideoCapture(int(source))
        if not capture.isOpened():
            raise SystemExit(f"Could not open camera index {source}.")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        return capture, None, fps if fps > 1.0 else 30.0

    path = Path(source)
    if not path.is_file():
        raise SystemExit(f"Source not found: {source}")
    if path.suffix.lower() in IMAGE_SUFFIXES:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise SystemExit(f"Could not read image: {source}")
        return None, image, 0.0

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {source}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    return capture, None, fps if fps > 1.0 else 30.0


def torch_device_name(spec: str | None) -> str | None:
    if spec is None:
        return None
    text = str(spec).strip()
    if not text or text == "cpu" or text.startswith("cuda"):
        return text or None
    return f"cuda:{text}"


def draw_pose(frame: np.ndarray, pose: PoseInstance, slot: int, label: str | None) -> None:
    color = SLOT_COLORS[slot % len(SLOT_COLORS)]
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in pose.bbox_xyxy)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    points: dict[int, tuple[int, int]] = {}
    for joint in range(len(COCO_KEYPOINT_NAMES)):
        if float(pose.scores[joint]) < 0.15:
            continue
        px = int(np.clip(pose.xy[joint, 0], 0, width - 1))
        py = int(np.clip(pose.xy[joint, 1], 0, height - 1))
        points[joint] = (px, py)
    for start, end in COCO_EDGES:
        if start in points and end in points:
            cv2.line(frame, points[start], points[end], color, 2, cv2.LINE_AA)
    for point in points.values():
        cv2.circle(frame, point, 3, (255, 255, 255), -1, cv2.LINE_AA)
    caption = f"slot {slot}"
    if label:
        caption = f"{caption}: {label}"
    cv2.putText(frame, caption, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def default_output(source: str, image_mode: bool) -> Path:
    outputs = Path("outputs")
    outputs.mkdir(parents=True, exist_ok=True)
    if image_mode:
        return outputs / "demo_vis.jpg"
    if source.isdigit():
        return outputs / "demo_vis.mp4"
    return outputs / "demo_vis.mp4"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    window_length = args.window or (STGCN_WINDOW if args.classifier == "stgcn" else LSTM_WINDOW)
    capture, still, fps = open_source(args.source)
    image_mode = still is not None

    detector = PoseDetector(
        weights=args.weights,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
    )
    tracker = SlotTracker(max_drift=args.max_drift)
    classifier = SequenceClassifier(
        args.classifier,
        args.classifier_weights,
        device=torch_device_name(args.device),
    )
    window_channels = int(classifier.in_channels) if args.classifier == "stgcn" else 7
    gates = [LimbSpeedGate(args.min_speed) for _ in range(tracker.max_slots)]
    windows = [
        TemporalWindow(window_length, kind=args.classifier, channels=window_channels)
        for _ in range(tracker.max_slots)
    ]
    cooldown = [0 for _ in range(tracker.max_slots)]
    empty_streak = [0 for _ in range(tracker.max_slots)]
    last_label: list[str | None] = [None for _ in range(tracker.max_slots)]

    print(
        json.dumps(
            {
                "pose_weights": args.weights,
                "classifier": args.classifier,
                "classifier_weights": args.classifier_weights or "random-init",
                "window": window_length,
                "max_drift": args.max_drift,
                "min_speed_mps": args.min_speed,
            }
        ),
        flush=True,
    )
    if classifier.initialized_randomly:
        print(
            "Classifier is randomly initialized. Pass --classifier-weights to load a trained checkpoint.",
            file=sys.stderr,
            flush=True,
        )

    writer: cv2.VideoWriter | None = None
    output_path: Path | None = None
    frame_index = 0

    while True:
        if image_mode:
            if frame_index > 0:
                break
            frame = still
            assert frame is not None
        else:
            assert capture is not None
            ok, frame = capture.read()
            if not ok:
                break
        if args.max_frames and frame_index >= args.max_frames:
            break

        timestamp_ms = int(round(frame_index * 1000.0 / fps)) if fps else frame_index
        poses = detector.detect(frame)
        observations = [
            SubjectObservation(pose.cx_norm, pose.cy_norm, pose.association_score) for pose in poses
        ]
        assignment = tracker.update(observations)
        visible = frame.copy() if args.save_vis else None

        for slot, detection_index in enumerate(assignment):
            if cooldown[slot] > 0:
                cooldown[slot] -= 1
            if detection_index is None:
                gates[slot].reset()
                empty_streak[slot] += 1
                if empty_streak[slot] >= 8:
                    windows[slot].reset()
                continue
            empty_streak[slot] = 0
            pose = poses[detection_index]
            speed = gates[slot].update(pose.xy, pose.scores, timestamp_ms, frame.shape[1], frame.shape[0])
            features = windows[slot].push(pose.xy, pose.scores)
            if features is not None and gates[slot].allows(speed) and cooldown[slot] == 0:
                label, confidence = classifier.predict(features)
                last_label[slot] = label
                cooldown[slot] = max(int(args.cooldown), 0)
                print(
                    json.dumps(
                        {
                            "frame": frame_index,
                            "time_ms": timestamp_ms,
                            "slot": slot,
                            "label": label,
                            "confidence": round(confidence, 4),
                            "speed_mps": round(speed, 3),
                        }
                    ),
                    flush=True,
                )
            if visible is not None:
                draw_pose(visible, pose, slot, last_label[slot])

        if visible is not None:
            if output_path is None:
                output_path = Path(args.output) if args.output else default_output(args.source, image_mode)
                output_path.parent.mkdir(parents=True, exist_ok=True)
            if image_mode:
                cv2.imwrite(str(output_path), visible)
            else:
                if writer is None:
                    height, width = visible.shape[:2]
                    writer = cv2.VideoWriter(
                        str(output_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps if fps > 1.0 else 30.0,
                        (width, height),
                    )
                writer.write(visible)

        frame_index += 1

    if capture is not None:
        capture.release()
    if writer is not None:
        writer.release()
    if output_path is not None:
        print(json.dumps({"visualization": output_path.as_posix(), "frames": frame_index}), flush=True)
    else:
        print(json.dumps({"frames": frame_index}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
