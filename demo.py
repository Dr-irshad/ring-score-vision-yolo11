"""End-to-end demo: pose extraction, slot tracking, kinematic features, classification.

Example:
    python demo.py --sanity-check --seed 0
    python demo.py --benchmark --seed 0
    python demo.py --source clip.mp4 --weights yolo11s-pose.pt --conf 0.25 --save-vis
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.classifier import LSTMClassifier, SequenceClassifier, SkeletonGraph, STGCNClassifier7
from src.kinematics import (
    LSTM_WINDOW,
    STGCN_WINDOW,
    LimbSpeedGate,
    TemporalWindow,
    normalize_keypoints_for_lstm,
    sequence_to_stgcn_tensor,
)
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
BENCHMARK_WARMUP = 10
BENCHMARK_TIMED_FRAMES = 50


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the four-stage spatiotemporal pose action pipeline on a video, image, or camera."
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Video path, image path, or camera index such as 0. Required unless --sanity-check or --benchmark is set.",
    )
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
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for random, NumPy, and PyTorch before the network is built (default: 0).",
    )
    parser.add_argument(
        "--sanity-check",
        action="store_true",
        help="Run a synthetic tensor through tracking, kinematics, and both classifiers. No video and no pose weights.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Warm up the pipeline and print stage latency in ms/frame plus end-to-end FPS.",
    )
    return parser.parse_args(argv)


def set_seed(seed: int) -> None:
    """Seed random, NumPy, and PyTorch. GPU NMS inside Ultralytics is not bit-exact."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synthetic_pose(frame_index: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic COCO-17 pose in native pixels.

    The origin is the top-left corner and y increases downward. A small
    horizontal shift per frame keeps the sequence from being a single still.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        ``xy`` of shape ``(17, 2)`` and ``scores`` of shape ``(17,)``.
    """
    xy = np.array(
        [
            [240.0, 80.0],
            [230.0, 70.0],
            [250.0, 70.0],
            [215.0, 80.0],
            [265.0, 80.0],
            [200.0, 140.0],
            [280.0, 140.0],
            [170.0, 200.0],
            [310.0, 200.0],
            [150.0, 250.0],
            [330.0, 250.0],
            [210.0, 280.0],
            [270.0, 280.0],
            [205.0, 360.0],
            [275.0, 360.0],
            [200.0, 440.0],
            [280.0, 440.0],
        ],
        dtype=np.float32,
    )
    xy[:, 0] += float(frame_index) * 0.25
    scores = np.full((17,), 0.95, dtype=np.float32)
    return xy, scores


def sanity_check(seed: int) -> int:
    """Forward a synthetic pose through tracking, kinematics, ST-GCN, and LSTM.

    Ultralytics is not imported. Both networks run on CPU from the seeded
    random initialization.
    """
    set_seed(seed)
    raw_frames: list[np.ndarray] = []
    lstm_rows: list[np.ndarray] = []
    for frame_index in range(STGCN_WINDOW):
        xy, scores = synthetic_pose(frame_index)
        packed = np.zeros((17, 3), dtype=np.float32)
        packed[:, :2] = xy
        packed[:, 2] = scores
        raw_frames.append(packed)
        if frame_index < LSTM_WINDOW:
            vector = normalize_keypoints_for_lstm(xy, scores)
            if vector is None:
                raise SystemExit("Synthetic pose failed the LSTM shoulder check.")
            lstm_rows.append(vector)

    sequence = np.stack(raw_frames, axis=0)
    stgcn_np = sequence_to_stgcn_tensor(sequence)
    lstm_np = np.stack(lstm_rows, axis=0)

    tracker = SlotTracker()
    observations = [
        SubjectObservation(0.30, 0.50, 1.0),
        SubjectObservation(0.70, 0.50, 1.0),
    ]
    assignment = tracker.update(observations)
    held = tracker.update([SubjectObservation(0.80, 0.50, 1.0)])

    adjacency = SkeletonGraph().adjacency()
    stgcn_model = STGCNClassifier7(adjacency, num_classes=10).eval()
    lstm_model = LSTMClassifier(input_size=16, hidden_size=128, num_layers=2, num_classes=4).eval()
    with torch.inference_mode():
        stgcn_in = torch.tensor(stgcn_np.tolist(), dtype=torch.float32).unsqueeze(0)
        lstm_in = torch.tensor(lstm_np.tolist(), dtype=torch.float32).unsqueeze(0)
        stgcn_logits = stgcn_model(stgcn_in)
        lstm_logits = lstm_model(lstm_in)

    report = {
        "seed": seed,
        "stgcn_input": list(stgcn_in.shape),
        "stgcn_logits": list(stgcn_logits.shape),
        "lstm_input": list(lstm_in.shape),
        "lstm_logits": list(lstm_logits.shape),
        "slot_assignment": assignment,
        "max_drift": tracker.max_drift,
        "drift_gate_holds_identity": held[0] is None and held[1] == 0,
    }
    expected = {
        "stgcn_input": [1, 7, STGCN_WINDOW, 17],
        "stgcn_logits": [1, 10],
        "lstm_input": [1, LSTM_WINDOW, 16],
        "lstm_logits": [1, 4],
    }
    mismatches = [key for key, shape in expected.items() if report[key] != shape]
    if (
        mismatches
        or len(assignment) != 2
        or assignment[0] is None
        or assignment[1] is None
        or abs(tracker.max_drift - LOCK_MAX_DRIFT) > 1e-8
        or not report["drift_gate_holds_identity"]
    ):
        report["ok"] = False
        report["mismatches"] = mismatches
        print(json.dumps(report), flush=True)
        return 1
    report["ok"] = True
    print(json.dumps(report), flush=True)
    return 0


def _benchmark_frames(source: str | None, count: int) -> tuple[list[np.ndarray], str]:
    """Return ``count`` BGR frames and a short description of the pose input."""
    if not source:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        return [frame.copy() for _ in range(count)], "synthetic-480x640-bgr"

    capture, still, _fps = open_source(source)
    frames: list[np.ndarray] = []
    if still is not None:
        frames = [still]
    else:
        assert capture is not None
        while len(frames) < count:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
        capture.release()
    if not frames:
        raise SystemExit("Benchmark source produced no frames.")
    while len(frames) < count:
        frames.append(frames[-1].copy())
    return frames[:count], source


def _format_benchmark(
    seed: int,
    classifier_name: str,
    pose_input: str,
    timed: int,
    detections: int,
    pose_ms: float,
    track_ms: float,
    kin_ms: float,
    cls_ms: float,
) -> str:
    infer_name = "ST-GCN inference" if classifier_name == "stgcn" else "LSTM inference"
    n = float(timed)
    rows = (
        ("YOLO11-Pose extraction", pose_ms / n),
        ("Slot tracking", track_ms / n),
        ("Kinematic feature computation", kin_ms / n),
        (infer_name, cls_ms / n),
        ("End-to-end", (pose_ms + track_ms + kin_ms + cls_ms) / n),
    )
    e2e = rows[-1][1]
    fps = 1000.0 / e2e if e2e > 0.0 else 0.0
    lines = [
        (
            f"Benchmark (seed={seed}, warmup={BENCHMARK_WARMUP}, timed_frames={timed}, "
            f"classifier={classifier_name}, pose_input={pose_input}, detections={detections}/{timed})"
        ),
        f"{'stage':<36}{'ms/frame':>12}",
    ]
    for name, value in rows:
        lines.append(f"{name:<36}{value:12.3f}")
    lines.append(f"{'End-to-end FPS':<36}{fps:12.2f}")
    return "\n".join(lines)


def run_benchmark(args: argparse.Namespace) -> int:
    """Time pose, tracking, kinematics, and the selected classifier."""
    set_seed(args.seed)
    window_length = args.window or (STGCN_WINDOW if args.classifier == "stgcn" else LSTM_WINDOW)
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
    gate = LimbSpeedGate(args.min_speed)
    window = TemporalWindow(window_length, kind=args.classifier, channels=window_channels)
    filled: np.ndarray | None = None
    for frame_index in range(window_length):
        xy, scores = synthetic_pose(frame_index)
        filled = window.push(xy, scores)
    if filled is None:
        raise SystemExit("Benchmark window did not fill from the synthetic pose.")

    total = BENCHMARK_WARMUP + BENCHMARK_TIMED_FRAMES
    frames, pose_input = _benchmark_frames(args.source, total)
    pose_ms = track_ms = kin_ms = cls_ms = 0.0
    timed = 0
    detections = 0
    synthetic_kinematics = 0
    if classifier.initialized_randomly:
        print(
            "Classifier is randomly initialized. Pass --classifier-weights to load a trained checkpoint.",
            file=sys.stderr,
            flush=True,
        )

    for index, frame in enumerate(frames):
        record = index >= BENCHMARK_WARMUP
        t0 = time.perf_counter()
        poses = detector.detect(frame)
        t1 = time.perf_counter()
        if poses:
            observations = [
                SubjectObservation(pose.cx_norm, pose.cy_norm, pose.association_score) for pose in poses
            ]
        else:
            observations = [
                SubjectObservation(0.30, 0.50, 1.0),
                SubjectObservation(0.70, 0.50, 0.9),
            ]
        assignment = tracker.update(observations)
        t2 = time.perf_counter()

        chosen: PoseInstance | None = None
        if poses:
            for detection_index in assignment:
                if detection_index is not None:
                    chosen = poses[detection_index]
                    break
            if chosen is None:
                chosen = poses[0]
        if chosen is not None:
            xy, scores = chosen.xy, chosen.scores
        else:
            xy, scores = synthetic_pose(index)
            if record:
                synthetic_kinematics += 1
        timestamp_ms = int(round(index * 1000.0 / 30.0))
        gate.update(xy, scores, timestamp_ms, frame.shape[1], frame.shape[0])
        features = window.push(xy, scores)
        if features is None:
            xy, scores = synthetic_pose(index)
            features = window.push(xy, scores)
            if record:
                synthetic_kinematics += 1
        if features is None:
            raise SystemExit("Kinematic window returned no tensor during the benchmark.")
        t3 = time.perf_counter()
        classifier.predict(features)
        t4 = time.perf_counter()

        if record:
            pose_ms += (t1 - t0) * 1000.0
            track_ms += (t2 - t1) * 1000.0
            kin_ms += (t3 - t2) * 1000.0
            cls_ms += (t4 - t3) * 1000.0
            timed += 1
            detections += int(bool(poses))

    print(
        _format_benchmark(
            args.seed,
            args.classifier,
            pose_input,
            timed,
            detections,
            pose_ms,
            track_ms,
            kin_ms,
            cls_ms,
        ),
        flush=True,
    )
    if synthetic_kinematics:
        print(
            (
                "Kinematic and classifier timings used a deterministic COCO-17 skeleton "
                f"on {synthetic_kinematics} timed frames because the pose stage returned no accepted person."
            ),
            file=sys.stderr,
            flush=True,
        )
    return 0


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


def run_video(args: argparse.Namespace) -> int:
    if not args.source:
        raise SystemExit("Provide --source, or pass --sanity-check or --benchmark.")
    set_seed(args.seed)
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
                "seed": args.seed,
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


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.sanity_check:
        status = sanity_check(args.seed)
        if status != 0 or not args.benchmark:
            return status
    if args.benchmark:
        return run_benchmark(args)
    return run_video(args)


if __name__ == "__main__":
    raise SystemExit(main())
