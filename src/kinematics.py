"""Stage 3 — torso-normalized kinematic features and wrist/elbow speed gating.

Image coordinates have their origin at the top-left. x increases to the right
and y increases downward. The 7-channel layout is hip-centered and divided by
torso length (shoulder midpoint to the left hip). The LSTM layout is
shoulder-centered and divided by shoulder width.
"""

from __future__ import annotations

from collections import deque

import numpy as np

# COCO-17 joint indices used by the feature layout.
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_ELBOW = 7
RIGHT_ELBOW = 8
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_ANKLE = 15

ACTION_JOINTS: tuple[int, ...] = (
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_ELBOW,
    RIGHT_ELBOW,
    LEFT_WRIST,
    RIGHT_WRIST,
    LEFT_HIP,
    RIGHT_HIP,
)

STGCN_WINDOW = 30
LSTM_WINDOW = 25
JOINT_CONF_THRESH = 0.5

# Image-normalized displacement is scaled as if the frame spans about two meters.
NORM_TO_METERS = 2.0
ELBOW_SPEED_SCALE = 0.85
LIMB_SPEED_CONF = 0.35

# Reference per-channel moments for the 7-channel layout (x, y, confidence,
# arm extension, trunk twist, leg reach, body lean). Replace them with the
# moments from your own training split when loading a matched checkpoint.
REFERENCE_CHANNEL_MEAN = np.array(
    [-0.0066530188, -0.2126498520, 0.7713946700, 0.0181989446, -0.7589895129, 0.9591602683, -1.5986313820],
    dtype=np.float32,
)
REFERENCE_CHANNEL_STD = np.array(
    [0.1717416644, 0.7593832612, 0.3208812177, 0.0068211001, 2.0283746719, 0.7476654053, 0.2313830405],
    dtype=np.float32,
)


def preprocess_raw_keypoints(xy: np.ndarray, scores: np.ndarray) -> np.ndarray | None:
    """Pack a frame as ``(17, 3)``: pixel x, pixel y, confidence.

    Parameters
    ----------
    xy :
        Native pixels, shape ``(17, 2)``, origin top-left, y downward.
    scores :
        Per-joint confidence, shape ``(17,)``.

    Returns
    -------
    numpy.ndarray or None
        Shape ``(17, 3)``, dtype float32. ``None`` when both shoulders have
        confidence below 0.1.
    """
    if float(scores[LEFT_SHOULDER]) < 0.1 and float(scores[RIGHT_SHOULDER]) < 0.1:
        return None
    packed = np.zeros((17, 3), dtype=np.float32)
    packed[:, 0] = np.asarray(xy[:17, 0], dtype=np.float32)
    packed[:, 1] = np.asarray(xy[:17, 1], dtype=np.float32)
    packed[:, 2] = np.asarray(scores[:17], dtype=np.float32)
    return packed


def normalize_keypoints_for_lstm(xy: np.ndarray, scores: np.ndarray) -> np.ndarray | None:
    """Shoulder-centered, shoulder-width scaling of eight action joints.

    The anchor is the shoulder midpoint. Each kept joint is
    ``(point - anchor) / shoulder_width``. Joints at or below the confidence
    threshold stay zero. The eight joints are shoulders, elbows, wrists, and
    hips, in that order.

    Parameters
    ----------
    xy :
        Native pixels, shape ``(17, 2)``.
    scores :
        Per-joint confidence, shape ``(17,)``.

    Returns
    -------
    numpy.ndarray or None
        Shape ``(16,)``, dtype float32, ordered as ``(x, y)`` per action joint.
        ``None`` when either shoulder is below ``JOINT_CONF_THRESH`` or the
        shoulder width is degenerate.
    """
    if float(scores[LEFT_SHOULDER]) < JOINT_CONF_THRESH or float(scores[RIGHT_SHOULDER]) < JOINT_CONF_THRESH:
        return None
    left = xy[LEFT_SHOULDER, :2].astype(np.float64)
    right = xy[RIGHT_SHOULDER, :2].astype(np.float64)
    shoulder_width = abs(float(left[0] - right[0]))
    if shoulder_width < 1e-4:
        return None
    anchor = (left + right) / 2.0
    vector = np.zeros(len(ACTION_JOINTS) * 2, dtype=np.float32)
    for offset, joint in enumerate(ACTION_JOINTS):
        if float(scores[joint]) <= JOINT_CONF_THRESH:
            continue
        point = xy[joint, :2].astype(np.float64)
        normalized = (point - anchor) / shoulder_width
        vector[offset * 2] = float(normalized[0])
        vector[offset * 2 + 1] = float(normalized[1])
    return vector


def extract_7ch_features(sequence: np.ndarray) -> np.ndarray:
    """Build a (T, 17, 7) window from raw (T, 17, 3) pixel keypoints.

    Channels, per joint:
      0–1  hip-centered coordinates divided by torso length
      2    keypoint confidence
      3    arm extension (wrist-to-shoulder, in shoulder widths)
      4    trunk twist (shoulder-line angle)
      5    leg reach (ankle-to-hip, in torso lengths)
      6    body lean (spine angle)

    Channels 3–6 describe the whole pose and are written onto every joint,
    which is the layout the 7-channel graph network was trained to read.

    Parameters
    ----------
    sequence :
        Raw keypoints, shape ``(T, 17, 3)``, with pixel x, pixel y, and confidence.

    Returns
    -------
    numpy.ndarray
        Shape ``(T, 17, 7)``, dtype float32.
    """
    frames = np.asarray(sequence, dtype=np.float64)
    features = np.zeros((frames.shape[0], 17, 7), dtype=np.float32)

    for index in range(frames.shape[0]):
        pose = frames[index]
        if np.all(pose == 0):
            continue

        hip_center = (pose[LEFT_HIP, :2] + pose[RIGHT_HIP, :2]) / 2.0
        shoulder_center = (pose[LEFT_SHOULDER, :2] + pose[RIGHT_SHOULDER, :2]) / 2.0
        torso_length = float(np.linalg.norm(shoulder_center - pose[LEFT_HIP, :2]))
        if torso_length < 1.0:
            torso_length = 35.0

        features[index, :, 0:2] = ((pose[:, :2] - hip_center) / torso_length).astype(np.float32)
        features[index, :, 2] = pose[:, 2].astype(np.float32)

        shoulder_width = float(np.linalg.norm(pose[RIGHT_SHOULDER, :2] - pose[LEFT_SHOULDER, :2]))
        if shoulder_width < 1.0:
            shoulder_width = 25.0

        arm_extension = float(np.linalg.norm(pose[LEFT_WRIST, :2] - pose[LEFT_SHOULDER, :2]) / shoulder_width)
        shoulder_line = pose[RIGHT_SHOULDER, :2] - pose[LEFT_SHOULDER, :2]
        trunk_twist = float(np.arctan2(shoulder_line[1], shoulder_line[0]))
        leg_reach = float(np.linalg.norm(pose[LEFT_ANKLE, :2] - pose[LEFT_HIP, :2]) / torso_length)
        spine = shoulder_center - hip_center
        body_lean = float(np.arctan2(spine[1], spine[0]))

        features[index, :, 3] = arm_extension
        features[index, :, 4] = trunk_twist
        features[index, :, 5] = leg_reach
        features[index, :, 6] = body_lean

    return features


def sequence_to_stgcn_tensor(
    frames: np.ndarray,
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
) -> np.ndarray:
    """Convert raw pixels to a channel-first ST-GCN tensor.

    Parameters
    ----------
    frames :
        Raw keypoints, shape ``(T, 17, 3)``.
    mean, std :
        Per-channel moments, each shape ``(7,)``. Defaults are
        ``REFERENCE_CHANNEL_MEAN`` and ``REFERENCE_CHANNEL_STD``.

    Returns
    -------
    numpy.ndarray
        Standardized features, shape ``(7, T, 17)``, dtype float32.
    """
    combat = extract_7ch_features(frames)
    channel_mean = REFERENCE_CHANNEL_MEAN if mean is None else np.asarray(mean, dtype=np.float32).reshape(-1)
    channel_std = REFERENCE_CHANNEL_STD if std is None else np.asarray(std, dtype=np.float32).reshape(-1)
    if channel_mean.shape != (7,) or channel_std.shape != (7,):
        raise ValueError("Channel mean and std must each contain 7 values.")
    safe_std = np.where(np.abs(channel_std) < 1e-8, 1.0, channel_std).astype(np.float32)
    combat = (combat - channel_mean.reshape(1, 1, 7)) / safe_std.reshape(1, 1, 7)
    return np.transpose(combat, (2, 0, 1)).astype(np.float32)


def normalize_keypoints_stgcn3(xy: np.ndarray, scores: np.ndarray) -> np.ndarray | None:
    """Hip-centered ``(17, 3)`` frame for a legacy 3-channel ST-GCN checkpoint.

    Coordinates are ``(joint - hip_midpoint) / torso_length``. Here torso length
    is the distance from the shoulder midpoint to the hip midpoint. Confidence
    is copied unchanged.

    Parameters
    ----------
    xy :
        Native pixels, shape ``(17, 2)``.
    scores :
        Per-joint confidence, shape ``(17,)``.

    Returns
    -------
    numpy.ndarray or None
        Shape ``(17, 3)``, dtype float32. ``None`` when either hip or either
        shoulder is below ``JOINT_CONF_THRESH``, or the torso length is degenerate.
    """
    if float(scores[LEFT_HIP]) < JOINT_CONF_THRESH or float(scores[RIGHT_HIP]) < JOINT_CONF_THRESH:
        return None
    if float(scores[LEFT_SHOULDER]) < JOINT_CONF_THRESH or float(scores[RIGHT_SHOULDER]) < JOINT_CONF_THRESH:
        return None
    hip_center = (xy[LEFT_HIP, :2].astype(np.float64) + xy[RIGHT_HIP, :2].astype(np.float64)) / 2.0
    shoulder_center = (xy[LEFT_SHOULDER, :2].astype(np.float64) + xy[RIGHT_SHOULDER, :2].astype(np.float64)) / 2.0
    scale = float(np.linalg.norm(shoulder_center - hip_center))
    if scale < 1e-4:
        return None
    packed = np.zeros((17, 3), dtype=np.float32)
    for joint in range(17):
        packed[joint, 0] = (float(xy[joint, 0]) - float(hip_center[0])) / scale
        packed[joint, 1] = (float(xy[joint, 1]) - float(hip_center[1])) / scale
        packed[joint, 2] = float(scores[joint])
    return packed


class LimbSpeedGate:
    """Peak wrist/elbow speed in approximate meters per second.

    Wrists use the full normalized displacement. Elbows are scaled by 0.85 so
    an occluded glove can still open the gate without outranking a visible wrist.
    Call ``reset`` when the slot is empty so a long gap is not treated as one swing.
    """

    def __init__(self, min_speed_mps: float = 1.4) -> None:
        self.min_speed_mps = float(min_speed_mps)
        self._previous_xy: np.ndarray | None = None
        self._previous_ms: int | None = None

    def reset(self) -> None:
        self._previous_xy = None
        self._previous_ms = None

    def update(
        self,
        xy: np.ndarray,
        scores: np.ndarray,
        timestamp_ms: int,
        frame_w: int,
        frame_h: int,
    ) -> float:
        """Update the gate and return the peak wrist/elbow speed in m/s.

        Parameters
        ----------
        xy :
            Native pixels, shape ``(17, 2)``.
        scores :
            Per-joint confidence, shape ``(17,)``.
        timestamp_ms :
            Frame time in milliseconds. A non-positive interval yields ``0``.
        frame_w, frame_h :
            Frame width and height. Displacement is divided by these sizes,
            then scaled by ``NORM_TO_METERS`` (2.0). Elbows are multiplied by
            ``ELBOW_SPEED_SCALE`` (0.85).

        Returns
        -------
        float
            Peak speed among the visible wrists and elbows, in meters per second.
        """
        previous_xy = self._previous_xy
        previous_ms = self._previous_ms
        self._previous_xy = np.asarray(xy, dtype=np.float32).copy()
        self._previous_ms = int(timestamp_ms)

        if previous_xy is None or previous_ms is None or frame_w <= 0 or frame_h <= 0:
            return 0.0
        dt_sec = (int(timestamp_ms) - int(previous_ms)) / 1000.0
        if dt_sec <= 0.0:
            return 0.0

        best = 0.0
        for joint, scale in (
            (LEFT_WRIST, 1.0),
            (RIGHT_WRIST, 1.0),
            (LEFT_ELBOW, ELBOW_SPEED_SCALE),
            (RIGHT_ELBOW, ELBOW_SPEED_SCALE),
        ):
            if float(scores[joint]) < LIMB_SPEED_CONF or previous_xy.shape[0] <= joint:
                continue
            dx = (float(xy[joint, 0]) - float(previous_xy[joint, 0])) / float(frame_w)
            dy = (float(xy[joint, 1]) - float(previous_xy[joint, 1])) / float(frame_h)
            speed = (float(np.hypot(dx, dy)) * NORM_TO_METERS * scale) / dt_sec
            best = max(best, speed)
        return best

    def allows(self, speed_mps: float) -> bool:
        if self.min_speed_mps <= 0.0:
            return True
        return float(speed_mps) >= self.min_speed_mps


class TemporalWindow:
    """Sliding window that emits a model-ready tensor once it is full."""

    def __init__(self, length: int, kind: str = "stgcn", channels: int = 7) -> None:
        if length < 2:
            raise ValueError("Temporal window must cover at least 2 frames.")
        if kind not in {"stgcn", "lstm"}:
            raise ValueError("kind must be 'stgcn' or 'lstm'")
        if channels not in (3, 7):
            raise ValueError("ST-GCN windows use 3 or 7 channels.")
        self.length = int(length)
        self.kind = kind
        self.channels = int(channels)
        self._frames: deque[np.ndarray] = deque(maxlen=self.length)

    def reset(self) -> None:
        self._frames.clear()

    def __len__(self) -> int:
        return len(self._frames)

    def push(self, xy: np.ndarray, scores: np.ndarray) -> np.ndarray | None:
        """Append one pose and return a model-ready tensor once the window is full.

        Parameters
        ----------
        xy :
            Native pixels, shape ``(17, 2)``.
        scores :
            Per-joint confidence, shape ``(17,)``.

        Returns
        -------
        numpy.ndarray or None
            ``None`` until ``length`` valid frames have been stored, and when
            the pose fails that representation's visibility check.
            LSTM: ``(T, 16)``. 3-channel ST-GCN: ``(3, T, 17)``.
            7-channel ST-GCN: ``(7, T, 17)``.
        """
        if self.kind == "lstm":
            vector = normalize_keypoints_for_lstm(xy, scores)
            if vector is None:
                return None
            self._frames.append(vector)
            if len(self._frames) < self.length:
                return None
            return np.stack(list(self._frames), axis=0).astype(np.float32)

        if self.channels == 3:
            frame = normalize_keypoints_stgcn3(xy, scores)
        else:
            frame = preprocess_raw_keypoints(xy, scores)
        if frame is None:
            return None
        self._frames.append(frame)
        if len(self._frames) < self.length:
            return None
        sequence = np.stack(list(self._frames), axis=0)
        if self.channels == 3:
            return np.transpose(sequence, (2, 0, 1)).astype(np.float32)
        return sequence_to_stgcn_tensor(sequence)
