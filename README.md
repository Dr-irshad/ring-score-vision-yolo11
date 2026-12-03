# Spatiotemporal Pose Action Recognition

A standalone research demo of a four-stage pipeline that turns a video frame into a short action label for up to two people. Pose weights are the public Ultralytics YOLO11-Pose checkpoints. The action network runs from a checkpoint you supply, or from a random initialization when you only want to exercise the pipeline.

This repository is a research excerpt for review. It does not include the commercial application, trained weights, datasets, licensing, billing, or deployment configuration.

## Colored skeleton

![COCO-17 skeleton with jab, cross, lead hook, and uppercut. Each joint has its own color.](assets/skeleton_punches.png)

Each of the 17 joints has its own color. The punch paths leave the arms:

| Punch | Path |
| --- | --- |
| Jab | Lead wrist, straight out |
| Cross | Rear wrist, across the body |
| Lead hook | Lead arm, sweeping across |
| Uppercut | Rear wrist, upward |

Rear hook, lead uppercut, guard, clinch, bob-and-weave, and neutral movement are the other ST-GCN labels. The speed gate reads wrists 9 and 10 first, then elbows 7 and 8 when a glove is hidden.

## The math

![Hip-centered scaling, the seven feature channels, and the rules that open a score.](assets/boxing_math.png)

The hip midpoint is the origin. Torso length removes the camera scale. \(\mathbf{m}\) is the shoulder midpoint.

$$
\mathbf{c}=\frac{\mathbf{p}_{11}+\mathbf{p}_{12}}{2},\qquad
\tau=\lVert\mathbf{m}-\mathbf{p}_{11}\rVert,\qquad
\mathbf{p}'=\frac{\mathbf{p}-\mathbf{c}}{\tau}
$$

The seven channels on every joint are normalized \(x'\), \(y'\), confidence, arm extension, trunk twist, leg reach, and body lean.

$$
\text{arm}=\frac{\lVert\mathbf{p}_{9}-\mathbf{p}_{5}\rVert}{\lVert\mathbf{p}_{6}-\mathbf{p}_{5}\rVert},\quad
\text{twist}=\operatorname{atan2}(p_{6y}-p_{5y},\,p_{6x}-p_{5x})
$$

$$
\text{leg}=\frac{\lVert\mathbf{p}_{15}-\mathbf{p}_{11}\rVert}{\tau},\quad
\text{lean}=\operatorname{atan2}(m_y-c_y,\,m_x-c_x)
$$

A fighter keeps a slot only while the box center drifts by at most 0.28 of the frame. A full window is classified only when wrist or elbow speed reaches 1.4 m/s.

## Pipeline

```text
frame
  │
  ├─ 1. 2D Pose Extraction
  │     YOLO11-Pose. Letterbox padding is removed and each person is returned
  │     as COCO-17 keypoints in the original frame.
  │
  ├─ 2. Multi-Subject Slot Tracking
  │     Two slots. A detection keeps a slot only when its box center drifts by
  │     at most 0.28 of the frame. Empty frames leave the slot vacant and keep
  │     the last center, so a missing detection does not steal the other identity.
  │
  ├─ 3. Torso-Normalized Kinematic Features
  │     Hip-centered coordinates scaled by torso length, plus confidence,
  │     arm extension, trunk twist, leg reach, and body lean (7 channels).
  │     A wrist/elbow speed gate drops windows that are not moving fast enough.
  │
  └─ 4. Action Classification
        Spatio-Temporal Graph Convolutional Network (ST-GCN) on the 7-channel
        window, or a two-layer LSTM on shoulder-normalized joint coordinates.
```

| Stage | Module | Output |
| --- | --- | --- |
| 2D pose extraction | `src/pose_detector.py` | COCO-17 `(x, y, confidence)` in native pixels |
| Slot tracking | `src/slot_tracker.py` | Two identities, drift gate `<= 0.28`, empty slots preserved |
| Kinematic features | `src/kinematics.py` | `(7, T, 17)` ST-GCN tensor or `(T, 16)` LSTM sequence, plus limb speed |
| Classification | `src/classifier.py` | ST-GCN (3- or 7-channel) or a 2-layer LSTM |

The ST-GCN label set is `Bob_and_Weave`, `Clinch_Hold`, `Cross`, `Guard_Block`, `Jab`, `Lead_Hook`, `Lead_Uppercut`, `Neutral_Movement`, `Rear_Hook`, `Rear_Uppercut`. The LSTM label set is `Jab`, `Cross`, `Hook`, `Uppercut`. Seven-channel windows are standardized with the reference per-channel moments in `src/kinematics.py`. A checkpoint whose first layer has 3 input channels is read as the legacy `(x, y, confidence)` ST-GCN.

## Install

Python 3.10 or newer.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The first run of `--weights yolo11s-pose.pt` downloads that public Ultralytics checkpoint. CPU-only PyTorch wheels, if you want them, come from the official CPU index:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Usage

```bash
python demo.py --source clip.mp4 --weights yolo11s-pose.pt --conf 0.25 --save-vis
```

| Argument | Meaning |
| --- | --- |
| `--source` | Video path, image path, or camera index (`0`) |
| `--weights` | Public pose checkpoint name or a relative path. Default `yolo11s-pose.pt` |
| `--conf` | Pose confidence threshold. Default `0.25` |
| `--save-vis` | Write an annotated preview to `outputs/` |
| `--classifier` | `stgcn` (default) or `lstm` |
| `--classifier-weights` | Trained `.pt` or `.pth` checkpoint. Omit for random initialization |
| `--max-drift` | Normalized center-drift gate. Default `0.28` |
| `--min-speed` | Wrist/elbow speed gate in meters per second. Default `1.4` |
| `--window` | Temporal length. Default `30` frames (ST-GCN) or `25` (LSTM) |
| `--device` | `cpu` or a CUDA index such as `0` |

Events are printed as one JSON object per line: frame, slot, label, confidence, and limb speed. A full window is classified only after the speed gate opens. Random initialization is reported on stderr and will not produce meaningful labels until you pass `--classifier-weights`.

```bash
python demo.py --source clip.mp4 --classifier stgcn --classifier-weights weights/stgcn.pt --save-vis
python demo.py --source 0 --weights yolo11n-pose.pt --classifier lstm --classifier-weights weights/lstm.pth
```

Trained weights, datasets, and rendered video are gitignored. Place checkpoints and clips outside the tree, or under the ignored `data/`, `weights/`, and `outputs/` paths, and pass them as arguments.

## Layout

```text
demo.py
requirements.txt
src/
  pose_detector.py
  slot_tracker.py
  kinematics.py
  classifier.py
```

## Author

**Dr. Muhammad Irshad Ibrahim**

Public research showcase of spatiotemporal pose action recognition: 2D pose extraction, two-slot tracking, torso-normalized kinematic features, and ST-GCN / LSTM classification.
