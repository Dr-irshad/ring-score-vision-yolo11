# Markerless 2D Spatiotemporal Pose Action Recognition and Identity-Preserving Multi-Subject Tracking

Markerless monocular video is mapped to a short action label for up to two people. Public Ultralytics YOLO11-Pose checkpoints supply COCO-17 joints. A drift-gated slot tracker keeps identities through occlusion. Hip-centered, torso-scaled kinematics form a 7-channel graph, which a spatial-temporal graph convolutional network (ST-GCN) classifies. A 2-layer LSTM on shoulder-normalized joints is the sequence baseline.

This directory is the reproducible research and demo artifact. Classifier checkpoints are optional: omitting them builds a randomly initialized network so the tensor shapes and forward passes can be checked. Trained weights, datasets, and rendered video are gitignored (`*.pt`, `*.pth`, `data/`, `outputs/`).

**Author:** Dr. Muhammad Irshad Ibrahim

## Contributions

1. **Hip-centered, torso-scaled coordinates.** The origin is the hip midpoint. Torso length removes camera scale before the graph is built.
2. **Drift-gated identity slots.** A detection keeps a slot only while its box center drifts by at most \(0.28\) of the frame. A missed detection leaves that slot vacant and keeps the last center, so the other identity is not taken.
3. **7-channel kinematic graphs.** Each window is a tensor of shape \((7, T, 17)\): normalized \(x'\), \(y'\), confidence, arm extension, trunk twist, leg reach, and body lean. The same joints also feed a 2-layer LSTM baseline of shape \((T, 16)\).

## System Pipeline and Mathematical Formulation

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

Image coordinates have their origin at the top-left of the source frame. \(x\) increases to the right and \(y\) increases downward. Pose points are native pixels after letterbox removal. Slot centers divide the box midpoint by frame width and height. Angles use `atan2` in that image frame.

The hip midpoint is the origin. \(\mathbf{m}\) is the shoulder midpoint. Torso length \(\tau\) is the distance from \(\mathbf{m}\) to the left hip.

$$
\mathbf{c}=\frac{\mathbf{p}_{11}+\mathbf{p}_{12}}{2},\qquad
\tau=\lVert\mathbf{m}-\mathbf{p}_{11}\rVert,\qquad
\mathbf{p}'=\frac{\mathbf{p}-\mathbf{c}}{\tau}
$$

The seven channels on every joint are normalized \(x'\), \(y'\), confidence, arm extension, trunk twist, leg reach, and body lean.

$$
\text{arm}=\frac{\lVert\mathbf{p}_{9}-\mathbf{p}_{5}\rVert}{\lVert\mathbf{p}_{6}-\mathbf{p}_{5}\rVert},\quad
\text{twist}=\mathrm{atan2}(p_{6y}-p_{5y},\,p_{6x}-p_{5x})
$$

$$
\text{leg}=\frac{\lVert\mathbf{p}_{15}-\mathbf{p}_{11}\rVert}{\tau},\quad
\text{lean}=\mathrm{atan2}(m_y-c_y,\,m_x-c_x)
$$

Channels 3–6 are pose-level scalars copied onto all 17 joints. Stacking \(T\) frames and transposing yields \((7, T, 17)\), then standardized with the reference per-channel moments in `src/kinematics.py`. The default window is \(T = 30\) for ST-GCN and \(T = 25\) for the LSTM. The LSTM vector is shoulder-centered and scaled by shoulder width on eight joints (shoulders, elbows, wrists, hips), giving \((T, 16)\).

A slot with last center \(\mathbf{b}\) accepts a detection at center \(\mathbf{d}\) when

$$
\lVert\mathbf{d}-\mathbf{b}\rVert_2 \le 0.28.
$$

Both centers are in frame-normalized units. A full window is classified only when wrist or elbow speed reaches \(1.4\) m/s. Wrists use the full frame-normalized displacement. Elbows are scaled by \(0.85\). Displacement is converted with a frame span of \(2\) m.

![Hip-centered scaling, the seven feature channels, and the rules that open a score.](assets/boxing_math.png)

| Stage | Module | Output |
| --- | --- | --- |
| 2D pose extraction | `src/pose_detector.py` | COCO-17 `(x, y, confidence)` in native pixels |
| Slot tracking | `src/slot_tracker.py` | Two identities, drift gate `<= 0.28`, empty slots preserved |
| Kinematic features | `src/kinematics.py` | `(7, T, 17)` ST-GCN tensor or `(T, 16)` LSTM sequence, plus limb speed |
| Classification | `src/classifier.py` | ST-GCN (3- or 7-channel) or a 2-layer LSTM |

The ST-GCN label set is `Bob_and_Weave`, `Clinch_Hold`, `Cross`, `Guard_Block`, `Jab`, `Lead_Hook`, `Lead_Uppercut`, `Neutral_Movement`, `Rear_Hook`, `Rear_Uppercut`. The LSTM label set is `Jab`, `Cross`, `Hook`, `Uppercut`. A checkpoint whose first layer has 3 input channels is read as the legacy `(x, y, confidence)` ST-GCN.

### Colored skeleton

![COCO-17 skeleton with jab, cross, lead hook, and uppercut. Each joint has its own color.](assets/skeleton_punches.png)

Each of the 17 joints has its own color. The punch paths leave the arms:

| Punch | Path |
| --- | --- |
| Jab | Lead wrist, straight out |
| Cross | Rear wrist, across the body |
| Lead hook | Lead arm, sweeping across |
| Uppercut | Rear wrist, upward |

Rear hook, lead uppercut, guard, clinch, bob-and-weave, and neutral movement are the other ST-GCN labels. The speed gate reads wrists 9 and 10 first, then elbows 7 and 8 when a glove is hidden.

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

## Zero-Dependency Sanity Check

No video file and no checkpoint download. NumPy and PyTorch from `requirements.txt` are the numerical stack this check needs. Ultralytics is not imported.

```bash
python demo.py --sanity-check --seed 0
```

The command builds a synthetic COCO-17 pose, runs the two-slot tracker, and checks both forward passes on CPU:

| Tensor | Shape |
| --- | --- |
| ST-GCN input | `(1, 7, 30, 17)` |
| ST-GCN logits | `(1, 10)` |
| LSTM input | `(1, 25, 16)` |
| LSTM logits | `(1, 4)` |
| Slot assignment | length `2`, drift gate `0.28` |

One JSON object is printed. The process exits 0 when those shapes match. `--seed` fixes NumPy and PyTorch before the networks are constructed.

## Benchmark

```bash
python demo.py --benchmark --seed 0
python demo.py --benchmark --seed 0 --classifier lstm
```

`--benchmark` warms up the pipeline for 10 iterations, then times 50 frames. With no `--source`, the pose stage sees a synthetic `480×640` BGR frame and the public `yolo11s-pose.pt` checkpoint. Slot tracking, kinematic features, and the classifier are timed on every measured frame. When the pose stage returns no person, those three stages use a deterministic COCO-17 skeleton so their forwards still run. The report is milliseconds per frame for YOLO11-Pose extraction, slot tracking, kinematic feature computation, and ST-GCN or LSTM inference, plus end-to-end FPS.

`--seed` makes the randomly initialized classifier and the synthetic skeleton repeatable. GPU non-maximum suppression inside Ultralytics is not bit-exact across devices.

## Usage

```bash
python demo.py --source clip.mp4 --weights yolo11s-pose.pt --conf 0.25 --save-vis
```

| Argument | Meaning |
| --- | --- |
| `--source` | Video path, image path, or camera index (`0`). Required for a live run |
| `--weights` | Public pose checkpoint name or a relative path. Default `yolo11s-pose.pt` |
| `--conf` | Pose confidence threshold. Default `0.25` |
| `--save-vis` | Write an annotated preview to `outputs/` |
| `--classifier` | `stgcn` (default) or `lstm` |
| `--classifier-weights` | Trained `.pt` or `.pth` checkpoint. Omit for random initialization |
| `--max-drift` | Normalized center-drift gate. Default `0.28` |
| `--min-speed` | Wrist/elbow speed gate in meters per second. Default `1.4` |
| `--window` | Temporal length. Default `30` frames (ST-GCN) or `25` (LSTM) |
| `--device` | `cpu` or a CUDA index such as `0` |
| `--seed` | NumPy and PyTorch seed. Default `0` |
| `--sanity-check` | Synthetic forward-pass check. No video and no pose weights |
| `--benchmark` | Warm up, then print stage latency and end-to-end FPS |

Events are printed as one JSON object per line: frame, slot, label, confidence, and limb speed. A full window is classified only after the speed gate opens. Random initialization is reported on stderr and will not produce meaningful labels until you pass `--classifier-weights`.

```bash
python demo.py --source clip.mp4 --classifier stgcn --classifier-weights weights/stgcn.pt --save-vis
python demo.py --source 0 --weights yolo11n-pose.pt --classifier lstm --classifier-weights weights/lstm.pth
```

Place checkpoints and clips outside the tree, or under the ignored `data/`, `weights/`, and `outputs/` paths, and pass them as arguments.

## Layout

```text
demo.py
requirements.txt
LICENSE
src/
  pose_detector.py
  slot_tracker.py
  kinematics.py
  classifier.py
```

## License

MIT, for this research excerpt. Ultralytics YOLO11 and the public pose checkpoints remain under AGPL-3.0. See `LICENSE`.

## Citation

```bibtex
@inproceedings{ibrahim2027markerless,
  author    = {Muhammad Irshad Ibrahim},
  title     = {Markerless 2D Spatiotemporal Pose Action Recognition and Identity-Preserving Multi-Subject Tracking},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2027},
  address   = {Hong Kong},
  month     = {October},
  note      = {Companion artifact for an ICCV 2027 submission. Replace this entry with the official CVF record after acceptance.}
}
```
