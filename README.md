[English](README.md) | [Türkçe](README.tr.md)

[![CI](https://github.com/MahmudGURPINAR/realtime-ppe-face-recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/MahmudGURPINAR/realtime-ppe-face-recognition/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

# Real-Time PPE & Face Recognition System

Real-time computer vision application for monitoring personal protective equipment (PPE) compliance and role-specific hard-hat color rules on construction and industrial sites using a live webcam feed.

The system identifies personnel via face recognition and verifies hard-hat and safety-vest usage simultaneously against role rules: **Engineer -> White Hard-Hat + Vest**, **Worker -> Yellow Hard-Hat + Vest**, and **Unregistered -> PPE Check**.

## Overview & Key Features

- **YOLOv8n Hard-Hat & Safety-Vest Detection:** Custom-trained `best.pt` model detecting `hard-hat` and `safety-vest` classes in real time with bounding-box size and aspect-ratio filtering.
- **Indoor-Lighting-Resilient HSV Color Analysis:** Classifies detected hard-hats as **Yellow** or **White** from the upper-center helmet region using HSV thresholding with median HSV fallback.
- **YuNet 5-Point Alignment + LAB CLAHE + ArcFace Recognition:** OpenCV YuNet detects faces and 5 landmarks, aligns crops to `112x112` via similarity affine warp, applies LAB-space CLAHE to reduce shadows and uneven lighting, and extracts L2-normalized 512-d `ArcFace` embeddings (`cosine distance <= 0.62`).
- **Multi-Person Tracking & Identity Locking:** 1-to-1 tracking combining IoU and normalized center distance, a motion and yaw pose filter to skip blurry or profile frames, conflict resolution across locked identities, and one-time re-verification when a person moves closer.
- **Head/Torso Geometry & Hand-Held Hard-Hat Rejection:** Hard-hats are matched strictly to the region above/around a tracked face box and vests to the torso region below it, so a hard-hat carried in hand is rejected and still flagged as a violation.
- **Temporal Voting & Violation Logging:** Rolling-window majority voting stabilizes per-frame detections; confirmed violations persisting for at least `1.5 s` are logged to `ihlal_kayitlari/ihlal_gecmisi.txt`.
- **CustomTkinter Live Audit UI:** Dark-theme split-pane desktop interface with summary cards, live personnel compliance table, violation log viewer, and an in-app **Personnel Management** window to add (webcam or file) or remove staff records.

## Computer Vision Pipeline

```mermaid
flowchart LR
    CAM["Webcam (1280x720, threaded)"] --> YOLO["YOLOv8n (hard-hat, safety-vest)"]
    YOLO --> HSV["HSV Color Analysis (Yellow / White)"]
    CAM --> YUNET["YuNet 5-Point Alignment (112x112)"]
    YUNET --> CLAHE["LAB CLAHE"]
    CLAHE --> ARCFACE["ArcFace (512-d, Cosine <= 0.62)"]
    HSV --> RULES["Rule Engine (IoU Tracking + Head/Torso Geometry + Temporal Voting)"]
    ARCFACE --> RULES
    RULES --> UI["CustomTkinter UI & Violation Log"]
```

## Demo

| Compliant (Engineer: White Hard-Hat + Vest) | Role-Color Violation (Yellow Hard-Hat + Missing Vest) |
| :---: | :---: |
| ![Compliant (Engineer: White Hard-Hat + Vest)](docs/images/demo-safe.jpg) | ![Role-Color Violation (Yellow Hard-Hat + Missing Vest)](docs/images/demo-wrong-color.jpg) |
| **Hand-Held Hard-Hat Rejection (Geometry Check)** | **Unregistered Person (Unknown Role Check)** |
| ![Hand-Held Hard-Hat Rejection (Geometry Check)](docs/images/demo-handheld-reject.jpg) | ![Unregistered Person (Unknown Role Check)](docs/images/demo-unregistered.jpg) |

## Training & Evaluation Metrics

### Dataset & Training Configuration

| Parameter | Value |
| --- | --- |
| Dataset | Roboflow Universe [`hard-hat & safety-vest`](https://universe.roboflow.com/pumpcorn-butterfly2019/hard-hat-safety-vest-ejeyk) (CC BY 4.0) |
| Split | 9,048 images (`6,478 train / 1,704 valid / 866 test`) |
| Classes | `0: hard-hat`, `1: safety-vest` |
| Base Model | `yolov8n.pt` |
| Training Setup | 50 epochs, `imgsz=640`, `batch=16` |
| Hardware & Duration | NVIDIA RTX 4060 GPU (~30.2 min) |

### Validation Results (Best Epoch: 49)

| Metric | Score |
| --- | --- |
| `mAP@50` (Overall) | `96.51%` (`hard-hat: 96.1%`, `safety-vest: 96.9%`) |
| `mAP@50-95` | `71.66%` |
| `Precision` | `0.9615` |
| `Recall` | `0.9170` |
| `F1 Score` | `0.94 @ 0.494 conf` |
| Normalized Confusion Matrix | `98%` diagonal accuracy for both classes |

![Training Results](docs/images/results.png)

![Normalized Confusion Matrix](docs/images/confusion_matrix.png)

### Face Recognition Field Evaluation

| Comparison | Cosine Distance | Threshold |
| --- | --- | --- |
| Same person (with / without hard-hat) | `0.33 – 0.54` | `<= 0.62` |
| Different person | `0.70 – 1.04` | `<= 0.62` |

## Architecture

| File | Responsibility |
| --- | --- |
| `main.py` | Suppresses TensorFlow startup logs, initializes models, and launches the desktop UI. |
| `ayarlar.py` | Thresholds, paths, device selection (CUDA with CPU fallback), and Turkish text/filename helpers. |
| `kamera.py` | `KameraOkuyucu` background capture thread providing mirrored `1280x720` frames without blocking the UI. |
| `nesne_tespit.py` | Loads `best.pt`, runs YOLOv8n inference, filters box geometry, and classifies hard-hat color in HSV. |
| `yuz_tanima.py` | `YuzDedektoru` (YuNet + 5-point affine alignment + LAB CLAHE) and `KimlikMotoru` (ArcFace queue + personnel CRUD). |
| `kural_motoru.py` | `GuvenlikMotoru` (IoU/distance tracking, head/torso matching, temporal voting, role rules, and violation logging). |
| `arayuz.py` | `IsGuvenligiUygulamasi` live monitoring dashboard and `PersonelYonetimPenceresi` add/remove dialog. |
| `egitim.py` | Standalone YOLOv8n training script configured for `dataset/data.yaml` (50 epochs, `imgsz=640`). |

## Installation & Usage

**Requirements:** Python `3.10 – 3.13` and a connected webcam.

```bash
git clone https://github.com/MahmudGURPINAR/realtime-ppe-face-recognition.git
cd realtime-ppe-face-recognition

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

Run the application:

```bash
python main.py
```

On Windows, you can also launch it via `Baslat.bat`.

> **Notes:**
> - Trained YOLOv8n weights (`best.pt`) and the OpenCV YuNet face detector (`face_detection_yunet_2023mar.onnx`) are included in the repository root.
> - On first startup, DeepFace automatically downloads the `ArcFace` weights (~137 MB) to `~/.deepface/weights/`.
> - `veritabani/` is intentionally empty for privacy. Enroll personnel from the in-app **Personel Yönetimi** window (or place `<Name>_<muhendis|isci>.jpg` files in `veritabani/`).

### Retraining (`dataset/data.yaml`)

`egitim.py` automatically downloads `yolov8n.pt` if not present and expects a standard YOLO dataset layout under `dataset/`:

```text
dataset/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

Expected `dataset/data.yaml` schema:

```yaml
train: train/images
val: valid/images
test: test/images

nc: 2
names: ['hard-hat', 'safety-vest']
```

Start training with:

```bash
python egitim.py
```

After training completes, copy the generated `runs/detect/.../weights/best.pt` file to the project root as `best.pt` for the application to use it.

## Testing & Linting

Run the unit tests, linter, and security scan locally:

```bash
pytest -q
ruff check .
bandit -r . -x ./tests,./.venv
```

## Limitations

- Night vision / low-light IR cameras, thermal imaging, and aerial drone footage are out of scope.
- Only hard-hats (yellow/white) and safety vests are monitored; other PPE such as gloves, goggles, or safety boots is not detected.
- Personnel facing completely away from the camera cannot be identified by face recognition until a frontal or near-frontal view is visible.

## License

This project is licensed under the MIT License — see [`LICENSE`](LICENSE) for details.
