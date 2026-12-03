# Human & PPE Detection with Safety Zone Alert

**Computer Vision | YOLO26 | Python | OpenCV | ByteTrack | Google Colab/Kaggle**

A computer-vision-based construction-site safety monitoring system that detects people, checks helmet usage, monitors entry into a predefined hazardous region, and generates visual safety alerts.

---

## 1. Project Overview

Construction sites contain hazardous areas where workers must follow personal protective equipment (PPE) requirements.

This project implements an automated monitoring system that:

- Detects people in recorded construction-site videos.
- Detects helmet and no-helmet conditions.
- Associates helmet detections with individual people.
- Tracks people across video frames.
- Checks whether a person enters a predefined safety-critical region (ROI).
- Assigns a safety status to each detected person.
- Generates annotated output videos and event CSV reports.

The system uses a fail-safe decision approach: a person is not marked green unless helmet compliance is positively verified and the person is outside the restricted region.

## 2. Main Features

| Feature | Description |
|---|---|
| Human detection | Detects people using a YOLO-based object detection model |
| Helmet detection | Identifies helmet and no-helmet classes |
| Person tracking | Uses ByteTrack for tracking across frames |
| Helmet association | Associates helmet detections with the corresponding person's head region |
| Safety zone monitoring | Uses a predefined polygon ROI for each video |
| Safety classification | Assigns green or red safety status |
| Video visualization | Draws bounding boxes, labels and ROI overlays |
| Event logging | Exports person-level safety decisions to CSV |
| Batch processing | Processes multiple recorded videos |

## 3. Safety Decision Logic

Every detected person receives one of the following statuses:

| Status | Meaning | Display |
|---|---|---|
| `GREEN_SAFE` | Helmet positively verified and person outside ROI | Green |
| `RED_ROI` | Person is inside the restricted safety region | Red |
| `RED_NO_HELMET` | Explicit no-helmet detection | Red |
| `RED_UNVERIFIED` | Helmet compliance could not be positively verified | Red |

**Safety rules:**

1. Entering the restricted ROI results in a red alert.
2. An explicit no-helmet detection results in a red alert.
3. Missing or uncertain helmet association results in a red alert.
4. Green is assigned only when a positive helmet association is established and the person is outside the ROI.

The ROI is defined separately for each video using normalized polygon coordinates.

## 4. Repository Structure

The repository is organized into separate folders for documentation, model development, inference, configuration and results.

```text
Human-PPE-Safety-Zone-Alert/
│
├── Documentation/
│   ├── assets/
│   ├── reports/
│   ├── scripts/
│   └── FRAME_EVIDENCE_INDEX.md
│
├── Kaggle/
│   └── Model training, experimentation and notebook resources
│
├── VSCode/
│   ├── input_videos/
│   ├── models/
│   ├── outputs/
│   ├── run.py
│   └── requirements.txt
│
├── config/
│   ├── roi_config_normalized.json
│   ├── training_metadata.json
│   └── video_storage.json
│
├── models/
│   ├── best.pt
│   ├── construction_ppe_yolo26n_best.pt
│   └── factory_ppe_specialist_v1.pt
│
├── outputs/
│   ├── event_logs/
│   └── video_safety_summary_v2.csv
│
├── .gitattributes
├── .gitignore
└── README.md
```

*Note: The Kaggle and Documentation folders contain the supporting notebooks, reports, scripts and evidence materials. Refer to their contents for the detailed development record.*

## 5. Google Drive – Input and Output Videos

Video files are hosted externally to keep the GitHub repository manageable.

**[OPEN THE PROJECT GOOGLE DRIVE FOLDER](https://drive.google.com/drive/folders/1pqMAZVFEcfR3CPttTLpHUnO2b7FeOELS?usp=sharing)**

The folder is intended to contain:

### Input videos
- `d1.mp4`
- `d2.mp4`
- `d3.mp4`
- `d4.mp4`

### Processed output videos
The corresponding annotated safety-monitoring videos are also hosted in the same Drive folder.

Before running inference, download the four input videos and place them inside:

```text
VSCode/input_videos/
```

The Drive folder link is a shared resource link; the application processes downloaded local video files.

## 6. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLO26 | Object detection |
| Ultralytics | Model loading and inference |
| OpenCV | Video processing and visualization |
| NumPy | Numerical operations |
| Pandas | Event and summary CSV generation |
| ByteTrack | Object tracking |
| Git and Git LFS | Source control and model checkpoint storage |
| Kaggle | Model training and experimentation |
| VS Code | Local development and execution |

## 7. Model Information

The project contains trained and supporting model checkpoints.

| Model file | Description |
|---|---|
| `construction_ppe_yolo26n_best.pt` | Selected construction PPE detection checkpoint |
| `best.pt` | Additional model checkpoint |
| `factory_ppe_specialist_v1.pt` | Supporting specialist checkpoint |

The selected construction PPE checkpoint is used in the final inference workflow.

The detector uses the following class IDs:

| Class ID | Class |
|---:|---|
| 0 | Helmet |
| 5 | Person |
| 6 | No Helmet |

Model checkpoints are stored using Git LFS where configured.

## 8. Installation and Setup

### Prerequisites

- Python 3.11 recommended
- Git
- Git LFS
- VS Code (recommended)
- Google Drive access to the video dataset

### Step 1: Clone the repository

```bash
git clone https://github.com/likith4sai/Human-PPE-Safety-Zone-Alert.git
cd Human-PPE-Safety-Zone-Alert
```

### Step 2: Download model files

If Git LFS files have not downloaded automatically:

```bash
git lfs install
git lfs pull
```

### Step 3: Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```powershell
pip install -r VSCode/requirements.txt
```

### Step 5: Download input videos

Download `d1.mp4`, `d2.mp4`, `d3.mp4` and `d4.mp4` from the Google Drive folder.

Place them in:

```text
VSCode/input_videos/
```

## 9. Running the Project

Run the inference application from the repository root:

```powershell
python VSCode/run.py
```

The application processes the available input videos using the configured model and ROI settings.

The project has also been tested using the local Python virtual environment on CPU.

## 10. Output Files

The application generates annotated video outputs and event logs.

### Video outputs

Processed videos are saved locally under the configured output directory.

### Event CSV files

The event logs contain person-level safety decisions.

The project includes:

```text
outputs/
├── event_logs/
│   ├── d1_events_v2.csv
│   ├── d2_events_v2.csv
│   ├── d3_events_v2.csv
│   └── d4_events_v2.csv
│
└── video_safety_summary_v2.csv
```

The summary CSV provides a consolidated view of video-processing results.

## 11. Processing Results

The following results were recorded during the local CPU execution of the project.

| Video | Frames | Person-frame decisions | Green | Red |
|---|---:|---:|---:|---:|
| d1 | 173 | 344 | 0 | 344 |
| d2 | 400 | 214 | 142 | 72 |
| d3 | 4,600 | 1,705 | 192 | 1,513 |
| d4 | 153 | 102 | 4 | 98 |
| **Total** | **5,326** | **2,365** | **338** | **2,027** |

These are observed processing counts, not ground-truth detection accuracy measurements.

The CPU processing speed varied by video, approximately 2.38–7.70 FPS in the recorded rerun.

## 12. Documentation and Evidence

The `Documentation/` folder contains supporting project materials.

Explore:

- `Documentation/assets/` – supporting visual assets.
- `Documentation/reports/` – project reports and supporting analysis.
- `Documentation/scripts/` – documentation-related scripts.
- `Documentation/FRAME_EVIDENCE_INDEX.md` – frame evidence index.

The `Kaggle/` folder contains notebook and model-development resources.

## 13. Limitations and Safety Disclaimer

- Performance depends on camera angle, image quality, lighting and occlusion.
- Helmet association can be uncertain when people overlap or their heads are not visible.
- ROI boundaries are configured for individual videos and may require recalibration for new camera views.
- Processing speed depends on the hardware and video resolution.
- The current implementation is designed for recorded-video demonstration and evaluation.
- The system is not a certified industrial safety system and must not replace human supervision or approved workplace safety procedures.

## 14. Future Improvements

- Real-time camera-stream processing.
- Improved helmet/person association in crowded scenes.
- More extensive evaluation using manually annotated ground truth.
- Configurable ROI selection through a graphical interface.
- Automated Google Drive video retrieval.
- Deployment on edge devices or GPU-enabled systems.
- Alert notifications and centralized safety dashboards.

## 15. Repository

**GitHub:**  
https://github.com/likith4sai/Human-PPE-Safety-Zone-Alert

**Google Drive – Input and Output Videos:**  
https://drive.google.com/drive/folders/1pqMAZVFEcfR3CPttTLpHUnO2b7FeOELS?usp=sharing

---

**Project:** Human & PPE Detection with Safety Zone Alert  
**Purpose:** Construction-site PPE compliance and restricted-zone monitoring  
**Implementation:** Python, YOLO26, OpenCV and ByteTrack
