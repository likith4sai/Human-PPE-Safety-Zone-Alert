# Human & PPE Detection with Safety Zone Alert

A computer-vision prototype for detecting people and helmet-related PPE in recorded construction-site video, tracking people across frames, checking a camera-specific critical safety region (ROI), and rendering conservative visual alerts.

> **Safety notice:** This is a prototype / decision-support demonstration, not certified safety equipment. It does not guarantee that every worker or helmet is detected. Human supervision and established site-safety procedures remain essential.

---

## Contents

- [Project objective and requirement coverage](#1-project-objective-and-requirement-coverage)
- [System workflow](#2-system-workflow)
- [Safety decision rules](#3-safety-decision-rules)
- [Model and evaluation metrics](#4-model-and-evaluation-metrics)
- [Video processing results](#5-video-processing-results)
- [Visual evidence gallery](#6-visual-evidence-gallery)
- [Project structure and important files](#7-project-structure-and-important-files)
- [How to run the project](#8-how-to-run-the-project)
- [Validation and supporting utilities](#9-validation-and-supporting-utilities)
- [Limitations](#10-limitations)
- [Dataset](#11-dataset)

---

## 1. Project objective and requirement coverage

The objective is to detect people, assess whether helmet evidence can be positively associated with each person, monitor movement relative to a predefined critical safety region, and display alerts on recorded video.

| Assessment requirement | Implementation in this project | Evidence / status |
|---|---|---|
| Detect humans in video frames | YOLO PPE detector; `Person` class ID 5 | Implemented in the video-processing application |
| Detect helmet use | `helmet` class ID 0 and `no_helmet` class ID 6 | Implemented; helmet detections are associated with individual people |
| Define a critical safety region | Separate normalized polygon for each camera/video | Implemented in `config/roi_config_normalized.json` |
| Track human movement relative to ROI | ByteTrack IDs and per-frame ROI state; entry/exit event fields | Implemented in event CSV logs |
| Bounding box for each detected human | Person bounding boxes, track IDs and status labels | Rendered in output MP4s |
| Green when helmet is present and person is outside ROI | `GREEN_SAFE` only after positive helmet association and outside-ROI check | Implemented |
| Red when a person enters the critical region | `RED_ROI` | Implemented |
| Red when helmet is not detected / cannot be verified | `RED_NO_HELMET` or `RED_UNVERIFIED` | Implemented; uncertain cases remain red |
| Clear visualization | ROI polygon, person boxes, labels, head association indication and foot-point | Included in processed videos |
| Process recorded video | Four supplied MP4 files | Processed in the recorded local run |
| Near-real-time performance | Local CPU processing and separate video-decoding benchmark | Partially demonstrated; see performance caveat below |
| Source code and documentation | Python application, model checkpoint, configuration, requirements, notebook and this README | Project deliverables |

**Requirement interpretation:** The implementation meets the functional workflow requirements for the supplied recorded videos. “Near real-time” is not claimed as conclusively met: the previously recorded end-to-end CPU processing speed was approximately 5.56–7.52 frames per second. The separate OpenCV decode benchmark is much faster but measures decoding only, not model inference.

## 2. System workflow

1. Read a recorded MP4 frame.
2. Run the selected YOLO detector for `Person`, `helmet`, and `no_helmet`.
3. Use ByteTrack to maintain person track IDs between frames.
4. Associate helmet / no-helmet detections with people using the upper/head region and one-to-one assignment.
5. Test the person's bottom-centre (foot-point) against that video's normalized ROI polygon.
6. Apply the conservative safety decision rules.
7. Render bounding boxes, labels and ROI overlay.
8. Write an annotated MP4, per-person event CSV and video summary.

### Detector classes used by the active decision logic

| Class ID | Class name | Role |
|---:|---|---|
| 0 | `helmet` | Positive helmet evidence |
| 5 | `Person` | Person detection and tracking |
| 6 | `no_helmet` | Explicit no-helmet evidence |

The detector contains additional PPE classes, but the current green/red decision is specifically based on person, helmet, no-helmet and ROI state.

## 3. Safety decision rules

| Condition | Event status | Display |
|---|---|---|
| Person's foot-point is inside the critical ROI | `RED_ROI` | Red bounding box |
| Outside ROI, explicit no-helmet detection associated | `RED_NO_HELMET` | Red bounding box |
| Outside ROI, no positive helmet association | `RED_UNVERIFIED` | Red bounding box |
| Outside ROI, helmet positively associated | `GREEN_SAFE` | Green bounding box |

`RED_UNVERIFIED` means the system could not positively verify a helmet. It is not proof that the worker is not wearing one. The system intentionally does not convert an uncertain current-frame observation into green based on tracking history.

### ROI configuration

The ROI polygons are stored in:

- [`config/roi_config_normalized.json`](config/roi_config_normalized.json)
- [`VSCode/config/roi_config_normalized.json`](VSCode/config/roi_config_normalized.json) — if a copy is maintained in the application folder.

Coordinates are normalized to the frame dimensions and scaled to the actual video resolution at runtime. The bottom-centre of the person box is used as the ROI test point.

## 4. Model and evaluation metrics

### Selected detector — public validation metrics

The model evaluation export records the following values for the selected fine-tuned YOLO26n detector:

| Metric | Value |
|---|---:|
| Precision | **85.13%** |
| Recall | **76.92%** |
| mAP@0.50 | **81.30%** |
| mAP@0.50:0.95 | **59.86%** |

These are detector metrics from the public validation evaluation. They are **not** accuracy measurements on the four supplied site videos.

### Training-history reference

The separate 80-epoch training curve records, at epoch 80: precision 87.23%, recall 76.08%, mAP@0.50 81.49%, and mAP@0.50:0.95 59.44%. The best mAP@0.50:0.95 value in that curve was 59.76% at epoch 68. These training-history values are kept separate from the public-validation metrics above.

### Historical experiments (not the active final pipeline)

| Experiment | Recorded metrics | Selection |
|---|---|---|
| Original 12-class PPE detector (historical baseline) | P 87.40%, R 76.70%, mAP50 81.30%, mAP50–95 59.40%; no-helmet mAP50 72.7% | Baseline |
| 3-class site-specialist detector | P 92.90%, R 82.50%, mAP50 87.70%, mAP50–95 67.90% | Tested; not selected |
| Helmet verifier V1 | Precision 94.98%, recall 90.14%, accuracy 90.91%, specificity 92.18% at threshold 0.50 | Rejected after cloth-covering regression review |
| Helmet verifier V2 | Approximate public validation accuracy 91.97%; detailed metrics incomplete | Not integrated |

These experiments use different tasks and/or evaluation protocols. Detector mAP and crop-classifier accuracy are not directly comparable. The active application uses the selected fine-tuned 12-class detector with geometric per-person helmet association; the historical verifier models are not part of the active decision pipeline.

### Model evaluation visuals

The model evaluation export includes the following important plots. The links below assume the evaluation archive has been extracted into `Kaggle/model_evaluation/Complete_Model_Evaluation_Results/`.

| Visual | What it shows |
|---|---|
| [Detector model comparison](Kaggle/model_evaluation/Complete_Model_Evaluation_Results/model_performance_dashboard/detector_model_comparison.png) | Comparison of detector experiments |
| [Selected run performance curves](Kaggle/model_evaluation/Complete_Model_Evaluation_Results/model_performance_dashboard/run_1_performance.png) | Training/validation performance curves |
| [Selected run loss curves](Kaggle/model_evaluation/Complete_Model_Evaluation_Results/model_performance_dashboard/run_1_loss.png) | Training and validation loss |
| [Helmet verifier comparison](Kaggle/model_evaluation/Complete_Model_Evaluation_Results/model_performance_dashboard/helmet_verifier_comparison.png) | Historical verifier experiment comparison |
| [Confusion matrix](Kaggle/model_evaluation/Complete_Model_Evaluation_Results/all_model_metrics_export/training_plots_and_configs/runs/construction_ppe_yolo26n/confusion_matrix.png) | Class-level validation errors |
| [Normalized confusion matrix](Kaggle/model_evaluation/Complete_Model_Evaluation_Results/all_model_metrics_export/training_plots_and_configs/runs/construction_ppe_yolo26n/confusion_matrix_normalized.png) | Normalized class-level confusion matrix |
| [Precision–recall curve](Kaggle/model_evaluation/Complete_Model_Evaluation_Results/all_model_metrics_export/training_plots_and_configs/runs/construction_ppe_yolo26n/BoxPR_curve.png) | Precision–recall trade-off |
| [F1 curve](Kaggle/model_evaluation/Complete_Model_Evaluation_Results/all_model_metrics_export/training_plots_and_configs/runs/construction_ppe_yolo26n/BoxF1_curve.png) | F1 against confidence threshold |
| [Precision curve](Kaggle/model_evaluation/Complete_Model_Evaluation_Results/all_model_metrics_export/training_plots_and_configs/runs/construction_ppe_yolo26n/BoxP_curve.png) | Precision against confidence |
| [Recall curve](Kaggle/model_evaluation/Complete_Model_Evaluation_Results/all_model_metrics_export/training_plots_and_configs/runs/construction_ppe_yolo26n/BoxR_curve.png) | Recall against confidence |
| [Validation labels batch 0](Kaggle/model_evaluation/Complete_Model_Evaluation_Results/all_model_metrics_export/training_plots_and_configs/runs/construction_ppe_yolo26n/val_batch0_labels.jpg) | Ground-truth validation examples |
| [Validation labels batch 1](Kaggle/model_evaluation/Complete_Model_Evaluation_Results/all_model_metrics_export/training_plots_and_configs/runs/construction_ppe_yolo26n/val_batch1_labels.jpg) | Ground-truth validation examples |

For a rendered gallery in GitHub, use the following image embeds when those files are present:

![Detector model comparison](Kaggle/model_evaluation/Complete_Model_Evaluation_Results/model_performance_dashboard/detector_model_comparison.png)

![Training performance curves](Kaggle/model_evaluation/Complete_Model_Evaluation_Results/model_performance_dashboard/run_1_performance.png)

![Training loss curves](Kaggle/model_evaluation/Complete_Model_Evaluation_Results/model_performance_dashboard/run_1_loss.png)

![Detector confusion matrix](Kaggle/model_evaluation/Complete_Model_Evaluation_Results/all_model_metrics_export/training_plots_and_configs/runs/construction_ppe_yolo26n/confusion_matrix.png)

![Detector precision recall curve](Kaggle/model_evaluation/Complete_Model_Evaluation_Results/all_model_metrics_export/training_plots_and_configs/runs/construction_ppe_yolo26n/BoxPR_curve.png)

## 5. Video processing results

### Previously recorded local processing run

The previous local VS Code processing run produced the following summary:

| Input video | Frames processed | Person-frame decisions | GREEN_SAFE | Red decisions | Processing FPS |
|---|---:|---:|---:|---:|---:|
| d1.mp4 | 173 | 344 | 0 | 344 | 5.56 |
| d2.mp4 | 400 | 214 | 142 | 72 | 7.52 |
| d3.mp4 | 4,600 | 1,705 | 192 | 1,513 | 7.41 |
| d4.mp4 | 153 | 102 | 4 | 98 | 7.15 |
| **Total** | **5,326** | **2,365** | **338** | **2,027** | — |

A person-frame decision counts one detected-person decision in one frame. It is not a count of unique people.

The historical run's processed videos and CSVs are expected under `VSCode/outputs/` (or in the archived local results package if the project has not copied them there).

### Latest rerun

The revised application is intended to write a **separate timestamped folder** named `VSCode/outputs_rerun_YYYYMMDD_HHMMSS/`, leaving the previous `VSCode/outputs/` untouched.

The latest rerun results must be read from the actual generated `video_safety_summary_rerun.csv` and run metadata. Do not substitute the historical table above for the new run. After the rerun completes, add its exact folder name and measured summary here.

### Separate video decoding benchmark

A later OpenCV decode-only check reported:

| Video | Decoded frames | Decode speed |
|---|---:|---:|
| d1 | 173 / 173 | 355.71 FPS |
| d2 | 400 / 400 | 389.64 FPS |
| d3 | 4,600 / 4,600 | 305.50 FPS |
| d4 | 153 / 153 | 286.23 FPS |

All eight source/output files in that benchmark decoded to their reported frame counts. **Decode FPS is not detector inference FPS or end-to-end processing FPS.**

### Automated safety decision audit

An earlier automated audit of the completed local event logs reported:
- Unrecognized status values: 0
- Green events inside ROI: 0
- Green events without positive helmet association: 0
- Green events with explicit no-helmet association: 0
- Rule-inconsistent green events: 0

This is a rule-consistency audit of logged decisions, not a ground-truth evaluation of whether every person or helmet was detected correctly. The latest rerun should be audited independently before its results are described as passing.

## 6. Visual evidence gallery

The following links are intended for the evidence folders created by the supporting scripts. They become active once the corresponding images have been generated and retained in the repository.

### ROI previews

- [d1 ROI preview](Documentation/assets/roi_previews/d1_roi_preview.jpg)
- [d2 ROI preview](Documentation/assets/roi_previews/d2_roi_preview.jpg)
- [d3 ROI preview](Documentation/assets/roi_previews/d3_roi_preview.jpg)
- [d4 ROI preview](Documentation/assets/roi_previews/d4_roi_preview.jpg)

### Contact sheets

- [All original input videos](Documentation/assets/contact_sheets/ALL_INPUT_VIDEOS_contact_sheet.jpg)
- [All processed output videos](Documentation/assets/contact_sheets/ALL_PROCESSED_VIDEOS_contact_sheet.jpg)
- [d1 original vs processed](Documentation/assets/contact_sheets/d1_comparison_contact_sheet.jpg)
- [d2 original vs processed](Documentation/assets/contact_sheets/d2_comparison_contact_sheet.jpg)
- [d3 original vs processed](Documentation/assets/contact_sheets/d3_comparison_contact_sheet.jpg)
- [d4 original vs processed](Documentation/assets/contact_sheets/d4_comparison_contact_sheet.jpg)

### Individual representative frames

- Original frames: `Documentation/assets/result_frames/input/<video>/`
- Processed frames: `Documentation/assets/result_frames/processed/<video>/`
- Paired comparisons: `Documentation/assets/result_frames/comparisons/<video>/`

The extraction script samples representative positions through each video. These are illustrative frames, not exhaustive evaluation samples. Select and retain genuine frames showing:
1. a verified helmet and green status outside the ROI;
2. a person inside the ROI and red status;
3. a no-helmet or unverified case and red status;
4. a difficult/occluded helmet case treated conservatively.

### Earlier visual-review assets (if copied into the repository)

The project review archive also contains per-video contact sheets and review images. If retained under `Documentation/assets/review/`, useful examples include:

- `d1_contact_sheet.webp`, `d2_contact_sheet.webp`, `d3_contact_sheet.webp`, `d4_contact_sheet.webp`
- `d1_person_safety_review.webp`, `d2_person_safety_review.webp`, `d3_person_safety_review.webp`, `d4_person_safety_review.webp`
- `d1_model_comparison.webp`, `d2_model_comparison.webp`, `d3_model_comparison.webp`, `d4_model_comparison.webp`
- `d4_factory_review.webp` and `d4_helmet_review.webp` for reviewing ambiguous head-covering cases.

Only include these if the actual files are copied into the repository. Do not leave broken image links in a submitted README.

## 7. Project structure and important files

The current working copy has been developed with a partially reorganized layout. The intended final layout is:

```text
Human_PPE_Safety_Alert/
│
├── README.md
├── run.py                              # Optional project-level master runner
├── .venv/                              # Local environment; exclude from submission ZIP
│
├── VSCode/
│   ├── run.py                          # Main YOLO video-processing application
│   ├── requirements.txt
│   ├── models/
│   │   ├── construction_ppe_yolo26n_best.pt
│   │   ├── best.pt                     # Retained checkpoint; not automatically selected
│   │   └── factory_ppe_specialist_v1.pt # Historical comparison checkpoint
│   ├── config/                         # Application configuration, if copied here
│   ├── input_videos/
│   │   ├── d1.mp4
│   │   ├── d2.mp4
│   │   ├── d3.mp4
│   │   └── d4.mp4
│   ├── outputs/                        # Previous run; preserve
│   └── outputs_rerun_<timestamp>/      # New isolated run
│
├── config/
│   └── roi_config_normalized.json
│
├── models/                             # Original checkpoint copies; preserve until verified
│
├── input_videos/                       # Original source copies; preserve until verified
│
├── outputs/                            # Earlier output location; preserve until verified
│
├── Kaggle/
│   ├── notebooks/
│   │   └── assessment.ipynb
│   └── model_evaluation/
│       └── Complete_Model_Evaluation_Results/
│
└── Documentation/
    ├── scripts/
    │   ├── preflight_check.py
    │   ├── validate_roi.py
    │   ├── extract_evidence_frames.py
    │   ├── audit_safety_results.py
    │   ├── benchmark_performance.py
    │   └── generate_project_report.py
    ├── assets/
    │   ├── model_metrics/
    │   ├── roi_previews/
    │   ├── result_frames/
    │   └── contact_sheets/
    ├── reports/
    └── FRAME_EVIDENCE_INDEX.md
```

The folder tree above documents the intended organization. Because the working directory has contained both root-level and `VSCode/` copies during development, verify the actual file locations before removing duplicate folders. Keep the original and rerun output folders separate.

### Important direct links

- [Main application](VSCode/run.py)
- [Selected model checkpoint](VSCode/models/construction_ppe_yolo26n_best.pt)
- [ROI configuration](config/roi_config_normalized.json)
- [Application dependencies](VSCode/requirements.txt)
- [Kaggle notebook](Kaggle/notebooks/assessment.ipynb)
- [Model evaluation export](Kaggle/model_evaluation/Complete_Model_Evaluation_Results/)
- [Frame evidence index](Documentation/FRAME_EVIDENCE_INDEX.md)
- [Safety audit JSON](VSCode/outputs/reports/safety_audit_report.json)
- [Video decode benchmark CSV](VSCode/outputs/reports/video_performance_benchmark.csv)

## 8. How to run the project

### A. Requirements

- Windows 10/11 or a compatible Python environment
- Python 3.11 recommended
- Dependencies listed in `VSCode/requirements.txt`
- Selected checkpoint: `VSCode/models/construction_ppe_yolo26n_best.pt`
- Four source MP4 videos

### B. Open the project

Open the project root folder in VS Code. The active detector is `VSCode/run.py`. The root-level `run.py`, if present, is a project orchestrator; do not confuse it with the detector entry point.

### C. Create and activate the virtual environment (first setup only)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r VSCode\requirements.txt
```

If your existing `.venv` is already installed and working, activate it instead of recreating it.

### D. Verify the project before processing

```powershell
python Documentation\scripts\preflight_check.py
python Documentation\scripts\validate_roi.py
```

Resolve any failed preflight checks before running inference. Confirm that all four ROI preview images look correct.

### E. Run the detector

Run from the project root:

```powershell
python VSCode\run.py
```

The revised rerun application uses the selected checkpoint, the four videos in `VSCode/input_videos/`, and the ROI configuration at the project root. It writes a separate timestamped rerun output directory so earlier outputs remain unchanged. Check the application's `--help` if you need to inspect its supported command-line options.

### F. Generate visual evidence and validation reports

After the detection run:

```powershell
python Documentation\scripts\extract_evidence_frames.py
python Documentation\scripts\audit_safety_results.py
python Documentation\scripts\benchmark_performance.py
```

If the event audit says no CSV files were found, inspect the event CSV location and update the audit's search path to the actual rerun output directory. Do not interpret a missing CSV as a passing audit.

### G. Review the outputs

Inspect:
- the four annotated MP4s;
- the four event CSVs;
- the video summary CSV;
- the ROI preview images;
- the input/output contact sheets;
- the safety audit report;
- the performance benchmark.

Only report metrics that are present in the corresponding generated files. Do not replace rerun results with historical figures.

## 9. Validation and supporting utilities

| Script | Purpose | Output |
|---|---|---|
| `preflight_check.py` | Checks app, inputs, model, ROI and Python dependencies | Terminal pass/fail checklist |
| `validate_roi.py` | Validates normalized polygons and creates previews | `Documentation/assets/roi_previews/` |
| `extract_evidence_frames.py` | Extracts representative input/output frames and contact sheets | `Documentation/assets/result_frames/`, `contact_sheets/` |
| `audit_safety_results.py` | Checks event status consistency and potential green conflicts | `safety_audit_report.json` |
| `benchmark_performance.py` | Measures video decode throughput and frame integrity | `video_performance_benchmark.csv/.json` |
| `generate_project_report.py` | Intended consolidated report generator | Add when script is present and tested |

Automated consistency checks do not establish detection accuracy. No site-video precision, recall, mAP, helmet accuracy or ROI accuracy is claimed without independently labelled ground truth.

## 10. Limitations

1. **No independent ground truth for the four site videos:** site-specific person precision/recall, helmet accuracy, ROI accuracy and F1 are not available.
2. **Missed detections remain possible:** small, distant, occluded, blurred or overlapping workers can be missed.
3. **Helmet association is geometric:** crowding, camera angle, head coverings and occlusion can cause uncertainty.
4. **Conservative red status:** `RED_UNVERIFIED` can include a person who is actually wearing a helmet but whose helmet was not positively detected and associated.
5. **ROI calibration is camera-specific:** camera movement, zoom or changed framing requires ROI recalibration.
6. **Tracking IDs are temporary:** ByteTrack IDs can change after occlusion or missed detections; they are not identity recognition.
7. **Performance qualification:** historical CPU processing was 5.56–7.52 FPS. The later decode benchmark measured file decoding only. Neither proves guaranteed real-time inference.
8. **Not certified safety equipment:** this prototype must not replace trained safety personnel, certified systems, physical safeguards or site procedures.

## 11. Dataset

The supplied construction-site video dataset is available from:

[Open the provided Google Drive dataset](https://drive.google.com/drive/folders/10VYsnFzqPwBv6xbJ-CQV5SIGVymiNCkh?usp=drive_link)

Expected source filenames:

- `d1.mp4`
- `d2.mp4`
- `d3.mp4`
- `d4.mp4`

Place them in `VSCode/input_videos/` before running the application.

---

## Project conclusion

The project implements the requested recorded-video workflow: person detection, helmet/no-helmet evidence association, per-video critical ROI monitoring, ByteTrack tracking, conservative green/red visual alerts, annotated MP4 export and event logging. The supplied four videos have been processed in a previous local run, and supporting ROI, preflight and decode-integrity checks have been exercised.

The project should be described as a **working prototype that implements the required functional pipeline**, with near-real-time performance only partially demonstrated on CPU. Site-video detection accuracy has not been independently measured. The latest isolated rerun must be reviewed and its own outputs audited before its results are treated as final submission evidence.
