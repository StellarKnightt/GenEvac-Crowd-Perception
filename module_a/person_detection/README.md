# Module A: Person Detection

## 1. Objective

Develop a person-detection system capable of detecting individuals in crowded environments using YOLOv8n. The detector will provide person bounding boxes for subsequent crowd-density estimation and crowd-risk analysis.

## 2. Dataset: CrowdHuman

CrowdHuman was used to fine-tune the pretrained YOLOv8n model.

| Dataset split |     Images | Valid person annotations |
| ------------- | ---------: | -----------------------: |
| Training      |     15,000 |                  339,565 |
| Validation    |      4,370 |                   99,481 |
| **Total**     | **19,370** |              **439,046** |

Dataset preparation included:

- Extracting and verifying image archives.
- Auditing CrowdHuman annotations.
- Selecting full-body bounding boxes (`fbox`) for person detection.
- Excluding non-person and ignored annotations.
- Clipping bounding boxes to image boundaries.
- Converting annotations into YOLO format.
- Independently validating converted labels.

All 19,370 images received corresponding YOLO label files, and the label verification reported zero invalid bounding boxes.

## 3. Model Training

Base model: YOLOv8n pretrained on COCO.

Training configuration:

| Parameter               | Value               |
| ----------------------- | ------------------- |
| Epochs                  | 50                  |
| Image size              | 640 × 640           |
| Batch size              | 4                   |
| Device                  | NVIDIA RTX 4050 GPU |
| Maximum detections      | 500                 |
| Early stopping patience | 15                  |
| Close mosaic            | 10                  |
| Dataset                 | CrowdHuman          |

Training completed successfully after approximately 4.77 hours.

The best checkpoint was selected from the training run.

## 4. Pretrained vs Fine-tuned Evaluation

Both models were evaluated on the same CrowdHuman validation split using image size 640 and maximum detections 500.

| Metric    | Pretrained YOLOv8n | Fine-tuned YOLOv8n |
| --------- | -----------------: | -----------------: |
| Precision |              0.655 |              0.855 |
| Recall    |              0.446 |              0.718 |
| mAP@50    |              0.511 |              0.830 |
| mAP@50-95 |              0.251 |              0.514 |

The fine-tuned model achieved substantial improvements across all four evaluation metrics.

## 5. Real-world Video Evaluation

Both models were tested using identical detection settings:

- Confidence threshold: 0.25
- Image size: 640
- Maximum detections: 500
- Detection class: Person (COCO class 0)

### 5.1 Mall video

Video: `data/raw/sample_videos/people-mall.mp4`

| Metric                   | Pretrained | Fine-tuned |
| ------------------------ | ---------: | ---------: |
| Frames                   |        135 |        135 |
| Average detections/frame |       9.11 |     155.13 |
| Maximum detections/frame |         14 |        170 |
| Total detections         |      1,230 |     20,942 |

Visual inspection showed that the fine-tuned model detected people throughout the mall scene, while the pretrained model detected only a small number.

### 5.2 Street video

Video: `data/raw/sample_videos/people-1.mp4`

| Metric                   | Pretrained | Fine-tuned |
| ------------------------ | ---------: | ---------: |
| Frames                   |        341 |        341 |
| Average detections/frame |      30.71 |      37.01 |
| Maximum detections/frame |         41 |         44 |
| Total detections         |     10,473 |     12,619 |

Visual inspection also indicated better person detection with the fine-tuned model.

**Evaluation limitation:** These videos do not have ground-truth bounding-box annotations. Therefore, their detection counts and visual inspections provide qualitative evidence, not formal accuracy measurements. More detections do not necessarily mean more correctly detected people.

## 6. Selected Model

The fine-tuned YOLOv8n checkpoint was selected as the person detector for Module A.

Stable model location:

`models/person_detector_crowdhuman_yolov8n.pt`

Checkpoint size: approximately 6.19 MB.

Original training checkpoint:

`runs/detect/crowdhuman_finetune/weights/best.pt`

## 7. Outputs

The implementation and evaluation outputs include:

- `module_a/person_detection/detect_people.py`
- `module_a/person_detection/detect_people_video.py`
- `module_a/person_detection/track_people_video.py`
- `module_a/person_detection/validate_video_detections.py`
- `models/person_detector_crowdhuman_yolov8n.pt`
- `runs/detect/crowdhuman_finetune/results.csv`
- `runs/detect/crowdhuman_finetune/results.png`
- `runs/detect/module_a/model_comparison/comparison_results.json`
- Annotated mall and street comparison videos.

## 8. Conclusion

CrowdHuman fine-tuning substantially improved YOLOv8n person-detection performance on the CrowdHuman validation dataset. Visual testing on mall and street footage also showed improved detection compared with the pretrained baseline.

The fine-tuned checkpoint is selected for subsequent Module A development, particularly crowd-density estimation.

Future evaluation should include additional independent videos and, where possible, ground-truth annotations to assess real-world detection accuracy.
