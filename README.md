# YOLOv8 & Faster R-CNN Fine-tuning for Autonomous Vehicle Object Detection

Transfer learning pipeline for 2D object detection on the Waymo Open Dataset, comparing YOLOv8 and Faster R-CNN architectures for autonomous driving perception.

## Overview

This project builds an end-to-end computer vision pipeline that:
- Decodes Waymo Open Dataset Parquet files (camera frames + 2D bounding boxes)
- Converts annotations to YOLO and COCO formats
- Fine-tunes COCO-pretrained YOLOv8n, YOLOv8s, and Faster R-CNN (ResNet50-FPN) using head-only transfer learning (frozen backbone)
- Evaluates using standard COCO metrics

**Detection classes:** `person` and `vehicle`

---

## Results

### After Fine-tuning (30 epochs, frozen backbone, head-only)

| Model | mAP@0.50 | mAP@0.50:0.95 | Person mAP@0.50 | Vehicle mAP@0.50 |
|-------|----------|---------------|-----------------|------------------|
| YOLOv8n | 0.338 | 0.173 | 0.215 | 0.461 |
| YOLOv8s | 0.435 | 0.235 | 0.283 | 0.587 |
| Faster R-CNN ResNet50-FPN | 0.518 | 0.269 | — | — |

### YOLOv8 Baseline (COCO pretrained, zero-shot on Waymo)

| Model | mAP@0.50 | mAP@0.50:0.95 |
|-------|----------|---------------|
| YOLOv8n | 0.045 | 0.027 |
| YOLOv8s | 0.074 | 0.045 |

Fine-tuning delivered substantial gains: YOLOv8n improved mAP@0.50 from 0.045 → 0.338 (7.5x), YOLOv8s from 0.074 → 0.435 (5.9x). Vehicle detection consistently outperformed person detection due to class imbalance (~7:1 vehicles:persons) and small-object detection limitations at distance.

---

## Key Design Decisions

- **Segment-based train/val split (80/20):** Frames from the same driving segment share scene context. Splitting by segment (not randomly by frame) prevents data leakage and gives a more honest evaluation.
- **Head-only fine-tuning (frozen backbone):** COCO-pretrained weights already encode strong visual features. Freezing the backbone and training only the detection head is efficient and avoids overfitting on a small dataset.
- **Dual architecture comparison:** YOLOv8 (one-stage, real-time focus) vs Faster R-CNN (two-stage, accuracy focus) provides a direct trade-off analysis relevant to autonomous driving deployment constraints.

## Tech Stack

- Python, PyTorch, Torchvision
- Ultralytics YOLOv8
- OpenCV, NumPy, Pandas
- pycocotools (COCO evaluation)
- Google Colab (GPU runtime — Tesla T4)

## Dataset

[Waymo Open Dataset](https://waymo.com/open/) — requires registration and download from the Waymo portal.

You will need one camera segment in Parquet format:
- `validation_camera_image_<segment_id>.parquet`
- `validation_camera_box_<segment_id>.parquet`

Update `BOX_PATH` and `IMG_PATH` in the notebook's Data Loading section to point to your files.

## Usage

1. Open `YOLOv8_Fine_tune_for_AVs.ipynb` in Google Colab
2. Enable GPU runtime (Runtime → Change runtime type → T4 GPU)
3. Upload your Waymo parquet files and update the paths in Section 2
4. Run all cells in order

## Observations & Limitations

- Small person detection at distance was the primary failure mode (AP small = 0.095 for Faster R-CNN)
- Class imbalance (~7:1 vehicles:persons) reduced person recall across all models
- Training on a single Waymo segment limits generalisation — extending to the full dataset would yield significant mAP improvements
- YOLOv8s outperformed YOLOv8n as expected given the larger backbone, but Faster R-CNN achieved the best overall mAP@0.50 at the cost of inference speed

## Author

Oluwamayowa Samuel Adebambo  
MSc Data Science & AI — Oxford Brookes University  
[LinkedIn](https://linkedin.com/in/) | [GitHub](https://github.com/samadebambo)
