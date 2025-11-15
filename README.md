# Computer Vision Model Testing

Comparative analysis and benchmarking of computer vision models for indoor object detection and depth estimation.

## Overview

This repository contains Jupyter notebooks testing three different computer vision approaches for detecting indoor objects (air-grills, dishwashers, fans, and sinks) and estimating depth maps from images.

## Models Tested

### 1. YOLO (You Only Look Once)
- **Notebook**: `yolo-model-testing.ipynb`
- **Model**: YOLOv8x (Ultralytics)
- **Task**: Object detection with bounding boxes
- **Classes**: 4 (air-grill, dishwasher, fan, sink)

### 2. Detectron2 (Facebook AI)
- **Notebook**: `detectron-model-testing.ipynb`
- **Models**:
  - Faster R-CNN (R-50-FPN)
  - Mask R-CNN (R-50-FPN)
- **Task**: Object detection and instance segmentation
- **Classes**: 4 (air-grill, dishwasher, fan, sink)

### 3. MiDaS (Depth Estimation)
- **Notebook**: `midas-model-testing.ipynb`
- **Models**: MiDaS_small, DPT_Hybrid, DPT_Large
- **Task**: Monocular depth estimation
- **Output**: Relative depth maps

## Dataset

- **Format**: COCO and YOLO annotation formats
- **Classes**:
  - air-grill
  - dishwasher
  - fan
  - sink
- **Splits**: Train, validation, and test sets

## Key Findings

### YOLO
- Fast inference speed (real-time capable)
- Good accuracy on well-represented classes
- Requires proper class balancing for optimal performance
- Fine-tuning significantly improves confidence scores

### Detectron2
- Slower than YOLO but more accurate
- Mask R-CNN provides instance segmentation masks
- Better for precise localization
- Requires more computational resources

### MiDaS
- Produces high-quality relative depth maps
- Model size/speed tradeoff:
  - **MiDaS_small**: Fastest, lower accuracy
  - **DPT_Hybrid**: Balanced
  - **DPT_Large**: Best accuracy, slower
- Suitable for indoor scene understanding

## Requirements

```bash
# YOLO dependencies
pip install ultralytics opencv-python numpy torch

# Detectron2 dependencies
pip install opencv-python
pip install git+https://github.com/facebookresearch/detectron2.git

# MiDaS dependencies
pip install torch torchvision opencv-python matplotlib numpy pillow timm
```

## Usage

### YOLO Training
```python
from ultralytics import YOLO

model = YOLO('yolov8x.pt')
results = model.train(
    data='data.yaml',
    epochs=200,
    imgsz=1280,
    batch=2
)
```

### Detectron2 Training
```python
from detectron2.engine import DefaultTrainer
from detectron2.config import get_cfg

cfg = get_cfg()
cfg.merge_from_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml")
cfg.MODEL.ROI_HEADS.NUM_CLASSES = 4
trainer = DefaultTrainer(cfg)
trainer.train()
```

### MiDaS Inference
```python
import torch

model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
model.eval()

# Run inference on image
depth_map = model(input_image)
```

## Performance Metrics

### Object Detection
- **mAP50**: Mean Average Precision at IoU=0.50
- **mAP50-95**: Mean Average Precision at IoU=0.50:0.95
- **Precision/Recall**: Per-class performance

### Depth Estimation
- **Abs Rel**: Absolute Relative Error
- **RMSE**: Root Mean Square Error
- **δ < 1.25**: Threshold accuracy metrics

## Project Structure

```
.
├── yolo-model-testing.ipynb       # YOLO object detection experiments
├── detectron-model-testing.ipynb  # Detectron2 detection/segmentation
├── midas-model-testing.ipynb      # MiDaS depth estimation
└── README.md                      # This file
```

## Results Highlights

- YOLO achieved fastest inference times (suitable for real-time applications)
- Mask R-CNN provided the most detailed object segmentation
- MiDaS depth estimation works well for indoor scenes with proper model selection
- Fine-tuning on domain-specific data significantly improves performance

## Hardware Requirements

- **GPU**: CUDA-capable GPU recommended (tested on Tesla T4)
- **RAM**: Minimum 8GB, 16GB+ recommended for training
- **Storage**: ~5GB for models and datasets

## License

See individual model repositories for licensing:
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [Detectron2](https://github.com/facebookresearch/detectron2)
- [MiDaS](https://github.com/isl-org/MiDaS)

## Acknowledgments

- Ultralytics for YOLO implementation
- Facebook AI Research for Detectron2
- Intel ISL for MiDaS depth estimation
