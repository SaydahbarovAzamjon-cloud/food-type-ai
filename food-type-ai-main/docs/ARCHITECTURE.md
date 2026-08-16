# Architecture

## Overview

```text
Image Input (upload / sample)
        │
        ▼
  Preprocess 224x224 + ImageNet normalize
        │
        ▼
  MobileNetV2 (fine-tuned head, 2 classes)
        │
        ▼
  Softmax → Fresh/Whole / Processed + confidence
        │
        ▼
  FastAPI JSON → Dark Dashboard UI
```

## Components

### 1. Training pipeline (`run_lorem_clean.py`)

- Collects labeled food images into `dataset_clean/{organic,processed}`
- Builds train/val split
- Fine-tunes MobileNetV2 classifier head
- Saves best checkpoint by validation accuracy
- Exports evaluation visuals

### 2. Inference service (`app.py`)

- Loads checkpoint once at startup
- Accepts uploaded images via `POST /api/predict`
- Returns label, probabilities, inference time, device

### 3. Frontend (`ui/index.html`)

- Dark recruiter-ready dashboard
- Drag-and-drop upload
- Sample gallery from `dataset_clean`
- Confidence ring + probability meter
- Workflow strip for portfolio storytelling

## Why this design

- Compact model (MobileNetV2) → fast demos on laptop GPU
- Binary task is easy to explain in interviews
- UI layer makes the ML work feel product-ready, not only notebooks
