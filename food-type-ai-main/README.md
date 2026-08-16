# AI Food Image Classifier — Fresh/Whole vs Processed

This compact Computer Vision and Machine Learning portfolio project demonstrates a complete end-to-end image classification workflow: image input → preprocessing → MobileNetV2 inference → classification → FastAPI → interactive web dashboard. It uses **PyTorch**, **transfer learning**, and a pretrained **MobileNetV2** model to classify food images as **Fresh/Whole** or **Processed** for a small demo application.

**Author:** Azamjon (Alex) Saydahbarov · Full Stack + AI · Seoul  
**Stack:** Python · PyTorch · MobileNetV2 · Transfer Learning · FastAPI · Computer Vision

---

## Features

- Food image upload and preprocessing for model inference
- Fresh/Whole vs Processed binary image classification
- Confidence/probability scores for each prediction
- Transfer learning with MobileNetV2 (ImageNet pretrained)
- Training metrics: loss curves, validation accuracy, confusion matrix
- Live web UI: drag-and-drop upload, sample gallery, confidence meter, inference time
- FastAPI inference endpoint and demo dashboard
- Portfolio-ready slides (1920×1080 PNG) in `portfolio_slides/`

---

## Quick start — Live UI

```bash
# 1) install deps
pip install -r requirements.txt

# 2) run dashboard (uses trained weights in outputs_clean/)
python app.py
```

Open: [http://127.0.0.1:7860](http://127.0.0.1:7860)

Upload any food photo, or click a sample image. The model returns:

- predicted class (Fresh/Whole Food / Processed Food)
- confidence %
- class probability bar
- inference time (ms)

> Note: this is **classification**, not YOLO object detection. The whole image is assigned to one class (no bounding boxes).

---

## Project structure

```text
.
├── app.py                      # FastAPI live dashboard
├── ui/index.html               # Dark portfolio UI
├── run_lorem_clean.py          # Clean training pipeline (recommended)
├── run_pipeline.py             # Earlier full pipeline
├── run_curated_clean.py        # Curated download variant
├── run_food101_clean.py        # Food-101 based variant
├── make_portfolio_slide_pack.py
├── make_portfolio_ui_slide.py
├── export_slide_images.py
├── dataset_clean/              # Clean labeled samples
│   ├── organic/
│   └── processed/
├── outputs_clean/
│   ├── organic_vs_processed_clean.pt
│   └── classification_report.txt
├── screenshots_clean/          # Training / eval visuals
├── portfolio_slides/           # Ready PNG slides for Canva
└── docs/                       # Extra documentation
```

---

## Train the model

Recommended clean pipeline:

```bash
python run_lorem_clean.py
```

This will:

1. Download labeled food images into `dataset_clean/`
2. Fine-tune MobileNetV2
3. Save best weights to `outputs_clean/organic_vs_processed_clean.pt`
4. Export charts/screenshots to `screenshots_clean/`

Other scripts:

| Script | Purpose |
|--------|---------|
| `run_lorem_clean.py` | Clean LoremFlickr pipeline (used for final demo) |
| `run_curated_clean.py` | Curated keyword download variant |
| `run_food101_clean.py` | Food-101 subset variant |
| `run_pipeline.py` | Early Bing/noisy pipeline (kept for history) |

---

## Model details

| Item | Value |
|------|--------|
| Backbone | MobileNetV2 |
| Task | Binary image classification |
| Classes | `organic`, `processed` (historical internal class IDs) |
| Public-facing labels | Fresh/Whole vs Processed |
| Input size | 224×224 |
| Framework | PyTorch + torchvision |
| Loss | CrossEntropy |
| Optimizer | Adam |
| Augmentation | flip, color jitter, resize |
| Normalization | ImageNet mean/std |
| Device | CUDA if available, else CPU |

This project is a small portfolio demo of a MobileNetV2-based binary image classifier. The model internally uses the historical class names `organic` and `processed`, but the public-facing interpretation for this project is **Fresh/Whole Food** vs **Processed Food** rather than organic certification or farming status.

The model achieved 100% accuracy on the held-out validation split used in this project. Because the dataset and validation set are small, this result should not be interpreted as production-level generalization.

Checkpoint format (`outputs_clean/organic_vs_processed_clean.pt`):

```python
{
  "model_state": ...,
  "classes": ["organic", "processed"],
  "val_acc": ...
}
```

---

## API

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Dashboard UI |
| GET | `/api/health` | Model / device status |
| POST | `/api/predict` | Upload image → prediction JSON |
| GET | `/api/samples` | List sample images |
| GET | `/api/sample/{label}/{name}` | Serve sample file |

Example predict response:

```json
{
  "label": "organic",
  "label_display": "Fresh/Whole Food",
  "confidence": 98.5,
  "probs": { "organic": 98.5, "processed": 1.5 },
  "inference_ms": 27.3,
  "model": "MobileNetV2",
  "device": "cuda",
  "val_acc": 100.0,
  "insight": "Looks like fresh / whole food - fruits, vegetables, or lightly prepared meals."
}
```

The frontend sends an uploaded image to the FastAPI app, which loads the trained PyTorch MobileNetV2 model and returns the predicted class, confidence, and probability distribution. This is an AI / computer vision inference flow, not an OpenAI, Gemini, Claude, or LLM integration.

---

## Portfolio slides

Ready-to-use 1920×1080 PNGs:

`portfolio_slides/`

Suggested Canva order:

1. `01_cover.png`
2. `02_introduction.png`
3. `03_how_it_works.png`
4. `04_dataset.png`
5. `05_training.png`
6. `06_evaluation.png`
7. `07_inference.png`
8. `08_demo.png`
9. `09_ui_showcase.png`
10. `10_live_ui_organic.png`
11. `11_live_ui_processed.png`
12. `12_tech_takeaways.png`
13. `13_closing.png`

Regenerate slides:

```bash
python make_portfolio_slide_pack.py
```

---

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — system design
- [docs/TRAINING.md](docs/TRAINING.md) — dataset & training notes
- [docs/UI.md](docs/UI.md) — dashboard usage

---

## Limitations

This project is a compact portfolio demonstration built on a small curated dataset and a small held-out validation set. The reported validation accuracy reflects performance on that limited split and should not be interpreted as production-level generalization. The dataset and class definition are intentionally simple and suitable for demonstrating core Computer Vision and ML workflow skills rather than building a large-scale deployed vision system.

---

## License

Personal portfolio project. Feel free to fork for learning.
