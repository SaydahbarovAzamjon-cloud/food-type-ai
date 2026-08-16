"""AI Food Image Classifier — Fresh/Whole vs Processed portfolio dashboard UI."""

from __future__ import annotations

import io
import time
from pathlib import Path

import torch
import torch.nn as nn
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from PIL import Image
from torchvision import transforms
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "outputs_clean" / "organic_vs_processed_clean.pt"
SAMPLES = ROOT / "dataset_clean"
STATIC = ROOT / "ui"
CLASSES = ["organic", "processed"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TF = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)

app = FastAPI(title="AI Food Image Classifier — Fresh/Whole vs Processed")
_model = None
_classes = CLASSES
_val_acc = None


def load_model():
    global _model, _classes, _val_acc
    if _model is not None:
        return _model
    model = mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, 2)
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    _classes = ckpt.get("classes", CLASSES)
    _val_acc = ckpt.get("val_acc")
    model.to(DEVICE)
    model.eval()
    _model = model
    return model


def predict_image(img: Image.Image) -> dict:
    model = load_model()
    t0 = time.perf_counter()
    x = TF(img.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
    ms = (time.perf_counter() - t0) * 1000
    idx = int(probs.argmax().item())
    label = _classes[idx]
    conf = float(probs[idx].item())
    return {
        "label": label,
        "label_display": "Fresh/Whole Food" if label == "organic" else "Processed Food",
        "confidence": round(conf * 100, 1),
        "probs": {
            "organic": round(float(probs[0].item()) * 100, 1),
            "processed": round(float(probs[1].item()) * 100, 1),
        },
        "inference_ms": round(ms, 1),
        "model": "MobileNetV2",
        "device": str(DEVICE),
        "val_acc": round(float(_val_acc) * 100, 1) if _val_acc is not None else None,
        "insight": (
            "Looks like fresh / whole food — fruits, vegetables, or lightly prepared meals."
            if label == "organic"
            else "Looks like processed food — packaged or heavily prepared items."
        ),
    }


@app.on_event("startup")
def startup():
    if MODEL_PATH.exists():
        load_model()


@app.get("/", response_class=HTMLResponse)
def home():
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "model_loaded": _model is not None,
        "model_path": str(MODEL_PATH),
        "device": str(DEVICE),
        "val_acc": _val_acc,
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    result = predict_image(img)
    return JSONResponse(result)


@app.get("/api/samples")
def samples():
    items = []
    for label in CLASSES:
        folder = SAMPLES / label
        if not folder.exists():
            continue
        for p in sorted(folder.glob("*.jpg"))[:4]:
            items.append({"id": p.name, "label": label, "url": f"/api/sample/{label}/{p.name}"})
    return items


@app.get("/api/sample/{label}/{name}")
def sample_file(label: str, name: str):
    path = SAMPLES / label / name
    if not path.exists() or label not in CLASSES:
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(path)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=7860, reload=False)
