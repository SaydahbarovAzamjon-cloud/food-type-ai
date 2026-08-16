"""
Fresh/Whole vs Processed Food classifier
- Downloads image datasets
- Fine-tunes MobileNetV2
- Saves portfolio-ready screenshots
"""

from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from bing_image_downloader import downloader
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
RAW = ROOT / "raw_downloads"
OUTPUTS = ROOT / "outputs"
SHOTS = ROOT / "screenshots"
MODEL_PATH = OUTPUTS / "organic_vs_processed_mobilenet.pt"

CLASSES = ["organic", "processed"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# Query sets keep classes visually distinct for portfolio demos
QUERIES = {
    "organic": [
        "fresh organic vegetables",
        "organic fresh fruits bowl",
        "farm fresh salad greens",
        "organic apple tomato cucumber",
        "fresh produce market vegetables",
    ],
    "processed": [
        "packaged potato chips snacks",
        "processed fast food burger fries",
        "canned soda soft drink",
        "instant noodles packaged food",
        "candy chocolate packaged snacks",
    ],
}

IMAGES_PER_QUERY = 25
SEED = 42
EPOCHS = 8
BATCH_SIZE = 16
LR = 1e-3


def setup_dirs() -> None:
    for p in [DATASET, RAW, OUTPUTS, SHOTS]:
        p.mkdir(parents=True, exist_ok=True)
    for c in CLASSES:
        (DATASET / c).mkdir(parents=True, exist_ok=True)


def download_datasets() -> None:
    print("=== Downloading datasets ===")
    for label, queries in QUERIES.items():
        for q in queries:
            out_dir = RAW / label
            out_dir.mkdir(parents=True, exist_ok=True)
            print(f"[{label}] {q}")
            try:
                downloader.download(
                    q,
                    limit=IMAGES_PER_QUERY,
                    output_dir=str(out_dir),
                    adult_filter_off=True,
                    force_replace=False,
                    timeout=30,
                    verbose=False,
                )
            except Exception as e:
                print(f"  warn: {e}")

    # Flatten into dataset/organic and dataset/processed
    for label in CLASSES:
        target = DATASET / label
        count = 0
        src_root = RAW / label
        if not src_root.exists():
            continue
        for img in src_root.rglob("*"):
            if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                continue
            try:
                with Image.open(img) as im:
                    im = im.convert("RGB")
                    dest = target / f"{label}_{count:04d}.jpg"
                    im.save(dest, quality=90)
                    count += 1
            except Exception:
                continue
        print(f"{label}: {count} usable images")


def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.convert("RGB")
        return True
    except Exception:
        return False


class FoodBinaryDataset(Dataset):
    def __init__(self, items, transform=None):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        try:
            image = Image.open(path).convert("RGB")
        except (UnidentifiedImageError, OSError):
            return self.__getitem__((idx + 1) % len(self.items))
        if self.transform:
            image = self.transform(image)
        return image, label


def collect_split(val_ratio: float = 0.2):
    items = []
    for label in CLASSES:
        files = [
            p
            for p in (DATASET / label).glob("*.jpg")
            if is_valid_image(p)
        ]
        for p in files:
            items.append((p, CLASS_TO_IDX[label]))
    random.Random(SEED).shuffle(items)
    if len(items) < 20:
        raise RuntimeError(f"Not enough images: {len(items)}. Download failed?")
    split = int((1 - val_ratio) * len(items))
    return items[:split], items[split:]


def get_transforms():
    train_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.15, 0.15, 0.1, 0.05),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    return train_tf, val_tf


def build_model(device):
    weights = MobileNet_V2_Weights.DEFAULT
    model = mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASSES))
    return model.to(device)


def train():
    print("=== Training ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    train_items, val_items = collect_split()
    train_tf, val_tf = get_transforms()
    train_ds = FoodBinaryDataset(train_items, train_tf)
    val_ds = FoodBinaryDataset(val_items, val_tf)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = build_model(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        train_loss = running / len(train_ds)

        model.eval()
        correct = 0
        total = 0
        val_running = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                loss = criterion(out, y)
                val_running += loss.item() * x.size(0)
                pred = out.argmax(1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        val_loss = val_running / max(len(val_ds), 1)
        val_acc = correct / max(total, 1)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.3f}")
        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "classes": CLASSES,
                    "val_acc": best_acc,
                },
                MODEL_PATH,
            )

    with open(OUTPUTS / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return model, history, train_items, val_items, device


def evaluate_and_screenshots(model, history, val_items, device):
    print("=== Generating screenshots ===")
    _, val_tf = get_transforms()
    val_ds = FoodBinaryDataset(val_items, val_tf)
    loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # 1) Training curves
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), facecolor="#F5F7FB")
    epochs = range(1, len(history["train_loss"]) + 1)
    ax[0].plot(epochs, history["train_loss"], color="#1E4FD6", marker="o", label="Train loss")
    ax[0].plot(epochs, history["val_loss"], color="#E67E22", marker="o", label="Val loss")
    ax[0].set_title("Fresh/Whole vs Processed — Loss", fontsize=13, color="#0F1B33")
    ax[0].set_xlabel("Epoch")
    ax[0].legend()
    ax[0].grid(alpha=0.25)
    ax[1].plot(epochs, [a * 100 for a in history["val_acc"]], color="#16A085", marker="o")
    ax[1].set_title("Validation Accuracy (%)", fontsize=13, color="#0F1B33")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylim(0, 100)
    ax[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(SHOTS / "01_training_curves.png", dpi=160)
    plt.close(fig)

    # Predictions for metrics + grid
    model.eval()
    y_true, y_pred = [], []
    sample_imgs, sample_true, sample_pred, sample_conf = [], [], [], []
    with torch.no_grad():
        for (path, label), (x, y) in zip(val_items, DataLoader(val_ds, batch_size=1)):
            x = x.to(device)
            out = model(x)
            prob = torch.softmax(out, dim=1)[0]
            pred = int(prob.argmax().item())
            conf = float(prob[pred].item())
            y_true.append(label)
            y_pred.append(pred)
            if len(sample_imgs) < 12:
                sample_imgs.append(path)
                sample_true.append(CLASSES[label])
                sample_pred.append(CLASSES[pred])
                sample_conf.append(conf)

    report = classification_report(y_true, y_pred, target_names=CLASSES, digits=3)
    (OUTPUTS / "classification_report.txt").write_text(report, encoding="utf-8")
    print(report)

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6.5, 5.5), facecolor="#F5F7FB")
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], CLASSES)
    ax.set_yticks([0, 1], CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix — Fresh/Whole vs Processed", color="#0F1B33")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16, color="#0F1B33")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(SHOTS / "02_confusion_matrix.png", dpi=160)
    plt.close(fig)

    # 2) Prediction grid
    n = min(12, len(sample_imgs))
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.6 * rows), facecolor="#F5F7FB")
    axes = np.array(axes).reshape(-1)
    for i in range(rows * cols):
        ax = axes[i]
        ax.axis("off")
        if i >= n:
            continue
        img = Image.open(sample_imgs[i]).convert("RGB")
        ax.imshow(img)
        ok = sample_true[i] == sample_pred[i]
        color = "#16A085" if ok else "#C0392B"
        ax.set_title(
            f"True: {sample_true[i]}\nPred: {sample_pred[i]} ({sample_conf[i]*100:.1f}%)",
            fontsize=10,
            color=color,
        )
    fig.suptitle("Inference Samples — Fresh/Whole vs Processed Food", fontsize=15, color="#0F1B33", y=0.995)
    fig.tight_layout()
    fig.savefig(SHOTS / "03_prediction_grid.png", dpi=160)
    plt.close(fig)

    # 3) Side-by-side demo cards
    organic_ex = next((p for p, y in val_items if y == 0), None)
    processed_ex = next((p for p, y in val_items if y == 1), None)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), facecolor="#F5F7FB")
    for ax, path, expected in [
        (axes[0], organic_ex, "organic"),
        (axes[1], processed_ex, "processed"),
    ]:
        if path is None:
            continue
        img = Image.open(path).convert("RGB")
        x = val_tf(img).unsqueeze(0).to(device)
        with torch.no_grad():
            prob = torch.softmax(model(x), dim=1)[0]
            pred = int(prob.argmax().item())
            conf = float(prob[pred].item())
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(
            f"{CLASSES[pred].upper()} FOOD\nconfidence {conf*100:.1f}%",
            fontsize=14,
            color="#1E4FD6",
            fontweight="bold",
        )
    fig.suptitle("Portfolio Demo — Food Type Classification", fontsize=16, color="#0F1B33")
    fig.tight_layout()
    fig.savefig(SHOTS / "04_portfolio_demo.png", dpi=170)
    plt.close(fig)

    # 4) Class collage
    fig, axes = plt.subplots(2, 5, figsize=(14, 6), facecolor="#F5F7FB")
    for row, label in enumerate(CLASSES):
        files = list((DATASET / label).glob("*.jpg"))[:5]
        for col in range(5):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(files):
                ax.imshow(Image.open(files[col]).convert("RGB"))
            if col == 0:
                ax.set_ylabel(label.upper(), fontsize=12, color="#1E4FD6", fontweight="bold")
    fig.suptitle("Dataset Preview — Fresh/Whole vs Processed", fontsize=15, color="#0F1B33")
    fig.tight_layout()
    fig.savefig(SHOTS / "05_dataset_preview.png", dpi=160)
    plt.close(fig)

    print("Screenshots saved to:", SHOTS)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    setup_dirs()

    organic_count = len(list((DATASET / "organic").glob("*.jpg")))
    processed_count = len(list((DATASET / "processed").glob("*.jpg")))
    if organic_count < 30 or processed_count < 30:
        download_datasets()
    else:
        print(f"Using existing dataset: organic={organic_count}, processed={processed_count}")

    model, history, train_items, val_items, device = train()
    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    evaluate_and_screenshots(model, history, val_items, device)
    print("DONE")
    print("Model:", MODEL_PATH)
    print("Screenshots:", SHOTS)


if __name__ == "__main__":
    main()
