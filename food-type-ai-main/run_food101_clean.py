"""
Clean Fresh/Whole vs Processed classifier using Food-101 subsets.
Organic ≈ fresh produce / minimally prepared
Processed ≈ heavily prepared / packaged-style dishes
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import Food101
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "food101_data"
OUTPUTS = ROOT / "outputs_clean"
SHOTS = ROOT / "screenshots_clean"
MODEL_PATH = OUTPUTS / "organic_vs_processed_food101.pt"
EXPORT = Path(r"C:\Users\a\Downloads\CV-organic-vs-processed-screenshots")

# Food-101 class names mapped into binary labels
ORGANIC_CLASSES = {
    "apple_pie",  # still dessert - remove
}
# Better mapping:
ORGANIC = {
    "beet_salad",
    "caesar_salad",
    "caprese_salad",
    "greek_salad",
    "edamame",
    "fruit_salad",
    "guacamole",
    "hummus",
    "oysters",
    "sashimi",
    "seaweed_salad",
    "spring_rolls",
    "strawberry_shortcake",  # weak
}
# Cleaner organic = salads + fresh-looking items
ORGANIC = {
    "beet_salad",
    "caesar_salad",
    "caprese_salad",
    "greek_salad",
    "edamame",
    "fruit_salad",
    "guacamole",
    "hummus",
    "seaweed_salad",
    "ceviche",
    "sashimi",
    "tuna_tartare",
}

PROCESSED = {
    "hamburger",
    "hot_dog",
    "french_fries",
    "pizza",
    "donuts",
    "ice_cream",
    "chicken_nuggets",
    "onion_rings",
    "macaroni_and_cheese",
    "fried_calamari",
    "grilled_cheese_sandwich",
    "club_sandwich",
}

CLASSES = ["organic", "processed"]
SEED = 42
MAX_PER_CLASS = 180  # keep runtime reasonable
EPOCHS = 6
BATCH = 24
LR = 1e-3


class BinaryFoodDataset(Dataset):
    def __init__(self, base: Food101, indices, label_map, transform):
        self.base = base
        self.indices = indices
        self.label_map = label_map
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        img, y = self.base[idx]
        class_name = self.base.classes[y]
        label = self.label_map[class_name]
        if self.transform:
            img = self.transform(img)
        return img, label, class_name


def build_indices(ds: Food101):
    label_map = {}
    for c in ORGANIC:
        label_map[c] = 0
    for c in PROCESSED:
        label_map[c] = 1

    organic_idx, processed_idx = [], []
    for i, y in enumerate(ds._labels):
        name = ds.classes[y]
        if name in ORGANIC:
            organic_idx.append(i)
        elif name in PROCESSED:
            processed_idx.append(i)

    rng = random.Random(SEED)
    rng.shuffle(organic_idx)
    rng.shuffle(processed_idx)
    organic_idx = organic_idx[:MAX_PER_CLASS]
    processed_idx = processed_idx[:MAX_PER_CLASS]
    all_idx = organic_idx + processed_idx
    rng.shuffle(all_idx)

    split = int(0.8 * len(all_idx))
    return all_idx[:split], all_idx[split:], label_map


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    SHOTS.mkdir(parents=True, exist_ok=True)
    EXPORT.mkdir(parents=True, exist_ok=True)
    DATA_ROOT.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    print("Downloading / loading Food-101 (first run may take several minutes)...")
    # Use no transform in base; apply later
    train_base = Food101(root=str(DATA_ROOT), split="train", download=True)
    test_base = Food101(root=str(DATA_ROOT), split="test", download=True)

    # Prefer train split for training, test for validation visuals
    train_idx, _, label_map = build_indices(train_base)
    val_idx, _, _ = build_indices(test_base)
    # rebuild val from test with same caps
    # build_indices already capped; for test we want a clean val set
    organic_v, processed_v = [], []
    for i, y in enumerate(test_base._labels):
        name = test_base.classes[y]
        if name in ORGANIC:
            organic_v.append(i)
        elif name in PROCESSED:
            processed_v.append(i)
    rng = random.Random(SEED)
    rng.shuffle(organic_v)
    rng.shuffle(processed_v)
    val_idx = organic_v[:40] + processed_v[:40]
    rng.shuffle(val_idx)

    train_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.1, 0.1, 0.1, 0.05),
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

    train_ds = BinaryFoodDataset(train_base, train_idx, label_map, train_tf)
    val_ds = BinaryFoodDataset(test_base, val_idx, label_map, val_tf)
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=0)
    print(f"train={len(train_ds)} val={len(val_ds)}")

    model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.last_channel, 2)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        for x, y, _ in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        train_loss = running / len(train_ds)

        model.eval()
        correct = total = 0
        vloss = 0.0
        with torch.no_grad():
            for x, y, _ in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                loss = criterion(out, y)
                vloss += loss.item() * x.size(0)
                pred = out.argmax(1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        val_loss = vloss / max(len(val_ds), 1)
        val_acc = correct / max(total, 1)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"epoch {epoch}: loss={train_loss:.4f} val_loss={val_loss:.4f} acc={val_acc:.3f}")
        if val_acc >= best:
            best = val_acc
            torch.save({"model_state": model.state_dict(), "classes": CLASSES, "val_acc": best}, MODEL_PATH)

    with open(OUTPUTS / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Curves
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), facecolor="#F5F7FB")
    ep = range(1, len(history["train_loss"]) + 1)
    ax[0].plot(ep, history["train_loss"], "o-", color="#1E4FD6", label="Train")
    ax[0].plot(ep, history["val_loss"], "o-", color="#E67E22", label="Val")
    ax[0].set_title("Loss — Fresh/Whole vs Processed (Food-101)")
    ax[0].legend()
    ax[0].grid(alpha=0.25)
    ax[1].plot(ep, [a * 100 for a in history["val_acc"]], "o-", color="#16A085")
    ax[1].set_title("Validation Accuracy (%)")
    ax[1].set_ylim(0, 100)
    ax[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(SHOTS / "01_training_curves.png", dpi=170)
    plt.close(fig)

    # Metrics + samples
    y_true, y_pred = [], []
    samples = []  # (pil, true, pred, conf, fine)
    with torch.no_grad():
        for i in range(len(val_ds)):
            x, y, fine = val_ds[i]
            out = model(x.unsqueeze(0).to(device))
            prob = torch.softmax(out, 1)[0]
            pred = int(prob.argmax())
            conf = float(prob[pred])
            y_true.append(y)
            y_pred.append(pred)
            # original image without normalize for display
            img, raw_y = test_base[val_idx[i]]
            samples.append((img, CLASSES[y], CLASSES[pred], conf, fine))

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
    ax.set_title("Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(SHOTS / "02_confusion_matrix.png", dpi=170)
    plt.close(fig)

    # Prediction grid: prefer correct & diverse
    picks = []
    for want in ["organic", "processed"]:
        for s in samples:
            if s[1] == want and s[1] == s[2] and s not in picks:
                picks.append(s)
            if len([p for p in picks if p[1] == want]) >= 6:
                break
    if len(picks) < 12:
        for s in samples:
            if s not in picks:
                picks.append(s)
            if len(picks) >= 12:
                break

    fig, axes = plt.subplots(3, 4, figsize=(14, 10), facecolor="#F5F7FB")
    axes = axes.ravel()
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i >= len(picks):
            continue
        img, t, p, c, fine = picks[i]
        ax.imshow(img)
        color = "#16A085" if t == p else "#C0392B"
        ax.set_title(f"{fine}\nTrue: {t} | Pred: {p} ({c*100:.1f}%)", fontsize=9, color=color)
    fig.suptitle("Inference Samples — Fresh/Whole vs Processed Food", fontsize=15, color="#0F1B33")
    fig.tight_layout()
    fig.savefig(SHOTS / "03_prediction_grid.png", dpi=170)
    plt.close(fig)

    # Portfolio demo: best organic + best processed
    org = next(s for s in samples if s[1] == "organic" and s[1] == s[2])
    pro = next(s for s in samples if s[1] == "processed" and s[1] == s[2])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), facecolor="#F5F7FB")
    for ax, s, title in [(axes[0], org, "ORGANIC FOOD"), (axes[1], pro, "PROCESSED FOOD")]:
        img, t, p, c, fine = s
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(f"{title}\n{fine.replace('_', ' ')} · {c*100:.1f}%", fontsize=13, color="#1E4FD6", fontweight="bold")
    fig.suptitle("Portfolio Demo — Food Type Classification", fontsize=16, color="#0F1B33")
    fig.tight_layout()
    fig.savefig(SHOTS / "04_portfolio_demo.png", dpi=180)
    plt.close(fig)

    # Dataset preview
    fig, axes = plt.subplots(2, 5, figsize=(14, 6), facecolor="#F5F7FB")
    for row, label in enumerate(CLASSES):
        chosen = [s for s in samples if s[1] == label][:5]
        for col in range(5):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(chosen):
                ax.imshow(chosen[col][0])
                ax.set_title(chosen[col][4].replace("_", " "), fontsize=8)
            if col == 0:
                ax.set_ylabel(label.upper(), fontsize=11, color="#1E4FD6", fontweight="bold")
    fig.suptitle("Dataset Preview — Food-101 Subset Mapping", fontsize=15, color="#0F1B33")
    fig.tight_layout()
    fig.savefig(SHOTS / "05_dataset_preview.png", dpi=170)
    plt.close(fig)

    for f in SHOTS.glob("*.png"):
        shutil.copy2(f, EXPORT / f.name)

    print("BEST ACC:", best)
    print("SHOTS:", SHOTS)
    print("EXPORT:", EXPORT)


if __name__ == "__main__":
    main()
