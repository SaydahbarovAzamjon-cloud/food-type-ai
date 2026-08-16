"""Fresh/Whole vs Processed using LoremFlickr food-tagged images + MobileNetV2."""

from __future__ import annotations

import json
import random
import shutil
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset_clean"
OUTPUTS = ROOT / "outputs_clean"
SHOTS = ROOT / "screenshots_clean"
EXPORT = Path(r"C:\Users\a\Downloads\CV-organic-vs-processed-screenshots")
MODEL_PATH = OUTPUTS / "organic_vs_processed_clean.pt"
CLASSES = ["organic", "processed"]
SEED = 42
N_PER_CLASS = 40
EPOCHS = 12
BATCH = 8

QUERIES = {
    "organic": [
        "vegetable,salad,fresh",
        "fruit,apple,organic",
        "broccoli,carrot,tomato",
        "greens,lettuce,healthy",
    ],
    "processed": [
        "burger,fastfood,fries",
        "pizza,hotdog,chips",
        "candy,soda,donut",
        "noodles,icecream,cookie",
    ],
}


class ImgDS(Dataset):
    def __init__(self, items, tf):
        self.items = items
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        img = Image.open(path).convert("RGB")
        return self.tf(img), y


def download():
    opener = urllib.request.build_opener()
    opener.addheaders = [("User-Agent", "Mozilla/5.0")]
    urllib.request.install_opener(opener)
    for label, tags_list in QUERIES.items():
        out = DATASET / label
        out.mkdir(parents=True, exist_ok=True)
        # clear previous junk
        for old in out.glob("*.jpg"):
            old.unlink()
        ok = 0
        lock = 1
        while ok < N_PER_CLASS and lock < N_PER_CLASS * 8:
            tags = tags_list[lock % len(tags_list)]
            url = f"https://loremflickr.com/640/480/{tags}/all?lock={lock}"
            dest = out / f"{label}_{ok:03d}.jpg"
            try:
                urllib.request.urlretrieve(url, dest)
                im = Image.open(dest).convert("RGB")
                # skip tiny/broken
                if min(im.size) < 100:
                    dest.unlink(missing_ok=True)
                else:
                    im.save(dest, quality=90)
                    ok += 1
                    print(label, ok, tags)
            except Exception as e:
                print("fail", label, lock, e)
                dest.unlink(missing_ok=True)
            lock += 1
        print(label, "total", ok)


def collect():
    items = []
    for label in CLASSES:
        y = CLASSES.index(label)
        for p in sorted((DATASET / label).glob("*.jpg")):
            try:
                Image.open(p).verify()
                items.append((p, y))
            except Exception:
                pass
    random.Random(SEED).shuffle(items)
    split = int(0.75 * len(items))
    return items[:split], items[split:]


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    for p in [DATASET, OUTPUTS, SHOTS, EXPORT]:
        p.mkdir(parents=True, exist_ok=True)

    download()
    train_items, val_items = collect()
    print("train", len(train_items), "val", len(val_items))
    if len(train_items) < 20:
        raise SystemExit("download failed")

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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(ImgDS(train_items, train_tf), batch_size=BATCH, shuffle=True)
    val_loader = DataLoader(ImgDS(val_items, val_tf), batch_size=BATCH)

    model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.last_channel, 2)
    model = model.to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        for x, y in tqdm(train_loader, desc=f"ep{epoch}"):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            running += loss.item() * x.size(0)
        tr = running / len(train_items)
        model.eval()
        correct = total = 0
        vl = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                vl += crit(out, y).item() * x.size(0)
                pred = out.argmax(1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        va = correct / max(total, 1)
        history["train_loss"].append(tr)
        history["val_loss"].append(vl / max(len(val_items), 1))
        history["val_acc"].append(va)
        print(f"epoch {epoch}: loss={tr:.3f} acc={va:.3f}")
        if va >= best:
            best = va
            torch.save({"model_state": model.state_dict(), "classes": CLASSES, "val_acc": best}, MODEL_PATH)

    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), facecolor="#F5F7FB")
    ep = range(1, len(history["train_loss"]) + 1)
    ax[0].plot(ep, history["train_loss"], "o-", color="#1E4FD6", label="Train")
    ax[0].plot(ep, history["val_loss"], "o-", color="#E67E22", label="Val")
    ax[0].set_title("Loss — Fresh/Whole vs Processed")
    ax[0].legend()
    ax[0].grid(alpha=0.25)
    ax[1].plot(ep, [a * 100 for a in history["val_acc"]], "o-", color="#16A085")
    ax[1].set_title("Validation Accuracy (%)")
    ax[1].set_ylim(0, 100)
    ax[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(SHOTS / "01_training_curves.png", dpi=170)
    plt.close(fig)

    y_true, y_pred, samples = [], [], []
    with torch.no_grad():
        for path, y in val_items + train_items:
            img = Image.open(path).convert("RGB")
            x = val_tf(img).unsqueeze(0).to(device)
            prob = torch.softmax(model(x), 1)[0]
            pred = int(prob.argmax())
            conf = float(prob[pred])
            if any(path == p for p, _ in val_items):
                y_true.append(y)
                y_pred.append(pred)
            samples.append((img, CLASSES[y], CLASSES[pred], conf))

    report = classification_report(y_true, y_pred, target_names=CLASSES, digits=3)
    (OUTPUTS / "classification_report.txt").write_text(report, encoding="utf-8")
    print(report)

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6.5, 5.5), facecolor="#F5F7FB")
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], CLASSES)
    ax.set_yticks([0, 1], CLASSES)
    ax.set_title("Confusion Matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(SHOTS / "02_confusion_matrix.png", dpi=170)
    plt.close(fig)

    picks = []
    for want in CLASSES:
        for s in samples:
            if s[1] == want and s[1] == s[2] and s not in picks:
                picks.append(s)
            if len([p for p in picks if p[1] == want]) >= 6:
                break

    fig, axes = plt.subplots(3, 4, figsize=(14, 10), facecolor="#F5F7FB")
    for i, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if i >= len(picks):
            continue
        img, t, p, c = picks[i]
        ax.imshow(img)
        ax.set_title(f"True: {t}\nPred: {p} ({c*100:.1f}%)", fontsize=10, color="#16A085")
    fig.suptitle("Inference Samples — Fresh/Whole vs Processed Food", fontsize=15)
    fig.tight_layout()
    fig.savefig(SHOTS / "03_prediction_grid.png", dpi=170)
    plt.close(fig)

    org = next(s for s in samples if s[1] == "organic" and s[1] == s[2])
    pro = next(s for s in samples if s[1] == "processed" and s[1] == s[2])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), facecolor="#F5F7FB")
    for ax, s, title in [(axes[0], org, "ORGANIC FOOD"), (axes[1], pro, "PROCESSED FOOD")]:
        ax.imshow(s[0])
        ax.axis("off")
        ax.set_title(f"{title}\nconfidence {s[3]*100:.1f}%", fontsize=14, color="#1E4FD6", fontweight="bold")
    fig.suptitle("Portfolio Demo — Food Type Classification", fontsize=16)
    fig.tight_layout()
    fig.savefig(SHOTS / "04_portfolio_demo.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 5, figsize=(14, 6), facecolor="#F5F7FB")
    for row, label in enumerate(CLASSES):
        chosen = [s for s in samples if s[1] == label][:5]
        for col in range(5):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(chosen):
                ax.imshow(chosen[col][0])
            if col == 0:
                ax.set_ylabel(label.upper(), fontsize=11, color="#1E4FD6", fontweight="bold")
    fig.suptitle("Dataset Preview — Fresh/Whole vs Processed", fontsize=15)
    fig.tight_layout()
    fig.savefig(SHOTS / "05_dataset_preview.png", dpi=170)
    plt.close(fig)

    for f in EXPORT.glob("*.png"):
        f.unlink()
    for f in SHOTS.glob("*.png"):
        shutil.copy2(f, EXPORT / f.name)
    print("best", best)
    print("EXPORT", EXPORT)


if __name__ == "__main__":
    main()
