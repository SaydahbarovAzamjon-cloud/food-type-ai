"""
Curated Fresh/Whole vs Processed Food classifier with clean image URLs.
Produces portfolio screenshots.
"""

from __future__ import annotations

import json
import random
import shutil
import ssl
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
EPOCHS = 10
BATCH = 8
LR = 1e-3

# Direct Wikimedia / open image URLs (food only)
URLS = {
    "organic": [
        "https://upload.wikimedia.org/wikipedia/commons/thumb/1/15/Red_Apple.jpg/640px-Red_Apple.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/8/8a/Banana-Single.jpg/640px-Banana-Single.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/6/6f/Salad_platter.jpg/640px-Salad_platter.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/2/2f/Cucumber.jpg/640px-Cucumber.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/8/89/Tomato_je.jpg/640px-Tomato_je.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/c/c0/Carrot.jpg/640px-Carrot.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4c/Broccoli_bunches.jpg/640px-Broccoli_bunches.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d3/Kiwi_aka.jpg/640px-Kiwi_aka.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/c/cd/Orange_and_cross_section.jpg/640px-Orange_and_cross_section.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/2/29/PerfectStrawberry.jpg/640px-PerfectStrawberry.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/9/9e/Autumn_Red_peaches.jpg/640px-Autumn_Red_peaches.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/6/6d/Avocado.jpeg/640px-Avocado.jpeg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/5/5d/Spinach_leaves.jpg/640px-Spinach_leaves.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d1/Blueberries.jpg/640px-Blueberries.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3d/Grapes.jpg/640px-Grapes.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/f/f7/Lemon.jpg/640px-Lemon.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/7/7b/Lettuce.jpg/640px-Lettuce.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4d/Cherries.jpg/640px-Cherries.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/1/1b/Raspberries_%28Rubus_idaeus%29.jpg/640px-Raspberries_%28Rubus_idaeus%29.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/9/90/Habanero_closeup_edit2.jpg/640px-Habanero_closeup_edit2.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/c/c4/Orange-Fruit-Pieces.jpg/640px-Orange-Fruit-Pieces.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/5/5c/Pomegranate.jpg/640px-Pomegranate.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a3/Vegan_salad.jpg/640px-Vegan_salad.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/40/Sunflower_seeds.jpg/640px-Sunflower_seeds.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/2/20/Almonds.jpg/640px-Almonds.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/f/f2/Pear.jpg/640px-Pear.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/6/69/Zucchini.jpg/640px-Zucchini.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d0/Pineapple.jpg/640px-Pineapple.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e3/Oranges_-_whole-halved-segment.jpg/640px-Oranges_-_whole-halved-segment.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/3/37/Oysters_served_on_ice.jpg/640px-Oysters_served_on_ice.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/1/1c/Mangoes.jpg/640px-Mangoes.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/c/cd/Watermelon.jpg/640px-Watermelon.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/9/9a/Ginger_root.jpg/640px-Ginger_root.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/5/57/Cauliflower_Closeup.jpg/640px-Cauliflower_Closeup.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/2/23/Corncobs.jpg/640px-Corncobs.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d2/Bell_pepper.jpg/640px-Bell_pepper.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/0/0c/Eggplant.jpg/640px-Eggplant.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/8/8c/Onion.jpg/640px-Onion.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/5/5f/Potato.jpg/640px-Potato.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/2/25/Fresh_herbs.jpg/640px-Fresh_herbs.jpg",
    ],
    "processed": [
        "https://upload.wikimedia.org/wikipedia/commons/thumb/0/0b/RedDot_Burger.jpg/640px-RedDot_Burger.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/6/6d/Good_Food_Display_-_NCI_Visuals_Online.jpg/640px-Good_Food_Display_-_NCI_Visuals_Online.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d3/Supreme_pizza.jpg/640px-Supreme_pizza.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/b/bb/Pizza_Viaggi_Di_Gusto.jpg/640px-Pizza_Viaggi_Di_Gusto.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/7/73/French_fries.JPG/640px-French_fries.JPG",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/f/fb/Hotdog_-_Evan_Swigart.jpg/640px-Hotdog_-_Evan_Swigart.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a5/Instant_noodle.jpg/640px-Instant_noodle.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Noodles.jpg/640px-Noodles.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/0/03/Potato_chips.jpg/640px-Potato_chips.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/6/60/Potato_chips_bag.jpg/640px-Potato_chips_bag.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/1/1e/Chocolate.jpg/640px-Chocolate.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/f/f2/Chocolate_bar.jpg/640px-Chocolate_bar.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/2/2e/Ice_cream_cone.jpg/640px-Ice_cream_cone.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d6/Soft_drink.jpg/640px-Soft_drink.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/c/c8/Cola.jpg/640px-Cola.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/1/14/Candy.jpg/640px-Candy.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a2/Donuts.jpg/640px-Donuts.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/5/5b/Cookies.jpg/640px-Cookies.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4b/Macaroni_and_cheese.jpg/640px-Macaroni_and_cheese.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4d/Fried_chicken.jpg/640px-Fried_chicken.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/6/6c/Chicken_nuggets.jpg/640px-Chicken_nuggets.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/9/9a/Sandwich.jpg/640px-Sandwich.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/3/33/Nachos.jpg/640px-Nachos.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e3/Popcorn.jpg/640px-Popcorn.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/f/f7/Pretzel.jpg/640px-Pretzel.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/8/8c/Cupcake.jpg/640px-Cupcake.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/2/2b/Waffle.jpg/640px-Waffle.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/1/1e/Pancakes.jpg/640px-Pancakes.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/9/9c/Tacos.jpg/640px-Tacos.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d1/Burrito.jpg/640px-Burrito.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4c/Ketchup.jpg/640px-Ketchup.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/5/5d/Mayonnaise.jpg/640px-Mayonnaise.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/0/05/Corn_flakes.jpg/640px-Corn_flakes.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/7/7c/White_bread.jpg/640px-White_bread.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3b/Sausage.jpg/640px-Sausage.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/8/8f/Bacon.jpg/640px-Bacon.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a8/Cheese.jpg/640px-Cheese.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d4/Canned_food.jpg/640px-Canned_food.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/2/28/Microwave_dinner.jpg/640px-Microwave_dinner.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/6/6a/Energy_drink.jpg/640px-Energy_drink.jpg",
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
        return self.tf(img), y, path


def download_all():
    ctx = ssl.create_default_context()
    opener = urllib.request.build_opener()
    opener.addheaders = [("User-Agent", "Mozilla/5.0 (portfolio-cv-demo)")]
    urllib.request.install_opener(opener)

    for label, urls in URLS.items():
        out = DATASET / label
        out.mkdir(parents=True, exist_ok=True)
        ok = 0
        for i, url in enumerate(urls):
            dest = out / f"{label}_{i:03d}.jpg"
            if dest.exists() and dest.stat().st_size > 2000:
                ok += 1
                continue
            try:
                urllib.request.urlretrieve(url, dest)
                Image.open(dest).convert("RGB").save(dest, quality=90)
                ok += 1
                print("ok", label, i)
            except Exception as e:
                print("fail", label, i, e)
                if dest.exists():
                    dest.unlink()
        print(label, "count", ok)


def collect():
    items = []
    for label in CLASSES:
        y = CLASSES.index(label)
        for p in sorted((DATASET / label).glob("*.jpg")):
            try:
                Image.open(p).verify()
                items.append((p, y))
            except Exception:
                continue
    random.Random(SEED).shuffle(items)
    split = int(0.75 * len(items))
    return items[:split], items[split:]


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    for p in [DATASET, OUTPUTS, SHOTS, EXPORT]:
        p.mkdir(parents=True, exist_ok=True)

    download_all()
    train_items, val_items = collect()
    print("train", len(train_items), "val", len(val_items))
    if len(train_items) < 16 or len(val_items) < 6:
        raise SystemExit("Not enough clean images downloaded")

    train_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.12, 0.12, 0.08, 0.04),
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
    print("device", device)
    train_loader = DataLoader(ImgDS(train_items, train_tf), batch_size=BATCH, shuffle=True)
    val_loader = DataLoader(ImgDS(val_items, val_tf), batch_size=BATCH, shuffle=False)

    model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.last_channel, 2)
    model = model.to(device)
    opt = optim.Adam(model.parameters(), lr=LR)
    crit = nn.CrossEntropyLoss()
    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        for x, y, _ in tqdm(train_loader, desc=f"ep{epoch}"):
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
            for x, y, _ in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                loss = crit(out, y)
                vl += loss.item() * x.size(0)
                pred = out.argmax(1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        va = correct / max(total, 1)
        history["train_loss"].append(tr)
        history["val_loss"].append(vl / max(len(val_items), 1))
        history["val_acc"].append(va)
        print(f"epoch {epoch}: train={tr:.3f} val_acc={va:.3f}")
        if va >= best:
            best = va
            torch.save({"model_state": model.state_dict(), "classes": CLASSES, "val_acc": best}, MODEL_PATH)

    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # curves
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
            if (path, y) in [(p, yy) for p, yy in val_items]:
                y_true.append(y)
                y_pred.append(pred)
            samples.append((img, CLASSES[y], CLASSES[pred], conf, path.name))

    report = classification_report(y_true, y_pred, target_names=CLASSES, digits=3)
    (OUTPUTS / "classification_report.txt").write_text(report, encoding="utf-8")
    print(report)
    print("best", best)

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
        img, t, p, c, name = picks[i]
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

    # clear old bad exports
    for f in EXPORT.glob("*.png"):
        f.unlink()
    for f in SHOTS.glob("*.png"):
        shutil.copy2(f, EXPORT / f.name)

    print("EXPORT", EXPORT)


if __name__ == "__main__":
    main()
