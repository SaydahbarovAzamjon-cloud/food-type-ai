"""Compose a Nutrition-AI-style portfolio showcase PNG for this project."""

from __future__ import annotations

import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
SHOTS = Path(r"C:\Users\a\Downloads\CV-organic-vs-processed-screenshots")
OUT = Path(r"C:\Users\a\Downloads\CV-slide-images")
OUT.mkdir(parents=True, exist_ok=True)

W, H = 1920, 1080


def font(size: int, bold: bool = False):
    paths = [
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
    ]
    for p in paths:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def wrap_draw(draw, xy, text, fill, fnt, width=40, gap=6):
    x, y = xy
    for line in textwrap.wrap(text, width=width):
        draw.text((x, y), line, fill=fill, font=fnt)
        bb = draw.textbbox((0, 0), line, font=fnt)
        y += bb[3] - bb[1] + gap
    return y


img = Image.new("RGB", (W, H), (245, 247, 251))
d = ImageDraw.Draw(img)

# LEFT light panel
d.rectangle([0, 0, 760, H], fill=(255, 255, 255))
d.rectangle([760, 0, W, H], fill=(7, 13, 26))

BLUE = (30, 79, 214)
DARK = (15, 27, 51)
GRAY = (74, 85, 104)
CYAN = (34, 211, 238)
GREEN = (52, 211, 153)
ORANGE = (251, 146, 60)
MUTED = (148, 163, 184)
LINE = (30, 41, 59)

d.text((48, 48), "Food Type AI", fill=BLUE, font=font(42, True))
intro = (
    "An end-to-end computer vision demo that classifies food images as Organic / Fresh "
    "or Processed / Fast-food. Built for portfolio storytelling with a live dark dashboard UI."
)
wrap_draw(d, (48, 120), intro, DARK, font(18), width=42, gap=7)

d.text((48, 280), "Model Architecture", fill=BLUE, font=font(22, True))
arch = [
    "• MobileNetV2 — primary lightweight CNN",
    "• Transfer learning with ImageNet weights",
    "• Binary softmax: Organic vs Processed",
    "• Confidence score for every prediction",
    "• CUDA / CPU inference support",
]
y = 325
for line in arch:
    d.text((48, y), line, fill=DARK, font=font(17))
    y += 34

d.text((48, 520), "Training Details", fill=BLUE, font=font(22, True))
train = [
    "• Framework: PyTorch + torchvision",
    "• Augmentation: flip, color jitter, resize 224",
    "• Normalization: ImageNet statistics",
    "• Optimizer: Adam · Loss: CrossEntropy",
    "• Metrics: accuracy, precision, recall, F1",
]
y = 565
for line in train:
    d.text((48, y), line, fill=DARK, font=font(17))
    y += 34

d.text((48, 760), "Product Layer", fill=BLUE, font=font(22, True))
wrap_draw(
    d,
    (48, 805),
    "FastAPI dashboard with drag-and-drop upload, sample gallery, confidence meter, inference timing, and recruiter-ready dark UI.",
    GRAY,
    font(16),
    width=42,
    gap=6,
)

# RIGHT dark UI panel
d.text((800, 40), "AI-Powered Food Type Classification", fill=(255, 255, 255), font=font(28, True))
d.text((800, 85), "Accurate Detection", fill=MUTED, font=font(14))
d.ellipse([1710, 48, 1726, 64], fill=GREEN)
d.text((1735, 46), "Live", fill=GREEN, font=font(14, True))

# embed demo / prediction visuals
demo = SHOTS / "04_portfolio_demo.png"
grid = SHOTS / "03_prediction_grid.png"
src = demo if demo.exists() else grid
if src.exists():
    im = Image.open(src).convert("RGB")
    im.thumbnail((720, 420), Image.Resampling.LANCZOS)
    img.paste(im, (820, 130))

# side summary card
d.rounded_rectangle([1560, 130, 1880, 560], radius=16, fill=(15, 23, 42), outline=LINE, width=2)
d.text((1585, 155), "Prediction Summary", fill=CYAN, font=font(16, True))
d.ellipse([1620, 220, 1760, 360], outline=CYAN, width=10)
d.text((1655, 270), "89%", fill=(255, 255, 255), font=font(28, True))
d.text((1585, 390), "Organic Food", fill=GREEN, font=font(20, True))
d.text((1585, 425), "confidence high", fill=MUTED, font=font(14))
d.text((1585, 470), "Processed alternative", fill=ORANGE, font=font(14, True))
d.text((1585, 500), "shown in side-by-side demo", fill=MUTED, font=font(13))

# status bar
d.rounded_rectangle([820, 575, 1540, 640], radius=12, fill=(15, 23, 42), outline=LINE, width=1)
d.text((845, 595), "Model: MobileNetV2", fill=MUTED, font=font(14))
d.text((1080, 595), "Classes: 2", fill=MUTED, font=font(14))
d.text((1220, 595), "Input: 224×224", fill=MUTED, font=font(14))

d.rounded_rectangle([1560, 575, 1880, 640], radius=12, fill=(15, 23, 42), outline=LINE, width=1)
d.text((1585, 595), "UI: FastAPI · Live Demo", fill=CYAN, font=font(14, True))

# workflow bottom
steps = [
    ("Image Input", "Upload / sample"),
    ("AI Model", "MobileNetV2"),
    ("Softmax", "Class probs"),
    ("Insight", "Readable result"),
    ("Dashboard", "Portfolio UI"),
]
for i, (t, sub) in enumerate(steps):
    x = 820 + i * 210
    d.rounded_rectangle([x, 680, x + 195, 780], radius=12, fill=(15, 23, 42), outline=LINE, width=1)
    d.text((x + 16, 700), f"0{i+1}", fill=CYAN, font=font(12, True))
    d.text((x + 16, 722), t, fill=(255, 255, 255), font=font(14, True))
    d.text((x + 16, 748), sub, fill=MUTED, font=font(12))

d.text((820, 820), "Tech Stack", fill=MUTED, font=font(13, True))
for i, tech in enumerate(["Python", "PyTorch", "MobileNetV2", "FastAPI"]):
    x = 820 + i * 160
    d.rounded_rectangle([x, 850, x + 140, 900], radius=10, fill=(17, 24, 39), outline=LINE, width=1)
    d.text((x + 20, 862), tech, fill=(255, 255, 255), font=font(14, True))

d.text((820, 960), "Sherzod Khudaynazarov  ·  Full Stack + AI  ·  Seoul", fill=MUTED, font=font(14))
d.text((48, 1000), "Portfolio Showcase  ·  Organic vs Processed", fill=BLUE, font=font(14, True))

out = OUT / "11_food_type_ai_ui_showcase.png"
img.save(out, "PNG", optimize=True)
print("WROTE", out)
