"""Clean 1920x1080 portfolio slide PNGs only — ready for Canva."""

from __future__ import annotations

import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
BLUE = (30, 79, 214)
DARK = (15, 27, 51)
GRAY = (74, 85, 104)
LIGHT = (245, 247, 251)
WHITE = (255, 255, 255)
LINE = (214, 222, 242)
CYAN = (6, 182, 212)
GREEN = (16, 185, 129)
ORANGE = (249, 115, 22)

SHOTS = Path(r"C:\Users\a\Downloads\CV-organic-vs-processed-screenshots")
UI_DIR = Path(r"C:\Users\a\Downloads\CV-slide-ready")
OUT = Path(r"C:\Users\a\Downloads\Portfolio-Slides-FoodAI")
OUT.mkdir(parents=True, exist_ok=True)


def font(size: int, bold: bool = False):
    for p in [
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
    ]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def slide():
    img = Image.new("RGB", (W, H), LIGHT)
    return img, ImageDraw.Draw(img)


def footer(d, left="COMPUTER VISION", mid="FOOD TYPE AI", right="PORTFOLIO"):
    d.rectangle([90, 1000, 1830, 1003], fill=BLUE)
    d.text((90, 1015), left, fill=BLUE, font=font(18, True))
    tw = d.textlength(mid, font=font(18, True))
    d.text(((W - tw) / 2, 1015), mid, fill=BLUE, font=font(18, True))
    rw = d.textlength(right, font=font(18, True))
    d.text((1830 - rw, 1015), right, fill=BLUE, font=font(18, True))


def title(d, text):
    d.text((90, 48), text, fill=BLUE, font=font(40, True))


def wrap(d, xy, text, fill, fnt, width=90, gap=8):
    x, y = xy
    for line in textwrap.wrap(text, width=width):
        d.text((x, y), line, fill=fill, font=fnt)
        bb = d.textbbox((0, 0), line, font=fnt)
        y += bb[3] - bb[1] + gap
    return y


def fit(path: Path, mw: int, mh: int) -> Image.Image:
    im = Image.open(path).convert("RGB")
    im.thumbnail((mw, mh), Image.Resampling.LANCZOS)
    return im


def paste(base, im, box):
    x, y, bw, bh = box
    base.paste(im, (x + (bw - im.width) // 2, y + (bh - im.height) // 2))


def save(img, name):
    p = OUT / name
    img.save(p, "PNG", optimize=True)
    print("WROTE", p.name)


# 01 COVER
img, d = slide()
for i, (t, fnt, col, y) in enumerate([
    ("COMPUTER VISION PROJECT", font(26, True), GRAY, 230),
    ("Organic vs Processed", font(64, True), BLUE, 310),
    ("Food Classification", font(64, True), BLUE, 390),
]):
    tw = d.textlength(t, font=fnt)
    d.text(((W - tw) / 2, y), t, fill=col, font=fnt)
wrap(d, (320, 520), "A MobileNetV2 image classifier with a live portfolio dashboard that distinguishes fresh foods from processed / fast-food items.", DARK, font(24), width=70, gap=8)
tech = "PyTorch  ·  MobileNetV2  ·  FastAPI UI  ·  Transfer Learning"
tw = d.textlength(tech, font=font(22, True))
d.text(((W - tw) / 2, 660), tech, fill=GRAY, font=font(22, True))
footer(d, "SHERZOD KHUDAYNAZAROV", "FULL STACK + AI", "SEOUL")
save(img, "01_cover.png")

# 02 INTRO
img, d = slide()
title(d, "PROJECT INTRODUCTION")
d.text((90, 130), "Overview", fill=GRAY, font=font(22, True))
wrap(d, (90, 175), "This Computer Vision project classifies food images into Organic / Fresh or Processed / Fast-food. It includes training metrics, inference demos, and a live dark dashboard UI for portfolio presentation.", DARK, font(23), width=95)
cards = [
    ("Problem", "Food images vary widely. Separating fresh produce from processed content supports nutrition apps and menu intelligence."),
    ("Approach", "Fine-tune MobileNetV2 with transfer learning, evaluate with accuracy and confusion matrix, then ship a FastAPI demo UI."),
    ("Outcome", "A complete portfolio story: model results + live product UI recruiters can understand in seconds."),
]
for i, (t, b) in enumerate(cards):
    x = 90 + i * 600
    d.rounded_rectangle([x, 430, x + 560, 930], radius=18, fill=WHITE, outline=LINE, width=2)
    d.text((x + 35, 465), t, fill=BLUE, font=font(26, True))
    wrap(d, (x + 35, 530), b, DARK, font(20), width=28, gap=8)
footer(d)
save(img, "02_introduction.png")

# 03 HOW IT WORKS
img, d = slide()
title(d, "HOW THE MODEL WORKS")
wrap(d, (90, 130), "The system does not compare two photos pixel-by-pixel. It classifies each image into one of two learned categories.", DARK, font(22), width=100)
steps = [
    ("01", "Label", "Images labeled as Organic (fresh produce, salads) or Processed (burgers, fries, pizza, snacks)."),
    ("02", "Train", "MobileNetV2 learns color, texture, and packaging cues, then maps them to class probabilities."),
    ("03", "Predict + UI", "Inference returns Organic vs Processed with confidence, shown in a live dashboard for demos."),
]
for i, (n, t, b) in enumerate(steps):
    y = 250 + i * 210
    d.rounded_rectangle([90, y, 1830, y + 180], radius=16, fill=WHITE, outline=LINE, width=2)
    d.text((130, y + 55), n, fill=BLUE, font=font(40, True))
    d.text((320, y + 40), t, fill=BLUE, font=font(26, True))
    wrap(d, (320, y + 90), b, DARK, font(22), width=80, gap=6)
footer(d)
save(img, "03_how_it_works.png")

# 04 DATASET
img, d = slide()
title(d, "DATASET PREVIEW")
d.text((90, 130), "Introduction", fill=GRAY, font=font(20, True))
wrap(d, (90, 175), "Two balanced classes: Organic covers fresh produce and lightly prepared meals. Processed covers fast-food and packaged-style items. Clean samples help the model learn food-type signals.", DARK, font(20), width=42, gap=7)
for i, line in enumerate([
    "Organic: apples, salads, vegetables, spring rolls",
    "Processed: burgers, fries, hotdogs, pizza trays",
    "Pipeline: collect -> label -> train/val -> fine-tune",
]):
    d.text((110, 520 + i * 48), "•  " + line, fill=DARK, font=font(20))
paste(img, fit(SHOTS / "05_dataset_preview.png", 980, 720), (820, 140, 1000, 780))
footer(d, "DATASET", "CLASS BALANCE", "PREVIEW")
save(img, "04_dataset.png")

# 05 TRAINING
img, d = slide()
title(d, "TRAINING RESULTS")
d.text((90, 130), "Introduction", fill=GRAY, font=font(20, True))
wrap(d, (90, 175), "I fine-tuned MobileNetV2 in PyTorch with CUDA. Training tracked loss and validation accuracy. Early epochs already showed strong separation between the two classes.", DARK, font(20), width=42, gap=7)
for i, line in enumerate([
    "Framework: PyTorch + torchvision",
    "Model: MobileNetV2 (pretrained)",
    "Device: NVIDIA GPU (CUDA)",
    "Focus: validation accuracy + loss",
]):
    d.text((110, 520 + i * 48), "•  " + line, fill=DARK, font=font(20))
paste(img, fit(SHOTS / "01_training_curves.png", 980, 720), (820, 140, 1000, 780))
footer(d, "TRAINING", "MOBILENETV2", "CURVES")
save(img, "05_training.png")

# 06 MATRIX
img, d = slide()
title(d, "EVALUATION")
d.text((90, 130), "Confusion Matrix", fill=GRAY, font=font(20, True))
wrap(d, (90, 175), "The matrix shows correct vs incorrect class assignments. A strong diagonal means the model reliably separates organic/fresh foods from processed/fast-food images.", DARK, font(21), width=48, gap=7)
d.text((90, 520), "Why it matters", fill=BLUE, font=font(22, True))
wrap(d, (90, 570), "Accuracy alone can hide class-specific errors. The matrix makes performance visible for portfolio demos.", DARK, font(20), width=48, gap=7)
paste(img, fit(SHOTS / "02_confusion_matrix.png", 820, 720), (1000, 140, 820, 780))
footer(d, "EVALUATION", "CONFUSION MATRIX", "METRICS")
save(img, "06_evaluation.png")

# 07 GRID
img, d = slide()
title(d, "INFERENCE SAMPLES")
wrap(d, (90, 125), "Each tile shows True label, Pred label, and confidence. Correct classifications appear across fresh produce, prepared meals, and fast-food examples.", DARK, font(20), width=110, gap=6)
paste(img, fit(SHOTS / "03_prediction_grid.png", 1680, 720), (120, 220, 1680, 720))
footer(d, "INFERENCE", "PREDICTION GRID", "CONFIDENCE")
save(img, "07_inference.png")

# 08 DEMO
img, d = slide()
title(d, "PORTFOLIO DEMO")
wrap(d, (90, 125), "Side-by-side comparison: Organic Food vs Processed Food, each with a confidence score — designed for quick recruiter scanning.", DARK, font(20), width=110, gap=6)
paste(img, fit(SHOTS / "04_portfolio_demo.png", 1600, 720), (160, 220, 1600, 720))
footer(d, "DEMO", "ORGANIC VS PROCESSED", "RESULTS")
save(img, "08_demo.png")

# 09 UI SHOWCASE (Nutrition AI style already made - reframe if needed)
src = UI_DIR / "11_ui_showcase.png"
if not src.exists():
    src = Path(r"C:\Users\a\Downloads\CV-slide-images\11_food_type_ai_ui_showcase.png")
if src.exists():
    im = Image.open(src).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
    save(im, "09_ui_showcase.png")
else:
    img, d = slide()
    title(d, "LIVE PRODUCT UI")
    wrap(d, (90, 140), "FastAPI dark dashboard for live inference demos.", DARK, font(22), width=90)
    footer(d)
    save(img, "09_ui_showcase.png")

# 10 LIVE UI framed slides
for idx, (src_name, out_name, heading, blurb) in enumerate([
    ("13_ui_prediction_organic.png", "10_live_ui_organic.png", "LIVE UI — ORGANIC RESULT", "Real dashboard inference: the model classifies the uploaded sample as Organic Food with a confidence score, inference time, and class probability bar."),
    ("14_ui_prediction_processed.png", "11_live_ui_processed.png", "LIVE UI — PROCESSED RESULT", "Same product UI on a processed/fast-food sample: prediction, confidence meter, device info, and workflow strip for portfolio storytelling."),
], start=10):
    img, d = slide()
    title(d, heading)
    wrap(d, (90, 115), blurb, DARK, font(18), width=115, gap=5)
    src = UI_DIR / src_name
    if src.exists():
        im = fit(src, 1760, 780)
        # white frame
        d.rounded_rectangle([70, 185, 1850, 975], radius=16, fill=WHITE, outline=LINE, width=2)
        paste(img, im, (90, 200, 1740, 760))
    footer(d, "LIVE DEMO", "FASTAPI DASHBOARD", "MOBILENETV2")
    save(img, out_name)

# 12 TECH
img, d = slide()
title(d, "TECH STACK & TAKEAWAYS")
d.rounded_rectangle([90, 150, 920, 930], radius=18, fill=WHITE, outline=LINE, width=2)
d.rounded_rectangle([1000, 150, 1830, 930], radius=18, fill=WHITE, outline=LINE, width=2)
d.text((140, 200), "Stack", fill=BLUE, font=font(28, True))
d.text((1050, 200), "Takeaways", fill=BLUE, font=font(28, True))
for i, t in enumerate([
    "Python 3.11",
    "PyTorch + torchvision",
    "MobileNetV2 transfer learning",
    "CUDA GPU training",
    "FastAPI live dashboard",
    "Matplotlib + scikit-learn metrics",
]):
    d.text((160, 290 + i * 70), "•  " + t, fill=DARK, font=font(22))
for i, t in enumerate([
    "Binary classification is reusable beyond one dish type.",
    "Clean labels matter more than noisy downloads.",
    "Transfer learning works well with a compact model.",
    "A live UI makes ML work look product-ready.",
]):
    wrap(d, (1070, 290 + i * 130), "•  " + t, DARK, font(20), width=38, gap=6)
footer(d, "SUMMARY", "CV + AI", "PORTFOLIO")
save(img, "12_tech_takeaways.png")

# 13 CLOSING
img, d = slide()
for t, fnt, col, y in [
    ("COMPUTER VISION", font(26, True), GRAY, 260),
    ("Organic vs Processed", font(56, True), BLUE, 340),
    ("Food Classification", font(56, True), BLUE, 415),
]:
    tw = d.textlength(t, font=fnt)
    d.text(((W - tw) / 2, y), t, fill=col, font=fnt)
line = "From labeled datasets to a live FastAPI dashboard — a practical CV pipeline for portfolio storytelling."
tw = d.textlength(line, font=font(20))
d.text(((W - tw) / 2, 540), line, fill=DARK, font=font(20))
name = "Sherzod Khudaynazarov  ·  Full Stack Developer  ·  Seoul"
tw = d.textlength(name, font=font(22, True))
d.text(((W - tw) / 2, 630), name, fill=BLUE, font=font(22, True))
footer(d, "THANK YOU", "QUESTIONS WELCOME", "CONTACT")
save(img, "13_closing.png")

(OUT / "README.txt").write_text(
    """Portfolio slides — add to Canva in this order:

01_cover.png
02_introduction.png
03_how_it_works.png
04_dataset.png
05_training.png
06_evaluation.png
07_inference.png
08_demo.png
09_ui_showcase.png
10_live_ui_organic.png
11_live_ui_processed.png
12_tech_takeaways.png
13_closing.png

All images are 1920x1080 PNG.
""",
    encoding="utf-8",
)
print("DONE", OUT)
