"""Capture live UI + assemble slide-ready PNGs for Canva."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
OUT = Path(r"C:\Users\a\Downloads\CV-slide-ready")
OLD = Path(r"C:\Users\a\Downloads\CV-slide-images")
SHOTS = Path(r"C:\Users\a\Downloads\CV-organic-vs-processed-screenshots")
URL = "http://127.0.0.1:7860"

OUT.mkdir(parents=True, exist_ok=True)


def copy_existing():
    mapping = [
        (OLD / "01_cover.png", "01_cover.png"),
        (OLD / "02_introduction.png", "02_introduction.png"),
        (OLD / "03_how_it_works.png", "03_how_it_works.png"),
        (OLD / "04_dataset_preview.png", "04_dataset_preview.png"),
        (OLD / "05_training_curves.png", "05_training_curves.png"),
        (OLD / "06_confusion_matrix.png", "06_confusion_matrix.png"),
        (OLD / "07_prediction_grid.png", "07_prediction_grid.png"),
        (OLD / "08_portfolio_demo.png", "08_portfolio_demo.png"),
        (OLD / "09_tech_takeaways.png", "09_tech_takeaways.png"),
        (OLD / "10_closing.png", "10_closing.png"),
        (OLD / "11_food_type_ai_ui_showcase.png", "11_ui_showcase.png"),
        (SHOTS / "01_training_curves.png", "raw_01_training_curves.png"),
        (SHOTS / "02_confusion_matrix.png", "raw_02_confusion_matrix.png"),
        (SHOTS / "03_prediction_grid.png", "raw_03_prediction_grid.png"),
        (SHOTS / "04_portfolio_demo.png", "raw_04_portfolio_demo.png"),
        (SHOTS / "05_dataset_preview.png", "raw_05_dataset_preview.png"),
    ]
    for src, name in mapping:
        if src.exists():
            shutil.copy2(src, OUT / name)
            print("COPY", name)


def capture_ui():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 960}, device_scale_factor=2)
        page.goto(URL, wait_until="networkidle", timeout=60000)
        time.sleep(1.2)

        # empty dashboard
        page.screenshot(path=str(OUT / "12_ui_dashboard_empty.png"), full_page=True)
        print("SHOT 12_ui_dashboard_empty.png")

        samples = page.locator(".sample")
        count = samples.count()
        if count == 0:
            print("No samples found")
            browser.close()
            return

        # first sample (likely organic)
        samples.nth(0).click()
        page.wait_for_timeout(2500)
        page.screenshot(path=str(OUT / "13_ui_prediction_organic.png"), full_page=True)
        print("SHOT 13_ui_prediction_organic.png")

        # last sample often processed
        samples.nth(min(count - 1, 7)).click()
        page.wait_for_timeout(2500)
        page.screenshot(path=str(OUT / "14_ui_prediction_processed.png"), full_page=True)
        print("SHOT 14_ui_prediction_processed.png")

        # crop-ish hero: just top area via clip
        page.screenshot(
            path=str(OUT / "15_ui_hero_crop.png"),
            clip={"x": 0, "y": 0, "width": 1440, "height": 820},
        )
        print("SHOT 15_ui_hero_crop.png")
        browser.close()


def write_readme():
    text = """CV Slide-Ready Images
=====================

Use these PNGs directly in Canva / PowerPoint.

Recommended slide order:
01_cover.png
02_introduction.png
03_how_it_works.png
04_dataset_preview.png
05_training_curves.png
06_confusion_matrix.png
07_prediction_grid.png
08_portfolio_demo.png
09_tech_takeaways.png
11_ui_showcase.png          <- Nutrition-AI style showcase
12_ui_dashboard_empty.png   <- live UI empty
13_ui_prediction_organic.png
14_ui_prediction_processed.png
15_ui_hero_crop.png
10_closing.png

raw_* files = original charts/grids without slide chrome (optional).
"""
    (OUT / "README.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    copy_existing()
    # ensure showcase exists
    showcase = ROOT / "make_portfolio_ui_slide.py"
    if showcase.exists() and not (OUT / "11_ui_showcase.png").exists():
        import subprocess
        import sys

        subprocess.check_call([sys.executable, str(showcase)])
        src = OLD / "11_food_type_ai_ui_showcase.png"
        if src.exists():
            shutil.copy2(src, OUT / "11_ui_showcase.png")
    capture_ui()
    write_readme()
    print("DONE", OUT)
    for p in sorted(OUT.glob("*.png")):
        print(p.name, p.stat().st_size)
