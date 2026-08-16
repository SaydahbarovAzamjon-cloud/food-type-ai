# Live Dashboard UI

## Run

```bash
pip install -r requirements.txt
python app.py
```

URL: http://127.0.0.1:7860

Requires trained weights:

`outputs_clean/organic_vs_processed_clean.pt`

## What you can do

1. Drop / browse a food image
2. Click **Analyze Food Type**
3. Or click a sample thumbnail (auto-runs inference)

## UI panels

- **Detection Workspace** — preview + upload + samples
- **Analysis Panel** — class, confidence ring, probability bar, inference stats
- **Workflow strip** — input → model → softmax → insight → demo

## Portfolio capture

```bash
# optional: regenerate showcase / slide pack
python make_portfolio_ui_slide.py
python make_portfolio_slide_pack.py
```

Slides are stored in `portfolio_slides/` for Canva import.
