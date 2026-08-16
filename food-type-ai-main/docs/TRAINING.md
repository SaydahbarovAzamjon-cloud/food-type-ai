# Training notes

## Classes

| Class | Meaning | Examples |
|-------|---------|----------|
| `organic` | Fresh / whole / lightly prepared | fruits, vegetables, salads, spring rolls |
| `processed` | Fast-food / packaged style | burgers, fries, pizza, hotdogs, snacks |

## Clean pipeline (recommended)

```bash
python run_lorem_clean.py
```

Source: LoremFlickr food-tagged images (cleaner than noisy Bing scrapes).

Default settings in script:

- ~40 images per class
- 75% train / 25% val
- 12 epochs
- batch size 8
- Adam `lr=1e-3`

Outputs:

- `outputs_clean/organic_vs_processed_clean.pt`
- `outputs_clean/classification_report.txt`
- `screenshots_clean/*.png`

## Evaluation artifacts

| File | Content |
|------|---------|
| `01_training_curves.png` | Train/val loss + val accuracy |
| `02_confusion_matrix.png` | Class-level errors |
| `03_prediction_grid.png` | True / Pred / confidence tiles |
| `04_portfolio_demo.png` | Side-by-side fresh/whole vs processed |
| `05_dataset_preview.png` | Sample montage |

## Important caveats

- Small curated datasets can reach very high validation accuracy; treat metrics as demo-quality, not production SOTA.
- Web image sources can still introduce noise/duplicates — clean labels matter more than volume.
- This task is visual style classification, not nutrition fact extraction.
