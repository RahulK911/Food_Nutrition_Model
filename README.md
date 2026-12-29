# Food photo nutrition estimator

This project will identify foods in an uploaded photo and estimate calories for a daily tracker.

## MVP approach

1. Detect/classify the food and return likely labels with confidence scores.
2. Let the user optionally provide portion information (for example, a weight or serving amount, or an additional reference/packaging photo). If they skip it, estimate the serving size from the food photo.
3. Match the food and serving to a nutrition source and calculate calories from the returned energy value.
4. Return a structured result that the tracker can store and edit.

A photo can help identify food, but usually cannot determine exact weight or hidden ingredients. Treat calories as an estimate, include uncertainty, and allow portion and ingredient corrections.

## Initial API shape

```json
{
  "items": [
    {
      "name": "grilled chicken breast",
      "confidence": 0.91,
      "portion": { "amount": 150, "unit": "g", "source": "user_provided" },
      "calories_kcal": 248,
      "calorie_range_kcal": [210, 290]
    }
  ],
  "needs_portion_confirmation": false,
  "portion_estimate_used": false
}
```

## Decisions to make before model training

- Food coverage: a fixed set of common foods or broad cuisine coverage.
- Portion workflow: optional user-provided portion details; fall back to a visual estimate when omitted.
- Deployment target: server API, mobile/on-device, or a hybrid.
- Nutrition data source and licensing.

The workspace was empty when this project was started, so there is no existing model or tracker contract to preserve yet.

## Data

See [DATASETS.md](DATASETS.md) for the dataset comparison and recommended first training source. Dataset files should live under `data/` and are excluded from version control.

## Train and test the model

```bash
.venv/bin/python scripts/prepare_dataset.py
.venv/bin/python scripts/train_model.py --device cpu
.venv/bin/python scripts/predict.py path/to/food.jpg
.venv/bin/python scripts/evaluate_model.py
.venv/bin/python scripts/web_app.py
```

`evaluate_model.py` calculates held-out calorie and mass errors plus ingredient classification metrics and writes `models/evaluation_report.json`. `web_app.py` opens a local browser interface where you can upload a photo and optionally enter a serving weight. The ingredient list shows confidence percentages for the model's six highest scoring labels; these scores are not calibrated accuracy percentages.

Pass `--portion-g 180` to `predict.py` to scale the model's estimated energy density to a user-provided serving weight. The model uses frozen ImageNet features and regularized linear heads, with regularization selected by cross-validation on training data. It does not fine-tune the image backbone on this small dataset. The current downloaded subset has 1,885 training images and 25 official test images; the tiny held-out set makes the reported test metrics noisy, so treat the model as an experiment rather than a reliable nutrition tracker.
