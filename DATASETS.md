# Dataset research

## Recommended starting point: Nutrition5k

Nutrition5k is the best fit for the calorie and portion-estimation part: it has 5,006 plates, RGB/depth imagery, ingredient-level gram weights, total mass, calories, and an official train/test split. The public full archive is about 181.4 GB, so it is a substantial download. Start with the metadata and a focused image subset rather than pulling the whole archive immediately. The source describes the dataset as CC BY 4.0 and notes that it is mostly California cafeteria food, so it will not represent every cuisine or phone-photo style.

- [Official dataset repository and download instructions](https://github.com/google-research-datasets/Nutrition5k)
- [Nutrition5k paper](https://arxiv.org/abs/2103.03375)

## Classification supplement: Food-101

Food-101 provides 101,000 images across 101 dish categories, with 750 training and 250 test images per category. It is useful for a starter dish classifier, but it has no portion weights or calorie targets, so it cannot train the calorie model by itself. The official page does not state a dataset license; check its terms before using it beyond research/prototyping.

- [Official Food-101 page and download](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/)

## Nutrition lookup: USDA FoodData Central

Use FoodData Central as a nutrition reference for foods/ingredients, not as an image-training set. Its API supports food search and details lookups; an API key is required. USDA says its data are public domain (CC0) and asks products to cite FoodData Central.

- [FoodData Central API guide](https://fdc.nal.usda.gov/api-guide/)
- [FoodData Central downloadable data](https://fdc.nal.usda.gov/download-datasets/)

## Suggested training path

1. Begin with Nutrition5k metadata and overhead RGB images to establish a calorie/weight baseline.
2. Evaluate on its official split and report calorie error (kcal) and mass error (g).
3. Add a classification model or pretrained vision backbone for broader food naming. Avoid treating a class label as a portion size.
4. Collect opt-in user corrections (food label and measured/confirmed portion) to adapt beyond cafeteria plates and improve tracker relevance.

Nutrition5k's official repository also provides a nutrition regression evaluation script.

## Downloaded starter subset

The workspace initially contained 100 training and 25 test images. More official overhead RGB images were already present locally, so the current `manifest.csv` and `cleaned_manifest.csv` now use all 1,885 available training images and 25 available official test images, joined to Nutrition5k labels. The full archive was not downloaded. Since only 25 test images are available, held-out scores have high uncertainty.

To rebuild the manifest after changing the selected IDs:

```bash
.venv/bin/python scripts/build_nutrition5k_manifest.py
.venv/bin/python scripts/prepare_dataset.py
```
