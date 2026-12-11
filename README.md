# AI Fruit Freshness & Shelf-Life Prediction

A Machine Learning course project. Upload a photo of a fruit and the app names it, says whether it looks Fresh or Rotten, and, for Hass avocado, estimates how many days are left before it passes optimal ripeness.

**Live demo:** https://fruit-freshness-app-dybjsb4c3a6sv4fxcpwsqk.streamlit.app

> Visual estimates only. This is **not** a food safety test.

## What it does

| Tab | Function |
|---|---|
| Freshness | Recognizes the fruit (CLIP), classifies Fresh / Rotten for six fruits (EfficientNet-B0), and shows a Grad-CAM heatmap of the regions that influenced the decision |
| Avocado Shelf-Life | Predicts the days left from a photo and the storage condition (10 °C, 20 °C, ambient), with a per-fruit tracking log you can download as CSV |
| 5 ML Models | Compares five supervised models (Logistic Regression, KNN, SVM, Decision Tree, Random Forest) with a safe / at-risk confusion matrix |
| About | Models, results, data sources and limitations |

## Pipeline

1. **Recognition:** pretrained CLIP ViT-B/32 compares the photo with 52 fruit labels and 13 non-fruit labels. Non-fruit images are rejected, and low-confidence results are reported as "not sure".
2. **Condition:** EfficientNet-B0 (transfer learning) for apple, banana, mango, orange, strawberry and tomato.
3. **Shelf life:** EfficientNet-B0 image features plus a one-hot storage vector go through a small regression head that outputs the days left.
4. **Explanation:** Grad-CAM on the final feature maps of the condition model.

## Results

All numbers come from held-out test images of the **same datasets used for training**. Performance on phone photos has not been measured and may be lower.

**Avocado shelf life** (unseen avocados, mean absolute error in days)

| Method | Test MAE |
|---|---|
| Storage condition only | 3.16 |
| Elapsed-time baseline | 1.44 |
| Image + storage (ours) | **1.30** |

54.8% of predictions were within one day, and the ±2.1-day range contained the true value for 82.3% of test images.

**Condition (Fresh / Rotten, 6 fruits):** test macro-F1 **0.995** on 1,012 images.

**Three classes (Fresh / Semi-Fresh / Rotten, 5 fruits, 530 test images):** a fine-tuned EfficientNet-B0 reached macro-F1 **0.921** (baseline 0.502). This model is evaluated offline and is not part of the app yet.

**Five classical models** on frozen EfficientNet-B0 features (same 530 test images; settings chosen on validation data, test set opened once):

| Model | Accuracy | Macro-F1 |
|---|---|---|
| SVM | **0.891** | 0.887 |
| Logistic Regression | 0.879 | 0.877 |
| Random Forest | 0.851 | 0.846 |
| KNN | 0.811 | 0.805 |
| Decision Tree | 0.719 | 0.714 |

In the safe / at-risk view (Fresh = safe; Semi-Fresh or Rotten = at risk), the SVM judged 36 of 332 at-risk images as safe and raised 4 false alarms. The gap between SVM and Logistic Regression is about six images, so we do not claim a reliable difference between them.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app expects `condition6_best.pt` and `shelf_life_best.pt` next to `app.py`. The first run downloads the CLIP weights.

## Data sources

- [Fruits and Vegetables dataset (Kaggle, M. Mukhiddinov)](https://www.kaggle.com/datasets/muhriddinmuxiddinov/fruits-and-vegetables-dataset)
- [Hass Avocado Ripening Photographic Dataset, Xavier, Rodrigues & Silva, CC BY 4.0](https://data.mendeley.com/datasets/3xd9n945v8/1)
- AgriFreshNET (Mendeley Data, CC BY 4.0, doi: 10.17632/42m5tb7yv9.1), used for the three-class experiments

## Limitations

- Models were tested only on images from their source datasets.
- Near-duplicate images were grouped before splitting, but related images across subsets cannot be fully ruled out.
- Shelf-life estimation covers only Hass avocado, and its end point is a ripeness stage, not spoilage.
- The deployed condition model has two classes. The three-class model and the classical classifiers are offline experiments.
- The system judges appearance only.

## Next steps

- Evaluate on independently collected phone photos.
- Add the Semi-Fresh class and a "not sure" answer to the app.
- Record multi-day sequences of the same fruits under documented storage conditions.
