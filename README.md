# Heart Disease Prediction (KNN + Streamlit)

An educational machine-learning project that demonstrates binary classification using a K-Nearest Neighbors (KNN) model and a Streamlit interface.

> **Medical disclaimer:** This is a student learning project, not a medical device. It must not be used for diagnosis, treatment, or health decisions.

## Features
- Data loading and removal of exact duplicate rows.
- StandardScaler + KNN pipeline.
- Stratified train/test split.
- Comparison of K values (1–10) using 5-fold stratified cross-validation on training data.
- Held-out test evaluation using Accuracy, F1-score, and a confusion matrix.
- Streamlit interface for entering sample feature values.

## Dataset
The project uses `heart.csv`, downloaded from Kaggle. The original Kaggle page/source URL was not retained, so no source link is claimed here. **The dataset file is not included in this repository yet.** Place the CSV beside `app.py` and `model.py` before running the project. Check the original dataset's license/terms before redistributing it publicly.

The supplied CSV had 1,025 rows; after removing exact duplicate rows, 302 remained.

## Tech stack
- Python
- Pandas
- Scikit-learn
- Streamlit

## Run locally
1. Clone the repository:
   ```bash
   git clone https://github.com/Mahmoudhanafy00/Heart-Disease-Prediction.git
   cd Heart-Disease-Prediction
   ```
2. Put `heart.csv` in this folder.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Start the app:
   ```bash
   streamlit run app.py
   ```

Run model evaluation in the terminal with `python model.py`.

## Project structure
```text
Heart-Disease-Prediction/
├── app.py
├── model.py
├── heart.csv       # add locally; not committed yet
├── requirements.txt
├── .gitignore
└── README.md
```

## Implementation notes
- `model.py` handles data preparation, cross-validation, training, and evaluation.
- `app.py` provides the Streamlit interface and imports the training workflow from `model.py`.
- The Streamlit interface was created with AI assistance and integrated with the model code. The author wrote and understands the model experimentation/evaluation script in `model.py`.
- The displayed model score is not a clinically calibrated probability.
