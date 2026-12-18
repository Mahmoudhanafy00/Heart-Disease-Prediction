"""Train and evaluate a KNN heart-disease classification model."""
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).resolve().parent / "heart.csv"
FEATURE_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]


def load_data():
    """Load the CSV, remove exact duplicate rows, and separate features/target."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Put heart.csv beside model.py."
        )
    data = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    missing = set(FEATURE_COLUMNS + ["target"]) - set(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    return data[FEATURE_COLUMNS], data["target"]


def train_and_evaluate():
    """Select k by cross-validation on training data, then test once."""
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = {}
    for k in range(1, 11):
        candidate = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
        scores = cross_val_score(candidate, X_train, y_train, cv=cv, scoring="f1")
        cv_scores[k] = float(scores.mean())

    best_k = max(cv_scores, key=cv_scores.get)
    pipeline = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=best_k))
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    metrics = {
        "best_k": best_k,
        "cv_f1": cv_scores[best_k],
        "accuracy": accuracy_score(y_test, predictions),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "test_size": len(y_test),
        "dataset_size": len(X),
    }
    return pipeline, metrics


if __name__ == "__main__":
    _, results = train_and_evaluate()
    print(f"Selected k: {results['best_k']}")
    print(f"Cross-validation F1 (training data): {results['cv_f1']:.3f}")
    print(f"Test accuracy: {results['accuracy']:.3f}")
    print(f"Test F1: {results['f1']:.3f}")
    print("Confusion matrix:")
    print(results["confusion_matrix"])
