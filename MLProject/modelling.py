from pathlib import Path
import os

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "ihsgstockdata_preprocessing"
EXPERIMENT_NAME = "IHSG Stock Direction CI"
FEATURE_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "return_1d",
    "ma_5",
    "ma_10",
    "volatility_5",
    "price_range",
    "volume_change",
]
TARGET_COLUMN = "target_direction"


def load_data(data_dir: Path = DATA_DIR):
    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    return (
        train_df[FEATURE_COLUMNS],
        train_df[TARGET_COLUMN],
        test_df[FEATURE_COLUMNS],
        test_df[TARGET_COLUMN],
    )


def fit_and_evaluate():
    x_train, y_train, x_test, y_test = load_data()
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions)
    print(f"Accuracy: {accuracy:.4f}")
    print(report)
    return model


def train_model():
    mlflow.sklearn.autolog()

    if os.environ.get("MLFLOW_RUN_ID"):
        return fit_and_evaluate()

    mlflow.set_tracking_uri((PROJECT_DIR / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name="ci_random_forest_ihsg"):
        return fit_and_evaluate()


if __name__ == "__main__":
    train_model()
