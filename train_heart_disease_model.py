import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET = "heart_disease"


def load_dataset(path: Path) -> pd.DataFrame:
    data = pd.read_excel(path)
    if TARGET not in data.columns:
        raise ValueError(f"Target column '{TARGET}' was not found.")
    if data.isna().sum().sum():
        raise ValueError("The dataset contains missing values.")
    if set(data[TARGET].dropna().unique()) != {0, 1}:
        raise ValueError("The target must contain only 0 and 1.")
    return data


def build_pipeline(model, categorical_columns, numerical_columns):
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
            ("numerical", StandardScaler(), numerical_columns),
        ]
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def train(data: pd.DataFrame, output_directory: Path) -> dict:
    features = data.drop(columns=[TARGET])
    if "index" in features.columns:
        features = features.drop(columns=["index"])

    categorical_columns = features.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numerical_columns = [column for column in features.columns if column not in categorical_columns]

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        data[TARGET],
        test_size=0.20,
        random_state=42,
        stratify=data[TARGET],
    )

    candidates = {
        "logistic_regression": LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = {}
    fitted = {}
    for name, model in candidates.items():
        pipeline = build_pipeline(model, categorical_columns, numerical_columns)
        cross_validation = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=5,
            scoring="roc_auc",
            n_jobs=-1,
        )
        pipeline.fit(X_train, y_train)
        probability = pipeline.predict_proba(X_test)[:, 1]
        prediction = pipeline.predict(X_test)

        results[name] = {
            "cross_validation_roc_auc_mean": float(cross_validation.mean()),
            "cross_validation_roc_auc_std": float(cross_validation.std()),
            "test_accuracy": float(accuracy_score(y_test, prediction)),
            "test_precision": float(precision_score(y_test, prediction, zero_division=0)),
            "test_recall": float(recall_score(y_test, prediction, zero_division=0)),
            "test_roc_auc": float(roc_auc_score(y_test, probability)),
            "confusion_matrix": confusion_matrix(y_test, prediction).tolist(),
            "classification_report": classification_report(
                y_test,
                prediction,
                target_names=["No heart disease", "Heart disease"],
                output_dict=True,
                zero_division=0,
            ),
        }
        fitted[name] = pipeline

    best_name = max(
        results,
        key=lambda name: results[name]["cross_validation_roc_auc_mean"],
    )
    best_model = fitted[best_name]

    output_directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, output_directory / "heart_disease_model.joblib")

    report = {
        "dataset_rows": int(len(data)),
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "target_counts": data[TARGET].value_counts().sort_index().to_dict(),
        "feature_columns": features.columns.tolist(),
        "categorical_columns": categorical_columns,
        "numerical_columns": numerical_columns,
        "models": results,
        "selected_model": best_name,
    }
    (output_directory / "model_metrics.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report


def predict(model_path: Path, values: dict) -> dict:
    model = joblib.load(model_path)
    input_frame = pd.DataFrame([values])
    probability = float(model.predict_proba(input_frame)[0, 1])
    prediction = int(model.predict(input_frame)[0])
    return {
        "heart_disease": prediction,
        "prediction_label": "Heart disease" if prediction == 1 else "No heart disease",
        "heart_disease_probability": probability,
    }


def main() -> None:
    project_directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train and evaluate a heart disease prediction model.")
    parser.add_argument(
        "--data",
        type=Path,
        default=project_directory / "hospital_synthetic_dataset.xlsx",
        help="Path to the Excel dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_directory,
        help="Directory for the model and metrics report.",
    )
    args = parser.parse_args()

    data = load_dataset(args.data)
    report = train(data, args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
