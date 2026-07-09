import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "target"
ALTERNATE_TARGET_COLUMNS = ("AHD", "HeartDisease")
MODEL_PATH = Path("heart_disease_model.joblib")


def load_data(csv_path: Path) -> pd.DataFrame:
    data = pd.read_csv(csv_path)

    data = data.loc[:, ~data.columns.str.startswith("Unnamed")]

    if TARGET_COLUMN not in data.columns:
        for column in ALTERNATE_TARGET_COLUMNS:
            if column in data.columns:
                data = data.rename(columns={column: TARGET_COLUMN})
                break

    if TARGET_COLUMN not in data.columns:
        raise ValueError(
            f"CSV must include a '{TARGET_COLUMN}' column, or one of: "
            f"{', '.join(ALTERNATE_TARGET_COLUMNS)}."
        )

    data[TARGET_COLUMN] = normalize_target(data[TARGET_COLUMN])
    return data


def normalize_target(target: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(target):
        return target

    normalized = target.astype(str).str.strip().str.lower()
    mapped = normalized.map(
        {
            "yes": 1,
            "y": 1,
            "true": 1,
            "present": 1,
            "1": 1,
            "no": 0,
            "n": 0,
            "false": 0,
            "absent": 0,
            "0": 0,
        }
    )

    if mapped.isna().any():
        bad_values = sorted(target[mapped.isna()].dropna().astype(str).unique())
        raise ValueError(f"Could not convert target values: {bad_values}")

    return mapped


def build_model(features: pd.DataFrame) -> Pipeline:
    numeric_features = features.select_dtypes(include=["int64", "float64"]).columns
    categorical_features = features.select_dtypes(include=["object", "category"]).columns

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_features),
            ("categorical", categorical_transformer, categorical_features),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=250,
                    max_depth=8,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def train(csv_path: Path, model_path: Path) -> None:
    data = load_data(csv_path)
    features = data.drop(columns=[TARGET_COLUMN])
    labels = data[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    model = build_model(features)
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)

    print(f"Accuracy: {accuracy_score(y_test, predictions):.3f}")
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))
    print("\nClassification report:")
    print(classification_report(y_test, predictions))

    joblib.dump(model, model_path)
    print(f"\nSaved trained model to: {model_path.resolve()}")


def predict(model_path: Path, patient_values: dict[str, object]) -> None:
    model = joblib.load(model_path)
    patient = pd.DataFrame([patient_values])

    prediction = model.predict(patient)[0]
    probability = model.predict_proba(patient)[0][1]

    result = "High risk of heart disease" if prediction == 1 else "Low risk of heart disease"
    print(f"Prediction: {result}")
    print(f"Estimated probability: {probability:.3f}")


def parse_patient_values(raw_values: list[str]) -> dict[str, object]:
    patient_values = {}

    for value in raw_values:
        if "=" not in value:
            raise ValueError("Patient values must use key=value format.")

        key, raw = value.split("=", 1)
        patient_values[key] = to_number_when_possible(raw)

    return patient_values


def to_number_when_possible(value: str) -> object:
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and use a heart disease prediction model."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train the model from a CSV file.")
    train_parser.add_argument("--csv", required=True, type=Path, help="Training CSV path.")
    train_parser.add_argument(
        "--model",
        default=MODEL_PATH,
        type=Path,
        help="Where to save the trained model.",
    )

    predict_parser = subparsers.add_parser(
        "predict",
        help="Predict one patient from key=value inputs matching your CSV columns.",
    )
    predict_parser.add_argument(
        "--model",
        default=MODEL_PATH,
        type=Path,
        help="Path to a saved model.",
    )
    predict_parser.add_argument(
        "values",
        nargs="+",
        help="Patient values, for example: age=63 sex=1 cp=3 trestbps=145",
    )

    args = parser.parse_args()

    if args.command == "train":
        train(args.csv, args.model)
    elif args.command == "predict":
        predict(args.model, parse_patient_values(args.values))


if __name__ == "__main__":
    main()
