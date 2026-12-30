
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


def evaluate_ml_utility(
    real_df,
    synthetic_df,
    target_column
):

    if target_column not in real_df.columns:
        raise ValueError("Target column missing in real data.")

    if target_column not in synthetic_df.columns:
        raise ValueError("Target column missing in synthetic data.")

    # Common feature columns
    features = [
        col for col in real_df.columns
        if col != target_column and col in synthetic_df.columns
    ]

    if not features:
        raise ValueError("No common feature columns found.")

    real_data = real_df[features + [target_column]].copy()
    synthetic_data = synthetic_df[features + [target_column]].copy()

    real_data = real_data.dropna(subset=[target_column])
    synthetic_data = synthetic_data.dropna(subset=[target_column])

    X_real = real_data[features]
    y_real = real_data[target_column]

    X_synthetic = synthetic_data[features]
    y_synthetic = synthetic_data[target_column]

    # Ensure the same classes exist in both datasets
    common_classes = set(y_real.unique()) & set(y_synthetic.unique())

    real_mask = y_real.isin(common_classes)
    synthetic_mask = y_synthetic.isin(common_classes)

    X_real = X_real.loc[real_mask]
    y_real = y_real.loc[real_mask]

    X_synthetic = X_synthetic.loc[synthetic_mask]
    y_synthetic = y_synthetic.loc[synthetic_mask]

    if len(common_classes) < 2:
        raise ValueError("At least two common target classes are required.")

    # Split real data
    X_train, X_test, y_train, y_test = train_test_split(
        X_real,
        y_real,
        test_size=0.25,
        random_state=42,
        stratify=y_real
    )

    numeric_features = X_real.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_features = [
        col for col in features
        if col not in numeric_features
    ]

    def create_model():

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ])

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        preprocessing = ColumnTransformer([
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features)
        ])

        return Pipeline([
            ("preprocessing", preprocessing),
            ("model", RandomForestClassifier(
                n_estimators=100,
                random_state=42
            ))
        ])

    # Model A: Train on real data
    real_model = create_model()
    real_model.fit(X_train, y_train)

    real_predictions = real_model.predict(X_test)

    # Model B: Train on synthetic data
    synthetic_model = create_model()
    synthetic_model.fit(X_synthetic, y_synthetic)

    synthetic_predictions = synthetic_model.predict(X_test)

    return {
        "real_data_model": {
            "accuracy": accuracy_score(y_test, real_predictions),
            "f1_score": f1_score(
                y_test, real_predictions, average="weighted"
            )
        },
        "synthetic_data_model": {
            "accuracy": accuracy_score(y_test, synthetic_predictions),
            "f1_score": f1_score(
                y_test, synthetic_predictions, average="weighted"
            )
        }
    }

