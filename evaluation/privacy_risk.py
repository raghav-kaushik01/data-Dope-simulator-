
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors


def evaluate_privacy_risk(real_df, synthetic_df):

    common_columns = real_df.columns.intersection(
        synthetic_df.columns
    )

    if len(common_columns) == 0:
        raise ValueError("No common columns found.")

    real = real_df[common_columns].copy()
    synthetic = synthetic_df[common_columns].copy()

    # Use only numerical columns for distance analysis
    numeric_columns = real.select_dtypes(
        include="number"
    ).columns.intersection(
        synthetic.select_dtypes(include="number").columns
    )

    if len(numeric_columns) == 0:
        raise ValueError(
            "No common numerical columns available."
        )

    real_numeric = real[numeric_columns].replace(
        [np.inf, -np.inf], np.nan
    )

    synthetic_numeric = synthetic[numeric_columns].replace(
        [np.inf, -np.inf], np.nan
    )

    # Remove columns that are completely missing
    valid_columns = [
        col for col in numeric_columns
        if real_numeric[col].notna().any()
        and synthetic_numeric[col].notna().any()
    ]

    if not valid_columns:
        raise ValueError(
            "No usable numerical columns found."
        )

    real_numeric = real_numeric[valid_columns]
    synthetic_numeric = synthetic_numeric[valid_columns]

    # Impute missing values using real dataset statistics
    imputer = SimpleImputer(strategy="median")

    real_imputed = imputer.fit_transform(real_numeric)
    synthetic_imputed = imputer.transform(synthetic_numeric)

    # Scale using real dataset statistics
    scaler = StandardScaler()

    real_scaled = scaler.fit_transform(real_imputed)
    synthetic_scaled = scaler.transform(synthetic_imputed)

    # Find nearest real record for every synthetic record
    neighbors = NearestNeighbors(
        n_neighbors=1,
        metric="euclidean"
    )

    neighbors.fit(real_scaled)

    distances, indices = neighbors.kneighbors(
        synthetic_scaled
    )

    nearest_distances = distances.flatten()

    # Exact duplicate detection across common columns
    real_records = set(
        map(tuple, real.astype(str).to_numpy())
    )

    synthetic_records = list(
        map(tuple, synthetic.astype(str).to_numpy())
    )

    duplicate_count = sum(
        record in real_records
        for record in synthetic_records
    )

    duplicate_percentage = (
        duplicate_count / len(synthetic_records)
    ) * 100

    return {
        "synthetic_records": len(synthetic),
        "exact_duplicates": duplicate_count,
        "duplicate_percentage": duplicate_percentage,
        "average_nearest_distance": float(
            np.mean(nearest_distances)
        ),
        "minimum_nearest_distance": float(
            np.min(nearest_distances)
        ),
        "median_nearest_distance": float(
            np.median(nearest_distances)
        )
    }
