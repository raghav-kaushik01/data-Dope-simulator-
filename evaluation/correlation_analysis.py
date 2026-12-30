
import pandas as pd
import numpy as np


def compare_correlations(real_df, synthetic_df):

    real_numeric = real_df.select_dtypes(
        include="number"
    )

    synthetic_numeric = synthetic_df.select_dtypes(
        include="number"
    )

    common_columns = real_numeric.columns.intersection(
        synthetic_numeric.columns
    )

    if len(common_columns) < 2:
        raise ValueError(
            "At least two common numerical columns are required."
        )

    real_corr = real_numeric[common_columns].corr(
        method="pearson"
    )

    synthetic_corr = synthetic_numeric[common_columns].corr(
        method="pearson"
    )

    differences = (real_corr - synthetic_corr).abs()

    # Ignore diagonal values (a column correlated with itself)
    mask = np.triu(
        np.ones(differences.shape, dtype=bool),
        k=1
    )

    pair_differences = differences.where(mask)

    results = []

    for column1 in common_columns:
        for column2 in common_columns:

            if column1 >= column2:
                continue

            real_value = real_corr.loc[column1, column2]
            synthetic_value = synthetic_corr.loc[
                column1, column2
            ]

            if pd.isna(real_value) or pd.isna(synthetic_value):
                continue

            difference = abs(
                real_value - synthetic_value
            )

            results.append({
                "Column 1": column1,
                "Column 2": column2,
                "Real Correlation": real_value,
                "Synthetic Correlation": synthetic_value,
                "Difference": difference,
                "Similarity (%)": (1 - difference) * 100
            })

    return pd.DataFrame(results)
