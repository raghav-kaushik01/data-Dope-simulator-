
import pandas as pd
import numpy as np


def compare_numeric_statistics(real_df, synthetic_df):

    numeric_columns = real_df.select_dtypes(
        include="number"
    ).columns.intersection(
        synthetic_df.select_dtypes(include="number").columns
    )

    results = []

    for column in numeric_columns:

        real = real_df[column].dropna()
        synthetic = synthetic_df[column].dropna()

        if real.empty or synthetic.empty:
            continue

        real_mean = real.mean()
        synthetic_mean = synthetic.mean()

        real_std = real.std()
        synthetic_std = synthetic.std()

        mean_difference = abs(real_mean - synthetic_mean)

        if real_mean != 0:
            mean_error = (
                mean_difference / abs(real_mean)
            ) * 100
        else:
            mean_error = np.nan

        results.append({
            "Column": column,
            "Real Mean": real_mean,
            "Synthetic Mean": synthetic_mean,
            "Mean Error (%)": mean_error,
            "Real Median": real.median(),
            "Synthetic Median": synthetic.median(),
            "Real Std": real_std,
            "Synthetic Std": synthetic_std,
            "Real Min": real.min(),
            "Synthetic Min": synthetic.min(),
            "Real Max": real.max(),
            "Synthetic Max": synthetic.max()
        })

    return pd.DataFrame(results)
