
import pandas as pd
import numpy as np
from scipy.stats import ks_2samp


def compare_distributions(real_df, synthetic_df):

    common_columns = real_df.columns.intersection(
        synthetic_df.columns
    )

    results = []

    for column in common_columns:

        real = real_df[column].dropna()
        synthetic = synthetic_df[column].dropna()

        if real.empty or synthetic.empty:
            continue

        # Numerical distribution comparison
        if (
            pd.api.types.is_numeric_dtype(real_df[column])
            and pd.api.types.is_numeric_dtype(synthetic_df[column])
        ):

            ks_result = ks_2samp(real, synthetic)

            ks_score = ks_result.statistic

            similarity = 1 - ks_score

            results.append({
                "Column": column,
                "Type": "Numerical",
                "Metric": "KS Statistic",
                "Difference": ks_score,
                "Similarity (%)": similarity * 100
            })

        # Categorical distribution comparison
        else:

            real_dist = (
                real.astype(str).value_counts(normalize=True)
            )

            synthetic_dist = (
                synthetic.astype(str).value_counts(normalize=True)
            )

            categories = real_dist.index.union(
                synthetic_dist.index
            )

            real_dist = real_dist.reindex(
                categories, fill_value=0
            )

            synthetic_dist = synthetic_dist.reindex(
                categories, fill_value=0
            )

            tvd = 0.5 * np.abs(
                real_dist - synthetic_dist
            ).sum()

            similarity = 1 - tvd

            results.append({
                "Column": column,
                "Type": "Categorical",
                "Metric": "Total Variation Distance",
                "Difference": tvd,
                "Similarity (%)": similarity * 100
            })

    return pd.DataFrame(results)
