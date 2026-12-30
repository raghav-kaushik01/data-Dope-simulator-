
import pandas as pd


def evaluate_fairness(
    real_df,
    synthetic_df,
    sensitive_column,
    target_column,
    positive_value=1
):

    required_columns = [
        sensitive_column,
        target_column
    ]

    for column in required_columns:
        if column not in real_df.columns:
            raise ValueError(
                f"{column} missing in real dataset."
            )

        if column not in synthetic_df.columns:
            raise ValueError(
                f"{column} missing in synthetic dataset."
            )

    def calculate_metrics(df):

        data = df[required_columns].dropna().copy()

        total = len(data)

        if total == 0:
            raise ValueError("No valid records available.")

        group_metrics = []

        for group, group_data in data.groupby(
            sensitive_column
        ):

            group_size = len(group_data)

            representation = (
                group_size / total
            ) * 100

            positive_count = (
                group_data[target_column] == positive_value
            ).sum()

            positive_rate = (
                positive_count / group_size
            ) * 100

            group_metrics.append({
                "Group": str(group),
                "Representation (%)": representation,
                "Positive Outcome Rate (%)": positive_rate,
                "Records": group_size
            })

        return pd.DataFrame(group_metrics)

    real_metrics = calculate_metrics(real_df)
    synthetic_metrics = calculate_metrics(synthetic_df)

    comparison = real_metrics.merge(
        synthetic_metrics,
        on="Group",
        how="outer",
        suffixes=("_Real", "_Synthetic")
    )

    comparison["Representation Difference"] = (
        comparison["Representation (%)_Real"]
        - comparison["Representation (%)_Synthetic"]
    ).abs()

    comparison["Outcome Rate Difference"] = (
        comparison["Positive Outcome Rate (%)_Real"]
        - comparison["Positive Outcome Rate (%)_Synthetic"]
    ).abs()

    return comparison
