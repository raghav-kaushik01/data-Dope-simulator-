
def analyze_distributions(df, column_types):

    distribution_report = {}

    for column, data_type in column_types.items():

        if data_type == "numerical":

            series = df[column].dropna()

            if series.empty:
                continue

            # Interquartile Range
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1

            # Outlier boundaries
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr

            outliers = series[
                (series < lower_bound) |
                (series > upper_bound)
            ]

            distribution_report[column] = {
                "skewness": round(series.skew(), 2),
                "kurtosis": round(series.kurtosis(), 2),
                "lower_bound": round(lower_bound, 2),
                "upper_bound": round(upper_bound, 2),
                "outlier_count": int(len(outliers)),
                "outlier_values": outliers.tolist()
            }

        elif data_type == "categorical":

            distribution_report[column] = {
                "value_counts": df[column].value_counts(
                    dropna=False
                ).to_dict()
            }

    return distribution_report
