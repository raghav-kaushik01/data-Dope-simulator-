
def analyze_statistics(df, column_types):

    statistics_report = {}

    for column, data_type in column_types.items():

        # Only analyze numerical columns
        if data_type != "numerical":
            continue

        series = df[column].dropna()

        if series.empty:
            continue

        statistics_report[column] = {
            "mean": round(series.mean(), 2),
            "median": round(series.median(), 2),
            "mode": series.mode().tolist(),
            "standard_deviation": round(series.std(), 2),
            "variance": round(series.var(), 2),
            "minimum": round(series.min(), 2),
            "maximum": round(series.max(), 2),
            "q1": round(series.quantile(0.25), 2),
            "q2": round(series.quantile(0.50), 2),
            "q3": round(series.quantile(0.75), 2)
        }

    return statistics_report
