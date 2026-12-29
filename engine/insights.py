
def generate_insights(
    df,
    quality_report,
    statistics_report,
    distribution_report,
    relationship_report
):

    insights = []

    # 1. Data quality insights
    missing_values = quality_report["missing_values"]

    for column, count in missing_values.items():

        if count > 0:
            insights.append(
                f"{column} contains {count} missing values."
            )

    duplicates = quality_report["duplicate_rows"]

    if duplicates > 0:
        insights.append(
            f"Dataset contains {duplicates} duplicate rows."
        )

    # 2. Statistical insights
    for column, stats in statistics_report.items():

        insights.append(
            f"{column} has an average of {stats['mean']} "
            f"and a median of {stats['median']}."
        )

    # 3. Distribution insights
    for column, report in distribution_report.items():

        if "outlier_count" in report:

            count = report["outlier_count"]

            if count > 0:
                insights.append(
                    f"{column} contains {count} potential outliers."
                )

    # 4. Relationship insights
    strong_relationships = relationship_report.get(
        "strong_relationships", []
    )

    for relationship in strong_relationships:

        col1 = relationship["column_1"]
        col2 = relationship["column_2"]
        correlation = relationship["correlation"]

        direction = (
            "positive" if correlation > 0 else "negative"
        )

        insights.append(
            f"{col1} and {col2} have a strong "
            f"{direction} correlation ({correlation})."
        )

    return insights
