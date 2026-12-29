
def analyze_relationships(df, column_types):

    relationship_report = {}

    # Get all numerical columns
    numerical_columns = [
        column
        for column, data_type in column_types.items()
        if data_type == "numerical"
    ]

    if len(numerical_columns) < 2:
        return relationship_report

    # Calculate correlation matrix
    correlation_matrix = df[numerical_columns].corr(
        method="pearson"
    )

    relationship_report["correlation_matrix"] = (
        correlation_matrix.round(2).to_dict()
    )

    # Identify strong relationships
    strong_relationships = []

    for i in range(len(numerical_columns)):

        for j in range(i + 1, len(numerical_columns)):

            col1 = numerical_columns[i]
            col2 = numerical_columns[j]

            correlation = correlation_matrix.loc[col1, col2]

            if abs(correlation) >= 0.7:

                strong_relationships.append({
                    "column_1": col1,
                    "column_2": col2,
                    "correlation": round(correlation, 2)
                })

    relationship_report["strong_relationships"] = (
        strong_relationships
    )

    return relationship_report
