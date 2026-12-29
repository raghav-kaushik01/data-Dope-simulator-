
def analyze_quality(df):

    quality_report = {}

    # Missing values
    missing = df.isnull().sum()

    # Duplicate rows
    duplicates = df.duplicated().sum()

    # Missing percentage
    missing_percentage = (missing / len(df)) * 100 if len(df) else missing

    quality_report["missing_values"] = missing.to_dict()

    quality_report["missing_percentage"] = (
        missing_percentage.round(2).to_dict()
    )

    quality_report["duplicate_rows"] = int(duplicates)

    quality_report["total_rows"] = len(df)

    quality_report["total_columns"] = len(df.columns)

    return quality_report
