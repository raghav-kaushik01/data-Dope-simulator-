
import pandas as pd


def classify_columns(df):

    column_types = {}

    for column in df.columns:

        series = df[column].dropna()
        column_name = column.lower().strip()

        # 1. Empty columns
        if series.empty:
            column_types[column] = "unknown"
            continue

        # 2. Identifier detection
        identifier_keywords = [
            "id", "uuid", "roll_no", "rollno",
            "registration_no", "student_id",
            "customer_id", "employee_id"
        ]

        if (
            column_name in identifier_keywords
            or column_name.endswith("_id")
            or column_name.endswith("_no")
        ):
            column_types[column] = "identifier"
            continue

        # 3. Datetime detection
        if pd.api.types.is_datetime64_any_dtype(df[column]):
            column_types[column] = "datetime"
            continue

        if "date" in column_name or "time" in column_name:

            converted_dates = pd.to_datetime(
                series,
                errors="coerce"
            )

            if converted_dates.notna().mean() >= 0.8:
                column_types[column] = "datetime"
                continue

        # 4. Numerical detection
        if pd.api.types.is_numeric_dtype(df[column]):
            column_types[column] = "numerical"
            continue

        # 5. Text and categorical detection
        unique_values = series.nunique()
        total_values = len(series)

        text_keywords = [
            "name", "description", "address",
            "comment", "feedback", "email"
        ]

        if any(keyword in column_name for keyword in text_keywords):
            column_types[column] = "text"

        elif unique_values <= min(
            20, max(2, int(total_values * 0.2))
        ):
            column_types[column] = "categorical"

        else:
            column_types[column] = "text"

    return column_types
