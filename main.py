
# ============================================
# DATA DOPPELGANGER
# STAGE 1: DATA INTELLIGENCE ENGINE
# ============================================

# Import all engine modules

from engine.ingestion import load_csv
from engine.classification import classify_columns
from engine.quality import analyze_quality
from engine.statistics import analyze_statistics
from engine.distributions import analyze_distributions
from engine.relationships import analyze_relationships
from engine.insights import generate_insights


def main():

    try:

        # ====================================
        # MODULE 1: DATA INGESTION
        # ====================================

        df = load_csv("data/raw/students.csv")

        print("\n" + "=" * 55)
        print("          DATA DOPPELGANGER")
        print("       DATA INTELLIGENCE ENGINE")
        print("=" * 55)

        print("\n[1] DATASET INFORMATION")
        print("-" * 55)

        print("Dataset loaded successfully!")
        print("Total Rows:", df.shape[0])
        print("Total Columns:", df.shape[1])
        print("Column Names:", df.columns.tolist())

        print("\nDATA PREVIEW")
        print(df.head())


        # ====================================
        # MODULE 2: COLUMN CLASSIFICATION
        # ====================================

        column_types = classify_columns(df)

        print("\n[2] COLUMN CLASSIFICATION")
        print("-" * 55)

        for column, data_type in column_types.items():
            print(f"{column}: {data_type}")


        # ====================================
        # MODULE 3: DATA QUALITY
        # ====================================

        quality_report = analyze_quality(df)

        print("\n[3] DATA QUALITY ANALYSIS")
        print("-" * 55)

        print("Missing Values:")

        for column, count in quality_report["missing_values"].items():
            print(f"{column}: {count}")

        print("\nMissing Percentage:")

        for column, percentage in quality_report["missing_percentage"].items():
            print(f"{column}: {percentage}%")

        print("Duplicate Rows:", quality_report["duplicate_rows"])
        print("Total Rows:", quality_report["total_rows"])
        print("Total Columns:", quality_report["total_columns"])


        # ====================================
        # MODULE 4: STATISTICAL ANALYSIS
        # ====================================

        statistics_report = analyze_statistics(df, column_types)

        print("\n[4] STATISTICAL ANALYSIS")
        print("-" * 55)

        for column, stats in statistics_report.items():

            print(f"\n{column}")

            for metric, value in stats.items():
                print(f"{metric}: {value}")


        # ====================================
        # MODULE 5: DISTRIBUTION ANALYSIS
        # ====================================

        distribution_report = analyze_distributions(
            df, column_types
        )

        print("\n[5] DISTRIBUTION ANALYSIS")
        print("-" * 55)

        for column, report in distribution_report.items():

            print(f"\n{column}")

            for metric, value in report.items():
                print(f"{metric}: {value}")


        # ====================================
        # MODULE 6: RELATIONSHIP ANALYSIS
        # ====================================

        relationship_report = analyze_relationships(
            df, column_types
        )

        print("\n[6] RELATIONSHIP ANALYSIS")
        print("-" * 55)

        for section, result in relationship_report.items():

            print(f"\n{section}:")
            print(result)


        # ====================================
        # MODULE 7: AUTOMATED INSIGHTS
        # ====================================

        insights = generate_insights(
            df,
            quality_report,
            statistics_report,
            distribution_report,
            relationship_report
        )

        print("\n[7] AUTOMATED INSIGHTS")
        print("-" * 55)

        if insights:

            for i, insight in enumerate(insights, start=1):
                print(f"{i}. {insight}")

        else:
            print("No significant insights found.")


        # ====================================
        # FINAL STATUS
        # ====================================

        print("\n" + "=" * 55)
        print("       DATA ANALYSIS COMPLETED")
        print("=" * 55)


    except FileNotFoundError as e:
        print("\nFILE ERROR:", e)

    except Exception as e:
        print("\nANALYSIS ERROR:", e)


# ============================================
# PROGRAM ENTRY POINT
# ============================================

if __name__ == "__main__":
    main()
