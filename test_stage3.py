
import numpy as np
import pandas as pd

from evaluation.statistical_fidelity import compare_numeric_statistics
from evaluation.distribution_comparison import compare_distributions
from evaluation.correlation_analysis import compare_correlations
from evaluation.ml_utility import evaluate_ml_utility
from evaluation.privacy_risk import evaluate_privacy_risk
from evaluation.fairness import evaluate_fairness
from evaluation.trust_score import calculate_trust_score
from evaluation.trust_report import generate_trust_report


# ==========================================
# 1. CREATE ORIGINAL DATASET
# ==========================================

np.random.seed(42)

n = 200

study_hours = np.random.normal(5, 2, n).clip(0, 12)
attendance = np.random.normal(75, 12, n).clip(30, 100)

cgpa = (
    4 + 0.35 * study_hours
    + 0.025 * attendance
    + np.random.normal(0, 0.7, n)
).clip(0, 10)

age = np.random.randint(18, 25, n)

gender = np.random.choice(
    ["Male", "Female"], n
)

branch = np.random.choice(
    ["CSE", "IT", "ECE", "ME"], n
)

probability = 1 / (1 + np.exp(-(cgpa - 7)))

internship = np.where(
    np.random.random(n) < probability,
    "Yes",
    "No"
)

real_df = pd.DataFrame({
    "Age": age,
    "Gender": gender,
    "Branch": branch,
    "Study_Hours": study_hours,
    "Attendance": attendance,
    "CGPA": cgpa,
    "Internship": internship
})


# ==========================================
# 2. CREATE SIMULATED SYNTHETIC DATASET
# ==========================================

synthetic_df = real_df.sample(
    n=180,
    replace=True,
    random_state=21
).reset_index(drop=True)

rng = np.random.default_rng(21)

for column, noise in {
    "Age": 0.2,
    "Study_Hours": 0.3,
    "Attendance": 1.5,
    "CGPA": 0.15
}.items():

    synthetic_df[column] = (
        synthetic_df[column]
        + rng.normal(0, noise, len(synthetic_df))
    )

synthetic_df["Age"] = synthetic_df["Age"].clip(18, 25)
synthetic_df["Study_Hours"] = synthetic_df["Study_Hours"].clip(0, 12)
synthetic_df["Attendance"] = synthetic_df["Attendance"].clip(30, 100)
synthetic_df["CGPA"] = synthetic_df["CGPA"].clip(0, 10)


print("\nDATASETS CREATED SUCCESSFULLY")
print("Original shape:", real_df.shape)
print("Synthetic shape:", synthetic_df.shape)


# ==========================================
# 3. MODULE 1 - STATISTICAL FIDELITY
# ==========================================

print("\nMODULE 1: STATISTICAL FIDELITY")

statistical_results = compare_numeric_statistics(
    real_df,
    synthetic_df
)

print(statistical_results)


# ==========================================
# 4. MODULE 2 - DISTRIBUTION COMPARISON
# ==========================================

print("\nMODULE 2: DISTRIBUTION COMPARISON")

distribution_results = compare_distributions(
    real_df,
    synthetic_df
)

print(distribution_results)


# ==========================================
# 5. MODULE 3 - CORRELATION ANALYSIS
# ==========================================

print("\nMODULE 3: CORRELATION ANALYSIS")

correlation_results = compare_correlations(
    real_df,
    synthetic_df
)

print(correlation_results)


# ==========================================
# 6. MODULE 4 - ML UTILITY
# ==========================================

print("\nMODULE 4: ML UTILITY")

ml_results = evaluate_ml_utility(
    real_df,
    synthetic_df,
    target_column="Internship"
)

print(ml_results)


# ==========================================
# 7. MODULE 5 - PRIVACY RISK
# ==========================================

print("\nMODULE 5: PRIVACY RISK")

privacy_results = evaluate_privacy_risk(
    real_df,
    synthetic_df
)

print(privacy_results)


# ==========================================
# 8. MODULE 6 - FAIRNESS
# ==========================================

print("\nMODULE 6: FAIRNESS ANALYSIS")

fairness_results = evaluate_fairness(
    real_df,
    synthetic_df,
    sensitive_column="Gender",
    target_column="Internship",
    positive_value="Yes"
)

print(fairness_results)


# ==========================================
# 9. MODULE 7 - TRUST SCORE
# ==========================================

print("\nMODULE 7: TRUST SCORE")

trust_results = calculate_trust_score(
    statistical_results,
    distribution_results,
    correlation_results,
    ml_results
)

print(trust_results)


# ==========================================
# 10. MODULE 8 - TRUST REPORT
# ==========================================

print("\nMODULE 8: TRUST REPORT")

report = generate_trust_report(
    trust_results=trust_results,
    statistical_results=statistical_results,
    distribution_results=distribution_results,
    correlation_results=correlation_results,
    ml_results=ml_results,
    privacy_results=privacy_results,
    fairness_results=fairness_results,
    output_path="trust_report.txt"
)

print(report)

print("\n===================================")
print("STAGE 3 TESTING COMPLETED!")
print("Report saved as trust_report.txt")
print("===================================")
