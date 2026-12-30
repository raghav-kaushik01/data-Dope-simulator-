
from datetime import datetime


def generate_trust_report(
    trust_results,
    statistical_results=None,
    distribution_results=None,
    correlation_results=None,
    ml_results=None,
    privacy_results=None,
    fairness_results=None,
    output_path="trust_report.txt"
):

    report = []

    report.append("=" * 60)
    report.append("             DATA DOPPELGANGER")
    report.append("          TRUST EVALUATION REPORT")
    report.append("=" * 60)

    report.append(
        f"Generated At: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

    report.append("\n1. OVERALL TRUST SCORE")
    report.append("-" * 60)

    report.append(
        f"Overall Score: {trust_results['overall_score']}/100"
    )

    report.append(
        f"Evaluation Coverage: "
        f"{trust_results['evaluation_coverage']}%"
    )

    report.append("\n2. COMPONENT SCORES")
    report.append("-" * 60)

    for name, score in trust_results["component_scores"].items():

        value = (
            f"{score}/100"
            if score is not None
            else "Not Evaluated"
        )

        report.append(f"{name}: {value}")

    report.append("\n3. STATISTICAL FIDELITY")
    report.append("-" * 60)

    if statistical_results is not None:
        report.append(statistical_results.to_string(index=False))
    else:
        report.append("Not Evaluated")

    report.append("\n4. DISTRIBUTION COMPARISON")
    report.append("-" * 60)

    if distribution_results is not None:
        report.append(distribution_results.to_string(index=False))
    else:
        report.append("Not Evaluated")

    report.append("\n5. CORRELATION ANALYSIS")
    report.append("-" * 60)

    if correlation_results is not None:
        report.append(correlation_results.to_string(index=False))
    else:
        report.append("Not Evaluated")

    report.append("\n6. MACHINE LEARNING UTILITY")
    report.append("-" * 60)

    if ml_results is not None:
        report.append(str(ml_results))
    else:
        report.append("Not Evaluated")

    report.append("\n7. PRIVACY RISK ANALYSIS")
    report.append("-" * 60)

    if privacy_results is not None:
        report.append(str(privacy_results))
    else:
        report.append("Not Evaluated")

    report.append("\n8. FAIRNESS ANALYSIS")
    report.append("-" * 60)

    if fairness_results is not None:
        report.append(fairness_results.to_string(index=False))
    else:
        report.append("Not Evaluated")

    report.append("\n" + "=" * 60)
    report.append("                 END OF REPORT")
    report.append("=" * 60)

    final_report = "\n".join(report)

    with open(output_path, "w", encoding="utf-8") as file:
        file.write(final_report)

    return final_report
