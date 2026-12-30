
def calculate_trust_score(
    statistical_results,
    distribution_results,
    correlation_results,
    ml_results
):

    def average_similarity(data, column):

        if data is None or data.empty:
            return None

        if column not in data.columns:
            return None

        values = data[column].dropna()

        if values.empty:
            return None

        return float(values.mean())

    # 1. Statistical Fidelity
    statistical_score = None

    if (
        statistical_results is not None
        and not statistical_results.empty
        and "Mean Error (%)" in statistical_results.columns
    ):

        errors = statistical_results[
            "Mean Error (%)"
        ].dropna()

        if not errors.empty:
            statistical_score = max(
                0,
                100 - min(float(errors.mean()), 100)
            )

    # 2. Distribution Similarity
    distribution_score = average_similarity(
        distribution_results,
        "Similarity (%)"
    )

    # 3. Correlation Similarity
    correlation_score = average_similarity(
        correlation_results,
        "Similarity (%)"
    )

    # 4. ML Utility
    ml_score = None

    if ml_results is not None:

        real_accuracy = ml_results[
            "real_data_model"
        ]["accuracy"]

        synthetic_accuracy = ml_results[
            "synthetic_data_model"
        ]["accuracy"]

        if real_accuracy > 0:
            ml_score = min(
                100,
                max(
                    0,
                    (synthetic_accuracy / real_accuracy) * 100
                )
            )

    # Weighted evaluation
    components = {
        "Statistical Fidelity": (statistical_score, 0.25),
        "Distribution Similarity": (distribution_score, 0.30),
        "Correlation Similarity": (correlation_score, 0.20),
        "ML Utility": (ml_score, 0.25)
    }

    available = [
        (score, weight)
        for score, weight in components.values()
        if score is not None
    ]

    if not available:
        raise ValueError("No valid evaluation scores available.")

    total_weight = sum(weight for _, weight in available)

    overall_score = sum(
        score * weight
        for score, weight in available
    ) / total_weight

    return {
        "overall_score": round(overall_score, 2),
        "component_scores": {
            name: (
                round(score, 2)
                if score is not None else None
            )
            for name, (score, _) in components.items()
        },
        "evaluation_coverage": round(
            total_weight * 100, 2
        ),
        "privacy_status": "Evaluated separately",
        "fairness_status": "Evaluated separately"
    }
