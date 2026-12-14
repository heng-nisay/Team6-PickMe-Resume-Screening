
def generate_recommendations(
    missing_keywords,
    metric_hits,
    title_ratio,
    job_title,
    word_count
):
    """
    Generate practical CV improvement recommendations.

    Recommendations are based on CV content
    and its alignment with the target job.
    """

    recommendations = []

    # 1. Missing relevant keywords
    if missing_keywords:
        keywords = ", ".join(missing_keywords[:5])

        recommendations.append(
            f"- **Add relevant missing keywords:** "
            f"If accurate to your experience, include terms "
            f"like `{keywords}` in your skills or project descriptions."
        )

    # 2. Not enough measurable results
    if metric_hits < 2:
        recommendations.append(
            "- **Quantify your impact:** Add measurable outcomes "
            "(e.g., percentage improvements, record counts, "
            "time saved, or users reached) instead of listing duties alone."
        )

    # 3. Target job positioning
    if title_ratio < 0.7 and job_title.strip():
        recommendations.append(
            f"- **Clarify target positioning:** Highlight "
            f"**{job_title.strip()}** or closely aligned skills "
            f"near the top of your CV."
        )

    # 4. CV length
    if word_count < 160:
        recommendations.append(
            "- **Add more detail:** Expand your project or internship "
            "descriptions with the tools used, actions taken, "
            "and results achieved."
        )

    # 5. No major improvement areas detected
    if not recommendations:
        recommendations.append(
            "- **Ready for a final polish:** Your CV aligns well "
            "with the target role. Check formatting, dates, and typos "
            "before submitting."
        )

    return "\n".join(recommendations)
