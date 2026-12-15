import base64
import html
import math
import re
from collections import Counter
from difflib import get_close_matches
from pathlib import Path

import gradio as gr

from cv_extractor import extract_cv_text
from feature_builder import build_features
from prediction import (
    AVAILABLE_MODELS,
    DEFAULT_MODEL_NAME,
    get_model_metrics,
    predict_all_models,
    predict_candidate,
)


# ---------------------------------------------------------------------------
# Logo Loader (Base64 Data URI so it always renders in Gradio HTML)
# ---------------------------------------------------------------------------
def load_logo_uri(candidates: list[Path]) -> str:
    for p in candidates:
        if p.exists():
            mime = "image/jpeg" if p.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
            b64 = base64.b64encode(p.read_bytes()).decode("utf-8")
            return f"data:{mime};base64,{b64}"
    return ""


BASE_DIR = Path(__file__).resolve().parent
LOGO_URI = load_logo_uri([
    BASE_DIR / "app" / "logo.png",
    BASE_DIR / "logo.png",
    Path("app/logo.png"),
    Path("logo.png"),
])
print("LOGO_URI loaded:", bool(LOGO_URI), "BASE_DIR:", BASE_DIR)

EDUCATION_LEVELS = ["High School", "Bachelors", "Masters", "PhD"]

SAMPLE_ROLES = {
    "Business Data Analyst Intern": (
        "Looking for a Business Data Analyst Intern to clean datasets, write SQL queries, "
        "build Power BI or Tableau dashboards, and present actionable insights to stakeholders. "
        "Familiarity with Python (pandas), Excel, and A/B testing is helpful."
    ),
    "Full Stack Developer": (
        "Seeking a Full Stack Developer to build web apps with React or Vue, Node.js or Laravel/PHP, "
        "and relational databases (PostgreSQL/MySQL). Experience with REST APIs, Git, and deployment is expected."
    ),
    "Data Science / ML Intern": (
        "Looking for a Data Science & ML Intern to preprocess text/tabular data, train and evaluate "
        "classification/regression models in scikit-learn, and communicate findings clearly."
    ),
}

SAMPLE_CV = (
    "SOPHIA CHAN\n"
    "Computer Science & Analytics Student | Phnom Penh\n\n"
    "SUMMARY\n"
    "Final-year student experienced in Python, SQL, pandas, and data visualization. "
    "Built end-to-end ML and analytics projects with clear evaluation and reporting.\n\n"
    "PROJECTS & EXPERIENCE\n"
    "- Candidate Screening & Fit Classifier (Python, scikit-learn, TF-IDF): Evaluated 4 models "
    "and improved F1 score by 11% across 1,500+ job-CV pairs.\n"
    "- Sales & Operations Dashboard (SQL, Excel): Automated weekly reports for 180+ records, "
    "cutting manual preparation time by 30%.\n\n"
    "SKILLS\n"
    "Python, SQL, pandas, scikit-learn, Excel, Git, Data Cleaning, Reporting"
)

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "you", "your",
    "will", "have", "has", "had", "our", "out", "can", "all", "not", "but",
    "into", "over", "such", "than", "then", "them", "they", "their", "there",
    "when", "where", "which", "who", "whom", "what", "how", "why", "about",
    "also", "been", "being", "both", "each", "few", "more", "most", "other",
    "some", "any", "only", "own", "same", "so", "too", "very", "just", "able",
    "work", "role", "job", "team", "years", "year", "experience", "skills",
    "using", "used", "strong", "good", "candidate", "requirements", "preferred",
    "looking", "seeking", "clear", "helpful", "expected",
    "responsibilities", "responsibility", "include", "includes", "including",
    "duties", "deliver", "delivering", "plan", "planning", "ensure", "ensuring",
    "provide", "providing", "help", "helping", "support", "supporting", "ability",
    "position", "part", "time", "full", "engaging"
}

GENERIC_VERBS = {
    "build", "built", "create", "created", "manage", "managed", "lead", "led",
    "track", "tracked", "guide", "guiding", "assess", "assessing", "give", "giving"
}

NOISE_MODIFIERS = {
    "enthusiastic", "dedicated", "passionate", "eager", "motivated",
    "proactive", "detail", "oriented", "driven", "dynamic", "excellent"
}

PRESERVE_TERMS = {
    "pandas", "analytics", "excel", "tableau", "sql", "python", "react", "node",
    "laravel", "mysql", "postgresql", "github", "scikit-learn", "tfidf"
}


# ---------------------------------------------------------------------------
# Feature & Recommendation Helpers
# ---------------------------------------------------------------------------
def _normalize_term(word: str) -> str:
    if word in PRESERVE_TERMS:
        return word
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("ss", "us", "is", "gas")):
        return word
    if len(word) > 4 and word.endswith("s"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9+#.-]{1,}", text.lower())
    cleaned = []
    for t in tokens:
        raw = t.strip(".-")
        norm = raw if raw in PRESERVE_TERMS else _normalize_term(raw)
        if len(norm) > 2 and norm not in STOPWORDS:
            cleaned.append(norm)
    return cleaned


def extract_role_phrases_and_terms(text: str, max_items: int = 10) -> list[str]:
    raw_words = []
    for w in re.findall(r"[a-zA-Z][a-zA-Z0-9+#.-]{1,}", text.lower()):
        cleaned = w.strip(".-")
        if len(cleaned) <= 2:
            continue
        norm = cleaned if cleaned in PRESERVE_TERMS else _normalize_term(cleaned)
        raw_words.append(norm)

    phrase_counts = Counter()
    for i in range(len(raw_words) - 1):
        w1, w2 = raw_words[i], raw_words[i + 1]
        if (
            w1 not in STOPWORDS
            and w2 not in STOPWORDS
            and w1 not in GENERIC_VERBS
            and w2 not in GENERIC_VERBS
            and w1 not in NOISE_MODIFIERS
            and w2 not in NOISE_MODIFIERS
            and w1 != w2
        ):
            phrase_counts[f"{w1} {w2}"] += 1

    word_counts = Counter(
        w for w in raw_words
        if w not in STOPWORDS and w not in NOISE_MODIFIERS
    )

    chosen: list[str] = []
    covered_words: set[str] = set()

    for phrase, _ in phrase_counts.most_common(12):
        parts = phrase.split()
        if any(p in covered_words for p in parts):
            continue
        chosen.append(phrase)
        covered_words.update(parts)
        if len(chosen) >= max_items:
            return chosen

    ranked_words = sorted(
        word_counts.keys(),
        key=lambda w: (0 if w not in GENERIC_VERBS else 1, -word_counts[w], w),
    )
    for word in ranked_words:
        if word in covered_words or word in chosen:
            continue
        chosen.append(word)
        covered_words.add(word)
        if len(chosen) >= max_items:
            break

    return chosen


def _term_in_cv(term: str, lower_cv: str, cv_tokens: set[str]) -> bool:
    if term in cv_tokens or term in lower_cv:
        return True
    if " " not in term:
        if f"{term}s" in lower_cv or (term.endswith("y") and f"{term[:-1]}ies" in lower_cv):
            return True
    return False


def estimate_smoothed_ratio(project_count, years_experience) -> float:
    proj = max(0, int(project_count or 0))
    yrs = max(0, int(years_experience or 0))
    return round(proj / (yrs + 1), 6)


def render_summary_card(
    job_title: str,
    experience_level: str,
    matched_terms: list[str],
    missing_terms: list[str],
    total_terms: int,
    word_count: int,
    metric_hits: int,
    target_readiness: int,
) -> str:
    denom = max(1, total_terms)
    match_pct = round((len(matched_terms) / denom) * 100)
    safe_title = html.escape(job_title.strip() or "Not specified")
    safe_level = html.escape(experience_level or "Not specified")
    matched_display = html.escape(", ".join(matched_terms[:6]) if matched_terms else "None detected yet")
    missing_display = html.escape(", ".join(missing_terms[:6]) if missing_terms else "None")

    return f"""
    <div class="pm-summary-card">
        <div class="pm-summary-heading">Candidate &amp; role summary</div>
        <div class="pm-summary-grid">
            <div class="pm-sum-item">
                <div class="pm-sum-label">Target role</div>
                <div class="pm-sum-val">{safe_title}</div>
            </div>
            <div class="pm-sum-item">
                <div class="pm-sum-label">Experience level</div>
                <div class="pm-sum-val">{safe_level}</div>
            </div>
            <div class="pm-sum-item">
                <div class="pm-sum-label">Keyword match</div>
                <div class="pm-sum-val">{len(matched_terms)}/{denom} ({match_pct}%)</div>
            </div>
            <div class="pm-sum-item">
                <div class="pm-sum-label">CV length</div>
                <div class="pm-sum-val">{word_count} words</div>
            </div>
            <div class="pm-sum-item">
                <div class="pm-sum-label">Matched skills</div>
                <div class="pm-sum-val">{matched_display}</div>
            </div>
            <div class="pm-sum-item">
                <div class="pm-sum-label">Priority gaps</div>
                <div class="pm-sum-val">{missing_display}</div>
            </div>
            <div class="pm-sum-item">
                <div class="pm-sum-label">Quantified hits</div>
                <div class="pm-sum-val">{metric_hits} metrics</div>
            </div>
            <div class="pm-sum-item">
                <div class="pm-sum-label">Readiness goal</div>
                <div class="pm-sum-val">{target_readiness}%</div>
            </div>
        </div>
    </div>
    """


def on_checklist_change(
    checked_skills: list[str],
    all_terms: list[str],
    current_score: float,
    context: dict,
):
    if not all_terms:
        return float(current_score or 0.0), gr.update()

    checked_set = set(checked_skills or [])
    ratio = len(checked_set) / len(all_terms)
    new_score = round(max(10.0, min(98.0, ratio * 100.0)), 1)

    matched_now = [t for t in all_terms if t in checked_set]
    missing_now = [t for t in all_terms if t not in checked_set]

    ctx = context or {}
    updated_summary = render_summary_card(
        job_title=ctx.get("job_title", ""),
        experience_level=ctx.get("experience_level", ""),
        matched_terms=matched_now,
        missing_terms=missing_now,
        total_terms=len(all_terms),
        word_count=int(ctx.get("word_count", 0)),
        metric_hits=int(ctx.get("metric_hits", 0)),
        target_readiness=int(ctx.get("target_readiness", 75)),
    )
    return new_score, updated_summary


def guess_ml_fields_from_cv(cv_text: str) -> tuple[str, int, int, int]:
    lower = cv_text.lower()

    if any(k in lower for k in ["phd", "ph.d", "doctorate"]):
        edu = "PhD"
    elif any(k in lower for k in ["master", "m.sc", "m.a.", "mba"]):
        edu = "Masters"
    elif any(k in lower for k in ["bachelor", "b.sc", "b.a.", "university", "undergraduate"]):
        edu = "Bachelors"
    else:
        edu = "High School"

    exp_matches = [int(m) for m in re.findall(r"\b(\d{1,2})\+?\s*(?:years?|yrs?)\b", lower)]
    yrs_exp = max(exp_matches) if exp_matches else 0
    yrs_exp = max(0, min(25, yrs_exp))

    proj_hits = len(re.findall(r"(?im)^\s*[-*•]?\s*(?:project|built|developed|created)\b", cv_text))
    if proj_hits == 0:
        proj_hits = len(re.findall(r"(?i)\bprojects?\b", cv_text))
    proj_count = max(0, min(30, proj_hits))

    github_hits = len(re.findall(r"(?i)github\.com/[a-z0-9_-]+", cv_text))
    github_est = 150 if github_hits > 0 else 0

    return edu, yrs_exp, proj_count, github_est


def _filter_likely_typos(missing_terms: list[str], cv_tokens: set[str]) -> list[str]:
    cleaned = []
    cv_vocab = sorted(cv_tokens)
    for term in missing_terms:
        base = term.split()[0]
        if len(base) < 4:
            continue
        if get_close_matches(base, cv_vocab, n=1, cutoff=0.78):
            continue
        cleaned.append(term)
    return cleaned


def build_post_prediction_tips(
    context: dict,
    yrs_val: int,
    skills_val: float,
    proj_val: int,
    len_val: int,
    github_val: int,
    prob_pct: float,
) -> str:
    if not context:
        return "Run **Predict Shortlist with ML Model** to generate tailored improvement tips after your prediction."

    tips = []
    job_title = (context.get("job_title") or "").strip()
    job_desc = (context.get("job_desc") or "").strip()
    role_text_lower = f"{job_title} {job_desc}".lower()
    missing_terms = context.get("missing_terms") or []
    cv_tokens = set(context.get("cv_tokens") or [])
    metric_hits = int(context.get("metric_hits") or 0)
    title_ratio = float(context.get("title_ratio") or 0.0)
    jd_word_count = len(tokenize(f"{job_title} {job_desc}"))

    if jd_word_count < 8:
        tips.append(
            "- **Paste a fuller job description:** Including required skills, tools, and daily tasks makes keyword matching much more accurate than a short job title alone."
        )

    actionable_missing = _filter_likely_typos(missing_terms, cv_tokens)[:5]
    if actionable_missing:
        tips.append(
            f"- **Add relevant missing skills/terms:** If accurate to your experience, include `{', '.join(actionable_missing)}` in your skills or project descriptions."
        )

    if skills_val < 70:
        tips.append(
            f"- **Boost role skill alignment (`{skills_val:.1f}%`):** Check any extra role terms you already have in the checklist above or add matching skills to your CV."
        )

    if metric_hits < 2:
        is_teaching = any(k in role_text_lower for k in ["teach", "teacher", "tutor", "lesson", "classroom", "student"])
        example = (
            '*\"Tutored 25+ students in speaking & grammar and improved quiz scores by 15%\"*'
            if is_teaching
            else '*\"Analyzed 180+ records and cut manual reporting time by 30%\"*'
        )
        tips.append(
            f"- **Quantify your outcomes ({metric_hits} metrics detected):** Add concrete numbers or results (for example, {example} instead of listing duties alone)."
        )

    if title_ratio < 0.7 and job_title:
        tips.append(
            f"- **Align your headline/summary:** Highlight **{job_title}** or closely related skills near the top of your CV."
        )

    if proj_val < 2:
        tips.append(
            "- **Add more hands-on work:** Include 1–2 relevant projects, teaching/tutoring activities, coursework builds, or internship deliverables with clear outcomes."
        )

    if len_val < 160:
        tips.append(
            f"- **Expand your CV detail ({len_val} words):** Add more context on your responsibilities, methods, and results so your CV isn't overly brief."
        )
    elif len_val > 850:
        tips.append(
            f"- **Tighten your CV length ({len_val} words):** Trim repetitive bullets so key skills and outcomes stand out quickly."
        )

    if github_val == 0 and any(
        k in role_text_lower
        for k in ["data", "developer", "engineer", "software", "python", "sql", "ml"]
    ):
        tips.append(
            "- **Add GitHub / portfolio activity:** For technical or data roles, linking active repositories or project demos helps strengthen screening signals."
        )

    if prob_pct < 50 and yrs_val == 0 and not tips:
        tips.append(
            "- **Highlight practical & academic proof:** Since your listed years of experience is `0`, emphasize coursework projects, competitions, internships, and measurable impact."
        )

    if not tips:
        tips.append(
            "- **Strong alignment:** Your CV and reviewed features look solid for this role—do a quick final check for typos, clear formatting, and consistent dates before applying."
        )

    return "\n".join(tips)


# ---------------------------------------------------------------------------
# Machine Learning Screening Prediction (Tab 1)
# ---------------------------------------------------------------------------
MODEL_DISCLAIMER_TEXT = (
    "Educational demonstration using synthetic data; these predictions are "
    "not a hiring recommendation and must not be used for real recruitment decisions."
)


def _normalized_probability(result: dict) -> tuple[float | None, str | None]:
    if result.get("prediction") == "Error":
        return None, str(result.get("error") or "Model prediction failed.")

    try:
        probability = float(result.get("shortlist_probability"))
    except (TypeError, ValueError):
        return None, "Model returned an invalid probability."
    if not math.isfinite(probability):
        return None, "Model returned an invalid probability."
    return max(0.0, min(100.0, probability * 100.0)), None


def run_ml_screening(
    selected_model,
    years_experience,
    skills_match_score,
    education_level,
    project_count,
    resume_length,
    github_activity
):
    try:
        if selected_model not in AVAILABLE_MODELS:
            raise ValueError(
                f"Unknown model '{selected_model}'. Choose from: "
                f"{list(AVAILABLE_MODELS.keys())}"
            )

        yrs_safe = max(0, min(25, int(years_experience or 0)))
        skills_safe = max(0.5, min(100.0, float(skills_match_score or 0.5)))
        proj_safe = max(0, min(30, int(project_count or 0)))
        len_safe = max(150, min(900, int(resume_length or 550)))
        github_safe = max(0, min(837, int(github_activity or 0)))

        candidate_features = build_features(
            yrs_safe,
            skills_safe,
            education_level,
            proj_safe,
            len_safe,
            github_safe
        )

        all_results = predict_all_models(candidate_features)
        results_by_model = {
            result.get("model"): result
            for result in all_results
        }
        selected_result = results_by_model.get(selected_model, {
            "model": selected_model,
            "prediction": "Error",
            "shortlist_probability": None,
            "error": "No prediction result was returned for this model.",
        })
        selected_metrics = get_model_metrics(selected_model)

        probability_pct, selected_error = _normalized_probability(selected_result)
        if probability_pct is None:
            outcome = "Prediction unavailable"
            probability_display = "N/A"
            progress_width = "0.00%"
            result_note = html.escape(str(selected_error or "Model prediction failed."))
        else:
            probability_display = f"{probability_pct:.2f}%"
            progress_width = probability_display
            outcome = (
                "Shortlisted"
                if selected_result.get("prediction") == "Yes"
                else "Not Shortlisted"
            )
            result_note = (
                "Model-estimated probability based on the current candidate inputs."
            )

        def metric_value(key: str, *, percentage: bool = False) -> str:
            value = selected_metrics.get(key)
            if value is None:
                return "N/A"
            return f"{float(value) * 100:.2f}%" if percentage else f"{float(value):.4f}"

        projects_per_year = candidate_features[
            "projects_per_year_smoothed"
        ].iloc[0]

        best_badge = (
            '<span class="pm-best-badge">Best Model (Default)</span>'
            if selected_model == DEFAULT_MODEL_NAME else ""
        )
        result_html = f"""
        <div class="pm-fit-card">
            <div class="pm-fit-top-row">
                <span class="pm-fit-eyebrow">Selected Model Result</span>
                <span class="pm-model-badges">
                    <span class="pm-fit-pill">{html.escape(selected_model)}</span>
                    {best_badge}
                </span>
            </div>

            <div class="pm-selected-outcome">{html.escape(outcome)}</div>
            <div class="pm-fit-metric">{probability_display}</div>
            <p class="pm-fit-desc">{result_note}</p>

            <div class="pm-probability-track">
                <div class="pm-probability-fill" style="width:{progress_width}"></div>
            </div>

            <div class="pm-model-metrics">
                <div><span>Test Accuracy</span><strong>{metric_value('accuracy', percentage=True)}</strong></div>
                <div><span>Test Macro F1</span><strong>{metric_value('test_macro_f1')}</strong></div>
                <div><span>CV Macro F1</span><strong>{metric_value('cv_macro_f1')}</strong></div>
                <div><span>ROC AUC</span><strong>{metric_value('roc_auc')}</strong></div>
            </div>
        </div>
        """

        feature_html = f"""
        <div class="pm-summary-card">
            <div class="pm-summary-heading">
                Feature Engineering
            </div>

            <div class="pm-sum-item">
                <div class="pm-sum-label">
                    Projects per year (smoothed)
                </div>

                <div class="pm-sum-val">
                    {projects_per_year:.4f}
                </div>

                <p>
                    {proj_safe} projects /
                    ({yrs_safe} years + 1)
                </p>
            </div>
        </div>
        """

        comparison_rows = []
        for model_name in AVAILABLE_MODELS:
            model_result = results_by_model.get(model_name, {
                "model": model_name,
                "prediction": "Error",
                "shortlist_probability": None,
                "error": "No prediction result returned.",
            })
            model_metrics = get_model_metrics(model_name)
            row_classes = ["pm-model-row"]
            if model_name == DEFAULT_MODEL_NAME:
                row_classes.append("pm-best-model")
            if model_name == selected_model:
                row_classes.append("pm-selected-model")

            model_badges = []
            if model_name == DEFAULT_MODEL_NAME:
                model_badges.append('<span class="pm-table-badge">Best Model (Default)</span>')
            if model_name == selected_model:
                model_badges.append('<span class="pm-table-badge pm-selected-badge">Selected</span>')

            probability_pct, probability_error = _normalized_probability(model_result)
            if probability_pct is None:
                probability_text = "N/A"
                error_text = html.escape(str(probability_error or "Prediction failed."))
                outcome_html = f'<span class="pm-error-cell" title="{error_text}">Error: {error_text}</span>'
            else:
                probability_text = f"{probability_pct:.2f}%"
                outcome_text = "Shortlisted" if model_result.get("prediction") == "Yes" else "Not Shortlisted"
                outcome_html = html.escape(outcome_text)

            def table_metric(key: str, *, percentage: bool = False) -> str:
                value = model_metrics.get(key)
                if value is None:
                    return "N/A"
                return f"{float(value) * 100:.2f}%" if percentage else f"{float(value):.4f}"

            comparison_rows.append(f"""
                <tr class="{' '.join(row_classes)}">
                    <td><strong>{html.escape(model_name)}</strong>{''.join(model_badges)}</td>
                    <td>{probability_text}</td>
                    <td>{outcome_html}</td>
                    <td>{table_metric('accuracy', percentage=True)}</td>
                    <td>{table_metric('test_macro_f1')}</td>
                    <td>{table_metric('cv_macro_f1')}</td>
                    <td>{table_metric('roc_auc')}</td>
                </tr>
            """)

        comparison_html = f"""
        <div class="pm-comparison-card">
            <div class="pm-summary-heading">Current Candidate — All Models Comparison</div>
            <div class="pm-comparison-scroll">
                <table class="pm-comparison-table">
                    <thead>
                        <tr>
                            <th>Model</th><th>Probability</th><th>Outcome</th>
                            <th>Test Accuracy</th><th>Test Macro F1</th>
                            <th>CV Macro F1</th><th>ROC AUC</th>
                        </tr>
                    </thead>
                    <tbody>{''.join(comparison_rows)}</tbody>
                </table>
            </div>
            <p class="pm-model-disclaimer">
                {MODEL_DISCLAIMER_TEXT}
            </p>
        </div>
        """

        return result_html, feature_html, comparison_html

    except Exception as error:
        raise gr.Error(str(error))


# ---------------------------------------------------------------------------
# CV-Driven ML Prediction + Post-Prediction Tips (Tab 2)
# ---------------------------------------------------------------------------
def run_cv_ml_prediction(
    yrs_exp,
    skills_score,
    edu_level,
    proj_count,
    res_len,
    github_act,
    context: dict,
):
    try:
        yrs_val = max(0, min(25, int(yrs_exp or 0)))
        proj_val = max(0, min(30, int(proj_count or 0)))
        github_val = max(0, min(837, int(github_act or 0)))
        skills_val = max(0.5, min(100.0, float(skills_score or 0.5)))
        raw_len_val = max(1, int(res_len or 1))
        model_len_val = max(150, min(900, raw_len_val))
        ratio_val = estimate_smoothed_ratio(proj_val, yrs_val)

        candidate_features = build_features(
            yrs_val,
            skills_val,
            edu_level,
            proj_val,
            model_len_val,
            github_val,
        )
        result = predict_candidate(candidate_features)
        prob_pct = result["shortlist_probability"] * 100
        outcome = "Shortlisted" if result["prediction"] == "Yes" else "Not Shortlisted"

        length_note = (
            f" (CV length {raw_len_val} words adjusted to {model_len_val} for model bounds)"
            if raw_len_val != model_len_val
            else ""
        )

        card_html = f"""
        <div class="pm-fit-card">
            <div class="pm-fit-top-row">
                <span class="pm-fit-eyebrow">ML Shortlist Prediction (From Your CV)</span>
                <span class="pm-fit-pill">Logistic Regression</span>
            </div>
            <div style="font-size:1.35rem;font-weight:700;margin-top:14px;color:white;">
                {html.escape(outcome)}
            </div>
            <div class="pm-fit-metric">{prob_pct:.2f}%</div>
            <p class="pm-fit-desc">
                Smoothed projects/year: <strong>{ratio_val:.4f}</strong>{html.escape(length_note)}.
                Experimental ML estimate trained on synthetic data—not a hiring guarantee.
            </p>
        </div>
        """

        tips_md = build_post_prediction_tips(
            context=context or {},
            yrs_val=yrs_val,
            skills_val=skills_val,
            proj_val=proj_val,
            len_val=raw_len_val,
            github_val=github_val,
            prob_pct=prob_pct,
        )

        return card_html, ratio_val, tips_md
    except Exception as error:
        raise gr.Error(str(error))


# ---------------------------------------------------------------------------
# 2. CV Extraction & Feature Computation
# ---------------------------------------------------------------------------
def load_sample():
    role = "Business Data Analyst Intern"
    return role, SAMPLE_ROLES[role], SAMPLE_CV


def _empty_cv_outputs(warn_html: str):
    return (
        gr.update(choices=[], value=[]),
        warn_html,
        [],
        {},
        "Bachelors",
        0,
        0,
        0,
        0.0,
        0,
        0.0,
        "",
        "Click **Predict Shortlist with ML Model** above to see tailored improvement tips after your prediction.",
        "",
        "",
    )


def run_pickme_analysis(
    cv_file,
    cv_text_input: str,
    job_title: str,
    job_desc: str,
    experience_level: str,
    target_readiness: int,
):
    try:
        cv_text = extract_cv_text(cv_file) if cv_file else ""
    except Exception as error:
        safe_error = html.escape(str(error))
        return _empty_cv_outputs(
            f"<div class='pm-warn'>Could not read your CV: {safe_error}</div>"
        )

    if not cv_text and cv_text_input.strip():
        cv_text = cv_text_input.strip()

    if not cv_text:
        return _empty_cv_outputs(
            "<div class='pm-warn'>Please upload your CV or paste your CV text (or click <strong>Load Sample CV</strong>) before analyzing.</div>"
        )

    if cv_text.startswith("[Install"):
        err_html = f"<div class='pm-warn'>{html.escape(cv_text)}</div>"
        return _empty_cv_outputs(err_html)

    if not job_title.strip() or not job_desc.strip():
        return _empty_cv_outputs(
            "<div class='pm-warn'>Please enter a job title "
            "and job description before estimating CV fit.</div>"
        )

    lower_cv = cv_text.lower()
    cv_tokens = set(tokenize(cv_text))

    checklist_terms = extract_role_phrases_and_terms(f"{job_title} {job_desc}", max_items=10)
    matched = [w for w in checklist_terms if _term_in_cv(w, lower_cv, cv_tokens)]
    missing = [w for w in checklist_terms if w not in matched]

    kw_ratio = (len(matched) / len(checklist_terms)) if checklist_terms else 0.5
    title_words = tokenize(job_title)
    title_ratio = (
        sum(1 for w in title_words if _term_in_cv(w, lower_cv, cv_tokens)) / len(title_words)
        if title_words else 0.6
    )
    metric_hits = len(re.findall(
        r"\b\d+%|\$\d+|\b\d+\s*(?:x|years?|months?|projects?|users?|clients?|rows?|records?|students?|learners?)\b",
        lower_cv,
    ))
    impact_ratio = min(1.0, 0.35 + metric_hits * 0.2)

    score_pct = round(
        (kw_ratio * 0.52 + title_ratio * 0.23 + impact_ratio * 0.25) * 100,
        1
    )
    score_pct = max(10.0, min(98.0, score_pct))

    gap_to_goal = round(max(0.0, target_readiness - score_pct), 1)
    status_note = (
        f"Goal met ({target_readiness}% target)" if gap_to_goal == 0
        else f"+{gap_to_goal}% below your {target_readiness}% readiness goal"
    )

    fit_status_text = (
        f"**Initial Fit Estimate:** `{score_pct}%` ({status_note}) — "
        f"Keyword match `{round(kw_ratio * 100)}%`, Title alignment `{round(title_ratio * 100)}%`, "
        f"Quantified hits `{metric_hits}`."
    )

    word_count = len(cv_text.split())
    edu_est, yrs_est, proj_est, github_est = guess_ml_fields_from_cv(cv_text)
    ratio_est = estimate_smoothed_ratio(proj_est, yrs_est)

    analysis_context = {
        "job_title": job_title.strip(),
        "job_desc": job_desc.strip(),
        "experience_level": experience_level,
        "target_readiness": int(target_readiness),
        "word_count": word_count,
        "missing_terms": missing,
        "cv_tokens": sorted(cv_tokens),
        "metric_hits": metric_hits,
        "title_ratio": title_ratio,
    }

    summary_html = render_summary_card(
        job_title=job_title,
        experience_level=experience_level,
        matched_terms=matched,
        missing_terms=missing,
        total_terms=len(checklist_terms),
        word_count=word_count,
        metric_hits=metric_hits,
        target_readiness=int(target_readiness),
    )

    about_model_md = (
        "**How PickMe's two scores work:**\n\n"
        "- **Checklist & Fit Estimate:** Pre-checks role phrases and keywords found in your CV and lets you tick extra skills you have.\n"
        "- **ML Shortlist Prediction:** A Logistic Regression model trained on synthetic structured resume data for educational demonstration—not real hiring decisions."
    )

    return (
        gr.update(choices=checklist_terms, value=matched),
        fit_status_text,
        checklist_terms,
        analysis_context,
        edu_est,
        yrs_est,
        proj_est,
        github_est,
        score_pct,
        word_count,
        ratio_est,
        "",
        "Click **Predict Shortlist with ML Model** above to see tailored improvement tips after your prediction.",
        summary_html,
        about_model_md,
    )


# ---------------------------------------------------------------------------
# 3. PickMe AI Color & Theme CSS
# ---------------------------------------------------------------------------
APP_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

.gradio-container {
    background: #F4F7FB !important;
    color: #0F172A !important;
    max-width: 100% !important;
    padding: 0 !important;
    margin: 0 !important;
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
}

/* Left Rail: PickMe Crisp White + Blue Accent Border */
.pm-sidebar {
    background: #FFFFFF !important;
    color: #0F172A !important;
    border-right: 1px solid #E2E8F0 !important;
    min-height: 100vh;
    padding: 22px 18px !important;
}
.pm-sidebar-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 6px;
}
.pm-logo {
    width: 44px;
    height: 44px;
    object-fit: contain;
    border-radius: 8px;
}
.pm-brand-badge {
    width: 40px;
    height: 40px;
    border-radius: 10px;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    color: #2563EB;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 1rem;
    overflow: hidden;
    flex-shrink: 0;
}
.pm-brand-badge img {
    width: 100%;
    height: 100%;
    object-fit: contain;
}
.pm-sidebar h3 {
    margin: 0 !important;
    color: #0F172A !important;
    font-weight: 800 !important;
}
.pm-sidebar .prose p {
    color: #64748B !important;
    font-size: 0.82rem !important;
}
.pm-sidebar-group {
    font-size: 0.73rem !important;
    font-weight: 800 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #2563EB !important;
    margin: 14px 0 6px 0 !important;
}
.pm-sidebar input,
.pm-sidebar textarea {
    background: #F8FAFC !important;
    color: #0F172A !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
}
.pm-sidebar input:focus,
.pm-sidebar textarea:focus {
    border-color: #2563EB !important;
    box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.12) !important;
}

/* Right Canvas */
.pm-main {
    padding: 22px 30px 18px 30px !important;
    background: #F4F7FB !important;
}
.pm-page-header {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 18px;
}
.pm-page-icon {
    width: 42px;
    height: 42px;
    border-radius: 10px;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    color: #2563EB;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 1.15rem;
    overflow: hidden;
    flex-shrink: 0;
}
.pm-page-icon img {
    width: 100%;
    height: 100%;
    object-fit: contain;
}
.pm-page-title {
    margin: 0;
    font-size: 1.55rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #0F172A;
    line-height: 1.2;
}
.pm-page-sub {
    margin: 2px 0 0 0;
    font-size: 0.88rem;
    color: #475569;
}

.pm-fit-card {
    background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
    color: #FFFFFF;
    border-radius: 14px;
    padding: 22px 24px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: 0 8px 20px rgba(37, 99, 235, 0.18);
    margin-top: 12px;
    margin-bottom: 16px;
}
.pm-fit-top-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}
.pm-fit-eyebrow {
    font-size: 0.85rem;
    font-weight: 600;
    color: #DBEAFE;
}
.pm-fit-pill {
    font-size: 0.74rem;
    font-weight: 700;
    background: rgba(255, 255, 255, 0.18);
    color: #FFFFFF;
    padding: 3px 10px;
    border-radius: 999px;
}
.pm-fit-metric {
    font-size: 2.8rem;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.1;
    margin: 10px 0 12px 0;
}
.pm-fit-desc {
    margin: 0;
    font-size: 0.84rem;
    line-height: 1.45;
    color: #EFF6FF;
}

.pm-perf-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 20px 22px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.pm-perf-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 12px;
}
.pm-perf-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 0;
    border-bottom: 1px solid #F1F5F9;
    font-size: 0.85rem;
    gap: 10px;
}
.pm-perf-row:last-child {
    border-bottom: none;
}
.pm-perf-key {
    color: #64748B;
}
.pm-perf-val {
    font-weight: 700;
    color: #0F172A;
    text-align: right;
}

/* ML model selection, metrics, and comparison */
.pm-model-badges {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
}
.pm-best-badge,
.pm-table-badge {
    display: inline-block;
    border-radius: 999px;
    padding: 3px 8px;
    font-size: 0.68rem;
    font-weight: 800;
    background: #FEF3C7;
    color: #92400E;
    white-space: nowrap;
}
.pm-selected-outcome {
    margin-top: 16px;
    color: #FFFFFF;
    font-size: 1.4rem;
    font-weight: 700;
}
.pm-probability-track {
    height: 10px;
    margin-top: 16px;
    overflow: hidden;
    border-radius: 8px;
    background: rgba(255,255,255,0.2);
}
.pm-probability-fill {
    height: 100%;
    border-radius: 8px;
    background: #FFFFFF;
}
.pm-model-metrics {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 8px;
    margin-top: 18px;
}
.pm-model-metrics > div {
    padding: 9px;
    border-radius: 9px;
    background: rgba(255,255,255,0.12);
}
.pm-model-metrics span,
.pm-model-metrics strong {
    display: block;
    color: #FFFFFF;
}
.pm-model-metrics span { font-size: 0.68rem; opacity: 0.82; }
.pm-model-metrics strong { margin-top: 3px; font-size: 0.86rem; }
.pm-comparison-card {
    margin-top: 14px;
    padding: 18px 20px;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    background: #FFFFFF;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.pm-comparison-scroll { overflow-x: auto; }
.pm-comparison-table {
    width: 100%;
    min-width: 920px;
    border-collapse: collapse;
    font-size: 0.78rem;
}
.pm-comparison-table th,
.pm-comparison-table td {
    padding: 10px 9px;
    border-bottom: 1px solid #E2E8F0;
    text-align: left;
    vertical-align: middle;
}
.pm-comparison-table th {
    color: #475569;
    background: #F8FAFC;
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.02em;
}
.pm-model-row.pm-best-model { background: #FFFBEB; }
.pm-model-row.pm-selected-model { outline: 2px solid #60A5FA; outline-offset: -2px; }
.pm-selected-badge { margin-left: 5px; background: #DBEAFE; color: #1D4ED8; }
.pm-table-badge { margin-left: 5px; }
.pm-error-cell { color: #B91C1C; font-weight: 700; }
.pm-model-disclaimer {
    margin: 13px 0 0;
    color: #64748B;
    font-size: 0.76rem;
    line-height: 1.45;
}
@media (max-width: 700px) {
    .pm-model-metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

/* Summary Strip Card */
.pm-summary-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 18px 22px;
    margin-top: 14px;
    margin-bottom: 14px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.pm-summary-heading {
    font-size: 0.95rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 14px;
}
.pm-summary-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px 18px;
}
@media (max-width: 900px) {
    .pm-summary-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.pm-sum-item {
    background: #F8FAFC;
    border: 1px solid #EFF6FF;
    border-radius: 10px;
    padding: 10px 12px;
}
.pm-sum-label {
    font-size: 0.73rem;
    font-weight: 600;
    color: #64748B;
    margin-bottom: 3px;
}
.pm-sum-val {
    font-size: 0.86rem;
    font-weight: 700;
    color: #0F172A;
    word-break: break-word;
}

.pm-footer-note {
    margin-top: 16px;
    font-size: 0.78rem;
    color: #64748B;
}
.pm-warn {
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    color: #1E3A8A;
    padding: 14px 16px;
    border-radius: 12px;
    font-size: 0.88rem;
    margin-bottom: 14px;
}
"""


def _logo_img_tag(css_class: str, fallback_text: str = "P") -> str:
    if LOGO_URI:
        return f'<img src="{LOGO_URI}" alt="PickMe Logo" class="{css_class}">'
    return fallback_text


# Machine Learning Screening Interface
def get_ml_screening_ui_config() -> dict:
    choices = [
        (
            f"{model_name} — Best Model (Default)"
            if model_name == DEFAULT_MODEL_NAME else model_name,
            model_name,
        )
        for model_name in AVAILABLE_MODELS
    ]
    return {
        "choices": choices,
        "default": DEFAULT_MODEL_NAME,
        "label": "Prediction Model",
        "output_count": 3,
        "initial_comparison_html": (
            '<div class="pm-comparison-card">'
            '<div class="pm-summary-heading">All Models Comparison</div>'
            '<p class="pm-model-disclaimer">'
            f'{MODEL_DISCLAIMER_TEXT}'
            '</p></div>'
        ),
    }


def build_ml_interface():
    ml_badge = _logo_img_tag("", "P")
    ui_config = get_ml_screening_ui_config()

    gr.HTML(f"""
    <div class="pm-page-header">
        <span class="pm-brand-badge">{ml_badge}</span>
        <div>
            <h1 class="pm-page-title">
                PickMe AI - ML Screening Simulator
            </h1>
            <p class="pm-page-sub">
                Machine Learning Final Project | Team 6
            </p>
        </div>
    </div>
    """)

    gr.Markdown(
        "Choose a trained model, predict resume shortlisting from structured "
        "candidate features, and compare all six models on the same inputs."
    )

    model_input = gr.Dropdown(
                    choices=ui_config["choices"],
                    value=ui_config["default"],
                    label=ui_config["label"],
                    info="Logistic Regression is the Best Model (Default).",
                )

    gr.HTML(
                    '<span class="pm-best-badge">Best Model (Default): '
                    'Logistic Regression</span>'
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Candidate Features")

            years_input = gr.Slider(
                minimum=0,
                maximum=15,
                step=1,
                value=5,
                label="Years of Experience"
            )

            skills_input = gr.Slider(
                minimum=0.5,
                maximum=100,
                step=0.1,
                value=80,
                label="Skills Match Score"
            )

            education_input = gr.Dropdown(
                choices=EDUCATION_LEVELS,
                value="Bachelors",
                label="Education Level"
            )

            projects_input = gr.Slider(
                minimum=0,
                maximum=25,
                step=1,
                value=12,
                label="Project Count"
            )

            resume_input = gr.Number(
                value=550,
                minimum=150,
                maximum=900,
                precision=0,
                label="Resume Length"
            )

            github_input = gr.Number(
                value=300,
                minimum=0,
                maximum=837,
                precision=0,
                label="GitHub Activity"
            )

            

            predict_btn = gr.Button(
                "Run ML Prediction",
                variant="primary"
            )

        with gr.Column(scale=1):
            gr.Markdown("### Screening Results")

            prediction_out = gr.HTML(
                value="""
                <div class="pm-fit-card">
                    <span class="pm-fit-eyebrow">
                        Simulated Screening Result
                    </span>

                    <div class="pm-fit-metric">--</div>

                    <p class="pm-fit-desc">
                        Enter candidate features and click
                        Run ML Prediction to view the result.
                    </p>
                </div>
                """
            )

            feature_out = gr.HTML()

    comparison_out = gr.HTML(value=ui_config["initial_comparison_html"])

    predict_btn.click(
        fn=run_ml_screening,
        inputs=[
            model_input,
            years_input,
            skills_input,
            education_input,
            projects_input,
            resume_input,
            github_input
        ],
        outputs=[
            prediction_out,
            feature_out,
            comparison_out,
        ]
    )


def build_cv_interface():
    sidebar_logo = _logo_img_tag("pm-logo", "P")
    header_logo = _logo_img_tag("", "")

    with gr.Row(equal_height=False):
        with gr.Column(scale=3, min_width=295, elem_classes=["pm-sidebar"]):
            gr.HTML(
                f"""
                <div class="pm-sidebar-brand">
                    {sidebar_logo}
                    <div><strong>PickMe AI</strong></div>
                </div>
                """
            )
            gr.Markdown("CV & role inputs — click **Estimate Fit** to extract features and evaluate alignment.")

            gr.Markdown("CV Input", elem_classes=["pm-sidebar-group"])
            cv_file = gr.File(
                label="Upload CV (PDF, DOCX, TXT)",
                file_types=[".pdf", ".docx", ".txt"],
                type="filepath",
            )
            cv_text_box = gr.Textbox(
                label="Or paste CV text",
                placeholder="Paste your CV text here...",
                lines=4,
            )

            gr.Markdown("Target Role", elem_classes=["pm-sidebar-group"])
            job_title_box = gr.Textbox(
                label="Job Title",
                placeholder="Enter your target job title...",
                value=""
            )

            job_desc_box = gr.Textbox(
                label="Job Description",
                placeholder="Paste the job description and requirements here...",
                lines=6,
                value=""
            )

            gr.Markdown("Candidate Context", elem_classes=["pm-sidebar-group"])
            exp_level_box = gr.Dropdown(
                choices=["Student / Intern", "Entry Level (0-1 yrs)", "Junior (1-3 yrs)", "Mid Level (3+ yrs)"],
                value="Student / Intern",
                label="Experience level",
            )
            readiness_goal_slider = gr.Slider(
                minimum=50,
                maximum=95,
                step=5,
                value=75,
                label="Target fit goal (%)",
            )

            with gr.Row():
                sample_btn = gr.Button("Load Sample CV")
                run_btn = gr.Button("Estimate Fit", variant="primary")

        with gr.Column(scale=9, elem_classes=["pm-main"]):
            gr.HTML(
                f"""
                <div class="pm-page-header">
                    <span class="pm-page-icon">{header_logo}</span>
                    <div>
                        <h1 class="pm-page-title">PickMe CV Fit &amp; Improvement</h1>
                        <p class="pm-page-sub">Check role skills, review extracted ML features, predict shortlisting, and get tips after prediction.</p>
                    </div>
                </div>
                """
            )

            all_terms_state = gr.State([])
            analysis_context_state = gr.State({})

            gr.Markdown("### Role Keyword & Skill Checklist")
            gr.Markdown(
                "Pre-checked items were found in your CV. Tick or untick phrases/skills to update "
                "**skills_match_score %** and your summary below."
            )
            skill_checklist = gr.CheckboxGroup(
                choices=[],
                value=[],
                label="Key phrases & terms from Job Title & Description",
                interactive=True,
            )
            fit_status_md = gr.Markdown("")

            gr.Markdown("### Extracted ML Features & Shortlist Prediction")
            gr.Markdown(
                "Edit **Education**, **Years of Experience**, **Project Count**, or **GitHub Activity** if needed. "
                "**Skills Match Score**, **Resume Length**, and **Smoothed Projects/Year** are auto-computed."
            )

            with gr.Row():
                cv_edu_box = gr.Dropdown(
                    choices=EDUCATION_LEVELS,
                    value="Bachelors",
                    label="education_level (Editable)",
                    interactive=True,
                )
                cv_exp_box = gr.Number(
                    value=0,
                    precision=0,
                    minimum=0,
                    label="years_experience (Editable)",
                    interactive=True,
                )
                cv_proj_box = gr.Number(
                    value=0,
                    precision=0,
                    minimum=0,
                    label="project_count (Editable)",
                    interactive=True,
                )
                cv_github_box = gr.Number(
                    value=0,
                    precision=0,
                    minimum=0,
                    label="github_activity (Editable)",
                    interactive=True,
                )

            with gr.Row():
                cv_skills_score_ro = gr.Number(
                    value=0.0,
                    label="skills_match_score % (Auto / Checklist)",
                    interactive=False,
                )
                cv_resume_len_ro = gr.Number(
                    value=0,
                    precision=0,
                    label="resume_length words (Auto from CV)",
                    interactive=False,
                )
                cv_ratio_ro = gr.Number(
                    value=0.0,
                    label="projects_per_year_smoothed (Auto-Updated)",
                    interactive=False,
                )

            cv_ml_btn = gr.Button("Predict Shortlist with ML Model", variant="primary")
            cv_ml_result_out = gr.HTML()

            with gr.Accordion("How to improve before applying", open=True):
                improvements_out = gr.Markdown(
                    "Click **Predict Shortlist with ML Model** above to see tailored improvement tips after your prediction."
                )

            summary_out = gr.HTML()

            with gr.Accordion("About the model", open=False):
                about_model_out = gr.Markdown()

            gr.HTML(
                """
                <p class="pm-footer-note">
                    CV extraction and heuristic analysis paired with your trained Logistic
                    Regression screening model for educational purposes.
                </p>
                """
            )

    inputs_list = [
        cv_file,
        cv_text_box,
        job_title_box,
        job_desc_box,
        exp_level_box,
        readiness_goal_slider,
    ]
    outputs_list = [
        skill_checklist,
        fit_status_md,
        all_terms_state,
        analysis_context_state,
        cv_edu_box,
        cv_exp_box,
        cv_proj_box,
        cv_github_box,
        cv_skills_score_ro,
        cv_resume_len_ro,
        cv_ratio_ro,
        cv_ml_result_out,
        improvements_out,
        summary_out,
        about_model_out,
    ]

    sample_btn.click(
        fn=load_sample,
        inputs=[],
        outputs=[job_title_box, job_desc_box, cv_text_box],
    ).then(
        fn=run_pickme_analysis,
        inputs=inputs_list,
        outputs=outputs_list,
    )

    run_btn.click(fn=run_pickme_analysis, inputs=inputs_list, outputs=outputs_list)

    skill_checklist.change(
        fn=on_checklist_change,
        inputs=[skill_checklist, all_terms_state, cv_skills_score_ro, analysis_context_state],
        outputs=[cv_skills_score_ro, summary_out],
    )

    cv_proj_box.change(
        fn=estimate_smoothed_ratio,
        inputs=[cv_proj_box, cv_exp_box],
        outputs=cv_ratio_ro,
    )
    cv_exp_box.change(
        fn=estimate_smoothed_ratio,
        inputs=[cv_proj_box, cv_exp_box],
        outputs=cv_ratio_ro,
    )

    cv_ml_btn.click(
        fn=run_cv_ml_prediction,
        inputs=[
            cv_exp_box,
            cv_skills_score_ro,
            cv_edu_box,
            cv_proj_box,
            cv_resume_len_ro,
            cv_github_box,
            analysis_context_state,
        ],
        outputs=[cv_ml_result_out, cv_ratio_ro, improvements_out],
    )


# Main PickMe Application
with gr.Blocks(title="PickMe AI") as demo:
    with gr.Tabs():
        with gr.Tab("ML Screening Simulator"):
            build_ml_interface()

        with gr.Tab("CV Fit & Improvement"):
            build_cv_interface()


if __name__ == "__main__":
    demo.launch(
        css=APP_CSS,
        theme=gr.themes.Soft(
            primary_hue="blue",
            neutral_hue="slate"
        ),
        allowed_paths=[str(BASE_DIR / "app" / "logo.png"), "app/logo.png", "logo.png"]
    )
