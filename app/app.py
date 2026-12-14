import base64
import html
import json
import re
from collections import Counter
from pathlib import Path

import gradio as gr

from cv_extractor import extract_cv_text
from feature_builder import build_features
from prediction import predict_candidate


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

# ---------------------------------------------------------------------------
# 1. Model & Evaluation Metadata (Update with your best model's test metrics)
# ---------------------------------------------------------------------------
MODEL_PERF = {
    "model_name": "Logistic Regression",
    "primary_metric_label": "Test Macro F1",
    "primary_metric_value": "0.8867",
    "secondary_metric_label": "Cross-validation Macro F1",
    "secondary_metric_value": "0.8900",
    "accuracy": "90.52%",
    "roc_auc": "0.9648",
    "input_mode": "Structured Candidate Features",
}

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
    "looking", "seeking", "clear", "helpful", "expected"
}


# Machine Learning Screening Prediction
def run_ml_screening(
    years_experience,
    skills_match_score,
    education_level,
    project_count,
    resume_length,
    github_activity
):
    try:
        candidate_features = build_features(
            years_experience,
            skills_match_score,
            education_level,
            project_count,
            resume_length,
            github_activity
        )

        result = predict_candidate(candidate_features)
        probability = result["shortlist_probability"] * 100

        outcome = (
            "Shortlisted"
            if result["prediction"] == "Yes"
            else "Not Shortlisted"
        )

        projects_per_year = candidate_features[
            "projects_per_year_smoothed"
        ].iloc[0]

        result_html = f"""
        <div class="pm-fit-card">
            <div class="pm-fit-top-row">
                <span class="pm-fit-eyebrow">
                    Simulated Screening Result
                </span>
                <span class="pm-fit-pill">
                    Logistic Regression
                </span>
            </div>

            <div style="font-size:1.4rem;
                        font-weight:700;
                        margin-top:16px;
                        color:white;">
                {outcome}
            </div>

            <div class="pm-fit-metric">
                {probability:.4f}%
            </div>

            <p class="pm-fit-desc">
                Model-estimated shortlisting probability
                based on synthetic training data.
            </p>

            <div style="background:rgba(255,255,255,0.2);
                        border-radius:8px;
                        height:10px;
                        margin-top:16px;">
                <div style="background:white;
                            width:{probability}%;
                            height:10px;
                            border-radius:8px;">
                </div>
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
                    {project_count} projects /
                    ({years_experience} years + 1)
                </p>
            </div>
        </div>
        """

        return result_html, feature_html

    except Exception as error:
        raise gr.Error(str(error))


# ---------------------------------------------------------------------------
# 2. CV Extraction & Feature Computation
# ---------------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9+#.-]{1,}", text.lower())
    return [t.strip(".-") for t in tokens if len(t.strip(".-")) > 2 and t not in STOPWORDS]


def load_sample():
    role = "Business Data Analyst Intern"
    return role, SAMPLE_ROLES[role], SAMPLE_CV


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
        return (
            f"<div class='pm-warn'>Could not read your CV: {safe_error}</div>",
            "",
            "",
            "",
            "{}",
        )

    if not cv_text and cv_text_input.strip():
        cv_text = cv_text_input.strip()

    if not cv_text:
        return (
            "<div class='pm-warn'>Please upload your CV or paste your CV text (or click <strong>Load Sample CV</strong>) before analyzing.</div>",
            "",
            "",
            "",
            "{}",
        )

    if cv_text.startswith("[Install"):
        err_html = f"<div class='pm-warn'>{html.escape(cv_text)}</div>"
        return err_html, "", "", "", "{}"

    if not job_title.strip() or not job_desc.strip():
        return (
            "<div class='pm-warn'>Please enter a job title "
            "and job description before estimating CV fit.</div>",
            "",
            "",
            "",
            "{}",
        )

    cv_tokens = set(tokenize(cv_text))
    jd_counts = Counter(tokenize(f"{job_title} {job_desc}"))
    top_terms = [w for w, _ in jd_counts.most_common(20)]

    matched = [w for w in top_terms if w in cv_tokens]
    missing = [w for w in top_terms if w not in cv_tokens]

    kw_ratio = (len(matched) / len(top_terms)) if top_terms else 0.5
    title_words = tokenize(job_title)
    title_ratio = (
        sum(1 for w in title_words if w in cv_tokens) / len(title_words)
        if title_words else 0.6
    )
    metric_hits = len(re.findall(
        r"\b\d+%|\$\d+|\b\d+\s*(?:x|years?|months?|projects?|users?|clients?|rows?|records?)\b",
        cv_text.lower(),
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

    safe_title = html.escape(job_title.strip() or "the target role")
    safe_level = html.escape(experience_level)
    matched_display = html.escape(", ".join(matched[:5]) if matched else "None detected yet")
    missing_display = html.escape(", ".join(missing[:5]) if missing else "None")

    top_cards_html = f"""
    <div class="pm-top-grid">
        <div class="pm-fit-card">
            <div class="pm-fit-top-row">
                <span class="pm-fit-eyebrow">Estimated CV fit score</span>
                <span class="pm-fit-pill">{html.escape(status_note)}</span>
            </div>
            <div class="pm-fit-metric">{score_pct}%</div>
            <p class="pm-fit-desc">
                PickMe's estimated alignment for your CV against <strong>{safe_title}</strong>.
                It helps you spot gaps and improve your CV before applying, and does not guarantee hiring decisions.
            </p>
        </div>

        <div class="pm-perf-card">
            <div class="pm-perf-title">How your fit score is calculated</div>

            <div class="pm-perf-row">
                <span class="pm-perf-key">Keyword match</span>
                <span class="pm-perf-val">{round(kw_ratio * 100)}% (52% weight)</span>
            </div>

            <div class="pm-perf-row">
                <span class="pm-perf-key">Job title alignment</span>
                <span class="pm-perf-val">{round(title_ratio * 100)}% (23% weight)</span>
            </div>

            <div class="pm-perf-row">
                <span class="pm-perf-key">Achievement signals</span>
                <span class="pm-perf-val">{round(impact_ratio * 100)}% (25% weight)</span>
            </div>

            <p class="pm-perf-key">
                This is a heuristic estimate, not a validated measure of hiring success.
            </p>
        </div>
    </div>
    """

    word_count = len(cv_text.split())
    summary_html = f"""
    <div class="pm-summary-card">
        <div class="pm-summary-heading">Candidate &amp; role summary</div>
        <div class="pm-summary-grid">
            <div class="pm-sum-item">
                <div class="pm-sum-label">Target role</div>
                <div class="pm-sum-val">{html.escape(job_title.strip() or "Not specified")}</div>
            </div>
            <div class="pm-sum-item">
                <div class="pm-sum-label">Experience level</div>
                <div class="pm-sum-val">{safe_level}</div>
            </div>
            <div class="pm-sum-item">
                <div class="pm-sum-label">Keyword match</div>
                <div class="pm-sum-val">{len(matched)}/{len(top_terms) or 1} ({round(kw_ratio*100)}%)</div>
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

    recs = []
    if missing:
        recs.append(
            f"- **Add relevant missing keywords:** If accurate to your experience, weave terms like `{', '.join(missing[:5])}` into your skills or project bullets."
        )
    if metric_hits < 2:
        recs.append(
            "- **Quantify your impact:** Add measurable outcomes (e.g., percentage improvements, record counts, time saved, or users reached) instead of listing duties alone."
        )
    if title_ratio < 0.7 and job_title.strip():
        recs.append(
            f"- **Clarify target positioning:** Highlight **{job_title.strip()}** or closely aligned skills near the top of your CV."
        )
    if word_count < 160:
        recs.append(
            "- **Add more detail:** Expand your project or internship descriptions with the tools used, actions taken, and results achieved."
        )
    if not recs:
        recs.append(
            "- **Ready for a final polish:** Your CV aligns well with the target role—check formatting, dates, and typos before submitting."
        )

    improvements_md = "\n".join(recs)

    about_model_md = (
        "**PickMe AI** helps candidates evaluate CV alignment with a target job "
        "and identify areas for improvement.\n\n"
        "- **CV Fit Analysis:** Uses a feature-weighted heuristic estimator "
        "based on keyword match, job title alignment, and quantified achievements.\n"
        "- **ML Screening Model:** Logistic Regression is a separate experimental "
        "model trained on synthetic structured data. It does not generate the CV Fit Score.\n"
        "- **Limitation:** The ML model is a proof of concept and is not validated "
        "for real recruitment decisions."
    )

    record_payload = {
        "job_title": job_title.strip(),
        "experience_level": experience_level,
        "target_readiness_pct": target_readiness,
        "cv_word_count": word_count,
        "metric_mentions": metric_hits,
        "matched_keywords": matched[:12],
        "missing_keywords": missing[:12],
        "cv_fit_score_pct": score_pct,
        "score_method": "Feature-weighted heuristic estimator",
    }

    return (
        top_cards_html,
        summary_html,
        improvements_md,
        about_model_md,
        json.dumps(record_payload, indent=2),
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

/* Top Row: PickMe Royal Blue Hero Card + Model Performance Card */
.pm-top-grid {
    display: grid;
    grid-template-columns: 1.45fr 1fr;
    gap: 16px;
    margin-bottom: 16px;
}
@media (max-width: 900px) {
    .pm-top-grid { grid-template-columns: 1fr; }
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

/* Summary Strip Card */
.pm-summary-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 18px 22px;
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
def build_ml_interface():
    ml_badge = _logo_img_tag("", "P")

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
        "Explore how our trained Logistic Regression "
        "model predicts resume shortlisting using "
        "structured candidate features."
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
                choices=[
                    "High School",
                    "Bachelors",
                    "Masters",
                    "PhD"
                ],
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

            gr.HTML(f"""
            <div class="pm-perf-card">
                <div class="pm-perf-title">
                    Model Performance
                </div>

                <div class="pm-perf-row">
                    <span class="pm-perf-key">Model</span>
                    <span class="pm-perf-val">
                        {MODEL_PERF['model_name']}
                    </span>
                </div>

                <div class="pm-perf-row">
                    <span class="pm-perf-key">Test Accuracy</span>
                    <span class="pm-perf-val">
                        {MODEL_PERF['accuracy']}
                    </span>
                </div>

                <div class="pm-perf-row">
                    <span class="pm-perf-key">Test Macro F1</span>
                    <span class="pm-perf-val">
                        {MODEL_PERF['primary_metric_value']}
                    </span>
                </div>

                <div class="pm-perf-row">
                    <span class="pm-perf-key">CV Macro F1</span>
                    <span class="pm-perf-val">
                        {MODEL_PERF['secondary_metric_value']}
                    </span>
                </div>

                <div class="pm-perf-row">
                    <span class="pm-perf-key">ROC AUC</span>
                    <span class="pm-perf-val">
                        {MODEL_PERF['roc_auc']}
                    </span>
                </div>
            </div>
            """)

            gr.Markdown(
                "**Disclaimer:** This model was trained "
                "on synthetic data for an educational "
                "machine learning project. Its predictions "
                "are not validated for real recruitment "
                "decisions."
            )

    predict_btn.click(
        fn=run_ml_screening,
        inputs=[
            years_input,
            skills_input,
            education_input,
            projects_input,
            resume_input,
            github_input
        ],
        outputs=[
            prediction_out,
            feature_out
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
            gr.Markdown("CV & role inputs — click **Estimate Fit** to evaluate alignment.")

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
                        <p class="pm-page-sub">Understand how your CV matches a target role and how to strengthen it before applying.</p>
                    </div>
                </div>
                """
            )

            top_cards_out = gr.HTML()
            summary_out = gr.HTML()

            with gr.Accordion("How to improve before applying", open=True):
                improvements_out = gr.Markdown()

            with gr.Accordion("About the model", open=False):
                about_model_out = gr.Markdown()

            with gr.Accordion("CV Analysis Summary (JSON)", open=False):
                record_out = gr.Code(language="json")

            gr.HTML(
                """
                <p class="pm-footer-note">
                    Rule-based CV analysis for educational purposes.
                    This feature is separate from the trained Logistic
                    Regression screening model.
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
        top_cards_out,
        summary_out,
        improvements_out,
        about_model_out,
        record_out,
    ]

    sample_btn.click(
        fn=load_sample,
        inputs=[],
        outputs=[job_title_box, job_desc_box, cv_text_box],
    ).then(
        fn=run_pickme_analysis,
        inputs=inputs_list,
        outputs=outputs_list
    )

    run_btn.click(fn=run_pickme_analysis, inputs=inputs_list, outputs=outputs_list)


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