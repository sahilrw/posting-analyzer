import streamlit as st

from src.feature_engineering import analyze_posting


SAMPLE_TITLE = "Sr. Machine Learning Engineer III - AI Platform (Remote - US) #4521"
SAMPLE_DESCRIPTION = """We're hiring a Senior Machine Learning Engineer to join our AI Platform team.

Responsibilities:
- Design and ship production ML systems for ranking and recommendations
- Partner with data engineering to build robust feature pipelines on Spark and Airflow
- Mentor junior engineers and lead technical design reviews

Requirements:
- 5+ years of experience building production ML systems
- Strong proficiency in Python, SQL, and at least one of TensorFlow or PyTorch
- Hands-on experience with AWS, Docker, and Kubernetes
- Excellent communication and collaboration skills
- Track record of leadership and mentoring

Nice to have:
- Experience with Snowflake, dbt, or Databricks
- Background in NLP or recommender systems

Founded in 2010, Acme has been serving Fortune 500 customers for over 14 years.
"""


st.set_page_config(
    page_title="Job Posting Analyzer",
    page_icon=":briefcase:",
    layout="wide",
)


def _format_years(experience: dict) -> str:
    lo, hi = experience["min_years"], experience["max_years"]
    if lo is None:
        return "_not detected_"
    if hi is None:
        return f"**{lo}+ years**"
    if lo == hi:
        return f"**{lo} years**"
    return f"**{lo}–{hi} years**"


def _render_result(result: dict) -> None:
    role = result["role"]
    skills = result["skills"]
    experience = result["experience"]

    with st.container(border=True):
        st.markdown("### Role")
        st.markdown(f"**Original**  \n{role['original_title'] or '—'}")
        normalized = role['normalized_title'].title() if role['normalized_title'] else '—'
        seniority = role['seniority'].title() if role['seniority'] else '—'
        st.markdown(f"**Normalized**  \n{normalized}")
        st.markdown(f"**Seniority**  \n{seniority}")

    with st.container(border=True):
        st.markdown("### Experience")
        st.markdown(_format_years(experience))
        if experience["raw_match"]:
            st.caption(f'Matched: "{experience["raw_match"]}"')

    with st.container(border=True):
        st.markdown("### Skills")
        col_tech, col_soft = st.columns(2)
        with col_tech:
            st.markdown("**Technical**")
            if skills["technical"]:
                st.markdown(" ".join(f"`{s}`" for s in skills["technical"]))
            else:
                st.caption("_none detected_")
        with col_soft:
            st.markdown("**Soft**")
            if skills["soft"]:
                st.markdown(" ".join(f"`{s}`" for s in skills["soft"]))
            else:
                st.caption("_none detected_")

    with st.expander("Raw JSON"):
        st.json(result)


def main():
    st.title("Job Posting Analyzer")
    st.caption(
        "Paste a raw job description and get back a structured summary: "
        "role, skills, and experience requirements."
    )

    if "title" not in st.session_state:
        st.session_state.title = ""
    if "description" not in st.session_state:
        st.session_state.description = ""

    with st.sidebar:
        st.markdown("## About")
        st.markdown(
            "This app extracts structured data from unstructured job postings "
            "using rule-based NLP — regex patterns plus curated keyword "
            "dictionaries. No LLM, no API calls, runs locally in <50ms."
        )
        st.markdown("---")
        if st.button("Load sample posting", use_container_width=True):
            st.session_state.title = SAMPLE_TITLE
            st.session_state.description = SAMPLE_DESCRIPTION
        if st.button("Clear", use_container_width=True):
            st.session_state.title = ""
            st.session_state.description = ""

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.subheader("Input")
        st.text_input("Job title", key="title", placeholder="e.g. Senior Software Engineer")
        st.text_area(
            "Job description",
            key="description",
            height=420,
            placeholder="Paste the full job description here…",
        )
        analyze = st.button("Analyze", type="primary", use_container_width=True)

    with right:
        st.subheader("Analysis")
        if analyze:
            if not st.session_state.description.strip():
                st.warning("Please enter a job description.")
            else:
                result = analyze_posting(
                    st.session_state.title,
                    st.session_state.description,
                )
                _render_result(result)
        else:
            st.info("Enter a job title and description, then click **Analyze**.")


if __name__ == "__main__":
    main()
