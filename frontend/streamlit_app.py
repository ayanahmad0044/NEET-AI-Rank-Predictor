from __future__ import annotations

import requests
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


try:
    API_BASE = st.secrets.get("API_BASE", "http://localhost:8000")
except StreamlitSecretNotFoundError:
    API_BASE = "http://localhost:8000"

st.set_page_config(page_title="NEETRankAI", layout="wide")
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #f5f7ff 0%, #eefaf6 100%);
    }
    h1, h2, h3 {
        color: #12355b !important;
    }
    p, label, .stCaption {
        color: #243b53;
    }
    [data-testid="stForm"] {
        background-color: #ffffff;
        border: 1px solid #d8e4ff;
        border-radius: 14px;
        padding: 1rem 1rem 0.5rem 1rem;
        box-shadow: 0 6px 18px rgba(31, 64, 104, 0.08);
    }
    [data-testid="stMetricValue"] {
        color: #0b6e4f;
    }
    .stButton button, .stFormSubmitButton button {
        background-color: #0b6e4f !important;
        color: white !important;
        border-radius: 10px !important;
        border: none !important;
    }
    .stButton button:hover, .stFormSubmitButton button:hover {
        background-color: #09563e !important;
    }
    .custom-footer {
        margin-top: 2rem;
        text-align: center;
        color: #355070;
        font-weight: 600;
        opacity: 0.85;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("NEETRankAI Counseling Assistant")
st.caption("Predict rank, shortlist colleges, and choose the right medical pathway.")

with st.form("neetrank_form"):
    st.subheader("Student Profile")
    c1, c2, c3 = st.columns(3)
    with c1:
        marks = st.slider("NEET Marks", 0, 720, 600)
        year = st.number_input("Counselling Year", min_value=2017, max_value=2100, value=2026)
    with c2:
        category = st.selectbox("Category", ["GEN", "OBC", "SC", "ST", "EWS"])
        quota = st.selectbox("Quota", ["AIQ", "STATE"])
    with c3:
        state = st.selectbox(
            "Preferred State",
            [
                "Karnataka",
                "Maharashtra",
                "Delhi",
                "Tamil Nadu",
                "Kerala",
                "Uttar Pradesh",
                "Rajasthan",
                "Gujarat",
                "Telangana",
                "West Bengal",
            ],
        )
        top_n = st.slider("Max Colleges", min_value=5, max_value=50, value=20, step=5)

    st.subheader("Career Preferences")
    p1, p2, p3 = st.columns(3)
    with p1:
        budget_lakh = st.number_input(
            "Budget (Lakh/Year)", min_value=0.5, max_value=100.0, value=8.0
        )
    with p2:
        interest = st.selectbox("Interest", ["clinical", "surgery", "research", "public_health"])
    with p3:
        broaden_search = st.toggle(
            "Broaden Search",
            value=True,
            help=(
                "If exact filters return fewer colleges, include nearby years and "
                "related options so you still get a usable shortlist."
            ),
        )

    run = st.form_submit_button("Generate Counseling Report", type="primary")

if run:
    try:
        with st.spinner("Running rank prediction and recommendations..."):
            rank_resp = requests.post(
                f"{API_BASE}/predict-rank",
                json={"marks": marks, "year": int(year), "category": category},
                timeout=20,
            )
            rank_resp.raise_for_status()
            rank_data = rank_resp.json()

            college_resp = requests.post(
                f"{API_BASE}/predict-colleges",
                json={
                    "predicted_rank": rank_data["predicted_rank"],
                    "category": category,
                    "state": state,
                    "quota": quota,
                    "year": int(year),
                    "top_n": int(top_n),
                    "broaden_search": broaden_search,
                },
                timeout=20,
            )
            college_resp.raise_for_status()
            college_data = college_resp.json()["recommendations"]

            field_resp = requests.post(
                f"{API_BASE}/recommend-field",
                json={
                    "predicted_rank": rank_data["predicted_rank"],
                    "budget_lakh": budget_lakh,
                    "interest": interest,
                },
                timeout=20,
            )
            field_resp.raise_for_status()
            field_data = field_resp.json()["recommendations"]
    except requests.RequestException as exc:
        st.error(
            f"Could not connect to backend at {API_BASE}. Ensure FastAPI is running. Details: {exc}"
        )
        st.stop()

    st.subheader("Rank Forecast")
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Rank", f"{rank_data['predicted_rank']:.0f}")
    m2.metric("Confidence Low", f"{rank_data['rank_low']:.0f}")
    m3.metric("Confidence High", f"{rank_data['rank_high']:.0f}")

    st.subheader("College Shortlist")
    st.caption(
        "Match source explains whether a recommendation came from exact filters or broadened fallback."
    )
    if not college_data:
        st.warning(
            "No colleges found for current filters. Turn on Broaden Search, switch quota to AIQ, "
            "or select a category/state with available cutoff data."
        )
    else:
        st.dataframe(college_data, use_container_width=True, hide_index=True)
        safe_count = sum(1 for c in college_data if c.get("recommendation_tier") == "Safe")
        st.info(f"Shortlist generated: {len(college_data)} colleges, with {safe_count} safe options.")

    st.subheader("Field Direction")
    st.dataframe(field_data, use_container_width=True, hide_index=True)
    if field_data:
        st.success(f"Best-fit field currently: {field_data[0]['field']}")

st.markdown('<div class="custom-footer">Built by  Ayan Ahmad</div>', unsafe_allow_html=True)
