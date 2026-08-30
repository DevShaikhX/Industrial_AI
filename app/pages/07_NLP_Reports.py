import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import pandas as pd
from src.data.loader import DataLoader
from src.nlp.classification import ReportClassifier
from src.nlp.similarity import ReportSimilaritySearch
from app.components.styles import inject_custom_css
from app.components.sidebar import render_sidebar

st.set_page_config(page_title="NLP Technician Reports — IndustrialAI", page_icon="📝", layout="wide")
inject_custom_css()
render_sidebar()

st.markdown(
    """
    <div style="margin-bottom: 20px;">
        <h1 style="font-size: 26px; font-weight: 800; color: #f8fafc; margin: 0;">📝 NLP Technician Report Intelligence</h1>
        <p style="font-size: 13px; color: #94a3b8; margin: 2px 0 0 0;">Automated text categorization, TF-IDF keyword extraction, and historical resolution search via Cosine Similarity.</p>
    </div>
    """,
    unsafe_allow_html=True
)

loader = DataLoader()
classifier = ReportClassifier()
search_engine = ReportSimilaritySearch()

try:
    reports_df = loader.load_raw_csv("technician_reports.csv")
    maint_df = loader.load_raw_csv("maintenance.csv")

    classifier.fit(reports_df["report_text"].tolist(), reports_df["issue_type"].tolist())
    search_engine.index_reports(reports_df, maint_df)

    st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
    st.markdown("### ✍️ Technician Log Text Analysis")
    default_text = "Machine M-014: Abnormal vibration noticed in spindle motor. Bearing noise level elevated and thermal runaway warning logged."
    user_report = st.text_area("Technician Report Input", value=default_text, height=90)

    if st.button("🔍 Process Report & Retrieve Similar Cases", type="primary"):
        res = classifier.predict(user_report)
        keywords = classifier.extract_keywords(user_report, top_n=5)

        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f'<div class="telemetry-tile"><div class="telemetry-label">Predicted Category</div><div class="telemetry-val" style="font-size:20px; color:#8b5cf6;">{res["predicted_category"]}</div></div>', unsafe_allow_html=True)
        with c2:
            sig_color = "#f87171" if res["condition_signal"] == "Critical" else ("#fbbf24" if res["condition_signal"] == "Concern" else "#34d399")
            st.markdown(f'<div class="telemetry-tile"><div class="telemetry-label">Condition Signal</div><div class="telemetry-val" style="font-size:20px; color:{sig_color};">{res["condition_signal"]}</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="telemetry-tile"><div class="telemetry-label">Confidence</div><div class="telemetry-val">{res["confidence"] * 100:.1f}%</div></div>', unsafe_allow_html=True)

        st.markdown("<br>**Extracted Keywords:** " + " ".join([f'<span class="badge-high">{k}</span>' for k in keywords]), unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 📚 Similar Historical Maintenance Cases")
        similar_reports = search_engine.find_similar_reports(user_report, top_n=3)

        for i, rep in enumerate(similar_reports, 1):
            with st.expander(f"Case {i}: Machine {rep['machine_id']} (Similarity Score: {rep['similarity_score'] * 100:.1f}%)"):
                st.write(f"**Report Text:** {rep['report_text']}")
                st.write(f"**Issue Category:** `{rep['issue_type']}`")
                st.write(f"**Component Replaced:** `{rep['component_replaced']}`")
                st.write(f"**Historical Downtime:** `{rep['downtime_hours']} hrs`")

    st.markdown('</div>', unsafe_allow_html=True)

except Exception as e:
    st.error(f"Error executing NLP processing: {e}")
