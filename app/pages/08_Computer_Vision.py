import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
from PIL import Image
from src.vision.predict import ImageInspectionPredictor
from src.utils.config import IMAGES_DIR
from app.components.styles import inject_custom_css
from app.components.sidebar import render_sidebar

st.set_page_config(page_title="Computer Vision — IndustrialAI", page_icon="📷", layout="wide")
inject_custom_css()
render_sidebar()

st.markdown(
    """
    <div style="margin-bottom: 20px;">
        <h1 style="font-size: 26px; font-weight: 800; color: #f8fafc; margin: 0;">📷 Computer Vision Component Defect Inspection</h1>
        <p style="font-size: 13px; color: #94a3b8; margin: 2px 0 0 0;">Automated visual surface defect classification, confidence assessment, and inspection action recommendations.</p>
    </div>
    """,
    unsafe_allow_html=True
)

predictor = ImageInspectionPredictor()

col_input, col_result = st.columns([1, 1])

with col_input:
    st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
    st.markdown("### 📤 Upload Component Image")
    uploaded_file = st.file_uploader("Select Image File", type=["png", "jpg", "jpeg"])

    sample_images = list(IMAGES_DIR.glob("*/*.png"))
    selected_sample = None
    if not uploaded_file and sample_images:
        st.markdown("**Select Sample Component Image:**")
        sample_path_str = st.selectbox("Sample Gallery", [str(p) for p in sample_images[:10]])
        selected_sample = Path(sample_path_str)

    target_img = None
    if uploaded_file:
        target_img = Image.open(uploaded_file)
        st.image(target_img, caption="Uploaded Component Inspection Image", use_container_width=True)
    elif selected_sample:
        target_img = Image.open(selected_sample)
        st.image(target_img, caption=f"Sample: {selected_sample.name}", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col_result:
    st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
    st.markdown("### 🔍 Computer Vision Inspection Diagnosis")
    if target_img:
        res = predictor.predict_image(target_img)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f'<div class="telemetry-tile"><div class="telemetry-label">Predicted Condition</div><div class="telemetry-val" style="font-size:20px; color:#8b5cf6;">{res["predicted_condition"]}</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="telemetry-tile"><div class="telemetry-label">Confidence Score</div><div class="telemetry-val">{res["confidence_percentage"]}</div></div>', unsafe_allow_html=True)

        if res["is_low_confidence"]:
            st.warning(f"⚠️ {res['warning_message']}")

        st.markdown("<br>### 💡 Recommended Inspection Action:", unsafe_allow_html=True)
        st.info(res["recommended_action"])

        st.markdown("---")
        st.markdown("**Class Probability Breakdown:**")
        st.json(res["all_class_probabilities"])
    else:
        st.info("Upload an image or select a sample image to view automated visual inspection results.")
    st.markdown('</div>', unsafe_allow_html=True)
