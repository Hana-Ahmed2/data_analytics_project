import streamlit as st

# Page config
st.set_page_config(
    page_title="DEPI Diabetes Detection",
    layout="centered",
    page_icon="🩺"
)

# Background + flash prevention CSS
st.markdown(
    """
    <style>
    /* Main background */
    .stApp {
        background: linear-gradient(to bottom right, #bfdbfe, #ffffff) !important;
        background-attachment: fixed !important;
    }
    /* Keep sidebar its default dark/light color — do NOT override it */
    /* Flash prevention: color the loading overlay the same as the page bg */
    [data-testid="stAppViewContainer"]::before {
        content: "";
        position: fixed;
        inset: 0;
        background:  #bfdbfe;
        z-index: -1;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Header
st.markdown(
    """
    <h1 style='text-align: center; color: #2C3E50;'>🩺 DEPI Diabetes Detection</h1>
    <p style='text-align: center; font-size:18px; color: #34495E;'>
        Welcome to the DEPI system – your gateway to understanding and predicting diabetes.<br>
        Navigate through the tools below to either test yourself or explore detailed data analysis.
    </p>
    """,
    unsafe_allow_html=True
)

# Buttons
c1, c2 = st.columns(2)

with c1:
    if st.button("🧪 Test Yourself", use_container_width=True):
        st.switch_page("pages/input_form.py")

with c2:
    if st.button("📊 People with Diabetes", use_container_width=True):
        st.switch_page("pages/analysis.py")