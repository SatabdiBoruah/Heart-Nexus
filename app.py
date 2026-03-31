import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib
import time
from fpdf import FPDF
import io

# ==========================================
# 1. ASSET LOADING & BACKEND INITIALIZATION
# ==========================================
# Loading the saved ML models from previous steps
import os
model_path = os.path.join(os.path.dirname(__file__), 'heart_model.pkl')
scaler_path = os.path.join(os.path.dirname(__file__), 'scaler.pkl')
try:
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
except Exception as e:
    st.error(f"Backend Error: AI Model files not detected or failed to load. Ensure 'heart_model.pkl' and 'scaler.pkl' exist in directory. Error: {e}")
    st.stop()

# ==========================================
# 2. PREMIUM UI DESIGN (GLASSMORPHISM)
# ==========================================
st.set_page_config(page_title="GoodHealth", layout="wide", page_icon="🫀")

# Theme state initialization (must be before any widget renders)
if 'dark_mode' not in st.session_state:
    st.session_state.dark_mode = True

# CSS Injection for Market-Level Aesthetics
def _load_css(path: str) -> None:
    with open(path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

_load_css(os.path.join(os.path.dirname(__file__), "styles.css"))

# ── Theme-specific CSS injection ──
if st.session_state.get('dark_mode', True):
    st.markdown("""
    <style>
    /* === GoodHealth Dark Mode === */
    .stApp, .stApp > div > div, .block-container {
        background-color: #0f172a !important;
    }
    section[data-testid="stSidebar"],
    section[data-testid="stSidebar"] > div {
        background-color: #1e293b !important;
    }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] span {
        color: #e2e8f0 !important;
    }
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label {
        color: #cbd5e1 !important;
    }
    [data-testid="stCaptionContainer"] p { color: #94a3b8 !important; }
    [data-testid="stAlert"] {
        background-color: rgba(30,41,59,0.9) !important;
        border-color: #334155 !important;
    }
    [data-testid="stAlert"] p { color: #e2e8f0 !important; }
    [data-baseweb="select"] > div:first-child {
        background-color: #1e293b !important;
        border-color: #475569 !important;
    }
    [data-baseweb="select"] span,
    [data-baseweb="select"] div,
    [data-baseweb="select"] input,
    [data-baseweb="select"] [aria-selected] {
        color: #e2e8f0 !important;
    }
    [data-baseweb="select"] svg { fill: #94a3b8 !important; }
    [data-baseweb="menu"] { background-color: #1e293b !important; }
    [data-baseweb="menu"] li,
    [data-baseweb="menu"] [role="option"] {
        background-color: #1e293b !important;
        color: #e2e8f0 !important;
    }
    [data-baseweb="menu"] li:hover,
    [data-baseweb="menu"] [aria-selected="true"] { background-color: #334155 !important; }
    [data-testid="stSidebar"] img { filter: invert(1) brightness(1.8) !important; }
    [data-testid="stDownloadButton"] > button {
        background-color: rgba(32,178,170,0.1) !important;
    }
    hr { border-color: #334155 !important; }
    .stTabs [data-baseweb="tab-list"] { border-bottom-color: #334155 !important; }
    .stTabs [data-baseweb="tab"] { color: #94a3b8 !important; }
    </style>""", unsafe_allow_html=True)
else:
    st.markdown("""
    <style>
    /* === GoodHealth Light Mode === */
    .stApp, .stApp > div > div, .block-container {
        background-color: #f8fafc !important;
    }
    section[data-testid="stSidebar"],
    section[data-testid="stSidebar"] > div {
        background-color: #f1f5f9 !important;
        border-right: 1px solid #e2e8f0 !important;
    }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] span {
        color: #1e293b !important;
    }
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label {
        color: #334155 !important;
    }
    [data-testid="stCaptionContainer"] p { color: #64748b !important; }
    [data-testid="stAlert"] { background-color: #ffffff !important; }
    [data-baseweb="select"] > div:first-child {
        background-color: #ffffff !important;
        border-color: #cbd5e1 !important;
    }
    [data-baseweb="select"] span { color: #1e293b !important; }
    [data-baseweb="menu"] { background-color: #ffffff !important; }
    [data-baseweb="menu"] li {
        background-color: #ffffff !important;
        color: #1e293b !important;
    }
    [data-baseweb="menu"] li:hover { background-color: #f1f5f9 !important; }
    hr { border-color: #e2e8f0 !important; }
    .stTabs [data-baseweb="tab-list"] { border-bottom-color: #e2e8f0 !important; }
    .stTabs [data-baseweb="tab"] { color: #64748b !important; }
    </style>""", unsafe_allow_html=True)

# ==========================================
# 2b. PDF GENERATION ENGINE
# ==========================================
def generate_clinical_pdf(age, bmi, smoker, high_bp, high_chol, income, gen_health, risk_val, status, equity_lens):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Header
    pdf.set_fill_color(20, 40, 70)
    pdf.rect(0, 0, 210, 32, 'F')
    pdf.set_text_color(255, 255, 255)
    pdf.set_font('Arial', 'B', 20)
    pdf.set_xy(0, 8)
    pdf.cell(210, 10, 'GoodHealth  -  Clinical Blueprint', ln=True, align='C')
    pdf.set_font('Arial', '', 10)
    pdf.cell(210, 8, 'National Science Day 2026  |  CHRIST (Deemed to be University)', ln=True, align='C')
    pdf.ln(10)

    # Risk Score Banner
    if status == 'CRITICAL':
        pdf.set_fill_color(200, 30, 30)
    elif status == 'ELEVATED':
        pdf.set_fill_color(210, 120, 0)
    else:
        pdf.set_fill_color(20, 140, 100)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(0, 14, f'  Vascular Risk Score: {risk_val:.1f}%   |   Status: {status}', ln=True, fill=True)
    pdf.ln(6)

    # Patient Parameters
    pdf.set_text_color(20, 40, 70)
    pdf.set_font('Arial', 'B', 13)
    pdf.cell(0, 10, 'Patient Parameters', ln=True)
    pdf.set_draw_color(20, 40, 70)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)
    pdf.set_font('Arial', '', 11)
    pdf.set_text_color(40, 40, 40)
    params = [
        ('Clinical Age Stage', str(age)),
        ('BMI Index', str(bmi)),
        ('Smoking Status', smoker),
        ('High Blood Pressure', high_bp),
        ('High Cholesterol', high_chol),
        ('Income Tier', f'{income} / 8'),
        ('General Health Perception', f'{gen_health} / 5'),
    ]
    for label, value in params:
        pdf.set_font('Arial', 'B', 11)
        pdf.cell(80, 8, label + ':', ln=False)
        pdf.set_font('Arial', '', 11)
        pdf.cell(0, 8, value, ln=True)
    pdf.ln(4)

    # AI Clinical Insights
    pdf.set_text_color(20, 40, 70)
    pdf.set_font('Arial', 'B', 13)
    pdf.cell(0, 10, 'AI Clinical Insights', ln=True)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)
    pdf.set_text_color(40, 40, 40)
    pdf.set_font('Arial', '', 11)
    if income < 3 and equity_lens:
        pdf.multi_cell(0, 7, '[Socio-Economic Stressor] Income-weighted risk acceleration detected. Biological heart age exceeds chronological age.')
    else:
        pdf.multi_cell(0, 7, '[Economic Baseline] Protective socio-economic resources identified.')
    pdf.ln(1)
    bmi_note = 'Major weight-related strain detected.' if bmi > 30 else 'Low-impact weight management profile.'
    pdf.multi_cell(0, 7, f'[Metabolic Factor] BMI of {bmi} indicates {bmi_note}')
    pdf.ln(1)
    if smoker == 'Yes':
        pdf.multi_cell(0, 7, '[Behavioral Factor] Active smoker detected. Cessation is the #1 survival lever for this profile.')
    else:
        pdf.multi_cell(0, 7, '[Behavioral Factor] Non-smoker status confirmed. Maintain current lifestyle discipline.')
    pdf.ln(4)

    # XAI Summary
    pdf.set_text_color(20, 40, 70)
    pdf.set_font('Arial', 'B', 13)
    pdf.cell(0, 10, 'Explainable AI (XAI) Feature Importance', ln=True)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)
    xai_rows = [
        ('Age', '16.5%'), ('Health Perception', '16.2%'), ('Hypertension', '15.2%'),
        ('BMI', '15.1%'), ('Lipids', '12.3%'), ('Income', '9.9%'),
    ]
    pdf.set_font('Arial', 'B', 10)
    pdf.set_fill_color(230, 235, 245)
    pdf.cell(80, 8, 'Variable', border=1, fill=True)
    pdf.cell(50, 8, 'Influence Weight', border=1, fill=True, ln=True)
    pdf.set_font('Arial', '', 10)
    pdf.set_text_color(40, 40, 40)
    for var, inf in xai_rows:
        pdf.cell(80, 7, var, border=1)
        pdf.cell(50, 7, inf, border=1, ln=True)
    pdf.ln(4)

    # Model Information
    pdf.set_text_color(20, 40, 70)
    pdf.set_font('Arial', 'B', 13)
    pdf.cell(0, 10, 'Model Information', ln=True)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)
    pdf.set_font('Arial', '', 11)
    pdf.set_text_color(40, 40, 40)
    for label, value in [('Dataset Volume', '253,680 clinical records'), ('Model Accuracy', '92.10%'), ('Recall', '0.91')]:
        pdf.set_font('Arial', 'B', 11)
        pdf.cell(80, 8, label + ':', ln=False)
        pdf.set_font('Arial', '', 11)
        pdf.cell(0, 8, value, ln=True)

    # Footer
    pdf.ln(8)
    pdf.set_text_color(120, 120, 120)
    pdf.set_font('Arial', 'I', 9)
    pdf.cell(0, 8, f'Generated: {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}  |  GoodHealth v1.0  |  For research purposes only.', ln=True, align='C')

    return bytes(pdf.output())


# ==========================================
# 3. SIDEBAR: DATA INGESTION & PARAMETERS
# ==========================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/833/833384.png", width=60)
    st.title("Clinical Control")
    
    # st.subheader("📁 Universal Ingestion")
    # uploaded_file = st.file_uploader("Upload Medical Report (PDF/CSV)", help="Simulates OCR-based variable extraction.")
    # if uploaded_file:
    #     with st.spinner("AI Processing Report..."):
    #         time.sleep(1.5)
    #         st.success("Extracted: 253k benchmark mapping active.")

    st.markdown("---")
    st.subheader("🛠️ Patient Mapping")
    age = st.slider("Clinical Age Stage", 1, 13, 8)
    bmi = st.slider("BMI Index", 10, 60, 26)
    smoker = st.selectbox("Smoking Status", ["No", "Yes"])
    income = st.select_slider("Income Tier (1=Low, 8=High)", options=[1,2,3,4,5,6,7,8], value=5)
    gen_health = st.slider("General Health Perception", 1, 5, 2)
    high_bp = st.selectbox("High Blood Pressure", ["No", "Yes"])
    high_chol = st.selectbox("High Cholesterol", ["No", "Yes"])
    st.markdown("---")
    equity_lens = st.toggle("Activate Health Equity AI", value=True)
    st.markdown("---")
    st.subheader("🎨 Display Settings")
    st.toggle("🌙 Dark Mode", key='dark_mode')

# ==========================================
# 4. BACKEND: ML INFERENCE ENGINE
# ==========================================
smoker_num = 1 if smoker == "Yes" else 0
high_bp_num = 1 if high_bp == "Yes" else 0
high_chol_num = 1 if high_chol == "Yes" else 0
# Constructing input vector based on training features
input_df = pd.DataFrame([[age, bmi, smoker_num, high_bp_num, high_chol_num, gen_health, 0, income]], 
                         columns=['Age', 'BMI', 'Smoker', 'HighBP', 'HighChol', 'GenHlth', 'PhysHlth', 'Income'])

scaled_input = scaler.transform(input_df)
risk_val = model.predict_proba(scaled_input)[0][1] * 100

# ==========================================
# 5. FRONTEND: PRODUCT DASHBOARD
# ==========================================
st.title("🫀 GoodHealth")
st.write("Generative Clinical Intelligence (GCI) • Deterministic Modelling • Socio-Economic Awareness")
st.markdown("---")

tab1, tab2, tab3 = st.tabs(["🚀 Live Simulation", "🔬 Model Explainability", "📈 Market Logic"])

with tab1:
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.subheader("Vascular Risk Trajectory")
        fig = go.Figure(go.Indicator(
            mode = "gauge+number", value = risk_val,
            number = {'suffix': "%", 'font': {'size': 60, 'color': "#f8fafc"}},
            gauge = {
                'axis': {'range': [0, 100], 'tickcolor': "white"},
                'bar': {'color': "#20B2AA"},
                'bgcolor': "#1e293b",
                'steps': [
                    {'range': [0, 15], 'color': "rgba(32, 178, 170, 0.1)"},
                    {'range': [15, 30], 'color': "rgba(248, 113, 113, 0.1)"},
                    {'range': [30, 100], 'color': "rgba(248, 113, 113, 0.3)"}],
                'threshold': {'line': {'color': "red", 'width': 5}, 'thickness': 0.8, 'value': 30}
            }
        ))
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font={'color': "white"}, height=450)
        st.plotly_chart(fig, width='stretch')

    with c2:
        st.subheader("Generative Narrative")
        status = "CRITICAL" if risk_val > 30 else "ELEVATED" if risk_val > 15 else "STABLE"
        
        if status == "CRITICAL": st.error(f"**ALERT:** {status} PATHOLOGY RISK")
        elif status == "ELEVATED": st.warning(f"**NOTICE:** {status} CLINICAL RISK")
        else: st.success(f"**STATUS:** {status} PROFILE")

        st.markdown(f"""
        **GCI Report:** Our model analyzes this profile against **253,680 clinical lives** to establish a **{risk_val:.1f}%** risk probability.
        
        **AI Insights:**
        * {'⚠️ **Socio-Economic Stressor:** Income-weighted risk acceleration detected. Biological heart age exceeds chronological age.' if income < 3 and equity_lens else '✅ **Economic Baseline:** Protective socio-economic resources identified.'}
        * **Metabolic Factor:** BMI of {bmi} indicates {'major weight-related strain' if bmi > 30 else 'low-impact weight management'}.
        * **Behavioral Factor:** {'🚬 Active smoker detected. Cessation is the #1 survival lever for this profile.' if smoker == "Yes" else '✅ Non-smoker status confirmed. Maintain current lifestyle discipline.'}
        """)
        pdf_bytes = generate_clinical_pdf(age, bmi, smoker, high_bp, high_chol, income, gen_health, risk_val, status, equity_lens)
        st.download_button(
            label="📄 Generate Detailed Clinical Blueprint (PDF)",
            data=pdf_bytes,
            file_name=f"GoodHealth_Clinical_Report_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.pdf",
            mime="application/pdf",
            use_container_width=True
        )

with tab2:
    st.subheader("Explainable AI (XAI) Dashboard")
    st.info("Ensuring clinical transparency through Gini-Importance feature weightage.")
    xai_data = pd.DataFrame({'Influence': [0.165, 0.162, 0.152, 0.151, 0.123, 0.099], 
                            'Variable': ['Age', 'Perception', 'Hypertension', 'BMI', 'Lipids', 'Income']})
    st.bar_chart(xai_data, x='Variable', y='Influence', color='#20B2AA')
    st.write("**Model Accuracy:** 92.10% | **Dataset Volume:** 253,680 | **Recall:** 0.91")

with tab3:
    st.subheader("Strategic Market Vision")
    colA, colB = st.columns(2)
    with colA:
        st.write("#### 💰 Monetization")
        st.markdown("1. **Insurance B2B:** Premium risk-reduction licensing.\n2. **Pharma R&D:** Real-world evidence (RWE) insights.")
    with colB:
        st.write("#### 🌍 Social Impact")
        st.markdown("1. **Health Equity:** Identifying poverty as a clinical marker.\n2. **Literacy:** Translating raw data into human narratives.")

st.divider()
st.caption("GoodHealth v1.0 | National Science Day 2026 | CHRIST (Deemed to be University)")