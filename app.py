import os
import io
import re
import datetime
import base64
import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from scipy.sparse import hstack, csr_matrix

# ================================================
# Page Config
# ================================================
st.set_page_config(
    page_title="Career Shield",
    page_icon="🕵️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================================================
# CSS — Full Attractive UI
# ================================================
st.markdown("""
<style>
    /* ---- Animated Background ---- */
    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        background-size: 400% 400%;
        animation: gradientBG 12s ease infinite;
    }
    @keyframes gradientBG {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    /* ---- Floating Circles Background ---- */
    .stApp::before {
        content: "";
        position: fixed;
        top: -100px; left: -100px;
        width: 400px; height: 400px;
        background: radial-gradient(circle, rgba(100,100,255,0.15), transparent 70%);
        border-radius: 50%;
        animation: float1 8s ease-in-out infinite;
        pointer-events: none;
        z-index: 0;
    }
    .stApp::after {
        content: "";
        position: fixed;
        bottom: -100px; right: -100px;
        width: 500px; height: 500px;
        background: radial-gradient(circle, rgba(255,75,75,0.12), transparent 70%);
        border-radius: 50%;
        animation: float2 10s ease-in-out infinite;
        pointer-events: none;
        z-index: 0;
    }
    @keyframes float1 {
        0%, 100% { transform: translate(0,0); }
        50%       { transform: translate(40px, 40px); }
    }
    @keyframes float2 {
        0%, 100% { transform: translate(0,0); }
        50%       { transform: translate(-40px, -40px); }
    }

    /* ---- Sidebar ---- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a3e 0%, #0d0d2b 100%);
        border-right: 1px solid rgba(100,100,255,0.3);
    }
    section[data-testid="stSidebar"] * { color: #e0e0ff !important; }

    /* ---- Main content cards ---- */
    .stTextArea textarea, .stTextInput input {
        background: rgba(255,255,255,0.07) !important;
        border: 1px solid rgba(100,149,237,0.5) !important;
        border-radius: 10px !important;
        color: #ffffff !important;
    }
    .stTextArea textarea:focus, .stTextInput input:focus {
        border: 1px solid #4da6ff !important;
        box-shadow: 0 0 10px rgba(77,166,255,0.3) !important;
    }

    /* ---- Buttons ---- */
    .stButton > button {
        background: linear-gradient(135deg, #667eea, #764ba2) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 12px 28px !important;
        font-size: 16px !important;
        font-weight: bold !important;
        letter-spacing: 0.5px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(102,126,234,0.4) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(102,126,234,0.6) !important;
    }

    /* ---- Metric boxes ---- */
    [data-testid="metric-container"] {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(100,149,237,0.3);
        border-radius: 12px;
        padding: 10px;
        backdrop-filter: blur(10px);
    }

    /* ---- Expander ---- */
    .streamlit-expanderHeader {
        background: rgba(255,255,255,0.05) !important;
        border-radius: 10px !important;
        color: #4da6ff !important;
    }

    /* ---- Hero Header ---- */
    .hero-header {
        background: linear-gradient(135deg, rgba(15,76,129,0.8), rgba(118,75,162,0.8));
        border: 1px solid rgba(77,166,255,0.4);
        border-radius: 20px;
        padding: 30px;
        text-align: center;
        margin-bottom: 20px;
        backdrop-filter: blur(10px);
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .hero-header h1 {
        font-size: 42px;
        font-weight: 900;
        background: linear-gradient(135deg, #4da6ff, #a855f7, #ff4b4b);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .hero-header p {
        color: #b0c4de;
        font-size: 16px;
        margin-top: 8px;
    }

    /* ---- Section Cards ---- */
    .section-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(100,149,237,0.25);
        border-radius: 16px;
        padding: 20px;
        backdrop-filter: blur(10px);
        margin-bottom: 15px;
    }

    /* ---- Badges ---- */
    .badge-fake {
        background: linear-gradient(135deg, #ff4b4b, #c0392b);
        color: white; padding: 16px 28px; border-radius: 14px;
        font-size: 26px; font-weight: bold; text-align: center;
        margin-top: 10px;
        box-shadow: 0 6px 25px rgba(255,75,75,0.5);
        animation: pulse-red 2s infinite;
    }
    .badge-real {
        background: linear-gradient(135deg, #21c354, #1a9c44);
        color: white; padding: 16px 28px; border-radius: 14px;
        font-size: 26px; font-weight: bold; text-align: center;
        margin-top: 10px;
        box-shadow: 0 6px 25px rgba(33,195,84,0.5);
        animation: pulse-green 2s infinite;
    }
    @keyframes pulse-red {
        0%, 100% { box-shadow: 0 6px 25px rgba(255,75,75,0.5); }
        50%       { box-shadow: 0 6px 40px rgba(255,75,75,0.9); }
    }
    @keyframes pulse-green {
        0%, 100% { box-shadow: 0 6px 25px rgba(33,195,84,0.5); }
        50%       { box-shadow: 0 6px 40px rgba(33,195,84,0.9); }
    }

    /* ---- Keyword badges ---- */
    .keyword-badge {
        display: inline-block;
        background: linear-gradient(135deg, #ff4b4b22, #ff4b4b44);
        color: #ff6b6b; border: 1px solid #ff4b4b;
        border-radius: 20px; padding: 4px 12px;
        margin: 3px; font-size: 13px; font-weight: 600;
    }
    .safe-badge {
        display: inline-block;
        background: linear-gradient(135deg, #21c35422, #21c35444);
        color: #21c354; border: 1px solid #21c354;
        border-radius: 20px; padding: 4px 12px;
        margin: 3px; font-size: 13px; font-weight: 600;
    }

    /* ---- Info Boxes ---- */
    .tip-box {
        background: linear-gradient(135deg, rgba(30,58,95,0.9), rgba(20,40,70,0.9));
        color: #ffffff; padding: 16px; border-radius: 14px;
        border-left: 4px solid #4da6ff;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    .explanation-box {
        background: linear-gradient(135deg, rgba(249,168,37,0.1), rgba(249,168,37,0.05));
        border-left: 5px solid #f9a825;
        padding: 15px 20px; border-radius: 14px;
        margin-top: 10px; font-size: 15px;
        border: 1px solid rgba(249,168,37,0.3);
    }
    .advice-box {
        background: linear-gradient(135deg, rgba(46,125,50,0.15), rgba(46,125,50,0.05));
        border-left: 5px solid #2e7d32;
        padding: 15px 20px; border-radius: 14px;
        margin-top: 10px; font-size: 15px;
        border: 1px solid rgba(46,125,50,0.3);
    }
    .advice-box-warning {
        background: linear-gradient(135deg, rgba(198,40,40,0.15), rgba(198,40,40,0.05));
        border-left: 5px solid #c62828;
        padding: 15px 20px; border-radius: 14px;
        margin-top: 10px; font-size: 15px;
        border: 1px solid rgba(198,40,40,0.3);
    }
    .auto-detect-box {
        background: linear-gradient(135deg, rgba(25,118,210,0.2), rgba(25,118,210,0.1));
        border-left: 4px solid #1976d2;
        padding: 12px 16px; border-radius: 10px;
        margin: 8px 0; font-size: 13px; color: #64b5f6;
        border: 1px solid rgba(25,118,210,0.3);
    }

    /* ---- URL checker box ---- */
    .url-check-box {
        background: linear-gradient(135deg, rgba(30,58,95,0.6), rgba(15,76,129,0.4));
        border: 1px solid rgba(77,166,255,0.4);
        border-radius: 14px; padding: 16px;
        margin: 10px 0;
        backdrop-filter: blur(10px);
    }

    /* ---- Dividers ---- */
    hr { border-color: rgba(100,149,237,0.2) !important; }

    /* ---- Scrollbar ---- */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: rgba(0,0,0,0.2); }
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(#667eea, #764ba2);
        border-radius: 10px;
    }

    /* ---- Text colors ---- */
    .reason-item { padding: 6px 0; font-size: 14px; color: #e0e0e0; }
    h1, h2, h3 { color: #e0e0ff !important; }
    p, label, .stMarkdown { color: #c0c8e0 !important; }
    .stCaption { color: #8899bb !important; }
</style>
""", unsafe_allow_html=True)

# ---- Animated Hero Header ----
st.markdown("""
<div class="hero-header">
    <h1>🕵️ Career Shield</h1>
    <p>Scan, Detect, Protect Against Job Scams | PDF Export | Voice Verdict | Company Verifier</p>
    <div style="margin-top:12px;">
        <span style="background:rgba(77,166,255,0.2);border:1px solid #4da6ff;
            border-radius:20px;padding:4px 12px;font-size:12px;color:#4da6ff;margin:3px;">
            🤖 Machine Learning
        </span>
        <span style="background:rgba(168,85,247,0.2);border:1px solid #a855f7;
            border-radius:20px;padding:4px 12px;font-size:12px;color:#a855f7;margin:3px;">
            📄 PDF Report
        </span>
        <span style="background:rgba(255,75,75,0.2);border:1px solid #ff4b4b;
            border-radius:20px;padding:4px 12px;font-size:12px;color:#ff6b6b;margin:3px;">
            🔊 Voice Verdict
        </span>
        <span style="background:rgba(33,195,84,0.2);border:1px solid #21c354;
            border-radius:20px;padding:4px 12px;font-size:12px;color:#21c354;margin:3px;">
            🌐 Company Verifier
        </span>
    </div>
</div>
""", unsafe_allow_html=True)


# ================================================
# ML Transformers
# ================================================
class NumericFeatureExtractor(BaseEstimator, TransformerMixin):
    RED_FLAGS = [
        "work from home", "earn money", "no experience", "guaranteed",
        "unlimited income", "weekly pay", "be your own boss",
        "easy money", "click here", "apply now", "urgent", "make money fast",
        "no degree", "no qualification", "part time earning", "extra income",
        "passive income", "investment required", "pay to work"
    ]
    def fit(self, X, y=None): return self
    def transform(self, X):
        rows = []
        for _, row in X.iterrows():
            text  = str(row.get("text", ""))
            words = text.split()
            rows.append([
                len(text), len(words),
                np.mean([len(w) for w in words]) if words else 0,
                text.count("!"),
                sum(1 for c in text if c.isupper()) / (len(text) + 1),
                sum(p in text.lower() for p in self.RED_FLAGS),
                1 if str(row.get("benefits",        "")).strip() not in ["", "nan"] else 0,
                1 if str(row.get("company_profile", "")).strip() not in ["", "nan"] else 0,
                1 if str(row.get("requirements",    "")).strip() not in ["", "nan"] else 0,
                1 if str(row.get("salary_range",    "")).strip() not in ["", "nan"] else 0,
            ])
        return np.array(rows)
    def get_feature_names(self):
        return ["text_length","word_count","avg_word_length","exclamation_count",
                "caps_ratio","red_flag_count","has_benefits","has_company_profile",
                "has_requirements","has_salary_range"]


class SparseNumericCombiner(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.tfidf   = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        self.num_ext = NumericFeatureExtractor()
        self.scaler  = StandardScaler()
    def fit(self, X, y=None):
        self.tfidf.fit(X["text"])
        self.scaler.fit(self.num_ext.fit_transform(X))
        return self
    def transform(self, X):
        return hstack([
            self.tfidf.transform(X["text"]),
            csr_matrix(self.scaler.transform(self.num_ext.transform(X)))
        ])


# ================================================
# Auto Detect Fields from Text
# ================================================
def auto_detect_fields(text):
    t = text.lower()
    salary_kw  = ["salary","pay","compensation","ctc","lpa","per year","per month",
                  "stipend","wage","inr","usd","rs.","package","remuneration"]
    req_kw     = ["require","qualification","degree","experience","skills","bachelor",
                  "master","graduate","must have","minimum","preferred","proficient"]
    ben_kw     = ["benefit","insurance","health","leave","vacation","bonus","pf",
                  "provident","401k","remote","flexible","allowance","perks","esi"]
    comp_kw    = ["company","organization","founded","we are","our team","about us",
                  "mission","vision","industry","startup","established","headquarter"]
    return (
        any(k in t for k in salary_kw),
        any(k in t for k in req_kw),
        any(k in t for k in ben_kw),
        any(k in t for k in comp_kw)
    )


# ================================================
# Train Pipeline
# ================================================
def train_pipeline():
    CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_job_postings.csv")
    if not os.path.exists(CSV_PATH):
        st.error("Dataset not found! Put fake_job_postings.csv in same folder as app.py")
        st.stop()
    with st.spinner("First run - training model. Please wait 1-2 minutes..."):
        df = pd.read_csv(CSV_PATH)
        df["text"] = (
            df.get("title",       pd.Series([""] * len(df))).fillna("") + " " +
            df.get("description", pd.Series([""] * len(df))).fillna("")
        )
        for col in ["benefits","company_profile","requirements","salary_range"]:
            if col not in df.columns: df[col] = ""
            else: df[col] = df[col].fillna("")
        X = df[["text","benefits","company_profile","requirements","salary_range"]].copy()
        y = df["fraudulent"]
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        pipeline = Pipeline([
            ("features", SparseNumericCombiner()),
            ("model",    RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))
        ])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        ml_stats = {
            "accuracy":      round(accuracy_score(y_test, y_pred)  * 100, 2),
            "precision":     round(precision_score(y_test, y_pred) * 100, 2),
            "recall":        round(recall_score(y_test, y_pred)    * 100, 2),
            "f1":            round(f1_score(y_test, y_pred)        * 100, 2),
            "total_samples": len(df),
            "fake_count":    int(y.sum()),
            "real_count":    int((y == 0).sum()),
            "features_used": 5010,
            "n_estimators":  200,
            "test_size":     len(y_test),
        }
        BASE = os.path.dirname(os.path.abspath(__file__))
        joblib.dump(pipeline, os.path.join(BASE, "fake_job_pipeline.pkl"))
        joblib.dump(ml_stats, os.path.join(BASE, "ml_stats.pkl"))
    st.success("Model trained and saved!")
    st.rerun()


# ================================================
# Load
# ================================================
BASE       = os.path.dirname(os.path.abspath(__file__))
PKL_PATH   = os.path.join(BASE, "fake_job_pipeline.pkl")
STATS_PATH = os.path.join(BASE, "ml_stats.pkl")

if not os.path.exists(PKL_PATH):
    train_pipeline()

@st.cache_resource
def load_pipeline():
    return joblib.load(PKL_PATH)

@st.cache_resource
def load_ml_stats():
    return joblib.load(STATS_PATH) if os.path.exists(STATS_PATH) else None

pipeline = load_pipeline()
ml_stats = load_ml_stats()


# ================================================
# Predict
# ================================================
def build_input_df(text, benefits="", company_profile="", requirements="", salary_range=""):
    return pd.DataFrame([{
        "text": text, "benefits": benefits,
        "company_profile": company_profile,
        "requirements": requirements, "salary_range": salary_range,
    }])

def predict_job(text, benefits="", company_profile="", requirements="", salary_range=""):
    # Auto detect missing fields from text
    has_sal, has_req, has_ben, has_comp = auto_detect_fields(text)
    auto_filled = []
    if not salary_range    and has_sal:
        salary_range    = "detected"
        auto_filled.append("Salary Range")
    if not requirements    and has_req:
        requirements    = "detected"
        auto_filled.append("Requirements")
    if not benefits        and has_ben:
        benefits        = "detected"
        auto_filled.append("Benefits")
    if not company_profile and has_comp:
        company_profile = "detected"
        auto_filled.append("Company Profile")

    df_input   = build_input_df(text, benefits, company_profile, requirements, salary_range)
    label_enc  = pipeline.predict(df_input)[0]
    proba      = pipeline.predict_proba(df_input)[0]
    label      = "Fake" if label_enc == 1 else "Real"
    extractor  = NumericFeatureExtractor()
    num_series = pd.Series(extractor.transform(df_input)[0], index=extractor.get_feature_names())
    return label, proba.max()*100, proba[1]*100, proba[0]*100, num_series, auto_filled


# ================================================
# Explanation
# ================================================
SUSPICIOUS_KEYWORDS = [
    "urgent", "easy money", "work from home", "bonus", "free training",
    "no experience", "guaranteed", "apply now", "weekly pay", "unlimited income",
    "earn money", "be your own boss", "make money fast", "click here",
    "no degree", "extra income", "passive income", "investment required"
]
KEYWORD_EXPLANATIONS = {
    "urgent":             "Scammers create urgency to rush decisions.",
    "easy money":         "Easy money is a classic scam lure.",
    "work from home":     "Heavily overused in scam postings.",
    "bonus":              "Vague bonus promises are manipulation.",
    "free training":      "Used to hook victims before charging fees.",
    "no experience":      "Legitimate jobs rarely pay well with zero experience.",
    "guaranteed":         "No legitimate employer guarantees income.",
    "apply now":          "Pressure to apply prevents proper research.",
    "weekly pay":         "Unusual pay schedules attract desperate seekers.",
    "unlimited income":   "Hallmark of pyramid schemes.",
    "earn money":         "Vague earning promises signal fraud.",
    "be your own boss":   "Common MLM recruitment language.",
    "make money fast":    "Clearest sign of a fraudulent posting.",
    "click here":         "Suspicious links may lead to phishing.",
    "no degree":          "Real professional jobs require qualifications.",
    "extra income":       "Side income promises are common in scams.",
    "passive income":     "Passive income claims are MLM red flags.",
    "investment required":"Legitimate jobs never ask you to invest money.",
}

def generate_explanation(text, label, num_feats):
    text_lower     = text.lower()
    found_keywords = [kw for kw in SUSPICIOUS_KEYWORDS if kw in text_lower]
    reasons, advice = [], []

    if label == "Fake":
        for kw in found_keywords:
            reasons.append("🔴 **'" + kw + "'** — " + KEYWORD_EXPLANATIONS.get(kw, "Common scam phrase."))
        if num_feats["exclamation_count"] > 3:
            reasons.append("🔴 High exclamation usage (" + str(int(num_feats["exclamation_count"])) + "!) — fake excitement tactic.")
        if num_feats["caps_ratio"] > 0.05:
            reasons.append("🔴 High CAPS ratio (" + str(round(num_feats["caps_ratio"]*100,1)) + "%) — overuse is a scam tactic.")
        if num_feats["red_flag_count"] >= 3:
            reasons.append("🔴 " + str(int(num_feats["red_flag_count"])) + " red-flag phrases — strongly indicates fraud.")
        if num_feats["word_count"] < 80:
            reasons.append("🔴 Very short (" + str(int(num_feats["word_count"])) + " words) — vague descriptions are suspicious.")
        if num_feats["has_salary_range"]    == 0: reasons.append("🔴 No salary info — scam postings hide compensation.")
        if num_feats["has_company_profile"] == 0: reasons.append("🔴 No company info — legitimate companies describe themselves.")
        if num_feats["has_requirements"]    == 0: reasons.append("🔴 No requirements — real jobs specify qualifications.")
        if num_feats["has_benefits"]        == 0: reasons.append("🔴 No benefits — low-quality or fake posting signal.")
        if not reasons:
            reasons.append("🔴 Overall language pattern matches fraudulent descriptions in training data.")
        advice = [
            "🚫 **Do NOT share personal info** (ID, bank details) with this employer.",
            "🔎 **Research the company** — search name + scam or review.",
            "💸 **Never pay any fees** — legitimate employers never charge applicants.",
            "📞 **Verify contact details** via the company official website.",
            "🛡️ **Report this posting** to your local consumer protection authority.",
            "👥 **Talk to someone you trust** before taking any action.",
        ]
    else:
        reasons.append("✅ Language and structure match legitimate job descriptions.")
        if not found_keywords: reasons.append("✅ No suspicious phrases detected.")
        if num_feats["word_count"]          >= 80: reasons.append("✅ Good description length (" + str(int(num_feats["word_count"])) + " words).")
        if num_feats["has_salary_range"]    == 1:  reasons.append("✅ Salary info present — transparency is a positive signal.")
        if num_feats["has_company_profile"] == 1:  reasons.append("✅ Company profile present — looks legitimate.")
        if num_feats["has_requirements"]    == 1:  reasons.append("✅ Clear requirements listed.")
        if num_feats["has_benefits"]        == 1:  reasons.append("✅ Benefits mentioned — adds credibility.")
        advice = [
            "✅ **Still verify the company** — check LinkedIn or Glassdoor.",
            "📄 **Read the full contract** before signing.",
            "💬 **Ask about salary and responsibilities** during interview.",
            "🔒 **Only share documents** after confirming legitimacy.",
        ]
    return reasons, advice, found_keywords


# ================================================
# PDF Generation
# ================================================
def clean_for_pdf(text):
    return re.sub(r'[^\x00-\x7F]', '', text).replace("**", "").strip()

def generate_pdf(label, confidence, fake_prob, real_prob, reasons, advice, found, num_feats, job_text, auto_filled):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable, Table, TableStyle
    from reportlab.lib.styles import ParagraphStyle

    buffer = io.BytesIO()
    doc    = SimpleDocTemplate(buffer, pagesize=A4,
                leftMargin=2*cm, rightMargin=2*cm,
                topMargin=2*cm,  bottomMargin=2*cm)

    title_s   = ParagraphStyle("t", fontSize=20, fontName="Helvetica-Bold",
                    textColor=colors.HexColor("#0f4c81"), alignment=1, spaceAfter=4)
    verdict_s = ParagraphStyle("v", fontSize=16, fontName="Helvetica-Bold",
                    textColor=colors.red if label == "Fake" else colors.green,
                    alignment=1, spaceAfter=6)
    normal_s  = ParagraphStyle("n", fontSize=10, fontName="Helvetica",
                    textColor=colors.HexColor("#333333"), spaceAfter=4, leading=15)
    head_s    = ParagraphStyle("h", fontSize=12, fontName="Helvetica-Bold",
                    textColor=colors.HexColor("#0f4c81"), spaceAfter=4, spaceBefore=10)
    small_s   = ParagraphStyle("s", fontSize=9, fontName="Helvetica-Oblique",
                    textColor=colors.grey, alignment=1)
    sub_s     = ParagraphStyle("sub", fontSize=10, fontName="Helvetica",
                    textColor=colors.HexColor("#555555"), alignment=1, spaceAfter=6)

    story = []
    story.append(Paragraph("Career Shield Report", title_s))
    story.append(Paragraph("AI-Powered Job Scam Analysis System", sub_s))
    story.append(Paragraph("Generated: " + datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), small_s))
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor("#0f4c81")))
    story.append(Spacer(1, 10))

    story.append(Paragraph("VERDICT: " + label.upper() + " JOB POSTING", verdict_s))
    story.append(Paragraph(
        "Confidence: " + str(round(confidence,1)) + "% | " +
        "Fake Probability: " + str(round(fake_prob,1)) + "% | " +
        "Real Probability: " + str(round(real_prob,1)) + "%", normal_s))

    if auto_filled:
        story.append(Paragraph("Auto-detected from text: " + ", ".join(auto_filled), small_s))

    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.lightgrey))
    story.append(Spacer(1, 8))

    story.append(Paragraph("Job Description Preview:", head_s))
    preview = clean_for_pdf(job_text[:500].replace("\n", " "))
    if len(job_text) > 500: preview += "..."
    story.append(Paragraph(preview, normal_s))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Feature Analysis:", head_s))
    table_data = [
        ["Feature", "Value", "Status"],
        ["Word Count",       str(int(num_feats["word_count"])),       "OK" if num_feats["word_count"] >= 80 else "LOW"],
        ["Red Flag Phrases", str(int(num_feats["red_flag_count"])),   "OK" if num_feats["red_flag_count"] == 0 else "RISK"],
        ["Exclamation Marks",str(int(num_feats["exclamation_count"])),"OK" if num_feats["exclamation_count"] <= 3 else "HIGH"],
        ["CAPS Ratio",       str(round(num_feats["caps_ratio"]*100,2)) + "%", "OK" if num_feats["caps_ratio"] < 0.05 else "HIGH"],
        ["Salary Info",      "Yes" if num_feats["has_salary_range"]    else "No", "OK" if num_feats["has_salary_range"]    else "MISSING"],
        ["Company Profile",  "Yes" if num_feats["has_company_profile"] else "No", "OK" if num_feats["has_company_profile"] else "MISSING"],
        ["Requirements",     "Yes" if num_feats["has_requirements"]    else "No", "OK" if num_feats["has_requirements"]    else "MISSING"],
        ["Benefits",         "Yes" if num_feats["has_benefits"]        else "No", "OK" if num_feats["has_benefits"]        else "MISSING"],
    ]
    tbl = Table(table_data, colWidths=[6*cm, 4*cm, 4*cm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,0),  colors.HexColor("#0f4c81")),
        ("TEXTCOLOR",     (0,0), (-1,0),  colors.white),
        ("FONTNAME",      (0,0), (-1,0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0,0), (-1,-1), 9),
        ("ALIGN",         (0,0), (-1,-1), "CENTER"),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [colors.HexColor("#f8f9fa"), colors.white]),
        ("GRID",          (0,0), (-1,-1), 0.5, colors.lightgrey),
        ("PADDING",       (0,0), (-1,-1), 6),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 8))

    story.append(Paragraph("Suspicious Keywords Found:", head_s))
    story.append(Paragraph(", ".join(found) if found else "None found - Good sign!", normal_s))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Why This Classification:", head_s))
    for r in reasons:
        story.append(Paragraph("  - " + clean_for_pdf(r), normal_s))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Advice for Applicant:", head_s))
    for a in advice:
        story.append(Paragraph("  - " + clean_for_pdf(a), normal_s))

    story.append(Spacer(1, 12))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#0f4c81")))
    story.append(Spacer(1, 4))
    story.append(Paragraph("Generated by Career Shield - For educational purposes only.", small_s))

    doc.build(story)
    return buffer.getvalue()


def get_pdf_download_link(pdf_bytes, filename):
    b64 = base64.b64encode(pdf_bytes).decode()
    return (
        '<a href="data:application/pdf;base64,' + b64 + '" download="' + filename + '" style="text-decoration:none;">'
        '<button style="background:linear-gradient(135deg,#0f4c81,#1976d2);color:white;'
        'padding:12px 24px;border:none;border-radius:10px;font-size:15px;'
        'cursor:pointer;width:100%;font-weight:bold;">📄 Download PDF Report</button></a>'
    )


# ================================================
# TTS
# ================================================
def tts_component(label, confidence, reasons):
    clean_reasons = " ".join([clean_for_pdf(r) for r in reasons[:2]])
    verdict_text  = (
        "Analysis complete. This job posting appears to be " + label +
        ". Confidence is " + str(round(confidence, 1)) + " percent. " + clean_reasons
    )
    tts_html = (
        '<div style="margin-top:10px;display:flex;gap:10px;">'
        '<button onclick="speakVerdict()" style="background:linear-gradient(135deg,#6c3483,#8e44ad);'
        'color:white;padding:10px 20px;border:none;border-radius:8px;font-size:14px;cursor:pointer;">'
        '🔊 Read Verdict Aloud</button>'
        '<button onclick="window.speechSynthesis.cancel()" style="background:linear-gradient(135deg,#922b21,#c0392b);'
        'color:white;padding:10px 20px;border:none;border-radius:8px;font-size:14px;cursor:pointer;">'
        '⏹ Stop</button></div>'
        '<script>'
        'function speakVerdict() {'
        '  window.speechSynthesis.cancel();'
        '  var msg = new SpeechSynthesisUtterance("' + verdict_text.replace('"', '').replace("'", "") + '");'
        '  msg.rate=0.9; msg.pitch=1; msg.volume=1;'
        '  window.speechSynthesis.speak(msg);'
        '}'
        '</script>'
    )
    st.components.v1.html(tts_html, height=60)


# ================================================
# Gauge Chart
# ================================================
def gauge_chart(fake_prob):
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta", value=fake_prob,
        title={"text": "Fraud Risk Score", "font": {"size": 16}},
        delta={"reference": 50, "increasing": {"color": "#ff4b4b"}, "decreasing": {"color": "#21c354"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar":  {"color": "#ff4b4b" if fake_prob > 50 else "#21c354", "thickness": 0.3},
            "steps": [
                {"range": [0,  35],  "color": "#d5f5e3"},
                {"range": [35, 65],  "color": "#fdebd0"},
                {"range": [65, 100], "color": "#fadbd8"},
            ],
            "threshold": {"line": {"color": "red", "width": 4}, "thickness": 0.75, "value": 65}
        }
    ))
    fig.update_layout(height=260, margin=dict(t=50, b=10, l=20, r=20),
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig


# ================================================
# Session State
# ================================================
if "history"     not in st.session_state: st.session_state.history     = []
if "last_result" not in st.session_state: st.session_state.last_result = None
if "compare"     not in st.session_state: st.session_state.compare     = []


# ================================================
# Sidebar
# ================================================
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/detective.png", width=70)
    st.title("🕵️ Career Shield")
    st.caption("Your Shield Against Job Scams")
    st.markdown("---")



    st.markdown("""
        <div class='tip-box'>
        <b>💡 Smart Tips:</b><br>
        • App auto-detects salary, requirements etc. from your text!<br>
        • Fill optional fields for even better accuracy.<br>
        • 🔊 Click to hear verdict aloud.<br>
        • 📄 Download full PDF report below.
        </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    if st.session_state.history:
        st.subheader("📊 Session Summary")
        df_hist = pd.DataFrame(st.session_state.history)
        counts  = df_hist["Prediction"].value_counts().reset_index()
        counts.columns = ["Prediction", "Count"]
        total = len(df_hist)
        fake_c = len(df_hist[df_hist["Prediction"] == "Fake"])
        real_c = total - fake_c
        sc1, sc2 = st.columns(2)
        sc1.metric("🚨 Fake", fake_c)
        sc2.metric("✅ Real", real_c)
        fig_pie = px.pie(counts, names="Prediction", values="Count", color="Prediction",
            color_discrete_map={"Fake": "#ff4b4b", "Real": "#21c354"}, hole=0.5)
        fig_pie.update_layout(margin=dict(t=10,b=10,l=10,r=10), showlegend=False)
        st.plotly_chart(fig_pie, use_container_width=True)
        if st.checkbox("Show History Table"):
            st.dataframe(df_hist, use_container_width=True)
        csv = df_hist.to_csv(index=False).encode("utf-8")
        st.download_button("📥 Download History CSV", csv, "prediction_history.csv")

    # ---- FAQ Section ----
    st.markdown("---")
    st.subheader("❓ Common Questions")

    faqs = [
        ("🚩 What are red flags in job postings?",
         "Missing salary, no company info, urgent language, guaranteed income, no requirements — these are common scam signs."),
        ("🔍 How to verify a company?",
         "Search company name + 'scam' or 'review' on Google. Check LinkedIn, Glassdoor, and use our Company Website Verifier above."),
        ("💸 Should I pay to get a job?",
         "NEVER! Legitimate employers never charge applicants. Any job asking for fees is 100% a scam."),
        ("📋 Why is salary range important?",
         "Real companies always mention salary. Hiding compensation is a classic scam tactic to lure desperate job seekers."),
        ("🛡️ What to do if job is fake?",
         "Do NOT share personal info. Report to local consumer protection. Warn others on job portals."),
        ("📊 What does confidence % mean?",
         "It shows how sure our model is. 95% confidence = model is 95% certain about its prediction."),
    ]

    for question, answer in faqs:
        with st.expander(question):
            st.markdown(
                '<div style="background:rgba(77,166,255,0.1);border-left:3px solid #4da6ff;'
                'padding:10px;border-radius:8px;color:#c0d8ff;font-size:13px;">'
                + answer + '</div>', unsafe_allow_html=True)


# ================================================
# Main UI
# ================================================
st.markdown("<br>", unsafe_allow_html=True)

col_input, col_result = st.columns([1, 1], gap="large")

with col_input:
    st.subheader("📋 Job Details Input")
    job_text = st.text_area("📝 Job Description (required)", height=200,
        placeholder="Paste the full job description here...\n\nTip: Even if you don't fill optional fields below, the app will auto-detect salary, requirements, benefits from this text!",
        help="Main job posting text. Required for analysis.")

    word_count = len(job_text.split())
    char_count = len(job_text)
    if char_count > 0:
        if word_count < 50:
            st.warning("Very short description — add more text for better accuracy.")
        elif word_count < 100:
            st.info("Short description — consider adding more details.")
        else:
            st.success("Good length description!")

    st.caption("Characters: " + str(char_count) + " | Words: " + str(word_count))

    # Company Verification Section
    st.markdown("---")
    st.markdown("**🔐 Company Verification**")
    st.caption("Verify company using website OR email — both help detect fake companies!")

    verify_tab1, verify_tab2 = st.tabs(["🌐 Website Checker", "📧 Email Checker"])

    # ---- Tab 1: Website Checker ----
    with verify_tab1:
        company_url = st.text_input("🔗 Company Website URL",
            placeholder="e.g. https://www.google.com",
            help="Paste the company website link from the job posting")

        if company_url.strip():
            if st.button("🔎 Check Website", use_container_width=True):
                import urllib.request
                import urllib.error
                url = company_url.strip()
                if not url.startswith("http"):
                    url = "https://" + url
                try:
                    with st.spinner("Checking website..."):
                        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                        response = urllib.request.urlopen(req, timeout=8)
                        status = response.getcode()
                        if status == 200:
                            st.success("Website EXISTS and is LIVE!")
                            st.markdown(
                                '<div style="background:#1a3a2a;border-left:4px solid #21c354;'
                                'padding:12px;border-radius:8px;color:#90ee90;">'
                                '<b>Company website is reachable.</b><br>'
                                '<a href="' + url + '" target="_blank" style="color:#21c354;">'
                                'Open website in new tab</a>'
                                '</div>', unsafe_allow_html=True)
                except urllib.error.HTTPError as e:
                    code = e.code
                    if code in [401, 403]:
                        st.success("Website EXISTS (access restricted but live!)")
                        st.markdown(
                            '<div style="background:#1a3a2a;border-left:4px solid #21c354;'
                            'padding:12px;border-radius:8px;color:#90ee90;">'
                            'Website is reachable — restriction is normal for some companies.<br>'
                            '<a href="' + url + '" target="_blank" style="color:#21c354;">'
                            'Try opening in new tab</a>'
                            '</div>', unsafe_allow_html=True)
                    elif code == 404:
                        st.error("Page NOT FOUND — URL does not exist!")
                        st.markdown(
                            '<div style="background:#2d0a0a;border-left:4px solid #ff4b4b;'
                            'padding:12px;border-radius:8px;color:#ffaaaa;">'
                            'Page not found. Company might be fake or URL is wrong.'
                            '</div>', unsafe_allow_html=True)
                    else:
                        st.warning("Website returned error: " + str(code))
                except urllib.error.URLError:
                    st.error("Website DOES NOT EXIST!")
                    st.markdown(
                        '<div style="background:#2d0a0a;border-left:4px solid #ff4b4b;'
                        'padding:12px;border-radius:8px;color:#ffaaaa;">'
                        '<b>Could not connect.</b> Possible reasons:<br>'
                        '- Company does not exist (possible FAKE)<br>'
                        '- URL is wrong<br>'
                        '- Website is down'
                        '</div>', unsafe_allow_html=True)
                except Exception:
                    st.error("Could not reach website!")

    # ---- Tab 2: Email Checker ----
    with verify_tab2:
        company_email = st.text_input("📧 Company Email Address",
            placeholder="e.g. hr@amazon.com or careers@infosys.com",
            help="Paste the HR/recruiter email from the job posting")

        if company_email.strip():
            if st.button("🔎 Check Email", use_container_width=True):
                email = company_email.strip().lower()

                # Check email format
                import re as re2
                email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
                if not re2.match(email_pattern, email):
                    st.error("Invalid email format!")
                else:
                    domain = email.split("@")[1]

                    # Suspicious free email providers
                    free_domains = [
                        "gmail.com", "yahoo.com", "hotmail.com", "outlook.com",
                        "rediffmail.com", "ymail.com", "aol.com", "icloud.com",
                        "mail.com", "protonmail.com", "tutanota.com", "zoho.com"
                    ]

                    if domain in free_domains:
                        st.error("SUSPICIOUS EMAIL DETECTED!")
                        st.markdown(
                            '<div style="background:#2d0a0a;border-left:4px solid #ff4b4b;'
                            'padding:12px;border-radius:8px;color:#ffaaaa;margin-top:8px;">'
                            '<b>Red Flag: Personal/Free email used!</b><br><br>'
                            'Email: <b>' + email + '</b><br>'
                            'Domain: <b>' + domain + '</b> — FREE email provider<br><br>'
                            'Real companies ALWAYS use their own domain email.<br>'
                            'e.g. hr@amazon.com NOT hr@gmail.com<br><br>'
                            '<b>This is a strong indicator of a FAKE job posting!</b>'
                            '</div>', unsafe_allow_html=True)
                    else:
                        # Company domain email
                        st.success("LEGITIMATE EMAIL DOMAIN!")
                        st.markdown(
                            '<div style="background:#1a3a2a;border-left:4px solid #21c354;'
                            'padding:12px;border-radius:8px;color:#90ee90;margin-top:8px;">'
                            '<b>Company domain email detected!</b><br><br>'
                            'Email: <b>' + email + '</b><br>'
                            'Domain: <b>' + domain + '</b> — Company owned domain<br><br>'
                            'This company uses a professional email — positive sign!<br>'
                            'You can also verify by visiting: '
                            '<a href="https://' + domain + '" target="_blank" style="color:#21c354;">'
                            'https://' + domain + '</a>'
                            '</div>', unsafe_allow_html=True)

                        # Extra tip
                        st.info("Tip: Search '" + domain + "' on Google to further verify this company!")

    # ================================================
    # NEW FEATURE 1: Phone Number Validator
    # ================================================
    st.markdown("---")
    st.markdown("**📞 Phone Number Validator**")
    st.caption("Check if the contact number in job posting is valid!")

    phone_input = st.text_input("📱 Enter Phone Number",
        placeholder="e.g. +91 9876543210 or 9876543210",
        help="Paste recruiter/HR phone number from job posting")

    if phone_input.strip():
        if st.button("🔎 Validate Phone Number", use_container_width=True):
            import re as re3
            phone = re3.sub(r'[\s\-\(\)]', '', phone_input.strip())

            # Indian number patterns
            indian_mobile  = r'^(\+91|91|0)?[6-9]\d{9}$'
            us_number      = r'^(\+1)?[2-9]\d{9}$'
            intl_number    = r'^\+[1-9]\d{7,14}$'

            if re3.match(indian_mobile, phone):
                clean = re3.sub(r'^(\+91|91|0)', '', phone)
                st.success("Valid Indian Mobile Number!")
                st.markdown(
                    '<div style="background:#1a3a2a;border-left:4px solid #21c354;'
                    'padding:12px;border-radius:8px;color:#90ee90;margin-top:8px;">'
                    '<b>Number Format: Valid Indian Mobile</b><br>'
                    'Number: <b>+91 ' + clean + '</b><br>'
                    'Starts with: ' + clean[0] + ' (valid range 6-9)<br>'
                    'Digits: 10 ✅'
                    '</div>', unsafe_allow_html=True)
            elif re3.match(us_number, phone):
                st.success("Valid US Phone Number!")
                st.markdown(
                    '<div style="background:#1a3a2a;border-left:4px solid #21c354;'
                    'padding:12px;border-radius:8px;color:#90ee90;margin-top:8px;">'
                    '<b>Number Format: Valid US Number</b><br>'
                    'Note: Verify if job is actually US-based!'
                    '</div>', unsafe_allow_html=True)
            elif re3.match(intl_number, phone):
                st.success("Valid International Number!")
                st.markdown(
                    '<div style="background:#1a3a2a;border-left:4px solid #21c354;'
                    'padding:12px;border-radius:8px;color:#90ee90;margin-top:8px;">'
                    '<b>Number Format: Valid International</b><br>'
                    'Verify country code matches job location!'
                    '</div>', unsafe_allow_html=True)
            elif len(re3.sub(r'\D', '', phone)) < 7:
                st.error("Too short — Invalid number!")
                st.markdown(
                    '<div style="background:#2d0a0a;border-left:4px solid #ff4b4b;'
                    'padding:12px;border-radius:8px;color:#ffaaaa;margin-top:8px;">'
                    '<b>Number too short — clearly fake!</b><br>'
                    'Valid numbers have at least 10 digits.'
                    '</div>', unsafe_allow_html=True)
            else:
                st.warning("Suspicious or Unrecognized Number Format!")
                st.markdown(
                    '<div style="background:#2d2000;border-left:4px solid #f9a825;'
                    'padding:12px;border-radius:8px;color:#ffe082;margin-top:8px;">'
                    '<b>Number format not recognized.</b><br>'
                    'Could be fake or from an unusual region.<br>'
                    'Try searching this number on Truecaller!'
                    '</div>', unsafe_allow_html=True)

    # ================================================
    # NEW FEATURE 2: Job Portal Verifier
    # ================================================
    st.markdown("---")
    st.markdown("**🔗 Job Portal Verifier**")
    st.caption("Check if job is from a trusted portal!")

    portal_url = st.text_input("🌐 Job Posting URL",
        placeholder="e.g. https://www.linkedin.com/jobs/view/123",
        help="Paste the URL where you found this job")

    if portal_url.strip():
        if st.button("🔎 Verify Job Portal", use_container_width=True):
            url_lower = portal_url.strip().lower()

            trusted_portals = {
                "linkedin.com":   "LinkedIn — World's #1 professional network",
                "naukri.com":     "Naukri — India's #1 job portal",
                "indeed.com":     "Indeed — Global trusted job portal",
                "glassdoor.com":  "Glassdoor — Verified company reviews",
                "monster.com":    "Monster — Established job portal",
                "shine.com":      "Shine — Trusted Indian job portal",
                "timesjobs.com":  "TimesJobs — Reputed Indian portal",
                "foundit.in":     "Foundit (Monster India) — Trusted portal",
                "internshala.com":"Internshala — Trusted internship portal",
                "workindia.in":   "WorkIndia — Verified job platform",
                "apna.co":        "Apna — Trusted blue collar jobs",
                "hirist.com":     "Hirist — Tech job portal",
                "wellfound.com":  "Wellfound — Startup jobs",
                "angel.co":       "AngelList — Startup jobs",
            }

            found_portal = None
            for domain, name in trusted_portals.items():
                if domain in url_lower:
                    found_portal = (domain, name)
                    break

            if found_portal:
                st.success("Trusted Job Portal Detected!")
                st.markdown(
                    '<div style="background:#1a3a2a;border-left:4px solid #21c354;'
                    'padding:12px;border-radius:8px;color:#90ee90;margin-top:8px;">'
                    '<b>' + found_portal[1] + '</b><br>'
                    'This is a verified and trusted job platform.<br>'
                    'Jobs here go through basic screening — lower scam risk!'
                    '</div>', unsafe_allow_html=True)
            else:
                st.warning("Unknown Job Source — Be Careful!")
                st.markdown(
                    '<div style="background:#2d2000;border-left:4px solid #f9a825;'
                    'padding:12px;border-radius:8px;color:#ffe082;margin-top:8px;">'
                    '<b>This URL is not from a known trusted portal.</b><br>'
                    'Unknown sources have higher scam risk!<br>'
                    'Trusted portals: LinkedIn, Naukri, Indeed, Glassdoor, Shine'
                    '</div>', unsafe_allow_html=True)

    # ================================================
    # NEW FEATURE 3: Domain Age Checker
    # ================================================
    st.markdown("---")
    st.markdown("**🌐 Domain Age Checker**")
    st.caption("Old companies = More trustworthy! New domains = Suspicious!")

    domain_input = st.text_input("🔗 Enter Company Website/Domain",
        placeholder="e.g. amazon.com or https://www.infosys.com",
        help="Enter company domain to check how old it is")

    if domain_input.strip():
        if st.button("🔎 Check Domain Age", use_container_width=True):
            import urllib.request as ureq
            import re as re4
            raw = domain_input.strip().lower()
            raw = re4.sub(r'https?://', '', raw)
            raw = re4.sub(r'www\.', '', raw)
            raw = raw.split('/')[0].strip()

            try:
                with st.spinner("Checking domain age..."):
                    api_url = "https://api.whoisfreaks.com/v1.0/whois?whois=live&domainName=" + raw + "&apiKey=free"
                    # Fallback: use whois.domaintools.com display only
                    # Since free WHOIS APIs are limited, show search link
                    st.info("Checking domain: " + raw)
                    st.markdown(
                        '<div style="background:#1a2a3a;border-left:4px solid #4da6ff;'
                        'padding:12px;border-radius:8px;color:#90c8ff;margin-top:8px;">'
                        '<b>Domain: ' + raw + '</b><br><br>'
                        'Click below to check domain registration date:<br><br>'
                        '<a href="https://www.whois.com/whois/' + raw + '" target="_blank" '
                        'style="background:#764ba2;color:white;padding:6px 14px;'
                        'border-radius:6px;text-decoration:none;">'
                        '🔍 Check on Whois.com</a><br><br>'
                        '<b>What to look for:</b><br>'
                        '✅ Created before 2020 → Established company<br>'
                        '⚠️ Created in last 1-2 years → Verify carefully<br>'
                        '❌ Created in last 6 months → High scam risk!'
                        '</div>', unsafe_allow_html=True)
            except Exception as e:
                st.error("Could not check domain: " + str(e))

    # ================================================
    # NEW FEATURE 4: Job Completeness Score
    # ================================================
    st.markdown("---")
    st.markdown("**📊 Job Completeness Score**")
    st.caption("Real jobs are always complete — check how much info is provided!")

    if job_text.strip():
        text_lower = job_text.lower()

        # Score each component
        scores = {
            "Job Title/Role":      (any(w in text_lower for w in ["engineer","manager","developer","analyst","designer","executive","officer","intern","lead","coordinator"]), 15),
            "Salary/CTC":          (any(w in text_lower for w in ["salary","ctc","lpa","per month","per year","₹","$","compensation","stipend","pay"]), 20),
            "Requirements":        (any(w in text_lower for w in ["required","qualification","degree","experience","skills","must have","minimum"]), 15),
            "Job Responsibilities":(any(w in text_lower for w in ["responsibilities","duties","role","will be","you will","your role","tasks"]), 15),
            "Company Info":        (any(w in text_lower for w in ["company","organization","founded","our team","we are","about us","firm"]), 15),
            "Location":            (any(w in text_lower for w in ["location","office","remote","hybrid","city","work from","onsite","bangalore","mumbai","delhi","hyderabad","pune","chennai"]), 10),
            "Contact Info":        (any(w in text_lower for w in ["email","contact","apply","send resume","reach","hr@","careers@","@gmail","@yahoo","phone","call"]), 10),
        }

        total_score = sum(pts for found, pts in scores.values() if found)
        max_score   = sum(pts for _, pts in scores.values())

        # Color based on score
        if total_score >= 75:
            score_color = "#21c354"
            score_bg    = "#1a3a2a"
            verdict     = "Highly Complete — Looks Legitimate!"
            emoji       = "✅"
        elif total_score >= 50:
            score_color = "#f9a825"
            score_bg    = "#2d2000"
            verdict     = "Partially Complete — Verify Further"
            emoji       = "⚠️"
        else:
            score_color = "#ff4b4b"
            score_bg    = "#2d0a0a"
            verdict     = "Incomplete — High Scam Risk!"
            emoji       = "❌"

        st.markdown(
            '<div style="background:' + score_bg + ';border-left:4px solid ' + score_color + ';'
            'padding:16px;border-radius:12px;color:' + score_color + ';margin-top:8px;">'
            '<b style="font-size:20px;">' + emoji + ' Completeness Score: ' + str(total_score) + '/' + str(max_score) + '</b><br>'
            '<b>' + verdict + '</b>'
            '</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Show each component
        for component, (found, pts) in scores.items():
            icon   = "✅" if found else "❌"
            color  = "#90ee90" if found else "#ff9999"
            points = "+" + str(pts) if found else "0"
            st.markdown(
                '<div style="background:rgba(255,255,255,0.03);border-radius:8px;'
                'padding:8px 12px;margin:4px 0;color:' + color + ';">'
                '' + icon + ' <b>' + component + '</b> — ' + points + ' pts'
                '</div>', unsafe_allow_html=True)
    else:
        st.info("Paste job description above to see completeness score!")

    st.markdown("---")
    with st.expander("➕ Optional Fields — auto-detected if left empty!", expanded=False):
        st.info("These fields are auto-detected from your job description text! Fill them only if you want to override.")
        salary_range    = st.text_input("💰 Salary Range",   placeholder="e.g. $50,000 - $70,000 per year")
        company_profile = st.text_area("🏢 Company Profile", height=70, placeholder="e.g. We are a leading tech company...")
        requirements    = st.text_area("📋 Requirements",    height=70, placeholder="e.g. Bachelor degree, 3 years experience...")
        benefits        = st.text_area("🎁 Benefits",        height=70, placeholder="e.g. Health insurance, remote work...")

    analyze_btn = st.button("🔍 Analyze Job Posting", use_container_width=True, type="primary")

with col_result:
    st.subheader("📊 Analysis Results")
    if analyze_btn:
        if not job_text.strip():
            st.warning("Please paste a job description before analyzing.")
        else:
            with st.spinner("🤖 AI analyzing job posting..."):
                try:
                    label, confidence, fake_prob, real_prob, num_feats_display, auto_filled = predict_job(
                        text=job_text, benefits=benefits,
                        company_profile=company_profile,
                        requirements=requirements, salary_range=salary_range)
                    reasons, advice, found = generate_explanation(job_text, label, num_feats_display)
                    st.session_state.last_result = {
                        "label": label, "confidence": confidence,
                        "fake_prob": fake_prob, "real_prob": real_prob,
                        "num_feats": num_feats_display, "reasons": reasons,
                        "advice": advice, "found": found,
                        "job_text": job_text, "auto_filled": auto_filled
                    }
                except Exception as e:
                    st.error("Error: " + str(e))
                    st.stop()

            # Auto detect notification
            if auto_filled:
                st.markdown(
                    '<div class="auto-detect-box">🤖 <b>Auto-detected from text:</b> ' +
                    ", ".join(auto_filled) + ' — no need to fill optional fields!</div>',
                    unsafe_allow_html=True)

            # Badge
            badge_class = "badge-fake" if label == "Fake" else "badge-real"
            icon        = "🚨 FAKE" if label == "Fake" else "✅ REAL"
            st.markdown('<div class="' + badge_class + '">' + icon + ' JOB POSTING</div>',
                unsafe_allow_html=True)

            # Gauge
            st.plotly_chart(gauge_chart(fake_prob), use_container_width=True)

            # Probabilities
            cp1, cp2 = st.columns(2)
            cp1.metric("🔴 Fake Probability", str(round(fake_prob,1)) + "%",
                delta=str(round(fake_prob-50,1)) + "% from neutral",
                delta_color="inverse")
            cp2.metric("🟢 Real Probability", str(round(real_prob,1)) + "%",
                delta=str(round(real_prob-50,1)) + "% from neutral")
            st.progress(int(confidence))
            st.caption("Model Confidence: " + str(round(confidence,1)) + "%")

            # TTS
            tts_component(label, confidence, reasons)

            # Keywords
            st.markdown("---")
            st.markdown("**🔍 Suspicious Keywords Detected:**")
            if found:
                st.markdown(" ".join('<span class="keyword-badge">⚠ ' + w + '</span>' for w in found),
                    unsafe_allow_html=True)
            else:
                st.markdown('<span class="safe-badge">✅ No suspicious keywords found</span>',
                    unsafe_allow_html=True)

            # Metrics
            st.markdown("---")
            cm1, cm2, cm3 = st.columns(3)
            cm1.metric("🚩 Red Flags",    str(int(num_feats_display["red_flag_count"])))
            cm2.metric("❗ Exclamations", str(int(num_feats_display["exclamation_count"])))
            cm3.metric("🔠 CAPS Ratio",   str(round(num_feats_display["caps_ratio"]*100,2)) + "%")
            cm4, cm5, cm6, cm7 = st.columns(4)
            cm4.metric("💰 Salary",   "✅" if num_feats_display["has_salary_range"]    else "❌")
            cm5.metric("🏢 Profile",  "✅" if num_feats_display["has_company_profile"] else "❌")
            cm6.metric("📋 Reqs",     "✅" if num_feats_display["has_requirements"]    else "❌")
            cm7.metric("🎁 Benefits", "✅" if num_feats_display["has_benefits"]        else "❌")

            st.session_state.history.append({
                "Job Preview": job_text[:40] + "...",
                "Prediction":  label,
                "Confidence":  str(round(confidence,2)) + "%",
                "Fake Prob":   str(round(fake_prob,1))  + "%",
                "Red Flags":   int(num_feats_display["red_flag_count"]),
                "Has Salary":  "Yes" if num_feats_display["has_salary_range"] else "No",
                "Auto Fields": ", ".join(auto_filled) if auto_filled else "None",
            })
            st.caption("Saved to history. Check sidebar.")
    else:
        st.info("👈 Paste job description and click Analyze.")
        st.markdown("""
        **What this app detects:**
        - 🔴 Suspicious keywords and scam phrases
        - 📊 Text patterns used in fake job postings
        - 🏢 Missing company information
        - 💰 Hidden salary and vague compensation
        - 📋 Unrealistic job requirements
        """)


# ================================================
# Full Width — Explanation + PDF
# ================================================
if st.session_state.last_result:
    r = st.session_state.last_result
    st.markdown("---")

    # Why section
    verdict = "Fake? 🚨" if r["label"] == "Fake" else "Real? ✅"
    st.subheader("🧠 Why Was This Classified as " + verdict)
    if r.get("auto_filled"):
        st.info("🤖 Auto-detected from text: " + ", ".join(r["auto_filled"]))
    st.markdown('<div class="explanation-box">', unsafe_allow_html=True)
    for reason in r["reasons"]:
        st.markdown('<div class="reason-item">' + reason + '</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Advice
    st.markdown("<br>", unsafe_allow_html=True)
    advice_class = "advice-box-warning" if r["label"] == "Fake" else "advice-box"
    advice_title = "⚠️ Stay Safe — Action Steps!" if r["label"] == "Fake" else "✅ Proceed Carefully"
    st.subheader(advice_title)
    st.markdown('<div class="' + advice_class + '">', unsafe_allow_html=True)
    for tip in r["advice"]:
        st.markdown('<div class="reason-item">' + tip + '</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Risk chart
    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("📉 Risk Signal Breakdown")
    risk_data = pd.DataFrame({
        "Signal": ["Red Flag Phrases","Exclamation Marks","CAPS Ratio","Suspicious Keywords",
                   "Missing Salary","Missing Company","Missing Requirements","Missing Benefits"],
        "Score":  [
            min(int(r["num_feats"]["red_flag_count"])    * 20, 100),
            min(int(r["num_feats"]["exclamation_count"]) * 15, 100),
            min(int(r["num_feats"]["caps_ratio"] * 500),       100),
            min(len(r["found"]) * 15,                          100),
            100 if r["num_feats"]["has_salary_range"]    == 0 else 0,
            100 if r["num_feats"]["has_company_profile"] == 0 else 0,
            100 if r["num_feats"]["has_requirements"]    == 0 else 0,
            100 if r["num_feats"]["has_benefits"]        == 0 else 0,
        ]
    })
    risk_data["Category"] = risk_data["Score"].apply(
        lambda x: "High Risk" if x >= 70 else ("Medium Risk" if x >= 35 else "Low Risk"))
    fig_bar = px.bar(risk_data, x="Score", y="Signal", orientation="h",
        color="Score", color_continuous_scale=["#21c354","#f9a825","#ff4b4b"],
        range_x=[0,100], text="Score")
    fig_bar.update_layout(coloraxis_showscale=False,
        margin=dict(t=10,b=10,l=10,r=10), xaxis_title="Risk Score (0-100)", yaxis_title="")
    fig_bar.update_traces(texttemplate="%{text}%", textposition="outside")
    st.plotly_chart(fig_bar, use_container_width=True)

    # Probability Breakdown only
    st.markdown("---")
    st.subheader("📊 Prediction Probability Breakdown")
    prob_df = pd.DataFrame({
        "Class": ["Real Job", "Fake Job"],
        "Probability": [r["real_prob"], r["fake_prob"]]
    })
    fig_prob = px.bar(prob_df, x="Class", y="Probability", color="Class",
        color_discrete_map={"Fake Job": "#ff4b4b", "Real Job": "#21c354"},
        range_y=[0,100], text="Probability")
    fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_prob.update_layout(showlegend=False,
        margin=dict(t=10,b=10,l=10,r=10), yaxis_title="Probability (%)")
    st.plotly_chart(fig_prob, use_container_width=True)

    # PDF Export
    st.markdown("---")
    st.subheader("📄 Export Full Report")
    st.caption("Download a professional PDF report with complete analysis.")
    try:
        pdf_bytes = generate_pdf(
            label=r["label"], confidence=r["confidence"],
            fake_prob=r["fake_prob"], real_prob=r["real_prob"],
            reasons=r["reasons"], advice=r["advice"],
            found=r["found"], num_feats=r["num_feats"],
            job_text=r["job_text"],
            auto_filled=r.get("auto_filled", []))
        fname = "job_report_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".pdf"
        st.markdown(get_pdf_download_link(pdf_bytes, fname), unsafe_allow_html=True)
    except Exception as e:
        st.error("PDF Error: " + str(e))
        st.info("Run: pip install reportlab")