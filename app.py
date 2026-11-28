# -*- coding: utf-8 -*-
"""
Smart E-Commerce · Purchase Intent & Conversion Predictor
Streamlit deployment app for the leakage-safe purchase-intent model.

Run:   streamlit run app.py
Needs: best_online_shoppers_model.joblib in the same folder (saved by the notebook).
"""
import __main__
import inspect
import random
import re
import time
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

# ══════════════════════════════════════════════════════════════════════════════
# 0. PAGE + PALETTE (taken from the team's proposal PDF)
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(page_title="Smart E-Commerce · Purchase Intent", page_icon="🛍️",
                   layout="wide", initial_sidebar_state="expanded")

PAL = dict(forest="#1f2d22", forest2="#465348", sage="#8fa592", sage_soft="#dfe8dc",
           cream="#f4efe1", cream2="#eae3d2", sand="#cfc6b0", copper="#c8985a",
           apricot="#f0d3aa", terra="#b8654a", blush="#f0cdbd", olive="#6b6354")

MODEL_FILE = Path(__file__).parent / "best_online_shoppers_model.joblib"

NUMERIC = ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
           "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates",
           "PageValues", "SpecialDay"]
CATEGORICAL = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType",
               "VisitorType", "Weekend"]
REQUIRED = NUMERIC + CATEGORICAL
MONTHS = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITORS = ["Returning_Visitor", "New_Visitor", "Other"]


# ══════════════════════════════════════════════════════════════════════════════
# 1. MODEL LOADING
#    The notebook pipeline contains the function `add_features`. It must exist
#    under the same name before joblib can un-pickle the model.
# ══════════════════════════════════════════════════════════════════════════════
def add_features(d):
    """Row-wise feature engineering (identical to the notebook)."""
    d = d.copy()
    pages = d["Administrative"] + d["Informational"] + d["ProductRelated"]
    duration = d["Administrative_Duration"] + d["Informational_Duration"] + d["ProductRelated_Duration"]
    d["TotalPages"] = pages
    d["TotalDuration"] = duration
    d["AvgTimePerPage"] = duration / pages.replace(0, np.nan)
    d["ProductShare"] = d["ProductRelated"] / pages.replace(0, np.nan)
    d["ExitMinusBounce"] = d["ExitRates"] - d["BounceRates"]
    d["HasPageValue"] = (d["PageValues"] > 0).astype(int).astype(str)
    return d


__main__.add_features = add_features      # makes the pickled reference resolvable


@st.cache_resource(show_spinner="Waking up the model…")
def load_artifact():
    return joblib.load(MODEL_FILE)


if not MODEL_FILE.exists():
    st.error(f"Model file not found: **{MODEL_FILE.name}**. Put it in the same folder as `app.py` "
             "(the notebook saves it as `best_online_shoppers_model.joblib`).")
    st.stop()

ART = load_artifact()
PIPE, MODEL_NAME = ART["pipeline"], ART.get("model_name", "Model")
HAS_PROBA = hasattr(PIPE, "predict_proba")


def _squash(x):
    return 1.0 / (1.0 + np.exp(-x))


def score_df(df: pd.DataFrame) -> np.ndarray:
    """Intent score in [0, 1] for each row (raw, un-engineered columns in)."""
    if HAS_PROBA:
        return PIPE.predict_proba(df)[:, 1]
    return _squash(PIPE.decision_function(df))


MODEL_THR = float(ART["threshold"]) if HAS_PROBA else float(_squash(ART["threshold"]))
WARM_FRACTION = 0.60          # "warm" band starts at 60 % of the action line


# ══════════════════════════════════════════════════════════════════════════════
# 2. STATIC RESULTS FROM THE NOTEBOOK (held-out test set, 2,441 sessions)
# ══════════════════════════════════════════════════════════════════════════════
BENCH = pd.DataFrame([
    # Model,                  PR-AUC, ROC-AUC, Accuracy, Precision, Recall, F1,  CV PR-AUC, Train PR-AUC
    ["Random Forest",          0.7513, 0.9359, 0.8894, 0.6202, 0.7565, 0.6816, 0.741, 0.788],
    ["Support Vector Machine", 0.6976, 0.9234, 0.8779, 0.5805, 0.7932, 0.6704, 0.682, 0.692],
    ["Logistic Regression",    0.6882, 0.9290, 0.8828, 0.5984, 0.7644, 0.6713, 0.672, 0.672],
    ["Decision Tree",          0.6844, 0.9273, 0.8951, 0.6493, 0.7173, 0.6816, 0.666, 0.702],
    ["K-Nearest Neighbors",    0.6828, 0.9158, 0.8804, 0.5962, 0.7304, 0.6565, 0.704, 0.713],
], columns=["Model", "PR-AUC", "ROC-AUC", "Accuracy", "Precision", "Recall", "F1-score",
            "CV PR-AUC", "Train PR-AUC"])
MY_BENCH = BENCH[BENCH.Model == MODEL_NAME]
MY_BENCH = MY_BENCH.iloc[0] if len(MY_BENCH) else BENCH.iloc[0]

# a typical (median-like) session – used for the "signal impact" explanation
BASELINE = dict(Administrative=1, Administrative_Duration=8, Informational=0, Informational_Duration=0,
                ProductRelated=18, ProductRelated_Duration=600, BounceRates=0.003, ExitRates=0.025,
                PageValues=0.0, SpecialDay=0.0, Month="May", OperatingSystems="2", Browser="2",
                Region="1", TrafficType="2", VisitorType="Returning_Visitor", Weekend="False")

SIGNAL_GROUPS = {
    "Page value": ["PageValues"],
    "Product browsing": ["ProductRelated", "ProductRelated_Duration"],
    "Account & info pages": ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration"],
    "Bounce & exit rates": ["BounceRates", "ExitRates"],
    "Season": ["Month", "SpecialDay"],
    "Visitor type": ["VisitorType"],
    "Device · region · source": ["OperatingSystems", "Browser", "Region", "TrafficType"],
    "Weekend": ["Weekend"],
}

TIERS = {
    "high": dict(emoji="🔥", label="High intent", title="Reach out now",
                 action="Open a live-chat prompt or show a small, time-boxed incentive while the visitor is still on the site.",
                 intensity="Strong, but still polite and personal",
                 ring=("#e8c08a", "#c9765a"), soft="#fbe6d6", ink="#9a4a33"),
    "warm": dict(emoji="🌤️", label="Warming up", title="Give a gentle nudge",
                 action="Show social proof, free-shipping progress or related products. Hold back the discount to protect margin.",
                 intensity="Light — helpful, never pushy",
                 ring=("#f2dba9", "#d6a860"), soft="#fbf0d6", ink="#8a6a2a"),
    "cool": dict(emoji="🫧", label="Just browsing", title="Let them browse",
                 action="No intervention. Keep the page clean and avoid pop-ups for casual visitors.",
                 intensity="None — protect the experience",
                 ring=("#b9ccbb", "#7f9a84"), soft="#e5eee3", ink="#4a6450"),
}


def tier_of(score: float, cut: float) -> str:
    if score >= cut:
        return "high"
    if score >= WARM_FRACTION * cut:
        return "warm"
    return "cool"


# ══════════════════════════════════════════════════════════════════════════════
# 3. STYLE
# ══════════════════════════════════════════════════════════════════════════════
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Nunito:wght@400;600;700;800&display=swap');
:root{
  --forest:#1f2d22; --forest2:#465348; --sage:#8fa592; --sage-soft:#dfe8dc;
  --cream:#f4efe1; --cream2:#eae3d2; --sand:#cfc6b0; --copper:#c8985a; --apricot:#f0d3aa;
  --terra:#b8654a; --blush:#f0cdbd; --olive:#6b6354;
}
html, body, [class*="css"], .stApp { font-family:'Nunito',sans-serif; color:var(--forest); }
.stApp{
  background:
    radial-gradient(900px 500px at 8% -5%, rgba(240,211,170,.55), transparent 60%),
    radial-gradient(800px 500px at 100% 0%, rgba(223,232,220,.9), transparent 55%),
    radial-gradient(700px 600px at 90% 100%, rgba(240,205,189,.45), transparent 60%),
    linear-gradient(160deg,#f8f3e7 0%,#f2ecdc 55%,#edf1e6 100%);
}
header[data-testid="stHeader"]{ background:transparent; }
.block-container{ padding-top:1.4rem; max-width:1280px; }
h1,h2,h3,h4{ font-family:'Fraunces',serif !important; color:var(--forest); letter-spacing:-.01em; }

/* ---------- hero ---------- */
.hero{
  position:relative; overflow:hidden; border-radius:30px; padding:34px 38px 30px; color:#fbf6ea;
  background:
    radial-gradient(420px 260px at 92% 15%, rgba(240,211,170,.55), transparent 65%),
    radial-gradient(380px 240px at 70% 120%, rgba(184,101,74,.45), transparent 65%),
    linear-gradient(120deg,#1f2d22 0%,#33483a 55%,#5b705f 100%);
  box-shadow:0 22px 50px rgba(31,45,34,.22); margin-bottom:18px;
}
.hero:after{ content:""; position:absolute; right:-60px; top:-60px; width:240px; height:240px; border-radius:50%;
  background:radial-gradient(circle at 30% 30%, rgba(255,255,255,.28), rgba(255,255,255,0) 65%); }
.hero .eyebrow{ letter-spacing:.2em; font-size:.72rem; text-transform:uppercase; color:var(--apricot); font-weight:800; }
.hero h1{ color:#fffaf0 !important; font-size:2.5rem; line-height:1.12; margin:.35rem 0 .5rem; font-weight:600; }
.hero p{ max-width:680px; color:#e6e1cf; font-size:1.02rem; margin:0 0 14px; }
.chip{ display:inline-block; padding:5px 13px; margin:0 7px 7px 0; border-radius:999px; font-size:.78rem; font-weight:800;
  background:rgba(255,250,240,.14); border:1px solid rgba(255,250,240,.28); color:#fff6e4; backdrop-filter:blur(4px); }
.hero-bar{ width:54px; height:5px; border-radius:6px; background:linear-gradient(90deg,#c8985a,#f0d3aa); margin-bottom:14px; }

/* ---------- cards ---------- */
.card{ background:rgba(255,252,245,.82); border:1px solid #e6dcc4; border-radius:24px; padding:20px 22px;
  box-shadow:0 12px 32px rgba(31,45,34,.07); backdrop-filter:blur(6px); }
.card h4{ margin:0 0 6px; font-size:1.15rem; }
.muted{ color:#6b6354; font-size:.9rem; }
div[data-testid="stVerticalBlockBorderWrapper"]{ border-radius:22px !important; border-color:#e6dcc4 !important;
  background:rgba(255,252,245,.72); box-shadow:0 10px 26px rgba(31,45,34,.06); }

.kpi{ border-radius:22px; padding:16px 18px; border:1px solid rgba(255,255,255,.6);
  box-shadow:0 10px 24px rgba(31,45,34,.07); position:relative; overflow:hidden; }
.kpi .k-lab{ font-size:.74rem; font-weight:800; letter-spacing:.08em; text-transform:uppercase; color:#6b6354; }
.kpi{ min-height:112px; }
.kpi.k1 .k-val{ font-size:1.5rem; padding-top:5px; }
.kpi .k-val{ font-family:'Fraunces',serif; font-size:1.9rem; font-weight:600; line-height:1.15; margin-top:2px; }
.kpi .k-sub{ font-size:.78rem; color:#6b6354; }
.kpi.k1{ background:linear-gradient(135deg,#fbefd9,#f3dcb8); } .kpi.k2{ background:linear-gradient(135deg,#e6efe2,#cfe0d0); }
.kpi.k3{ background:linear-gradient(135deg,#fbe6d6,#f1cdb9); } .kpi.k4{ background:linear-gradient(135deg,#efe9d6,#e2d8bd); }

/* ---------- buttons: soft, pill-shaped, a little bouncy ---------- */
div.stButton > button, div.stDownloadButton > button, [data-testid^="stBaseButton"]{
  border-radius:999px !important; border:1.5px solid #d8cfb8 !important; padding:.55rem 1.25rem !important;
  font-family:'Nunito',sans-serif !important; font-weight:800 !important; color:#3a4a3d !important;
  background:linear-gradient(135deg,#fffaf0,#f1e9d6) !important;
  box-shadow:0 6px 14px rgba(31,45,34,.08), inset 0 1px 0 rgba(255,255,255,.9) !important;
  transition:transform .18s cubic-bezier(.34,1.56,.64,1), box-shadow .18s ease, filter .18s ease !important;
}
div.stButton > button:hover, div.stDownloadButton > button:hover, [data-testid^="stBaseButton"]:hover{
  transform:translateY(-3px) scale(1.03) rotate(-.6deg); box-shadow:0 14px 24px rgba(31,45,34,.14) !important; filter:saturate(1.08);
}
div.stButton > button:active{ transform:translateY(0) scale(.97); }
div.stButton > button[kind="primary"], div.stButton > button[data-testid="stBaseButton-primary"], button[kind="primary"], [data-testid="stBaseButton-primary"]{
  background:linear-gradient(135deg,#f3d6a4 0%,#ecb98f 55%,#e6a58b 100%) !important; color:#3a2417 !important;
  border:1.5px solid rgba(255,255,255,.7) !important; font-size:1rem !important;
  box-shadow:0 10px 22px rgba(184,101,74,.28), inset 0 1px 0 rgba(255,255,255,.7) !important;
}
div.stDownloadButton > button, [data-testid="stBaseButton-secondary"].dl{
  background:linear-gradient(135deg,#e9f1e5,#cadccb) !important; border-color:#b7ccb9 !important; color:#2f4634 !important;
}
/* every persona chip gets its own pastel */
.st-key-p_window .stButton button{ background:linear-gradient(135deg,#e6f0f2,#cfe2e0) !important; border-color:#b9d3d2 !important; }
.st-key-p_serious .stButton button{ background:linear-gradient(135deg,#fde9d6,#f6cfae) !important; border-color:#ecc3a0 !important; }
.st-key-p_fan .stButton button{ background:linear-gradient(135deg,#fbe3e3,#f2c7cb) !important; border-color:#ebb9bf !important; }
.st-key-p_gift .stButton button{ background:linear-gradient(135deg,#efe6f6,#dccdee) !important; border-color:#cdbce3 !important; }
.st-key-p_compare .stButton button{ background:linear-gradient(135deg,#fbf1cf,#f1deA0) !important; border-color:#e6d28c !important; }
.st-key-p_bounce .stButton button{ background:linear-gradient(135deg,#e8eadf,#d3d8c3) !important; border-color:#c3c9ae !important; }
.st-key-b_random .stButton button{ background:linear-gradient(135deg,#dff0e6,#bfe0d0) !important; border-color:#a9d2bf !important; }
.st-key-b_reset .stButton button{ background:linear-gradient(135deg,#f6ece4,#e9d6c6) !important; border-color:#dcc4b0 !important; }

/* ---------- tabs ---------- */
[role="tablist"], div[data-baseweb="tab-list"]{ gap:3px !important; background:rgba(255,252,245,.7) !important; padding:7px !important;
  border-radius:999px !important; border:1px solid #e6dcc4 !important; box-shadow:0 8px 20px rgba(31,45,34,.06); width:fit-content; max-width:100%; flex-wrap:wrap; }
div[data-testid="stTabs"] > div[data-orientation="horizontal"]{ border-bottom:none !important; box-shadow:none !important; }
[role="tab"], button[data-baseweb="tab"]{ border-radius:999px !important; padding:7px 13px !important; font-size:.88rem !important; background:transparent !important;
  font-weight:800 !important; color:#5b5a4a !important; height:auto !important; border:none !important; transition:all .2s ease; }
[role="tab"]:hover{ background:rgba(200,152,90,.16) !important; }
[role="tab"][aria-selected="true"], button[data-baseweb="tab"][aria-selected="true"]{
  background:linear-gradient(135deg,#1f2d22,#3d5443) !important; color:#fff6e4 !important; box-shadow:0 6px 14px rgba(31,45,34,.25); }
[role="tab"] p, button[data-baseweb="tab"] p{ color:inherit !important; font-weight:800 !important; }
[role="tab"]::after, [role="tab"]::before, [role="tablist"]::after, [role="tablist"]::before{ display:none !important; }
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"], .react-aria-SelectionIndicator{ display:none !important; }
/* button labels: wrap instead of truncating */
.stMarkdownEllipsis, [data-testid^="stBaseButton"] p{ white-space:normal !important; text-overflow:clip !important; overflow:visible !important; line-height:1.2 !important; }
[data-testid^="stBaseButton"]{ font-size:.88rem !important; min-height:3.1rem; }
[role="tab"], [role="tab"] *{ border-bottom:none !important; box-shadow:none !important; text-decoration:none !important; }
[role="tab"][aria-selected="true"]{ box-shadow:0 6px 14px rgba(31,45,34,.25) !important; }
/* tidy the toolbar */
[data-testid="stAppDeployButton"], .stDeployButton{ display:none !important; }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"]{ background:linear-gradient(180deg,#e8efe3 0%,#f3ecdc 55%,#f6e7d9 100%); border-right:1px solid #e1d8c0; }
.side-card{ background:rgba(255,252,245,.8); border:1px solid #e6dcc4; border-radius:20px; padding:14px 16px; margin-bottom:12px; }
.side-card b{ font-family:'Fraunces',serif; font-size:1.05rem; }

/* ---------- result ---------- */
.result{ border-radius:28px; padding:22px 22px 20px; border:1px solid rgba(255,255,255,.7); box-shadow:0 18px 40px rgba(31,45,34,.12);
  animation:pop .5s cubic-bezier(.34,1.56,.64,1); }
@keyframes pop{ from{ transform:scale(.94); opacity:0 } to{ transform:scale(1); opacity:1 } }
.ring{ width:190px; height:190px; border-radius:50%; margin:4px auto 10px; display:grid; place-items:center;
  box-shadow:0 12px 26px rgba(31,45,34,.14); }
.ring-in{ width:146px; height:146px; border-radius:50%; background:#fffaf0; display:grid; place-items:center;
  box-shadow:inset 0 4px 12px rgba(31,45,34,.08); text-align:center; }
.ring-num{ font-family:'Fraunces',serif; font-size:2.9rem; font-weight:600; line-height:1; margin-top:14px; }
.ring-lab{ font-size:.72rem; font-weight:800; letter-spacing:.1em; text-transform:uppercase; color:#6b6354; margin-top:6px; }
.badge{ display:inline-block; padding:6px 16px; border-radius:999px; font-weight:800; font-size:.95rem; background:rgba(255,255,255,.75); }
.act-title{ font-family:'Fraunces',serif; font-size:1.35rem; font-weight:600; margin:10px 0 4px; }
.meter{ position:relative; height:12px; border-radius:99px; margin:20px 4px 6px;
  background:linear-gradient(90deg,#b9ccbb var(--w1), #f2dba9 var(--w1) var(--w2), #e8b08a var(--w2)); }
.pin{ position:absolute; top:-7px; width:24px; height:24px; margin-left:-12px; border-radius:50%; background:#fffaf0;
  border:4px solid var(--forest); box-shadow:0 4px 10px rgba(0,0,0,.25); }
.meter-labels{ display:flex; justify-content:space-between; font-size:.72rem; color:#6b6354; font-weight:700; }

/* ---------- protocol steps / policy ---------- */
.steps{ display:flex; flex-wrap:wrap; gap:10px; margin:8px 0 4px; }
.step{ flex:1 1 150px; border-radius:20px; padding:14px 14px; border:1px solid rgba(255,255,255,.7); box-shadow:0 8px 18px rgba(31,45,34,.07); }
.step .n{ font-family:'Fraunces',serif; font-size:1.5rem; color:var(--copper); }
.step b{ display:block; font-size:.95rem; }
.step span{ font-size:.8rem; color:#5b5a4a; }
.policy{ border-radius:22px; padding:16px 18px; min-height:330px; border:1px solid rgba(255,255,255,.7); box-shadow:0 10px 22px rgba(31,45,34,.07); }
.person{ border-radius:26px; padding:20px; text-align:center; border:1px solid rgba(255,255,255,.7); box-shadow:0 12px 26px rgba(31,45,34,.09); min-height:345px; }
.avatar{ width:68px; height:68px; border-radius:50%; margin:0 auto 10px; display:grid; place-items:center; font-size:1.9rem;
  background:rgba(255,255,255,.75); box-shadow:inset 0 3px 8px rgba(31,45,34,.08); }
.footer{ text-align:center; color:#7a7360; font-size:.82rem; margin:26px 0 6px; }
div[data-testid="stMetric"]{ background:rgba(255,252,245,.8); border:1px solid #e6dcc4; border-radius:18px; padding:10px 14px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

CSS2 = """
<style>
@property --p{ syntax:'<number>'; inherits:false; initial-value:0 }
@property --n{ syntax:'<integer>'; inherits:false; initial-value:0 }
@keyframes fillring{ from{ --p:0 } to{ --p:var(--t) } }
@keyframes countup{ from{ --n:0 } to{ --n:var(--t) } }
@keyframes aurora{ 0%{ transform:translate3d(0,0,0) scale(1) } 50%{ transform:translate3d(3%,-2%,0) scale(1.08) } 100%{ transform:translate3d(-3%,3%,0) scale(1.03) } }
@keyframes bob{ 0%,100%{ transform:translateY(0) } 50%{ transform:translateY(-14px) } }
@keyframes shine{ to{ background-position:-220% 0 } }
@keyframes marquee{ to{ transform:translateX(-100%) } }
@keyframes ringin{ from{ stroke-dashoffset:201 } }
@keyframes fall{ 0%{ opacity:1; transform:translateY(-10px) rotate(0deg) } 100%{ opacity:0; transform:translateY(430px) rotate(560deg) } }
@keyframes glow{ 0%,100%{ box-shadow:0 18px 40px rgba(201,118,90,.22) } 50%{ box-shadow:0 22px 60px rgba(201,118,90,.46) } }
@keyframes ping{ 0%{ box-shadow:0 0 0 0 rgba(184,101,74,.45), 0 14px 28px rgba(184,101,74,.3) } 100%{ box-shadow:0 0 0 16px rgba(184,101,74,0), 0 14px 28px rgba(184,101,74,.3) } }
@keyframes rise{ from{ opacity:0; transform:translateY(14px) } to{ opacity:1; transform:none } }

/* living background */
.stApp::before{ content:""; position:fixed; inset:-25%; z-index:0; pointer-events:none; filter:blur(46px); opacity:.9;
  background:
    radial-gradient(38% 34% at 20% 25%, rgba(240,211,170,.75), transparent 70%),
    radial-gradient(34% 30% at 80% 18%, rgba(190,210,190,.8), transparent 70%),
    radial-gradient(40% 36% at 72% 86%, rgba(240,205,189,.7), transparent 70%),
    radial-gradient(30% 28% at 14% 82%, rgba(223,232,220,.85), transparent 70%);
  animation:aurora 26s ease-in-out infinite alternate; }
[data-testid="stMainBlockContainer"], section[data-testid="stSidebar"]{ position:relative; z-index:1; }
[role="tabpanel"]{ animation:rise .55s ease both; }

/* hero */
.hero h1 .shine{ background:linear-gradient(100deg,#fffaf0 20%,#f6d9aa 42%,#fffaf0 62%); background-size:220% 100%;
  -webkit-background-clip:text; background-clip:text; color:transparent; -webkit-text-fill-color:transparent; animation:shine 7s linear infinite; }
.orb{ position:absolute; border-radius:50%; animation:bob 9s ease-in-out infinite; }
.o1{ width:130px; height:130px; right:13%; top:-34px; background:radial-gradient(circle at 30% 30%, rgba(255,236,200,.95), rgba(240,211,170,.12) 66%); }
.o2{ width:74px; height:74px; right:31%; bottom:16px; background:radial-gradient(circle at 30% 30%, rgba(236,168,142,.9), rgba(184,101,74,.08) 70%); animation-delay:-3s; }
.o3{ width:48px; height:48px; right:5%; bottom:46px; background:radial-gradient(circle at 30% 30%, rgba(196,220,196,.95), rgba(143,165,146,.08) 70%); animation-delay:-5s; }
.float-emoji{ position:absolute; font-size:2.3rem; animation:bob 7s ease-in-out infinite; filter:drop-shadow(0 6px 10px rgba(0,0,0,.25)); }
.ticker{ overflow:hidden; border-radius:999px; background:rgba(255,252,245,.72); border:1px solid #e6dcc4; margin:2px 0 14px; padding:8px 0; white-space:nowrap;
  box-shadow:0 8px 20px rgba(31,45,34,.06); }
.ticker .track{ display:inline-block; padding-left:100%; animation:marquee 40s linear infinite; }
.ticker span{ margin:0 26px; font-weight:800; font-size:.84rem; color:#465348; }

/* KPI rings + hover lift */
.kpi{ transition:transform .25s ease, box-shadow .25s ease; }
.card, .policy, .person, .step{ transition:transform .25s ease, box-shadow .25s ease; }
.kpi:hover, .card:hover, .policy:hover, .person:hover, .step:hover{ transform:translateY(-6px); box-shadow:0 22px 40px rgba(31,45,34,.16); }
.kring{ position:absolute; right:14px; top:14px; width:64px; height:64px; transform:rotate(-90deg); }
.kring circle{ fill:none; stroke-width:8; }
.kring .bg{ stroke:rgba(31,45,34,.09); }
.kring .fg{ stroke:#b8654a; stroke-linecap:round; stroke-dasharray:201; stroke-dashoffset:calc(201 * (1 - var(--v))); animation:ringin 1.9s cubic-bezier(.22,1,.36,1); }
.k2 .kring .fg{ stroke:#6f8a73; } .k4 .kring .fg{ stroke:#c8985a; }
.kemoji{ position:absolute; right:14px; bottom:10px; font-size:1.9rem; animation:bob 6s ease-in-out infinite; }

/* animated gauge */
.ring{ --p:0; background:conic-gradient(var(--c1), var(--c2) calc(var(--p) * 1%), #e8decb 0) !important;
  animation:fillring 1.6s cubic-bezier(.22,1,.36,1) .1s forwards; }
.ring-num{ position:relative; --n:0; counter-reset:num var(--n); animation:countup 1.6s cubic-bezier(.22,1,.36,1) .1s forwards; }
.ring-num::after{ content:counter(num); }
.ring-num .sr{ position:absolute; width:1px; height:1px; overflow:hidden; clip:rect(0 0 0 0); }
.result{ position:relative; }
.result.glow{ animation:pop .5s cubic-bezier(.34,1.56,.64,1), glow 2.4s ease-in-out .5s infinite; }
.confetti{ position:absolute; inset:0; overflow:hidden; border-radius:28px; pointer-events:none; }
.confetti i{ position:absolute; top:-14px; width:8px; height:14px; border-radius:2px; opacity:0; animation:fall 2.6s ease-in forwards; }

/* journey stepper */
.stepper{ display:flex; gap:8px; align-items:stretch; margin:10px 0 14px; }
.st-step{ flex:1 1 0; text-align:center; padding:12px 6px; border-radius:20px; background:rgba(255,252,245,.6); border:1.5px dashed #ddd2b6; opacity:.5; transition:all .4s ease; }
.st-step.done{ opacity:1; border-style:solid; border-color:#e5cfa6; background:linear-gradient(145deg,#fbf0dc,#fffaf0); }
.st-step.active{ opacity:1; transform:translateY(-8px) scale(1.05); border:2px solid #c8985a; background:linear-gradient(145deg,#fde8c4,#fffaf0); box-shadow:0 14px 26px rgba(200,152,90,.38); }
.st-step.fire{ border:2px solid #b8654a; animation:ping 1.4s ease-out infinite; }
.st-step .em{ font-size:1.7rem; } .st-step b{ display:block; font-size:.78rem; line-height:1.15; margin-top:3px; } .st-step small{ color:#6b6354; font-size:.68rem; }
.alert{ border-radius:22px; padding:14px 18px; border:1px solid rgba(255,255,255,.8); box-shadow:0 12px 26px rgba(31,45,34,.1); animation:rise .5s ease both; }
.alert b{ font-family:'Fraunces',serif; font-size:1.15rem; }
.bignum{ font-family:'Fraunces',serif; font-size:2rem; font-weight:600; }
</style>
"""
st.markdown(CSS2, unsafe_allow_html=True)


def H(html: str):
    """Render HTML (leading spaces / blank lines stripped so Markdown never treats it as code)."""
    html = "\n".join(l.strip() for l in html.strip().splitlines() if l.strip())
    st.markdown(html, unsafe_allow_html=True)


def _wide(fn):
    """Version-safe 'full width' keyword for Streamlit widgets."""
    return {"width": "stretch"} if "width" in inspect.signature(fn).parameters else {"use_container_width": True}


def show_chart(chart):
    st.altair_chart(chart, **_wide(st.altair_chart))


def show_df(df, **kw):
    st.dataframe(df, hide_index=True, **_wide(st.dataframe), **kw)


def wide_button(label, **kw):
    return st.button(label, **_wide(st.button), **kw)


def chart_cfg(ch):
    return (ch.configure(background="transparent").configure_view(strokeWidth=0)
              .configure_axis(labelColor="#5b5a4a", titleColor="#5b5a4a", gridColor="#e9e0cb", domainColor="#d8cfb8",
                              labelFont="Nunito", titleFont="Nunito")
              .configure_legend(labelFont="Nunito", titleFont="Nunito", labelColor="#5b5a4a", titleColor="#5b5a4a"))


# ══════════════════════════════════════════════════════════════════════════════
# 4. SESSION STATE: widget defaults, personas, helpers
# ══════════════════════════════════════════════════════════════════════════════
DEFAULTS = dict(Administrative=0, Administrative_Duration=0, Informational=0, Informational_Duration=0,
                ProductRelated=4, ProductRelated_Duration=120, BounceRates=0.05, ExitRates=0.10,
                PageValues=0.0, SpecialDay=0.0, Month="May", VisitorType="Returning_Visitor", Weekend=False,
                OperatingSystems=2, Browser=2, Region=1, TrafficType=2)

PERSONAS = {
    "window":  ("🪟 Window shopper",     {}),
    "serious": ("🛒 Serious buyer",      dict(Administrative=3, Administrative_Duration=90, Informational=1,
                                             Informational_Duration=40, ProductRelated=60, ProductRelated_Duration=2400,
                                             BounceRates=0.0, ExitRates=0.015, PageValues=35.0, Month="Nov",
                                             VisitorType="New_Visitor")),
    "fan":     ("💛 Returning fan",      dict(Administrative=2, Administrative_Duration=60, ProductRelated=35,
                                             ProductRelated_Duration=1400, BounceRates=0.005, ExitRates=0.02,
                                             PageValues=12.0, Month="Oct", Weekend=True)),
    "gift":    ("🎁 Gift hunter",        dict(Administrative=1, Administrative_Duration=20, ProductRelated=45,
                                             ProductRelated_Duration=1800, BounceRates=0.01, ExitRates=0.03,
                                             PageValues=18.0, SpecialDay=0.4, Month="Nov", VisitorType="New_Visitor")),
    "compare": ("🔎 Comparison shopper", dict(Administrative=1, Administrative_Duration=30, ProductRelated=40,
                                             ProductRelated_Duration=1500, BounceRates=0.01, ExitRates=0.03,
                                             PageValues=1.0, Month="May")),
    "bounce":  ("👋 Quick bouncer",      dict(ProductRelated=1, ProductRelated_Duration=0, BounceRates=0.2, ExitRates=0.2,
                                             Month="Feb")),
}


def raw_session(values: dict) -> dict:
    """Widget values -> the raw row the model was trained on (categoricals as strings)."""
    row = dict(values)
    for c in ("OperatingSystems", "Browser", "Region", "TrafficType"):
        row[c] = str(int(row[c]))
    row["Weekend"] = "True" if row["Weekend"] else "False"
    return row


def current_inputs() -> dict:
    return {k: st.session_state[f"in_{k}"] for k in DEFAULTS}


for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(f"in_{_k}", _v)
st.session_state.setdefault("snapshot", None)


def apply_values(values: dict, score_now: bool = True):
    for k, v in values.items():
        st.session_state[f"in_{k}"] = v
    st.session_state["snapshot"] = dict(values) if score_now else None


def cb_persona(key):
    apply_values({**DEFAULTS, **PERSONAS[key][1]})


def cb_reset():
    apply_values(DEFAULTS, score_now=False)


def cb_random():
    rnd = random.Random()
    engaged = rnd.random() < 0.5
    vals = dict(
        Administrative=rnd.randint(0, 8), Administrative_Duration=rnd.randrange(0, 400, 10),
        Informational=rnd.randint(0, 4), Informational_Duration=rnd.randrange(0, 200, 10),
        ProductRelated=rnd.randint(25, 120) if engaged else rnd.randint(1, 20),
        ProductRelated_Duration=rnd.randrange(800, 5000, 10) if engaged else rnd.randrange(0, 700, 10),
        BounceRates=round(rnd.uniform(0, 0.02), 3) if engaged else round(rnd.uniform(0.02, 0.2), 3),
        ExitRates=round(rnd.uniform(0.005, 0.04), 3) if engaged else round(rnd.uniform(0.04, 0.2), 3),
        PageValues=round(rnd.uniform(2, 40) * 2) / 2 if engaged else rnd.choice([0.0, 0.0, 0.0, 1.5]),
        SpecialDay=rnd.choice([0.0, 0.0, 0.0, 0.2, 0.4]), Month=rnd.choice(MONTHS),
        VisitorType=rnd.choice(VISITORS), Weekend=rnd.random() < 0.3,
        OperatingSystems=rnd.choice([1, 2, 2, 2, 3, 4]), Browser=rnd.choice([1, 2, 2, 2, 4, 5]),
        Region=rnd.randint(1, 9), TrafficType=rnd.choice([1, 2, 2, 3, 4, 13, 20]),
    )
    apply_values(vals)


def impact_table(row: dict) -> pd.DataFrame:
    """How much does each signal group move the score vs. a typical session? (one-at-a-time swap)"""
    cur = score_df(pd.DataFrame([row]))[0]
    rows = []
    for name, cols in SIGNAL_GROUPS.items():
        alt_row = dict(row)
        for c in cols:
            alt_row[c] = BASELINE[c]
        rows.append({"Signal": name, "Impact": (cur - score_df(pd.DataFrame([alt_row]))[0]) * 100})
    return pd.DataFrame(rows).sort_values("Impact", ascending=False)


# ══════════════════════════════════════════════════════════════════════════════
# 5. SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    H(f"""
    <div class="side-card"><div class="muted" style="letter-spacing:.14em;font-weight:800;font-size:.7rem">ACTIVE MODEL</div>
    <b>{MODEL_NAME}</b><br><span class="muted">Leakage-safe pipeline · undersampling inside training folds</span></div>
    """)
    st.markdown("##### 🎚️ Intervention cut-off")
    CUT = st.slider("Score needed for a strong action", 0.30, 0.95, float(round(MODEL_THR, 3)), 0.005,
                    help="Default = the F1-optimal threshold the notebook chose from out-of-fold predictions on the "
                         "training set. Raise it to contact fewer, surer visitors; lower it to catch more buyers.")
    H(f"""
    <div class="side-card muted">
    <b>🔥 High</b> ≥ {CUT:.2f}<br><b>🌤️ Warm</b> ≥ {WARM_FRACTION*CUT:.2f}<br><b>🫧 Cool</b> below that<br>
    <span style="font-size:.78rem">Model default: {MODEL_THR:.3f}</span></div>
    <div class="side-card muted" style="font-size:.84rem">
    <b>How to use</b><br>1 · Pick a persona or type a session<br>2 · Press <i>Score this session</i><br>
    3 · Explore What-if, Batch & Benchmark tabs</div>
    """)
    st.caption("The score ranks visitors by purchase intent. It is not a calibrated probability (the model was "
               "trained on balanced data), so use it to prioritise, not to promise outcomes.")


# ══════════════════════════════════════════════════════════════════════════════
# 6. HERO + KPIs
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("##### ✨ Effects")
    CONFETTI = st.toggle("Confetti on high intent", value=True, key="fx_confetti")

H("""
<div class="hero">
  <div class="orb o1"></div><div class="orb o2"></div><div class="orb o3"></div>
  <div class="float-emoji" style="right:21%;top:28px;animation-delay:-1s">🛍️</div>
  <div class="float-emoji" style="right:8%;top:124px;animation-delay:-4s;font-size:1.7rem">✨</div>
  <div class="eyebrow">Research proposal · Team of three</div>
  <div class="hero-bar"></div>
  <h1><span class="shine">Smart E-Commerce<br>Purchase Intent &amp; Conversion Predictor</span></h1>
  <p>A leakage-safe framework for prediction, evaluation and timely intervention. Score a live session, watch intent
  build up step by step, and choose a proportionate action.</p>
  <span class="chip">🛡️ Leakage-safe</span><span class="chip">🤖 5 models compared</span>
  <span class="chip">📈 F1 + ROC-AUC + PR-AUC</span><span class="chip">🎬 Live journey replay</span><span class="chip">🎯 Score-to-action</span>
</div>
<div class="ticker"><div class="track">
  <span>🛡️ Split first, balance later</span><span>⚖️ Undersampling lives inside the pipeline</span><span>🧪 The test set is touched once</span>
  <span>🎯 Score → action, proportionate to confidence</span><span>📈 F1 + ROC-AUC reported together</span><span>🔍 Feature timing audited</span>
  <span>🌿 Five models, one protocol</span><span>🛡️ Split first, balance later</span><span>⚖️ Undersampling lives inside the pipeline</span>
</div></div>
""")


def kring(v: float) -> str:
    return ('<svg class="kring" viewBox="0 0 80 80"><circle class="bg" cx="40" cy="40" r="32"/>'
            f'<circle class="fg" cx="40" cy="40" r="32" style="--v:{v:.3f}"/></svg>')


k = st.columns(4)
kpis = [("k1", "Best model (CV)", MODEL_NAME, "chosen by cross-validation", '<div class="kemoji">🌲</div>'),
        ("k2", "ROC-AUC", f"{MY_BENCH['ROC-AUC']:.3f}", "held-out test set", kring(MY_BENCH["ROC-AUC"])),
        ("k3", "PR-AUC", f"{MY_BENCH['PR-AUC']:.3f}", "random baseline ≈ 0.157", kring(MY_BENCH["PR-AUC"])),
        ("k4", "F1 · Recall", f"{MY_BENCH['F1-score']:.2f} · {MY_BENCH['Recall']:.2f}", "purchase class", kring(MY_BENCH["F1-score"]))]
for col, (cls, lab, val, sub, deco) in zip(k, kpis):
    with col:
        H(f'<div class="kpi {cls}">{deco}<div class="k-lab">{lab}</div><div class="k-val">{val}</div><div class="k-sub">{sub}</div></div>')
st.write("")

(tab_predict, tab_journey, tab_whatif, tab_batch, tab_impact, tab_bench, tab_method, tab_team) = st.tabs(
    ["🛍️ Predict", "🎬 Journey", "🧪 What-if", "📦 Batch", "💰 Impact", "📊 Benchmark", "🧭 Method", "👩‍💻 Team"])


# ══════════════════════════════════════════════════════════════════════════════
# 7. TAB — PREDICT
# ══════════════════════════════════════════════════════════════════════════════
def ring_html(pct: int, T: dict, size: int = 190, dur: float = 1.6) -> str:
    inner = int(size * 0.77)
    fs = size / 190 * 2.9
    return (f'<div class="ring" style="--t:{pct};--c1:{T["ring"][0]};--c2:{T["ring"][1]};width:{size}px;height:{size}px;animation-duration:{dur}s">'
            f'<div class="ring-in" style="width:{inner}px;height:{inner}px"><div>'
            f'<div class="ring-num" style="color:{T["ink"]};font-size:{fs:.2f}rem;animation-duration:{dur}s"><span class="sr">{pct}</span></div>'
            f'<div class="ring-lab" style="margin-top:6px">intent score</div></div></div></div>')


def confetti_html(n: int = 30) -> str:
    rnd = random.Random(11)
    cols = ["#c8985a", "#b8654a", "#8fa592", "#f0d3aa", "#e7a893", "#465348", "#e6c27f"]
    bits = "".join(
        f'<i style="left:{rnd.randint(2, 98)}%;background:{rnd.choice(cols)};animation-delay:{rnd.random() * 0.9:.2f}s;'
        f'animation-duration:{1.8 + rnd.random() * 1.5:.2f}s;transform:rotate({rnd.randint(0, 360)}deg)"></i>' for _ in range(n))
    return f'<div class="confetti">{bits}</div>'


def result_card(row: dict, cut: float):
    score = float(score_df(pd.DataFrame([row]))[0])
    tier = tier_of(score, cut)
    T = TIERS[tier]
    pct = int(round(score * 100))
    w1, w2 = WARM_FRACTION * cut * 100, cut * 100
    fx = confetti_html() if (tier == "high" and st.session_state.get("fx_confetti", True)) else ""
    glow = " glow" if tier == "high" else ""
    H(f"""
    <div class="result{glow}" style="background:linear-gradient(145deg,{T['soft']},#fffaf0)">
      {fx}
      <div style="text-align:center">
        {ring_html(pct, T)}
        <span class="badge" style="color:{T['ink']}">{T['emoji']} {T['label']}</span>
        <div class="act-title">{T['title']}</div>
        <div style="font-size:.93rem;color:#3a4a3d">{T['action']}</div>
        <div class="muted" style="margin-top:6px"><b>Intensity:</b> {T['intensity']}</div>
      </div>
      <div class="meter" style="--w1:{w1:.1f}%;--w2:{w2:.1f}%"><div class="pin" style="left:{min(max(pct,2),98)}%"></div></div>
      <div class="meter-labels"><span>0</span><span>warm ≥ {w1:.0f}</span><span>action line {w2:.0f}</span><span>100</span></div>
    </div>
    """)
    return score, tier


with tab_predict:
    st.markdown("#### ✨ Pick a persona, or build your own session")
    pcols = st.columns(len(PERSONAS))
    for col, (key, (label, _)) in zip(pcols, PERSONAS.items()):
        with col:
            wide_button(label, key=f"p_{key}", on_click=cb_persona, args=(key,))
    bcols = st.columns([1.3, 1, 4])
    with bcols[0]:
        wide_button("🎲 Surprise me", key="b_random", on_click=cb_random)
    with bcols[1]:
        wide_button("🧹 Reset", key="b_reset", on_click=cb_reset)

    left, right = st.columns([3, 2], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("##### 🧺 Browsing behaviour")
            a, b = st.columns(2)
            a.slider("Account / help pages", 0, 27, key="in_Administrative")
            b.slider("Time on account pages (sec)", 0, 1500, step=10, key="in_Administrative_Duration")
            a.slider("Informational pages", 0, 24, key="in_Informational")
            b.slider("Time on info pages (sec)", 0, 1000, step=10, key="in_Informational_Duration")
            a.slider("Product pages viewed", 0, 300, key="in_ProductRelated")
            b.slider("Time on product pages (sec)", 0, 10000, step=10, key="in_ProductRelated_Duration")
        with st.container(border=True):
            st.markdown("##### 🚪 Exit & value signals")
            a, b = st.columns(2)
            a.slider("Bounce rate", 0.0, 0.2, step=0.001, format="%.3f", key="in_BounceRates")
            b.slider("Exit rate", 0.0, 0.2, step=0.001, format="%.3f", key="in_ExitRates")
            a.slider("Page value", 0.0, 100.0, step=0.5, key="in_PageValues",
                     help="Average value of the pages seen before a transaction. In the data it ranges up to ~360.")
            b.select_slider("Closeness to a special day", options=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0], key="in_SpecialDay")
        with st.container(border=True):
            st.markdown("##### 🌍 Context")
            a, b, c = st.columns(3)
            a.selectbox("Month", MONTHS, key="in_Month")
            b.selectbox("Visitor type", VISITORS, key="in_VisitorType")
            c.toggle("Weekend session", key="in_Weekend")
            a.selectbox("Operating system", list(range(1, 9)), key="in_OperatingSystems")
            b.selectbox("Browser", list(range(1, 14)), key="in_Browser")
            c.selectbox("Region", list(range(1, 10)), key="in_Region")
            a.selectbox("Traffic source", list(range(1, 21)), key="in_TrafficType")

    with right:
        go = wide_button("✨ Score this session", type="primary", key="b_score")
        if go:
            st.session_state["snapshot"] = current_inputs()
        snap = st.session_state["snapshot"]
        if snap is None:
            H("""<div class="card" style="text-align:center;padding:46px 22px">
            <div style="font-size:3.2rem">🛍️</div><h4>Ready when you are</h4>
            <p class="muted">Choose a persona or set the sliders, then press <b>Score this session</b>.</p></div>""")
        else:
            row = raw_session(snap)
            score, tier = result_card(row, CUT)
            if snap != current_inputs():
                st.caption("✏️ Inputs changed since the last score — press *Score this session* to refresh.")
            imp = impact_table(row)
            st.markdown("##### 🔍 What is pushing this score?")
            imp["Direction"] = np.where(imp.Impact >= 0, "up", "down")
            ch = (alt.Chart(imp).mark_bar(cornerRadiusEnd=8, height=18)
                  .encode(x=alt.X("Impact:Q", title="Score points vs. a typical session"),
                          y=alt.Y("Signal:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
                          color=alt.Color("Direction:N", legend=None,
                                          scale=alt.Scale(domain=["up", "down"], range=[PAL["copper"], PAL["sage"]])),
                          tooltip=["Signal", alt.Tooltip("Impact:Q", format="+.1f")])
                  .properties(height=250))
            show_chart(chart_cfg(ch))
            st.caption("Each bar swaps one group of signals for typical values and shows how much the score moves. "
                       "It describes the model's behaviour, not cause and effect.")
            report = (f"Smart E-Commerce — session score report\nModel: {MODEL_NAME}\n"
                      f"Intent score: {score*100:.0f}/100\nTier: {TIERS[tier]['label']}\n"
                      f"Suggested action: {TIERS[tier]['action']}\nAction line: {CUT:.2f}\n\nSession:\n"
                      + "\n".join(f"  {k_}: {v_}" for k_, v_ in row.items()))
            st.download_button("💌 Download this report", report, file_name="session_report.txt", key="dl_report")


# ══════════════════════════════════════════════════════════════════════════════
# 8. TAB — WHAT-IF
# ══════════════════════════════════════════════════════════════════════════════
SWEEPS = {"Page value": ("PageValues", 0.0, 60.0), "Product pages viewed": ("ProductRelated", 0, 200),
          "Time on product pages (sec)": ("ProductRelated_Duration", 0, 8000),
          "Exit rate": ("ExitRates", 0.0, 0.2), "Bounce rate": ("BounceRates", 0.0, 0.2),
          "Account pages": ("Administrative", 0, 20)}

with tab_whatif:
    st.markdown("#### 🧪 What would change the score?")
    st.caption("Uses the session currently set in the *Predict* tab. Pick one signal and slide it while "
               "everything else stays fixed.")
    label = st.selectbox("Signal to vary", list(SWEEPS), key="whatif_feat")
    feat, lo, hi = SWEEPS[label]
    base_row = raw_session(current_inputs())
    xs = np.linspace(lo, hi, 61)
    if isinstance(lo, int):
        xs = np.unique(xs.round().astype(int))
    grid = pd.DataFrame([{**base_row, feat: x} for x in xs])
    curve = pd.DataFrame({"x": xs, "score": score_df(grid) * 100})
    cur_x = base_row[feat]
    cur_s = float(score_df(pd.DataFrame([base_row]))[0]) * 100
    line = alt.Chart(curve).mark_area(line={"color": PAL["terra"], "strokeWidth": 3}, interpolate="monotone",
                                      color=alt.Gradient(gradient="linear", stops=[
                                          alt.GradientStop(color="#f6dcc8", offset=1),
                                          alt.GradientStop(color="rgba(246,220,200,0.05)", offset=0)],
                                          x1=1, x2=1, y1=1, y2=0)
                                      ).encode(x=alt.X("x:Q", title=label), y=alt.Y("score:Q", title="Intent score",
                                               scale=alt.Scale(domain=[0, 100])),
                                               tooltip=[alt.Tooltip("x:Q", title=label, format=".3f"),
                                                        alt.Tooltip("score:Q", title="score", format=".0f")])
    rule = alt.Chart(pd.DataFrame({"y": [CUT * 100]})).mark_rule(strokeDash=[7, 5], color=PAL["forest2"], size=2).encode(y="y:Q")
    warm = alt.Chart(pd.DataFrame({"y": [WARM_FRACTION * CUT * 100]})).mark_rule(strokeDash=[2, 4], color=PAL["copper"], size=2).encode(y="y:Q")
    dot = alt.Chart(pd.DataFrame({"x": [cur_x], "score": [cur_s]})).mark_point(
        filled=True, size=220, color=PAL["forest"], stroke="#fffaf0", strokeWidth=3).encode(x="x:Q", y="score:Q")
    show_chart(chart_cfg((line + rule + warm + dot).properties(height=360)))
    st.caption(f"● your current session ({cur_s:.0f}/100) · dashed dark line = action line ({CUT*100:.0f}) · "
               f"dotted copper line = warm band ({WARM_FRACTION*CUT*100:.0f}).")
    if feat == "PageValues":
        st.info("💡 Notice the jump as soon as Page value leaves 0. The model treats 'no page value' and 'some page "
                "value' very differently — which is also why Page value must be confirmed as available at prediction time.")


# ══════════════════════════════════════════════════════════════════════════════
# 8b. TAB — JOURNEY REPLAY  (illustrative, simulated sessions)
# ══════════════════════════════════════════════════════════════════════════════
def _S(A=0, Ad=0, I=0, Id=0, P=0, Pd=0, B=0.0, E=0.0, V=0.0):
    return dict(Administrative=A, Administrative_Duration=Ad, Informational=I, Informational_Duration=Id,
                ProductRelated=P, ProductRelated_Duration=Pd, BounceRates=B, ExitRates=E, PageValues=V)


_CTX_GIFT = dict(Month="Nov", OperatingSystems="2", Browser="2", Region="1", TrafficType="2",
                 VisitorType="New_Visitor", Weekend="False", SpecialDay=0.4)
_CTX_WIN = dict(Month="May", OperatingSystems="2", Browser="2", Region="1", TrafficType="2",
                VisitorType="Returning_Visitor", Weekend="False", SpecialDay=0.0)
_CTX_CMP = dict(Month="Oct", OperatingSystems="2", Browser="2", Region="3", TrafficType="2",
                VisitorType="Returning_Visitor", Weekend="True", SpecialDay=0.0)

JOURNEYS = {
    "🎁 The gift hunter": dict(ctx=_CTX_GIFT, blurb="A new visitor arrives from a seasonal ad and slowly moves toward checkout.", steps=[
        ("🚪", "Lands from an ad", "Arrives on the home page from a seasonal campaign.", _S(P=1, Pd=25, B=.2, E=.2)),
        ("🧭", "Browses category", "Opens the gift category and scrolls.", _S(P=6, Pd=210, B=.1, E=.12)),
        ("⭐", "Reads reviews", "Spends time on product pages and reviews.", _S(P=13, Pd=520, B=.04, E=.07)),
        ("⚖️", "Compares items", "Compares two products — high-value pages appear.", _S(P=22, Pd=900, B=.02, E=.05, V=4.0)),
        ("🚚", "Checks shipping", "Reads shipping and returns information.", _S(I=1, Id=45, P=24, Pd=980, B=.02, E=.04, V=9.0)),
        ("🛒", "Opens the cart", "Visits the cart page.", _S(A=1, Ad=35, I=1, Id=45, P=27, Pd=1100, B=.01, E=.03, V=16.0)),
        ("💳", "Starts checkout", "Enters the checkout flow.", _S(A=2, Ad=80, I=1, Id=45, P=30, Pd=1250, B=.0, E=.02, V=28.0))]),
    "🔎 The hesitant comparer": dict(ctx=_CTX_CMP, blurb="A returning visitor who keeps comparing — intent warms up slowly.", steps=[
        ("🚪", "Returns to the shop", "Comes back on a weekend.", _S(P=2, Pd=50, B=.15, E=.18)),
        ("🧭", "Browses a range", "Scrolls through a product range.", _S(P=8, Pd=260, B=.06, E=.09)),
        ("📑", "Reads specs", "Opens several specification pages.", _S(P=16, Pd=600, B=.03, E=.06)),
        ("⚖️", "Compares prices", "Compares prices — a first sign of value.", _S(P=24, Pd=950, B=.02, E=.045, V=0.6)),
        ("💬", "Reads Q&A", "Checks the questions and answers.", _S(A=1, Ad=25, P=33, Pd=1350, B=.01, E=.04, V=0.9)),
        ("❤️", "Saves to wishlist", "Saves an item for later.", _S(A=1, Ad=25, P=40, Pd=1700, B=.01, E=.035, V=1.2)),
        ("🛒", "Adds to cart", "Finally adds an item to the cart.", _S(A=2, Ad=70, I=1, Id=40, P=46, Pd=2000, B=.0, E=.025, V=6.0))]),
    "🪟 The window shopper": dict(ctx=_CTX_WIN, blurb="A casual visitor who never gets close to buying — the best action is no action.", steps=[
        ("🚪", "Lands on the site", "Arrives from a social post.", _S(P=1, Pd=20, B=.2, E=.2)),
        ("👀", "Glances at one item", "Looks at a single product.", _S(P=2, Pd=60, B=.12, E=.15)),
        ("📱", "Scrolls around", "Scrolls through a few pages.", _S(P=4, Pd=130, B=.08, E=.12)),
        ("🔄", "Goes back to the list", "Returns to the list without opening more.", _S(P=6, Pd=210, B=.06, E=.10)),
        ("🕒", "Browses a little more", "A few more product views.", _S(P=8, Pd=300, B=.05, E=.09)),
        ("👋", "Heads for the exit", "Leaves without any value page.", _S(P=9, Pd=340, B=.05, E=.09))]),
}


def journey_scores(key: str):
    J = JOURNEYS[key]
    rows = [{**J["ctx"], **st_[3]} for st_ in J["steps"]]
    return score_df(pd.DataFrame(rows))


def draw_journey(i, key, scores, cut, ph_step, ph_main, ph_alert, dur=0.5):
    J = JOURNEYS[key]
    steps = J["steps"]
    n = len(steps)
    trig = next((j for j, s_ in enumerate(scores) if s_ >= cut), None)
    boxes = []
    for j, (em, title, _, _) in enumerate(steps):
        c = "st-step" + (" done" if j < i else " active" if j == i else "")
        if trig is not None and j == trig and j <= i:
            c += " fire"
        boxes.append(f'<div class="{c}"><div class="em">{em}</div><b>{title}</b><small>step {j + 1}</small></div>')
    ph_step.markdown("".join(['<div class="stepper">'] + boxes + ["</div>"]), unsafe_allow_html=True)

    s_now = float(scores[i])
    tier = tier_of(s_now, cut)
    T = TIERS[tier]
    with ph_main.container():
        a, b = st.columns([1, 2], gap="large")
        with a:
            em, title, detail, _ = steps[i]
            H(f"""<div class="card" style="text-align:center;background:linear-gradient(145deg,{T['soft']},#fffaf0)">
            {ring_html(int(round(s_now * 100)), T, size=170, dur=dur)}
            <span class="badge" style="color:{T['ink']}">{T['emoji']} {T['label']}</span>
            <div class="act-title" style="font-size:1.1rem">{em} {title}</div>
            <div class="muted">{detail}</div></div>""")
        with b:
            d = pd.DataFrame({"step": np.arange(1, i + 2), "score": scores[: i + 1] * 100})
            base = alt.Chart(d).encode(x=alt.X("step:Q", scale=alt.Scale(domain=[1, n]), axis=alt.Axis(tickMinStep=1, title="Step of the session")),
                                       y=alt.Y("score:Q", scale=alt.Scale(domain=[0, 100]), title="Intent score"))
            area = base.mark_area(interpolate="monotone", color=alt.Gradient(gradient="linear", stops=[
                alt.GradientStop(color="rgba(246,220,200,0.05)", offset=0), alt.GradientStop(color="#f6dcc8", offset=1)], x1=1, x2=1, y1=0, y2=1))
            line = base.mark_line(interpolate="monotone", color=PAL["terra"], strokeWidth=4,
                                  point=alt.OverlayMarkDef(filled=True, size=150, color=PAL["forest"], stroke="#fffaf0", strokeWidth=2))
            rule = alt.Chart(pd.DataFrame({"y": [cut * 100]})).mark_rule(strokeDash=[7, 5], color=PAL["forest2"], size=2).encode(y="y:Q")
            warm = alt.Chart(pd.DataFrame({"y": [WARM_FRACTION * cut * 100]})).mark_rule(strokeDash=[2, 4], color=PAL["copper"], size=2).encode(y="y:Q")
            layers = area + line + rule + warm
            if trig is not None and trig <= i:
                layers += alt.Chart(pd.DataFrame({"x": [trig + 1], "t": ["🔔 intervene"]})).mark_rule(color=PAL["terra"], size=3).encode(x="x:Q")
                layers += alt.Chart(pd.DataFrame({"x": [trig + 1], "y": [8], "t": ["🔔 intervene here"]})).mark_text(
                    align="left", dx=8, color=PAL["terra"], fontSize=13, fontWeight="bold").encode(x="x:Q", y="y:Q", text="t:N")
            show_chart(chart_cfg(layers.properties(height=300)))

    if trig is not None and i >= trig:
        ph_alert.markdown(
            f'<div class="alert" style="background:linear-gradient(135deg,#fbe6d6,#fffaf0)"><b>🔔 Intervention window opened at step {trig + 1} of {n}</b><br>'
            f'<span style="font-size:.95rem">{steps[trig][0]} {steps[trig][1]} — the visitor is still on the site. {TIERS["high"]["action"]}</span></div>',
            unsafe_allow_html=True)
    elif tier == "warm":
        ph_alert.markdown('<div class="alert" style="background:linear-gradient(135deg,#fbf0d6,#fffaf0)"><b>🌤️ Intent is warming up</b><br>'
                          '<span style="font-size:.95rem">Light touch only: social proof or helpful content. No discount yet.</span></div>', unsafe_allow_html=True)
    elif i == n - 1:
        ph_alert.markdown('<div class="alert" style="background:linear-gradient(135deg,#e5eee3,#fffaf0)"><b>🫧 No intervention was triggered</b><br>'
                          '<span style="font-size:.95rem">A good outcome: a casual browser was not interrupted, and no discount was wasted.</span></div>', unsafe_allow_html=True)
    else:
        ph_alert.markdown('<div class="alert" style="background:linear-gradient(135deg,#eef2ea,#fffaf0)"><b>👀 Watching quietly…</b><br>'
                          '<span style="font-size:.95rem">Not enough intent yet — keep observing.</span></div>', unsafe_allow_html=True)
    return trig


with tab_journey:
    st.markdown("#### 🎬 Watch intent build up — step by step")
    st.caption("Three simulated sessions are replayed through the real model. The values are illustrative (they are not from the dataset), "
               "but every score comes from the trained pipeline. The point: the right moment to act is *during* the session.")
    c1, c2, c3 = st.columns([2.2, 1.4, 1.2])
    jkey = c1.selectbox("Choose a visitor", list(JOURNEYS), key="j_choice")
    speed = c2.select_slider("Playback speed", ["🐢 Slow", "Normal", "⚡ Fast"], value="Normal", key="j_speed")
    with c3:
        st.write("")
        play = wide_button("▶ Play the journey", type="primary", key="j_play")
    st.caption(JOURNEYS[jkey]["blurb"])
    scores_j = journey_scores(jkey)
    ph_step, ph_main, ph_alert = st.empty(), st.empty(), st.empty()
    if play:
        delay = {"🐢 Slow": 1.2, "Normal": 0.75, "⚡ Fast": 0.35}[speed]
        for i in range(len(scores_j)):
            draw_journey(i, jkey, scores_j, CUT, ph_step, ph_main, ph_alert, dur=min(delay, 0.9))
            time.sleep(delay)
        trig_final = next((j for j, s_ in enumerate(scores_j) if s_ >= CUT), None)
    else:
        trig_final = draw_journey(len(scores_j) - 1, jkey, scores_j, CUT, ph_step, ph_main, ph_alert)
    m1, m2, m3 = st.columns(3)
    m1.metric("Steps in the session", len(scores_j))
    m2.metric("Intervention triggered at", f"step {trig_final + 1}" if trig_final is not None else "never",
              f"{(trig_final + 1) / len(scores_j):.0%} of the journey" if trig_final is not None else None, delta_color="off")
    m3.metric("Final intent score", f"{scores_j[-1] * 100:.0f}")


# ══════════════════════════════════════════════════════════════════════════════
# 8c. TAB — IMPACT (illustrative scenario calculator)
# ══════════════════════════════════════════════════════════════════════════════
with tab_impact:
    st.markdown("#### 💰 What could acting on the score be worth?")
    st.caption("A scenario calculator, not a forecast. Precision and recall come from the held-out test results; every business "
               "number below is **your assumption** and should be measured with an A/B test before anyone relies on it.")
    a, b, c = st.columns(3)
    sessions = a.number_input("Sessions per month", 1000, 5_000_000, 10_000, 1000, key="im_sessions")
    conv = b.slider("Conversion rate (%)", 1.0, 30.0, 15.0, 0.5, key="im_conv") / 100
    aov = c.number_input("Average order value ($)", 5, 2000, 50, 5, key="im_aov")
    a, b, c, d = st.columns(4)
    disc = a.slider("Discount offered (%)", 0, 30, 5, 1, key="im_disc") / 100
    take = b.slider("Would-be buyers who use it (%)", 0, 100, 25, 5, key="im_take") / 100
    cost = c.number_input("Cost per contact ($)", 0.0, 5.0, 0.15, 0.05, key="im_cost")
    upl = d.slider("Extra conversion among wrongly-flagged (%)", 0.0, 30.0, 8.0, 0.5, key="im_upl") / 100

    P_, R_ = float(MY_BENCH["Precision"]), float(MY_BENCH["Recall"])
    buyers = sessions * conv
    tp = R_ * buyers
    flagged = tp / P_
    fp = flagged - tp
    extra_rev = fp * upl * aov * (1 - disc)
    leak = tp * aov * disc * take
    contact = flagged * cost
    net = extra_rev - leak - contact
    be = (leak + contact) / (fp * aov * (1 - disc)) if fp * aov * (1 - disc) > 0 else float("nan")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Buyers in the month", f"{buyers:,.0f}")
    k2.metric("Likely buyers caught", f"{tp:,.0f}", f"recall {R_:.0%}", delta_color="off")
    k3.metric("Visitors contacted", f"{flagged:,.0f}", f"precision {P_:.0%}", delta_color="off")
    k4.metric("Net monthly result", f"${net:,.0f}", "positive" if net >= 0 else "negative", delta_color="normal" if net >= 0 else "inverse")
    wf = pd.DataFrame({"Item": ["Extra revenue", "Discount leakage", "Contact cost", "Net result"],
                       "Amount": [extra_rev, -leak, -contact, net]})
    wf["Sign"] = np.where(wf.Amount >= 0, "gain", "cost")
    wch = (alt.Chart(wf).mark_bar(cornerRadiusEnd=10, size=46)
           .encode(x=alt.X("Item:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("Amount:Q", title="US$ per month"),
                   color=alt.Color("Sign:N", legend=None, scale=alt.Scale(domain=["gain", "cost"], range=[PAL["sage"], PAL["terra"]])),
                   tooltip=["Item", alt.Tooltip("Amount:Q", format=",.0f")]).properties(height=300))
    show_chart(chart_cfg(wch))
    if not np.isnan(be):
        verdict = "above" if upl >= be else "below"
        st.info(f"🎯 Break-even: the intervention pays for itself if at least **{be:.1%}** of wrongly-flagged visitors convert because of it. "
                f"Your assumption ({upl:.1%}) is {verdict} that line. Wrongly-flagged visitors are the ones an intervention can still win; "
                "would-be buyers who use a discount are the cost of being generous.")


# ══════════════════════════════════════════════════════════════════════════════
# 9. TAB — BATCH SCORING
# ══════════════════════════════════════════════════════════════════════════════
def prepare_batch(raw: pd.DataFrame) -> pd.DataFrame:
    X = raw[REQUIRED].copy()
    for c in ("OperatingSystems", "Browser", "Region", "TrafficType"):
        X[c] = pd.to_numeric(X[c], errors="coerce").astype("Int64").astype(str).replace("<NA>", np.nan)
    X["Month"] = X["Month"].astype(str).str.strip()
    X["VisitorType"] = X["VisitorType"].astype(str).str.strip()
    X["Weekend"] = X["Weekend"].astype(str).str.strip().str.capitalize()
    for c in NUMERIC:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    return X


with tab_batch:
    st.markdown("#### 📦 Score many sessions at once")
    st.caption("Upload a CSV with the same columns as the original dataset (a `Revenue` column is optional — "
               "if present, quick quality metrics are shown).")
    tpl = pd.DataFrame([raw_session({**DEFAULTS, **p[1]}) for p in PERSONAS.values()])[REQUIRED]
    st.download_button("🍪 Download a sample CSV", tpl.to_csv(index=False), file_name="sample_sessions.csv", key="dl_tpl")
    up = st.file_uploader("Drop your CSV here", type=["csv"], key="batch_file")
    if up is not None:
        try:
            raw = pd.read_csv(up)
            missing = [c for c in REQUIRED if c not in raw.columns]
            if missing:
                st.error("These columns are missing: " + ", ".join(missing))
            else:
                X = prepare_batch(raw)
                sc = score_df(X)
                out = raw.copy()
                out["intent_score"] = (sc * 100).round(1)
                out["tier"] = [TIERS[tier_of(s, CUT)]["label"] for s in sc]
                out["suggested_action"] = [TIERS[tier_of(s, CUT)]["title"] for s in sc]
                n = len(out)
                counts = out["tier"].value_counts()
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Sessions scored", f"{n:,}")
                for cc, key in zip((c2, c3, c4), ("high", "warm", "cool")):
                    lab = TIERS[key]["label"]
                    cc.metric(f"{TIERS[key]['emoji']} {lab}", f"{int(counts.get(lab, 0)):,}",
                              f"{counts.get(lab, 0) / n:.0%} of sessions", delta_color="off")
                hist = (alt.Chart(pd.DataFrame({"score": sc * 100})).mark_bar(cornerRadiusEnd=6, color=PAL["copper"])
                        .encode(x=alt.X("score:Q", bin=alt.Bin(maxbins=25), title="Intent score"),
                                y=alt.Y("count()", title="Sessions")).properties(height=240))
                show_chart(chart_cfg(hist))
                if "Revenue" in raw.columns:
                    y_true = raw["Revenue"].astype(str).str.lower().isin(["1", "true"]).astype(int)
                    pred = (sc >= CUT).astype(int)
                    if y_true.nunique() == 2:
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("ROC-AUC", f"{roc_auc_score(y_true, sc):.3f}")
                        m2.metric("Precision", f"{precision_score(y_true, pred, zero_division=0):.3f}")
                        m3.metric("Recall", f"{recall_score(y_true, pred, zero_division=0):.3f}")
                        m4.metric("F1", f"{f1_score(y_true, pred, zero_division=0):.3f}")
                        st.caption("⚠️ If this file contains sessions the model was trained on, these numbers will look "
                                   "better than real-world performance.")
                st.markdown("##### 🏆 Top sessions by intent")
                show_df(out.sort_values("intent_score", ascending=False).head(25))
                st.download_button("📥 Download all results (CSV)", out.to_csv(index=False),
                                   file_name="scored_sessions.csv", key="dl_scored")
        except Exception as exc:                                    # friendly message instead of a stack trace
            st.error(f"Could not score this file: {exc}")


# ══════════════════════════════════════════════════════════════════════════════
# 10. TAB — BENCHMARK
# ══════════════════════════════════════════════════════════════════════════════
with tab_bench:
    st.markdown("#### 📊 Five models, one leakage-safe protocol")
    st.caption("Held-out test set (2,441 sessions). Numbers come from the project notebook run used to build this app; "
               "re-running the notebook can change the last digits.")
    cfg = {c: st.column_config.ProgressColumn(c, min_value=0, max_value=1, format="%.3f")
           for c in ["PR-AUC", "ROC-AUC", "Accuracy", "Precision", "Recall", "F1-score"]}
    show_df(BENCH[["Model", "PR-AUC", "ROC-AUC", "Accuracy", "Precision", "Recall", "F1-score"]], column_config=cfg)
    melt = BENCH.melt(id_vars="Model", value_vars=["ROC-AUC", "PR-AUC", "F1-score"], var_name="Metric", value_name="Score")
    bar = (alt.Chart(melt).mark_bar(cornerRadiusEnd=6)
           .encode(x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1])), y=alt.Y("Model:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
                   yOffset="Metric:N",
                   color=alt.Color("Metric:N", scale=alt.Scale(range=[PAL["forest2"], PAL["copper"], PAL["terra"]])),
                   tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".3f")]).properties(height=330))
    show_chart(chart_cfg(bar))
    cA, cB = st.columns(2, gap="large")
    with cA:
        H("""<div class="card"><h4>⚠️ Why accuracy is not the headline</h4>
        <p class="muted">Always predicting “no purchase” is already <b>84.4 %</b> accurate, and a random classifier has a
        PR-AUC of only <b>0.157</b>. That is why the project judges models with F1, ROC-AUC and PR-AUC together.</p></div>""")
    with cB:
        H("""<div class="card"><h4>🔎 Overfitting check</h4>
        <p class="muted">Train, cross-validation and test PR-AUC sit close together for every model (largest train−test
        gap ≈ 0.04), and with shuffled labels the score falls back to the random baseline.</p></div>""")
    st.markdown("##### Train vs. cross-validation vs. test (PR-AUC)")
    gap = BENCH[["Model", "Train PR-AUC", "CV PR-AUC", "PR-AUC"]].rename(columns={"PR-AUC": "Test PR-AUC"})
    gm = gap.melt(id_vars="Model", var_name="Split", value_name="PR-AUC")
    gch = (alt.Chart(gm).mark_circle(size=190, opacity=.95)
           .encode(x=alt.X("PR-AUC:Q", scale=alt.Scale(domain=[0.6, 0.82])), y=alt.Y("Model:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
                   color=alt.Color("Split:N", scale=alt.Scale(domain=["Train PR-AUC", "CV PR-AUC", "Test PR-AUC"],
                                                              range=[PAL["sage"], PAL["copper"], PAL["terra"]])),
                   tooltip=["Model", "Split", alt.Tooltip("PR-AUC:Q", format=".3f")]).properties(height=260))
    show_chart(chart_cfg(gch))


# ══════════════════════════════════════════════════════════════════════════════
# 11. TAB — METHOD & POLICY
# ══════════════════════════════════════════════════════════════════════════════
with tab_method:
    st.markdown("#### 🧭 Capture → Estimate → Intervene")
    steps = [("1", "Capture", "session signals", "#fbefd9"), ("2", "Split first", "stratified 80/20", "#e6efe2"),
             ("3", "Preprocess & balance", "training folds only", "#fbe6d6"), ("4", "Train & tune", "5 models, shared CV", "#efe9d6"),
             ("5", "Evaluate once", "untouched test set", "#e3ecf0"), ("6", "Intervene", "on high intent", "#f3dfe0")]
    H('<div class="steps">' + "".join(
        f'<div class="step" style="background:linear-gradient(145deg,{c},#fffaf0)"><div class="n">{n}</div><b>{t}</b><span>{s}</span></div>'
        for n, t, s, c in steps) + "</div>")
    st.write("")
    st.markdown("#### 🎯 Score-to-action policy")
    pc = st.columns(3, gap="medium")
    for col, key in zip(pc, ("high", "warm", "cool")):
        T = TIERS[key]
        lim = {"high": f"score ≥ {CUT:.2f}", "warm": f"{WARM_FRACTION*CUT:.2f} ≤ score < {CUT:.2f}",
               "cool": f"score < {WARM_FRACTION*CUT:.2f}"}[key]
        with col:
            H(f"""<div class="policy" style="background:linear-gradient(145deg,{T['soft']},#fffaf0)">
            <div style="font-size:1.8rem">{T['emoji']}</div><h4 style="margin:2px 0">{T['label']}</h4>
            <div class="muted" style="margin-bottom:8px">{lim}</div><b>{T['title']}</b>
            <p style="font-size:.9rem;margin:.3rem 0">{T['action']}</p>
            <div class="muted"><b>Intensity:</b> {T['intensity']}</div></div>""")
    st.write("")
    with st.expander("🛡️ Leakage checklist (what the notebook does)", expanded=True):
        st.markdown("""
- ✅ Duplicate sessions removed **before** the split, so no identical row sits in both train and test.
- ✅ Stratified train/test split made **before** any analysis, balancing or tuning.
- ✅ Imputation, scaling, one-hot encoding and undersampling live **inside** the pipeline, fitted on training folds only.
- ✅ Validation folds and the test set keep the **real** class ratio, so metrics are not inflated by balancing.
- ✅ Hyper-parameters and the model are chosen by cross-validation on the training set; the decision threshold comes from out-of-fold predictions.
- ✅ The test set is scored once, at the end.
""")
    with st.expander("🕒 Feature-timing audit (to confirm with your analytics team)"):
        st.markdown("""
| Feature group | Expected availability during a live session |
|---|---|
| Page counts & durations (account, info, product) | Running totals while the visitor browses |
| Month, weekend, special day, visitor type, OS, browser, region, traffic source | Known at the start of the session |
| Bounce rate & exit rate | Aggregated analytics values — **verify how and when they are computed** |
| Page value | Aggregated analytics value — **verify it is available before the purchase decision** |

The model relies heavily on *Page value*. If it is only known after the session ends, the real-time performance
will be lower than the benchmark.
""")
    with st.expander("🚧 Limitations & honest uncertainty"):
        st.markdown("""
- The score **ranks** visitors; it is not a calibrated purchase probability.
- The data has no visitor ID, so several sessions of one visitor may appear on both sides of the split.
- The test set contains only a few hundred purchases, so small differences between models are not meaningful.
- Public data covers one year and no January/April sessions; real behaviour may differ.
- Only session-level behaviour is used — no personal identifiers. Review features for proxies before real deployment.
""")
H(f'<div class="footer">Smart E-Commerce Purchase Intent &amp; Conversion Predictor · {MODEL_NAME} · built with Streamlit 🍃</div>')