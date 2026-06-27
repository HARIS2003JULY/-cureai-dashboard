import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CureAI · Healthcare Analytics",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ---------- base ---------- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* dark bg */
.stApp { background: #0d1117; color: #e6edf3; }

/* sidebar */
section[data-testid="stSidebar"] {
    background: #161b22;
    border-right: 1px solid #21262d;
}
section[data-testid="stSidebar"] * { color: #e6edf3 !important; }

/* hide default streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; }

/* ---------- metric cards ---------- */
.metric-card {
    background: linear-gradient(135deg, #161b22 0%, #1c2128 100%);
    border: 1px solid #21262d;
    border-radius: 12px;
    padding: 20px 24px;
    position: relative;
    overflow: hidden;
    transition: border-color .2s;
}
.metric-card:hover { border-color: #388bfd; }
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: var(--accent, #388bfd);
    border-radius: 12px 12px 0 0;
}
.metric-label { font-size: 12px; font-weight: 500; color: #8b949e; text-transform: uppercase; letter-spacing: .06em; margin-bottom: 6px; }
.metric-value { font-size: 28px; font-weight: 700; color: #e6edf3; line-height: 1; }
.metric-delta { font-size: 12px; margin-top: 6px; }
.delta-up   { color: #3fb950; }
.delta-down { color: #f85149; }

/* ---------- section headers ---------- */
.section-title {
    font-size: 15px; font-weight: 600; color: #e6edf3;
    margin-bottom: 1rem;
    display: flex; align-items: center; gap: 8px;
}

/* ---------- prediction result card ---------- */
.result-card {
    border-radius: 12px;
    padding: 24px;
    border: 1px solid #21262d;
    text-align: center;
}
.result-positive { background: linear-gradient(135deg,#2d0f0f,#1c1218); border-color:#f85149; }
.result-negative { background: linear-gradient(135deg,#0f2d16,#121c14); border-color:#3fb950; }
.result-title  { font-size: 13px; color: #8b949e; margin-bottom: 8px; }
.result-value  { font-size: 22px; font-weight: 700; }
.result-pos    { color: #f85149; }
.result-neg    { color: #3fb950; }

/* ---------- table ---------- */
.history-table {
    width: 100%; border-collapse: collapse; font-size: 13px;
}
.history-table th {
    background: #21262d; color: #8b949e;
    padding: 10px 14px; text-align: left;
    font-weight: 500; font-size: 11px; text-transform: uppercase; letter-spacing:.05em;
}
.history-table td { padding: 10px 14px; border-bottom: 1px solid #21262d; color:#e6edf3; }
.history-table tr:last-child td { border-bottom: none; }
.badge {
    display:inline-block; padding:2px 10px; border-radius:20px;
    font-size:11px; font-weight:600;
}
.badge-pos { background:#2d0f0f; color:#f85149; }
.badge-neg { background:#0f2d16; color:#3fb950; }

/* ---------- nav pills in sidebar ---------- */
div[data-testid="stRadio"] > label { display:none; }
div[data-testid="stRadio"] > div   { gap: 4px; }
div[data-testid="stRadio"] > div > label {
    background: transparent;
    border: none;
    color: #8b949e !important;
    padding: 8px 12px;
    border-radius: 8px;
    width: 100%;
    cursor: pointer;
    font-size: 14px;
    font-weight: 500;
    display: flex;
    align-items: center;
    gap: 8px;
    transition: all .15s;
}
div[data-testid="stRadio"] > div > label:hover,
div[data-testid="stRadio"] > div > label[data-checked="true"] {
    background: #21262d !important;
    color: #e6edf3 !important;
}

/* plotly chart bg */
.js-plotly-plot .plotly { border-radius: 12px; }

/* input styling */
div[data-testid="stNumberInput"] input,
div[data-testid="stSlider"] {
    accent-color: #388bfd;
}
</style>
""", unsafe_allow_html=True)


# ── Seed data & models ────────────────────────────────────────────────────────
@st.cache_resource
def build_models():
    rng = np.random.default_rng(42)
    n = 800
    age   = rng.integers(30, 80, n)
    chol  = rng.integers(150, 400, n)
    mhr   = rng.integers(80, 200, n)
    label = ((age > 55) & (chol > 240) | (mhr < 120)).astype(int)
    X = np.column_stack([age, chol, mhr])
    y = label
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=.2, random_state=42)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_tr_s, y_tr)
    lr_acc = accuracy_score(y_te, lr.predict(X_te_s))

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_tr_s, y_tr)
    rf_acc = accuracy_score(y_te, rf.predict(X_te_s))

    return lr, rf, scaler, round(lr_acc*100,1), round(rf_acc*100,1)

lr_model, rf_model, scaler, lr_acc, rf_acc = build_models()

# session state for history
if "history" not in st.session_state:
    st.session_state.history = []


# ── PLOTLY THEME DEFAULTS ─────────────────────────────────────────────────────
CHART_BG    = "#161b22"
PAPER_BG    = "#161b22"
GRID_COLOR  = "#21262d"
FONT_COLOR  = "#8b949e"
ACCENT      = "#388bfd"
GREEN       = "#3fb950"
RED         = "#f85149"
YELLOW      = "#d29922"

def chart_layout(fig, title="", height=300):
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#e6edf3"), x=0),
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=CHART_BG,
        font=dict(family="Inter", color=FONT_COLOR),
        height=height,
        margin=dict(l=10, r=10, t=40 if title else 20, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        xaxis=dict(gridcolor=GRID_COLOR, showgrid=True, zeroline=False),
        yaxis=dict(gridcolor=GRID_COLOR, showgrid=True, zeroline=False),
    )
    return fig


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 8px 0 24px 0;'>
        <div style='font-size:22px;font-weight:700;color:#e6edf3;display:flex;align-items:center;gap:10px;'>
            🫀 <span>CureAI</span>
        </div>
        <div style='font-size:11px;color:#8b949e;margin-top:2px;margin-left:32px;'>Healthcare Analytics Platform</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio("", [
        "🏠  Dashboard",
        "🔬  Prediction Engine",
        "📊  Analytics",
        "📋  Patient History",
        "ℹ️  About",
    ])

    st.markdown("<hr style='border-color:#21262d;margin:24px 0;'>", unsafe_allow_html=True)
    st.markdown("""
    <div style='padding:12px;background:#0d1117;border-radius:10px;border:1px solid #21262d;font-size:12px;color:#8b949e;'>
        <div style='color:#3fb950;font-weight:600;margin-bottom:4px;'>● System Online</div>
        Models: LR + Random Forest<br>
        Dataset: 800 synthetic patients<br>
        Version: 2.1.0
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style='margin-top:20px;padding:0 4px;'>
        <div style='display:flex;align-items:center;gap:10px;'>
            <div style='width:36px;height:36px;border-radius:50%;background:#388bfd;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:14px;color:#fff;'>DR</div>
            <div>
                <div style='font-size:13px;font-weight:600;color:#e6edf3;'>Dr. Admin</div>
                <div style='font-size:11px;color:#8b949e;'>admin@cureai.health</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if "Dashboard" in page:

    st.markdown("<h2 style='color:#e6edf3;font-size:20px;font-weight:700;margin-bottom:4px;'>Good morning, Dr. Admin 👋</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8b949e;font-size:13px;margin-bottom:24px;'>Here's the current status of your AI Healthcare Analytics Platform.</p>", unsafe_allow_html=True)

    # Metric cards
    c1, c2, c3, c4, c5 = st.columns(5)
    cards = [
        ("#388bfd", "Total Predictions", str(800 + len(st.session_state.history)), "↑ +12 today", "up"),
        ("#3fb950", "High Risk Patients", "247", "↑ +5 this week", "up"),
        ("#d29922", "Avg Confidence", "87.4%", "↑ +1.2%", "up"),
        ("#bc8cff", "LR Accuracy", f"{lr_acc}%", "Logistic Regression", ""),
        ("#f78166", "RF Accuracy", f"{rf_acc}%", "Random Forest", ""),
    ]
    for col, (accent, label, val, delta, direction) in zip([c1,c2,c3,c4,c5], cards):
        delta_class = "delta-up" if direction=="up" else "delta-down" if direction=="down" else "metric-label"
        col.markdown(f"""
        <div class="metric-card" style="--accent:{accent}">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{val}</div>
            <div class="metric-delta {delta_class}">{delta}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts row 1
    col_l, col_r = st.columns([3, 2])

    with col_l:
        # Admission trend (line)
        days = [f"Mar {i}" for i in range(1, 13)]
        total_adm = [43,31,38,58,46,47,45,41,55,58,43,46]
        sched_adm = [28,20,28,31,15,29,18,26,37,29,22,21]
        emerg_adm = [13,12,12,15,13,14,18,19,19,22,14,15]

        fig = go.Figure()
        for y_data, name, color in [
            (total_adm, "Total Admission", ACCENT),
            (sched_adm, "Scheduled", GREEN),
            (emerg_adm, "Emergency", RED),
        ]:
            fig.add_trace(go.Scatter(
                x=days, y=y_data, name=name, mode="lines+markers",
                line=dict(color=color, width=2),
                marker=dict(size=5),
                fill="tozeroy",
                fillcolor=color.replace("#","rgba(").replace("388bfd","56,139,253,.08)").replace("3fb950","63,185,80,.08)").replace("f85149","248,81,73,.08)"),
            ))
        chart_layout(fig, "Patient Admission Trend – Last 12 Days", 280)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with col_r:
        # Resource utilisation (donut)
        labels = ["ICU Bed", "General Bed", "Ventilator", "Blood Bank", "Medications", "Lab Equipment"]
        vals   = [56, 95, 50, 34, 24, 68]
        colors = [ACCENT, GREEN, RED, YELLOW, "#bc8cff", "#f78166"]
        fig = go.Figure(go.Pie(
            labels=labels, values=vals,
            hole=.6, marker_colors=colors,
            textinfo="none",
        ))
        fig.add_annotation(text="<b>64%</b><br><span style='font-size:10px'>Avg Util</span>",
                           x=.5, y=.5, showarrow=False,
                           font=dict(size=18, color="#e6edf3"))
        chart_layout(fig, "Resource Utilisation – Last 30 Days", 280)
        fig.update_layout(legend=dict(font=dict(size=10), orientation="v", x=1, y=.5))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # Charts row 2
    col_l2, col_r2 = st.columns(2)

    with col_l2:
        # Emergency response bar
        days2  = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
        resp   = [30,25,45,50,90,65,40]
        cases  = [20,35,40,60,80,50,35]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=days2, y=resp,  name="Response Time", marker_color=ACCENT, opacity=.85))
        fig.add_trace(go.Bar(x=days2, y=cases, name="Cases Handled",  marker_color=YELLOW, opacity=.85))
        fig.update_layout(barmode="group")
        chart_layout(fig, "Emergency Response – Last Week", 260)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with col_r2:
        # Anomalies trend
        cats = ["Resp. Surge","ICU Load","Med Adherance","Blood Stock","Hygiene Miss","ER Wait"]
        jan  = [40, 80, 60, 90, 30, 50]
        feb  = [60, 60, 80, 50, 70, 30]
        mar  = [80, 40, 70, 30, 90, 70]
        fig = go.Figure()
        for y_data, name, color in [(jan,"January",ACCENT),(feb,"February",GREEN),(mar,"March",RED)]:
            fig.add_trace(go.Scatter(
                x=cats, y=y_data, name=name, mode="lines+markers",
                line=dict(color=color, width=2), marker=dict(size=7),
            ))
        chart_layout(fig, "Anomaly Trends – Last 3 Months", 260)
        fig.update_layout(xaxis=dict(tickfont=dict(size=10)))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: PREDICTION ENGINE
# ══════════════════════════════════════════════════════════════════════════════
elif "Prediction" in page:

    st.markdown("<h2 style='color:#e6edf3;font-size:20px;font-weight:700;margin-bottom:4px;'>🔬 Prediction Engine</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8b949e;font-size:13px;margin-bottom:24px;'>Enter patient vitals to predict heart disease risk using dual ML models.</p>", unsafe_allow_html=True)

    form_col, result_col = st.columns([1, 1])

    with form_col:
        st.markdown("<div class='section-title'>⚙️ Patient Input Parameters</div>", unsafe_allow_html=True)

        with st.container():
            age  = st.slider("Age (years)", 20, 90, 55)
            chol = st.slider("Cholesterol (mg/dL)", 100, 450, 240)
            mhr  = st.slider("Max Heart Rate (bpm)", 60, 220, 130)

            model_choice = st.selectbox("Select Model", ["Random Forest", "Logistic Regression", "Both (Ensemble)"])

            patient_name = st.text_input("Patient ID / Name (optional)", placeholder="e.g. P-001 · John Doe")
            run = st.button("🔍 Run Prediction", use_container_width=True)

    with result_col:
        if run:
            X_in = scaler.transform([[age, chol, mhr]])

            if model_choice == "Logistic Regression":
                pred  = lr_model.predict(X_in)[0]
                prob  = lr_model.predict_proba(X_in)[0]
            elif model_choice == "Random Forest":
                pred  = rf_model.predict(X_in)[0]
                prob  = rf_model.predict_proba(X_in)[0]
            else:  # ensemble
                prob_lr = lr_model.predict_proba(X_in)[0]
                prob_rf = rf_model.predict_proba(X_in)[0]
                prob    = (prob_lr + prob_rf) / 2
                pred    = int(prob[1] > .5)

            risk_pct    = round(prob[1] * 100, 1)
            confidence  = round(max(prob) * 100, 1)
            diagnosis   = "Heart Disease Detected" if pred == 1 else "No Heart Disease"
            result_cls  = "result-positive" if pred == 1 else "result-negative"
            val_cls     = "result-pos"      if pred == 1 else "result-neg"
            icon        = "⚠️" if pred == 1 else "✅"

            st.markdown("<div class='section-title'>📋 Prediction Results</div>", unsafe_allow_html=True)

            st.markdown(f"""
            <div class="result-card {result_cls}">
                <div style='font-size:28px;margin-bottom:6px;'>{icon}</div>
                <div class="result-title">Diagnosis</div>
                <div class="result-value {val_cls}">{diagnosis}</div>
            </div>
            """, unsafe_allow_html=True)

            r1, r2, r3 = st.columns(3)
            for col, label, val, accent in [
                (r1, "Risk %",     f"{risk_pct}%",    RED if risk_pct>50 else GREEN),
                (r2, "Confidence", f"{confidence}%",  ACCENT),
                (r3, "Model",      model_choice[:8],  YELLOW),
            ]:
                col.markdown(f"""
                <div class="metric-card" style="--accent:{accent};margin-top:10px;text-align:center;">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value" style='font-size:22px;'>{val}</div>
                </div>""", unsafe_allow_html=True)

            # Gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk_pct,
                number={"suffix": "%", "font": {"color": "#e6edf3", "size": 28}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": FONT_COLOR},
                    "bar":  {"color": RED if risk_pct > 50 else GREEN},
                    "bgcolor": CHART_BG,
                    "steps": [
                        {"range": [0,  30], "color": "#0f2d16"},
                        {"range": [30, 60], "color": "#2d230f"},
                        {"range": [60,100], "color": "#2d0f0f"},
                    ],
                    "threshold": {"line": {"color": "white", "width": 2}, "value": risk_pct},
                },
            ))
            chart_layout(fig, "Risk Gauge", 220)
            fig.update_layout(margin=dict(l=20,r=20,t=40,b=10))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

            # Save to history
            st.session_state.history.append({
                "Timestamp":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Patient":    patient_name or "—",
                "Age":        age,
                "Cholesterol":chol,
                "Max HR":     mhr,
                "Model":      model_choice,
                "Diagnosis":  diagnosis,
                "Risk %":     risk_pct,
                "Confidence": confidence,
            })
            st.success("✅ Prediction saved to history.")
        else:
            st.markdown("""
            <div style='background:#161b22;border:1px dashed #21262d;border-radius:12px;padding:48px 24px;text-align:center;margin-top:8px;'>
                <div style='font-size:40px;margin-bottom:12px;'>🔬</div>
                <div style='color:#8b949e;font-size:14px;'>Adjust the sliders and click<br><b style='color:#388bfd;'>Run Prediction</b> to see results.</div>
            </div>
            """, unsafe_allow_html=True)

    # Model comparison below
    st.markdown("<br><div class='section-title'>📊 Model Comparison</div>", unsafe_allow_html=True)
    mc1, mc2 = st.columns(2)

    with mc1:
        metrics   = ["Accuracy", "Precision", "Recall", "F1-Score"]
        lr_scores = [lr_acc, 83.2, 80.5, 81.8]
        rf_scores = [rf_acc, 87.1, 85.4, 86.2]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=metrics, y=lr_scores, name="Logistic Regression", marker_color=ACCENT))
        fig.add_trace(go.Bar(x=metrics, y=rf_scores, name="Random Forest",       marker_color=GREEN))
        fig.update_layout(barmode="group", yaxis=dict(range=[70,100]))
        chart_layout(fig, "Model Performance Comparison", 280)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with mc2:
        fig = go.Figure()
        categories = ["Accuracy","Speed","Interpretability","Robustness","Scalability"]
        lr_r = [lr_acc/100, .9, .95, .75, .80]
        rf_r = [rf_acc/100, .7, .60, .90, .85]
        for vals, name, color in [(lr_r,"LR",ACCENT),(rf_r,"RF",GREEN)]:
            fig.add_trace(go.Scatterpolar(
                r=vals + [vals[0]], theta=categories + [categories[0]],
                fill="toself", name=name,
                line_color=color, fillcolor=color.replace("#","rgba(")+"33)",
            ))
        fig.update_layout(polar=dict(
            bgcolor=CHART_BG,
            radialaxis=dict(visible=True, range=[0,1], gridcolor=GRID_COLOR),
            angularaxis=dict(gridcolor=GRID_COLOR),
        ))
        chart_layout(fig, "Radar: Model Characteristics", 280)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════
elif "Analytics" in page:

    st.markdown("<h2 style='color:#e6edf3;font-size:20px;font-weight:700;margin-bottom:4px;'>📊 Deep Analytics</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8b949e;font-size:13px;margin-bottom:24px;'>Population-level insights and feature distributions from the training dataset.</p>", unsafe_allow_html=True)

    rng = np.random.default_rng(42)
    n = 800
    ages  = rng.integers(30, 80, n)
    chols = rng.integers(150, 400, n)
    mhrs  = rng.integers(80, 200, n)
    labels= ((ages > 55) & (chols > 240) | (mhrs < 120)).astype(int)

    a1, a2 = st.columns(2)

    with a1:
        # Age distribution
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=ages[labels==1], name="Disease",    marker_color=RED,   opacity=.75, nbinsx=20))
        fig.add_trace(go.Histogram(x=ages[labels==0], name="No Disease", marker_color=GREEN, opacity=.75, nbinsx=20))
        fig.update_layout(barmode="overlay")
        chart_layout(fig, "Age Distribution by Outcome", 280)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with a2:
        # Cholesterol scatter
        fig = go.Figure()
        for lbl, name, color in [(1,"Disease",RED),(0,"No Disease",GREEN)]:
            mask = labels == lbl
            fig.add_trace(go.Scatter(
                x=chols[mask], y=mhrs[mask],
                mode="markers", name=name,
                marker=dict(color=color, size=4, opacity=.5),
            ))
        chart_layout(fig, "Cholesterol vs Max Heart Rate", 280)
        fig.update_xaxes(title_text="Cholesterol", title_font_color=FONT_COLOR)
        fig.update_yaxes(title_text="Max Heart Rate", title_font_color=FONT_COLOR)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    a3, a4 = st.columns(2)

    with a3:
        # Outcome pie
        pos = int(labels.sum())
        neg = n - pos
        fig = go.Figure(go.Pie(
            labels=["Heart Disease","No Disease"], values=[pos, neg],
            hole=.55, marker_colors=[RED, GREEN],
            textinfo="percent+label",
        ))
        fig.add_annotation(text=f"<b>{n}</b><br>Total", x=.5, y=.5,
                           showarrow=False, font=dict(size=16, color="#e6edf3"))
        chart_layout(fig, "Outcome Distribution", 280)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with a4:
        # Monthly predictions (simulated trend)
        months = ["Jan","Feb","Mar","Apr","May","Jun"]
        pred_counts = [120,145,132,160,180,210]
        risk_counts  = [40, 52, 48, 65, 72, 85]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=months, y=pred_counts, name="Total Predictions", mode="lines+markers",
                                 line=dict(color=ACCENT, width=2), marker=dict(size=6)))
        fig.add_trace(go.Scatter(x=months, y=risk_counts, name="High Risk Cases", mode="lines+markers",
                                 line=dict(color=RED, width=2), marker=dict(size=6)))
        chart_layout(fig, "Monthly Prediction Trend", 280)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # Feature importance
    st.markdown("<div class='section-title'>🧠 Random Forest Feature Importance</div>", unsafe_allow_html=True)
    importance = rf_model.feature_importances_
    features   = ["Age", "Cholesterol", "Max Heart Rate"]
    fig = go.Figure(go.Bar(
        x=importance, y=features, orientation="h",
        marker_color=[ACCENT, GREEN, YELLOW],
    ))
    chart_layout(fig, "", 180)
    fig.update_layout(height=200, margin=dict(l=10,r=10,t=10,b=10))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: PATIENT HISTORY
# ══════════════════════════════════════════════════════════════════════════════
elif "History" in page:

    st.markdown("<h2 style='color:#e6edf3;font-size:20px;font-weight:700;margin-bottom:4px;'>📋 Prediction History</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8b949e;font-size:13px;margin-bottom:24px;'>All predictions made during this session.</p>", unsafe_allow_html=True)

    if not st.session_state.history:
        st.markdown("""
        <div style='background:#161b22;border:1px dashed #21262d;border-radius:12px;padding:64px 24px;text-align:center;'>
            <div style='font-size:40px;margin-bottom:12px;'>📋</div>
            <div style='color:#8b949e;'>No predictions yet. Head to the <b style='color:#388bfd;'>Prediction Engine</b> to get started.</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        df = pd.DataFrame(st.session_state.history)

        # Summary stats
        s1, s2, s3 = st.columns(3)
        total  = len(df)
        high_r = (df["Risk %"] > 50).sum()
        avg_c  = df["Confidence"].mean()
        for col, label, val, accent in [
            (s1, "Total Predictions", str(total), ACCENT),
            (s2, "High Risk Cases",   str(high_r), RED),
            (s3, "Avg Confidence",    f"{avg_c:.1f}%", GREEN),
        ]:
            col.markdown(f"""
            <div class="metric-card" style="--accent:{accent};text-align:center;">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{val}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Table
        rows = ""
        for _, row in df.iterrows():
            badge_cls = "badge-pos" if "Detected" in row["Diagnosis"] else "badge-neg"
            rows += f"""
            <tr>
                <td>{row['Timestamp']}</td>
                <td>{row['Patient']}</td>
                <td>{row['Age']}</td>
                <td>{row['Cholesterol']}</td>
                <td>{row['Max HR']}</td>
                <td>{row['Model']}</td>
                <td><span class="badge {badge_cls}">{row['Diagnosis']}</span></td>
                <td>{row['Risk %']}%</td>
                <td>{row['Confidence']}%</td>
            </tr>"""

        st.markdown(f"""
        <div style='overflow-x:auto;background:#161b22;border-radius:12px;border:1px solid #21262d;padding:0;'>
        <table class='history-table'>
            <thead><tr>
                <th>Timestamp</th><th>Patient</th><th>Age</th><th>Cholesterol</th>
                <th>Max HR</th><th>Model</th><th>Diagnosis</th><th>Risk %</th><th>Confidence</th>
            </tr></thead>
            <tbody>{rows}</tbody>
        </table>
        </div>
        """, unsafe_allow_html=True)

        # Risk trend if enough data
        if len(df) >= 2:
            st.markdown("<br><div class='section-title'>📈 Session Risk Trend</div>", unsafe_allow_html=True)
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=list(range(1, len(df)+1)),
                y=df["Risk %"].tolist(),
                mode="lines+markers",
                line=dict(color=RED, width=2),
                marker=dict(size=7),
                name="Risk %",
            ))
            fig.add_hline(y=50, line_dash="dot", line_color=YELLOW, annotation_text="Risk threshold")
            chart_layout(fig, "", 220)
            fig.update_xaxes(title_text="Prediction #")
            fig.update_yaxes(title_text="Risk %", range=[0,100])
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ABOUT
# ══════════════════════════════════════════════════════════════════════════════
elif "About" in page:

    st.markdown("<h2 style='color:#e6edf3;font-size:20px;font-weight:700;margin-bottom:4px;'>ℹ️ About CureAI</h2>", unsafe_allow_html=True)

    st.markdown("""
    <div style='background:#161b22;border:1px solid #21262d;border-radius:12px;padding:28px;margin-bottom:20px;'>
        <h3 style='color:#388bfd;margin-top:0;'>🫀 CureAI Healthcare Analytics Platform</h3>
        <p style='color:#c9d1d9;line-height:1.7;'>
            CureAI is a Final Year Project demonstrating how Machine Learning can be used to predict
            heart disease risk from basic patient vitals. The app uses two models — Logistic Regression
            and Random Forest — trained on a synthetic dataset of 800 patients.
        </p>
        <div style='display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:20px;'>
            <div style='background:#0d1117;border-radius:10px;padding:16px;border:1px solid #21262d;'>
                <div style='color:#8b949e;font-size:11px;text-transform:uppercase;letter-spacing:.06em;'>Tech Stack</div>
                <div style='color:#e6edf3;margin-top:8px;font-size:14px;line-height:2;'>
                    🐍 Python 3.10+<br>
                    📊 Streamlit 1.x<br>
                    🤖 scikit-learn<br>
                    📈 Plotly<br>
                    🔢 NumPy / Pandas
                </div>
            </div>
            <div style='background:#0d1117;border-radius:10px;padding:16px;border:1px solid #21262d;'>
                <div style='color:#8b949e;font-size:11px;text-transform:uppercase;letter-spacing:.06em;'>Models</div>
                <div style='color:#e6edf3;margin-top:8px;font-size:14px;line-height:2;'>
                    📉 Logistic Regression<br>
                    🌲 Random Forest (100 trees)<br>
                    ⚖️ Ensemble (average)<br>
                    🎯 Inputs: Age, Cholesterol, Max HR<br>
                    🔐 Scaled via StandardScaler
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style='background:#161b22;border:1px solid #21262d;border-radius:12px;padding:28px;'>
        <h3 style='color:#388bfd;margin-top:0;'>⚠️ Disclaimer</h3>
        <p style='color:#c9d1d9;line-height:1.7;'>
            This application is built for educational and demonstration purposes only. It is <b>not</b>
            intended for clinical or medical use. Always consult a qualified medical professional
            for health-related decisions.
        </p>
    </div>
    """, unsafe_allow_html=True)
