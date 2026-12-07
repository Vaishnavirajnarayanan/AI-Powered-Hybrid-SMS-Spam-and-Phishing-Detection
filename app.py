import streamlit as st
import joblib
import numpy as np
from utils.heuristics import get_technical_features
import hashlib
from datetime import datetime, timedelta
import html
import os
import sys
import subprocess

st.set_page_config(
    page_title="Hybrid SMS Sentinel",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------- SESSION STATE ----------------
if "message_log" not in st.session_state:
    st.session_state.message_log = []

if "scan_history" not in st.session_state:
    st.session_state.scan_history = []

# ---------------- MODEL LOADING ----------------
@st.cache_resource
def load_models():
    """Load compatible model artifacts and repair stale pickles automatically."""
    model_path = "models/xgboost_model.pkl"
    tfidf_path = "models/tfidf_vectorizer.pkl"

    def load_pair():
        return joblib.load(model_path), joblib.load(tfidf_path)

    try:
        model, tfidf = load_pair()
        fitted = hasattr(tfidf, "vocabulary_") and hasattr(tfidf, "idf_")
        compatible = False
        if fitted:
            try:
                feature_count = tfidf.transform(["compatibility check"]).shape[1]
                compatible = feature_count + 8 == getattr(model, "n_features_in_", -1)
            except Exception:
                compatible = False

        if fitted and compatible:
            return model, tfidf

        # Repair an old/unfitted/incompatible TF-IDF pickle by retraining both.
        train_script = os.path.join(os.path.dirname(__file__), "train_model.py")
        subprocess.run([sys.executable, train_script], check=True, cwd=os.path.dirname(__file__))
        return load_pair()
    except (FileNotFoundError, subprocess.CalledProcessError, ValueError, EOFError):
        return None, None

model, tfidf = load_models()

# ---------------- HELPERS ----------------
def get_message_hash(text):
    return hashlib.md5(text.encode()).hexdigest()


def check_frequency(message):
    now = datetime.now()
    message_hash = get_message_hash(message)

    st.session_state.message_log = [
        entry for entry in st.session_state.message_log
        if now - entry["time"] < timedelta(minutes=5)
    ]

    count = sum(
        1 for entry in st.session_state.message_log
        if entry["hash"] == message_hash
    ) + 1

    st.session_state.message_log.append({"hash": message_hash, "time": now})
    return count


def add_history(message, result, confidence):
    st.session_state.scan_history.insert(0, {
        "time": datetime.now().strftime("%d %b %Y, %H:%M"),
        "message": message,
        "result": result,
        "confidence": confidence,
    })
    st.session_state.scan_history = st.session_state.scan_history[:8]


def risk_badge(label, value, kind="neutral"):
    return f'<span class="badge {kind}">{html.escape(str(value))}</span>'


# ---------------- CSS ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f5f8fc;
    color: #12244a;
}

.block-container {
    max-width: 1450px;
    padding-top: 1.2rem;
    padding-bottom: 2rem;
}

/* Header */
.header {
    background: linear-gradient(100deg, #062b68 0%, #0b4a9b 58%, #06356f 100%);
    border-radius: 18px;
    padding: 20px 30px;
    color: white;
    box-shadow: 0 10px 28px rgba(8, 55, 115, .18);
    margin-bottom: 22px;
}
.header-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
}
.brand {
    display: flex;
    align-items: center;
    gap: 15px;
}
.shield {
    width: 58px;
    height: 58px;
    border-radius: 16px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 35px;
    background: rgba(38, 161, 255, .18);
    border: 1px solid rgba(133, 211, 255, .35);
}
.brand-title {
    font-size: 31px;
    font-weight: 800;
    line-height: 1.1;
}
.brand-subtitle {
    margin-top: 5px;
    color: #91d7ff;
    font-size: 15px;
}
.status {
    border: 1px solid rgba(70, 238, 165, .45);
    background: rgba(0, 30, 65, .35);
    color: #59e8ae;
    border-radius: 999px;
    padding: 9px 15px;
    font-size: 13px;
    font-weight: 700;
    white-space: nowrap;
}
.tagline {
    text-align: right;
    color: #d9eaff;
    font-size: 13px;
    margin-top: 8px;
    font-style: italic;
}

/* Cards */
.card {
    background: white;
    border: 1px solid #dbe6f3;
    border-radius: 17px;
    padding: 22px;
    box-shadow: 0 8px 24px rgba(21, 55, 96, .07);
}
.card-title {
    font-size: 20px;
    font-weight: 800;
    color: #112b5a;
    margin-bottom: 3px;
}
.card-subtitle {
    font-size: 13px;
    color: #607392;
    margin-bottom: 17px;
}
.icon-box {
    width: 44px;
    height: 44px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 13px;
    background: #e8f2ff;
    font-size: 24px;
    margin-bottom: 11px;
}

/* Input */
.input-heading {
    background: white;
    border: 1px solid #dbe6f3;
    border-radius: 17px 17px 0 0;
    padding: 22px 22px 4px;
    box-shadow: 0 8px 24px rgba(21, 55, 96, .04);
    display: flex;
    align-items: center;
    gap: 13px;
}
.input-heading .icon-box {
    margin-bottom: 0;
    flex: 0 0 auto;
}
textarea {
    border-radius: 12px !important;
}
div[data-testid="stTextArea"] textarea {
    background: #f7faff !important;
    border: 1px solid #c9dbef !important;
    color: #172b4d !important;
    font-size: 15px !important;
}
div[data-testid="stTextArea"] textarea:focus {
    border: 2px solid #208cff !important;
    box-shadow: 0 0 0 3px rgba(32, 140, 255, .10) !important;
}
.scan-button button {
    background: linear-gradient(135deg, #087cf2, #1362d7) !important;
    color: white !important;
    border: none !important;
    border-radius: 11px !important;
    font-weight: 800 !important;
    height: 46px !important;
    box-shadow: 0 8px 18px rgba(15, 111, 224, .23);
}
.scan-button button:hover {
    transform: translateY(-1px);
}

/* Result */
.result {
    border-radius: 16px;
    padding: 19px 24px;
    margin: 0 0 20px 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
}
.result.spam {
    background: linear-gradient(100deg, #fff0f1, #fff8f8);
    border: 1px solid #ffbfc5;
    color: #d8212d;
}
.result.safe {
    background: linear-gradient(100deg, #ecfff7, #f8fffc);
    border: 1px solid #a8e7cb;
    color: #00875a;
}
.result-left {
    display: flex;
    align-items: center;
    gap: 16px;
}
.result-icon {
    width: 52px;
    height: 52px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 27px;
    font-weight: 800;
}
.spam .result-icon { background: #ffe0e2; }
.safe .result-icon { background: #d7f8e9; }
.result-title {
    font-size: 25px;
    font-weight: 800;
}
.result-desc {
    font-size: 14px;
    margin-top: 3px;
}
.confidence {
    padding-left: 25px;
    border-left: 1px solid currentColor;
    min-width: 175px;
}
.conf-label { font-size: 13px; }
.conf-value { font-size: 31px; font-weight: 800; margin-top: 1px; }

/* Metric rows */
.metric-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    min-height: 47px;
    border-bottom: 1px solid #e6edf6;
    gap: 15px;
}
.metric-row:last-child { border-bottom: none; }
.metric-name {
    color: #213a65;
    font-size: 14px;
}
.metric-value {
    color: #1265d7;
    font-size: 14px;
    font-weight: 700;
    text-align: right;
}
.badge {
    display: inline-block;
    min-width: 86px;
    text-align: center;
    border-radius: 999px;
    padding: 6px 10px;
    font-size: 12px;
    font-weight: 700;
}
.badge.good { background: #d7f7e9; color: #08784f; }
.badge.warn { background: #fff0c9; color: #9b6200; }
.badge.bad { background: #ffe0e3; color: #d51f2d; }
.badge.neutral { background: #e8eef6; color: #355274; }

/* History */
.history-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    overflow: hidden;
    border: 1px solid #dce7f4;
    border-radius: 12px;
}
.history-table th {
    background: #eaf3ff;
    color: #183663;
    font-size: 12px;
    padding: 11px 13px;
    text-align: left;
}
.history-table td {
    border-top: 1px solid #e6edf6;
    padding: 11px 13px;
    font-size: 13px;
    color: #30496e;
}
.history-table td:first-child { white-space: nowrap; }
.history-table tr:hover td { background: #f8fbff; }
.history-empty {
    text-align: center;
    color: #6f809c;
    padding: 18px;
    font-size: 13px;
    background: #fbfdff;
    border: 1px dashed #ccdbea;
    border-radius: 11px;
}

.footer {
    text-align: center;
    color: #6b7d98;
    font-size: 12px;
    padding: 20px 0 0;
}

@media (max-width: 800px) {
    .header-row { flex-direction: column; align-items: flex-start; }
    .tagline { text-align: left; }
    .result { flex-direction: column; align-items: flex-start; }
    .confidence { border-left: none; border-top: 1px solid currentColor; padding: 12px 0 0; width: 100%; }
    .brand-title { font-size: 25px; }
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown("""
<div class="header">
  <div class="header-row">
    <div class="brand">
      <div class="shield">🛡️</div>
      <div>
        <div class="brand-title">Hybrid SMS Sentinel</div>
        <div class="brand-subtitle">AI-Powered SMS Spam &amp; Phishing Detection</div>
      </div>
    </div>
    <div>
      <div class="status">●&nbsp; System Online</div>
      <div class="tagline">“Safer Messages. A More Secure Tomorrow.”</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

if model is None:
    st.error("⚠️ Train model first using train_model.py")
    st.stop()

# ---------------- SMS INPUT ----------------
st.markdown("""
<div class="input-heading">
  <div class="icon-box">💬</div>
  <div>
    <div class="card-title">Enter SMS Message</div>
    <div class="card-subtitle">Paste or type the SMS message you want to scan for spam or phishing.</div>
  </div>
</div>
""", unsafe_allow_html=True)

message = st.text_area(
    "",
    height=120,
    max_chars=1000,
    placeholder="Type your message here...",
    label_visibility="collapsed",
)

c1, c2, c3 = st.columns([1, 1, 3])
with c1:
    st.markdown('<div class="scan-button">', unsafe_allow_html=True)
    scan_clicked = st.button("🔍  Scan Message", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
# ---------------- ANALYSIS ----------------
if scan_clicked:
    if not message.strip():
        st.warning("Please enter text to analyze.")
    else:
        tech = get_technical_features(message)
        try:
            text_vec = tfidf.transform([message]).toarray()
        except Exception:
            st.error("The TF-IDF model is not fitted. Please restart Streamlit so the model can be repaired automatically.")
            st.stop()

        math_features = np.array([[
            tech["entropy"],
            tech["digit_count"],
            tech["has_url"],
            tech["length"],
            tech["risky_tld"],
            tech["phish_score"],
            tech["symbol_ratio"],
            tech["impersonation_score"],
        ]])

        X_final = np.hstack((text_vec, math_features))
        prediction = model.predict(X_final)
        probability = float(model.predict_proba(X_final)[0][1])

        frequency_count = check_frequency(message)
        behavior_flag = frequency_count >= 3
        ai_flag = prediction[0] == 1
        sensor_flag = tech["risky_tld"] == 1 or tech["phish_score"] >= 1

        if behavior_flag:
            result = "Spam"
            result_title = "SPAM DETECTED"
            result_desc = "High-frequency pattern detected in the message."
            confidence = probability
            result_class = "spam"
            result_icon = "!"
        elif ai_flag or sensor_flag:
            result = "Spam"
            result_title = "SPAM DETECTED"
            result_desc = "This message is likely to be spam or phishing."
            confidence = probability
            result_class = "spam"
            result_icon = "!"
        else:
            result = "Safe"
            result_title = "MESSAGE IS SAFE"
            result_desc = "No significant spam or phishing indicators were detected."
            confidence = 1 - probability
            result_class = "safe"
            result_icon = "✓"

        add_history(message, result, confidence)

        # Result banner
        st.markdown(f"""
        <div class="result {result_class}">
          <div class="result-left">
            <div class="result-icon">{result_icon}</div>
            <div>
              <div class="result-title">{result_title}</div>
              <div class="result-desc">{result_desc}</div>
            </div>
          </div>
          <div class="confidence">
            <div class="conf-label">Confidence</div>
            <div class="conf-value">{confidence:.2%}</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ---------------- MESSAGE OVERVIEW + SECURITY INDICATORS ----------------
        col1, col2 = st.columns(2, gap="large")

        word_count = len(message.split())
        symbol_percent = tech["symbol_ratio"] * 100

        with col1:
            st.markdown(f"""
            <div class="card">
              <div class="icon-box">📄</div>
              <div class="card-title">Message Overview</div>
              <div class="card-subtitle">Key statistics about the scanned message.</div>
              <div class="metric-row"><span class="metric-name">Message Length</span><span class="metric-value">{tech['length']} characters</span></div>
              <div class="metric-row"><span class="metric-name">Word Count</span><span class="metric-value">{word_count}</span></div>
              <div class="metric-row"><span class="metric-name">Digit Count</span><span class="metric-value">{tech['digit_count']}</span></div>
              <div class="metric-row"><span class="metric-name">Symbol Ratio</span><span class="metric-value">{symbol_percent:.2f}%</span></div>
              <div class="metric-row"><span class="metric-name">Frequency (5 min window)</span><span class="metric-value">{frequency_count} time{'s' if frequency_count != 1 else ''}</span></div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            entropy_kind = "warn" if tech["entropy"] >= 4 else "good"
            risky_kind = "bad" if tech["risky_tld"] else "good"
            phish_kind = "bad" if tech["phish_score"] >= 1 else "good"
            imp_kind = "bad" if tech["impersonation_score"] >= 2 else "good"
            url_kind = "neutral" if not tech["has_url"] else ("bad" if (tech["risky_tld"] or tech["phish_score"] >= 1 or tech["impersonation_score"] >= 2) else "good")

            url_status = "Detected" if tech["has_url"] else "No"
            url_badge = "bad" if tech["has_url"] and (tech["risky_tld"] or tech["phish_score"] >= 1 or tech["impersonation_score"] >= 2) else ("good" if tech["has_url"] else "neutral")

            st.markdown(f"""
            <div class="card">
              <div class="icon-box">🛡️</div>
              <div class="card-title">Security Indicators</div>
              <div class="card-subtitle">Analysis of security-related features.</div>
              <div class="metric-row"><span class="metric-name">Entropy</span><span>{tech['entropy']:.2f} {risk_badge('', 'Moderate' if entropy_kind == 'warn' else 'Normal', entropy_kind)}</span></div>
              <div class="metric-row"><span class="metric-name">Risky TLD</span><span>{tech['risky_tld']} {risk_badge('', 'Risk Detected' if tech['risky_tld'] else 'No Risk', risky_kind)}</span></div>
              <div class="metric-row"><span class="metric-name">Phishing Score</span><span>{tech['phish_score']} {risk_badge('', 'Detected' if tech['phish_score'] >= 1 else 'No Risk', phish_kind)}</span></div>
              <div class="metric-row"><span class="metric-name">Impersonation Score</span><span>{tech['impersonation_score']} {risk_badge('', 'Detected' if tech['impersonation_score'] >= 2 else 'No Risk', imp_kind)}</span></div>
              <div class="metric-row"><span class="metric-name">URL Detected</span><span>{risk_badge('', url_status, url_badge)}</span></div>
            </div>
            """, unsafe_allow_html=True)

        if tech["final_url"]:
            safe_url = html.escape(tech["final_url"])
            st.markdown(f"""
            <div class="card" style="margin-top:20px;">
              <div class="card-title">🔗 URL Analysis</div>
              <div class="card-subtitle">Final URL destination identified during security analysis.</div>
              <div style="word-break:break-all;color:#24517f;font-size:13px;background:#f5f9fe;border:1px solid #dce8f4;padding:12px;border-radius:10px;">{safe_url}</div>
            </div>
            """, unsafe_allow_html=True)

# ---------------- SCAN HISTORY ----------------
st.markdown('<div style="height:20px"></div>', unsafe_allow_html=True)
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="icon-box">↶</div><div class="card-title">Scan History</div><div class="card-subtitle">Recent messages you have scanned.</div>', unsafe_allow_html=True)

if st.session_state.scan_history:
    rows = []
    for item in st.session_state.scan_history:
        preview = html.escape(item["message"].replace("\n", " "))
        if len(preview) > 62:
            preview = preview[:62] + "..."
        if item["result"] == "Spam":
            result_html = '<span class="badge bad">● Spam</span>'
        else:
            result_html = '<span class="badge good">● Safe</span>'
        rows.append(
            f"<tr><td>{item['time']}</td><td>{preview}</td><td>{result_html}</td><td>{item['confidence']:.2%}</td></tr>"
        )

    st.markdown(f"""
    <table class="history-table">
      <thead><tr><th>Time</th><th>Message (Preview)</th><th>Result</th><th>Confidence</th></tr></thead>
      <tbody>{''.join(rows)}</tbody>
    </table>
    """, unsafe_allow_html=True)
else:
    st.markdown('<div class="history-empty">No scans yet. Your recent scan results will appear here.</div>', unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# ---------------- FOOTER ----------------
st.markdown('<div class="footer">© 2026 Hybrid SMS Sentinel &nbsp;|&nbsp; Built for a Safer Digital World &nbsp;&nbsp; • &nbsp;&nbsp; Privacy &nbsp;|&nbsp; Terms &nbsp;|&nbsp; Stay Safe</div>', unsafe_allow_html=True)
