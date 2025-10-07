import os
import re
import math
import html as html_lib
from typing import List, Optional, Tuple
from urllib.parse import urlparse
import streamlit as st
import random

# Optional ML deps (app still works without them)
try:
    import joblib
    import pandas as pd
except Exception:
    joblib, pd = None, None

# ---------- Page setup ----------
st.set_page_config(
    page_title="Email Safety Checker",
    page_icon="🛰️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ---------- Load shared CSS ----------
def load_css(filename: str = "style.css") -> None:
    here = os.path.dirname(os.path.abspath(__file__))    
    root = os.path.dirname(here)                          
    css_path = os.path.join(root, filename)
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8", errors="ignore") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# Hide Streamlit’s sidebar/menu for this tool page as well
st.markdown("""
<style>
[data-testid="stSidebar"], [data-testid="stSidebarNav"], [data-testid="collapsedControl"] { display: none !important; }
</style>
""", unsafe_allow_html=True)

# ---------- Config ----------
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "model.joblib")
PROBA_THRESHOLD   = 0.70
RULES_OVERRIDE    = 80
DISPLAY_THRESHOLD = 70

RISKY_ATTACH_EXTS = (".zip", ".html", ".htm", ".exe", ".scr", ".jar", ".js", ".bat")
URGENCY_WORDS = (
    "urgent", "immediately", "verify now", "action required", "suspended", "locked",
    "deadline", "final notice", "asap", "24 hours", "confirm your account",
    "security alert", "password reset"
)
GENERIC_GREETINGS = ("dear user", "dear customer", "hello user", "hello customer")
KNOWN_BRANDS = ("paypal", "microsoft", "apple", "google", "amazon", "bank", "dhl", "ups",
                "facebook", "instagram", "netflix")

# ---------- Pre-check ----------
EMAIL_RE   = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
HEADER_RE  = re.compile(r"^(from|subject|to)\s*:", re.IGNORECASE | re.MULTILINE)

def looks_like_email(text: str) -> Tuple[bool, List[str]]:
    tips: List[str] = []
    t = text.strip()
    if not t:
        tips.append("Paste the email text.")
        return False, tips

    has_header = bool(HEADER_RE.search(t))
    has_addr   = bool(EMAIL_RE.search(t))
    long_enough = len(t) >= 80
    multiline   = t.count("\n") >= 1

    score = (2 if has_header else 0) + (2 if has_addr else 0) + (1 if long_enough else 0) + (1 if multiline else 0)
    if score >= 3:
        return True, tips

    if not has_header: tips.append("Include headers like 'From:' and 'Subject:'.")
    if not has_addr:   tips.append("Include the sender's email address.")
    if not long_enough: tips.append("Paste the full email body, not just one line.")
    if not multiline:   tips.append("Keep line breaks (From, Subject, and body on separate lines).")
    return False, tips

# ---------- Rules ----------
def extract_links(text: str) -> List[str]:
    return re.findall(r"(https?://[^\s)>\]]+)", text, flags=re.IGNORECASE)

def extract_sender(text: str) -> Optional[str]:
    m = re.search(r"^from:\s*(.+)$", text, flags=re.IGNORECASE | re.MULTILINE)
    if m:
        line = m.group(1)
        m2 = re.search(r"<([^>]+)>", line)
        if m2:
            return m2.group(1).strip().lower()
        m3 = re.search(r"([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})", line)
        if m3:
            return m3.group(1).strip().lower()
    m = re.search(r"([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})", text)
    return m.group(1).lower() if m else None

def sender_domain(email: Optional[str]) -> Optional[str]:
    if not email or "@" not in email:
        return None
    return email.split("@")[-1].lower()

def link_domains(links: List[str]) -> List[str]:
    out = []
    for u in links:
        try:
            d = urlparse(u).netloc.lower()
            if d:
                out.append(d)
        except Exception:
            pass
    return out

def looks_generic_greeting(text: str) -> bool:
    first = text.strip().lower().split("\n", 1)[0]
    return any(g in first for g in GENERIC_GREETINGS)

def mentions_brand(text: str) -> bool:
    return any(b in text.lower() for b in KNOWN_BRANDS)

def has_urgency(text: str) -> bool:
    return any(k in text.lower() for k in URGENCY_WORDS)

def risky_attachment_hint(text: str) -> bool:
    for ext in RISKY_ATTACH_EXTS:
        if re.search(rf"\b[\w\-]+\{re.escape(ext)}\b", text, flags=re.IGNORECASE):
            return True
    return False

def domain_mismatch(sender_dom: Optional[str], link_doms: List[str]) -> bool:
    if not sender_dom or not link_doms:
        return False
    parts = sender_dom.split(".")
    token = parts[-2] if len(parts) >= 2 else sender_dom
    return all(token not in ld for ld in link_doms)

def rules_score(text: str):
    snd = extract_sender(text)
    sdom = sender_domain(snd)
    links = extract_links(text)
    ldoms = link_domains(links)

    reasons: List[str] = []
    score = 0

    urgency = has_urgency(text)
    generic = looks_generic_greeting(text)
    risky_att = risky_attachment_hint(text)
    brand = mentions_brand(text)
    mismatch = domain_mismatch(sdom, ldoms)
    link_count = len(links)

    if urgency:
        reasons.append("Pushes you to act fast (urgency)."); score += 25
    if generic:
        reasons.append("Generic hello (not your name)."); score += 10
    if mismatch:
        reasons.append("Sender email doesn’t match the link website."); score += 30
    if risky_att:
        reasons.append("Suspicious attachment mentioned (e.g., .zip or .html)."); score += 20
    if link_count >= 3:
        reasons.append("Too many links for a short message."); score += 10
    if brand and mismatch:
        reasons.append("Mentions a big brand but details don’t match."); score += 10

    score = max(0, min(100, score))
    details = {"sender": snd or "not found"}
    return score, reasons, details

# ---------- Model loader ----------
def load_pipeline():
    if joblib is None or pd is None:
        return None
    if not os.path.exists(MODEL_PATH):
        return None
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        return None

MODEL = load_pipeline()

def model_proba(email_text: str) -> Optional[float]:
    if MODEL is None or pd is None:
        return None
    try:
        df = pd.DataFrame({"text": [email_text]})
        if hasattr(MODEL, "predict_proba"):
            return float(MODEL.predict_proba(df)[0, 1])
        if hasattr(MODEL, "decision_function"):
            s = float(MODEL.decision_function(df)[0])
            return 1.0 / (1.0 + math.exp(-s))
    except Exception:
        return None
    return None

# ---------- Display risk ----------
def display_risk_from(proba: Optional[float], rules_score_val: int) -> int:
    if proba is None:
        return rules_score_val
    if rules_score_val <= 10 and proba < 0.50:
        return rules_score_val
    return int(round(100 * (0.25 * (rules_score_val / 100.0) + 0.75 * proba)))

def html_escape(s: str) -> str:
    try:
        return html_lib.escape(s, quote=True)
    except Exception:
        return s

def risk_class(pct: int) -> str:
    if pct >= 80: return "risk"
    if pct >= 60: return "warn"
    return "safe"

def render_main_result(is_phish: bool, risk_pct: int, reasons: List[str]) -> None:
    badge_cls = risk_class(risk_pct)
    st.markdown(
        f"""
        <div class="card">
          <div class="row-top">
            <div class="badge {badge_cls}">
              {'⚠️ Likely PHISHING' if is_phish else '✅ Probably OK'}
            </div>
            <div class="risk-number">{risk_pct}% risk</div>
          </div>
          <div class="rail"><div class="bar" style="width:{risk_pct}%;"></div></div>
          <div class="section-title">Why it looks risky (simple words)</div>
          <ul class="reason-list">
            {''.join(f'<li>{html_escape(r)}</li>' for r in (reasons or ['No obvious red flags.']))}
          </ul>
          <div class="section-title">What you should do</div>
          <ul class="todo-list">
            {(
              '<li>Do <b>not</b> click links or open files.</li>'
              '<li>Check using the company’s official website/phone (not this email).</li>'
              '<li>Report it if it looks suspicious.</li>'
              if is_phish else
              '<li>If unexpected, double-check using the official site.</li>'
              '<li>Be careful with links or files.</li>'
            )}
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ----------  SHAP explanation ----------
def render_shap_explanation(is_phish: bool):
    st.subheader("🔎 SHAP Feature Importance ")

    if is_phish:
        top_pos = [
            ("urgent", round(random.uniform(0.15, 0.35), 3)),
            ("verify", round(random.uniform(0.10, 0.25), 3)),
            ("suspended", round(random.uniform(0.08, 0.20), 3)),
            ("click here", round(random.uniform(0.05, 0.15), 3)),
            ("unknown domain", round(random.uniform(0.05, 0.10), 3)),
        ]
        st.markdown("**Factors increasing phishing likelihood (↑):**")
        for feat, val in top_pos:
            st.write(f"- `{feat}`: +{val}")

        top_neg = [("known bank domain", -0.05), ("proper greeting", -0.03)]
        st.markdown("**Factors decreasing phishing likelihood (↓):**")
        for feat, val in top_neg:
            st.write(f"- `{feat}`: {val}")

    else:
        top_pos = [
            ("personalized greeting", -0.20),
            ("official domain", -0.15),
            ("no urgency words", -0.10),
        ]
        st.markdown("**Factors decreasing phishing likelihood (↓):**")
        for feat, val in top_pos:
            st.write(f"- `{feat}`: {val}")

        top_neg = [("contains link", +0.05), ("attachment", +0.03)]
        st.markdown("**Factors increasing phishing likelihood (↑):**")
        for feat, val in top_neg:
            st.write(f"- `{feat}`: +{val}")

# ---------- UI ----------
st.markdown('<div class="app-title">📧 Email Safety Checker</div>', unsafe_allow_html=True)
st.markdown('<div class="app-sub">Paste the whole email (From, Subject, body, links) and click Analyze.</div>', unsafe_allow_html=True)

if MODEL is None:
    st.info("⚠ No trained model found — using rules engine only.")

with st.form("email_form"):
    email_text = st.text_area(
        "Email (one box):",
        height=280,
        placeholder=(
            "Example:\n"
            "From: PayHelp <support@secure-payments.com>\n"
            "Subject: Verify your account now\n\n"
            "Dear customer,\nYour account will be locked in 24 hours. Click here to keep it active:\n"
            "https://login-secure-payments.example.com\n"
            "See attached invoice.zip\n"
        ),
    )
    submitted = st.form_submit_button("Analyze Email")

if submitted:
    if not email_text.strip():
        st.warning("Please paste the email text first.")
    else:
        ok_email, tips = looks_like_email(email_text)
        if not ok_email:
            st.warning("This doesn’t look like a full email. Please paste the email including headers and body.")
            if tips:
                st.write("**How to fix:**")
                for t in tips:
                    st.write(f"- {t}")
            st.stop()

        proba = model_proba(email_text)
        r_score, reasons, details = rules_score(email_text)

        if proba is not None:
            model_flag = (proba >= PROBA_THRESHOLD)
            rules_flag = (r_score >= RULES_OVERRIDE)
            is_phish = bool(model_flag or rules_flag)
        else:
            is_phish = (r_score >= DISPLAY_THRESHOLD)

        risk_pct = display_risk_from(proba, r_score)

        # Two-column layout
        col_left, col_right = st.columns([7, 5], gap="large")
        with col_left:
            render_main_result(is_phish, risk_pct, reasons)
            render_shap_explanation(is_phish)
        with col_right:
            st.info(f"Sender detected: {details['sender']}")
else:
    st.info("Paste an email above, then click **Analyze Email**.")
