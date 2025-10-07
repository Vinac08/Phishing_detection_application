
import os
from pathlib import Path
import streamlit as st

# ---------- Page setup ----------
st.set_page_config(
    page_title="Phishing Email Detector — Home",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------- Load CSS (wrap in <style> tags!) ----------
HERE = Path(__file__).resolve().parent
css_path = HERE / "home_app.css"
if css_path.exists():
    css = css_path.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
else:
    st.warning("home_app.css not found. Create it next to Home.py.")

# ---------- Image helper ----------
def resolve_image(path_like: str) -> Path | None:
    """
    Resolve an image path:
      - if absolute path exists, use it
      - else look relative to ./images/
      - return Path or None if not found
    """
    p = Path(path_like)
    if p.is_file():
        return p

    images_dir = HERE / "images"
    p2 = images_dir / path_like
    if p2.is_file():
        return p2

    # also try only the filename inside ./images, in case a bare name was given
    p3 = images_dir / Path(path_like).name
    if p3.is_file():
        return p3

    return None

def show_image(path_like: str, caption: str | None = None):
    """
    Show an image if found; otherwise render a nice placeholder card with a tiny hint.
    """
    p = resolve_image(path_like)
    if p is not None:
        st.image(str(p), use_container_width=True)
    else:
        # Placeholder “card” using markdown (keeps the same rounded/glass look due to your CSS)
        st.markdown(
            f"""
            <div style="
                width:100%;
                height:230px;
                border-radius:16px;
                border:1px solid rgba(255,255,255,.12);
                background: linear-gradient(135deg, rgba(107,220,255,.12), rgba(160,119,255,.10));
                box-shadow:0 16px 34px rgba(0,0,0,.45);
                display:flex;align-items:center;justify-content:center;
                color:#cbd6e2;">
              <div style="text-align:center;">
                <div style="font-weight:700;margin-bottom:6px;">No image found</div>
                <div style="font-size:12px;opacity:.8;">Tried: <code>{path_like}</code></div>
                <div style="font-size:12px;opacity:.65;">Put a file in <code>./images/</code> or give an absolute path.</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    if caption:
        st.caption(caption)

# ----------image  ----------
LEFT_TOP      = "image2.jpg"  
LEFT_BOTTOM   = "image3.jpg"  
RIGHT_TOP     = "image1.jpg"  
RIGHT_BOTTOM  = "image4.jpg"  

col_left, col_center, col_right = st.columns([1, 2.6, 1], gap="large")

with col_left:
    show_image(LEFT_TOP)
    show_image(LEFT_BOTTOM)

with col_right:
    show_image(RIGHT_TOP)
    show_image(RIGHT_BOTTOM)

with col_center:
    st.markdown('<div class="home-title">🛰️ Phishing Email Detector🛰️</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="home-sub">Spot risky emails quickly with a simple, privacy-respecting tool.</div>',
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.subheader("What is Phishing?")
        st.write(
    "Phishing is an online scam where attackers impersonate trusted people or brands to trick you into sharing sensitive information. "
  "These messages often use urgency (“your account will be suspended”) and link to look-alike websites. "
    "Always verify the sender and open the site directly instead of clicking links in the message."
)
        st.subheader(" Why this tool?")
        st.markdown(
    "- **Actionable risk score (%)** to help you decide quickly and confidently.\n"
    "- **Plain-language explanations** highlighting factors like urgency cues, domain mismatches, and attachment risks.\n"
    "- **Transparent by design**: combines straightforward rules with an optional ML model to balance accuracy and clarity."
)
        st.subheader(" How it works ")
        st.markdown(
        "1. **Paste the complete email** — include `From:`, `Subject:`, the full body, and any links.\n"
    "2. Click **Analyze Email** to run our checks.\n"
    "3. Review the **risk score** and **key indicators** (e.g., urgency language, domain mismatch, attachment risk) to decide next steps."
)
        st.subheader("Privacy")
        st.write(
             "We only use what you paste to generate the current analysis and don’t keep it afterward. "
    "We don’t embed tracking pixels or share your data with third parties, and we don’t store emails, "
    "logs, or IP addresses beyond runtime."     )

        st.markdown('<div class="cta-row">', unsafe_allow_html=True)
        try:
         st.page_link("pages/2_Email_Safety_Checker.py", label="🚀 Try it now")
        except Exception:
           if st.button("🚀 Try it now"):
            try:
                st.switch_page("pages/2_Email_Safety_Checker.py")
            except Exception:
                st.warning("Create the checker at `pages/2_Email_Safety_Checker.py`.")
st.markdown("</div>", unsafe_allow_html=True)
