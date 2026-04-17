"""
app/app.py
──────────
OnchoScan — Cancer Detection System
Premium Medical UI  ·  Light-first with Dark Mode toggle

Sections:
  1. Hero Banner + Theme Toggle + Disclaimer
  2. Navigation (option_menu)
  3. Detect      — Upload + Prediction + Explainability
  4. Model Insights
  5. Report
  6. About + Footer
"""

import sys
import cv2
import numpy as np
import streamlit as st
from pathlib import Path
from PIL import Image as PILImage

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent   # CancerDetection/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from predict import (
    load_model, preprocess_image, predict,
    validate_image as validate_image_format, THRESHOLD,
)
from validator import validate_image as ai_validate_image
from model.gradcam import generate_gradcam
from streamlit_option_menu import option_menu

# ── Constants ─────────────────────────────────────────────────────────────────
OUTPUTS_DIR     = ROOT / "outputs"
TEST_IMAGES_DIR = ROOT / "test_images"

MODEL_OPTIONS = {
    "Phase-1 (Base)":        str(OUTPUTS_DIR / "best_model.h5"),
    "Phase-2 (Fine-tuned)":  str(OUTPUTS_DIR / "best_model_finetuned.h5"),
}

METRICS = {
    "accuracy":  "73.70%",
    "precision": "73.01%",
    "recall":    "75.20%",
}

# ─────────────────────────────────────────────────────────────────────────────
# Page config  (MUST be the very first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="OnchoScan — Cancer Detection System",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ─────────────────────────────────────────────────────────────────────────────
# Theme CSS Generator
# ─────────────────────────────────────────────────────────────────────────────
def get_theme_css(theme: str) -> str:
    """Return full CSS string for the given 'light' or 'dark' theme."""

    if theme == "dark":
        vars_css = """
        :root {
            --bg:             #0a101f;
            --bg-alt:         #111827;
            --surface:        #1a2235;
            --surface-alt:    #1e2a3a;
            --accent:         #3b82f6;
            --accent-2:       #0ea5e9;
            --accent-grad:    linear-gradient(135deg, #3b82f6, #0ea5e9);
            --danger:         #ef4444;
            --danger-light:   rgba(239,68,68,0.12);
            --safe:           #10b981;
            --safe-light:     rgba(16,185,129,0.12);
            --warn:           #f59e0b;
            --warn-light:     rgba(245,158,11,0.12);
            --text:           #f1f5f9;
            --text-2:         #94a3b8;
            --text-3:         #64748b;
            --border:         rgba(255,255,255,0.08);
            --border-strong:  rgba(255,255,255,0.16);
            --shadow:         rgba(0,0,0,0.40);
            --shadow-accent:  rgba(59,130,246,0.18);
            --card-glow:      rgba(59,130,246,0.05);
        }
        """
    else:
        vars_css = """
        :root {
            --bg:             #f0f4ff;
            --bg-alt:         #e8eeff;
            --surface:        #ffffff;
            --surface-alt:    #f8faff;
            --accent:         #2563eb;
            --accent-2:       #0891b2;
            --accent-grad:    linear-gradient(135deg, #2563eb, #0891b2);
            --danger:         #dc2626;
            --danger-light:   rgba(220,38,38,0.08);
            --safe:           #059669;
            --safe-light:     rgba(5,150,105,0.08);
            --warn:           #d97706;
            --warn-light:     rgba(217,119,6,0.08);
            --text:           #0f172a;
            --text-2:         #475569;
            --text-3:         #94a3b8;
            --border:         #e2e8f0;
            --border-strong:  #cbd5e1;
            --shadow:         rgba(15,23,42,0.08);
            --shadow-accent:  rgba(37,99,235,0.12);
            --card-glow:      rgba(37,99,235,0.04);
        }
        """

    base_css = r"""
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');

    /* ── Base reset ── */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif !important;
        background-color: var(--bg) !important;
        color: var(--text) !important;
        transition: background-color 0.3s ease, color 0.3s ease;
    }
    .stApp                          { background-color: var(--bg) !important; }
    [data-testid="stHeader"]        { background: var(--bg) !important; box-shadow: none !important; }
    [data-testid="stToolbar"]       { display: none !important; }
    [data-testid="stDecoration"]    { display: none !important; }
    footer                          { display: none !important; }
    #MainMenu                       { visibility: hidden !important; }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar             { width: 5px; height: 5px; }
    ::-webkit-scrollbar-track       { background: var(--bg); }
    ::-webkit-scrollbar-thumb       { background: var(--accent); border-radius: 999px; }

    /* ── Keyframes ── */
    @keyframes fadeUp {
        from { opacity: 0; transform: translateY(16px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    @keyframes fadeIn  { from { opacity: 0; } to { opacity: 1; } }
    @keyframes fillBar { from { width: 0%; } }
    @keyframes float {
        0%, 100% { transform: translateY(0px); }
        50%       { transform: translateY(-5px); }
    }

    /* ── Hero Banner ── */
    .hero-banner {
        background: var(--accent-grad);
        border-radius: 20px;
        padding: 34px 40px 28px;
        margin-bottom: 20px;
        position: relative;
        overflow: hidden;
        animation: fadeUp 0.5s ease forwards;
    }
    .hero-banner::before {
        content: '';
        position: absolute;
        top: -40%; right: -8%;
        width: 380px; height: 380px;
        background: radial-gradient(circle, rgba(255,255,255,0.13) 0%, transparent 70%);
        border-radius: 50%;
        pointer-events: none;
    }
    .hero-banner::after {
        content: '';
        position: absolute;
        bottom: -50%; left: 30%;
        width: 260px; height: 260px;
        background: radial-gradient(circle, rgba(255,255,255,0.07) 0%, transparent 70%);
        border-radius: 50%;
        pointer-events: none;
    }
    .hero-title {
        font-family: 'DM Sans', sans-serif;
        font-size: 2.1rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0 0 5px 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        color: rgba(255,255,255,0.82);
        font-size: 0.95rem;
        margin: 0 0 22px 0;
    }
    .hero-stats   { display: flex; gap: 10px; flex-wrap: wrap; }
    .hero-stat {
        background: rgba(255,255,255,0.16);
        border: 1px solid rgba(255,255,255,0.28);
        border-radius: 999px;
        padding: 5px 15px;
        color: #fff;
        font-size: 0.80rem;
        font-weight: 500;
        display: inline-flex;
        align-items: center;
        gap: 5px;
    }

    /* ── Disclaimer ── */
    .disclaimer-wrap {
        background: var(--warn-light);
        border: 1px solid var(--warn);
        border-left: 4px solid var(--warn);
        border-radius: 10px;
        padding: 11px 16px;
        margin-bottom: 20px;
        font-size: 0.865rem;
        color: var(--text);
        animation: fadeIn 0.7s ease forwards;
    }

    /* ── Section typography ── */
    .section-eyebrow {
        font-size: 0.70rem;
        font-weight: 600;
        letter-spacing: 0.12em;
        color: var(--accent);
        text-transform: uppercase;
        margin: 0 0 5px 0;
        display: flex;
        align-items: center;
        gap: 7px;
    }
    .section-eyebrow::before {
        content: '';
        display: inline-block;
        width: 3px; height: 13px;
        background: var(--accent-grad);
        border-radius: 999px;
        flex-shrink: 0;
    }
    .section-title {
        font-family: 'DM Sans', sans-serif;
        font-size: 1.30rem;
        font-weight: 700;
        color: var(--text);
        margin: 0 0 3px 0;
    }
    .section-desc { font-size: 0.83rem; color: var(--text-2); margin: 0 0 16px 0; }

    /* ── Generic card ── */
    .med-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 22px;
        box-shadow: 0 4px 20px var(--shadow);
        margin-bottom: 14px;
        animation: fadeUp 0.45s ease forwards;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .med-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 28px var(--shadow-accent);
    }

    /* ── Image frame ── */
    .img-frame {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 10px;
        box-shadow: 0 2px 14px var(--shadow);
        animation: fadeUp 0.5s ease forwards;
    }
    .img-caption {
        text-align: center;
        font-size: 0.78rem;
        color: var(--text-2);
        margin-top: 6px;
        font-style: italic;
    }

    /* ── Result banner ── */
    .result-banner {
        border-radius: 14px;
        padding: 18px 20px;
        margin-bottom: 12px;
        animation: fadeUp 0.4s ease forwards;
    }
    .result-cancer    { background: var(--danger-light); border: 1px solid var(--danger);  border-left: 5px solid var(--danger); }
    .result-safe      { background: var(--safe-light);   border: 1px solid var(--safe);    border-left: 5px solid var(--safe); }
    .result-uncertain { background: var(--warn-light);   border: 1px solid var(--warn);    border-left: 5px solid var(--warn); }
    .result-title {
        font-family: 'DM Sans', sans-serif;
        font-size: 1.4rem; font-weight: 700;
        margin: 0 0 3px 0;
    }
    .result-cancer    .result-title { color: var(--danger); }
    .result-safe      .result-title { color: var(--safe); }
    .result-uncertain .result-title { color: var(--warn); }
    .result-sub { font-size: 0.82rem; color: var(--text-2); margin: 0; }

    /* ── Probability grid ── */
    .prob-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 10px;
        margin: 14px 0;
    }
    .prob-box {
        background: var(--surface-alt);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 14px 10px;
        text-align: center;
        transition: transform 0.2s;
        animation: fadeUp 0.5s ease forwards;
    }
    .prob-box:hover { transform: translateY(-2px); }
    .prob-label {
        font-size: 0.68rem;
        font-weight: 600;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        color: var(--text-3);
        margin-bottom: 6px;
    }
    .prob-number {
        font-family: 'JetBrains Mono', monospace;
        font-size: 2.2rem;
        font-weight: 600;
        line-height: 1;
    }
    .prob-cancer { color: var(--danger); }
    .prob-safe   { color: var(--safe); }

    /* ── Animated dual bar ── */
    .bar-track {
        height: 13px;
        border-radius: 999px;
        background: var(--safe-light);
        border: 1px solid var(--border);
        overflow: hidden;
        position: relative;
        margin: 6px 0 3px;
    }
    .bar-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, var(--danger), #f87171);
        position: absolute;
        left: 0; top: 0;
        animation: fillBar 1.2s cubic-bezier(.4,0,.2,1) forwards;
    }
    .bar-labels {
        display: flex;
        justify-content: space-between;
        font-size: 0.70rem;
        color: var(--text-3);
        margin-top: 3px;
    }

    /* ── Badges ── */
    .badge {
        display: inline-flex; align-items: center; gap: 5px;
        padding: 4px 12px; border-radius: 999px;
        font-size: 0.77rem; font-weight: 600; letter-spacing: 0.02em;
    }
    .badge-danger { background: var(--danger-light); color: var(--danger); border: 1px solid var(--danger); }
    .badge-safe   { background: var(--safe-light);   color: var(--safe);   border: 1px solid var(--safe); }
    .badge-warn   { background: var(--warn-light);   color: var(--warn);   border: 1px solid var(--warn); }
    .badge-info   { background: rgba(37,99,235,0.10); color: var(--accent); border: 1px solid var(--accent); }

    /* ── Validation badge ── */
    .val-badge {
        display: inline-flex; align-items: center; gap: 6px;
        border-radius: 999px; padding: 5px 14px;
        font-size: 0.80rem; font-weight: 600;
        margin-bottom: 10px;
        animation: fadeIn 0.4s ease forwards;
    }
    .val-ok   { background: var(--safe-light); color: var(--safe); border: 1px solid var(--safe); }
    .val-skip { background: var(--warn-light); color: var(--warn); border: 1px solid var(--warn); }

    /* ── Metric cards ── */
    .metric-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 14px; }
    .metric-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 2px 12px var(--shadow);
        animation: fadeUp 0.5s ease forwards;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .metric-card:hover { transform: translateY(-2px); box-shadow: 0 6px 20px var(--shadow-accent); }
    .metric-label {
        font-size: 0.70rem; font-weight: 600;
        letter-spacing: 0.08em; text-transform: uppercase;
        color: var(--text-3); margin-bottom: 8px;
    }
    .metric-value {
        font-family: 'DM Sans', sans-serif;
        font-size: 2rem; font-weight: 700; line-height: 1;
    }

    /* ── Info blocks (About) ── */
    .info-block {
        background: var(--surface);
        border: 1px solid var(--border);
        border-left: 4px solid var(--accent);
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
        animation: fadeUp 0.4s ease forwards;
    }
    .info-block h4 {
        font-family: 'DM Sans', sans-serif;
        font-size: 0.95rem; font-weight: 600;
        color: var(--text); margin: 0 0 8px 0;
    }
    .info-block p, .info-block li {
        font-size: 0.86rem; color: var(--text-2);
        line-height: 1.65; margin: 0;
    }
    .info-block ul { padding-left: 18px; margin: 4px 0 0 0; }

    /* ── Footer ── */
    .app-footer {
        text-align: center;
        padding: 18px 0 6px;
        color: var(--text-3);
        font-size: 0.76rem;
        border-top: 1px solid var(--border);
        margin-top: 28px;
    }

    /* ── Empty state ── */
    .empty-state {
        text-align: center;
        padding: 52px 20px;
        color: var(--text-3);
        animation: fadeIn 0.5s ease forwards;
    }
    .empty-state-icon { font-size: 2.8rem; margin-bottom: 10px; opacity: 0.35; }
    .empty-state-title { font-size: 0.95rem; font-weight: 600; color: var(--text-2); }
    .empty-state-sub   { font-size: 0.82rem; margin-top: 5px; }

    /* ── Streamlit widget overrides ── */
    [data-testid="stFileUploaderDropzone"] {
        background-color: var(--surface-alt) !important;
        border: 2px dashed var(--border-strong) !important;
        border-radius: 12px !important;
        transition: border-color 0.2s !important;
    }
    [data-testid="stExpander"] {
        background: var(--surface) !important;
        border: 1px solid var(--border) !important;
        border-radius: 12px !important;
    }
    [data-testid="stExpander"] summary { color: var(--text) !important; }
    .stButton > button {
        border-radius: 10px !important;
        font-weight: 500 !important;
        font-family: 'Inter', sans-serif !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 14px var(--shadow-accent) !important;
    }
    [data-testid="stSelectbox"] > div > div {
        background: var(--surface) !important;
        border: 1px solid var(--border-strong) !important;
        border-radius: 10px !important;
        color: var(--text) !important;
    }
    div[data-testid="stAlert"] { border-radius: 10px !important; }
    [data-testid="stSpinner"] > div { border-top-color: var(--accent) !important; }

    /* nav menu transparency fix */
    nav[data-testid="stHorizontalBlock"],
    .nav-link, ul[class*="nav"],
    div[data-testid="stHorizontalBlock"] > div {
        background-color: transparent !important;
    }
    """

    return f"<style>{vars_css}{base_css}</style>"


# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────
def _init_state():
    defaults = {
        "uploaded_image":    None,
        "prediction_result": None,
        "gradcam_overlay":   None,
        "image_source":      None,
        "pdf_bytes":         None,
        "model_choice":      "Phase-2 (Fine-tuned)",
        "image_validation":  None,
        "uploader_key":      0,
        "theme":             "light",   # NEW — "light" | "dark"
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ─────────────────────────────────────────────────────────────────────────────
# Analysis runner
# ─────────────────────────────────────────────────────────────────────────────
def _run_analysis(pil_image: PILImage.Image, model_path: str):
    """Run predict + Grad-CAM; store results in session_state."""
    with st.spinner("🔬 Analyzing image…"):
        try:
            model      = load_model(model_path)
            arr        = preprocess_image(pil_image)
            result     = predict(model, arr)
            st.session_state["prediction_result"] = result

            overlay_bgr = generate_gradcam(
                image_input=pil_image,
                model=model,
                output_path="",
                alpha=0.4,
            )
            st.session_state["gradcam_overlay"] = overlay_bgr
            st.session_state["pdf_bytes"]       = None

        except Exception as exc:
            st.error(f"❌ Analysis failed: {exc}")
            st.session_state["prediction_result"] = None
            st.session_state["gradcam_overlay"]   = None


# ─────────────────────────────────────────────────────────────────────────────
# Section renderers
# ─────────────────────────────────────────────────────────────────────────────

def render_header():
    """Section 1 — Hero banner + theme toggle + settings + disclaimer."""
    theme  = st.session_state.get("theme", "light")
    toggle_icon  = "🌙" if theme == "light" else "☀️"
    toggle_label = "Dark mode" if theme == "light" else "Light mode"

    # Theme toggle (must be a real Streamlit button, placed above banner)
    col_spacer, col_toggle = st.columns([9, 1])
    with col_toggle:
        if st.button(toggle_icon, key="theme_toggle", help=toggle_label):
            st.session_state["theme"] = "dark" if theme == "light" else "light"
            st.rerun()

    # Hero banner
    st.markdown("""
    <div class="hero-banner">
      <div class="hero-title">🧬 OnchoScan</div>
      <div class="hero-subtitle">
        AI-Powered Cancer Detection &nbsp;·&nbsp; MobileNetV2 &nbsp;·&nbsp; Explainable AI (Grad-CAM)
      </div>
      <div class="hero-stats">
        <span class="hero-stat">📊 277,524 Images</span>
        <span class="hero-stat">🤖 MobileNetV2</span>
        <span class="hero-stat">🎯 73.7% Accuracy</span>
        <span class="hero-stat">🔬 IDC Detection</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Disclaimer
    st.markdown("""
    <div class="disclaimer-wrap">
      ⚠️ <strong>Medical Disclaimer:</strong> This tool is for educational &amp; research purposes only.
      It is <strong>not</strong> a substitute for professional medical advice, diagnosis, or treatment.
      Always consult a qualified healthcare provider.
    </div>
    """, unsafe_allow_html=True)

    # Settings expander
    with st.expander("⚙️ Settings — Model version", expanded=False):
        choice = st.selectbox(
            "Model version",
            options=list(MODEL_OPTIONS.keys()),
            index=list(MODEL_OPTIONS.keys()).index(st.session_state["model_choice"]),
            key="_model_selector",
        )
        if choice != st.session_state["model_choice"]:
            st.session_state["model_choice"]      = choice
            st.session_state["prediction_result"] = None
            st.session_state["gradcam_overlay"]   = None
            st.session_state["pdf_bytes"]         = None
            st.rerun()

        model_path = MODEL_OPTIONS[choice]
        if Path(model_path).exists():
            st.success(f"✅ Model file found: `{Path(model_path).name}`")
        else:
            st.warning(f"⚠️ Model file not found: `{model_path}`")


def render_upload_section() -> bool:
    """Upload card — returns True when an image is ready."""
    st.markdown('<div class="section-eyebrow">Image Input</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Upload Histopathology Image</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-desc">Upload a 96×96 or larger patch-level histopathology image for IDC analysis</div>',
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "📤 Drop your image here or click to browse",
        type=["jpg", "jpeg", "png"],
        key=f"file_uploader_{st.session_state['uploader_key']}",
        help="Upload a 96×96 or larger patch-level histopathology image.",
    )

    if uploaded is not None:
        try:
            pil_img = validate_image_format(uploaded)
            if (
                st.session_state["image_source"] != "upload"
                or st.session_state["uploaded_image"] is None
            ):
                st.session_state["uploaded_image"]    = pil_img
                st.session_state["image_source"]      = "upload"
                st.session_state["prediction_result"] = None
                st.session_state["gradcam_overlay"]   = None
                st.session_state["image_validation"]  = None
        except ValueError as e:
            st.error(f"❌ {e}")
            return False

    # Sample selector
    sample_files = sorted(TEST_IMAGES_DIR.glob("*.png")) + sorted(TEST_IMAGES_DIR.glob("*.jpg"))
    sample_names = ["— select a sample image —"] + [f.name for f in sample_files]

    selected_sample = st.selectbox(
        "🗂️ Or choose from sample images",
        options=sample_names,
        index=0,
        key="sample_selector",
    )

    if selected_sample != "— select a sample image —" and uploaded is None:
        sample_path = TEST_IMAGES_DIR / selected_sample
        if (
            st.session_state["image_source"] != f"sample:{selected_sample}"
            or st.session_state["uploaded_image"] is None
        ):
            st.session_state["uploaded_image"]    = PILImage.open(sample_path).convert("RGB")
            st.session_state["image_source"]      = f"sample:{selected_sample}"
            st.session_state["prediction_result"] = None
            st.session_state["gradcam_overlay"]   = None
            st.session_state["image_validation"]  = None

    # Preview
    if st.session_state["uploaded_image"] is not None:
        st.markdown('<div class="img-frame">', unsafe_allow_html=True)
        st.image(st.session_state["uploaded_image"], caption="Preview", width="stretch")
        st.markdown(
            '<p class="img-caption">Histopathology patch — ready for analysis</p>',
            unsafe_allow_html=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)

        if st.button("🗑️ Clear Image", key="clear_btn"):
            for key in [
                "uploaded_image", "prediction_result", "gradcam_overlay",
                "image_source", "pdf_bytes", "image_validation",
            ]:
                st.session_state[key] = None
            st.session_state["uploader_key"] += 1
            st.rerun()

    return st.session_state["uploaded_image"] is not None


def _result_meta(label: str):
    """Map prediction label → (banner_class, badge_class, dot_icon)."""
    if "Non-Cancer" in label or "Non Cancer" in label:
        return "result-safe", "badge-safe", "🟢"
    elif "Uncertain" in label:
        return "result-uncertain", "badge-warn", "🟡"
    else:
        return "result-cancer", "badge-danger", "🔴"


def render_prediction_card(prediction: dict):
    """Prediction result card."""
    st.markdown('<div class="section-eyebrow">Model Output</div>', unsafe_allow_html=True)

    label      = prediction["label"]
    prob       = prediction["probability"]
    conf_level = prediction["confidence_level"]
    nc_pct     = round((1 - prob) * 100, 1)

    banner_cls, badge_cls, dot = _result_meta(label)
    display_label = label.replace("Model Assessment: ", "")

    # Result banner
    st.markdown(f"""
    <div class="result-banner {banner_cls}">
        <div class="result-title">{dot} {display_label}</div>
        <div class="result-sub">Model Assessment &nbsp;·&nbsp; {conf_level} Confidence</div>
    </div>
    """, unsafe_allow_html=True)

    # Confidence badge
    st.markdown(
        f'<span class="badge {badge_cls}">● {conf_level} Confidence</span>',
        unsafe_allow_html=True,
    )
    st.write("")

    # Probability grid
    st.markdown(f"""
    <div class="prob-grid">
        <div class="prob-box">
            <div class="prob-label">🔴 Cancer Probability</div>
            <div class="prob-number prob-cancer">{prob*100:.1f}%</div>
        </div>
        <div class="prob-box">
            <div class="prob-label">🟢 Non-Cancer Probability</div>
            <div class="prob-number prob-safe">{nc_pct}%</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Animated dual bar
    st.markdown(f"""
    <div>
        <div class="bar-track">
            <div class="bar-fill" style="width:{prob*100:.1f}%;"></div>
        </div>
        <div class="bar-labels">
            <span>← Cancer ({prob*100:.1f}%)</span>
            <span>Non-Cancer ({nc_pct}%) →</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    # Technical details
    with st.expander("🔬 Technical Details"):
        uncertain_low  = THRESHOLD - 0.15
        uncertain_high = THRESHOLD + 0.20
        st.caption(
            f"Decision threshold: **{THRESHOLD:.2f}** (Youden's J statistic on validation set)<br>"
            f"Raw sigmoid output: **{prob:.4f}**<br>"
            f"Likely Cancer: ≥ **{uncertain_high:.2f}** &nbsp;|&nbsp; "
            f"Uncertain: **{uncertain_low:.2f}–{uncertain_high:.2f}** &nbsp;|&nbsp; "
            f"Likely Non-Cancer: &lt; **{uncertain_low:.2f}**",
            unsafe_allow_html=True,
        )
        st.info(
            f"🔴 **Likely Cancer** (≥ {uncertain_high:.2f})  |  "
            f"🟡 **Uncertain** ({uncertain_low:.2f} – {uncertain_high:.2f})  |  "
            f"🟢 **Likely Non-Cancer** (< {uncertain_low:.2f})"
        )


def render_explainability():
    """Grad-CAM explainability — original + heatmap side by side."""
    st.markdown(
        "<hr style='border:none;border-top:1px solid var(--border);margin:24px 0;'>",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-eyebrow">Explainability</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Grad-CAM Visual Explanation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-desc">Red/yellow regions show where the model focused when making its prediction</div>',
        unsafe_allow_html=True,
    )

    pil_img     = st.session_state["uploaded_image"]
    overlay_bgr = st.session_state["gradcam_overlay"]
    overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)

    col1, col2 = st.columns(2, gap="medium")

    with col1:
        st.markdown('<div class="img-frame">', unsafe_allow_html=True)
        st.image(pil_img, caption="Original Image", width="stretch")
        st.markdown('<p class="img-caption">Original Histopathology Patch</p>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="img-frame">', unsafe_allow_html=True)
        st.image(overlay_rgb, caption="Grad-CAM Heatmap", width="stretch")
        st.markdown('<p class="img-caption">Activation heatmap — red/yellow = high attention</p>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Gradient legend
    st.markdown("""
    <div style="display:flex;align-items:center;gap:10px;margin:14px 0 0 0;">
        <span style="font-size:0.78rem;color:var(--text-3);">Low</span>
        <div style="flex:1;height:10px;border-radius:999px;
                    background:linear-gradient(90deg,#1e3a8a,#2563eb,#60a5fa,#fbbf24,#ef4444);"></div>
        <span style="font-size:0.78rem;color:var(--text-3);">High activation</span>
    </div>
    """, unsafe_allow_html=True)


def _section_divider(title: str, subtitle: str = ""):
    """Left-bordered inset section heading."""
    st.markdown(f"""
    <div style="border-left:3px solid var(--accent);padding:7px 0 7px 14px;margin:20px 0 12px;">
        <div style="font-family:'DM Sans',sans-serif;font-weight:600;font-size:0.97rem;
                    color:var(--text);">{title}</div>
        <div style="font-size:0.77rem;color:var(--text-3);">{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)


def render_model_insights():
    """Model Insights tab."""
    st.markdown('<div class="section-eyebrow">Model Insights</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Training Metrics &amp; Performance</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-desc">Validation metrics and diagnostics from both training phases</div>',
        unsafe_allow_html=True,
    )

    _section_divider("Performance Metrics", "Validation set evaluation")
    st.markdown("""
    <div class="metric-grid">
        <div class="metric-card">
            <div class="metric-label">🎯 Accuracy</div>
            <div class="metric-value" style="color:var(--accent);">73.70%</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">📡 Recall (Sensitivity)</div>
            <div class="metric-value" style="color:var(--safe);">75.20%</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">🔍 Precision</div>
            <div class="metric-value" style="color:#8b5cf6;">73.01%</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">⚖️ F1-Score</div>
            <div class="metric-value" style="color:var(--warn);">74.09%</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    _section_divider("Training Curves", "Loss and accuracy over 8 epochs")
    loss_path = OUTPUTS_DIR / "loss.png"
    if loss_path.exists():
        st.markdown('<div class="img-frame">', unsafe_allow_html=True)
        st.image(str(loss_path), caption="Training & Validation Loss", width="stretch")
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.warning("⚠️ `outputs/loss.png` not found.")

    st.info(
        "The loss curve shows binary cross-entropy minimization via gradient descent.  "
        "**W ← W − α · ∇L**"
    )

    with st.expander("📈 Accuracy Curve"):
        acc_path = OUTPUTS_DIR / "accuracy.png"
        if acc_path.exists():
            st.markdown('<div class="img-frame">', unsafe_allow_html=True)
            st.image(str(acc_path), caption="Training & Validation Accuracy", width="stretch")
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.warning("⚠️ `outputs/accuracy.png` not found.")

    _section_divider("Confusion Matrix", "Prediction breakdown on validation set")
    with st.expander("🧩 Confusion Matrix"):
        import matplotlib.pyplot as plt
        try:
            import seaborn as sns
        except ImportError:
            sns = None

        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_alpha(0)
        ax.patch.set_alpha(0)

        tc = '#e2e8f0' if st.session_state.get("theme") == "dark" else '#0f172a'
        ax.tick_params(colors=tc)
        ax.xaxis.label.set_color(tc)
        ax.yaxis.label.set_color(tc)
        ax.title.set_color(tc)
        for spine in ax.spines.values():
            spine.set_edgecolor('#cbd5e1')

        cm = np.array([[14256, 4238], [5512, 16734]])

        if sns:
            sns.heatmap(
                cm, annot=True, fmt='d', cmap='Blues',
                linewidths=0.5, linecolor='#e2e8f0', ax=ax,
                xticklabels=['Non-Cancer', 'Cancer'],
                yticklabels=['Non-Cancer', 'Cancer'],
                cbar_kws={'label': 'Count'},
            )
            cbar = ax.collections[0].colorbar
            cbar.ax.yaxis.set_tick_params(color=tc)
            cbar.ax.yaxis.label.set_color(tc)
            plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color=tc)
        else:
            ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(cm[i, j]), ha="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)

        ax.set_title("Confusion Matrix (Validation Set)", fontsize=10)
        tm = np.arange(2) + (0.5 if sns else 0)
        ax.set_xticks(tm); ax.set_xticklabels(['Non-Cancer', 'Cancer'], fontsize=9)
        ax.set_yticks(tm); ax.set_yticklabels(['Non-Cancer', 'Cancer'], fontsize=9, rotation=90, va='center')
        ax.set_xlabel('Predicted Label', fontsize=9)
        ax.set_ylabel('True Label', fontsize=9)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


def render_report_section():
    """Report tab — PDF generation & download."""
    st.markdown('<div class="section-eyebrow">Report</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Generate PDF Report</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-desc">Download a detailed clinical report of the prediction and Grad-CAM analysis</div>',
        unsafe_allow_html=True,
    )

    pil_img    = st.session_state["uploaded_image"]
    prediction = st.session_state["prediction_result"]
    overlay    = st.session_state["gradcam_overlay"]

    col1, col2 = st.columns([1, 3])

    with col1:
        if st.button("📄 Generate Report", key="gen_report_btn"):
            with st.spinner("Compiling PDF…"):
                try:
                    from report import generate_pdf_report
                    pdf_bytes = generate_pdf_report(
                        image=pil_img,
                        prediction=prediction,
                        heatmap=overlay,
                        metrics=METRICS,
                    )
                    assert isinstance(pdf_bytes, (bytes, bytearray)), "PDF is not bytes"
                    st.session_state["pdf_bytes"] = pdf_bytes
                    st.success("✅ Report ready!")
                except Exception as exc:
                    st.error(f"❌ Could not generate report: {exc}")

    if st.session_state.get("pdf_bytes"):
        with col2:
            st.download_button(
                label="📥 Download PDF Report",
                data=st.session_state["pdf_bytes"],
                file_name="oncoscan_cancer_detection_report.pdf",
                mime="application/pdf",
                key="download_pdf",
            )


def render_info_section():
    """About tab — structured info cards."""
    st.markdown('<div class="section-eyebrow">About</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">About This System</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-desc">Technical methodology, dataset information, and system limitations</div>',
        unsafe_allow_html=True,
    )

    st.markdown("""
    <div class="info-block">
        <h4>🔬 What is IDC?</h4>
        <p>
            <strong>Invasive Ductal Carcinoma (IDC)</strong> is the most common form of breast cancer.
            It originates in the milk ducts and invades surrounding breast tissue. Early detection
            through microscopic histopathology analysis is critical for improving patient outcomes.
            This model classifies 96×96 pixel patches as IDC-positive (cancer) or IDC-negative (non-cancer).
        </p>
    </div>

    <div class="info-block">
        <h4>🤖 How the Model Works</h4>
        <p>The system uses <strong>MobileNetV2</strong>, a lightweight CNN pre-trained on ImageNet.</p>
        <ul>
            <li>Base convolutional layers are <strong>frozen</strong> — universal visual feature extractors</li>
            <li>Custom head: GlobalAveragePooling → Dense 128 → Dropout 0.5 → Dense 1 (sigmoid)</li>
            <li>Phase-2 fine-tunes the final 20 layers at a reduced learning rate for accuracy gains</li>
        </ul>
        <p style="margin-top:8px;">This is <strong>transfer learning</strong> — ImageNet features reused for histopathology.</p>
    </div>

    <div class="info-block">
        <h4>🗃️ Training Method</h4>
        <p>
            Trained using binary cross-entropy loss, the Adam optimiser, early stopping,
            and model checkpointing. Phase-2 fine-tuning unlocked the last 20 MobileNetV2 layers
            with a reduced learning rate for additional accuracy gains.
        </p>
    </div>

    <div class="info-block">
        <h4>📊 Dataset</h4>
        <ul>
            <li><strong>Source:</strong> Kaggle — Breast Histopathology Images (IDC)</li>
            <li><strong>Size:</strong> ~277,524 patches from 162 whole-mount slide images</li>
            <li><strong>Split:</strong> ~70% train / 15% validation / 15% test</li>
        </ul>
    </div>

    <div class="info-block">
        <h4>⚠️ Limitations</h4>
        <ul>
            <li>Patch-level classification only — not whole-slide diagnosis</li>
            <li>Not validated for clinical or diagnostic use</li>
            <li>For educational and research purposes only</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)


def render_footer():
    """App footer."""
    st.markdown("""
    <div class="app-footer">
        OnchoScan &nbsp;·&nbsp; MobileNetV2 &nbsp;·&nbsp; Grad-CAM &nbsp;·&nbsp; Streamlit<br>
        <span style="opacity:0.65;">Not a medical diagnosis tool &nbsp;·&nbsp; For educational &amp; research use only</span>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────
def main():
    _init_state()

    # ── 1. Inject theme CSS ───────────────────────────────────────────────────
    st.markdown(get_theme_css(st.session_state.get("theme", "light")), unsafe_allow_html=True)

    # ── 2. Header ─────────────────────────────────────────────────────────────
    render_header()

    # ── 3. Navigation ─────────────────────────────────────────────────────────
    selected = option_menu(
        menu_title=None,
        options=["Detect", "Model Insights", "Report", "About"],
        icons=["search", "bar-chart-line", "file-earmark-text", "info-circle"],
        orientation="horizontal",
        styles={
            "container": {
                "padding": "4px",
                "background-color": "transparent",
                "border": "1px solid #e2e8f0",
                "border-radius": "12px",
                "margin-bottom": "8px",
            },
            "icon":     {"font-size": "14px"},
            "nav-link": {
                "font-size": "14px",
                "text-align": "center",
                "padding": "10px 20px",
                "border-radius": "8px",
                "background-color": "transparent",
            },
            "nav-link-selected": {
                "background": "linear-gradient(135deg, #2563eb, #0891b2)",
                "color": "white",
                "font-weight": "600",
                "border-radius": "8px",
            },
        },
    )

    # nav transparency fix
    st.markdown("""
    <style>
    nav[data-testid="stHorizontalBlock"],
    .nav-link, ul[class*="nav"],
    div[data-testid="stHorizontalBlock"] > div
        { background-color: transparent !important; }
    </style>
    """, unsafe_allow_html=True)

    # ── 4. Tab content ────────────────────────────────────────────────────────
    if selected == "Detect":
        st.markdown('<div class="section-eyebrow">Detection</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Cancer Detection Analysis</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-desc">Upload a histopathology image to analyze for Invasive Ductal Carcinoma (IDC)</div>',
            unsafe_allow_html=True,
        )

        col_upload, col_pred = st.columns([1, 1], gap="large")

        with col_upload:
            image_ready = render_upload_section()

        # Auto-trigger analysis
        if image_ready and st.session_state["prediction_result"] is None:

            # Step A: AI image validation
            if st.session_state["image_validation"] is None:
                with st.spinner("🔍 Validating image…"):
                    api_key = None
                    try:
                        api_key = st.secrets.get("AI_API_KEY", None)
                    except Exception:
                        pass
                    st.session_state["image_validation"] = ai_validate_image(
                        st.session_state["uploaded_image"], api_key
                    )

            val = st.session_state["image_validation"]

            if val["skipped"]:
                st.warning(f"⚠️ Image validation unavailable — proceeding. ({val['label']})")
            elif not val["is_valid"]:
                with col_pred:
                    st.error(
                        f"❌ Invalid input: **{val['label']}** "
                        f"(confidence {val['confidence']:.0%}).\n\n"
                        "Please upload a **medical histopathology image**."
                    )
                return

            # Step B: ML analysis
            model_path = MODEL_OPTIONS[st.session_state["model_choice"]]
            _run_analysis(st.session_state["uploaded_image"], model_path)

            if st.session_state["prediction_result"] is not None:
                st.session_state["prediction"] = {
                    "cancer_prob": st.session_state["prediction_result"]["probability"],
                    "label":       st.session_state["prediction_result"]["label"],
                    "confidence":  st.session_state["prediction_result"]["confidence_pct"],
                    "image":       st.session_state["uploaded_image"],
                }

        with col_pred:
            val = st.session_state.get("image_validation")
            if val and not val["skipped"] and val["is_valid"]:
                st.markdown(
                    f'<span class="val-badge val-ok">'
                    f'✅ Medical image confirmed &nbsp;·&nbsp; {val["confidence"]:.0%} confidence'
                    f'</span>',
                    unsafe_allow_html=True,
                )
            elif val and val["skipped"]:
                st.markdown(
                    '<span class="val-badge val-skip">⚠️ Validation skipped</span>',
                    unsafe_allow_html=True,
                )

            if st.session_state["prediction_result"] is not None:
                render_prediction_card(st.session_state["prediction_result"])
            elif st.session_state["uploaded_image"] is not None:
                st.info("🔄 Running analysis…")
            else:
                st.markdown("""
                <div class="empty-state">
                    <div class="empty-state-icon">🔬</div>
                    <div class="empty-state-title">No image selected</div>
                    <div class="empty-state-sub">Upload or select a sample image to see the prediction</div>
                </div>
                """, unsafe_allow_html=True)

        # Explainability section
        if (
            st.session_state["prediction_result"] is not None
            and st.session_state["gradcam_overlay"] is not None
        ):
            render_explainability()

    elif selected == "Model Insights":
        render_model_insights()

    elif selected == "Report":
        if st.session_state.get("prediction_result") is None:
            st.markdown("""
            <div class="empty-state">
                <div class="empty-state-icon">📋</div>
                <div class="empty-state-title">No prediction yet</div>
                <div class="empty-state-sub">Go to the Detect tab and upload an image first.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            render_report_section()

    elif selected == "About":
        render_info_section()
        render_footer()


if __name__ == "__main__":
    main()
