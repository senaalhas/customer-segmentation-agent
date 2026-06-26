import streamlit as st
import os
from pathlib import Path
import tempfile
import base64
import pandas as pd
import numpy as np
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")

from graph import build_graph
from agents.business_analyst import ask_question

# ─────────────────────────────────────────────────────────────────────────────
# Design System CSS  (violet / dark-navy — polished, flat-with-soft-shadow)
# ─────────────────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --primary: #6C5CE7;
    --primary-700: #5440D6;
    --primary-500: #7C6FF0;
    --primary-300: #A99BFA;
    --primary-050: #F2EFFD;
    --pink: #F099F0;

    --ink: #181534;
    --ink-2: #56516F;
    --muted: #948FAE;
    --line: #ECEAF4;
    --line-2: #E0DDF0;

    --bg: #F6F5FB;
    --surface: #FFFFFF;
    --surface-2: #FBFAFE;

    --success: #12B886;
    --warning: #F5A524;
    --danger: #F03E3E;
    --info: #3B82F6;

    --r-lg: 18px;
    --r-md: 13px;
    --r-sm: 9px;

    --sh-xs: 0 1px 2px rgba(24,21,52,.05);
    --sh-sm: 0 2px 8px rgba(24,21,52,.06);
    --sh-md: 0 8px 24px rgba(24,21,52,.08);
    --sh-lg: 0 18px 48px rgba(84,64,214,.16);
    --sh-violet: 0 10px 26px rgba(108,92,231,.30);
}

/* ── Global ──────────────────────────────────────────────────────────────── */
html, body, .stApp { font-family: 'Inter', -apple-system, sans-serif !important; }
.stApp { background: var(--bg) !important; }
.block-container {
    padding-top: 2.4rem !important;
    padding-bottom: 4rem !important;
    max-width: 1240px !important;
}
p, li, label { font-family: 'Inter', sans-serif !important; }

h1, h2, h3, h4 { color: var(--ink) !important; letter-spacing: -0.025em !important; }
h1 { font-weight: 800 !important; }
h2 { font-weight: 700 !important; }
h3 { font-weight: 650 !important; }

/* faint ambient blobs in the background */
.stApp::before {
    content: ""; position: fixed; inset: 0; z-index: 0; pointer-events: none;
    background:
      radial-gradient(620px 420px at 88% -4%, rgba(108,92,231,.10), transparent 60%),
      radial-gradient(520px 380px at -6% 6%, rgba(240,153,240,.07), transparent 60%);
}
.block-container, section[data-testid="stSidebar"] { position: relative; z-index: 1; }

/* ── Sidebar ─────────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1B1830 0%, #221D43 60%, #261F4B 100%) !important;
    border-right: 1px solid rgba(255,255,255,.06) !important;
}
section[data-testid="stSidebar"] .block-container { padding-top: 1.6rem !important; }
section[data-testid="stSidebar"], section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span, section[data-testid="stSidebar"] div,
section[data-testid="stSidebar"] label { color: #B7B2D6 !important; }
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 { color: #FFFFFF !important; }
section[data-testid="stSidebar"] hr {
    border: none !important; height: 1px !important;
    background: rgba(255,255,255,.09) !important; margin: 1.3rem 0 !important;
}
.sb-eyebrow {
    font-size: .68rem !important; font-weight: 700 !important; letter-spacing: .12em;
    text-transform: uppercase; color: #8A82B8 !important;
    display: flex; align-items: center; gap: .5rem; margin-bottom: .65rem;
}

/* radio → segmented control (dark) */
section[data-testid="stSidebar"] [role="radiogroup"] { gap: .35rem !important; }
section[data-testid="stSidebar"] [data-baseweb="radio"] > div {
    background: rgba(255,255,255,.05) !important;
    border: 1px solid rgba(255,255,255,.07) !important;
    border-radius: 10px !important; padding: .45rem .6rem !important;
    transition: all .18s ease !important;
}
section[data-testid="stSidebar"] [data-baseweb="radio"] > div:hover {
    background: rgba(255,255,255,.09) !important; border-color: var(--primary-300) !important;
}
section[data-testid="stSidebar"] [aria-checked="true"] [data-baseweb="radio-mark"] {
    fill: var(--primary) !important;
}
section[data-testid="stSidebar"] [aria-checked="true"] > div {
    background: rgba(108,92,231,.22) !important; border-color: var(--primary-500) !important;
}

/* slider → violet */
section[data-testid="stSidebar"] [data-baseweb="slider"] > div > div { background: var(--line) !important; }
section[data-testid="stSidebar"] [data-baseweb="slider"] [role="slider"] {
    background-color: #fff !important; border: 3px solid var(--primary) !important;
    box-shadow: 0 3px 8px rgba(108,92,231,.45) !important;
}

/* ── Buttons ─────────────────────────────────────────────────────────────── */
.stButton > button {
    font-weight: 600 !important; font-size: .92rem !important;
    border-radius: var(--r-md) !important; padding: .62rem 1.4rem !important;
    transition: transform .15s ease, box-shadow .2s ease, background .2s ease !important;
    border: none !important; cursor: pointer !important; letter-spacing: -.01em !important;
}
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, var(--primary) 0%, var(--primary-700) 100%) !important;
    color: #fff !important; box-shadow: var(--sh-violet) !important;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
    transform: translateY(-1px) !important; box-shadow: 0 14px 32px rgba(108,92,231,.42) !important;
}
.stButton > button:not([kind="primary"]):not([data-testid="stBaseButton-primary"]) {
    background: var(--surface) !important; color: var(--ink) !important;
    border: 1px solid var(--line-2) !important; box-shadow: var(--sh-xs) !important;
}
.stButton > button:not([kind="primary"]):not([data-testid="stBaseButton-primary"]):hover {
    border-color: var(--primary-300) !important; color: var(--primary-700) !important;
}

/* sidebar buttons */
section[data-testid="stSidebar"] .stButton > button {
    background: rgba(255,255,255,.07) !important; color: #E7E3F7 !important;
    border: 1px solid rgba(255,255,255,.09) !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"],
section[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, var(--primary), var(--primary-700)) !important;
    color: #fff !important; border: none !important; box-shadow: var(--sh-violet) !important;
}

/* ── Cards (native bordered containers) ──────────────────────────────────── */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--surface) !important;
    border: 1px solid var(--line) !important;
    border-radius: var(--r-lg) !important;
    box-shadow: var(--sh-sm) !important;
    padding: 1.4rem 1.5rem !important;
    transition: box-shadow .2s ease, transform .2s ease, border-color .2s ease !important;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
    box-shadow: var(--sh-md) !important; border-color: var(--line-2) !important;
}

/* ── Generic card (raw html) ─────────────────────────────────────────────── */
.ux-card {
    background: var(--surface); border: 1px solid var(--line);
    border-radius: var(--r-lg); padding: 1.4rem; box-shadow: var(--sh-sm);
    transition: box-shadow .2s ease, transform .2s ease;
}
.ux-card:hover { box-shadow: var(--sh-md); }

.ux-eyebrow {
    font-size: .68rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase;
    color: var(--primary); margin-bottom: .35rem;
}

/* ── KPI ─────────────────────────────────────────────────────────────────── */
.ux-kpi {
    background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-lg);
    padding: 1.15rem 1.25rem; box-shadow: var(--sh-sm); transition: transform .2s ease, box-shadow .2s ease;
    position: relative; overflow: hidden;
}
.ux-kpi::after {
    content: ""; position: absolute; right: -30px; top: -30px; width: 90px; height: 90px;
    border-radius: 50%; background: var(--kpi-glow, rgba(108,92,231,.10)); filter: blur(4px);
}
.ux-kpi:hover { transform: translateY(-3px); box-shadow: var(--sh-md); }
.ux-kpi-val { font-size: 1.85rem; font-weight: 800; letter-spacing: -.03em; line-height: 1.1; color: var(--ink); }
.ux-kpi-lbl { font-size: .74rem; font-weight: 600; color: var(--muted); margin-top: .25rem; letter-spacing: .02em; }

/* ── Stepper (system architecture) ───────────────────────────────────────── */
.ux-stepper { display: flex; align-items: flex-start; justify-content: space-between; gap: 0; }
.ux-step { display: flex; flex-direction: column; align-items: center; gap: .55rem; flex: 1; position: relative; }
.ux-step-node {
    width: 58px; height: 58px; border-radius: 18px; display: flex; align-items: center; justify-content: center;
    color: #fff; box-shadow: 0 8px 20px var(--node-sh, rgba(108,92,231,.30)); position: relative; z-index: 2;
    border: 3px solid rgba(255,255,255,.7);
}
.ux-step-name { font-size: .82rem; font-weight: 700; color: var(--ink); text-align: center; }
.ux-step-desc { font-size: .68rem; color: var(--muted); text-align: center; max-width: 110px; line-height: 1.35; }
.ux-step-line {
    position: absolute; top: 29px; left: calc(50% + 32px); width: calc(100% - 64px); height: 2px;
    background: linear-gradient(90deg, var(--line-2), var(--line)); z-index: 1;
}
.ux-step:last-child .ux-step-line { display: none; }

/* ── Pills / chips ───────────────────────────────────────────────────────── */
.ux-pill {
    display: inline-flex; align-items: center; gap: .4rem; padding: .34rem .8rem;
    border-radius: 999px; font-size: .76rem; font-weight: 600; letter-spacing: .01em;
    background: rgba(108,92,231,.10); color: var(--primary-700); border: 1px solid rgba(108,92,231,.18);
}
.ux-pill-soft { background: var(--surface); color: var(--ink-2); border: 1px solid var(--line-2); }

/* ── Expander ────────────────────────────────────────────────────────────── */
[data-testid="stExpander"] { border: none !important; background: transparent !important; }
.streamlit-expanderHeader {
    background: var(--surface) !important; border: 1px solid var(--line) !important;
    border-radius: var(--r-md) !important; font-weight: 600 !important; font-size: .9rem !important;
    color: var(--ink) !important; padding: .8rem 1rem !important; transition: border-color .2s ease !important;
    box-shadow: var(--sh-xs) !important;
}
.streamlit-expanderHeader:hover { border-color: var(--primary-300) !important; }

/* ── Chat ────────────────────────────────────────────────────────────────── */
.stChatInputContainer,
[data-testid="stChatInput"],
[data-testid="stChatInput"] textarea,
.stChatInputContainer textarea {
    background-color: var(--surface) !important;
    color: var(--ink) !important;
}
.stChatInputContainer textarea::placeholder,
[data-testid="stChatInput"] textarea::placeholder {
    color: var(--muted) !important;
}
.stChatInputContainer {
    border-radius: var(--r-md) !important;
    border: 2px solid var(--line) !important;
}
.stChatInputContainer:focus-within {
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 4px rgba(108,92,231,.12) !important;
}
[data-testid="stChatMessage"] {
    background: var(--surface) !important; border: 1px solid var(--line) !important;
    border-radius: var(--r-md) !important; padding: 1rem 1.1rem !important; box-shadow: var(--sh-xs) !important;
}

/* ── Progress / alerts / uploader ────────────────────────────────────────── */
.stProgress > div > div { background: linear-gradient(90deg, var(--primary), var(--primary-500)) !important; border-radius: 999px !important; }
.stAlert { border-radius: var(--r-md) !important; border: none !important; box-shadow: var(--sh-xs) !important; }
[data-testid="stFileUploader"] section {
    border: 2px dashed var(--line-2) !important; border-radius: var(--r-md) !important;
    background: var(--surface-2) !important; padding: 1.4rem !important; transition: border-color .2s ease !important;
}
[data-testid="stFileUploader"] section:hover { border-color: var(--primary) !important; }

/* ── Code block ──────────────────────────────────────────────────────────── */
.stCodeBlock, pre { border-radius: var(--r-md) !important; }
code, pre { font-family: 'JetBrains Mono', monospace !important; }

/* ── Content overflow safety ───────────────────────────────────────────────
   Wide markdown tables, long code/URLs, and large chart images generated by
   the agent must never break the page layout. Flex children default to
   min-width:auto (refuse to shrink below content size) — the real cause of
   horizontal scroll. min-width:0 lets the column shrink; wide blocks then
   scroll *inside* their card instead of blowing out the page. */
[data-testid="stAppViewContainer"], [data-testid="stAppViewContainer"] > div,
section.main, section.main > div, [data-testid="stMain"] > div,
[data-testid="stVerticalBlock"], [data-testid="stVerticalBlockBorderWrapper"] { min-width: 0 !important; }
.stMarkdown table, .stTable, [data-testid="stTable"] { display: block; max-width: 100%; overflow-x: auto; }
pre, .stMarkdown pre, [data-testid="stCodeBlock"], .st-emotion-cache-1ws6htd { max-width: 100% !important; overflow-x: auto !important; box-sizing: border-box; }
code { word-break: break-word; }
.stMarkdown p, .stMarkdown li, .stMarkdown td, .stMarkdown th { overflow-wrap: anywhere; word-break: break-word; }
img { max-width: 100% !important; height: auto; }

/* ── Motion / scrollbar ──────────────────────────────────────────────────── */
@keyframes fadeUp { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: translateY(0); } }
@keyframes pop { from { opacity: 0; transform: scale(.97); } to { opacity: 1; transform: scale(1); } }
.ux-rise { animation: fadeUp .5s cubic-bezier(.2,.7,.3,1) both; }
.ux-pop { animation: pop .4s ease both; }
@media (prefers-reduced-motion: reduce) { .ux-rise, .ux-pop { animation: none !important; } }

::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--line-2); border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: var(--primary-300); }

hr { border: none !important; height: 1px !important; background: var(--line) !important; margin: 1.8rem 0 !important; }
"""

# ── Page config (must be the first Streamlit call) ─────────────────────────
st.set_page_config(
    page_title="Agentic Customer Segmentation",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.html(f"<style>{CUSTOM_CSS}</style>")

# ─────────────────────────────────────────────────────────────────────────────
# SVG icon system (Lucide-style stroke icons — no emojis / no text badges)
# ─────────────────────────────────────────────────────────────────────────────
SVG = {
    "sparkles": '<path d="M12 2.5l1.7 4.8L18.5 9l-4.8 1.7L12 15.5l-1.7-4.8L5.5 9l4.8-1.7L12 2.5z"/><path d="M19 13.5l.9 2.1L22 16.5l-2.1.9L19 19.5l-.9-2.1L16 16.5l2.1-.9L19 13.5z"/>',
    "database": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/><path d="M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"/>',
    "cpu": '<rect x="5" y="5" width="14" height="14" rx="2"/><rect x="9" y="9" width="6" height="6" rx="1"/><path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>',
    "terminal": '<path d="m4 17 6-6-6-6"/><path d="M12 19h8"/>',
    "shield": '<path d="M20 13c0 5-3.5 7.5-7.7 8.9a1 1 0 0 1-.6 0C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.2-2.7a1.2 1.2 0 0 1 1.6 0C14.5 3.8 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>',
    "presentation": '<path d="M3 4h18"/><path d="M4 4v10a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V4"/><path d="M12 16v4M9 20h6"/><path d="m8 12 2.5-2.5L13 11l3-3.5"/>',
    "play": '<polygon points="6 3 20 12 6 21 6 3"/>',
    "refresh": '<path d="M21 12a9 9 0 1 1-3-6.7L21 8"/><path d="M21 3v5h-5"/>',
    "sliders": '<path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6"/>',
    "upload": '<path d="M12 16V4M7 9l5-5 5 5"/><path d="M5 16v2a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-2"/>',
    "message": '<path d="M21 11.5a8.4 8.4 0 0 1-9 8.4 9 9 0 0 1-4-1L3 20l1.1-4.5A8.4 8.4 0 0 1 12 3a8.4 8.4 0 0 1 9 8.5z"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="m8.5 12 2.5 2.5 4.5-5"/>',
    "users": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.9M16 3.1a4 4 0 0 1 0 7.8"/>',
    "trending": '<path d="M3 17l6-6 4 4 7-7"/><path d="M14 8h6v6"/>',
    "layers": '<path d="M12 2 22 7l-10 5L2 7l10-5z"/><path d="m2 12 10 5 10-5"/><path d="m2 17 10 5 10-5"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.6"/>',
    "arrow": '<path d="M5 12h14"/><path d="m13 6 6 6-6 6"/>',
    "loop": '<path d="M17 2l4 4-4 4"/><path d="M3 11V9a4 4 0 0 1 4-4h14"/><path d="M7 22l-4-4 4-4"/><path d="M21 13v2a4 4 0 0 1-4 4H3"/>',
    "gauge": '<path d="M12 14 16 9"/><circle cx="12" cy="14" r="1.2" fill="currentColor" stroke="none"/><path d="M3.5 18a9 9 0 1 1 17 0"/>',
    "wand": '<path d="M15 4V2M15 10V8M11 6H9M21 6h-2M13.8 7.8 12.4 6.4M17.6 4 16.2 2.6M16.4 7.8 17.8 6.4M12.6 4 14 2.6"/><path d="m3 21 9-9"/>',
    "spark": '<path d="M12 2v6M12 16v6M2 12h6M16 12h6M5 5l3 3M16 16l3 3M19 5l-3 3M8 16l-3 3"/>',
}


def icon(name: str, color: str = "#6C5CE7", size: int = 18) -> str:
    p = SVG.get(name, SVG["sparkles"])
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
        f'style="flex:0 0 auto;display:inline-block;vertical-align:middle;">{p}</svg>'
    )


def chip(name: str, bg: str = "#6C5CE7", size: int = 20, fg: str = "#FFFFFF") -> str:
    box = size + 14
    return (
        f'<span style="display:inline-flex;align-items:center;justify-content:center;'
        f'width:{box}px;height:{box}px;border-radius:11px;background:{bg};'
        f'box-shadow:0 6px 14px {bg}40;">{icon(name, fg, size)}</span>'
    )


def _image_to_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


# ── API Key check ───────────────────────────────────────────────────────────
api_key = os.environ.get("GLM_API_KEY", "")
if not api_key:
    st.error("GLM_API_KEY not found. Please check your .env file.")
    st.stop()

if "api_checked" not in st.session_state:
    with st.spinner("Checking API connection..."):
        try:
            from agents.llm import get_llm
            from langchain_core.messages import HumanMessage
            get_llm(temperature=0).invoke([HumanMessage(content="test")])
            st.session_state.api_ok = True
        except Exception as e:
            st.session_state.api_ok = False
            st.session_state.api_error = str(e)
    st.session_state.api_checked = True

if not st.session_state.get("api_ok", False):
    st.error(f"API Connection Error: {st.session_state.get('api_error', 'Unknown error')}")
    st.info("Please check your GLM API key in the .env file.")
    st.stop()

# ── Session state ───────────────────────────────────────────────────────────
if "pipeline_done" not in st.session_state:
    st.session_state.pipeline_done = False
    st.session_state.tracked = {}
    st.session_state.all_messages = []
    st.session_state.chat_history = []
    st.session_state.start_requested = False


def generate_sample_data() -> str:
    np.random.seed(42)
    segments = [
        {"income": (20, 40),  "spending": (5, 35),   "n": 40, "age": (25, 50)},
        {"income": (15, 45),  "spending": (60, 95),  "n": 35, "age": (18, 30)},
        {"income": (40, 70),  "spending": (35, 65),  "n": 50, "age": (25, 55)},
        {"income": (70, 140), "spending": (60, 100), "n": 40, "age": (30, 60)},
        {"income": (75, 137), "spending": (5, 40),   "n": 35, "age": (35, 65)},
    ]
    records, cid = [], 1
    for seg in segments:
        for _ in range(seg["n"]):
            records.append({
                "CustomerID": cid,
                "Gender": np.random.choice(["Male", "Female"]),
                "Age": int(np.random.randint(seg["age"][0], seg["age"][1] + 1)),
                "Annual Income (k$)": int(np.random.randint(seg["income"][0], seg["income"][1] + 1)),
                "Spending Score (1-100)": int(np.random.randint(seg["spending"][0], seg["spending"][1] + 1)),
            })
            cid += 1
    df = pd.DataFrame(records).sample(frac=1, random_state=42).reset_index(drop=True)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv", mode="w")
    df.to_csv(tmp.name, index=False)
    tmp.close()
    return tmp.name


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.html(
        '<div style="display:flex;align-items:center;gap:.7rem;margin-bottom:.3rem;">'
        f'<div style="width:40px;height:40px;border-radius:12px;display:flex;align-items:center;'
        f'justify-content:center;background:linear-gradient(135deg,#6C5CE7,#9B7BFF);'
        f'box-shadow:0 8px 18px rgba(108,92,231,.45);">{icon("sparkles","#fff",22)}</div>'
        '<div><div style="font-weight:800;font-size:1.02rem;color:#fff;letter-spacing:-.02em;">Customer Segmentation</div>'
        '<div style="font-size:.7rem;color:#8A82B8;">LangGraph · GLM · Autonomous</div></div></div>'
    )
    st.html('<div style="height:8px"></div>')

    st.html(f'<div class="sb-eyebrow">{icon("database","#8A82B8",14)} Data Source</div>')
    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"], label_visibility="collapsed")

    st.html("<hr>")
    st.html(f'<div class="sb-eyebrow">{icon("sliders","#8A82B8",14)} Parameters</div>')
    max_retries = st.slider("Max Retries", 1, 5, 3,
                            help="How many times to retry with a different strategy if the Auditor rejects the result")

    st.html("<hr>")
    if st.session_state.pipeline_done:
        if st.button("Start New Analysis", use_container_width=True,
                     help="Start from scratch"):
            st.session_state.pipeline_done = False
            st.session_state.tracked = {}
            st.session_state.all_messages = []
            st.session_state.chat_history = []
            st.session_state.start_requested = False
            st.rerun()
    else:
        if st.button("Start Segmentation", type="primary", use_container_width=True):
            st.session_state.start_requested = True

    st.html(
        '<div style="margin-top:1rem;padding:.7rem .85rem;border-radius:11px;'
        'background:rgba(108,92,231,.12);border:1px solid rgba(108,92,231,.25);">'
        f'<div style="display:flex;align-items:center;gap:.4rem;color:#C9C0F4;font-size:.72rem;font-weight:600;">'
        f'{icon("shield","#A99BFA",14)} LLM-in-the-loop</div>'
        '<div style="font-size:.68rem;color:#8A82B8;margin-top:.25rem;line-height:1.4;">'
        'The Auditor evaluates results using an LLM judge and self-corrects if necessary.</div></div>'
    )

# ─────────────────────────────────────────────────────────────────────────────
# Welcome / Landing
# ─────────────────────────────────────────────────────────────────────────────
if not st.session_state.pipeline_done:
    # Hero
    st.html(
        '<div class="ux-rise" style="text-align:center;padding:1.5rem 0 1.2rem;">'
        f'<div class="ux-pill ux-pill-soft" style="margin-bottom:1rem;">'
        f'{icon("wand","#6C5CE7",14)} Agentic AI Pipeline</div>'
        '<h1 style="font-size:2.7rem;margin:0 0 .5rem;font-weight:900;'
        'background:linear-gradient(120deg,#6C5CE7,#9B7BFF 45%,#F099F0);'
        '-webkit-background-clip:text;background-clip:text;color:transparent;">'
        'Customer Segmentation</h1>'
        '<p style="font-size:1.05rem;color:#56516F;max-width:620px;margin:0 auto 1.2rem;line-height:1.6;">'
        'The entire process from data preparation to algorithm selection, quality auditing, '
        'and business reporting is executed autonomously by AI agents.</p>'
        '<div style="display:flex;gap:.5rem;justify-content:center;flex-wrap:wrap;">'
        f'<span class="ux-pill">{icon("loop","#6C5CE7",14)} Autonomous Decision Loop</span>'
        f'<span class="ux-pill">{icon("terminal","#6C5CE7",14)} Python Tool Usage</span>'
        f'<span class="ux-pill">{icon("shield","#6C5CE7",14)} LLM Evaluation</span>'
        '</div></div>'
    )

    # System architecture stepper
    st.html(f'<div class="ux-eyebrow" style="margin:1.6rem 0 1rem;">{icon("cpu","#6C5CE7",15)} System Architecture</div>')
    nodes = [
        ("database",     "Data Explorer",     "Loads & prepares data",      "#12B886"),
        ("cpu",          "Strategy Planner",  "Selects the algorithm",          "#6C5CE7"),
        ("terminal",     "Python Executor",   "Writes & runs Python code",          "#F5A524"),
        ("shield",       "Auditor",           "Audits with LLM judge",              "#3B82F6"),
        ("presentation", "Business Analyst",  "Generates business report",              "#F03E6E"),
    ]
    steps_html = '<div class="ux-stepper ux-rise">'
    for i, (ic, name, desc, color) in enumerate(nodes):
        line = '<div class="ux-step-line"></div>' if i < len(nodes) - 1 else ""
        steps_html += (
            f'<div class="ux-step">{line}'
            f'<div class="ux-step-node" style="background:{color};--node-sh:{color}55;">{icon(ic,"#fff",24)}</div>'
            f'<div class="ux-step-name">{name}</div>'
            f'<div class="ux-step-desc">{desc}</div></div>'
        )
    steps_html += '</div>'
    st.html(steps_html)

    # Value cards (mapped to the 3 project requirements)
    st.html(f'<div class="ux-eyebrow" style="margin:1.9rem 0 1rem;">{icon("sparkles","#6C5CE7",15)} Why Autonomous?</div>')
    cards = [
        ("loop",        "#6C5CE7", "Autonomous Decision Loop",
         "The agent autonomously decides what to do next. If results are poor, it retries with a new strategy."),
        ("terminal",    "#F5A524", "Tool Execution",
         "Strategy Planner and Coder agents execute tools in real time: writing Python code, executing it in a sandbox, and reading the output."),
        ("shield",      "#12B886", "LLM Evaluation",
         "The Auditor evaluates the clustering quality using an LLM judge, deciding whether the segmentation meets business standards."),
        ("presentation","#F03E6E", "Business-Oriented Output",
         "All insights are translated into non-technical business terms and interactive metrics. You can ask follow-up questions."),
    ]
    cards_html = '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:1rem;">'
    for ic, color, title, desc in cards:
        cards_html += (
            f'<div class="ux-card ux-rise" style="padding:1.3rem;">'
            f'<div style="margin-bottom:.7rem;">{chip(ic,color,22)}</div>'
            f'<div style="font-weight:700;font-size:.98rem;color:var(--ink);margin-bottom:.4rem;">{title}</div>'
            f'<div style="font-size:.84rem;color:var(--ink-2);line-height:1.55;">{desc}</div></div>'
        )
    cards_html += '</div>'
    st.html(cards_html)

    # CTA
    st.html(
        '<div class="ux-rise" style="text-align:center;margin-top:2rem;">'
        '<div style="display:inline-flex;align-items:center;gap:.6rem;background:var(--surface);'
        'border:1px solid var(--line);border-radius:999px;padding:.7rem 1.3rem;box-shadow:var(--sh-sm);">'
        f'{icon("arrow","#6C5CE7",18)}'
        '<span style="font-size:.9rem;color:var(--ink-2);">Upload a CSV from the left panel and click '
        '<strong style="color:var(--primary-700);">Start Segmentation</strong></span></div></div>'
    )

    # Validation + gate on the start button
    if uploaded_file is None:
        st.warning("Please upload a CSV file.")
        st.stop()
    if not st.session_state.get("start_requested", False):
        st.stop()

    # ── Run the pipeline ────────────────────────────────────────────────────
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv", mode="wb")
    tmp.write(uploaded_file.getvalue())
    tmp.close()
    csv_path = tmp.name

    graph = build_graph()
    initial_state = {
        "csv_path": csv_path,
        "df_head": None, "df_stats": None, "df_info": None, "missing_values": None,
        "n_rows": None, "n_cols": None, "columns": None, "selected_features": None,
        "strategy": None, "algorithm": None, "parameters": None,
        "generated_code": None, "execution_output": None,
        "chart_path": None, "cluster_summary": None,
        "n_clusters": None, "silhouette_score": None, "evaluation": None,
        "judge_verdict": None, "judge_score": None, "judge_reasoning": None,
        "business_summary": None,
        "should_retry": False, "retry_count": 0, "max_retries": max_retries,
        "status": "initialized", "messages": [],
    }
    tracked, all_messages = {}, {}

    st.html(
        '<div style="display:flex;align-items:center;gap:.7rem;margin:1rem 0 1.2rem;">'
        f'{chip("play","#6C5CE7",22)}'
        '<h2 style="margin:0;">Pipeline Running</h2></div>'
    )
    progress_bar = st.progress(0, text="Starting...")

    node_meta = {
        "data_explorer":     ("Data Explorer",     "#12B886", "database"),
        "strategy_planner":  ("Strategy Planner",  "#6C5CE7", "cpu"),
        "python_executor":   ("Python Executor",   "#F5A524", "terminal"),
        "auditor":           ("Auditor",           "#3B82F6", "shield"),
        "business_analyst":  ("Business Analyst",  "#F03E6E", "presentation"),
    }

    try:
        step = 0
        all_messages = []
        for event in graph.stream(initial_state, {"recursion_limit": 6 + max_retries * 3}):
            for node_name, node_output in event.items():
                step += 1
                tracked.update(node_output)
                msgs = node_output.get("messages", [])
                all_messages.extend(msgs)
                label, color, ic = node_meta.get(node_name, (node_name, "#948FAE", "spark"))
                with st.expander(f"{label}  ·  Step {step}", expanded=True):
                    st.html(
                        f'<div style="display:flex;align-items:center;gap:.5rem;margin-bottom:.5rem;">'
                        f'{chip(ic,color,18)}<span style="font-weight:700;color:{color};font-size:.85rem;">{label}</span></div>'
                    )
                    for msg in msgs:
                        st.markdown(
                            f'<div style="font-size:.85rem;color:#4D4869;padding:.25rem .2rem;'
                            f'border-left:2px solid {color}33;padding-left:.7rem;">{msg}</div>',
                            unsafe_allow_html=True,
                        )
                progress_bar.progress(min(step / (max_retries * 3 + 2), 1.0), text=f"{label} completed")

        progress_bar.progress(1.0, text="Completed!")
        st.session_state.pipeline_done = True
        st.session_state.tracked = tracked
        st.session_state.all_messages = all_messages
        st.session_state.start_requested = False
        st.rerun()
    except Exception as e:
        st.error(f"Pipeline error: {e}")
        st.exception(e)

# ─────────────────────────────────────────────────────────────────────────────
# Results
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.pipeline_done:
    tracked = st.session_state.tracked
    all_messages = st.session_state.all_messages

    judge_verdict = (tracked.get("judge_verdict") or "").upper()
    judge_score = tracked.get("judge_score")
    score_val = tracked.get("silhouette_score")

    # header
    status_bg, status_fg, status_txt = "#E6FAF3", "#0CA678", "Completed"
    if judge_verdict == "RETRY":
        status_bg, status_fg, status_txt = "#FFF4E6", "#F5A524", "Conditional acceptance"
    st.html(
        '<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:1.4rem;flex-wrap:wrap;gap:.6rem;">'
        f'<div style="display:flex;align-items:center;gap:.7rem;">{chip("trending","#6C5CE7",24)}'
        '<div><div class="ux-eyebrow" style="margin:0;">Analysis complete</div>'
        '<h1 style="margin:0;">Analysis Results</h1></div></div>'
        f'<span class="ux-pill" style="background:{status_bg};color:{status_fg};border-color:{status_fg}33;">'
        f'{icon("check",status_fg,15)} {status_txt}</span></div>'
    )

    # KPI row
    if isinstance(score_val, (int, float)):
        if score_val >= 0.5:
            sc_col, sc_glow = "#0CA678", "rgba(18,184,134,.14)"
        elif score_val >= 0.3:
            sc_col, sc_glow = "#F5A524", "rgba(245,165,36,.14)"
        else:
            sc_col, sc_glow = "#F03E3E", "rgba(240,62,62,.14)"
    else:
        sc_col, sc_glow = "#6C5CE7", "rgba(108,92,231,.14)"

    def _kpi(ic, color, value, label):
        return (
            f'<div class="ux-kpi" style="--kpi-glow:{color}22;">'
            f'<div style="margin-bottom:.55rem;">{chip(ic,color,20)}</div>'
            f'<div class="ux-kpi-val" style="color:{color};">{value}</div>'
            f'<div class="ux-kpi-lbl">{label}</div></div>'
        )

    st.html(
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:1rem;margin-bottom:1.6rem;">'
        + _kpi("cpu", "#6C5CE7", str(tracked.get("algorithm", "—")), "Algorithm")
        + _kpi("layers", "#9B7BFF", str(tracked.get("n_clusters", "—")), "Number of Clusters")
        + _kpi("target", sc_col, (f"{score_val:.3f}" if isinstance(score_val, (int, float)) else "—"), "Silhouette Score")
        + _kpi("refresh", "#F03E6E", str(tracked.get("retry_count", 0) + 1), "Total Attempts")
        + '</div>'
    )

    # LLM judge verdict banner
    if judge_verdict:
        jb_color = "#0CA678" if judge_verdict == "ACCEPT" else "#F5A524"
        jb_bg = "#E6FAF3" if judge_verdict == "ACCEPT" else "#FFF4E6"
        score_str = f" · Quality {judge_score}/5" if judge_score else ""
        st.html(
            f'<div class="ux-card" style="display:flex;align-items:center;gap:.8rem;padding:1rem 1.2rem;'
            f'border-color:{jb_color}33;background:{jb_bg};margin-bottom:1.6rem;">'
            f'{chip("shield",jb_color,22)}'
            f'<div><div style="font-weight:700;color:{jb_color};font-size:.92rem;">'
            f'LLM Judge: {judge_verdict}{score_str}</div>'
            f'<div style="font-size:.8rem;color:#56516F;margin-top:.15rem;">'
            f'{tracked.get("judge_reasoning","").splitlines()[0][:160]}</div></div></div>'
        )

    # Business report
    business_summary = tracked.get("business_summary", "")
    if business_summary:
        st.html(f'<div class="ux-eyebrow" style="margin:0 0 .7rem;">{icon("presentation","#F03E6E",15)} Business Report</div>')
        with st.container(border=True):
            st.markdown(business_summary)

    # Chart
    chart_path = tracked.get("chart_path")
    if chart_path and os.path.exists(chart_path):
        st.html(f'<div class="ux-eyebrow" style="margin:1.7rem 0 .7rem;">{icon("trending","#6C5CE7",15)} Customer Map</div>')
        st.html(
            f'<div class="ux-card" style="padding:1rem;text-align:center;">'
            f'<img src="data:image/png;base64,{_image_to_base64(chart_path)}" '
            f'style="width:100%;max-width:820px;border-radius:12px;"></div>'
        )

    # Q&A
    st.html("<hr>")
    st.html(
        f'<div class="ux-eyebrow" style="margin:0 0 .3rem;">{icon("message","#6C5CE7",15)} Ask Questions About Results</div>'
        '<p style="color:#56516F;font-size:.88rem;margin:.2rem 0 1rem;">'
        'For example: <em>“Which segment is the most profitable?”</em> or <em>“What do you recommend for low spenders?”</em></p>'
    )
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    if question := st.chat_input("Type your question..."):
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Analyzing..."):
                answer = ask_question(tracked, question)
            st.markdown(answer)
            st.session_state.chat_history.append({"role": "assistant", "content": answer})

    # Technical details
    st.html("<hr>")
    with st.expander("Technical Details"):
        evaluation = tracked.get("evaluation", "")
        if evaluation:
            st.markdown(f"**Auditor evaluation:**  \n{evaluation}")
        summary = tracked.get("cluster_summary", "")
        if summary:
            st.markdown("**Cluster details:**")
            st.code(summary, language="text")
        gen_code = tracked.get("generated_code", "")
        if gen_code:
            st.markdown("**Executed code (LLM Coder):**")
            st.code(gen_code, language="python")

    with st.expander("Full Pipeline Log"):
        for msg in all_messages:
            st.markdown(f'<div style="font-size:.8rem;color:#56516F;padding:.18rem 0;">{msg}</div>',
                        unsafe_allow_html=True)
