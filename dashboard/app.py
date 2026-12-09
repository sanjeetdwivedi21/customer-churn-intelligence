"""Customer Churn Intelligence dashboard — world-class executive UI.

Run from the project root:  python -m streamlit run dashboard/app.py
Tip: place the supplied .streamlit/config.toml in your repo so Streamlit's
default widgets (slider fill, multi-select tags, checkboxes) use Forest Teal
(#0D9488) instead of the default red primaryColor.
"""

import sys
import urllib.parse
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard import campaign_tab  # noqa: E402
from dashboard import charts  # noqa: E402
from dashboard import model_card_tab  # noqa: E402
from dashboard import upload_tab  # noqa: E402
from dashboard import whatif_tab  # noqa: E402
from dashboard import subgroups_tab  # noqa: E402
from dashboard import comparison_tab  # noqa: E402
from dashboard import survival_tab  # noqa: E402
from dashboard import personas_tab  # noqa: E402
from dashboard import reports_tab  # noqa: E402
from dashboard import monitoring_tab  # noqa: E402
from src.ai_recommendations import generate_recommendation, get_provider, load_env  # noqa: E402


from dashboard.data import load_dashboard_data  # noqa: E402
from src.ai_recommendations import generate_recommendation, get_provider, load_env  # noqa: E402
from src.explainability import describe_feature  # noqa: E402
from src.prediction import prepare_features  # noqa: E402


st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_env()

# ============================================================
# Design system — Warm Stone canvas, Rich Charcoal chrome,
# Forest Teal primary, semantic risk palette (coral / amber / teal)
# ============================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

:root {
  /* Forest Teal primary. Legacy --cobalt* aliases map to teal so every
     existing cobalt reference becomes Forest Teal automatically. */
  --cobalt:#0D9488; --cobalt-d:#0F766E; --cobalt-soft:#CCFBF1; --cobalt-edge:#99F6E4;
  --teal:#0D9488; --teal-d:#0F766E; --teal-soft:#CCFBF1; --teal-edge:#99F6E4; --emerald:#10B981;
  /* Rich Charcoal chrome */
  --charcoal:#18181B; --charcoal-2:#27272A; --charcoal-3:#3F3F46;
  /* Warm Stone surfaces */
  --canvas:#F6F6F4; --surface:#FFFFFF; --surface-2:#FAF9F6; --surface-3:#F0EFEB;
  --border:#E4E4E7; --border-strong:#CBD5E1;
  --text:#111827; --text-2:#3F3F46; --muted:#52525B; --muted-2:#71717A;
  --crimson:#DC2626; --crimson-d:#B91C1C;
  --amber:#D97706; --amber-d:#B45309;
  --sh-sm:0 1px 2px rgba(24,24,27,.05);
  --sh:0 1px 3px rgba(24,24,27,.07), 0 4px 12px rgba(24,24,27,.06);
  --sh-lg:0 12px 32px -12px rgba(24,24,27,.20);
  --sh-glow:0 8px 24px -8px rgba(13,148,136,.25);
  --r:14px; --r-sm:10px;
}

/* ---- Canvas + typography ----
   Warm Stone canvas (#F4F3EF) with a Forest Teal / amber radial-glow mesh.
   Applied to EVERY layer that can paint (body, stApp, stAppViewContainer,
   section[stMain]) with !important so no Streamlit version leaves a white
   surface — robust on deployed cloud. */
body, .stApp,
[data-testid="stAppViewContainer"], .stAppViewContainer,
section[data-testid="stMain"], [data-testid="stMain"], .main {
  background:
    radial-gradient(900px 540px at 8% -6%, rgba(13,148,136,.12), transparent 60%),
    radial-gradient(820px 500px at 105% 6%, rgba(217,119,6,.08), transparent 55%),
    radial-gradient(720px 470px at 50% 114%, rgba(15,118,110,.10), transparent 60%),
    var(--canvas) !important;
  background-attachment: fixed;
  color: var(--text);
}
header[data-testid="stHeader"] { background: var(--canvas) !important; border-bottom: none !important; }
.block-container { padding-top:5rem; padding-bottom:2rem; max-width:1440px; }
html, body, [class*="css"] { font-family:'Inter',system-ui,sans-serif; }
h1, h2, h3, .hero h1, .sec h3, .sb-head { font-family:'Plus Jakarta Sans','Inter',sans-serif; }
.kpi .v, .sb-badge b, .ws-meta,
[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }

/* ---- Scrollbar ---- */
::-webkit-scrollbar { width:10px; height:10px; }
::-webkit-scrollbar-track { background:transparent; }
::-webkit-scrollbar-thumb { background:var(--border-strong); border-radius:999px;
  border:2px solid transparent; background-clip:padding-box; }
::-webkit-scrollbar-thumb:hover { background:var(--teal); background-clip:padding-box; }

/* ============ SIDEBAR — Rich Charcoal (#18181B → #27272A) + Forest Teal depth ============ */
[data-testid="stSidebar"] {
  position:relative;
  background:linear-gradient(180deg,#18181B 0%, #27272A 100%) !important;
  border-right:1px solid rgba(255,255,255,.06);
}
[data-testid="stSidebar"]::before {
  content:""; position:absolute; inset:0; pointer-events:none;
  background:radial-gradient(440px 260px at 80% 0%, rgba(15,118,110,.22), transparent 70%);
}
[data-testid="stSidebar"] * { color:#FAFAFA; }
[data-testid="stSidebar"] .stCaption,
[data-testid="stSidebar"] small,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#A1A1AA !important; }
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] { color:#E4E4E7 !important;
  font-weight:600; font-size:.82rem; }

/* charcoal input boxes (#27272A, #FAFAFA text, #3F3F46 border) */
[data-testid="stSidebar"] input[type="text"],
[data-testid="stSidebar"] [data-baseweb="input"] input {
  background:#27272A !important; color:#FAFAFA !important;
  border:1px solid #3F3F46 !important; border-radius:9px; }
[data-testid="stSidebar"] input::placeholder,
[data-testid="stSidebar"] [data-baseweb="input"] input::placeholder { color:#71717A !important; }

.sb-head { color:#A1A1AA !important; font-size:.72rem; font-weight:700; letter-spacing:.14em;
  text-transform:uppercase; margin:.1rem 0 .55rem; display:flex; align-items:center; gap:.55rem;
  font-family:'Plus Jakarta Sans','Inter',sans-serif; }
.sb-head::before { content:""; width:18px; height:2px; background:var(--teal); border-radius:2px; }

.sb-badge { display:inline-flex; align-items:center; gap:.4rem; background:var(--teal-soft);
  color:var(--teal-d) !important; border:1px solid var(--teal-edge); border-radius:999px;
  padding:.3rem .8rem; font-size:.76rem; font-weight:600; margin-top:.55rem; }
.sb-badge b { color:var(--teal-d) !important; font-size:.9rem; }

/* model status — teal-tint pill, single line, no clip */
.sb-status {
  display:inline-flex; align-items:center; gap:.4rem; margin-top:.7rem;
  background:rgba(13,148,136,.18); border:1px solid rgba(20,184,166,.40);
  border-radius:999px; padding:.32rem .75rem; white-space:nowrap; max-width:100%;
}
.sb-dot { width:7px; height:7px; border-radius:50%; background:#2DD4BF;
  box-shadow:0 0 0 3px rgba(45,212,191,.24); flex-shrink:0; }
.sb-status .t { color:#5EEAD4 !important; font-size:.76rem; font-weight:600; line-height:1.3; }
.sb-status .t b { color:#99F6E4 !important; font-variant-numeric:tabular-nums; }

/* ============ STRICT select / multiselect / dropdown visibility ============
   EVERY selectbox, multiselect and search/pick dropdown — sidebar AND main
   (incl. the "Compare by"/Contract picker, What-if "Contract"/"Payment
   method", customer picker, "Internet service") — uses a crisp WHITE control
   (#FFFFFF) with #CBD5E1 border and DARK #111827 text + #111827 arrow. No
   dark background behind options. Targets BOTH the Streamlit widget wrappers
   (stSelectbox / stMultiSelect) AND the inner BaseWeb select nodes, so no
   Streamlit version can leave a dark control. The teal slider, headings and
   other chrome below are NOT touched. */

/* 1. control surface — white bg, dark text, light border (wrapper + baseweb) */
[data-testid="stSelectbox"] > div > div,
[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
[data-testid="stMultiSelect"] div[data-baseweb="select"] > div,
[data-baseweb="select"] > div,
[data-baseweb="multiselect"] > div {
  background-color:#FFFFFF !important; color:#111827 !important;
  border:1px solid #CBD5E1 !important; border-radius:9px; }

/* closed value / combobox / input text — dark */
[data-testid="stSelectbox"] [role="combobox"],
[data-testid="stMultiSelect"] [role="combobox"],
[data-testid="stSelectbox"] input,
[data-testid="stMultiSelect"] input,
[data-baseweb="select"] > div > div,
[data-baseweb="multiselect"] > div > div,
[data-baseweb="select"] [role="combobox"],
[data-baseweb="multiselect"] [role="combobox"],
[data-baseweb="select"] input,
[data-baseweb="multiselect"] input { color:#111827 !important; }
[data-testid="stSelectbox"] input::placeholder,
[data-testid="stMultiSelect"] input::placeholder,
[data-baseweb="select"] input::placeholder,
[data-baseweb="multiselect"] input::placeholder { color:#71717A !important; }

/* 2. inner value spans + dropdown arrows/SVGs — dark fill (100% visible) */
[data-testid="stSelectbox"] span,
[data-testid="stMultiSelect"] span,
[data-testid="stSelectbox"] svg,
[data-testid="stMultiSelect"] svg,
[data-baseweb="select"] svg,
[data-baseweb="multiselect"] svg {
  color:#111827 !important; fill:#111827 !important; }

/* teal focus ring on the open control (accent only — surface stays white) */
[data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within,
[data-testid="stMultiSelect"] div[data-baseweb="select"] > div:focus-within,
[data-baseweb="select"] > div:focus-within,
[data-baseweb="multiselect"] > div:focus-within {
  border-color:var(--teal) !important; box-shadow:0 0 0 3px rgba(13,148,136,.20) !important; }

/* 3. open dropdown menu (popover portal) — crisp WHITE with dark text.
   Renders in a detached portal outside sidebar/main DOM, so it MUST be styled
   globally across popover / listbox / option. White surface, dark #111827
   text, teal hover (#F0FDFA bg / #0F766E text); the keyboard-highlighted
   option stays solid teal (#0D9488 / white) for clear nav. Options are NEVER
   hidden on a dark background — sidebar, What-if or Compare-by alike. */
div[data-baseweb="popover"],
[data-baseweb="menu"],
ul[role="listbox"] { background-color:#FFFFFF !important; color:#111827 !important;
  border:1px solid #CBD5E1 !important; border-radius:10px !important;
  box-shadow:0 8px 24px rgba(24,24,27,.16) !important; }
[data-baseweb="menu"] *,
li[role="option"] { color:#111827 !important; }
li[role="option"]:hover,
[data-baseweb="menu"] li:hover { background-color:#F0FDFA !important; color:#0F766E !important; }
li[role="option"][aria-selected="true"],
[data-baseweb="menu"] li[aria-selected="true"] { background-color:#0D9488 !important; color:#FFFFFF !important; }

/* ACTIVE filter tags (multiselect chips) — soft teal pills (#CCFBF1 bg,
   #0F766E text, dark #111827 remove icon). Nothing dark-blocked or clipped. */
[data-testid="stSidebar"] [data-baseweb="tag"],
[data-baseweb="tag"] {
  background:#CCFBF1 !important; border:1px solid #99F6E4 !important; border-radius:999px; }
[data-testid="stSidebar"] [data-baseweb="tag"] span,
[data-testid="stSidebar"] [data-baseweb="tag"] svg,
[data-baseweb="tag"] span, [data-baseweb="tag"] svg {
  color:#0F766E !important; fill:#111827 !important; }

/* slider thumb — Forest Teal (fill colour comes from config.toml primaryColor) */
[data-testid="stSidebar"] [data-baseweb="slider"] [role="slider"] {
  background:#fff; border:3px solid var(--teal); box-shadow:0 2px 8px rgba(13,148,136,.4); }

/* checkbox / switch accent — Forest Teal */
input[type="checkbox"] { accent-color:var(--teal); }
[role="switch"][aria-checked="true"] > div { background:var(--teal) !important; }

/* ============ SIDEBAR vertical NAVIGATION (grouped button links, no circles) ============
   12 pages in 3 micro-groups (OVERVIEW / DECISIONING / MODEL & DATA). Each
   item is a full-width button; the ACTIVE page is a disabled button styled as
   a #27272A fill + crisp #FFFFFF text + #0D9488 left indicator. Inactive items
   are silver (#CBD5E1) with a #27272A hover. Single-select is guaranteed
   because only the current page is disabled. Filters persist (no page reload). */
.sb-grp { color:#71717A !important; font-size:.6rem; font-weight:700;
  letter-spacing:.13em; text-transform:uppercase; margin:.45rem 0 .2rem;
  padding-left:.75rem; }
[data-testid="stSidebar"] .stButton { margin-bottom:.05rem; }
[data-testid="stSidebar"] .stButton > button {
  background:transparent !important; color:#CBD5E1 !important;
  border:none !important; border-left:3px solid transparent !important;
  border-radius:8px !important; font-weight:500 !important; font-size:.8rem !important;
  padding:.26rem .6rem !important; text-align:left !important;
  box-shadow:none !important; height:auto !important; line-height:1.15 !important;
  width:100% !important; transition:background .14s ease, color .14s ease !important;
}
/* force left alignment through BaseWeb's inner button wrapper — no centered text.
   Group labels sit at .75rem left to align with item text (3px indicator + .6rem padding). */
[data-testid="stSidebar"] .stButton [data-baseweb="button"],
[data-testid="stSidebar"] .stButton button > div,
[data-testid="stSidebar"] .stButton button > span {
  text-align:left !important; justify-content:flex-start !important;
  align-items:center !important; width:100% !important; }
[data-testid="stSidebar"] .stButton > button:hover {
  background:#27272A !important; color:#FFFFFF !important; transform:none !important; }
/* ACTIVE page = disabled button — #27272A fill, white text, teal left indicator */
[data-testid="stSidebar"] .stButton > button[disabled],
[data-testid="stSidebar"] .stButton > button[aria-disabled="true"] {
  background:#27272A !important; color:#FFFFFF !important; font-weight:600 !important;
  border-left:3px solid #0D9488 !important; opacity:1 !important; cursor:default !important; }

/* ============ WORKSPACE HEADER — crisp, on the warm canvas (no dark box) ============ */
.ws-header {
  display:flex; align-items:flex-end; justify-content:space-between; gap:1.5rem;
  padding:.1rem 0 .9rem; margin-bottom:.4rem; border-bottom:1px solid #E4E4E7;
}
.ws-title { min-width:0; }
.ws-header h1 {
  margin:0; font-size:22px; font-weight:600; letter-spacing:-0.02em; color:#111827;
  line-height:1.15; font-family:'Plus Jakarta Sans','Inter',sans-serif;
}
.ws-sub { margin:.3rem 0 0; font-size:.85rem; color:#52525B; line-height:1.4; }
.ws-right { display:flex; align-items:center; gap:1rem; flex-shrink:0; }
.ws-meta {
  font-family:'SF Mono', ui-monospace, 'JetBrains Mono', Menlo, monospace;
  font-size:.76rem; color:#52525B; font-variant-numeric:tabular-nums; white-space:nowrap;
}
.ws-meta b { color:#111827; font-weight:600; }
.ws-export {
  display:inline-flex; align-items:center; gap:.45rem;
  background:#FFFFFF; border:1px solid #D4D4D8; color:#111827 !important;
  font-size:.82rem; font-weight:600; padding:.5rem .9rem; border-radius:8px;
  text-decoration:none; transition:border-color .15s ease, color .15s ease; cursor:pointer;
}
.ws-export:hover { border-color:#0D9488; color:#0D9488 !important; }
.ws-export svg { width:15px; height:15px; }

/* ============ TABS — clean text, white pill active, teal text/icon ============ */
.stTabs [data-baseweb="tab-list"] {
  gap:.3rem; border-bottom:1px solid var(--border); background:transparent;
  padding:.3rem 0; margin-bottom:.9rem; overflow-x:auto; flex-wrap:nowrap; }
.stTabs [data-baseweb="tab"] {
  background:transparent; border-radius:8px; padding:.5rem .9rem;
  font-weight:600; font-size:.84rem; color:var(--muted); height:auto;
  transition:all .18s ease; white-space:nowrap; border:1px solid transparent; flex-shrink:0; }
.stTabs [data-baseweb="tab"]:hover { background:rgba(13,148,136,.08); color:var(--teal); }
.stTabs [aria-selected="true"] {
  background:#FFFFFF !important; color:var(--teal) !important;
  border:1px solid var(--border) !important;
  box-shadow:0 1px 2px rgba(24,24,27,.06), 0 4px 12px -4px rgba(13,148,136,.18) !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }

/* ============ KPI metric row — crisp, low-elevation (#FFFFFF, 1px #E4E4E7) ============
   No pastel icon boxes, no bottom pill badges. Large tabular-nums number
   (#111827, weight 600), muted label, inline context with a subtle semantic
   accent (#DC2626 churn/high-risk, #D97706 rate, #0D9488 healthy). */
.kpi {
  background:#FFFFFF; border:1px solid #E4E4E7; border-radius:10px;
  padding:.85rem .95rem; box-shadow:0 1px 2px rgba(24,24,27,.04); height:100%;
  transition:box-shadow .2s ease, border-color .2s ease;
}
.kpi:hover { border-color:#D4D4D8; box-shadow:0 2px 8px rgba(24,24,27,.07); }
.kpi .l { font-size:.66rem; color:#71717A; text-transform:uppercase;
  letter-spacing:.07em; font-weight:600; }
.kpi .v { font-size:1.65rem; font-weight:600; color:#111827; line-height:1.15;
  margin-top:.3rem; letter-spacing:-0.02em; font-variant-numeric:tabular-nums; }
.kpi .s { font-size:.74rem; color:#71717A; margin-top:.35rem; line-height:1.35; }
.kpi .ctx { font-weight:600; }

/* ============ Section header — clean typography + 1px hairline divider ============ */
.sec { margin:1.6rem 0 .7rem; padding-bottom:.55rem; border-bottom:1px solid #E4E4E7; }
.sec h3 { margin:0; font-size:15px; color:#111827; font-weight:600; line-height:1.2; letter-spacing:-0.01em; }
.sec span { display:block; font-size:12.5px; color:#71717A; margin-top:.15rem; }

/* ============ Chart cards ============ */
[data-testid="stPlotlyChart"] { background:#FFFFFF; border:1px solid #E4E4E7;
  border-radius:var(--r); padding:.55rem .6rem .5rem; box-shadow:var(--sh-sm);
  transition:box-shadow .2s ease, transform .2s ease; }
[data-testid="stPlotlyChart"]:hover { box-shadow:0 4px 14px -6px rgba(24,24,27,.16); transform:translateY(-1px); }

/* ============ Dataframe ============ */
[data-testid="stDataFrame"] { border:1px solid var(--border); border-radius:var(--r);
  overflow:hidden; box-shadow:var(--sh-sm); }
[data-testid="stDataFrame"] [data-testid="stTable"] thead th { background:var(--surface-3) !important; color:var(--text-2); }

/* ============ Badges / drivers ============ */
.badge { display:inline-block; padding:.26rem .8rem; border-radius:999px; color:#fff;
  font-weight:600; font-size:.78rem; vertical-align:middle; letter-spacing:.01em; }
.pill-chip { display:inline-block; padding:.2rem .65rem; border-radius:999px; font-size:.73rem;
  font-weight:600; background:var(--teal-soft); color:var(--teal-d); border:1px solid var(--teal-edge); }
.driver { display:flex; align-items:flex-start; gap:.5rem; padding:.5rem .75rem; border-radius:9px;
  background:var(--surface); border:1px solid var(--border); border-left:3px solid var(--dc);
  margin-bottom:.35rem; font-size:.88rem; color:var(--text); }
.driver .m { color:var(--dc); display:flex; align-items:center; flex-shrink:0; }
.driver .m svg { width:15px; height:15px; }

/* ============ Buttons — Forest Teal ============ */
.stDownloadButton > button, .stButton > button {
  background:var(--teal) !important; color:#fff !important;
  border:1px solid var(--teal) !important; border-radius:9px !important; font-weight:600 !important;
  padding:.5rem 1.05rem !important; box-shadow:0 1px 2px rgba(13,148,136,.22) !important;
  transition:all .15s !important; }
.stDownloadButton > button:hover, .stButton > button:hover { background:var(--teal-d) !important; transform:translateY(-1px); }

/* ============ Alerts ============ */
[data-testid="stAlertContainer"] { border-radius:var(--r) !important;
  border-left:4px solid var(--teal) !important; }
[data-testid="stAlertContainerInfo"] { border-left-color:var(--teal) !important; }
[data-testid="stAlertContainerWarning"] { border-left-color:var(--amber) !important; }
[data-testid="stAlertContainerError"] { border-left-color:var(--crimson) !important; }
[data-testid="stAlertContainerSuccess"] { border-left-color:var(--teal) !important; }

/* ============ Captions / headings / dividers ============ */
[data-testid="stCaptionContainer"] { color:var(--muted); font-size:.78rem; }
[data-testid="stHeading"] h1, [data-testid="stHeading"] h2, [data-testid="stHeading"] h3 { color:var(--text); }
hr, [data-testid="stDivider"] { border-color:var(--border) !important; }

/* ============ Footer ============ */
.foot { text-align:center; color:var(--muted); font-size:.76rem; margin-top:2rem;
  padding-top:1.1rem; border-top:1px solid var(--border); }
.foot b { color:var(--text-2); }

/* ============ Fade in ============ */
@keyframes _fadeIn { from { opacity:0; transform:translateY(6px); } to { opacity:1; transform:none; } }
.block-container > div { animation:_fadeIn .4s ease both; }

/* main-area slider (What-if) — Forest Teal thumb */
[data-baseweb="slider"] [role="slider"] { background:var(--teal); border:2px solid var(--surface); }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------- Lucide-style line icons (monochrome, inherit currentColor) ----------
_SVG = 'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"'
ICON_HERO = f'<svg viewBox="0 0 24 24" {_SVG}><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>'
ICON_USERS = (f'<svg viewBox="0 0 24 24" {_SVG}><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/>'
              f'<circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/>'
              f'<path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>')
ICON_LOGOUT = (f'<svg viewBox="0 0 24 24" {_SVG}><path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/>'
               f'<polyline points="16 17 21 12 16 7"/><line x1="21" y1="12" x2="9" y2="12"/></svg>')
ICON_TREND_DOWN = (f'<svg viewBox="0 0 24 24" {_SVG}><polyline points="22 17 13.5 8.5 8.5 13.5 2 7"/>'
                   f'<polyline points="16 17 22 17 22 11"/></svg>')
ICON_FLAME = (f'<svg viewBox="0 0 24 24" {_SVG}><path d="M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.38-.5-2-1-3'
              f'-1.072-2.143-.224-4.054 2-6 .5 2.5 2 4.9 4 6.5 2 1.6 3 3.5 3 5.5a7 7 0 1 1-14 0'
              f'c0-1.153.433-2.294 1-3a2.5 2.5 0 0 0 2.5 2.5z"/></svg>')
ICON_DOLLAR = (f'<svg viewBox="0 0 24 24" {_SVG}><line x1="12" y1="1" x2="12" y2="23"/>'
               f'<path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>')
ICON_CARD = (f'<svg viewBox="0 0 24 24" {_SVG}><rect x="1" y="4" width="22" height="16" rx="2"/>'
             f'<line x1="1" y1="10" x2="23" y2="10"/></svg>')
ICON_EXPORT = (f'<svg viewBox="0 0 24 24" {_SVG}><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
               f'<polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>')
ICON_ARROW_UP = (f'<svg viewBox="0 0 24 24" {_SVG}><line x1="12" y1="19" x2="12" y2="5"/>'
                 f'<polyline points="5 12 12 5 19 12"/></svg>')
ICON_ARROW_DOWN = (f'<svg viewBox="0 0 24 24" {_SVG}><line x1="12" y1="5" x2="12" y2="19"/>'
                   f'<polyline points="19 12 12 19 5 12"/></svg>')


# ---------- Small helpers ----------
# Snake_case → human chart labels. Applied centrally in show() so every chart
# benefits even though the figures are built in dashboard/charts.py (which is
# not editable here). "contract" → "Contract Type" per the design spec.
_CHART_LABELS = {
    "tenure_band": "Tenure Band", "risk_level": "Risk Level", "contract": "Contract Type",
    "internet_service": "Internet Service", "payment_method": "Payment Method",
    "tenure_months": "Tenure (Months)", "tenure": "Tenure (Months)",
    "monthly_charges": "Monthly Charges", "churn_probability": "Churn Probability",
    "churn_rate": "Churn Rate", "revenue_at_risk": "Revenue at Risk",
    "customer_id": "Customer ID", "tech_support": "Tech Support",
    "online_security": "Online Security", "count": "Count", "churn": "Churn",
    "probability": "Probability", "shap_value": "SHAP Value", "feature": "Feature",
    "value": "Value", "impact": "Impact",
}


def _humanize_label(text):
    """tenure_band → Tenure Band; leave already-human labels untouched."""
    if not isinstance(text, str) or not text:
        return text
    key = text.strip().lower()
    if key in _CHART_LABELS:
        return _CHART_LABELS[key]
    if "_" in text:
        return " ".join(w.capitalize() for w in text.split("_"))
    return text


def show(fig) -> None:
    """Plotly chart: Warm Stone polish — transparent paper (white #FFFFFF card
    shows), warm plot canvas (#FAF9F6) on cartesian charts with clean light
    #E8E8EA gridlines, dark Inter text (#111827 titles, #3F3F46 ticks/legend),
    crisp 2px white segment borders on donut/treemap. Version-robust rendering."""
    _CART = {"scatter", "scattergl", "bar", "histogram", "histogram2d",
             "histogram2dcontour", "box", "violin", "heatmap", "contour",
             "waterfall", "ohlc", "candlestick"}
    _is_cart = any(getattr(_tr, "type", None) in _CART for _tr in fig.data)
    try:
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FAF9F6" if _is_cart else "rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", color="#111827", size=12),
            margin=dict(l=10, r=16, t=50, b=10),
            title_font=dict(family="Plus Jakarta Sans, Inter, sans-serif",
                            color="#111827", size=14),
            legend=dict(font=dict(color="#3F3F46", size=11),
                        bgcolor="rgba(0,0,0,0)", itemsizing="constant",
                        itemwidth=24, borderwidth=0),
        )
        if _is_cart:
            fig.update_xaxes(gridcolor="#E8E8EA", zerolinecolor="#E8E8EA",
                             linecolor="#CBD5E1",
                             tickfont=dict(color="#3F3F46", size=11),
                             title_font=dict(color="#111827", size=12))
            fig.update_yaxes(gridcolor="#E8E8EA", zerolinecolor="#E8E8EA",
                             linecolor="#CBD5E1",
                             tickfont=dict(color="#3F3F46", size=11),
                             title_font=dict(color="#111827", size=12))
        for _tr in fig.data:
            if getattr(_tr, "type", None) in ("treemap", "pie", "sunburst"):
                _tr.marker.line.width = 2
                _tr.marker.line.color = "#FFFFFF"
    except Exception:
        pass
    # humanize snake_case axis / legend / trace labels (tenure_band → Tenure Band)
    try:
        for _ax in ("xaxis", "yaxis", "xaxis2", "yaxis2", "xaxis3", "yaxis3"):
            _axo = getattr(fig.layout, _ax, None)
            if _axo is not None and getattr(_axo.title, "text", None):
                _axo.title.text = _humanize_label(_axo.title.text)
        _leg = fig.layout.legend
        if _leg is not None and getattr(_leg.title, "text", None):
            _leg.title.text = _humanize_label(_leg.title.text)
        for _tr in fig.data:
            _nm = getattr(_tr, "name", None)
            if isinstance(_nm, str):
                _hn = _humanize_label(_nm)
                if _hn != _nm:
                    _tr.name = _hn
            _cb = getattr(getattr(_tr, "marker", None), "colorbar", None)
            if _cb is not None and getattr(_cb.title, "text", None):
                _cb.title.text = _humanize_label(_cb.title.text)
    except Exception:
        pass
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def show_table(frame: pd.DataFrame) -> None:
    try:
        st.dataframe(frame, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(frame, use_container_width=True, hide_index=True)


def kpi(column, label: str, value: str, sub: str, color: str, icon: str = "",
        color2: str = "", insight: str = "") -> None:
    # icon / color2 kept for call compatibility; the redesigned card uses a
    # crisp white surface, a tabular-nums number, and an inline semantic accent.
    ctx = (f' · <span class="ctx" style="color:{color}">{insight}</span>'
           if insight else "")
    column.markdown(
        f'<div class="kpi"><div class="l">{label}</div>'
        f'<div class="v">{value}</div>'
        f'<div class="s">{sub}{ctx}</div></div>', unsafe_allow_html=True)


def section(title: str, subtitle: str = "", icon: str = "") -> None:
    # icon kept for call compatibility; clean header = title + muted subtitle
    # above a 1px hairline (no colored accent bar).
    st.markdown(
        f'<div class="sec"><h3>{title}</h3><span>{subtitle}</span></div>',
        unsafe_allow_html=True)


def sb_head(text: str) -> None:
    st.sidebar.markdown(f'<div class="sb-head">{text}</div>', unsafe_allow_html=True)


def sb_grp(text: str) -> None:
    """Tiny muted micro-group label for the sidebar navigation."""
    st.sidebar.markdown(f'<div class="sb-grp">{text}</div>', unsafe_allow_html=True)


def sb_badge(value: str, label: str) -> None:
    st.sidebar.markdown(
        f'<div class="sb-badge"><b>{value}</b> {label}</div>', unsafe_allow_html=True)


def sb_status(html_text: str) -> None:
    st.sidebar.markdown(
        f'<div class="sb-status"><span class="sb-dot"></span>'
        f'<span class="t">{html_text}</span></div>', unsafe_allow_html=True)


def model_abbr(name: str) -> str:
    """Compact model label for the status pill (e.g. Logistic Regression → LR)."""
    key = name.strip().lower()
    table = {"logistic regression": "LR", "logistic": "LR",
             "random forest": "RF", "gradient boosting": "GBM",
             "xgboost": "XGB", "lightgbm": "LGBM", "catboost": "CB"}
    if key in table:
        return table[key]
    return "".join(w[0] for w in key.replace("-", " ").split() if w)[:4].upper() or "ML"


@st.cache_data(show_spinner=False)
def build_features_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return prepare_features(frame).reset_index(drop=True)


try:
    data, shap_df, meta = load_dashboard_data()
except (FileNotFoundError, RuntimeError) as error:
    st.error(str(error))
    st.stop()

SHAP_COLUMNS = [c for c in shap_df.columns if c != "customer_id"]
MIN_IMPACT = 0.05
MEDIUM_T, HIGH_T = meta["risk_thresholds"]["medium"], meta["risk_thresholds"]["high"]
X_all = build_features_frame(data)

# ---------- Sidebar ----------
# Navigation first (top of sidebar) — grouped, no radio circles. The active
# page is a DISABLED button styled as a #27272A fill + #FFFFFF text + #0D9488
# left bar; inactive items are clean links with a #27272A hover. Single source
# of truth is st.session_state["nav_page"], set via on_click (no page reload, so
# the Contract / Internet / Tenure filters and selected customer persist).
if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Executive Overview"
page = st.session_state["nav_page"]

_NAV_GROUPS = [
    ("OVERVIEW", ["Executive Overview", "Customer Analytics", "Subgroups"]),
    ("DECISIONING", ["Churn Prediction", "Explainable AI", "AI Retention Advisor",
                     "What-if", "Campaign"]),
    ("MODEL & DATA", ["Upload & Score", "Model Comparison", "Survival & Value",
                      "Model Card", "Personas", "Reports", "Monitoring"]),
]


def _nav_to(value: str) -> None:
    st.session_state["nav_page"] = value


for _gi, (_gname, _gpages) in enumerate(_NAV_GROUPS):
    sb_grp(_gname)
    for _pi, _p in enumerate(_gpages):
        st.sidebar.button(
            _p, key=f"nav_{_gi}_{_pi}", use_container_width=True,
            disabled=(_p == page), on_click=_nav_to, args=(_p,))

st.sidebar.divider()
sb_head("Filters")
contracts = st.sidebar.multiselect("Contract", sorted(data["contract"].unique()),
                                   default=sorted(data["contract"].unique()))
internet = st.sidebar.multiselect("Internet service", sorted(data["internet_service"].unique()),
                                  default=sorted(data["internet_service"].unique()))
tenure_max = int(data["tenure_months"].max())
tenure_range = st.sidebar.slider("Tenure (months)", 0, tenure_max, (0, tenure_max),
                                 key="tenure_filter_v2")

filtered = data[data["contract"].isin(contracts) & data["internet_service"].isin(internet)
                & data["tenure_months"].between(*tenure_range)]
if filtered.empty:
    st.warning("No customers match these filters.")
    st.stop()
active = filtered[filtered["churn"] == 0]
sb_badge(f"{len(filtered):,}", f"selected · of {len(data):,}")

st.sidebar.divider()
sb_head("Selected customer")
typed = st.sidebar.text_input("Customer ID", placeholder="e.g. 5150-ITWWB").strip()
ranked_ids = filtered.sort_values("churn_probability", ascending=False)["customer_id"].tolist()
chosen = typed if typed else st.sidebar.selectbox("...or pick (highest risk first)", ranked_ids)
if chosen not in set(data["customer_id"]):
    st.sidebar.error(f"Customer '{chosen}' not found.")
    st.stop()

# model status badge pinned at the bottom of the sidebar
sb_status(f"Model Ready · <b>{model_abbr(meta['model_name'])}</b> (θ = <b>{meta['threshold']:.2f}</b>)")

# ---------- Hero (with Export Report) ----------
_export_cols = ["customer_id", "churn_probability", "risk_level", "monthly_charges",
                "revenue_at_risk", "contract", "tenure_months"]
_export_df = filtered.sort_values("churn_probability", ascending=False)[_export_cols]
_export_href = "data:text/csv;charset=utf-8," + urllib.parse.quote(_export_df.to_csv(index=False))

st.markdown(
    f'<div class="ws-header">'
    f'<div class="ws-title">'
    f'<h1>Customer Churn Intelligence</h1>'
    f'<div class="ws-sub">Predict who may leave, understand why, and act before revenue slips.</div>'
    f'</div>'
    f'<div class="ws-right">'
    f'<div class="ws-meta">{meta["model_name"]} · θ {meta["threshold"]:.2f} · '
    f'{len(filtered):,} / {len(data):,} selected</div>'
    f'<a class="ws-export" href="{_export_href}" download="churn_intelligence_report.csv">'
    f'{ICON_EXPORT}<span>Export Report</span></a>'
    f'</div></div>', unsafe_allow_html=True)

# Top horizontal tab bar removed — the 12 pages are now vertical sidebar
# navigation (the "NAVIGATION" radio above). Each section below is gated on
# `page`, so only the active page renders (cleaner, no clipped top tab row).


def customer_facts(customer_id: str) -> dict:
    """Facts for one customer from saved scores and SHAP (same shape as Phase 7)."""
    i = data.index[data["customer_id"] == customer_id][0]
    x, contrib, row = X_all.iloc[i], shap_df.iloc[i][SHAP_COLUMNS], data.iloc[i]

    def pick(series):
        return [{"feature": f, "description": describe_feature(f, x[f]), "impact": round(float(v), 3)}
                for f, v in series.items()]

    return {
        "customer_id": customer_id,
        "churn_probability": float(row["churn_probability"]),
        "risk_level": str(row["risk_level"]),
        "monthly_charges": float(row["monthly_charges"]),
        "revenue_at_risk": float(row["revenue_at_risk"]),
        "profile": {"tenure_months": int(x["tenure_months"]), "contract": str(x["contract"]),
                    "internet_service": str(x["internet_service"]),
                    "payment_method": str(x["payment_method"]),
                    "has_tech_support": bool(x["tech_support"]),
                    "has_online_security": bool(x["online_security"])},
        "drivers_up": pick(contrib[contrib >= MIN_IMPACT].sort_values(ascending=False).head(5)),
        "drivers_down": pick(contrib[contrib <= -MIN_IMPACT].sort_values().head(3)),
        "_contrib": contrib, "_x": x,
    }


def public(facts: dict) -> dict:
    return {k: v for k, v in facts.items() if not k.startswith("_")}


@st.cache_data(show_spinner="Writing the recommendation...")
def cached_recommendation(customer_id: str, use_llm: bool) -> dict:
    return generate_recommendation(public(customer_facts(customer_id)), use_llm)


# ---------- A. Executive Overview ----------
if page == "Executive Overview":
    section("Portfolio snapshot", "Active customers in the current filter")
    _churned = int(filtered["churn"].sum())
    _churn_rate = 100 * filtered["churn"].mean()
    _high_risk = int((active["risk_level"] == "High").sum())
    _rev_at_risk = float(active["revenue_at_risk"].sum())
    _pct_base = 100 * len(filtered) / len(data)
    _high_risk_share = 100 * _high_risk / max(len(active), 1)
    _avg_rev = _rev_at_risk / max(_high_risk, 1)
    k = st.columns(5)
    kpi(k[0], "Total customers", f"{len(filtered):,}", "in current filter",
        "#0D9488", ICON_USERS, "#0F766E", insight=f"{_pct_base:.0f}% of full base")
    kpi(k[1], "Churned", f"{_churned:,}", "already left",
        "#DC2626", ICON_LOGOUT, "#B91C1C", insight=f"{_churn_rate:.1f}% of segment")
    kpi(k[2], "Churn rate", f"{_churn_rate:.1f}%", "churned / total",
        "#D97706", ICON_TREND_DOWN, "#B45309", insight=f"{_churned:,} customers lost")
    kpi(k[3], "High-risk active", f"{_high_risk:,}", "can still be retained",
        "#DC2626", ICON_FLAME, "#B91C1C", insight=f"{_high_risk_share:.1f}% of active base")
    kpi(k[4], "Revenue at risk", f"${_rev_at_risk:,.0f}", "monthly, probability x charge",
        "#D97706", ICON_DOLLAR, "#B45309", insight=f"Avg ${_avg_rev:.2f} / high-risk user")
    st.caption("High-risk and revenue at risk cover ACTIVE customers. Scores for customers the "
               "model was trained on are slightly optimistic.")
    section("Risk & revenue mix", "Where the exposure concentrates")
    left, right = st.columns([1, 2])
    with left:
        show(charts.risk_donut(active))
    with right:
        show(charts.revenue_treemap(active))
    section("Lift & segments", "Model ranking quality and contract effect")
    left, right = st.columns(2)
    with left:
        show(charts.gain_curve(filtered))
    with right:
        show(charts.churn_rate_bar(filtered, "contract", "Churn rate by contract"))
    st.caption("Gain curve is computed on all customers in the filter, so it is slightly optimistic "
               "(the honest test-set result is in reports/model_evaluation.md).")

# ---------- B. Customer Analytics ----------
if page == "Customer Analytics":
    section("Distribution & segments", "How churn spreads across the base")
    c1, c2 = st.columns(2)
    with c1:
        show(charts.contract_tenure_heatmap(filtered))
    with c2:
        show(charts.churn_distribution(filtered))
    show(charts.risk_scatter(active))
    section("Service & billing signals", "Churn by plan, payment and tenure")
    c3, c4 = st.columns(2)
    with c3:
        show(charts.churn_rate_bar(filtered, "internet_service", "Churn by internet service"))
    with c4:
        show(charts.churn_rate_bar(filtered, "payment_method", "Churn by payment method"))
    c5, c6 = st.columns(2)
    with c5:
        show(charts.churn_rate_bar(filtered, "tenure_band", "Churn by tenure band"))
    with c6:
        show(charts.tenure_curve(filtered))
    show(charts.revenue_by_contract(filtered))

# ---------- C. Churn Prediction ----------
facts = customer_facts(chosen)
risk_color = {"High": "#DC2626", "Medium": "#D97706", "Low": "#0D9488"}[facts["risk_level"]]
if page == "Churn Prediction":
    st.markdown(f"### Customer {chosen} "
                f'<span class="badge" style="background:{risk_color}">{facts["risk_level"]} risk</span>',
                unsafe_allow_html=True)
    st.caption("MODEL PREDICTION (statistical model)")
    left, right = st.columns([1, 1])
    with left:
        show(charts.probability_gauge(facts["churn_probability"], MEDIUM_T, HIGH_T))
    with right:
        m1, m2 = st.columns(2)
        kpi(m1, "Monthly charge", f"${facts['monthly_charges']:,.2f}", "current bill",
            "#0D9488", ICON_CARD, "#0F766E",
            insight=f"{facts['profile']['contract']} · {facts['profile']['tenure_months']}mo tenure")
        kpi(m2, "Revenue at risk", f"${facts['revenue_at_risk']:,.2f}", "per month, estimate",
            "#DC2626", ICON_DOLLAR, "#B91C1C",
            insight=f"{facts['churn_probability'] * 100:.0f}% churn probability")
        st.write("")
        st.markdown("**Main factors raising the risk**")
        for d in facts["drivers_up"] or [{"description": "None above the impact threshold"}]:
            st.markdown(f'<div class="driver" style="--dc:#DC2626"><span class="m">{ICON_ARROW_UP}</span>'
                        f'<span>{d["description"]}</span></div>', unsafe_allow_html=True)
        for d in facts["drivers_down"]:
            st.markdown(f'<div class="driver" style="--dc:#0D9488"><span class="m">{ICON_ARROW_DOWN}</span>'
                        f'<span>{d["description"]} <i style="color:var(--muted)">(lowers risk)</i></span></div>',
                        unsafe_allow_html=True)
    st.caption(f"Risk tiers: Medium at {MEDIUM_T:.2f} or above, High at {HIGH_T:.2f} or above.")
    if int(data.loc[data["customer_id"] == chosen, "churn"].iloc[0]) == 1:
        st.info("This customer has already churned in the dataset.")

# ---------- D. Explainable AI ----------
if page == "Explainable AI":
    section("Global vs local drivers", "Model-wide importance versus this customer")
    left, right = st.columns(2)
    with left:
        show(charts.shap_global_bar(shap_df))
    with right:
        descriptions = {f: describe_feature(f, facts["_x"][f]) for f in SHAP_COLUMNS}
        show(charts.shap_waterfall(facts["_contrib"], descriptions))
    st.caption("SHAP values are in log-odds and describe what the MODEL does, not what causes churn. "
               f"Right chart: customer {chosen}.")

# ---------- E. AI Retention Advisor ----------
if page == "AI Retention Advisor":
    section("Recommendation", f"Personalised retention plan for {chosen}")
    provider = get_provider()
    use_llm = st.checkbox(
        f"Use the LLM ({provider}) for this recommendation" if provider
        else "LLM not configured (using the rule-based engine)",
        value=False, disabled=provider is None)
    rec = cached_recommendation(chosen, use_llm)
    st.markdown(f"**RECOMMENDATION** "
                f'<span class="pill-chip">{rec["source"]}</span>  |  priority: '
                f"**{rec['priority']}**", unsafe_allow_html=True)
    st.write(rec["recommendation"])
    st.write(f"**Suggested action:** {rec['suggested_action']}")
    st.write(f"**Expected objective:** {rec['expected_objective']}")

    st.divider()
    section("Contact list", "Highest revenue at risk — call these first")
    n = st.slider("Number of customers", 5, 100, 20, key="contact_n")
    top = active[active["risk_level"].isin(["High", "Medium"])].nlargest(n, "revenue_at_risk")
    rows = [generate_recommendation(public(customer_facts(cid)), False) for cid in top["customer_id"]]
    report = pd.DataFrame(rows)
    if report.empty:
        st.info("No High or Medium risk active customers in the current filter.")
    else:
        report["main_reasons"] = report["main_reasons"].apply("; ".join)
        show_table(report[["customer_id", "churn_probability", "risk_level", "priority",
                           "revenue_at_risk", "suggested_action", "expected_objective", "source"]])
        st.download_button("⬇ Download recommendation report (CSV)", report.to_csv(index=False),
                           file_name="retention_recommendations.csv", mime="text/csv")


# ---------- F. Upload & Score ----------
if page == "Upload & Score":
    upload_tab.render()


# ---------- G. What-if ----------
if page == "What-if":
    whatif_tab.render(data, chosen)

# ---------- H. Campaign simulator ----------
if page == "Campaign":
    campaign_tab.render(data, meta)

# ---------- I. Model card ----------
if page == "Model Card":
    model_card_tab.render(data, meta)

# ---------- J. Subgroups ----------
if page == "Subgroups":
    subgroups_tab.render(data, meta)

# ---------- K. Model comparison ----------
if page == "Model Comparison":
    comparison_tab.render(meta)

# ---------- L. Survival & value ----------
if page == "Survival & Value":
    survival_tab.render(data, chosen)

# ---------- M. Personas ----------
if page == "Personas":
    personas_tab.render(data, chosen)

# ---------- N. Reports ----------
if page == "Reports":
    filter_text = (f"{len(filtered):,} of {len(data):,} customers | contract: {', '.join(contracts)} | "
                   f"internet service: {', '.join(internet)} | "
                   f"tenure {tenure_range[0]} to {tenure_range[1]} months")
    reports_tab.render(filtered, data, meta, X_all, shap_df, filter_text)

# ---------- O. Monitoring ----------
if page == "Monitoring":
    monitoring_tab.render(data, filtered, X_all, meta)

# ---------- Footer (always at the bottom of the main canvas) ----------
st.markdown(f'<div class="foot">Model: <b>{meta["model_name"]}</b> · threshold <b>{meta["threshold"]:.2f}</b> · '
            'Business assumptions (offer cost, success rate) are estimates, not dataset facts · '
            'Associations, not causes</div>', unsafe_allow_html=True)