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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@500;600;700;800&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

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
h1, h2, h3, h4, .sec h3, .sb-head, .sb-grp { font-family:'Plus Jakarta Sans','Inter',sans-serif; }
.kpi .v, .sb-badge b, .ws-meta,
[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums;
  font-family:'IBM Plex Mono','SF Mono',ui-monospace,Menlo,monospace; }

/* st.metric + st.columns containment: keep each metric inside its OWN column so
   a long value (Model card "5,634 customers") wraps to a second line within the
   column ("5,634" / "customers") instead of expanding the column and spilling
   sideways into the neighbouring "Decision threshold" (0.27) metric. Columns
   get min-width:0 (so they can shrink) + a 1rem gap; the metric box clips any
   residual overflow; the value wraps (no nowrap, no ellipsis). Font size,
   colour and the IBM Plex Mono / tabular-nums typography are unchanged. */
[data-testid="stHorizontalBlock"] { gap: 1rem !important; }
[data-testid="stHorizontalBlock"] > [data-testid="column"],
[data-testid="stHorizontalBlock"] > div { min-width: 0 !important; }
[data-testid="stMetric"] { min-width: 0; max-width: 100%; overflow: hidden; }
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] > div {
  white-space: normal !important; word-break: keep-all !important;
  overflow: hidden !important; text-overflow: clip !important;
  line-height: 1.15 !important;
}

/* "Trained on" split metric card (Model card) — big mono number + small inline
   unit. Inert until model_card_tab renders a <div class="mc-card"> (see the
   snippet in the chat reply); scoped so the other three st.metric cards are
   untouched. If "5,634" looks larger/smaller than the neighbouring "0.27"/"17",
   nudge .mc-value font-size to match your Streamlit version's st.metric value. */
.mc-card { padding: 0; }
.mc-card .mc-label { font-size:.8rem; color:#71717A; font-weight:600;
  letter-spacing:.01em; margin-bottom:.3rem; line-height:1.2; }
.mc-card .mc-numrow { display:flex; align-items:baseline; flex-wrap:nowrap; white-space:nowrap; }
.mc-card .mc-value { display:inline; font-family:'IBM Plex Mono','SF Mono',ui-monospace,Menlo,monospace;
  font-size:1.6rem; font-weight:600; color:#111827; line-height:1.15;
  font-variant-numeric:tabular-nums; letter-spacing:-0.02em; white-space:nowrap; }
.mc-card .mc-unit { display:inline; font-family:'Inter',sans-serif; font-size:.9rem; font-weight:500;
  color:#71717A; margin-left:.35rem; white-space:nowrap; vertical-align:baseline; }

/* ---- Scrollbar ---- */
::-webkit-scrollbar { width:10px; height:10px; }
::-webkit-scrollbar-track { background:transparent; }
::-webkit-scrollbar-thumb { background:var(--border-strong); border-radius:999px;
  border:2px solid transparent; background-clip:padding-box; }
::-webkit-scrollbar-thumb:hover { background:var(--teal); background-clip:padding-box; }

/* ============ SIDEBAR — Rich Charcoal (#18181B → #27272A) + Forest Teal depth ============ */
[data-testid="stSidebar"] {
  position:relative;
  background:#111418 !important;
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
  background:#FFFFFF !important; color:#111827 !important;
  border:1px solid #CBD5E1 !important; border-radius:9px;
  font-family:'IBM Plex Mono','SF Mono',ui-monospace,Menlo,monospace !important; }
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
.sb-status .t b { color:#99F6E4 !important; font-variant-numeric:tabular-nums; font-family:'IBM Plex Mono','SF Mono',ui-monospace,Menlo,monospace; }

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
   a #1F2937 fill + crisp #FFFFFF text + #0D9488 left indicator. Inactive items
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
  background:#1F2937 !important; color:#FFFFFF !important; font-weight:600 !important;
  border-left:3px solid #0D9488 !important; opacity:1 !important; cursor:default !important; }

/* ============ WORKSPACE HEADER — crisp, on the warm canvas (no dark box) ============ */
.ws-header {
  display:flex; align-items:flex-end; justify-content:space-between; gap:1.5rem;
  padding:.1rem 0 .9rem; margin-bottom:.4rem; border-bottom:1px solid #E4E4E7;
}
.ws-title { min-width:0; }
.ws-header h1 {
  margin:0; font-size:24px; font-weight:600; letter-spacing:-0.02em; color:#111827;
  line-height:1.15; font-family:'Plus Jakarta Sans','Inter',sans-serif;
}
.ws-sub { margin:.3rem 0 0; font-size:.85rem; color:#52525B; line-height:1.4; }
.ws-right { display:flex; align-items:center; gap:1rem; flex-shrink:0; }
.ws-meta {
  font-family:'IBM Plex Mono','SF Mono',ui-monospace,Menlo,monospace;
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

/* ============ TAB PAGE HEADER — title + subtitle block. Mirrors the What-if /
   Model card page headings: Plus Jakarta Sans bold, #111827, -0.02em; muted
   body subtitle (13.5px #6B7280, capped at 75ch). Used at the top of the
   Executive Overview tab so it shares the other tabs' page-heading structure. */
.tab-head { margin:.2rem 0 .3rem; }
.tab-head .t { margin:0; font-family:'Plus Jakarta Sans','Inter',sans-serif;
  font-size:26px; font-weight:700; color:#111827; letter-spacing:-0.02em; line-height:1.15; }
.tab-head .d { margin:.3rem 0 0; font-family:'Inter',sans-serif; font-size:13.5px;
  color:#4B5563; line-height:1.5; max-width:80ch; }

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
  padding:.8rem .75rem; box-shadow:0 1px 2px rgba(24,24,27,.04); height:100%;
  transition:box-shadow .2s ease, border-color .2s ease;
}
.kpi:hover { border-color:#D4D4D8; box-shadow:0 2px 8px rgba(24,24,27,.07); }
.kpi .l { font-size:.66rem; color:#71717A; text-transform:uppercase;
  letter-spacing:.07em; font-weight:600; }
.kpi .v { font-size:1.65rem; font-weight:600; color:#111827; line-height:1.15;
  margin-top:.3rem; letter-spacing:-0.02em; font-variant-numeric:tabular-nums; }
.kpi .s { font-size:.6rem; color:#71717A; margin-top:.3rem; line-height:1.3;
  white-space:nowrap; overflow:hidden; word-break:keep-all; }
.kpi .ctx { font-weight:600; }

/* KPI/section caption — small muted fine print (12px #71717A). Scoped to the
   main canvas so sidebar captions keep their own light-on-dark treatment. */
section[data-testid="stMain"] .stCaption,
section[data-testid="stMain"] [data-testid="stCaption"],
.main .stCaption, .main [data-testid="stCaption"] {
  font-size:12px !important; color:#71717A !important; line-height:1.45 !important; }

/* ============ Section header — paired title+subtitle block, hairline below ============ */
.sec { margin:1.2rem 0 1rem; }
.sec .sec-hd { padding-bottom:.5rem; border-bottom:1px solid #E4E4E7; }
.sec h3 { margin:0; font-size:15px; color:#111827; font-weight:600; line-height:1.2; letter-spacing:-0.02em; border:none; }
.sec span { display:block; font-size:12.5px; color:#71717A; margin-top:.18rem; }

/* ============ Chart cards ============ */
[data-testid="stPlotlyChart"] { background:#FFFFFF; border:1px solid #E4E4E7;
  border-radius:var(--r); padding:.6rem .75rem .65rem; box-shadow:var(--sh-sm);
  margin-bottom:.5rem;
  transition:box-shadow .2s ease, border-color .2s ease; }
[data-testid="stPlotlyChart"]:hover { border-color:#D4D4D8;
  box-shadow:0 4px 14px -6px rgba(24,24,27,.12); }

/* ============ Dataframe / tables — tabular-nums + crisp header ============ */
[data-testid="stDataFrame"] { border:1px solid var(--border); border-radius:var(--r);
  overflow:hidden; box-shadow:var(--sh-sm); }
[data-testid="stDataFrame"] [data-testid="stTable"] thead th {
  background:var(--surface-3) !important; color:var(--text-2); font-weight:600; }
[data-testid="stDataFrame"] [data-testid="stTable"] td,
[data-testid="stDataFrame"] [data-testid="stTable"] th,
[data-testid="stTable"] td, [data-testid="stTable"] th,
.stTable td, .stTable th { font-variant-numeric: tabular-nums; }

/* ============ Empty / sparse-filter state ============ */
.empty-state { background:#FFFFFF; border:1px solid #E4E4E7; border-radius:12px;
  padding:2.4rem 2rem; margin:1.5rem auto; max-width:560px; text-align:center;
  box-shadow:0 1px 2px rgba(24,24,27,.04); }
.empty-state .et { font-family:'Plus Jakarta Sans','Inter',sans-serif; font-size:1.15rem;
  font-weight:700; color:#111827; letter-spacing:-0.01em; }
.empty-state .ed { font-size:.9rem; color:#71717A; line-height:1.5; margin:.5rem auto 1.3rem;
  max-width:48ch; }

/* ============ Compact selected-customer context strip ============ */
.cstrip { display:flex; flex-wrap:wrap; align-items:center; gap:.3rem 1rem;
  background:#FFFFFF; border:1px solid #E4E4E7; border-radius:8px;
  padding:.5rem .9rem; margin:.25rem 0 1.1rem;
  box-shadow:0 1px 2px rgba(24,24,27,.04); }
.cstrip .grp { display:flex; flex-direction:column; gap:.08rem; line-height:1.2; }
.cstrip .lbl { font-size:.6rem; color:#71717A; text-transform:uppercase;
  letter-spacing:.08em; font-weight:700; }
.cstrip .val { font-size:.92rem; color:#111827; font-weight:600; }
.cstrip .val.mono { font-family:'IBM Plex Mono','SF Mono',ui-monospace,Menlo,monospace;
  font-variant-numeric:tabular-nums; }
.cstrip .sep { width:1px; height:1.15rem; background:#E4E4E7; flex-shrink:0; }
.cstrip .badge { padding:.18rem .6rem; font-size:.72rem; }

/* ============ Reading width — cap long paragraphs/notes (~72ch) so wide
   screens stay scannable. KPI / section / driver / strip blocks are not <p>,
   so their layouts are untouched. ============ */
section[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
.main [data-testid="stMarkdownContainer"] p { max-width:72ch; }

/* ============ Part 2: segment action shortcuts (Executive Overview) ============ */
.seg-actions { display:flex; align-items:center; gap:.6rem; flex-wrap:wrap;
  background:#FFFFFF; border:1px solid #E4E4E7; border-radius:8px;
  padding:.5rem .8rem; margin:.4rem 0 1rem; box-shadow:0 1px 2px rgba(24,24,27,.04); }
.seg-actions .lbl { font-size:.72rem; color:#71717A; font-weight:600;
  text-transform:uppercase; letter-spacing:.06em; margin-right:.2rem; }

/* ============ Part 3: What-if simulation impact card ============ */
.wf-card { background:#FFFFFF; border:1px solid #E4E4E7; border-radius:8px;
  padding:1rem 1.1rem; margin:.4rem 0 1.1rem; box-shadow:0 1px 2px rgba(24,24,27,.04); }
.wf-head { font-family:'Plus Jakarta Sans','Inter',sans-serif; font-size:.95rem;
  font-weight:700; color:#111827; margin:0 0 .65rem; }
.wf-row { display:flex; align-items:baseline; gap:.5rem .9rem; flex-wrap:wrap; }
.wf-grp { display:flex; flex-direction:column; gap:.1rem; line-height:1.15; }
.wf-lbl { font-size:.62rem; color:#71717A; text-transform:uppercase;
  letter-spacing:.07em; font-weight:700; }
.wf-big { font-family:'IBM Plex Mono','SF Mono',ui-monospace,Menlo,monospace;
  font-size:1.45rem; font-weight:600; color:#111827; font-variant-numeric:tabular-nums;
  letter-spacing:-0.01em; }
.wf-arrow { font-size:1.1rem; color:#9CA3AF; align-self:center; }
.wf-delta { display:inline-flex; align-items:center; padding:.22rem .65rem;
  border-radius:999px; font-size:.78rem; font-weight:700; font-variant-numeric:tabular-nums; }
.wf-delta.down { background:#CCFBF1; color:#0F766E; }
.wf-delta.up { background:#FEE2E2; color:#B91C1C; }
.wf-bars { display:flex; flex-direction:column; gap:.5rem; margin-top:.85rem; }
.wf-bar-row { display:flex; align-items:center; gap:.6rem; }
.wf-bar-lbl { font-size:.68rem; color:#71717A; font-weight:600; min-width:4.5rem; }
.wf-bar-bg { flex:1; height:9px; background:#F4F3EF; border-radius:999px; overflow:hidden; }
.wf-bar-fill { height:100%; border-radius:999px; }
.wf-bar-val { font-family:'IBM Plex Mono','SF Mono',ui-monospace,Menlo,monospace;
  font-size:.74rem; color:#111827; font-variant-numeric:tabular-nums; min-width:3rem; text-align:right; }

/* ============ Part 4: AI Retention Advisor 3-block layout ============ */
.adv-grid { display:grid; grid-template-columns:1fr 1fr; gap:.9rem; margin:.4rem 0 1rem; }
.adv-block { background:#FFFFFF; border:1px solid #E4E4E7; border-radius:8px;
  padding:.8rem .95rem; box-shadow:0 1px 2px rgba(24,24,27,.04); }
.adv-block .h { font-family:'Plus Jakarta Sans','Inter',sans-serif; font-size:.82rem;
  font-weight:700; color:#111827; margin:0 0 .5rem; }
.adv-drivers { list-style:none; padding:0; margin:0; }
.adv-drivers li { display:flex; align-items:baseline; gap:.5rem; font-size:.84rem;
  color:#374151; padding:.28rem 0; border-bottom:1px solid #F4F3EF; }
.adv-drivers li:last-child { border-bottom:none; }
.adv-drivers .w { font-family:'IBM Plex Mono','SF Mono',ui-monospace,Menlo,monospace;
  font-size:.74rem; color:#DC2626; font-weight:600; font-variant-numeric:tabular-nums; margin-left:auto; }
.adv-offer .t { font-size:.9rem; font-weight:600; color:#111827; margin-bottom:.3rem; }
.adv-offer .d { font-size:.82rem; color:#4B5563; line-height:1.5; }
.adv-offer .e { font-size:.78rem; color:#0F766E; font-weight:600; margin-top:.4rem; }
@media (max-width:720px){ .adv-grid { grid-template-columns:1fr; } }

/* ============ Part 5: Campaign ROI calculator ============ */
.roi-kpi { background:#FFFFFF; border:1px solid #E4E4E7; border-radius:8px;
  padding:.7rem .85rem; box-shadow:0 1px 2px rgba(24,24,27,.04); height:100%; }
.roi-kpi .l { font-size:.64rem; color:#71717A; text-transform:uppercase;
  letter-spacing:.07em; font-weight:700; }
.roi-kpi .v { font-family:'IBM Plex Mono','SF Mono',ui-monospace,Menlo,monospace;
  font-size:1.3rem; font-weight:600; color:#111827; font-variant-numeric:tabular-nums;
  letter-spacing:-0.01em; margin-top:.15rem; }
.roi-kpi .v.roi { color:#0D9488; }
.roi-kpi .u { font-size:.72rem; color:#9CA3AF; margin-left:.2rem; font-weight:500; }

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


# Standard semantic chart palette — applied by show() so risk / churn colours
# stay consistent across every chart in every tab (Low/Active=teal, Medium=amber,
# High/Churned=red). Name-matched bar/line/scatter traces are remapped; pie /
# treemap keep their per-category colours (charts.py already uses this standard).
_SEM_COLORS = {"low": "#0D9488", "medium": "#D97706", "high": "#DC2626",
               "churned": "#DC2626", "churn": "#DC2626", "yes": "#DC2626",
               "active": "#0D9488", "retained": "#0D9488", "no": "#0D9488",
               "stayed": "#0D9488"}


def show(fig, margin=None) -> None:
    """Plotly chart: Warm Stone polish — transparent paper (white #FFFFFF card
    shows), warm plot canvas (#FAF9F6) on cartesian charts with clean light
    #E8E8EA gridlines, dark Inter text (#111827 titles, #3F3F46 ticks/legend),
    crisp 2px white segment borders on donut/treemap. Version-robust rendering.
    `margin` overrides the default per-chart (more right/top room for gauges and
    long reference labels); titles longer than 40 chars drop to a 12px font so
    they do not clip on the right edge."""
    _CART = {"scatter", "scattergl", "bar", "histogram", "histogram2d",
             "histogram2dcontour", "box", "violin", "heatmap", "contour",
             "waterfall", "ohlc", "candlestick"}
    _is_cart = any(getattr(_tr, "type", None) in _CART for _tr in fig.data)
    _ttext = str(getattr(fig.layout.title, "text", None) or "")
    _tsize = 12 if len(_ttext) > 40 else 14
    _m = margin if margin is not None else dict(l=10, r=28, t=54, b=46)
    try:
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FAF9F6" if _is_cart else "rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", color="#111827", size=12),
            margin=_m,
            title_font=dict(family="Plus Jakarta Sans, Inter, sans-serif",
                            color="#111827", size=_tsize),
            colorway=["#0D9488", "#D97706", "#DC2626", "#0F766E", "#B45309",
                      "#B91C1C", "#5EEAD4", "#FBBF24"],
            legend=dict(orientation="h", xanchor="center", x=0.5, y=-0.16,
                        yanchor="top", font=dict(color="#3F3F46", size=11),
                        bgcolor="rgba(0,0,0,0)", itemsizing="constant",
                        itemwidth=24, borderwidth=0, traceorder="normal"),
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
            _t = getattr(_tr, "type", None)
            if _t in ("treemap", "pie", "sunburst"):
                _tr.marker.line.width = 2
                _tr.marker.line.color = "#FFFFFF"
            else:
                # Standardize risk / churn colours by trace name so every tab
                # shares one palette (Low/Active=teal, Medium=amber, High/Churn=red).
                _nm = (getattr(_tr, "name", None) or "").strip().lower()
                _sc = _SEM_COLORS.get(_nm)
                if _sc:
                    try: _tr.marker.color = _sc
                    except Exception: pass
                    try: _tr.line.color = _sc
                    except Exception: pass
            if _t == "treemap":
                # hide the dark breadcrumb pathbar above the treemap plot area
                try: _tr.pathbar.visible = False
                except Exception: pass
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
    _CFG = dict(displayModeBar=False)
    try:
        st.plotly_chart(fig, width="stretch", config=_CFG)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config=_CFG)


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
    # icon kept for call compatibility. Title + subtitle are one tightly paired
    # block (.sec-hd); the 1px hairline is the bottom edge of that block, so it
    # sits below the pair — never between the title and its subtitle.
    st.markdown(
        f'<div class="sec"><div class="sec-hd"><h3>{title}</h3><span>{subtitle}</span></div></div>',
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
# page is a DISABLED button styled as a #1F2937 fill + #FFFFFF text + #0D9488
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
                                   default=sorted(data["contract"].unique()),
                                   key="filter_contract")
internet = st.sidebar.multiselect("Internet service", sorted(data["internet_service"].unique()),
                                  default=sorted(data["internet_service"].unique()),
                                  key="filter_internet")
tenure_max = int(data["tenure_months"].max())
tenure_range = st.sidebar.slider("Tenure (months)", 0, tenure_max, (0, tenure_max),
                                 key="tenure_filter_v2")

filtered = data[data["contract"].isin(contracts) & data["internet_service"].isin(internet)
                & data["tenure_months"].between(*tenure_range)]
def _reset_filters() -> None:
    """Restore Contract / Internet / Tenure to their full-base defaults. Runs as
    an on_click callback before the next run, so the sidebar widgets pick up the
    reset values cleanly (no widget/session-state write-after-render conflict)."""
    st.session_state["filter_contract"] = sorted(data["contract"].unique())
    st.session_state["filter_internet"] = sorted(data["internet_service"].unique())
    st.session_state["tenure_filter_v2"] = (0, int(data["tenure_months"].max()))


if filtered.empty:
    st.markdown(
        '<div class="empty-state"><div class="et">No customers match the current filters</div>'
        '<div class="ed">The Contract, Internet service, or Tenure combination is too narrow. '
        'Broaden one of them, or reset to the full base.</div></div>',
        unsafe_allow_html=True)
    st.button("Reset filters", key="reset_filters", on_click=_reset_filters)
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
    f'<div class="ws-meta">{meta["model_name"]} · threshold {meta["threshold"]:.2f} · '
    f'{len(filtered):,} / {len(data):,} selected</div>'
    f'<a class="ws-export" href="{_export_href}" download="churn_intelligence_report.csv">'
    f'{ICON_EXPORT}<span>Export Report</span></a>'
    f'</div></div>', unsafe_allow_html=True)

# Calm, non-blocking notice when a filter combination is valid but very sparse —
# keeps the page readable instead of leaving near-empty chart cards.
if 0 < len(filtered) < 10:
    st.info(f"Only {len(filtered):,} customers match the current filter — some charts may "
            f"look sparse. Widen Contract, Internet service, or Tenure to broaden the view.")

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


def customer_strip(customer_id: str, facts: dict) -> None:
    """Compact one-line context strip for customer-focused tabs — ID, risk level,
    tenure, monthly charge and churn status — so the active customer stays
    visible without scrolling back to the sidebar."""
    _rc = {"High": "#DC2626", "Medium": "#D97706", "Low": "#0D9488"}[facts["risk_level"]]
    _churn = int(data.loc[data["customer_id"] == customer_id, "churn"].iloc[0])
    _churn_txt, _churn_c = ("Churned", "#DC2626") if _churn == 1 else ("Active", "#0D9488")
    st.markdown(
        f'<div class="cstrip">'
        f'<div class="grp"><span class="lbl">Customer</span>'
        f'<span class="val mono">{customer_id}</span></div><span class="sep"></span>'
        f'<div class="grp"><span class="lbl">Risk</span>'
        f'<span class="badge" style="background:{_rc}">{facts["risk_level"]}</span></div>'
        f'<span class="sep"></span>'
        f'<div class="grp"><span class="lbl">Tenure</span>'
        f'<span class="val mono">{facts["profile"]["tenure_months"]} mo</span></div>'
        f'<span class="sep"></span>'
        f'<div class="grp"><span class="lbl">Monthly charge</span>'
        f'<span class="val mono">${facts["monthly_charges"]:,.2f}</span></div>'
        f'<span class="sep"></span>'
        f'<div class="grp"><span class="lbl">Status</span>'
        f'<span class="val" style="color:{_churn_c}">{_churn_txt}</span></div>'
        f'</div>', unsafe_allow_html=True)


def _whatif_simulator(chosen: str, facts: dict) -> None:
    """In-app What-if simulator with a live Before→After impact card. The model
    callable is not exposed in app.py and whatif_tab.py is not editable in this
    sandbox, so the simulated probability is a SHAP-decomposition ESTIMATE: it
    starts from the customer's real baseline log-odds (data["churn_probability"]),
    subtracts the model's expected value, and re-adds the population-mean SHAP
    contribution for each lever the user changes. Grounded in the model's own
    SHAP values (not a heuristic guess), it approximates model.predict_proba on
    the modified row. The caller wraps this in try/except so the real whatif_tab
    runs as a fallback if anything is off."""
    import math
    p0 = float(facts["churn_probability"])
    z0 = math.log(p0 / (1.0 - p0)) if 0.0 < p0 < 1.0 else 0.0
    _contrib = facts["_contrib"]
    _x = facts["_x"]
    base = z0 - float(_contrib.sum())
    _FEATS = ["contract", "payment_method", "tech_support",
              "online_security", "paperless_billing"]

    def _opts(feat):
        return sorted(X_all[feat].dropna().unique().tolist(), key=str)

    def _mean_shap(feat, val):
        _mask = (X_all[feat].values == val)
        if _mask.sum() == 0:
            return float(_contrib[feat])
        return float(shap_df[feat].values[_mask].mean())

    def _fmt(v):
        if v is True:
            return "Yes"
        if v is False:
            return "No"
        return str(v)

    _opt_cache = {f: _opts(f) for f in _FEATS}

    def _idx(feat, val):
        _o = _opt_cache[feat]
        return _o.index(val) if val in _o else 0

    section("Simulation levers",
            "Adjust contract, add-ons and billing to see the estimated risk shift")
    _r1a, _r1b = st.columns(2)
    _new_contract = _r1a.selectbox("Contract", _opt_cache["contract"],
        index=_idx("contract", _x["contract"]), format_func=_fmt, key="wf_contract")
    _new_payment = _r1b.selectbox("Payment method", _opt_cache["payment_method"],
        index=_idx("payment_method", _x["payment_method"]), format_func=_fmt, key="wf_payment")
    _r2a, _r2b, _r2c = st.columns(3)
    _new_tech = _r2a.selectbox("Tech support", _opt_cache["tech_support"],
        index=_idx("tech_support", _x["tech_support"]), format_func=_fmt, key="wf_tech")
    _new_sec = _r2b.selectbox("Online security", _opt_cache["online_security"],
        index=_idx("online_security", _x["online_security"]), format_func=_fmt, key="wf_sec")
    _new_paper = _r2c.selectbox("Paperless billing", _opt_cache["paperless_billing"],
        index=_idx("paperless_billing", _x["paperless_billing"]), format_func=_fmt, key="wf_paper")

    _vals = {"contract": _new_contract, "payment_method": _new_payment,
             "tech_support": _new_tech, "online_security": _new_sec,
             "paperless_billing": _new_paper}
    z_sim = base + sum(_mean_shap(f, _vals[f]) for f in _FEATS)
    p_sim = max(0.0, min(1.0, 1.0 / (1.0 + math.exp(-z_sim))))
    _delta_abs = p_sim - p0
    _delta_pct = (_delta_abs / p0 * 100.0) if p0 > 0 else 0.0
    _monthly = float(facts["monthly_charges"])
    _annual_protected = _monthly * 12.0 * max(0.0, p0 - p_sim)
    _is_drop = _delta_abs < 0
    _sim_c = "#0D9488" if _is_drop else "#DC2626"

    st.markdown(
        f'<div class="wf-card">'
        f'<div class="wf-head">Simulation impact · Before vs. After '
        f'<span style="font-size:.7rem;color:#9CA3AF;font-weight:500">(SHAP-based estimate)</span></div>'
        f'<div class="wf-row">'
        f'<div class="wf-grp"><span class="wf-lbl">Baseline risk</span>'
        f'<span class="wf-big">{p0*100:.1f}%</span></div>'
        f'<span class="wf-arrow">→</span>'
        f'<div class="wf-grp"><span class="wf-lbl">Simulated risk</span>'
        f'<span class="wf-big" style="color:{_sim_c}">{p_sim*100:.1f}%</span></div>'
        f'<span class="wf-delta {"down" if _is_drop else "up"}">'
        f'{"▼" if _is_drop else "▲"} {_delta_pct:+.1f}% risk</span>'
        f'<div class="wf-grp"><span class="wf-lbl">Annual revenue protected</span>'
        f'<span class="wf-big">${_annual_protected:,.0f}</span></div>'
        f'</div>'
        f'<div class="wf-bars">'
        f'<div class="wf-bar-row"><span class="wf-bar-lbl">Baseline</span>'
        f'<div class="wf-bar-bg"><div class="wf-bar-fill" style="width:{p0*100:.1f}%;background:#DC2626"></div></div>'
        f'<span class="wf-bar-val">{p0*100:.1f}%</span></div>'
        f'<div class="wf-bar-row"><span class="wf-bar-lbl">Simulated</span>'
        f'<div class="wf-bar-bg"><div class="wf-bar-fill" style="width:{p_sim*100:.1f}%;background:{_sim_c}"></div></div>'
        f'<span class="wf-bar-val">{p_sim*100:.1f}%</span></div>'
        f'</div></div>', unsafe_allow_html=True)
    if _delta_abs >= 0:
        st.caption("These levers do not lower this customer's estimated risk — try a longer "
                   "contract or adding tech support / online security for a bigger drop.")


@st.cache_data(show_spinner="Writing the recommendation...")
def cached_recommendation(customer_id: str, use_llm: bool) -> dict:
    return generate_recommendation(public(customer_facts(customer_id)), use_llm)


# ---------- A. Executive Overview ----------
if page == "Executive Overview":
    st.markdown(
        '<div class="tab-head">'
        '<div class="t">Executive Overview</div>'
        '<div class="d">High-level portfolio performance, churn risk distribution, '
        'and monthly revenue at risk across active customer segments. '
        'Use this view to spot high-exposure cohorts quickly and jump into '
        'targeted retention actions.</div>'
        '</div>', unsafe_allow_html=True)
    section("Portfolio snapshot", "Active customers in the current filter")
    _churned = int(filtered["churn"].sum())
    _churn_rate = 100 * filtered["churn"].mean()
    _high_risk = int((active["risk_level"] == "High").sum())
    _rev_at_risk = float(active["revenue_at_risk"].sum())
    _pct_base = 100 * len(filtered) / len(data)
    _high_risk_share = 100 * _high_risk / max(len(active), 1)
    _high_rev = active.loc[active["risk_level"] == "High", "revenue_at_risk"]
    _avg_rev = float(_high_rev.mean()) if len(_high_rev) else 0.0
    k = st.columns(5)
    kpi(k[0], "Total customers", f"{len(filtered):,}", "in current filter",
        "#0D9488", ICON_USERS, "#0F766E", insight=f"{_pct_base:.0f}% of full base")
    kpi(k[1], "Churned", f"{_churned:,}", "already left",
        "#DC2626", ICON_LOGOUT, "#B91C1C", insight=f"{_churn_rate:.1f}% of segment")
    kpi(k[2], "Churn rate", f"{_churn_rate:.1f}%", "churned / total",
        "#D97706", ICON_TREND_DOWN, "#B45309", insight=f"{_churned:,} customers lost")
    kpi(k[3], "High-risk active", f"{_high_risk:,}", "can still be retained",
        "#DC2626", ICON_FLAME, "#B91C1C", insight=f"{_high_risk_share:.1f}% of active base")
    kpi(k[4], "Revenue at risk", f"${_rev_at_risk:,.0f}", "monthly, probability × charge",
        "#D97706", ICON_DOLLAR, "#B45309", insight=f"Avg ${_avg_rev:.2f} / user")
    st.caption("High-risk and revenue at risk cover ACTIVE customers. Scores for customers the "
               "model was trained on are slightly optimistic.")
    section("Risk & revenue mix", "Where the exposure concentrates")
    left, right = st.columns([1, 2])
    with left:
        show(charts.risk_donut(active))
    with right:
        show(charts.revenue_treemap(active))
    st.caption("High-risk segment actions")
    _ea1, _ea2, _ = st.columns([1.2, 1.6, 2.2])
    _ea1.button("Target →", on_click=_nav_to, args=("Campaign",),
                key="eo_act_campaign", use_container_width=True)
    _ea2.button("Simulate actions →", on_click=_nav_to, args=("What-if",),
                key="eo_act_whatif", use_container_width=True)
    section("Lift & segments", "Model ranking quality and contract effect")
    left, right = st.columns(2)
    with left:
        show(charts.gain_curve(filtered), margin=dict(l=10, r=28, t=66, b=46))
    with right:
        show(charts.churn_rate_bar(filtered, "contract", "Churn rate by contract"),
             margin=dict(l=10, r=40, t=54, b=46))
    st.caption("Gain curve is computed on all customers in the filter, so it is slightly optimistic "
               "(the honest test-set result is in reports/model_evaluation.md).")

# ---------- B. Customer Analytics ----------
if page == "Customer Analytics":
    st.markdown(
        '<div class="tab-head">'
        '<div class="t">Customer Analytics</div>'
        '<div class="d">Deep-dive behavior, tenure patterns, service adoption, '
        'and billing trends across customer cohorts. '
        'Compare how churn concentrates across contracts, payment methods, '
        'and add-on services.</div>'
        '</div>', unsafe_allow_html=True)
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
    st.markdown(
        '<div class="tab-head">'
        '<div class="t">Churn Prediction</div>'
        '<div class="d">Individual churn risk score, projected monthly revenue at risk, '
        'and primary risk factors for the selected customer.</div>'
        '</div>', unsafe_allow_html=True)
    customer_strip(chosen, facts)
    st.caption("MODEL PREDICTION (statistical model)")
    left, right = st.columns([1, 1])
    with left:
        show(charts.probability_gauge(facts["churn_probability"], MEDIUM_T, HIGH_T),
             margin=dict(l=20, r=40, t=54, b=46))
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
    st.markdown(
        '<div class="tab-head">'
        '<div class="t">Explainable AI</div>'
        '<div class="d">Compare model-wide feature importance against local SHAP drivers '
        "pushing this customer's churn risk up or down.</div>"
        '</div>', unsafe_allow_html=True)
    customer_strip(chosen, facts)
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
    st.markdown(
        '<div class="tab-head">'
        '<div class="t">AI Retention Advisor</div>'
        '<div class="d">Tailored retention diagnosis, recommended intervention offer, '
        'and ready-to-send outreach guidance for the selected customer.</div>'
        '</div>', unsafe_allow_html=True)
    customer_strip(chosen, facts)
    section("Recommendation", f"Personalised retention plan for {chosen}")
    # Primary action: generate a fresh LLM retention plan via NVIDIA NIM. The
    # Generate button is the only stButton in the main area on this tab, so the
    # restyle below is safely local (download buttons use stDownloadButton;
    # sidebar nav buttons live outside stMain). Default render = fast rule-based
    # plan; the LLM result is cached per customer in session_state.
    st.markdown(
        '<style>'
        'section[data-testid="stMain"] [data-testid="stButton"] > button {'
        'background:#0F766E !important; border:1px solid #0F766E !important;'
        'border-radius:8px !important; color:#FFFFFF !important;'
        'font-weight:700 !important; font-family:Inter, sans-serif !important;'
        'padding:.6rem 1.4rem !important; white-space:nowrap !important;'
        'box-shadow:0 1px 3px rgba(15,118,110,.28) !important; transition:all .15s !important; }'
        'section[data-testid="stMain"] [data-testid="stButton"] > button:hover {'
        'background:#0D9488 !important; border-color:#0D9488 !important; }'
        '</style>', unsafe_allow_html=True)
    if st.button("Generate with LLM (NVIDIA NIM)", key="adv_gen_llm",
                 use_container_width=False):
        if not get_provider():
            st.session_state[f"adv_llm_ok_{chosen}"] = False
            st.session_state[f"adv_llm_rec_{chosen}"] = None
            st.session_state[f"adv_llm_msg_{chosen}"] = (
                "NVIDIA NIM is not configured (missing API key) — showing the rule-based plan.")
        else:
            try:
                with st.spinner("Generating personalised retention plan..."):
                    _llm_rec = cached_recommendation(chosen, True)
                _ok = str(_llm_rec.get("source", "")) != "Rule-based fallback"
                st.session_state[f"adv_llm_rec_{chosen}"] = _llm_rec if _ok else None
                st.session_state[f"adv_llm_ok_{chosen}"] = _ok
                st.session_state[f"adv_llm_msg_{chosen}"] = (
                    "NVIDIA NIM generated a fresh retention plan." if _ok
                    else "NVIDIA NIM could not complete the request — showing the rule-based plan.")
            except Exception:
                st.session_state[f"adv_llm_ok_{chosen}"] = False
                st.session_state[f"adv_llm_rec_{chosen}"] = None
                st.session_state[f"adv_llm_msg_{chosen}"] = (
                    "NVIDIA NIM request failed — showing the rule-based plan.")
    st.markdown(
        '<div style="font-size:12px; color:#6B7280; margin:-.35rem 0 .85rem;">'
        'Powered by NVIDIA NIM • Real-time generative advisory</div>',
        unsafe_allow_html=True)
    # Default = fast rule-based plan; swap in the cached LLM result if present.
    _llm_rec = st.session_state.get(f"adv_llm_rec_{chosen}")
    if _llm_rec is not None:
        rec = _llm_rec
        _badge = "NVIDIA NIM AI"
        _notice = None
    else:
        rec = cached_recommendation(chosen, False)
        _badge = "Rule-based fallback"
        _notice = (st.session_state.get(f"adv_llm_msg_{chosen}")
                   if st.session_state.get(f"adv_llm_ok_{chosen}") is False else None)
    if _notice:
        st.markdown(
            f'<div style="font-size:12.5px; color:#6B7280; background:#F5F5F4;'
            f'border:1px solid #E4E4E7; border-radius:8px; padding:.5rem .75rem;'
            f'margin:.4rem 0 .85rem;">ℹ️ {_notice}</div>', unsafe_allow_html=True)
    # 1) Primary churn drivers (SHAP impact weights) + 2) Recommended retention offer
    _drv = facts["drivers_up"] or [{"description": "None above the impact threshold", "impact": 0.0}]
    _drv_html = "".join(
        f'<li><span>{d["description"]}</span><span class="w">+{d["impact"]:.2f}</span></li>'
        for d in _drv[:5])
    st.markdown(
        f'<div class="adv-grid">'
        f'<div class="adv-block"><div class="h">Primary churn drivers</div>'
        f'<ul class="adv-drivers">{_drv_html}</ul></div>'
        f'<div class="adv-block adv-offer"><div class="h">Recommended retention offer '
        f'<span class="pill-chip">{_badge}</span> · priority {rec["priority"]}</div>'
        f'<div class="t">{rec["suggested_action"]}</div>'
        f'<div class="d">{rec["recommendation"]}</div>'
        f'<div class="e">Expected: {rec["expected_objective"]}</div></div>'
        f'</div>', unsafe_allow_html=True)
    # 3) Ready-to-send outreach script with channel toggle + one-click copy
    _chan = st.radio("Outreach channel", ["Email", "Call script"],
                     horizontal=True, key="adv_channel")
    section("Ready-to-send outreach script", f"{_chan.lower()} · customer {chosen}")
    if _chan == "Email":
        _script = (f"Subject: A loyalty offer to keep you with us\n\n"
                   f"Dear customer {chosen},\n\n"
                   f"Thank you for being part of our service. Based on a quick review of your "
                   f"account, we would like to offer: {rec['suggested_action']}.\n\n"
                   f"Why: {rec['recommendation']}\n\n"
                   f"What to expect: {rec['expected_objective']}.\n\n"
                   f"To take this up, reply to this email or call us and quote your customer "
                   f"ID {chosen}.\n\nWarm regards,\nRetention Team")
    else:
        _script = (f"Call script — customer {chosen}\n\n"
                   f"Opening: \"Hello, this is [agent] from the retention team. Do you have "
                   f"two minutes?\"\n\n"
                   f"Reason for call: {rec['suggested_action']}\n\n"
                   f"Talking points: {rec['recommendation']}\n\n"
                   f"Offer to make: {rec['suggested_action']}\n"
                   f"Expected outcome: {rec['expected_objective']}\n\n"
                   f"Closing: \"Would you like me to apply this to your account today?\"")
    st.code(_script, language="text")
    st.download_button("⬇ Download script", _script.encode("utf-8"),
                       file_name=f"outreach_{chosen}.txt", mime="text/plain")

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
    st.markdown(
        '<div class="tab-head">'
        '<div class="t">What-if Simulator</div>'
        '<div class="d">Test contract, add-on, and billing changes to simulate how churn '
        'probability and protected annual revenue respond.</div>'
        '</div>', unsafe_allow_html=True)
    customer_strip(chosen, facts)
    try:
        _whatif_simulator(chosen, facts)
    except Exception:
        whatif_tab.render(data, chosen)

# ---------- H. Campaign simulator ----------
if page == "Campaign":
    st.markdown(
        '<div class="tab-head">'
        '<div class="t">Retention Campaign</div>'
        '<div class="d">Prioritize high-risk active customers, model intervention budget vs. '
        'expected revenue saved, and export target lists.</div>'
        '</div>', unsafe_allow_html=True)
    section("Retention ROI & budget", "Plan campaign economics before launch")
    _co1, _co2 = st.columns(2)
    _offer_cost = _co1.slider("Offer cost per customer ($)", 0, 200, 25, step=5, key="camp_offer_cost")
    _save_rate = _co2.slider("Expected save rate (%)", 0, 100, 30, step=5, key="camp_save_rate")
    _hr = active[active["risk_level"] == "High"]
    _hr_count = int(len(_hr))
    _annual_rev_at_risk = float(_hr["revenue_at_risk"].sum()) * 12.0
    _total_cost = _hr_count * _offer_cost
    _projected_saved = _annual_rev_at_risk * _save_rate / 100.0
    _roi = (_projected_saved / _total_cost) if _total_cost > 0 else 0.0

    def _roi_kpi(col, label, value, unit="", roi=False):
        col.markdown(
            f'<div class="roi-kpi"><div class="l">{label}</div>'
            f'<div class="v{" roi" if roi else ""}">{value}<span class="u">{unit}</span></div></div>',
            unsafe_allow_html=True)

    _k1, _k2, _k3, _k4 = st.columns(4)
    _roi_kpi(_k1, "Targeted high-risk", f"{_hr_count:,}", " customers")
    _roi_kpi(_k2, "Total campaign cost", f"${_total_cost:,.0f}", "")
    _roi_kpi(_k3, "Projected annual saved", f"${_projected_saved:,.0f}", "")
    _roi_kpi(_k4, "Net ROI", f"{_roi:.1f}x", "", roi=True)
    section("Priority outreach list", "High-risk customers by annual value at risk")
    if _hr_count == 0:
        st.info("No high-risk active customers in the current filter.")
    else:
        _camp = _hr.sort_values("revenue_at_risk", ascending=False).head(50)
        _camp_tbl = _camp[["customer_id", "churn_probability", "monthly_charges",
                           "revenue_at_risk"]].copy()
        _camp_tbl.columns = ["Customer ID", "Churn risk %", "Monthly charge $",
                             "Annual value at risk $"]
        _camp_tbl["Churn risk %"] = (_camp_tbl["Churn risk %"] * 100).round(1)
        _camp_tbl["Monthly charge $"] = _camp_tbl["Monthly charge $"].round(2)
        _camp_tbl["Annual value at risk $"] = (_camp_tbl["Annual value at risk $"] * 12).round(0)
        show_table(_camp_tbl)
        st.download_button("⬇ Download campaign CSV",
            _camp[["customer_id", "churn_probability", "risk_level",
                   "monthly_charges", "revenue_at_risk"]].to_csv(index=False),
            file_name="campaign_priority.csv", mime="text/csv")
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