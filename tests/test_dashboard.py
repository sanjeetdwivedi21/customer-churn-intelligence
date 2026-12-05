"""Open every dashboard page, one at a time, and check that none of them fails.

The page code only runs when that page is chosen, so a typo in one page is invisible to a test
that opens only the first page. The app keeps the chosen page in st.session_state["nav_page"].
"""
import re
from pathlib import Path

import pytest

from src.config import DB_PATH, MODELS_DIR, PROCESSED_DIR

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "dashboard" / "app.py"

PAGES = [
    "Executive Overview", "Customer Analytics", "Subgroups",
    "Churn Prediction", "Explainable AI", "AI Retention Advisor", "What-if", "Campaign",
    "Upload & Score", "Model Comparison", "Survival & Value", "Model Card", "Personas",
    "Reports", "Monitoring",
]


# ---------- Static checks: no app run needed ----------

def test_every_tab_module_that_is_used_is_imported():
    source = APP.read_text(encoding="utf-8")
    for name in sorted(set(re.findall(r"\b(\w+_tab)\.render", source))):
        assert re.search(rf"from dashboard import {name}\b", source), \
            f"{name} is used in app.py but never imported"


def test_every_page_has_a_block_and_every_block_is_a_known_page():
    source = APP.read_text(encoding="utf-8")
    blocks = set(re.findall(r'if page == "([^"]+)":', source))
    assert blocks == set(PAGES), (
        f"pages without a block: {sorted(set(PAGES) - blocks)}; "
        f"blocks that are not pages: {sorted(blocks - set(PAGES))}")


def test_every_page_is_in_the_sidebar_navigation():
    source = APP.read_text(encoding="utf-8")
    start = source.index("_NAV_GROUPS = [")
    navigation = source[start:source.index("def _nav_to", start)]
    for page in PAGES:
        assert f'"{page}"' in navigation, f"{page} is missing from _NAV_GROUPS"


def test_the_footer_is_after_the_last_page_block():
    source = APP.read_text(encoding="utf-8")
    last_block = max(match.start() for match in re.finditer(r'if page == "', source))
    assert source.index('<div class="foot">') > last_block, \
        "the footer is above a page block, so it shows above that page's content"


# ---------- Run every page ----------

@pytest.mark.skipif(
    not (DB_PATH.exists() and (MODELS_DIR / "final_model.joblib").exists()
         and (PROCESSED_DIR / "scored_customers.csv").exists()
         and (PROCESSED_DIR / "shap_values.csv").exists()),
    reason="Build the project first (db_setup, model_tuning, explainability)")
@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_exception(page):
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    app = AppTest.from_file(str(APP), default_timeout=300)
    app.session_state["nav_page"] = page
    app.run()
    assert not app.exception, f"{page}: " + "; ".join(str(e.value) for e in app.exception)