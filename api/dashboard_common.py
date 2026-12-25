"""Helpers shared by the dashboard route modules."""
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from api.figstyle import to_plotly_json


class Filters(BaseModel):
    """The sidebar filters. None / missing means no restriction."""
    contracts: list[str] | None = None
    internet: list[str] | None = None
    tenure: tuple[int, int] | None = Field(default=None, description="[min, max] months")


def apply_filters(data, filters: Filters):
    mask = data["tenure_months"].notna()
    if filters.contracts is not None:
        mask &= data["contract"].isin(filters.contracts)
    if filters.internet is not None:
        mask &= data["internet_service"].isin(filters.internet)
    if filters.tenure is not None:
        mask &= data["tenure_months"].between(*filters.tenure)
    return data[mask]


def figure(build, margin=None):
    """One chart must never take the whole page down (for example a very narrow filter)."""
    try:
        return to_plotly_json(build(), margin)
    except Exception:
        return None


def cell(value) -> str:
    """Show a value the way st.dataframe does: 31.0 -> 31, 25.10 -> 25.1, missing -> None."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "None"
    if isinstance(value, (float, np.floating)):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def frame_to_table(frame: pd.DataFrame) -> dict:
    """A DataFrame as {columns: [{name, align}], rows: [[text, ...]]} for the web table."""
    columns = [{"name": str(c), "align": "right" if pd.api.types.is_numeric_dtype(frame[c]) else "left"}
               for c in frame.columns]
    return {"columns": columns, "rows": [[cell(v) for v in row] for row in frame.itertuples(index=False)]}
