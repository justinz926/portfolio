"""Data loading and normalization helpers."""
from typing import Tuple, Union

import pandas as pd

from config import (
    ALLOCATIONS_COLUMN_MAP,
    CLUBS_COLUMN_MAP,
)


def _read_table(source: str) -> pd.DataFrame:
    """Read a CSV or Excel file into a DataFrame."""
    source_str = str(source)
    # Strip query params when checking the extension so ?download=1 still reads as Excel.
    extension_check = source_str.split("?", 1)[0].lower()
    if extension_check.endswith(".xlsx"):
        return pd.read_excel(source_str)
    # If extension is unclear (e.g., short OneDrive link), try Excel first, then CSV.
    try:
        return pd.read_excel(source_str)
    except Exception:
        return pd.read_csv(source_str)


def _parse_fiscal_year_value(value) -> float | None:
    """Parse fiscal year strings like '24/25' into the start year (e.g., 2024)."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    if "/" in text:
        left = text.split("/", 1)[0].strip()
        if left.isdigit():
            num = int(left)
            return 2000 + num if num < 100 else num
    if text.isdigit():
        num = int(text)
        return 2000 + num if num < 100 else num
    return None


def normalize_allocations(df: pd.DataFrame) -> pd.DataFrame:
    """Rename and coerce allocation columns to normalized names and types."""
    # Always drop projected rows as this is an issue in the original excel.
    if "Year" in df.columns:
        year_text = df["Year"].astype(str)
        is_projected = year_text.str.contains("project", case=False, na=False)
        # keep rows that are not projected
        df = df.loc[is_projected == False].copy()
    # Renames column labels using the config mapping for consistency
    df = df.rename(columns=ALLOCATIONS_COLUMN_MAP)
    # Keep only known columns to avoid surprises later.
    df = df[[c for c in ALLOCATIONS_COLUMN_MAP.values() if c in df.columns]].copy()

    # Keep all filenames (no placeholder drop) to match provided totals.

    # Clean numeric strings that may contain commas or currency symbols.
    for col in ("funded_amount", "quantity", "cost_per_unit"):
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace(r"[,$]", "", regex=True)
                .replace("nan", pd.NA)
            )

    df["funded_amount"] = pd.to_numeric(df.get("funded_amount"), errors="coerce").fillna(
        0.0
    )
    df["quantity"] = pd.to_numeric(df.get("quantity"), errors="coerce")
    df["cost_per_unit"] = pd.to_numeric(df.get("cost_per_unit"), errors="coerce")

    df["decision_date"] = pd.to_datetime(df.get("decision_date"), errors="coerce")
    # Fiscal year from provided column only (to match source totals).
    if "fiscal_year" in df.columns:
        df["fiscal_year"] = df["fiscal_year"].apply(_parse_fiscal_year_value).astype("Int64")
    else:
        df["fiscal_year"] = pd.NA

    df["club_name"] = df.get("club_name", "").astype(str)
    df["club_category"] = df.get("club_category", "").astype(str)
    df["guideline"] = df.get("guideline", "").astype(str)
    fixed_str = df.get("fixed", "").astype(str).str.strip().str.lower()
    df["is_fixed"] = fixed_str == "fixed"

    # Month start for trend charts
    df["month"] = df["decision_date"].dt.to_period("M").dt.to_timestamp()
    return df


def normalize_clubs(df: pd.DataFrame) -> pd.DataFrame:
    """Rename and coerce club columns to normalized names and types."""
    df = df.rename(columns=CLUBS_COLUMN_MAP)
    df = df[[c for c in CLUBS_COLUMN_MAP.values() if c in df.columns]].copy()
    df["club_name"] = df.get("club_name", "").astype(str)
    df["club_category"] = df.get("club_category", "").astype(str)
    df["members_count"] = pd.to_numeric(df.get("members_count"), errors="coerce")
    df["officers_count"] = pd.to_numeric(df.get("officers_count"), errors="coerce")
    return df


def load_and_normalize(
    allocations_source: str,
    clubs_source: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load and normalize allocations and clubs tables using above functions."""
    allocations_raw = _read_table(allocations_source)
    clubs_raw = _read_table(clubs_source)
    alloc = normalize_allocations(allocations_raw)
    clubs = normalize_clubs(clubs_raw)
    return alloc, clubs
