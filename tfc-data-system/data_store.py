"""DataStore wrapper that provides aggregation helpers for Streamlit UI."""

from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import pandas as pd

from config import BONDED_KEYWORDS, BUDGET_BY_YEAR, FIXED_KEYWORDS


@dataclass
class BudgetTotals:
    """Budget metadata for a given fiscal year."""

    fiscal_year: Optional[int]
    label: str
    total: Optional[float]


class DataStore:
    """In-memory store providing aggregations for the Streamlit UI."""

    def __init__(
        self,
        allocations: pd.DataFrame,
        clubs: pd.DataFrame,
        extra_budget_by_year: Optional[Dict[int, float]] = None,
    ) -> None:
        self.alloc = allocations
        self.clubs = clubs
        self.budget_by_year: Dict[int, float] = {
            year: cfg.total for year, cfg in BUDGET_BY_YEAR.items()
        }
        if extra_budget_by_year:
            self.budget_by_year.update(extra_budget_by_year)

    # ---------- lookups ----------
    def latest_fiscal_year(self) -> Optional[int]:
        """Return the latest fiscal year present in the allocations."""
        years = self.alloc["fiscal_year"].dropna().astype(int)
        return int(years.max()) if not years.empty else None

    def available_categories(self) -> Iterable[str]:
        """Return sorted list of non-empty categories."""
        return sorted(
            x for x in self.alloc["club_category"].dropna().unique() if str(x).strip()
        )

    def available_clubs(self) -> Iterable[str]:
        """Return sorted list of non-empty club names."""
        return sorted(
            x for x in self.alloc["club_name"].dropna().unique() if str(x).strip()
        )

    # ---------- aggregations ----------
    def totals_by_guideline(self, fiscal_year: Optional[int] = None) -> pd.DataFrame:
        """Aggregate totals by guideline."""
        df = self.filter_by_year(self.alloc, fiscal_year)
        return (
            df.groupby("guideline")["funded_amount"]
            .sum()
            .reset_index()
            .sort_values("funded_amount", ascending=False)
        )

    def totals_by_category(self, fiscal_year: Optional[int] = None) -> pd.DataFrame:
        """Aggregate totals by category."""
        df = self.filter_by_year(self.alloc, fiscal_year)
        return (
            df.groupby("club_category")["funded_amount"]
            .sum()
            .reset_index()
            .sort_values("funded_amount", ascending=False)
        )

    def trend_cumulative(self, fiscal_year: Optional[int] = None) -> pd.DataFrame:
        """Cumulative trend of funded amounts, optionally scoped to a fiscal year."""
        df = self.filter_by_year(self.alloc, fiscal_year)
        trend = (
            df.groupby("month")["funded_amount"]
            .sum()
            .cumsum()
            .reset_index(name="cumulative")
        )
        return trend

    def club_allocations(self, club_name: str) -> pd.DataFrame:
        """Allocations for a specific club."""
        mask = self.alloc["club_name"].str.casefold() == club_name.casefold()
        return self.alloc.loc[mask].copy()

    def club_meta(self, club_name: str) -> pd.DataFrame:
        """Club metadata row for a specific club, if present."""
        mask = self.clubs["club_name"].str.casefold() == club_name.casefold()
        return self.clubs.loc[mask].head(1).copy()

    def club_counts(self, club_name: str) -> Dict[str, Optional[float]]:
        """Member/officer counts for a club."""
        meta = self.club_meta(club_name)
        if meta.empty:
            return {"members": None, "officers": None}
        return {
            "members": meta["members_count"].iloc[0] if "members_count" in meta else None,
            "officers": meta["officers_count"].iloc[0] if "officers_count" in meta else None,
        }

    def club_fixed_total(self, club_name: str) -> float:
        """Total fixed-budget allocations for a club."""
        club_alloc = self.club_allocations(club_name)
        if "is_fixed" not in club_alloc:
            return 0.0
        return float(club_alloc.loc[club_alloc["is_fixed"], "funded_amount"].sum())

    def budget_for_year(self, fiscal_year: Optional[int]) -> BudgetTotals:
        """Lookup budget metadata for a fiscal year, if defined."""
        if fiscal_year is None:
            return BudgetTotals(fiscal_year=None, label="Unknown", total=None)
        total = self.budget_by_year.get(int(fiscal_year))
        label = f"{fiscal_year}-{fiscal_year + 1}"
        return BudgetTotals(fiscal_year=int(fiscal_year), label=label, total=total)

    def remaining_by_keywords(self, club_alloc: pd.DataFrame) -> dict:
        """Compute spend totals based on keyword matches in guideline text."""
        # Sums spend for fixed/bonding by keyword match in guideline text.
        fixed_spent = self._sum_by_keyword(club_alloc, FIXED_KEYWORDS)
        bond_spent = self._sum_by_keyword(club_alloc, BONDED_KEYWORDS)
        return {"fixed_spent": fixed_spent, "bond_spent": bond_spent}

    # ---------- helpers ----------
    def filter_by_year(self, df: pd.DataFrame, fiscal_year: Optional[int]) -> pd.DataFrame:
        """Filter a DataFrame to the provided fiscal year if given."""
        if fiscal_year is None:
            return df
        return df[df["fiscal_year"] == fiscal_year]

    def _sum_by_keyword(self, df: pd.DataFrame, keywords: Iterable[str]) -> float:
        if df.empty:
            return 0.0
        pattern = "|".join([kw for kw in keywords if kw])
        if not pattern:
            return 0.0
        mask = df["guideline"].str.contains(pattern, case=False, na=False)
        return float(df.loc[mask, "funded_amount"].sum())
