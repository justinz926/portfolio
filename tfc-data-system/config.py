"""Project configuration and column mappings."""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class BudgetYear:
    """Budget definition for a fiscal year."""

    label: str  # e.g., "2024-2025"
    total: float


# Budget totals for known fiscal years (May end dates provided by the user).
BUDGET_BY_YEAR: Dict[int, BudgetYear] = {
    2024: BudgetYear(label="2024-2025", total=840000.0),
    2025: BudgetYear(label="2025-2026", total=880000.0),
}

# Source column names expected from the allocations sheet and how they map to
# normalized field names used in the app.
ALLOCATIONS_COLUMN_MAP = {
    "Club Name": "club_name",
    "Item": "item",
    "Cost Per Unit": "cost_per_unit",
    "Quantity": "quantity",
    "Allocation": "funded_amount",
    "Guideline": "guideline",
    "File Name": "file_name",
    "Meeting Date": "decision_date",
    "Meeting Number": "meeting_number",
    "Year": "fiscal_year",
    "Guideline Section": "guideline_section",
    "Club Category": "club_category",
    "Fixed": "fixed",
    "Fixed Guideline": "fixed_guideline",
}

# Source column names expected from the clubs sheet.
CLUBS_COLUMN_MAP = {
    "Group Name": "club_name",
    "Group Identifier": "club_id",
    "Group Type": "club_type",
    "Category": "club_category",
    "Members Count": "members_count",
    "Officers Count": "officers_count",
    "Description": "description",
}

# Strings that signal fixed or bonding funds in guideline names.
FIXED_KEYWORDS: List[str] = ["fixed"]
BONDED_KEYWORDS: List[str] = ["bond"]
