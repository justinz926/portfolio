"""Smoke tests for loader and datastore normalization."""

import pandas as pd

from data_loader import load_and_normalize
from data_store import DataStore


def test_load_and_normalize_uses_column_map():
    alloc, clubs = load_and_normalize("data/sample_allocations.csv", "data/sample_clubs.csv")
    # Allocation columns normalized
    assert "club_name" in alloc.columns
    assert "funded_amount" in alloc.columns
    assert pd.api.types.is_datetime64_any_dtype(alloc["decision_date"])
    # Clubs columns normalized
    assert "club_name" in clubs.columns
    assert "club_category" in clubs.columns


def test_datastore_budget_defaults():
    alloc, clubs = load_and_normalize("data/sample_allocations.csv", "data/sample_clubs.csv")
    store = DataStore(alloc, clubs, extra_budget_by_year={2024: 840000})
    latest = store.latest_fiscal_year()
    budget = store.budget_for_year(latest)
    assert budget.total == 840000
