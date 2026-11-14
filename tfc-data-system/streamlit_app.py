"""Streamlit UI for the TFC dashboard."""

import io
import os
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from data_loader import load_and_normalize
from data_store import DataStore


st.set_page_config(page_title="TFC Dashboard", layout="wide")


def require_login() -> None:
    """Simple password gate using st.secrets."""
    password = st.secrets.get("APP_PASSWORD", "")
    if "auth_ok" not in st.session_state:
        st.session_state.auth_ok = False
    if not st.session_state.auth_ok:
        entered = st.text_input("Enter password", type="password")
        if entered and entered == password:
            st.session_state.auth_ok = True
        else:
            st.warning("Please enter the correct password to continue.")
            st.stop()


def _secrets_dict() -> Dict[str, object]:
    """Return secrets as a plain dict, tolerant of missing secrets in local runs."""
    try:
        return dict(st.secrets)
    except Exception:
        return {}


def resolve_sources() -> dict:
    """Resolve data sources (local or remote) and budget overrides from secrets/env."""
    secrets = _secrets_dict()
    use_local = str(
        secrets.get("USE_LOCAL_DATA", os.environ.get("USE_LOCAL_DATA", "false"))
    ).lower() in {"true", "1", "yes"}

    local_alloc = secrets.get("LOCAL_ALLOCATIONS_PATH")
    local_clubs = secrets.get("LOCAL_CLUBS_PATH")
    alloc_url = secrets.get("ALLOC_URL", local_alloc)
    clubs_url = secrets.get("CLUBS_URL", local_clubs)

    extra_budget = _parse_extra_budgets(secrets)
    total_budget = secrets.get("TOTAL_BUDGET")

    return {
        "use_local": use_local,
        "alloc_source": local_alloc if use_local else alloc_url,
        "clubs_source": local_clubs if use_local else clubs_url,
        "extra_budget": extra_budget,
        "total_budget": total_budget,
    }


def _parse_extra_budgets(secrets: Dict[str, object]) -> Dict[int, float]:
    """Extract TOTAL_BUDGET_* entries from secrets into a map keyed by year."""
    budget_map: Dict[int, float] = {}
    for key, value in secrets.items():
        if not isinstance(key, str):
            continue
        if key.startswith("TOTAL_BUDGET_"):
            parts = key.split("_")
            try:
                year = int(parts[-2]) if len(parts) >= 3 else None
            except ValueError:
                year = None
            if year is not None:
                try:
                    budget_map[year] = float(value)
                except (TypeError, ValueError):
                    continue
    return budget_map


def load_data(settings: dict) -> DataStore:
    """Load data via the loader and wrap in a DataStore, applying budget overrides."""
    alloc_df, clubs_df = load_and_normalize(settings["alloc_source"], settings["clubs_source"])
    # If a single TOTAL_BUDGET is provided, apply it to latest fiscal year as a fallback.
    extra_budget = dict(settings["extra_budget"])
    if settings.get("total_budget"):
        # Assign to latest year in the dataset.
        inferred_year = pd.to_numeric(alloc_df["fiscal_year"], errors="coerce").max()
        if pd.notna(inferred_year):
            extra_budget[int(inferred_year)] = float(settings["total_budget"])
    return DataStore(alloc_df, clubs_df, extra_budget_by_year=extra_budget)


def show_overall(store: DataStore, fiscal_year: Optional[int]) -> None:
    """Render the overall tab charts and metrics."""
    budget = store.budget_for_year(fiscal_year)
    overall_df = store.filter_by_year(store.alloc, fiscal_year)
    total_allocated = float(overall_df["funded_amount"].sum())
    remaining = (
        budget.total - total_allocated if budget.total is not None else None
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Allocated", f"${total_allocated:,.0f}")
    c2.metric(
        "Total Budget"
        + (f" ({budget.label})" if budget.fiscal_year is not None else " (all years)"),
        f"${budget.total:,.0f}" if budget.total is not None else "Not set",
    )
    c3.metric(
        "Remaining",
        f"${remaining:,.0f}" if remaining is not None else "Not available",
    )

    col1, col2 = st.columns(2)
    with col1:
        fig_g = px.pie(
            overall_df,
            names="guideline",
            values="funded_amount",
            title="Funding by Guideline",
        )
        st.plotly_chart(fig_g, use_container_width=True)
    with col2:
        fig_c = px.pie(
            overall_df,
            names="club_category",
            values="funded_amount",
            title="Funding by Club Category",
        )
        st.plotly_chart(fig_c, use_container_width=True)

    trend = store.trend_cumulative(fiscal_year)
    if budget.total is not None and not trend.empty:
        trend["budget"] = budget.total
    fig_t = px.line(
        trend,
        x="month",
        y=[col for col in trend.columns if col != "month"],
        title="Cumulative vs Budget",
    )
    st.plotly_chart(fig_t, use_container_width=True)


def show_category(store: DataStore, fiscal_year: Optional[int]) -> None:
    """Render the category drilldown tab."""
    st.header("Drilldowns within a category")
    categories = store.available_categories()
    if not categories:
        st.info("No categories found.")
        return
    cat = st.selectbox("Choose a category", categories, index=0)
    sub = store.alloc
    if fiscal_year:
        sub = store.filter_by_year(sub, fiscal_year)
    sub = sub[sub["club_category"] == cat]
    by_club = (
        sub.groupby("club_name")["funded_amount"]
        .sum()
        .reset_index()
        .sort_values("funded_amount", ascending=False)
    )
    fig_club_share = px.pie(
        by_club,
        names="club_name",
        values="funded_amount",
        title=f"{cat}: Funding by Club",
    )
    st.plotly_chart(fig_club_share, use_container_width=True)

    fig_guideline = px.pie(
        sub,
        names="guideline",
        values="funded_amount",
        title=f"{cat}: Funding by Guideline",
    )
    st.plotly_chart(fig_guideline, use_container_width=True)


def show_club(store: DataStore) -> None:
    """Render the per-club tab."""
    st.header("Per-club view")
    club_names = store.available_clubs()
    if not club_names:
        st.info("No clubs found.")
        return

    c1, c2 = st.columns([2, 1])
    club_query = c1.text_input("Type club name (autocomplete below):", "")
    club_choice = c2.selectbox("…or pick from list", club_names)
    target = club_query.strip() or club_choice

    club_alloc = store.club_allocations(target)
    meta = store.club_meta(target)

    if club_alloc.empty:
        st.info("No records for that club yet.")
        return

    counts = store.club_counts(target)
    fixed_total = store.club_fixed_total(target)
    spend = store.remaining_by_keywords(club_alloc)
    bonding_budget = 500
    bonding_remaining = max(bonding_budget - spend["bond_spent"], 0)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Members", f"{counts['members']:,}" if counts["members"] is not None else "—")
    m2.metric("Officers", f"{counts['officers']:,}" if counts["officers"] is not None else "—")
    m3.metric("Fixed Budget Total", f"${fixed_total:,.0f}")
    m4.metric("Bonding Remaining", f"${bonding_remaining:,.0f} (of $500)")

    by_year = (
        club_alloc.groupby("fiscal_year")["funded_amount"]
        .sum()
        .reset_index()
        .sort_values("fiscal_year")
    )
    fig_year = px.bar(
        by_year,
        x="fiscal_year",
        y="funded_amount",
        title=f"{target}: Funding by Year",
    )
    st.plotly_chart(fig_year, use_container_width=True)

    fig_guidelines = px.pie(
        club_alloc,
        names="guideline",
        values="funded_amount",
        title=f"{target}: Funding by Guideline",
    )
    st.plotly_chart(fig_guidelines, use_container_width=True)

    if not meta.empty:
        st.write("**Description**")
        st.write(str(meta.iloc[0].get("description", "")))

    buf = io.BytesIO()
    club_alloc.to_csv(buf, index=False)
    st.download_button(
        "Download this club’s raw data (CSV)",
        buf.getvalue(),
        file_name=f"{target}_allocations.csv",
        mime="text/csv",
    )


def main() -> None:
    """Entrypoint for the Streamlit app."""
    demo_mode = os.environ.get("TFC_DEMO", "false").lower() in {"true", "1", "yes"}
    if not demo_mode:
        require_login()
    st.title("TFC Dashboard")
    if demo_mode:
        st.caption("Demonstration with synthetic clubs and allocations.")
        data_dir = Path(__file__).parent / "data"
        settings = {
            "use_local": True,
            "alloc_source": str(data_dir / "sample_allocations.csv"),
            "clubs_source": str(data_dir / "sample_clubs.csv"),
            "extra_budget": {},
            "total_budget": None,
        }
    else:
        st.caption("Reads allocations + clubs from OneDrive/SharePoint (or local data).")
        settings = resolve_sources()
    st.sidebar.write("**Data source**")
    st.sidebar.write("Local data" if settings["use_local"] else "Remote URLs")
    st.sidebar.code(
        f"alloc: {settings['alloc_source']}\nclubs: {settings['clubs_source']}",
        language="text",
    )

    try:
        with st.spinner("Loading data..."):
            store = load_data(settings)
    except Exception as exc:
        st.error(f"Failed to load data: {exc}")
        st.stop()

    st.sidebar.write(f"Rows loaded: allocations={len(store.alloc)}, clubs={len(store.clubs)}")

    year_values = sorted([int(y) for y in store.alloc["fiscal_year"].dropna().unique().tolist()])
    if not year_values:
        fiscal_year = None
    else:
        latest_year = store.latest_fiscal_year()
        default_index = year_values.index(latest_year) if latest_year in year_values else 0
        year_labels = [f"{y}-{y+1}" for y in year_values]
        selected_label = st.sidebar.selectbox("Fiscal year", year_labels, index=default_index)
        fiscal_year = year_values[year_labels.index(selected_label)]

    tab_overall, tab_category, tab_club = st.tabs(["Overall", "By Category", "Club Page"])

    with tab_overall:
        show_overall(store, fiscal_year)
    with tab_category:
        show_category(store, fiscal_year)
    with tab_club:
        show_club(store)


if __name__ == "__main__":
    main()
