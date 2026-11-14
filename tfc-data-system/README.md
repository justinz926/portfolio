# TFC Data System

A Python and Streamlit dashboard for Bowdoin Student Government Treasury Funding Commission allocations. The system normalizes allocation and club records, then supports overall spending, category drilldowns, and individual club analysis.

## Features

- Standardizes spreadsheet column names, currency values, dates, and fiscal years.
- Separates data loading, aggregation, configuration, and presentation.
- Compares allocations with annual budgets and plots cumulative spending.
- Provides club-level funding history, guideline summaries, and CSV export.

## Run the public demonstration

Use Python 3 and a virtual environment. From this folder:

```sh
pip install -r requirements.txt
TFC_DEMO=true python -m streamlit run streamlit_app.py
```

The demonstration reads only the two bundled synthetic CSV files. The names, transactions, and amounts in these files are invented for demonstration; they are not actual TFC records. The demo does not use remote data sources or an account password.

## Private deployment

The original password-gated deployment path is retained. Without `TFC_DEMO=true`, configure `APP_PASSWORD`, `ALLOC_URL`, and `CLUBS_URL` in a private `.streamlit/secrets.toml` or Streamlit Cloud secrets. Budget overrides are supported by the existing configuration. Never commit the secrets file or real source spreadsheets.

No production data, credentials, or private spreadsheet links are included in this portfolio copy. The original private repository and live deployment remain separate from this demonstration.

## Verify

```sh
python -m pytest tests
```

The loader tests use the synthetic files to check normalized columns, dates, and fiscal-year budget lookup.

## Files

- `streamlit_app.py`: dashboard and data-source selection.
- `data_loader.py`: normalization and type conversion.
- `data_store.py`: budgets, filters, and aggregations.
- `config.py`: column mappings and budget configuration.
- `data/`: synthetic demonstration records.

Originally built by Jingtian (Justin) Zhang for TFC allocation analysis. This portfolio version adds a self-contained synthetic demo and restores the sample fixtures referenced by the original tests.
