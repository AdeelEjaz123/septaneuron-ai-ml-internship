# Invoice data ingestion and audit

## Objective

Build the initial, read-only ingestion and auditing pipeline for a financial invoice auditing system. Profile invoice headers and line items, quantify quality issues, and generate reproducible statistical and narrative reports before any cleaning or machine learning.

## Dataset & Resources

The assignment supplies `Invoice_Audit_Interns.zip`, containing 200,000 synthetic records: `invoices.csv` (50,000 invoice headers), `line_items.csv` (150,000 detail rows), and `START_HERE.txt` (field descriptions and auditing conventions). Read [START_HERE.txt](data/raw/START_HERE.txt) before auditing.

The supplied CSVs are already included in `data/raw/` unchanged, so a clone can run immediately. For a fresh dataset, extract the archive and place both CSVs and its documentation in that directory. Do not manually modify, clean, or remove records. The original top-level files supplied locally are also retained and ignored by Git to avoid duplicate copies in the repository. SHA-256 fingerprints in the audit JSON identify the exact inputs; the script verifies them again before writing reports.

## Project layout

```text
configs/audit.json                 Snapshot date and monetary tolerance
data/raw/                         Unmodified synthetic CSVs and documentation
data/quarantine/                  Reserved for subsequent cleaning; empty now
reports/day1_invoice_audit.json    Generated metrics and quality counts
reports/data_quality_report.md    Generated 300-word findings report
src/audit_raw_invoices.py          CLI and reusable audit functions
tests/test_audit_raw_invoices.py   Unit and end-to-end checks
requirements.txt                  Pinned direct and transitive dependencies
```

## Installation

Python 3.11–3.13 is supported; this project was verified with Python 3.13.0. From the repository root, create a virtual environment and install the pinned dependencies.

Windows PowerShell (activation is optional):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/audit_raw_invoices.py
.\.venv\Scripts\python.exe -m pytest -q
```

macOS / Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/audit_raw_invoices.py
.venv/bin/python -m pytest -q
```

Pandas handles CSV parsing, missingness, grouping, and quantiles; NumPy filters nonfinite numeric values; Pytest verifies audit conventions. Monetary validation uses Python's `decimal` module to avoid floating-point boundary errors. No service credentials or network connection are needed after installation.

## Execution and interpretation

Each run creates or overwrites both report files. Defaults resolve relative to the script's repository, so execution also works from another directory. Optional arguments:

```bash
python src/audit_raw_invoices.py --data-dir data/raw --reports-dir reports --config configs/audit.json
```

- The reference date is **2026-12-22**, from the dataset documentation. Future due dates are allowed; future invoice dates are flagged.
- Only empty fields and literal `N/A` are missing. Whitespace-only vendors and invalid numeric/date tokens are tracked separately. CSV quoting preserves product names containing commas.
- Duplicate header IDs count occurrences beyond the first, excluding missing IDs. Vendor counts trim spaces and exclude missing/blank identifiers. Raw currency and tax-rate distributions preserve their original text; normalized currency profiles trim spaces and uppercase codes.
- Quantiles use linear interpolation over finite, nonmissing raw totals, including negative totals if present. Excluded counts are explicit. Pooled values mix currencies and are only a data check; normalized currency groups support meaningful monetary comparisons.
- Valid quantities are positive integers, prices are nonnegative, and training tax rates are within `[0, 1]`. `invalid_quantity_values` includes missing, malformed, nonpositive, and fractional entries; individual counts are also available. Invalid tax values exclude missing rates, which are reported separately.
- Tax is rounded half up to two decimals. Arithmetic discrepancies must be strictly greater than `0.01`. Missing inputs and malformed numeric inputs are counted separately from mismatches. Arithmetic consistency and valid business values are independent checks.
- Relationship checks use exact raw IDs. Subtotal reconciliation excludes every ambiguous duplicate header, headers without details, and groups with missing/invalid amounts; exclusions are recorded. No deduplication or imputation occurs. Repeated detail IDs are profiled but source rows remain intact.
- Counts may overlap and must not be summed as a unique affected-record count. Missing percentages use all rows in the respective file. Distribution percentages include missing groups. Empty quantiles serialize as JSON `null`.

## Findings from the supplied dataset

| Check | Count |
| --- | ---: |
| Header rows / detail rows | 50,000 / 150,000 |
| Distinct normalized vendors | 1,200 |
| Duplicate invoice IDs beyond first | 250 |
| Missing vendor IDs | 505 (1.01%) |
| Negative quantities | 460 |
| Negative unit prices | 210 |
| Invalid tax rates | 295 |
| Future invoice dates | 195 |
| Currency values changed by normalization | 555 |
| Orphan line items | 240 |
| Tax arithmetic mismatches | 295 |
| Header total arithmetic mismatches | 435 |
| Line total arithmetic mismatches | 1,250 |
| Subtotal reconciliation mismatches | 820 of 49,370 checked |

See [the 300-word report](reports/data_quality_report.md) for business impact and recommendations, and [the JSON audit](reports/day1_invoice_audit.json) for all missing percentages, distributions, quantiles, exclusions, and source fingerprints. Findings are diagnostic; this assignment performs no repairs or quarantine moves.

## Tests

Tests cover documented missing markers, quoted CSV commas, duplicate semantics, linear quantiles, half-up rounding, the strict one-cent tolerance, invalid/nonfinite inputs, tax boundaries, snapshot dates, duplicate-safe reconciliation, empty tables, source preservation, CLI execution from another directory, and the report's 300-word length (whitespace-delimited).

## GitHub submission

Repository: [septaneuron-ai-ml-internship](https://github.com/AdeelEjaz123/septaneuron-ai-ml-internship).

To download the project:

```bash
git clone https://github.com/AdeelEjaz123/septaneuron-ai-ml-internship.git
cd septaneuron-ai-ml-internship
```

Follow the installation and execution instructions above. The included raw data is synthetic training data; real financial datasets should not be committed publicly.

## Author

[Adeel Ejaz](https://www.linkedin.com/in/adeel-ejaz1/) is a Computer Science graduate from COMSATS University Islamabad building practical AI, machine learning, RAG, and full-stack software systems.
