"""Regression checks for dataset conventions and financially significant boundaries."""

from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from src.audit_raw_invoices import (
    HEADERS, ITEMS, ROOT, arithmetic, audit, decimal_value, duplicates,
    quality_report, quantiles, read_csv,
)


def frames():
    headers = pd.DataFrame([
        ["A", " V1 ", "2026-12-22", "2027-01-01", "usd", "10", "0.1", "1", "11", "Paid"],
        ["A", "V1", "2026-12-23", "2026-12-24", " USD ", "10", "1.1", "1", "11", "Paid"],
        ["B", None, "2026-02-30", "2026-12-22", "PKR", "20", "0", "0", "20", "Paid"],
    ], columns=HEADERS, dtype="string")
    items = pd.DataFrame([
        ["L1", "A", "Paper, white", "-1", "10", "10"],
        ["L2", "B", "Pen", "2", "10", "20"],
        ["L3", "ORPHAN", "Pen", "0.5", "-2", "-1"],
    ], columns=ITEMS, dtype="string")
    return headers, items


def test_missing_markers_and_quoted_commas(tmp_path):
    path = tmp_path / "sample.csv"
    path.write_text('a,b\nN/A,"Paper, white"\n,NA\nNULL, \n', encoding="utf-8")
    frame = read_csv(path, ["a", "b"])
    assert frame.a.isna().sum() == 2
    assert frame.a.iloc[2] == "NULL"
    assert frame.b.tolist() == ["Paper, white", "NA", " "]
    with pytest.raises(ValueError, match="missing columns"):
        read_csv(path, ["invoice_id"])


def test_duplicate_counts_exclude_missing():
    assert duplicates(pd.Series(["A", "A", "A", None, None])) == {
        "beyond_first": 2, "rows_in_duplicate_groups": 3, "distinct_duplicated_ids": 1,
    }


def test_linear_quantiles_and_empty_values():
    result = quantiles(pd.Series(["0", "100", None, "bad", "inf"]))
    assert result["values"] == {"p01": 1.0, "p05": 5.0, "p50": 50.0, "p95": 95.0, "p99": 99.0}
    assert result["excluded_count"] == 3
    assert quantiles(pd.Series([], dtype="string"))["values"]["p50"] is None


def test_half_up_rounding_and_strict_tolerance():
    frame = pd.DataFrame([
        ["1", "0.005", "0.02"],  # Rounded 0.01; difference exactly 0.01 is allowed.
        ["1", "0.005", "0.03"],
        [None, "0", "0"],
        ["bad", "0", "0"],
    ])
    result = arithmetic(frame, [0, 1, 2], lambda a, b: (a * b).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP), Decimal("0.01"))
    assert result == {"checked_rows": 2, "mismatch_rows": 1, "missing_input_rows": 1, "invalid_numeric_input_rows": 1}


@pytest.mark.parametrize("value", [None, "NaN", "Infinity", "bad"])
def test_nonfinite_and_invalid_numbers(value):
    assert decimal_value(value) is None


def test_validation_and_duplicate_safe_reconciliation():
    headers, items = frames()
    before_h, before_i = headers.copy(deep=True), items.copy(deep=True)
    result = audit(headers, items, "2026-12-22", Decimal("0.01"))
    assert result["invoices"]["unique_vendor_count"] == 1
    hi = result["invoices"]["issues"]
    assert hi["future_invoice_dates"] == 1
    assert hi["invalid_invoice_date"] == 1
    assert hi["tax_rate_out_of_range"] == 1
    assert hi["missing_vendor_ids"] == 1
    assert hi["currency_values_changed_by_normalization"] == 2
    assert result["line_items"]["issues"]["negative_quantity"] == 1
    assert result["line_items"]["issues"]["fractional_quantity"] == 1
    assert result["relationships"]["orphan_line_item_rows"] == 1
    assert result["relationships"]["line_item_rows_with_ambiguous_header"] == 1
    rec = result["relationships"]["subtotal_reconciliation"]
    assert rec["checked_headers"] == 1
    assert rec["mismatch_headers"] == 0
    assert rec["skipped_ambiguous_or_missing_id"] == 2
    pd.testing.assert_frame_equal(headers, before_h)
    pd.testing.assert_frame_equal(items, before_i)
    assert len(quality_report(result).split()) == 300


def test_tax_boundaries_missing_inputs_and_empty_tables():
    headers, items = frames()
    headers["tax_rate"] = pd.Series(["0", "1", None], dtype="string")
    items.loc[1, "line_total"] = pd.NA
    result = audit(headers, items, "2026-12-22", Decimal("0.01"))
    assert result["invoices"]["issues"]["invalid_tax_values"] == 0
    assert result["invoices"]["arithmetic"]["tax_amount"]["missing_input_rows"] == 1
    assert result["relationships"]["subtotal_reconciliation"]["skipped_missing_or_invalid_amount"] == 1
    empty = audit(headers.iloc[:0], items.iloc[:0], "2026-12-22", Decimal("0.01"))
    json.dumps(empty, allow_nan=False)


def test_cli_from_another_directory_preserves_sources(tmp_path):
    headers, items = frames()
    data = tmp_path / "raw"
    data.mkdir()
    headers.to_csv(data / "invoices.csv", index=False)
    items.to_csv(data / "line_items.csv", index=False)
    paths = list(data.glob("*.csv"))
    before = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    reports = tmp_path / "reports"
    subprocess.run([sys.executable, str(ROOT / "src/audit_raw_invoices.py"),
                    "--data-dir", str(data), "--reports-dir", str(reports)], cwd=tmp_path, check=True)
    result = json.loads((reports / "day1_invoice_audit.json").read_text())
    assert result["metadata"]["source_sha256"] == before
    assert {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths} == before
    assert len((reports / "data_quality_report.md").read_text().split()) == 300
