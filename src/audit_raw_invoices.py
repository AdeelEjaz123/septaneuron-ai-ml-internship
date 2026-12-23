"""Read-only invoice profiling and validation; run from any working directory."""

from __future__ import annotations

import argparse
from collections import defaultdict
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HEADERS = "invoice_id vendor_id invoice_date due_date currency subtotal tax_rate tax_amount total_amount payment_status".split()
ITEMS = "line_item_id invoice_id product_name quantity unit_price line_total".split()
PROBABILITIES = [0.01, 0.05, 0.50, 0.95, 0.99]


def read_csv(path: Path, required: list[str]) -> pd.DataFrame:
    """Preserve raw tokens, recognizing only the documented missing markers."""
    frame = pd.read_csv(path, dtype="string", keep_default_na=False, na_values=["", "N/A"], encoding="utf-8")
    absent = set(required) - set(frame.columns)
    if absent:
        raise ValueError(f"{path.name}: missing columns {sorted(absent)}")
    return frame


def decimal_value(value) -> Decimal | None:
    if pd.isna(value):
        return None
    try:
        parsed = Decimal(str(value))
        return parsed if parsed.is_finite() else None
    except InvalidOperation:
        return None


def normalized(series: pd.Series) -> pd.Series:
    return series.str.strip().replace("", pd.NA)


def count(mask: pd.Series) -> int:
    return int(mask.fillna(False).sum())


def distribution(series: pd.Series) -> list[dict]:
    """Lists preserve missing groups without reserving a possible raw value."""
    return [
        {"value": None if pd.isna(value) else str(value), "count": int(n),
         "percentage": round(100 * n / len(series), 6) if len(series) else 0.0}
        for value, n in series.value_counts(dropna=False, sort=False).items()
    ]


def profile(frame: pd.DataFrame) -> dict:
    return {"row_count": len(frame), "missing_values": {
        column: {"count": int(frame[column].isna().sum()),
                 "percentage": round(float(frame[column].isna().mean() * 100), 6) if len(frame) else 0.0}
        for column in frame.columns
    }}


def duplicates(series: pd.Series) -> dict:
    present = series.dropna()
    return {"beyond_first": count(present.duplicated()),
            "rows_in_duplicate_groups": count(present.duplicated(keep=False)),
            "distinct_duplicated_ids": int(present[present.duplicated()].nunique())}


def quantiles(series: pd.Series) -> dict:
    numeric = pd.to_numeric(series, errors="coerce").astype(float)
    valid = numeric[np.isfinite(numeric)]
    return {"included_count": len(valid), "excluded_count": len(series) - len(valid),
            "values": {f"p{int(p * 100):02d}": float(valid.quantile(p, interpolation="linear")) if len(valid) else None
                       for p in PROBABILITIES}}


def arithmetic(frame: pd.DataFrame, columns: list[str], operation, tolerance: Decimal) -> dict:
    result = {"checked_rows": 0, "mismatch_rows": 0, "missing_input_rows": 0, "invalid_numeric_input_rows": 0}
    for raw in frame[columns].itertuples(index=False, name=None):
        if any(pd.isna(value) for value in raw):
            result["missing_input_rows"] += 1
            continue
        values = [decimal_value(value) for value in raw]
        if any(value is None for value in values):
            result["invalid_numeric_input_rows"] += 1
            continue
        result["checked_rows"] += 1
        expected = operation(*values[:-1])
        result["mismatch_rows"] += int(abs(values[-1] - expected) > tolerance)
    return result


def audit(headers: pd.DataFrame, items: pd.DataFrame, snapshot_date: str, tolerance: Decimal) -> dict:
    result = {"invoices": profile(headers), "line_items": profile(items)}
    h, i = result["invoices"], result["line_items"]
    h["duplicate_invoice_ids"] = duplicates(headers.invoice_id)
    i["duplicate_line_item_ids"] = duplicates(items.line_item_id)
    h["unique_vendor_count"] = int(normalized(headers.vendor_id).nunique())
    currency = normalized(headers.currency).str.upper()
    h["currency_distribution_raw"] = distribution(headers.currency)
    h["currency_distribution_normalized"] = distribution(currency)
    h["tax_rate_distribution_raw"] = distribution(headers.tax_rate)
    h["total_amount_quantiles_pooled"] = quantiles(headers.total_amount)
    h["total_amount_quantiles_by_currency"] = [
        {"currency": None if pd.isna(code) else str(code), **quantiles(group.total_amount)}
        for code, group in headers.groupby(currency, dropna=False, sort=True)
    ]
    h_issues, i_issues = {}, {}
    h["issues"], i["issues"] = h_issues, i_issues
    h_issues["missing_vendor_ids"] = count(headers.vendor_id.isna())
    h_issues["whitespace_only_vendor_ids"] = count(headers.vendor_id.notna() & normalized(headers.vendor_id).isna())
    h_issues["vendor_ids_with_surrounding_whitespace"] = count(headers.vendor_id.ne(headers.vendor_id.str.strip()))
    h_issues["currency_values_changed_by_normalization"] = count(headers.currency.ne(currency))
    for frame, issues, columns in [(headers, h_issues, ["subtotal", "tax_rate", "tax_amount", "total_amount"]),
                                    (items, i_issues, ["quantity", "unit_price", "line_total"])]:
        for column in columns:
            values = frame[column].map(decimal_value)
            issues[f"invalid_numeric_{column}"] = count(frame[column].notna() & values.isna())
            issues[f"negative_{column}"] = sum(value is not None and value < 0 for value in values)
    tax = headers.tax_rate.map(decimal_value)
    h_issues["tax_rate_out_of_range"] = sum(value is not None and not 0 <= value <= 1 for value in tax)
    h_issues["invalid_tax_values"] = h_issues["tax_rate_out_of_range"] + h_issues["invalid_numeric_tax_rate"]
    quantity = items.quantity.map(decimal_value)
    i_issues["zero_quantity"] = sum(value is not None and value == 0 for value in quantity)
    i_issues["fractional_quantity"] = sum(value is not None and value != value.to_integral_value() for value in quantity)
    i_issues["invalid_quantity_values"] = sum(value is None or value <= 0 or value != value.to_integral_value() for value in quantity)
    dates = {}
    for column in ["invoice_date", "due_date"]:
        parsed = pd.to_datetime(headers[column], format="%Y-%m-%d", errors="coerce")
        strict = headers[column].str.fullmatch(r"\d{4}-\d{2}-\d{2}").fillna(False)
        dates[column] = parsed.where(strict)
        h_issues[f"invalid_{column}"] = count(headers[column].notna() & dates[column].isna())
    h_issues["future_invoice_dates"] = count(dates["invoice_date"] > pd.Timestamp(snapshot_date))
    h_issues["due_date_before_invoice_date"] = count(dates["due_date"] < dates["invoice_date"])
    h["arithmetic"] = {
        "tax_amount": arithmetic(headers, ["subtotal", "tax_rate", "tax_amount"],
                                 lambda subtotal, rate: (subtotal * rate).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP), tolerance),
        "total_amount": arithmetic(headers, ["subtotal", "tax_amount", "total_amount"], lambda subtotal, tax: subtotal + tax, tolerance),
    }
    i["arithmetic"] = {"line_total": arithmetic(items, ["quantity", "unit_price", "line_total"], lambda quantity, price: quantity * price, tolerance)}
    header_ids = set(headers.invoice_id.dropna())
    item_ids = set(items.invoice_id.dropna())
    ambiguous = set(headers.loc[headers.invoice_id.duplicated(keep=False), "invoice_id"].dropna())
    relations = {
        "orphan_line_item_rows": count(items.invoice_id.notna() & ~items.invoice_id.isin(header_ids)),
        "missing_line_item_invoice_ids": count(items.invoice_id.isna()),
        "missing_header_invoice_ids": count(headers.invoice_id.isna()),
        "line_item_rows_with_ambiguous_header": count(items.invoice_id.isin(ambiguous)),
        "header_rows_without_line_items": count(headers.invoice_id.notna() & ~headers.invoice_id.isin(item_ids)),
    }
    # Never join duplicate headers. Sum original detail values exactly once.
    sums = defaultdict(lambda: Decimal("0"))
    invalid_groups = set()
    for invoice_id, raw in items[["invoice_id", "line_total"]].itertuples(index=False, name=None):
        if pd.isna(invoice_id):
            continue
        value = decimal_value(raw)
        if value is None:
            invalid_groups.add(invoice_id)
        else:
            sums[invoice_id] += value
    reconciliation = {"checked_headers": 0, "mismatch_headers": 0,
                      "skipped_ambiguous_or_missing_id": 0, "skipped_no_line_items": 0,
                      "skipped_missing_or_invalid_amount": 0}
    for invoice_id, raw in headers[["invoice_id", "subtotal"]].itertuples(index=False, name=None):
        if pd.isna(invoice_id) or invoice_id in ambiguous:
            reconciliation["skipped_ambiguous_or_missing_id"] += 1
        elif invoice_id not in item_ids:
            reconciliation["skipped_no_line_items"] += 1
        elif decimal_value(raw) is None or invoice_id in invalid_groups:
            reconciliation["skipped_missing_or_invalid_amount"] += 1
        else:
            reconciliation["checked_headers"] += 1
            reconciliation["mismatch_headers"] += int(abs(decimal_value(raw) - sums[invoice_id]) > tolerance)
    relations["subtotal_reconciliation"] = reconciliation
    result["relationships"] = relations
    return result


def quality_report(result: dict, snapshot_date: str = "2026-12-22") -> str:
    """Generate a reproducible, exactly 300-word narrative from computed metrics."""
    h, i = result["invoices"], result["line_items"]
    hi, ii, rel = h["issues"], i["issues"], result["relationships"]
    snapshot_label = pd.Timestamp(snapshot_date).strftime("%B %d, %Y")
    return f"""This audit examines {h['row_count']:,} invoice headers and {i['row_count']:,} line items without modifying source records. Future invoice dates are assessed against the snapshot, {snapshot_label}, rather than execution time. Missing percentages, distributions, and quantiles appear in the JSON.

Header invoice identifiers contain {h['duplicate_invoice_ids']['beyond_first']:,} duplicates beyond their first occurrence. These may cause duplicate payments or multiply detail rows during joins. Reconciliation excludes ambiguous headers until identifiers can be investigated. There are {hi['missing_vendor_ids']:,} missing vendor identifiers; {h['unique_vendor_count']:,} distinct vendors remain after whitespace trimming and missing exclusion. Missing suppliers undermine attribution, payment controls, and vendor risk analysis. Recover identifiers from records before downstream processing.

Line items contain {ii['negative_quantity']:,} negative quantities, {ii['zero_quantity']:,} zero quantities, and {ii['fractional_quantity']:,} fractional quantities. Such entries violate the positive whole quantity convention and can distort volumes and balances. Investigate credit notes separately and apply documented validation rules. Negative unit prices occur in {ii['negative_unit_price']:,} rows and require verification.

Tax rates contain {hi['invalid_tax_values']:,} invalid values, including {hi['tax_rate_out_of_range']:,} outside the permitted zero to one range. Missing rates are reported separately. These fictional bounds are training conventions, not jurisdictional tax advice. Tax arithmetic differs beyond tolerance in {h['arithmetic']['tax_amount']['mismatch_rows']:,} headers, using decimal arithmetic and half up rounding. Verify source calculations before proposing corrections.

There are {hi['future_invoice_dates']:,} future invoice dates and {hi['due_date_before_invoice_date']:,} due dates preceding invoice dates. Investigate entry errors and period cutoff effects. Future due dates alone are acceptable. Relationship checks identify {rel['orphan_line_item_rows']:,} orphan detail rows, which can disconnect expenses from invoices.

Currency normalization changes {hi['currency_values_changed_by_normalization']:,} header values. Compare monetary quantiles within normalized currencies; pooled figures have no common monetary unit. Prioritize identifier repair, required fields, numeric validation, and reconciliation. Preserve originals, quarantine suspect records during later cleaning, and rerun these checks after approved remediation. Issue counts overlap; summing them does not measure unique affected records. Maintain decisions and review exceptions with finance before acceptance.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/audit.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    snapshot = config["snapshot_date"]
    pd.Timestamp(snapshot)  # Fail early for an invalid configuration.
    tolerance = Decimal(config["monetary_tolerance"])
    if not tolerance.is_finite() or tolerance < 0:
        raise ValueError("monetary_tolerance must be finite and nonnegative")
    paths = [args.data_dir / name for name in ["invoices.csv", "line_items.csv"]]
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    result = audit(read_csv(paths[0], HEADERS), read_csv(paths[1], ITEMS), snapshot, tolerance)
    result["metadata"] = {
        "snapshot_date": snapshot, "source_sha256": hashes,
        "missing_markers": ["", "N/A"], "monetary_tolerance": str(tolerance),
        "tax_rounding": "ROUND_HALF_UP to two decimal places",
        "quantile_interpolation": "linear", "pooled_quantiles_warning": "Mixed currencies: no common monetary unit.",
        "issue_counts_overlap": True, "id_matching": "Exact raw IDs; no normalization or duplicate removal",
        "software": {"pandas": pd.__version__, "numpy": np.__version__},
    }
    for path in paths:
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path.name]:
            raise RuntimeError(f"Source changed during audit: {path}")
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    (args.reports_dir / "day1_invoice_audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.reports_dir / "data_quality_report.md").write_text(quality_report(result, snapshot), encoding="utf-8")
    print(f"Audited {result['invoices']['row_count']:,} headers; reports saved to {args.reports_dir}")


if __name__ == "__main__":
    main()
