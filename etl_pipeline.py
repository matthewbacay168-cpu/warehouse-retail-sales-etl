"""
Warehouse & Retail Sales - ETL pipeline (CSV -> staging -> star schema -> BigQuery)

Stages (the "4 pillars"):
  1. EXTRACT   read the raw CSV as text so nothing is silently converted
  2. TRANSFORM clean text, parse numbers (incl. accounting negatives), handle nulls
  3. MODEL     build dimensions, assign surrogate keys, track item changes (SCD Type 2)
  4. LOAD      resolve fact foreign keys, validate, write to BigQuery

Usage:
  python etl_pipeline.py --csv export.csv --out out/                      # local run + validation
  python etl_pipeline.py --csv export.csv --out out/ --load \
         --project YOUR_PROJECT --dataset warehouse_retail                # also loads BigQuery
"""
import argparse
import datetime
import logging
import os
import re
import sys

import numpy as np
import pandas as pd

MEASURES = ["RETAIL SALES", "RETAIL TRANSFERS", "WAREHOUSE SALES"]
OPEN_END = datetime.date(9999, 12, 31)
log = logging.getLogger("etl")


# --------------------------------------------------------------------------- #
# 1. EXTRACT
# --------------------------------------------------------------------------- #
def extract(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=True)  # everything as text
    df.columns = [c.strip().upper() for c in df.columns]
    log.info("EXTRACT  rows=%d cols=%d", len(df), df.shape[1])
    return df


# --------------------------------------------------------------------------- #
# 2. TRANSFORM (staging)
# --------------------------------------------------------------------------- #
def parse_number(s: pd.Series) -> pd.Series:
    """'(0.17)' -> -0.17 (accounting negative); '12.5' -> 12.5; bad/blank -> NaN."""
    s = s.str.strip()
    neg = s.str.match(r"^\(.*\)$", na=False)
    cleaned = s.str.replace(r"[()$,\s]", "", regex=True)
    out = pd.to_numeric(cleaned, errors="coerce")
    return out.where(~neg, -out)


def clean_text(s: pd.Series) -> pd.Series:
    return s.str.strip().str.replace(r"\s+", " ", regex=True).str.upper()


def transform(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    stats = {}
    df = raw.copy()

    for c in ["SUPPLIER", "ITEM CODE", "ITEM DESCRIPTION", "ITEM TYPE"]:
        df[c] = clean_text(df[c])

    # null handling for dimension attributes -> explicit 'UNKNOWN' members
    stats["null_supplier"] = int(df["SUPPLIER"].isna().sum())
    stats["null_item_type"] = int(df["ITEM TYPE"].isna().sum())
    stats["null_item_desc"] = int(df["ITEM DESCRIPTION"].isna().sum())
    df["SUPPLIER"] = df["SUPPLIER"].fillna("UNKNOWN SUPPLIER")
    df["ITEM TYPE"] = df["ITEM TYPE"].fillna("UNKNOWN")
    df["ITEM DESCRIPTION"] = df["ITEM DESCRIPTION"].fillna("UNKNOWN ITEM")

    # period
    df["YEAR"] = pd.to_numeric(df["YEAR"], errors="raise").astype(int)
    df["MONTH"] = pd.to_numeric(df["MONTH"], errors="raise").astype(int)
    df["PERIOD"] = pd.to_datetime(dict(year=df["YEAR"], month=df["MONTH"], day=1))

    # measures: parse accounting negatives, then fill true nulls with 0
    stats["accounting_negatives"] = {}
    stats["null_measures_filled"] = {}
    stats["source_sum"] = {}
    for m in MEASURES:
        stats["accounting_negatives"][m] = int(df[m].str.strip().str.match(r"^\(.*\)$", na=False).sum())
        df[m] = parse_number(df[m])
        stats.setdefault("negatives_after_parse", {})[m] = int((df[m] < 0).sum())  # "(0.00)" parses to -0.0, not < 0
        stats["null_measures_filled"][m] = int(df[m].isna().sum())
        df[m] = df[m].fillna(0.0)
        stats["source_sum"][m] = float(df[m].sum())

    # grain check: one row per (period, supplier, item_code)
    grain = ["PERIOD", "SUPPLIER", "ITEM CODE"]
    stats["duplicate_grain_rows"] = int(df.duplicated(grain, keep=False).sum())
    if stats["duplicate_grain_rows"]:
        agg = {m: "sum" for m in MEASURES}
        agg.update({"ITEM DESCRIPTION": "first", "ITEM TYPE": "first", "YEAR": "first", "MONTH": "first"})
        df = df.groupby(grain, as_index=False).agg(agg)
    log.info("TRANSFORM rows=%d", len(df))
    return df, stats


# --------------------------------------------------------------------------- #
# 3. MODEL: dimensions + surrogate keys
# --------------------------------------------------------------------------- #
def build_dim_date(stg: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame({"month_start": sorted(stg["PERIOD"].unique())})
    d["date_key"] = d["month_start"].dt.strftime("%Y%m%d").astype(int)
    d["year"] = d["month_start"].dt.year
    d["quarter"] = d["month_start"].dt.quarter
    d["month"] = d["month_start"].dt.month
    d["month_name"] = d["month_start"].dt.month_name()
    return d[["date_key", "month_start", "year", "quarter", "month", "month_name"]]


def build_dim_supplier(stg: pd.DataFrame) -> pd.DataFrame:
    names = sorted(stg["SUPPLIER"].unique())
    d = pd.DataFrame({"supplier_name": names})
    d["supplier_key"] = np.arange(1, len(d) + 1)  # surrogate key
    unknown = d["supplier_name"] == "UNKNOWN SUPPLIER"
    d.loc[unknown, "supplier_key"] = 0  # reserved key for unknown member
    return d[["supplier_key", "supplier_name"]].sort_values("supplier_key").reset_index(drop=True)


def build_dim_item_scd2(stg: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    SCD Type 2 on (item_description, item_type), keyed by the natural key item_code.
    A new row is opened whenever the tracked attributes change between months.
    Returns (dim_item, period_map) where period_map resolves (item_code, period) -> item_key.
    """
    # one attribute set per (item_code, period): most frequent value wins
    def mode(s):
        return s.mode().iloc[0]

    per = (
        stg.groupby(["ITEM CODE", "PERIOD"])
        .agg(item_description=("ITEM DESCRIPTION", mode), item_type=("ITEM TYPE", mode))
        .reset_index()
        .sort_values(["ITEM CODE", "PERIOD"])
    )
    # a new version starts when attributes differ from the previous month of the same item
    prev_desc = per.groupby("ITEM CODE")["item_description"].shift()
    prev_type = per.groupby("ITEM CODE")["item_type"].shift()
    changed = (per["item_description"] != prev_desc) | (per["item_type"] != prev_type)
    per["version_no"] = changed.groupby(per["ITEM CODE"]).cumsum()

    dim = (
        per.groupby(["ITEM CODE", "version_no"], as_index=False)
        .agg(item_description=("item_description", "first"),
             item_type=("item_type", "first"),
             effective_date=("PERIOD", "min"))
        .sort_values(["ITEM CODE", "effective_date"])
        .reset_index(drop=True)
    )
    dim["end_date"] = dim.groupby("ITEM CODE")["effective_date"].shift(-1)  # NaT = still open
    dim["is_current"] = dim["end_date"].isna()
    dim["item_key"] = np.arange(1, len(dim) + 1)  # surrogate key
    dim = dim.rename(columns={"ITEM CODE": "item_code"})
    dim = dim[["item_key", "item_code", "item_description", "item_type",
               "effective_date", "end_date", "is_current"]]

    # resolve each (item_code, period) to the version whose [effective, end) window contains it
    d = dim.rename(columns={"item_code": "ITEM CODE"})
    pm = pd.merge_asof(
        per[["ITEM CODE", "PERIOD"]].sort_values("PERIOD"),
        d[["ITEM CODE", "item_key", "effective_date"]].sort_values("effective_date"),
        left_on="PERIOD", right_on="effective_date", by="ITEM CODE", direction="backward",
    )
    # convert to plain dates (BigQuery DATE); open-ended rows get 9999-12-31.
    # Done last because pandas datetime64[ns] cannot hold year 9999.
    dim["effective_date"] = dim["effective_date"].dt.date
    dim["end_date"] = dim["end_date"].apply(lambda x: OPEN_END if pd.isna(x) else x.date())
    return dim, pm[["ITEM CODE", "PERIOD", "item_key"]]


def build_fact(stg: pd.DataFrame, dim_date, dim_supplier, dim_item, period_map) -> pd.DataFrame:
    f = stg.merge(dim_supplier, left_on="SUPPLIER", right_on="supplier_name", how="left")
    f = f.merge(dim_date[["date_key", "month_start"]], left_on="PERIOD", right_on="month_start", how="left")
    f = f.merge(period_map, on=["ITEM CODE", "PERIOD"], how="left")
    fact = f.rename(columns={
        "RETAIL SALES": "retail_sales",
        "RETAIL TRANSFERS": "retail_transfers",
        "WAREHOUSE SALES": "warehouse_sales",
    })[["date_key", "supplier_key", "item_key", "retail_sales", "retail_transfers", "warehouse_sales"]]
    fact = fact.reset_index(drop=True)
    fact.insert(0, "sales_fact_key", np.arange(1, len(fact) + 1))
    return fact


# --------------------------------------------------------------------------- #
# Validation (writes the evidence for the report)
# --------------------------------------------------------------------------- #
def validate(raw, stats, fact, dim_date, dim_supplier, dim_item) -> list[tuple[str, bool, str]]:
    checks = []

    def add(name, ok, detail):
        checks.append((name, bool(ok), detail))

    add("Row reconciliation (source = fact)", len(raw) == len(fact),
        f"source={len(raw):,} fact={len(fact):,}")
    add("No fan-out / cartesian explosion", fact["sales_fact_key"].is_unique and len(fact) == len(raw),
        f"fact rows {len(fact):,} vs source rows {len(raw):,}")
    for m, col in zip(MEASURES, ["retail_sales", "retail_transfers", "warehouse_sales"]):
        s, t = stats["source_sum"][m], float(fact[col].sum())
        add(f"Measure total preserved: {col}", np.isclose(s, t), f"source={s:,.2f} fact={t:,.2f}")
    for k in ["date_key", "supplier_key", "item_key"]:
        add(f"No NULL/orphan foreign key: {k}", fact[k].notna().all(), f"nulls={int(fact[k].isna().sum())}")
    add("Orphan check: date_key in dim_date", fact["date_key"].isin(dim_date["date_key"]).all(), "")
    add("Orphan check: supplier_key in dim_supplier", fact["supplier_key"].isin(dim_supplier["supplier_key"]).all(), "")
    add("Orphan check: item_key in dim_item", fact["item_key"].isin(dim_item["item_key"]).all(), "")
    add("Surrogate keys unique", dim_item["item_key"].is_unique and dim_supplier["supplier_key"].is_unique
        and dim_date["date_key"].is_unique, "")
    cur = dim_item.groupby("item_code")["is_current"].sum()
    add("SCD2: exactly one current row per item_code", (cur == 1).all(), f"items={len(cur):,}")
    overlap = dim_item.sort_values(["item_code", "effective_date"]).groupby("item_code").apply(
        lambda g: (g["effective_date"].iloc[1:].values < g["end_date"].iloc[:-1].values).any()
        if len(g) > 1 else False, include_groups=False)
    add("SCD2: no overlapping validity windows", not overlap.any(), "")
    add("Accounting negatives preserved (not nulled)",
        (fact[["retail_sales", "retail_transfers", "warehouse_sales"]] < 0).sum().sum()
        == sum(stats["negatives_after_parse"].values()),
        f"negative values in fact={(fact[['retail_sales','retail_transfers','warehouse_sales']] < 0).sum().sum():,} (source parse={sum(stats['negatives_after_parse'].values()):,})")
    return checks


def write_log(path, stats, checks, dims, fact):
    lines = ["ETL VALIDATION LOG", "=" * 60, "", "Data cleaning summary"]
    lines.append(f"  null SUPPLIER -> 'UNKNOWN SUPPLIER' : {stats['null_supplier']:,}")
    lines.append(f"  null ITEM TYPE -> 'UNKNOWN'         : {stats['null_item_type']:,}")
    lines.append(f"  duplicate grain rows                : {stats['duplicate_grain_rows']:,}")
    for m in MEASURES:
        lines.append(f"  {m}: accounting negatives parsed={stats['accounting_negatives'][m]:,}, "
                     f"true nulls filled with 0={stats['null_measures_filled'][m]:,}")
    lines += ["", "Table row counts"]
    for n, d in dims.items():
        lines.append(f"  {n:<14}{len(d):>10,}")
    lines.append(f"  {'fact_sales':<14}{len(fact):>10,}")
    lines += ["", "Validation checks"]
    for name, ok, detail in checks:
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}")
    lines.append("")
    lines.append("RESULT: " + ("ALL CHECKS PASSED" if all(c[1] for c in checks) else "FAILURES PRESENT"))
    text = "\n".join(lines)
    with open(path, "w") as fh:
        fh.write(text)
    print(text)


# --------------------------------------------------------------------------- #
# 4. LOAD
# --------------------------------------------------------------------------- #
def load_bigquery(project, dataset, tables: dict):
    from google.cloud import bigquery  # pip install google-cloud-bigquery pyarrow

    client = bigquery.Client(project=project)
    client.create_dataset(bigquery.Dataset(f"{project}.{dataset}"), exists_ok=True)
    cfg = bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE")  # idempotent re-runs
    for name, df in tables.items():
        job = client.load_table_from_dataframe(df, f"{project}.{dataset}.{name}", job_config=cfg)
        job.result()
        log.info("LOAD     %s.%s.%s rows=%d", project, dataset, name, client.get_table(job.destination).num_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("--load", action="store_true")
    ap.add_argument("--project")
    ap.add_argument("--dataset", default="warehouse_retail")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    os.makedirs(a.out, exist_ok=True)

    raw = extract(a.csv)
    stg, stats = transform(raw)
    dim_date = build_dim_date(stg)
    dim_supplier = build_dim_supplier(stg)
    dim_item, period_map = build_dim_item_scd2(stg)
    fact = build_fact(stg, dim_date, dim_supplier, dim_item, period_map)

    checks = validate(raw, stats, fact, dim_date, dim_supplier, dim_item)
    dims = {"dim_date": dim_date, "dim_supplier": dim_supplier, "dim_item": dim_item}
    write_log(os.path.join(a.out, "validation_log.txt"), stats, checks, dims, fact)
    if not all(c[1] for c in checks):
        sys.exit("Validation failed - not loading.")

    tables = {**dims, "fact_sales": fact}
    for n, df in tables.items():
        df.to_csv(os.path.join(a.out, f"{n}.csv"), index=False)
    if a.load:
        load_bigquery(a.project, a.dataset, tables)


if __name__ == "__main__":
    main()
