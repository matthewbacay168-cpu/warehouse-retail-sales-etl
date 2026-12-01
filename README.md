# Warehouse & Retail Sales ETL Pipeline

Python ETL pipeline that loads the Montgomery County (MD) Warehouse and Retail Sales
dataset into a Kimball-style star schema in Google BigQuery.

**Source data:** https://catalog.data.gov/dataset/warehouse-and-retail-sales (download as CSV, save as `export.csv`)

## Pipeline stages
1. **Extract** – read CSV as text (352,419 rows)
2. **Transform** – clean text, parse accounting negatives like `(0.17)`, handle nulls
3. **Model** – build `dim_date`, `dim_supplier`, `dim_item` (SCD Type 2), assign surrogate keys
4. **Load** – resolve fact keys, run 15 validation checks, load to BigQuery

## Tables
`dim_date`, `dim_supplier`, `dim_item`, `fact_sales`

## How to run
```bash
pip install pandas numpy google-cloud-bigquery pyarrow

# local run + validation only
python etl_pipeline.py --csv export.csv --out out/

# also load into BigQuery
python etl_pipeline.py --csv export.csv --out out/ --load --project YOUR_PROJECT_ID --dataset warehouse_retail
```
See `validation_log.txt` for the results of the run.
