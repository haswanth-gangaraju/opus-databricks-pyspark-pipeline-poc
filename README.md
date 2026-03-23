# Opus Databricks PySpark Pipeline POC

End-to-end data engineering pipeline demonstrating PySpark ingestion patterns, Silver-layer data quality enforcement, and Databricks Workflows orchestration — without requiring a live Spark cluster.

## Architecture

```
Bronze (Raw Ingestion)  →  Silver (DQ + Transform)  →  Gold (Aggregation)
     BronzeIngestor           SilverTransformer           WorkflowDefinition
     WatermarkTracker         DQResult engine             WorkflowRunSimulator
```

## Modules

| Module | Purpose |
|---|---|
| `ingestion/bronze_ingestor.py` | JDBC/Parquet/CSV reader config, watermark tracking, merge/write-mode helpers |
| `transformations/silver_transformer.py` | Null-rate, uniqueness, referential integrity DQ rules; dedup window specs; audit columns |
| `workflows/workflow_config.py` | Databricks Workflows DAG: task dependencies, retry policies, cluster config, run simulation |

## Key Patterns

- **Incremental load** via `WatermarkTracker` — builds SQL filter for changed-data-capture
- **Partition estimation** — calculates optimal Spark partition count from row count
- **DQ gate** — fails pipeline early if null %, duplicates, or FK violations exceed thresholds
- **DAG validation** — topological sort + cycle detection before workflow submission
- **Failure propagation** — upstream task failure auto-skips all downstream dependents

## Running Tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

Expected: **all tests pass** (~45 tests across Bronze, Silver, Workflow layers).

## Tech Stack

- Python 3.11
- pytest (unit tests — no Spark cluster required)
- Databricks Workflows pattern (simulated DAG execution)
- Delta Lake medallion architecture (Bronze → Silver → Gold)
