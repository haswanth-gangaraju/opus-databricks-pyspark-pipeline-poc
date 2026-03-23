"""
Bronze Layer Ingestor — raw data ingestion with PySpark.
Simulates reading from JDBC/cloud storage into Delta Bronze tables.
"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class BronzeIngestionConfig:
    source_format: str          # "jdbc", "parquet", "csv", "json"
    source_path: str
    target_table: str
    partition_col: Optional[str] = None
    num_partitions: int = 8
    fetch_size: int = 50000


class BronzeIngestor:
    """Handles raw data ingestion into Bronze Delta layer."""

    SUPPORTED_FORMATS = {"jdbc", "parquet", "csv", "json", "delta"}

    def __init__(self, config: BronzeIngestionConfig):
        if config.source_format not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported format '{config.source_format}'. "
                f"Supported: {sorted(self.SUPPORTED_FORMATS)}"
            )
        if config.num_partitions < 1:
            raise ValueError("num_partitions must be >= 1")
        if config.fetch_size < 1000:
            raise ValueError("fetch_size must be >= 1000 for performance")
        self.config = config

    def build_reader_options(self) -> dict:
        """Construct PySpark reader options from config."""
        opts = {"format": self.config.source_format}
        if self.config.source_format == "jdbc":
            opts["fetchsize"] = str(self.config.fetch_size)
            opts["numPartitions"] = str(self.config.num_partitions)
            if self.config.partition_col:
                opts["partitionColumn"] = self.config.partition_col
        elif self.config.source_format == "csv":
            opts["header"] = "true"
            opts["inferSchema"] = "true"
        return opts

    def compute_target_path(self, base_path: str) -> str:
        """Resolve Delta table target path."""
        clean = self.config.target_table.replace(".", "/").replace(" ", "_")
        return f"{base_path}/{clean}"

    def estimate_partitions(self, row_count: int) -> int:
        """
        Estimate optimal partition count using 128 MB target partition size.
        Assumes ~1 KB avg row size.
        """
        if row_count <= 0:
            raise ValueError("row_count must be positive")
        rows_per_partition = 128 * 1024  # 128 MB / ~1 KB per row
        return max(1, -(-row_count // rows_per_partition))  # ceiling div

    def validate_schema(self, columns: list[str], required: list[str]) -> list[str]:
        """Return list of required columns missing from source schema."""
        return [c for c in required if c not in columns]

    def get_write_mode(self, is_full_refresh: bool) -> str:
        """Determine Delta write mode."""
        return "overwrite" if is_full_refresh else "append"

    def build_merge_condition(self, key_col: str) -> str:
        """Build MERGE ON condition for upsert pattern."""
        return f"target.{key_col} = source.{key_col}"

    def qualify_table_name(self, catalog: str, schema: str) -> str:
        """Return Unity Catalog three-part table name."""
        return f"{catalog}.{schema}.{self.config.target_table}"


class WatermarkTracker:
    """Tracks incremental load watermarks for JDBC sources."""

    def __init__(self, table_name: str):
        self.table_name = table_name
        self._watermarks: dict[str, str] = {}

    def get(self, col: str) -> Optional[str]:
        return self._watermarks.get(col)

    def update(self, col: str, value: str) -> None:
        if not value:
            raise ValueError("Watermark value cannot be empty")
        self._watermarks[col] = value

    def build_incremental_filter(self, col: str) -> Optional[str]:
        """Return SQL WHERE clause for incremental extraction."""
        val = self._watermarks.get(col)
        if val is None:
            return None
        return f"{col} > '{val}'"

    def reset(self, col: str) -> None:
        self._watermarks.pop(col, None)
