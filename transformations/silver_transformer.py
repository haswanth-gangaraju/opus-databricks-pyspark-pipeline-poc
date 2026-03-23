"""
Silver Layer Transformer — PySpark data quality and standardisation logic.
Applies cleansing, deduplication, and schema enforcement.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DQResult:
    passed: bool
    rule: str
    failed_count: int
    total_count: int
    error_pct: float = 0.0
    details: str = ""

    def __post_init__(self):
        if self.total_count > 0:
            self.error_pct = round(self.failed_count / self.total_count * 100, 2)


@dataclass
class TransformConfig:
    source_table: str
    target_table: str
    dedup_keys: list[str] = field(default_factory=list)
    null_threshold_pct: float = 5.0   # max % nulls allowed
    dq_fail_threshold_pct: float = 10.0


class SilverTransformer:
    """Applies Silver-layer DQ rules and structural transformations."""

    NUMERIC_TYPES = {"integer", "long", "double", "float", "decimal"}
    STRING_TYPES = {"string", "varchar"}

    def __init__(self, config: TransformConfig):
        if config.null_threshold_pct < 0 or config.null_threshold_pct > 100:
            raise ValueError("null_threshold_pct must be between 0 and 100")
        if config.dq_fail_threshold_pct < 0 or config.dq_fail_threshold_pct > 100:
            raise ValueError("dq_fail_threshold_pct must be between 0 and 100")
        self.config = config

    # ------------------------------------------------------------------ #
    # Schema helpers                                                        #
    # ------------------------------------------------------------------ #

    def cast_column_type(self, col_name: str, source_type: str, target_type: str) -> str:
        """Return Spark SQL CAST expression."""
        if target_type not in self.NUMERIC_TYPES | self.STRING_TYPES | {"date", "timestamp", "boolean"}:
            raise ValueError(f"Unsupported target type: {target_type}")
        return f"CAST({col_name} AS {target_type}) AS {col_name}"

    def add_audit_columns(self, existing_cols: list[str]) -> list[str]:
        """Append standard audit columns if not already present."""
        audit = ["_ingestion_ts", "_source_system", "_batch_id"]
        return existing_cols + [c for c in audit if c not in existing_cols]

    def standardise_column_name(self, raw: str) -> str:
        """Normalise column name to snake_case, strip special chars."""
        import re
        clean = re.sub(r"[^a-zA-Z0-9_]", "_", raw.strip().lower())
        clean = re.sub(r"_+", "_", clean).strip("_")
        return clean

    # ------------------------------------------------------------------ #
    # DQ rule evaluators                                                    #
    # ------------------------------------------------------------------ #

    def check_null_rate(self, col: str, null_count: int, total: int) -> DQResult:
        """Fail if null % exceeds threshold."""
        failed = null_count
        passed = (null_count / total * 100) <= self.config.null_threshold_pct if total > 0 else True
        return DQResult(
            passed=passed,
            rule=f"null_rate({col})",
            failed_count=failed,
            total_count=total,
            details=f"threshold={self.config.null_threshold_pct}%"
        )

    def check_positive_values(self, col: str, negative_count: int, total: int) -> DQResult:
        """Fail if any negative values exist in a numeric column."""
        return DQResult(
            passed=negative_count == 0,
            rule=f"positive_values({col})",
            failed_count=negative_count,
            total_count=total,
        )

    def check_referential_integrity(
        self, fk_col: str, orphan_count: int, total: int
    ) -> DQResult:
        """Fail if orphaned FK rows exceed threshold."""
        pct = (orphan_count / total * 100) if total > 0 else 0
        passed = pct <= self.config.dq_fail_threshold_pct
        return DQResult(
            passed=passed,
            rule=f"referential_integrity({fk_col})",
            failed_count=orphan_count,
            total_count=total,
            details=f"threshold={self.config.dq_fail_threshold_pct}%"
        )

    def check_uniqueness(self, key_cols: list[str], dup_count: int, total: int) -> DQResult:
        """Fail if duplicate keys exist."""
        return DQResult(
            passed=dup_count == 0,
            rule=f"uniqueness({','.join(key_cols)})",
            failed_count=dup_count,
            total_count=total,
        )

    # ------------------------------------------------------------------ #
    # Deduplication helpers                                                 #
    # ------------------------------------------------------------------ #

    def build_dedup_window_spec(self, order_col: str = "_ingestion_ts") -> str:
        """Return window spec for row_number dedup over dedup_keys."""
        if not self.config.dedup_keys:
            raise ValueError("dedup_keys must be set for dedup window")
        partition_cols = ", ".join(self.config.dedup_keys)
        return (
            f"PARTITION BY {partition_cols} ORDER BY {order_col} DESC"
        )

    def should_apply_dedup(self) -> bool:
        return len(self.config.dedup_keys) > 0

    # ------------------------------------------------------------------ #
    # Aggregate helpers                                                     #
    # ------------------------------------------------------------------ #

    def build_aggregation_sql(
        self,
        group_cols: list[str],
        agg_exprs: dict[str, str],
        source_table: str,
    ) -> str:
        """Build GROUP BY SQL from column list and aggregation dict."""
        if not group_cols:
            raise ValueError("group_cols cannot be empty")
        if not agg_exprs:
            raise ValueError("agg_exprs cannot be empty")
        select_parts = list(group_cols) + [
            f"{expr} AS {alias}" for alias, expr in agg_exprs.items()
        ]
        select_clause = ",\n  ".join(select_parts)
        group_clause = ", ".join(group_cols)
        return (
            f"SELECT\n  {select_clause}\nFROM {source_table}\n"
            f"GROUP BY {group_clause}"
        )

    def aggregate_results(self, results: list[DQResult]) -> dict:
        """Summarise a list of DQ results."""
        return {
            "total_rules": len(results),
            "passed": sum(1 for r in results if r.passed),
            "failed": sum(1 for r in results if not r.passed),
            "all_passed": all(r.passed for r in results),
        }
