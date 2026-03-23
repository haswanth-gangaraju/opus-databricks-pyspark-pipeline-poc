"""
Test suite for opus-databricks-pyspark-pipeline-poc.
Tests: BronzeIngestor, WatermarkTracker, SilverTransformer, WorkflowDefinition, WorkflowRunSimulator.
"""
import pytest
from ingestion.bronze_ingestor import BronzeIngestionConfig, BronzeIngestor, WatermarkTracker
from transformations.silver_transformer import DQResult, TransformConfig, SilverTransformer
from workflows.workflow_config import (
    ClusterConfig, ClusterType, RetryPolicy, RunResult,
    TaskType, WorkflowDefinition, WorkflowRunSimulator, WorkflowTask,
)


# =========================================================
# BronzeIngestor
# =========================================================

class TestBronzeIngestor:

    def _cfg(self, fmt="jdbc", table="raw.orders", partitions=8, fetch=50000, part_col=None):
        return BronzeIngestionConfig(
            source_format=fmt,
            source_path="s3://bucket/raw/orders",
            target_table=table,
            partition_col=part_col,
            num_partitions=partitions,
            fetch_size=fetch,
        )

    def test_valid_jdbc_config(self):
        ing = BronzeIngestor(self._cfg())
        assert ing.config.source_format == "jdbc"

    def test_invalid_format_raises(self):
        with pytest.raises(ValueError, match="Unsupported format"):
            BronzeIngestor(self._cfg(fmt="xml"))

    def test_zero_partitions_raises(self):
        with pytest.raises(ValueError, match="num_partitions must be >= 1"):
            BronzeIngestor(self._cfg(partitions=0))

    def test_small_fetch_size_raises(self):
        with pytest.raises(ValueError, match="fetch_size must be >= 1000"):
            BronzeIngestor(self._cfg(fetch=500))

    def test_jdbc_reader_options_include_fetchsize(self):
        opts = BronzeIngestor(self._cfg()).build_reader_options()
        assert opts["fetchsize"] == "50000"
        assert opts["numPartitions"] == "8"

    def test_jdbc_reader_options_with_partition_col(self):
        opts = BronzeIngestor(self._cfg(part_col="order_id")).build_reader_options()
        assert opts["partitionColumn"] == "order_id"

    def test_csv_reader_options_has_header(self):
        cfg = BronzeIngestionConfig("csv", "s3://b/f.csv", "raw.csv_tbl")
        opts = BronzeIngestor(cfg).build_reader_options()
        assert opts["header"] == "true"
        assert opts["inferSchema"] == "true"

    def test_compute_target_path(self):
        ing = BronzeIngestor(self._cfg(table="bronze.orders"))
        path = ing.compute_target_path("/mnt/delta")
        assert path == "/mnt/delta/bronze/orders"

    def test_estimate_partitions_large(self):
        ing = BronzeIngestor(self._cfg())
        n = ing.estimate_partitions(10_000_000)
        assert n > 1

    def test_estimate_partitions_minimum_one(self):
        ing = BronzeIngestor(self._cfg())
        assert ing.estimate_partitions(1) == 1

    def test_estimate_partitions_zero_raises(self):
        with pytest.raises(ValueError):
            BronzeIngestor(self._cfg()).estimate_partitions(0)

    def test_validate_schema_missing_cols(self):
        ing = BronzeIngestor(self._cfg())
        missing = ing.validate_schema(["id", "amount"], ["id", "amount", "ts"])
        assert missing == ["ts"]

    def test_validate_schema_all_present(self):
        ing = BronzeIngestor(self._cfg())
        assert ing.validate_schema(["a", "b", "c"], ["a", "b"]) == []

    def test_write_mode_full_refresh(self):
        assert BronzeIngestor(self._cfg()).get_write_mode(True) == "overwrite"

    def test_write_mode_incremental(self):
        assert BronzeIngestor(self._cfg()).get_write_mode(False) == "append"

    def test_merge_condition(self):
        cond = BronzeIngestor(self._cfg()).build_merge_condition("order_id")
        assert "target.order_id = source.order_id" in cond

    def test_qualify_table_name(self):
        name = BronzeIngestor(self._cfg()).qualify_table_name("main", "bronze")
        assert name == "main.bronze.raw.orders"

    def test_parquet_format_accepted(self):
        cfg = BronzeIngestionConfig("parquet", "s3://b/data/", "raw.parquet_tbl")
        ing = BronzeIngestor(cfg)
        assert ing.config.source_format == "parquet"


class TestWatermarkTracker:

    def test_get_none_when_unset(self):
        wm = WatermarkTracker("orders")
        assert wm.get("updated_at") is None

    def test_update_and_get(self):
        wm = WatermarkTracker("orders")
        wm.update("updated_at", "2024-01-15 00:00:00")
        assert wm.get("updated_at") == "2024-01-15 00:00:00"

    def test_empty_value_raises(self):
        wm = WatermarkTracker("orders")
        with pytest.raises(ValueError, match="empty"):
            wm.update("updated_at", "")

    def test_incremental_filter_returns_none_when_unset(self):
        assert WatermarkTracker("t").build_incremental_filter("col") is None

    def test_incremental_filter_builds_sql(self):
        wm = WatermarkTracker("t")
        wm.update("ts", "2024-06-01")
        flt = wm.build_incremental_filter("ts")
        assert flt == "ts > '2024-06-01'"

    def test_reset_clears_watermark(self):
        wm = WatermarkTracker("t")
        wm.update("ts", "2024-01-01")
        wm.reset("ts")
        assert wm.get("ts") is None


# =========================================================
# SilverTransformer
# =========================================================

class TestSilverTransformer:

    def _cfg(self, dedup_keys=None):
        return TransformConfig(
            source_table="bronze.orders",
            target_table="silver.orders",
            dedup_keys=dedup_keys or ["order_id"],
        )

    def test_null_rate_pass(self):
        t = SilverTransformer(self._cfg())
        r = t.check_null_rate("amount", null_count=2, total=100)
        assert r.passed is True  # 2% < 5% threshold

    def test_null_rate_fail(self):
        t = SilverTransformer(self._cfg())
        r = t.check_null_rate("amount", null_count=20, total=100)
        assert r.passed is False  # 20% > 5%

    def test_positive_values_pass(self):
        t = SilverTransformer(self._cfg())
        r = t.check_positive_values("amount", 0, 500)
        assert r.passed is True

    def test_positive_values_fail(self):
        t = SilverTransformer(self._cfg())
        r = t.check_positive_values("amount", 3, 500)
        assert r.passed is False

    def test_referential_integrity_pass(self):
        t = SilverTransformer(self._cfg())
        r = t.check_referential_integrity("customer_id", 0, 1000)
        assert r.passed is True

    def test_referential_integrity_fail(self):
        t = SilverTransformer(self._cfg())
        r = t.check_referential_integrity("customer_id", 200, 1000)
        assert r.passed is False  # 20% > 10% threshold

    def test_uniqueness_pass(self):
        t = SilverTransformer(self._cfg())
        r = t.check_uniqueness(["order_id"], 0, 1000)
        assert r.passed is True

    def test_uniqueness_fail(self):
        t = SilverTransformer(self._cfg())
        r = t.check_uniqueness(["order_id"], 5, 1000)
        assert r.passed is False

    def test_cast_expression(self):
        t = SilverTransformer(self._cfg())
        expr = t.cast_column_type("amount", "string", "double")
        assert "CAST(amount AS double)" in expr

    def test_unsupported_cast_type_raises(self):
        t = SilverTransformer(self._cfg())
        with pytest.raises(ValueError, match="Unsupported target type"):
            t.cast_column_type("col", "string", "xml")

    def test_add_audit_columns(self):
        t = SilverTransformer(self._cfg())
        cols = t.add_audit_columns(["id", "amount"])
        assert "_ingestion_ts" in cols
        assert "_source_system" in cols
        assert "_batch_id" in cols

    def test_add_audit_columns_no_duplicates(self):
        t = SilverTransformer(self._cfg())
        cols = t.add_audit_columns(["id", "_ingestion_ts"])
        assert cols.count("_ingestion_ts") == 1

    def test_standardise_column_name(self):
        t = SilverTransformer(self._cfg())
        assert t.standardise_column_name("Order ID") == "order_id"
        assert t.standardise_column_name("  Amount$Value  ") == "amount_value"

    def test_dedup_window_spec_built(self):
        t = SilverTransformer(self._cfg(dedup_keys=["order_id"]))
        spec = t.build_dedup_window_spec()
        assert "PARTITION BY order_id" in spec
        assert "ORDER BY _ingestion_ts DESC" in spec

    def test_dedup_window_spec_no_keys_raises(self):
        t = SilverTransformer(TransformConfig("src", "tgt"))
        with pytest.raises(ValueError, match="dedup_keys must be set"):
            t.build_dedup_window_spec()

    def test_should_apply_dedup_true(self):
        assert SilverTransformer(self._cfg(dedup_keys=["id"])).should_apply_dedup() is True

    def test_should_apply_dedup_false(self):
        assert SilverTransformer(TransformConfig("s", "t")).should_apply_dedup() is False

    def test_aggregation_sql_built(self):
        t = SilverTransformer(self._cfg())
        sql = t.build_aggregation_sql(
            group_cols=["region"],
            agg_exprs={"total_sales": "SUM(amount)"},
            source_table="silver.orders"
        )
        assert "GROUP BY region" in sql
        assert "SUM(amount) AS total_sales" in sql

    def test_aggregation_empty_groups_raises(self):
        t = SilverTransformer(self._cfg())
        with pytest.raises(ValueError, match="group_cols cannot be empty"):
            t.build_aggregation_sql([], {"c": "SUM(x)"}, "t")

    def test_aggregate_results_summary(self):
        t = SilverTransformer(self._cfg())
        results = [
            DQResult(True, "r1", 0, 100),
            DQResult(False, "r2", 5, 100),
        ]
        summary = t.aggregate_results(results)
        assert summary["total_rules"] == 2
        assert summary["passed"] == 1
        assert summary["failed"] == 1
        assert summary["all_passed"] is False

    def test_null_threshold_invalid_raises(self):
        with pytest.raises(ValueError):
            SilverTransformer(TransformConfig("s", "t", null_threshold_pct=110))


# =========================================================
# WorkflowDefinition & WorkflowRunSimulator
# =========================================================

class TestWorkflowDefinition:

    def _simple_workflow(self):
        wf = WorkflowDefinition(name="test_wf")
        wf.add_task(WorkflowTask("ingest", TaskType.NOTEBOOK, notebook_path="/nb/ingest"))
        wf.add_task(WorkflowTask("transform", TaskType.NOTEBOOK, notebook_path="/nb/transform", depends_on=["ingest"]))
        wf.add_task(WorkflowTask("load", TaskType.NOTEBOOK, notebook_path="/nb/load", depends_on=["transform"]))
        return wf

    def test_topological_order_linear(self):
        wf = self._simple_workflow()
        order = wf.topological_order()
        assert order.index("ingest") < order.index("transform")
        assert order.index("transform") < order.index("load")

    def test_duplicate_task_key_raises(self):
        wf = WorkflowDefinition(name="wf")
        wf.add_task(WorkflowTask("t1", TaskType.NOTEBOOK, notebook_path="/n"))
        with pytest.raises(ValueError, match="Duplicate task_key"):
            wf.add_task(WorkflowTask("t1", TaskType.NOTEBOOK, notebook_path="/n2"))

    def test_unknown_dependency_raises(self):
        wf = WorkflowDefinition(name="wf")
        with pytest.raises(ValueError, match="unknown task"):
            wf.add_task(WorkflowTask("t2", TaskType.NOTEBOOK, notebook_path="/n", depends_on=["t1"]))

    def test_get_root_tasks(self):
        wf = self._simple_workflow()
        roots = wf.get_root_tasks()
        assert len(roots) == 1
        assert roots[0].task_key == "ingest"

    def test_get_leaf_tasks(self):
        wf = self._simple_workflow()
        leaves = wf.get_leaf_tasks()
        assert len(leaves) == 1
        assert leaves[0].task_key == "load"

    def test_cycle_detection(self):
        wf = WorkflowDefinition(name="wf")
        wf.add_task(WorkflowTask("a", TaskType.NOTEBOOK, notebook_path="/a"))
        wf.add_task(WorkflowTask("b", TaskType.NOTEBOOK, notebook_path="/b", depends_on=["a"]))
        # Manually inject a cycle (bypass add_task validation)
        wf.tasks[0].depends_on = ["b"]
        with pytest.raises(ValueError, match="cycle"):
            wf.topological_order()

    def test_validate_no_tasks(self):
        wf = WorkflowDefinition(name="empty")
        issues = wf.validate()
        assert any("no tasks" in i for i in issues)

    def test_validate_valid_workflow(self):
        wf = self._simple_workflow()
        issues = wf.validate()
        assert issues == []

    def test_notebook_task_missing_path_raises(self):
        with pytest.raises(ValueError, match="notebook_path required"):
            WorkflowTask("t", TaskType.NOTEBOOK)

    def test_python_task_missing_file_raises(self):
        with pytest.raises(ValueError, match="python_file required"):
            WorkflowTask("t", TaskType.PYTHON_SCRIPT)

    def test_timeout_too_small_raises(self):
        with pytest.raises(ValueError, match="timeout_seconds must be >= 60"):
            WorkflowTask("t", TaskType.NOTEBOOK, notebook_path="/n", timeout_seconds=10)

    def test_task_max_attempts_with_retry(self):
        rp = RetryPolicy(max_retries=3)
        task = WorkflowTask("t", TaskType.NOTEBOOK, notebook_path="/n", retry_policy=rp)
        assert task.get_max_attempts() == 4

    def test_task_max_attempts_no_retry(self):
        task = WorkflowTask("t", TaskType.NOTEBOOK, notebook_path="/n")
        assert task.get_max_attempts() == 1


class TestWorkflowRunSimulator:

    def _three_stage_wf(self):
        wf = WorkflowDefinition(name="three_stage")
        wf.add_task(WorkflowTask("ingest", TaskType.NOTEBOOK, notebook_path="/nb/ingest"))
        wf.add_task(WorkflowTask("transform", TaskType.NOTEBOOK, notebook_path="/nb/transform", depends_on=["ingest"]))
        wf.add_task(WorkflowTask("load", TaskType.NOTEBOOK, notebook_path="/nb/load", depends_on=["transform"]))
        return wf

    def test_all_tasks_succeed(self):
        sim = WorkflowRunSimulator(self._three_stage_wf())
        results = sim.run_workflow()
        assert all(r == RunResult.SUCCESS for r in results.values())

    def test_first_task_failure_skips_dependents(self):
        wf = self._three_stage_wf()
        sim = WorkflowRunSimulator(wf)
        sim.inject_failure("ingest", RunResult.FAILED)
        results = sim.run_workflow()
        assert results["ingest"] == RunResult.FAILED
        assert results["transform"] == RunResult.SKIPPED
        assert results["load"] == RunResult.SKIPPED

    def test_middle_task_failure_skips_leaf(self):
        wf = self._three_stage_wf()
        sim = WorkflowRunSimulator(wf)
        sim.inject_failure("transform", RunResult.FAILED)
        results = sim.run_workflow()
        assert results["ingest"] == RunResult.SUCCESS
        assert results["transform"] == RunResult.FAILED
        assert results["load"] == RunResult.SKIPPED

    def test_overall_result_failure(self):
        wf = self._three_stage_wf()
        sim = WorkflowRunSimulator(wf)
        sim.inject_failure("ingest", RunResult.FAILED)
        results = sim.run_workflow()
        assert sim.overall_result(results) == RunResult.FAILED

    def test_overall_result_success(self):
        sim = WorkflowRunSimulator(self._three_stage_wf())
        results = sim.run_workflow()
        assert sim.overall_result(results) == RunResult.SUCCESS

    def test_parallel_tasks_all_succeed(self):
        wf = WorkflowDefinition(name="parallel")
        wf.add_task(WorkflowTask("t1", TaskType.NOTEBOOK, notebook_path="/n1"))
        wf.add_task(WorkflowTask("t2", TaskType.NOTEBOOK, notebook_path="/n2"))
        wf.add_task(WorkflowTask("join", TaskType.NOTEBOOK, notebook_path="/n3", depends_on=["t1", "t2"]))
        sim = WorkflowRunSimulator(wf)
        results = sim.run_workflow()
        assert results["join"] == RunResult.SUCCESS

    def test_parallel_branch_failure_skips_join(self):
        wf = WorkflowDefinition(name="parallel_fail")
        wf.add_task(WorkflowTask("t1", TaskType.NOTEBOOK, notebook_path="/n1"))
        wf.add_task(WorkflowTask("t2", TaskType.NOTEBOOK, notebook_path="/n2"))
        wf.add_task(WorkflowTask("join", TaskType.NOTEBOOK, notebook_path="/n3", depends_on=["t1", "t2"]))
        sim = WorkflowRunSimulator(wf)
        sim.inject_failure("t1", RunResult.FAILED)
        results = sim.run_workflow()
        assert results["join"] == RunResult.SKIPPED


class TestClusterConfig:

    def test_valid_autoscale(self):
        cfg = ClusterConfig(ClusterType.JOB_CLUSTER, "Standard_DS3_v2", autoscale_min=2, autoscale_max=8)
        d = cfg.to_dict()
        assert d["autoscale"]["min_workers"] == 2
        assert d["autoscale"]["max_workers"] == 8

    def test_autoscale_min_ge_max_raises(self):
        with pytest.raises(ValueError, match="autoscale_min must be < autoscale_max"):
            ClusterConfig(ClusterType.JOB_CLUSTER, "node", autoscale_min=8, autoscale_max=2)

    def test_zero_workers_raises(self):
        with pytest.raises(ValueError, match="at least 1 worker"):
            ClusterConfig(ClusterType.JOB_CLUSTER, "node", num_workers=0)

    def test_spark_conf_included(self):
        cfg = ClusterConfig(
            ClusterType.JOB_CLUSTER, "node",
            spark_conf={"spark.sql.shuffle.partitions": "200"}
        )
        d = cfg.to_dict()
        assert d["spark_conf"]["spark.sql.shuffle.partitions"] == "200"
