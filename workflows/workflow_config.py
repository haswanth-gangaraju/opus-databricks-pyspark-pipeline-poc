"""
Databricks Workflows configuration simulator.
Models multi-task DAG, retry policies, cluster configs, and task dependencies.
"""
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


class TaskType(str, Enum):
    NOTEBOOK = "notebook"
    PYTHON_SCRIPT = "python_script"
    SQL = "sql"
    DLT = "dlt_pipeline"
    DBT = "dbt_task"


class ClusterType(str, Enum):
    JOB_CLUSTER = "job_cluster"       # ephemeral — cost-optimal
    EXISTING_CLUSTER = "existing_cluster"   # interactive — dev only


class RunResult(str, Enum):
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"
    TIMED_OUT = "TIMED_OUT"


@dataclass
class RetryPolicy:
    max_retries: int = 2
    min_retry_interval_seconds: int = 60
    retry_on_timeout: bool = False

    def __post_init__(self):
        if self.max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if self.min_retry_interval_seconds < 0:
            raise ValueError("min_retry_interval_seconds cannot be negative")


@dataclass
class ClusterConfig:
    cluster_type: ClusterType
    node_type: str
    num_workers: int = 2
    autoscale_min: Optional[int] = None
    autoscale_max: Optional[int] = None
    spark_version: str = "14.3.x-scala2.12"
    spark_conf: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.cluster_type == ClusterType.JOB_CLUSTER and self.num_workers < 1:
            raise ValueError("Job clusters require at least 1 worker")
        if self.autoscale_min is not None and self.autoscale_max is not None:
            if self.autoscale_min >= self.autoscale_max:
                raise ValueError("autoscale_min must be < autoscale_max")

    def to_dict(self) -> dict:
        d: dict = {
            "cluster_type": self.cluster_type.value,
            "node_type_id": self.node_type,
            "spark_version": self.spark_version,
        }
        if self.autoscale_min is not None:
            d["autoscale"] = {
                "min_workers": self.autoscale_min,
                "max_workers": self.autoscale_max,
            }
        else:
            d["num_workers"] = self.num_workers
        if self.spark_conf:
            d["spark_conf"] = self.spark_conf
        return d


@dataclass
class WorkflowTask:
    task_key: str
    task_type: TaskType
    notebook_path: Optional[str] = None
    python_file: Optional[str] = None
    depends_on: list[str] = field(default_factory=list)
    retry_policy: Optional[RetryPolicy] = None
    timeout_seconds: int = 3600
    parameters: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.task_type == TaskType.NOTEBOOK and not self.notebook_path:
            raise ValueError("notebook_path required for NOTEBOOK task type")
        if self.task_type == TaskType.PYTHON_SCRIPT and not self.python_file:
            raise ValueError("python_file required for PYTHON_SCRIPT task type")
        if self.timeout_seconds < 60:
            raise ValueError("timeout_seconds must be >= 60")

    def has_dependency(self, other_key: str) -> bool:
        return other_key in self.depends_on

    def get_max_attempts(self) -> int:
        if self.retry_policy is None:
            return 1
        return self.retry_policy.max_retries + 1


@dataclass
class WorkflowDefinition:
    name: str
    tasks: list[WorkflowTask] = field(default_factory=list)
    default_cluster: Optional[ClusterConfig] = None
    schedule_cron: Optional[str] = None
    max_concurrent_runs: int = 1
    tags: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.max_concurrent_runs < 1:
            raise ValueError("max_concurrent_runs must be >= 1")

    def add_task(self, task: WorkflowTask) -> None:
        keys = {t.task_key for t in self.tasks}
        if task.task_key in keys:
            raise ValueError(f"Duplicate task_key: '{task.task_key}'")
        # Validate all declared dependencies exist
        for dep in task.depends_on:
            if dep not in keys:
                raise ValueError(
                    f"Task '{task.task_key}' depends on unknown task '{dep}'"
                )
        self.tasks.append(task)

    def get_root_tasks(self) -> list[WorkflowTask]:
        """Return tasks with no dependencies (DAG entry points)."""
        return [t for t in self.tasks if not t.depends_on]

    def get_leaf_tasks(self) -> list[WorkflowTask]:
        """Return tasks that no other task depends on."""
        all_deps: set[str] = set()
        for t in self.tasks:
            all_deps.update(t.depends_on)
        return [t for t in self.tasks if t.task_key not in all_deps]

    def topological_order(self) -> list[str]:
        """Return task keys in a valid execution order (Kahn's algorithm)."""
        in_degree: dict[str, int] = {t.task_key: 0 for t in self.tasks}
        adjacency: dict[str, list[str]] = {t.task_key: [] for t in self.tasks}
        for t in self.tasks:
            for dep in t.depends_on:
                in_degree[t.task_key] += 1
                adjacency[dep].append(t.task_key)

        queue = [k for k, v in in_degree.items() if v == 0]
        order: list[str] = []
        while queue:
            node = queue.pop(0)
            order.append(node)
            for neighbour in adjacency[node]:
                in_degree[neighbour] -= 1
                if in_degree[neighbour] == 0:
                    queue.append(neighbour)

        if len(order) != len(self.tasks):
            raise ValueError("Workflow DAG contains a cycle")
        return order

    def validate(self) -> list[str]:
        """Run all structural validations, return list of issues."""
        issues: list[str] = []
        if not self.tasks:
            issues.append("Workflow has no tasks")
        try:
            self.topological_order()
        except ValueError as e:
            issues.append(str(e))
        if self.max_concurrent_runs > 3:
            issues.append("max_concurrent_runs > 3 may cause resource contention")
        return issues


class WorkflowRunSimulator:
    """Simulates Databricks Workflow run outcomes for testing."""

    def __init__(self, workflow: WorkflowDefinition):
        self.workflow = workflow
        self._injected_failures: dict[str, RunResult] = {}

    def inject_failure(self, task_key: str, result: RunResult) -> None:
        self._injected_failures[task_key] = result

    def run_task(self, task: WorkflowTask) -> RunResult:
        if task.task_key in self._injected_failures:
            return self._injected_failures[task.task_key]
        return RunResult.SUCCESS

    def run_workflow(self) -> dict[str, RunResult]:
        """Execute tasks in topological order, skipping dependents on failure."""
        order = self.workflow.topological_order()
        results: dict[str, RunResult] = {}
        failed_tasks: set[str] = set()

        for key in order:
            task = next(t for t in self.workflow.tasks if t.task_key == key)
            if any(dep in failed_tasks for dep in task.depends_on):
                results[key] = RunResult.SKIPPED
                failed_tasks.add(key)  # propagate skip so downstream tasks also skip
            else:
                result = self.run_task(task)
                results[key] = result
                if result != RunResult.SUCCESS:
                    failed_tasks.add(key)

        return results

    def overall_result(self, run_results: dict[str, RunResult]) -> RunResult:
        if any(r == RunResult.FAILED for r in run_results.values()):
            return RunResult.FAILED
        if any(r == RunResult.TIMED_OUT for r in run_results.values()):
            return RunResult.TIMED_OUT
        return RunResult.SUCCESS
