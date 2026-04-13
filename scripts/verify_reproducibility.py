"""Verify that the deterministic simulator study reproduces the committed baseline."""

from __future__ import annotations

import importlib.metadata as metadata
import json
import math
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from quantum_algorithm_benchmarking.benchmarks import BenchmarkRunner
from quantum_algorithm_benchmarking.visualization import PortfolioReport


BASELINE_PATH = PROJECT_ROOT / "results" / "study_results.json"
CORE_PACKAGES = [
    "qiskit",
    "qiskit-aer",
    "qiskit-ibm-runtime",
    "numpy",
    "scipy",
    "pandas",
    "matplotlib",
    "plotly",
    "nbconvert",
    "pytest",
]
FLOAT_TOLERANCE = 1e-9


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_number(value: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return value
        return float(value)
    return value


def _assert_equal(actual: Any, expected: Any, context: str) -> None:
    actual = _normalize_number(actual)
    expected = _normalize_number(expected)
    if isinstance(actual, float) and isinstance(expected, float):
        if math.isnan(actual) and math.isnan(expected):
            return
        if math.isclose(actual, expected, rel_tol=0.0, abs_tol=FLOAT_TOLERANCE):
            return
    elif actual == expected:
        return
    raise AssertionError(f"{context}: expected {expected!r}, received {actual!r}")


def _compare_counts(actual: dict[str, int] | None, expected: dict[str, int] | None, context: str) -> None:
    _assert_equal(actual or {}, expected or {}, context)


def _compare_probabilities(
    actual: dict[str, float] | None,
    expected: dict[str, float] | None,
    context: str,
) -> None:
    actual = actual or {}
    expected = expected or {}
    _assert_equal(set(actual), set(expected), f"{context}.keys")
    for bitstring in sorted(expected):
        _assert_equal(actual[bitstring], expected[bitstring], f"{context}[{bitstring}]")


def _compare_run(actual: dict[str, Any], expected: dict[str, Any], context: str) -> None:
    actual_result = actual["result"]
    expected_result = expected["result"]
    _assert_equal(
        actual_result.get("most_likely_bitstring"),
        expected_result.get("most_likely_bitstring"),
        f"{context}.most_likely_bitstring",
    )
    _assert_equal(
        actual_result.get("optimizer_success"),
        expected_result.get("optimizer_success"),
        f"{context}.optimizer_success",
    )
    if "optimal_energy" in expected_result:
        _assert_equal(
            actual_result.get("optimal_energy"),
            expected_result.get("optimal_energy"),
            f"{context}.optimal_energy",
        )
    if "success_probability" in expected_result:
        _assert_equal(
            actual_result.get("success_probability"),
            expected_result.get("success_probability"),
            f"{context}.success_probability",
        )
    _compare_counts(
        actual_result.get("counts"),
        expected_result.get("counts"),
        f"{context}.counts",
    )
    _compare_probabilities(
        actual_result.get("probabilities"),
        expected_result.get("probabilities"),
        f"{context}.probabilities",
    )


def _compare_metrics(actual: dict[str, Any], expected: dict[str, Any], context: str) -> None:
    stable_keys = {
        "shots",
        "backend",
        "noise_model",
        "circuit_depth",
        "circuit_size",
        "optimizer_method",
        "optimizer_success",
        "optimizer_message",
        "optimizer_iterations",
        "optimizer_evaluations",
        "optimal_energy",
        "ansatz_reps",
        "entanglement",
        "reps",
        "objective_sense",
        "optimization_mode",
        "estimator_precision",
        "hardware_optimization_level",
        "success_probability",
    }
    for key in sorted(stable_keys & set(expected)):
        _assert_equal(actual.get(key), expected.get(key), f"{context}.{key}")


def _compare_case(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    label = expected["label"]
    for key in ("label", "algorithm", "shots", "repetitions", "noise_profile", "backend_request"):
        _assert_equal(actual.get(key), expected.get(key), f"{label}.{key}")

    _assert_equal(
        actual.get("backend_details", {}).get("name"),
        expected.get("backend_details", {}).get("name"),
        f"{label}.backend_details.name",
    )
    _assert_equal(
        actual.get("backend_details", {}).get("family"),
        expected.get("backend_details", {}).get("family"),
        f"{label}.backend_details.family",
    )
    _assert_equal(
        actual.get("classical_baseline"),
        expected.get("classical_baseline"),
        f"{label}.classical_baseline",
    )
    _assert_equal(len(actual.get("runs", [])), len(expected.get("runs", [])), f"{label}.num_runs")

    for index, (actual_run, expected_run) in enumerate(zip(actual["runs"], expected["runs"], strict=True), start=1):
        _compare_run(actual_run, expected_run, f"{label}.run{index}.result")
        _compare_metrics(actual_run["metrics"], expected_run["metrics"], f"{label}.run{index}.metrics")

    aggregate_keys = {
        "shots",
        "backend",
        "noise_model",
        "circuit_depth",
        "circuit_size",
        "optimizer_success",
        "optimizer_iterations",
        "optimizer_evaluations",
        "optimal_energy",
        "ansatz_reps",
        "entanglement",
        "reps",
        "objective_sense",
        "optimization_mode",
        "estimator_precision",
        "hardware_optimization_level",
        "success_probability",
    }
    for key in sorted(aggregate_keys & set(expected.get("aggregate_metrics", {}))):
        _assert_equal(
            actual["aggregate_metrics"].get(key),
            expected["aggregate_metrics"].get(key),
            f"{label}.aggregate_metrics.{key}",
        )


def _print_versions() -> None:
    print("Core package versions:")
    for package in CORE_PACKAGES:
        try:
            version = metadata.version(package)
        except metadata.PackageNotFoundError:
            version = "not installed"
        print(f"  {package}=={version}")


def main() -> int:
    if not BASELINE_PATH.exists():
        raise FileNotFoundError(f"Missing baseline results file: {BASELINE_PATH}")

    _print_versions()

    baseline = _load_json(BASELINE_PATH)
    config = PortfolioReport.recommended_benchmark_config()
    runner = BenchmarkRunner(results_dir=PROJECT_ROOT / "results")
    reproduced = runner.run_benchmark(**config)

    _assert_equal(reproduced["num_cases"], baseline["num_cases"], "num_cases")

    baseline_cases = {case["label"]: case for case in baseline["cases"]}
    reproduced_cases = {case["label"]: case for case in reproduced["cases"]}
    _assert_equal(set(reproduced_cases), set(baseline_cases), "case_labels")

    for label in sorted(baseline_cases):
        _compare_case(reproduced_cases[label], baseline_cases[label])

    print("Reproducibility check passed.")
    print(f"Verified deterministic simulator study against {BASELINE_PATH.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

