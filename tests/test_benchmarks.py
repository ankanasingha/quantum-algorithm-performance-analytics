"""Tests for the Phase 3 benchmarking framework."""

import json
from pathlib import Path

from qiskit.quantum_info import SparsePauliOp

from quantum_algorithm_benchmarking.benchmarks import BenchmarkCase, BenchmarkRunner
from quantum_algorithm_benchmarking.utils import BackendRequest


def test_run_case_aggregates_repetitions_for_grover():
    runner = BenchmarkRunner()
    case = BenchmarkCase(
        label="grover-ideal",
        algorithm_name="grover",
        algorithm_kwargs={"num_qubits": 2, "marked_states": ["11"]},
        shots=256,
        repetitions=2,
    )

    result = runner.run_case(case)

    assert result["label"] == "grover-ideal"
    assert len(result["runs"]) == 2
    assert result["aggregate_metrics"]["shots"]["mean"] == 256.0
    assert result["classical_baseline"]["method"] == "classical_search"
    assert result["runs"][0]["result"]["success_probability"] > 0.95


def test_compute_classical_baselines_for_variational_algorithms():
    runner = BenchmarkRunner()

    vqe_case = BenchmarkCase(
        label="vqe-baseline",
        algorithm_name="vqe",
        algorithm_kwargs={
            "num_qubits": 1,
            "operator": SparsePauliOp.from_list([("Z", 1.0)]),
        },
    )
    qaoa_case = BenchmarkCase(
        label="qaoa-baseline",
        algorithm_name="qaoa",
        algorithm_kwargs={
            "num_qubits": 2,
            "cost_hamiltonian": SparsePauliOp.from_list([("II", 0.5), ("ZZ", -0.5)]),
        },
        run_kwargs={"objective_sense": "maximize"},
    )

    vqe_baseline = runner.compute_classical_baseline(vqe_case)
    qaoa_baseline = runner.compute_classical_baseline(qaoa_case)

    assert vqe_baseline["method"] == "exact_diagonalization"
    assert vqe_baseline["optimal_energy"] == -1.0
    assert qaoa_baseline["method"] == "exact_enumeration"
    assert qaoa_baseline["optimal_energy"] == 1.0
    assert qaoa_baseline["optimal_bitstring"] in {"01", "10"}


def test_run_benchmark_builds_default_matrix_and_saves_results():
    runner = BenchmarkRunner()
    output_path = Path("results/test-benchmark-results.json")

    try:
        results = runner.run_benchmark(
            algorithms=["grover", "qaoa"],
            noise_profiles=["ideal", "depolarizing"],
            problem_size=2,
            shots=128,
            repetitions=1,
            algorithm_overrides={
                "qaoa": {"run_kwargs": {"optimizer_options": {"maxiter": 12}}},
            },
            output_path=output_path,
        )

        saved = json.loads(output_path.read_text(encoding="utf-8"))

        assert results["num_cases"] == 4
        assert results["summary"]["algorithms"] == {"grover": 2, "qaoa": 2}
        assert results["summary"]["noise_profiles"] == {"ideal": 2, "depolarizing": 2}
        assert output_path.exists()
        assert saved["num_cases"] == 4
        assert saved["cases"][0]["algorithm"] in {"grover", "qaoa"}
    finally:
        if output_path.exists():
            output_path.unlink()


def test_save_results_redacts_backend_service_token():
    runner = BenchmarkRunner(results_dir="results")
    result = {
        "backend_request": BackendRequest(
            platform="ibm_quantum",
            backend_name="ibm_kingston",
            service_channel="ibm_cloud",
            service_instance="instance-crn",
            service_token="secret-token",
        )
    }
    output_path = Path("results/test-redacted-results.json")

    try:
        runner.save_results(result, output_path)
        saved = json.loads(output_path.read_text(encoding="utf-8"))
        assert saved["backend_request"]["service_token"] == "***REDACTED***"
    finally:
        if output_path.exists():
            output_path.unlink()
