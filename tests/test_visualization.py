"""Tests for the notebook-facing visualization layer."""

from pathlib import Path

from quantum_algorithm_benchmarking.benchmarks import BenchmarkRunner
from quantum_algorithm_benchmarking.visualization import Dashboard


def test_dashboard_flattens_results_into_tables():
    runner = BenchmarkRunner()
    results = runner.run_benchmark(
        algorithms=["grover", "qaoa"],
        noise_profiles=["ideal", "depolarizing"],
        problem_size=2,
        shots=128,
        repetitions=1,
        algorithm_overrides={"qaoa": {"run_kwargs": {"optimizer_options": {"maxiter": 12}}}},
    )

    dashboard = Dashboard()
    frame = dashboard.results_to_frame(results)
    summary = dashboard.summary_table(results)

    assert not frame.empty
    assert set(["algorithm", "noise_profile", "execution_time_mean"]).issubset(frame.columns)
    assert not summary.empty


def test_dashboard_generates_report_artifacts():
    runner = BenchmarkRunner()
    results = runner.run_benchmark(
        algorithms=["grover"],
        noise_profiles=["ideal", "depolarizing"],
        problem_size=2,
        shots=128,
        repetitions=1,
    )

    output_dir = Path("notebooks/figures/test-dashboard")
    dashboard = Dashboard()

    try:
        artifacts = dashboard.generate(results, output_dir=output_dir)

        assert artifacts["summary_table_path"].exists()
        assert artifacts["interactive_tradeoff_path"].exists()
        assert (output_dir / "execution_time_comparison.png").exists()
        assert (output_dir / "circuit_depth_heatmap.png").exists()
    finally:
        for path in output_dir.glob("*"):
            path.unlink()
        if output_dir.exists():
            output_dir.rmdir()
