"""Tests for the portfolio-oriented notebook helper layer."""

from pathlib import Path

from quantum_algorithm_benchmarking.benchmarks import BenchmarkRunner
from quantum_algorithm_benchmarking.visualization import PortfolioReport


def test_portfolio_report_builds_summary_and_exports_bundle():
    runner = BenchmarkRunner()
    results = runner.run_benchmark(
        algorithms=["grover", "qaoa"],
        noise_profiles=["ideal", "depolarizing"],
        problem_size=2,
        shots=128,
        repetitions=1,
        algorithm_overrides={"qaoa": {"run_kwargs": {"optimizer_options": {"maxiter": 12}}}},
    )
    report = PortfolioReport()
    output_dir = Path("notebooks/figures/test-portfolio")

    try:
        summary = report.summary_view(results)
        manifest = report.export_bundle(results, output_dir=output_dir, include_animation=False)

        assert not summary.empty
        assert {"algorithm", "noise_profile", "execution_time_mean"}.issubset(summary.columns)
        assert not manifest.empty
        assert (output_dir / "runtime_comparison.html").exists()
        assert (output_dir / "complexity_tradeoff.html").exists()
    finally:
        if output_dir.exists():
            for path in output_dir.glob("*"):
                path.unlink()
            output_dir.rmdir()
