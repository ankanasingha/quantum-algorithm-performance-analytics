"""Visualization and reporting helpers for QAPA benchmark results."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px


class Dashboard:
    """Create tables, figures, and interactive views from benchmark results."""

    def __init__(self, style: str = "seaborn-v0_8-whitegrid"):
        self.style = style

    def results_to_frame(self, results: Dict[str, Any]) -> pd.DataFrame:
        """Flatten benchmark results into a case-level DataFrame."""
        rows = []
        for case in results.get("cases", []):
            aggregate_metrics = case.get("aggregate_metrics", {})
            row = {
                "label": case["label"],
                "algorithm": case["algorithm"],
                "noise_profile": case.get("noise_profile") or "ideal",
                "backend": case.get("backend_details", {}).get("name"),
                "backend_family": case.get("backend_details", {}).get("family"),
                "shots": case["shots"],
                "repetitions": case["repetitions"],
            }
            row.update(self._extract_metric_means(aggregate_metrics))
            row.update(self._extract_result_means(case.get("runs", [])))
            row.update(self._extract_baseline(case.get("classical_baseline", {})))
            rows.append(row)

        frame = pd.DataFrame(rows)
        if frame.empty:
            return frame
        return frame.sort_values(["algorithm", "noise_profile"]).reset_index(drop=True)

    def summary_table(self, results: Dict[str, Any]) -> pd.DataFrame:
        """Return a notebook-friendly summary table."""
        frame = self.results_to_frame(results)
        if frame.empty:
            return frame

        desired_columns = [
            "algorithm",
            "noise_profile",
            "backend",
            "execution_time_mean",
            "circuit_depth_mean",
            "circuit_size_mean",
            "optimal_energy_mean",
            "success_probability_mean",
        ]
        summary = frame.reindex(columns=desired_columns).copy()
        return summary.fillna("-")

    def plot_metric_comparison(
        self,
        results: Dict[str, Any],
        metric: str,
        title: Optional[str] = None,
        output_path: Optional[str | Path] = None,
    ):
        """Create a grouped bar chart for a benchmark metric."""
        frame = self.results_to_frame(results)
        if frame.empty or metric not in frame.columns:
            raise ValueError(f"Metric '{metric}' is not available in the results.")

        pivot = frame.pivot(index="algorithm", columns="noise_profile", values=metric)
        with plt.style.context(self.style):
            fig, ax = plt.subplots(figsize=(11.5, 6.2))
            pivot.plot(kind="bar", ax=ax, width=0.8)
            ax.set_title(title or metric.replace("_", " ").title(), fontsize=18, pad=10)
            ax.set_xlabel("Algorithm", fontsize=15)
            ax.set_ylabel(metric.replace("_", " ").title(), fontsize=15)
            ax.tick_params(axis="both", labelsize=13)
            ax.legend(title="Noise Profile", frameon=False, fontsize=12, title_fontsize=13)
            fig.tight_layout()

        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=200, bbox_inches="tight")
        return fig

    def plot_noise_heatmap(
        self,
        results: Dict[str, Any],
        metric: str,
        title: Optional[str] = None,
        output_path: Optional[str | Path] = None,
    ):
        """Create a heatmap showing a metric across algorithms and noise profiles."""
        frame = self.results_to_frame(results)
        if frame.empty or metric not in frame.columns:
            raise ValueError(f"Metric '{metric}' is not available in the results.")

        heatmap = frame.pivot(index="algorithm", columns="noise_profile", values=metric)
        with plt.style.context(self.style):
            fig, ax = plt.subplots(figsize=(10.5, 5.8))
            image = ax.imshow(heatmap.values, cmap="viridis", aspect="auto")
            ax.set_xticks(range(len(heatmap.columns)))
            ax.set_xticklabels(list(heatmap.columns), rotation=25, ha="right", fontsize=13)
            ax.set_yticks(range(len(heatmap.index)))
            ax.set_yticklabels(list(heatmap.index), fontsize=13)
            ax.set_title(title or metric.replace("_", " ").title(), fontsize=18, pad=10)
            for row_index, row_name in enumerate(heatmap.index):
                for column_index, column_name in enumerate(heatmap.columns):
                    value = heatmap.loc[row_name, column_name]
                    if pd.notna(value):
                        ax.text(
                            column_index,
                            row_index,
                            f"{value:.3f}",
                            ha="center",
                            va="center",
                            color="white",
                            fontsize=11,
                        )
            colorbar = fig.colorbar(image, ax=ax, shrink=0.85, label=metric.replace("_", " ").title())
            colorbar.ax.tick_params(labelsize=12)
            colorbar.set_label(metric.replace("_", " ").title(), fontsize=13)
            fig.tight_layout()

        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=200, bbox_inches="tight")
        return fig

    def plot_counts_distribution(
        self,
        case_result: Dict[str, Any],
        output_path: Optional[str | Path] = None,
    ):
        """Plot the most recent measurement distribution for a case."""
        if not case_result.get("runs"):
            raise ValueError("case_result must include at least one run.")

        counts = case_result["runs"][0]["result"].get("counts")
        if not counts:
            raise ValueError("case_result does not include measurement counts.")

        labels = list(counts.keys())
        values = list(counts.values())
        with plt.style.context(self.style):
            fig, ax = plt.subplots(figsize=(10, 5.2))
            ax.bar(labels, values, color="#1f77b4")
            ax.set_title(f"Measurement Distribution: {case_result['label']}", fontsize=17, pad=10)
            ax.set_xlabel("Bitstring", fontsize=14)
            ax.set_ylabel("Counts", fontsize=14)
            ax.tick_params(axis="both", labelsize=12)
            fig.tight_layout()

        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=200, bbox_inches="tight")
        return fig

    def interactive_tradeoff(self, results: Dict[str, Any]):
        """Create an interactive tradeoff plot for notebook exploration."""
        frame = self.results_to_frame(results)
        if frame.empty:
            raise ValueError("No benchmark cases were provided.")

        return px.scatter(
            frame,
            x="circuit_depth_mean",
            y="execution_time_mean",
            color="algorithm",
            symbol="noise_profile",
            hover_name="label",
            size="shots",
            title="Circuit Complexity vs Execution Time",
        )

    def generate(
        self,
        results: Dict[str, Any],
        output_dir: str | Path = "notebooks/figures",
    ) -> Dict[str, Any]:
        """Generate the core project artifacts for reports and notebooks."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        summary = self.summary_table(results)
        summary_path = output_dir / "benchmark_summary.csv"
        summary.to_csv(summary_path, index=False)

        runtime_figure = self.plot_metric_comparison(
            results,
            metric="execution_time_mean",
            title="Execution Time Across Algorithms and Noise Profiles",
            output_path=output_dir / "execution_time_comparison.png",
        )
        depth_figure = self.plot_noise_heatmap(
            results,
            metric="circuit_depth_mean",
            title="Circuit Depth Heatmap",
            output_path=output_dir / "circuit_depth_heatmap.png",
        )

        counts_figure_path = None
        grover_case = next(
            (case for case in results.get("cases", []) if case.get("algorithm") == "grover"),
            None,
        )
        if grover_case is not None and grover_case.get("runs", [{}])[0].get("result", {}).get("counts"):
            counts_figure_path = output_dir / "grover_counts_distribution.png"
            self.plot_counts_distribution(grover_case, output_path=counts_figure_path)

        interactive = self.interactive_tradeoff(results)
        interactive_path = output_dir / "benchmark_tradeoff.html"
        interactive.write_html(interactive_path)

        return {
            "summary_table": summary,
            "summary_table_path": summary_path,
            "execution_time_figure": runtime_figure,
            "circuit_depth_figure": depth_figure,
            "grover_counts_figure_path": counts_figure_path,
            "interactive_tradeoff": interactive,
            "interactive_tradeoff_path": interactive_path,
        }

    @staticmethod
    def _extract_metric_means(aggregate_metrics: Dict[str, Any]) -> Dict[str, Any]:
        extracted = {}
        for key, value in aggregate_metrics.items():
            if isinstance(value, dict) and "mean" in value:
                extracted[f"{key}_mean"] = value["mean"]
                extracted[f"{key}_std"] = value.get("std")
        return extracted

    @staticmethod
    def _extract_result_means(runs: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
        numeric_lists: Dict[str, list[float]] = {}
        for run in runs:
            for key, value in run.get("result", {}).items():
                if isinstance(value, (int, float)):
                    numeric_lists.setdefault(key, []).append(float(value))

        extracted = {}
        for key, values in numeric_lists.items():
            extracted[f"{key}_mean"] = sum(values) / len(values)
        return extracted

    @staticmethod
    def _extract_baseline(classical_baseline: Dict[str, Any]) -> Dict[str, Any]:
        extracted = {}
        for key, value in classical_baseline.items():
            if isinstance(value, (int, float)):
                extracted[f"classical_{key}"] = value
            elif isinstance(value, str):
                extracted[f"classical_{key}"] = value
        return extracted
