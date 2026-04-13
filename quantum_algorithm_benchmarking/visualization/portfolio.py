"""Notebook-focused helpers for presenting benchmark results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from IPython.display import HTML

from quantum_algorithm_benchmarking.algorithms import Grover
from quantum_algorithm_benchmarking.benchmarks import BenchmarkRunner
from quantum_algorithm_benchmarking.noise_models import NoiseProfile

from .dashboard import Dashboard


PORTFOLIO_COLORS = [
    "#0b7285",
    "#ff7f11",
    "#6c5ce7",
    "#2f9e44",
    "#d9480f",
    "#495057",
]


class PortfolioReport:
    """Create study assets from benchmark results."""

    def __init__(self, dashboard: Dashboard | None = None):
        self.dashboard = dashboard or Dashboard()
        self._configure_plotly()

    @staticmethod
    def recommended_benchmark_config() -> Dict[str, Any]:
        """Return a compact but expressive benchmark matrix for the study."""
        return {
            "algorithms": ["vqe", "qaoa", "grover"],
            "noise_profiles": ["ideal", "depolarizing", "amplitude_damping", "phase_damping"],
            "problem_size": 2,
            "shots": 512,
            "repetitions": 2,
            "algorithm_overrides": {
                "vqe": {"run_kwargs": {"optimizer_options": {"maxiter": 40}}},
                "qaoa": {"run_kwargs": {"optimizer_options": {"maxiter": 24}}},
            },
            "backend_request": "aer_simulator",
        }

    @staticmethod
    def banner_html(title: str, subtitle: str, accent: str = "#0b7285") -> HTML:
        """Return a consistent banner block for study sections."""
        return HTML(
            f"""
            <div style='margin:8px 0 14px 0;padding:18px 22px;border-left:8px solid {accent};background:#f3fbfd;border-radius:16px;font-family:Segoe UI,Helvetica,Arial,sans-serif;'>
              <div style='font-size:24px;font-weight:800;color:#0f2233;'>{title}</div>
              <div style='margin-top:6px;font-size:14px;line-height:1.6;color:#395166;'>{subtitle}</div>
            </div>
            """
        )

    @staticmethod
    def metric_cards_html(cards: Iterable[tuple[str, str, str]]) -> HTML:
        """Return a styled KPI card strip for study display."""
        card_html = "".join(
            f"""
            <div style='padding:16px 18px;border-radius:18px;background:linear-gradient(180deg,#ffffff 0%,#f5f9fc 100%);border:1px solid rgba(12,31,51,0.08);box-shadow:0 10px 20px rgba(12,31,51,0.05);'>
              <div style='font-size:11px;text-transform:uppercase;letter-spacing:0.12em;color:#6c7f90;font-weight:700;'>{label}</div>
              <div style='font-size:24px;font-weight:800;color:#102a43;margin-top:8px;'>{value}</div>
              <div style='font-size:13px;line-height:1.5;color:#52667a;margin-top:6px;'>{caption}</div>
            </div>
            """
            for label, value, caption in cards
        )
        return HTML(
            f"""
            <div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin:10px 0 18px 0;font-family:Segoe UI,Helvetica,Arial,sans-serif;'>
              {card_html}
            </div>
            """
        )

    def analysis_frame(self, results: Dict[str, Any]) -> pd.DataFrame:
        """Return an analysis-ready frame with comparison metrics."""
        frame = self.dashboard.results_to_frame(results).copy()
        energy_mask = frame["algorithm"].isin(["vqe", "qaoa"])
        frame["energy_gap_to_classical"] = np.where(
            energy_mask,
            (frame["optimal_energy_mean"] - frame["classical_optimal_energy"]).abs(),
            np.nan,
        )
        ideal_runtime = (
            frame[frame["noise_profile"] == "ideal"][["algorithm", "execution_time_mean"]]
            .rename(columns={"execution_time_mean": "ideal_execution_time"})
        )
        frame = frame.merge(ideal_runtime, on="algorithm", how="left")
        frame["runtime_penalty_vs_ideal"] = frame["execution_time_mean"] / frame["ideal_execution_time"]
        return frame

    @staticmethod
    def load_json(path: str | Path) -> Dict[str, Any]:
        """Read a JSON file into a Python dictionary."""
        return json.loads(Path(path).read_text(encoding="utf-8"))

    @staticmethod
    def experiment_design_frame() -> pd.DataFrame:
        """Return a table that explains the benchmark design."""
        return pd.DataFrame(
            [
                {
                    "dimension": "Algorithms",
                    "selection": "VQE, QAOA, Grover",
                    "reason": "Covers variational optimization, combinatorial optimization, and amplitude amplification.",
                },
                {
                    "dimension": "Noise Profiles",
                    "selection": "ideal, depolarizing, amplitude_damping, phase_damping",
                    "reason": "Shows both baseline behavior and robustness under realistic error channels.",
                },
                {
                    "dimension": "Problem Size",
                    "selection": "2 qubits",
                    "reason": "Keeps each case interpretable while still separating algorithm behavior.",
                },
                {
                    "dimension": "Repetitions",
                    "selection": "2 runs per case",
                    "reason": "Makes the aggregate metrics stable enough to compare across settings.",
                },
                {
                    "dimension": "Backend",
                    "selection": "Aer simulator",
                    "reason": "Provides deterministic, reproducible benchmarking prior to later hardware execution.",
                },
                {
                    "dimension": "Hardware Validation",
                    "selection": "IBM Quantum Kingston",
                    "reason": "Tests whether the simulator narrative remains visible on a real superconducting device.",
                },
            ]
        )

    def kpi_cards(self, results: Dict[str, Any]) -> list[tuple[str, str, str]]:
        """Compute notebook KPI cards."""
        frame = self.dashboard.results_to_frame(results)
        return [
            ("Cases", str(len(frame)), "Unique algorithm and noise-profile combinations."),
            ("Algorithms", str(frame["algorithm"].nunique()), "Breadth across distinct quantum algorithm families."),
            ("Noise Profiles", str(frame["noise_profile"].nunique()), "Ideal plus realistic noisy execution settings."),
            (
                "Mean Runtime",
                f"{frame['execution_time_mean'].mean():.3f}s",
                "Average case runtime across the benchmark matrix.",
            ),
        ]

    @staticmethod
    def scoreboard_cards(frame: pd.DataFrame) -> list[tuple[str, str, str]]:
        """Return the cards shown above the main benchmark table."""
        best_runtime_case = frame.loc[frame["execution_time_mean"].idxmin()]
        most_robust_grover = (
            frame[frame["algorithm"] == "grover"]
            .sort_values("success_probability_mean", ascending=False)
            .iloc[0]
        )
        tightest_energy_gap = frame[frame["algorithm"].isin(["vqe", "qaoa"])].sort_values(
            "energy_gap_to_classical"
        ).iloc[0]
        return [
            ("Cases", str(len(frame)), "Each case is an algorithm and noise-profile experiment with repeated execution."),
            ("Fastest Case", str(best_runtime_case["label"]), f"{best_runtime_case['execution_time_mean']:.4f}s mean runtime"),
            ("Best Grover Case", str(most_robust_grover["noise_profile"]), f"success probability {most_robust_grover['success_probability_mean']:.3f}"),
            ("Smallest Energy Gap", str(tightest_energy_gap["label"]), f"gap to classical baseline {tightest_energy_gap['energy_gap_to_classical']:.4f}"),
        ]

    def summary_view(self, results: Dict[str, Any]) -> pd.DataFrame:
        """Return the compact study summary table."""
        frame = self.analysis_frame(results)
        columns = [
            "algorithm",
            "noise_profile",
            "backend",
            "execution_time_mean",
            "circuit_depth_mean",
            "circuit_size_mean",
            "optimal_energy_mean",
            "success_probability_mean",
            "energy_gap_to_classical",
            "runtime_penalty_vs_ideal",
        ]
        return frame.reindex(columns=columns)

    def styled_design_table(self) -> pd.io.formats.style.Styler:
        """Return the styled experiment-design table."""
        return (
            self.experiment_design_frame()
            .style.hide(axis="index")
            .set_properties(**{"text-align": "left", "padding": "10px"})
            .set_table_styles(
                [
                    {
                        "selector": "th",
                        "props": [
                            ("background-color", "#0d2740"),
                            ("color", "white"),
                            ("padding", "10px"),
                        ],
                    },
                    {"selector": "td", "props": [("border-bottom", "1px solid #d9e5ef")]},
                ]
            )
        )

    def styled_summary_table(self, results: Dict[str, Any]) -> pd.io.formats.style.Styler:
        """Return the styled case summary."""
        summary = self.summary_view(results)
        return (
            summary.style.format(
                {
                    "execution_time_mean": "{:.4f}",
                    "circuit_depth_mean": "{:.2f}",
                    "circuit_size_mean": "{:.2f}",
                    "optimal_energy_mean": "{:.4f}",
                    "success_probability_mean": "{:.4f}",
                    "energy_gap_to_classical": "{:.4f}",
                    "runtime_penalty_vs_ideal": "{:.2f}",
                },
                na_rep="-",
            )
            .background_gradient(subset=["execution_time_mean"], cmap="Blues")
            .background_gradient(subset=["circuit_depth_mean", "circuit_size_mean"], cmap="GnBu")
            .background_gradient(subset=["optimal_energy_mean", "success_probability_mean"], cmap="YlGn")
            .set_properties(**{"text-align": "left", "padding": "8px"})
        )

    def styled_hardware_table(self, hardware_frame: pd.DataFrame) -> pd.io.formats.style.Styler:
        """Return a styled hardware comparison table."""
        return (
            self.hardware_comparison_view(hardware_frame)
            .style.hide(axis="index")
            .set_properties(**{"text-align": "left", "padding": "8px"})
            .set_table_styles(
                [
                    {
                        "selector": "th",
                        "props": [
                            ("background-color", "#6d1f00"),
                            ("color", "white"),
                            ("padding", "10px"),
                        ],
                    },
                    {"selector": "td", "props": [("border-bottom", "1px solid #f0d5cb")]},
                ]
            )
        )

    def runtime_figure(self, results: Dict[str, Any]):
        """Create the runtime comparison figure."""
        frame = self.dashboard.results_to_frame(results)
        fig = px.bar(
            frame,
            x="algorithm",
            y="execution_time_mean",
            color="noise_profile",
            barmode="group",
            text_auto=".3f",
            title="Execution Time Across Algorithms and Noise Profiles",
        )
        fig.update_layout(yaxis_title="Mean execution time (s)", xaxis_title="Algorithm")
        return self._polish_figure(fig, height=520)

    def depth_figure(self, results: Dict[str, Any]):
        """Create the circuit-depth heatmap."""
        frame = self.dashboard.results_to_frame(results)
        grid = frame.pivot(index="algorithm", columns="noise_profile", values="circuit_depth_mean")
        fig = px.imshow(
            grid,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="Tealgrn",
            title="Circuit Depth by Algorithm and Noise Profile",
        )
        fig.update_layout(coloraxis_colorbar_title="Depth")
        return self._polish_figure(fig, height=440, right_margin=110, legend_horizontal=False)

    def energy_alignment_figure(self, results: Dict[str, Any]):
        """Create the quantum-vs-classical energy comparison figure."""
        frame = self.dashboard.results_to_frame(results)
        energy_view = frame[frame["algorithm"].isin(["vqe", "qaoa"])].copy()
        energy_long = pd.concat(
            [
                energy_view[["label", "algorithm", "noise_profile", "optimal_energy_mean"]]
                .rename(columns={"optimal_energy_mean": "value"})
                .assign(series="quantum_result"),
                energy_view[["label", "algorithm", "noise_profile", "classical_optimal_energy"]]
                .rename(columns={"classical_optimal_energy": "value"})
                .assign(series="classical_baseline"),
            ]
        )
        fig = px.bar(
            energy_long,
            x="noise_profile",
            y="value",
            color="series",
            facet_col="algorithm",
            barmode="group",
            text_auto=".3f",
            title="Quantum Result vs Classical Baseline",
        )
        fig.update_layout(yaxis_title="Energy / objective value", xaxis_title="Noise profile")
        fig.update_annotations(font=dict(size=13))
        return self._polish_figure(fig, height=520)

    def grover_success_figure(self, results: Dict[str, Any]):
        """Create the Grover success-probability figure."""
        frame = self.dashboard.results_to_frame(results)
        grover_view = frame[frame["algorithm"] == "grover"].copy()
        fig = px.bar(
            grover_view,
            x="noise_profile",
            y="success_probability_mean",
            color="noise_profile",
            text_auto=".3f",
            title="Grover Success Probability Across Noise Profiles",
        )
        fig.update_layout(
            showlegend=False,
            yaxis_title="Mean success probability",
            xaxis_title="Noise profile",
        )
        return self._polish_figure(fig, height=460, legend_horizontal=False)

    def tradeoff_figure(self, results: Dict[str, Any]):
        """Create the complexity vs runtime tradeoff figure."""
        frame = self.dashboard.results_to_frame(results)
        fig = px.scatter(
            frame,
            x="circuit_depth_mean",
            y="execution_time_mean",
            color="algorithm",
            symbol="noise_profile",
            size="shots",
            hover_name="label",
            title="Complexity vs Runtime Tradeoff",
        )
        fig.update_layout(xaxis_title="Mean circuit depth", yaxis_title="Mean execution time (s)")
        return self._polish_figure(fig, height=500)

    def grover_distribution_figure(self, results: Dict[str, Any]):
        """Create the Grover output-distribution comparison."""
        grover_cases = [case for case in results["cases"] if case["algorithm"] == "grover"]
        distribution_rows = []
        for case in grover_cases:
            counts = case["runs"][0]["result"].get("counts", {})
            total = sum(counts.values()) or 1
            for bitstring, count in counts.items():
                distribution_rows.append(
                    {
                        "noise_profile": case["noise_profile"] or "ideal",
                        "bitstring": bitstring,
                        "probability": count / total,
                    }
                )
        distribution = pd.DataFrame(distribution_rows)
        fig = px.bar(
            distribution,
            x="bitstring",
            y="probability",
            color="bitstring",
            facet_col="noise_profile",
            category_orders={"bitstring": sorted(distribution["bitstring"].unique())},
            title="Grover Output Distribution Across Noise Profiles",
        )
        fig.update_layout(showlegend=False)
        fig.update_annotations(font=dict(size=12))
        return self._polish_figure(fig, height=500, legend_horizontal=False)

    def grover_noise_animation(
        self,
        shots: int = 512,
        error_rates: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.4),
    ):
        """Create an animation showing Grover degradation under depolarizing noise."""
        frame = self._noise_animation_frame(error_rates=error_rates, shots=shots)
        fig = px.bar(
            frame,
            x="bitstring",
            y="probability",
            color="bitstring",
            animation_frame="error_rate_label",
            range_y=[0, 1],
            title="Grover Output Drift Under Increasing Depolarizing Noise",
        )
        return self._polish_figure(fig, height=480, legend_horizontal=False)

    def export_bundle(
        self,
        results: Dict[str, Any],
        output_dir: str | Path,
        include_animation: bool = True,
    ) -> pd.DataFrame:
        """Export the figures and summary files used outside the notebook."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        manifest_rows = []
        custom_figures = {
            "Runtime comparison": ("runtime_comparison.html", self.runtime_figure(results)),
            "Circuit depth heatmap": ("circuit_depth_heatmap.html", self.depth_figure(results)),
            "Complexity tradeoff": ("complexity_tradeoff.html", self.tradeoff_figure(results)),
            "Grover distribution": ("grover_distribution.html", self.grover_distribution_figure(results)),
        }

        if include_animation:
            custom_figures["Grover noise animation"] = (
                "grover_noise_animation.html",
                self.grover_noise_animation(),
            )

        for label, (filename, figure) in custom_figures.items():
            path = self.save_plotly_figure(figure, output_dir / filename)
            manifest_rows.append({"name": label, "file": str(path)})

        dashboard_artifacts = self.dashboard.generate(results, output_dir=output_dir)
        manifest_rows.extend(
            [
                {"name": "Summary CSV", "file": str(dashboard_artifacts["summary_table_path"])},
                {
                    "name": "Interactive dashboard tradeoff",
                    "file": str(dashboard_artifacts["interactive_tradeoff_path"]),
                },
            ]
        )
        return pd.DataFrame(manifest_rows)

    def hardware_comparison_frame(self, results_dir: str | Path) -> pd.DataFrame:
        """Load the saved simulator and hardware comparison payloads."""
        results_dir = Path(results_dir)
        hardware_paths = {
            "grover": {
                "simulator": results_dir / "grover_aer_simulator_comparison.json",
                "hardware": results_dir / "grover_ibm_kingston_hardware.json",
            },
            "qaoa": {
                "simulator": results_dir / "qaoa_aer_simulator_comparison.json",
                "hardware": results_dir / "qaoa_ibm_kingston_hardware_comparison.json",
            },
            "vqe": {
                "simulator": results_dir / "vqe_aer_simulator_comparison.json",
                "hardware": results_dir / "vqe_ibm_kingston_hardware_comparison.json",
            },
        }

        rows = []
        for algorithm, path_map in hardware_paths.items():
            simulator_payload = self.load_json(path_map["simulator"])
            hardware_payload = self.load_json(path_map["hardware"])
            simulator_run = simulator_payload["runs"][0]
            hardware_run = hardware_payload["runs"][0]

            if algorithm == "grover":
                simulator_value = float(simulator_run["result"]["success_probability"])
                hardware_value = float(hardware_run["result"]["success_probability"])
                reference_label = "Success probability"
                simulator_gap = 1.0 - simulator_value
                hardware_gap = 1.0 - hardware_value
            else:
                simulator_value = float(simulator_run["result"]["optimal_energy"])
                hardware_value = float(hardware_run["result"]["optimal_energy"])
                classical_optimum = float(simulator_payload["classical_baseline"]["optimal_energy"])
                reference_label = "Optimal energy"
                simulator_gap = abs(simulator_value - classical_optimum)
                hardware_gap = abs(hardware_value - classical_optimum)

            rows.append(
                {
                    "algorithm": algorithm.upper(),
                    "reference_metric": reference_label,
                    "simulator_value": simulator_value,
                    "hardware_value": hardware_value,
                    "simulator_gap_to_reference": simulator_gap,
                    "hardware_gap_to_reference": hardware_gap,
                    "simulator_solution": simulator_run["result"]["most_likely_bitstring"],
                    "hardware_solution": hardware_run["result"]["most_likely_bitstring"],
                    "solution_preserved": simulator_run["result"]["most_likely_bitstring"]
                    == hardware_run["result"]["most_likely_bitstring"],
                    "hardware_runtime_s": float(hardware_run["metrics"]["execution_time"]),
                    "hardware_job_id": hardware_run["metrics"]["job_id"],
                    "hardware_optimization_job_id": hardware_run["metrics"].get("optimization_job_id"),
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def hardware_cards(hardware_frame: pd.DataFrame) -> list[tuple[str, str, str]]:
        """Return the hardware-validation KPI cards."""
        return [
            (
                "Grover on Hardware",
                f"{hardware_frame.loc[hardware_frame['algorithm'] == 'GROVER', 'hardware_value'].iloc[0]:.2%}",
                "Marked-state success remained near-ideal on IBM Kingston.",
            ),
            (
                "QAOA Solution State",
                str(hardware_frame.loc[hardware_frame['algorithm'] == 'QAOA', 'hardware_solution'].iloc[0]),
                "The dominant MaxCut bitstring is the same as the simulator winner, despite energy degradation.",
            ),
            (
                "VQE Hardware Gap",
                f"{hardware_frame.loc[hardware_frame['algorithm'] == 'VQE', 'hardware_gap_to_reference'].iloc[0]:.4f}",
                "The 2-qubit VQE run preserved the dominant state but remained noticeably farther from the exact ground-state energy than the simulator result.",
            ),
            (
                "Total Hardware Wall Time",
                f"{hardware_frame['hardware_runtime_s'].sum() / 60:.2f} min",
                "Hardware runtime remained manageable, with VQE taking the longest among the three algorithms.",
            ),
        ]

    @staticmethod
    def hardware_comparison_view(hardware_frame: pd.DataFrame) -> pd.DataFrame:
        """Return a rounded hardware comparison table."""
        view = hardware_frame[
            [
                "algorithm",
                "reference_metric",
                "simulator_value",
                "hardware_value",
                "simulator_gap_to_reference",
                "hardware_gap_to_reference",
                "simulator_solution",
                "hardware_solution",
                "solution_preserved",
                "hardware_runtime_s",
                "hardware_job_id",
            ]
        ].copy()
        numeric_cols = [
            "simulator_value",
            "hardware_value",
            "simulator_gap_to_reference",
            "hardware_gap_to_reference",
            "hardware_runtime_s",
        ]
        view[numeric_cols] = view[numeric_cols].round(4)
        return view

    def hardware_gap_figure(self, hardware_frame: pd.DataFrame):
        """Create the simulator-vs-hardware gap comparison figure."""
        gap_long = hardware_frame.melt(
            id_vars=["algorithm"],
            value_vars=["simulator_gap_to_reference", "hardware_gap_to_reference"],
            var_name="mode",
            value_name="gap_to_reference",
        )
        gap_long["mode"] = gap_long["mode"].map(
            {
                "simulator_gap_to_reference": "Simulator gap",
                "hardware_gap_to_reference": "Hardware gap",
            }
        )
        fig = px.bar(
            gap_long,
            x="algorithm",
            y="gap_to_reference",
            color="mode",
            barmode="group",
            title="Hardware Validation: Gap to Ideal or Classical Reference",
            labels={"algorithm": "Algorithm", "gap_to_reference": "Gap to reference"},
            color_discrete_map={"Simulator gap": "#0b7285", "Hardware gap": "#d9480f"},
            text_auto=".3f",
        )
        fig.update_yaxes(rangemode="tozero")
        return self._polish_figure(fig, height=430, bottom_margin=48)

    @staticmethod
    def save_plotly_figure(figure, path: str | Path) -> Path:
        """Persist a Plotly figure to HTML."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.write_html(
            path,
            include_plotlyjs="cdn",
            config={"responsive": True, "displaylogo": False},
        )
        return path

    def _noise_animation_frame(
        self,
        error_rates: Sequence[float],
        shots: int,
    ) -> pd.DataFrame:
        """Build the frame used for the Grover noise animation."""
        sweep_rows = []
        for error_rate in error_rates:
            algorithm = Grover(num_qubits=2, marked_states=["11"])
            if error_rate > 0:
                algorithm.set_noise_model(
                    NoiseProfile.depolarizing(
                        single_qubit_error_rate=float(error_rate),
                        two_qubit_error_rate=float(error_rate),
                        single_qubit_gates=["h", "x"],
                        two_qubit_gates=["cx"],
                        name=f"depolarizing_{error_rate:.2f}",
                    )
                )
            run = algorithm.run(shots=shots)
            counts = run["result"]["counts"]
            total = sum(counts.values())
            for bitstring, count in counts.items():
                sweep_rows.append(
                    {
                        "error_rate_label": f"p = {error_rate:.2f}",
                        "bitstring": bitstring,
                        "probability": count / total,
                    }
                )
        return pd.DataFrame(sweep_rows)

    @staticmethod
    def _polish_figure(
        fig,
        *,
        height: int = 480,
        right_margin: int = 70,
        bottom_margin: int = 48,
        legend_horizontal: bool = True,
    ):
        """Apply layout defaults that render cleanly in notebooks, HTML, and PDF."""
        fig.update_layout(
            height=height,
            margin=dict(l=90, r=right_margin, t=90, b=bottom_margin),
            title=dict(x=0.02),
            uniformtext_minsize=14,
            uniformtext_mode="show",
            legend=dict(
                font=dict(size=15),
                title=dict(font=dict(size=15)),
            ),
        )
        fig.update_xaxes(
            automargin=True,
            tickfont=dict(size=15),
            title_font=dict(size=18),
        )
        fig.update_yaxes(
            automargin=True,
            tickfont=dict(size=15),
            title_font=dict(size=18),
        )
        if legend_horizontal and fig.layout.showlegend is not False:
            fig.update_layout(
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="left",
                    x=0.0,
                    bgcolor="rgba(255,255,255,0.84)",
                )
            )
        fig.update_traces(cliponaxis=False, selector=dict(type="bar"))
        fig.update_traces(textfont_size=15, selector=dict(type="bar"))
        return fig

    @staticmethod
    def _configure_plotly() -> None:
        if "quantum_algorithm_benchmarking" in pio.templates:
            return
        pio.templates["quantum_algorithm_benchmarking"] = go.layout.Template(
            layout=go.Layout(
                font=dict(
                    family="Segoe UI, Helvetica, Arial, sans-serif",
                    color="#12263a",
                    size=16,
                ),
                paper_bgcolor="#f8fbff",
                plot_bgcolor="#f8fbff",
                colorway=PORTFOLIO_COLORS,
                title=dict(font=dict(size=30, color="#0b1f33")),
                xaxis=dict(
                    showgrid=True,
                    gridcolor="rgba(12, 31, 51, 0.08)",
                    zeroline=False,
                    automargin=True,
                    tickfont=dict(size=15),
                    title=dict(font=dict(size=18)),
                ),
                yaxis=dict(
                    showgrid=True,
                    gridcolor="rgba(12, 31, 51, 0.08)",
                    zeroline=False,
                    automargin=True,
                    tickfont=dict(size=15),
                    title=dict(font=dict(size=18)),
                ),
                legend=dict(
                    bgcolor="rgba(255,255,255,0.8)",
                    borderwidth=0,
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="left",
                    x=0.0,
                    font=dict(size=15),
                ),
                margin=dict(l=90, r=70, t=90, b=48),
            )
        )
        pio.templates.default = "quantum_algorithm_benchmarking"
