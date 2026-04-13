"""Regenerate README PNG figures with larger text and tight whitespace."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit.quantum_info import SparsePauliOp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from quantum_algorithm_benchmarking.algorithms import Grover, QAOA, VQE
from quantum_algorithm_benchmarking.visualization import Dashboard, PortfolioReport


RESULTS_PATH = PROJECT_ROOT / "results" / "study_results.json"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "notebooks" / "figures"


def _load_results() -> dict:
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def _generate_circuit_panel() -> None:
    vqe = VQE(num_qubits=2, ansatz_reps=1, entanglement="linear")
    vqe_circuit = vqe.build_circuit(parameters=np.zeros(vqe.parameter_count(reps=1)), reps=1, measure=True)

    qaoa = QAOA(
        num_qubits=2,
        cost_hamiltonian=SparsePauliOp.from_list([("II", 0.0), ("ZZ", -1.0)]),
        reps=1,
    )
    qaoa_circuit = qaoa.build_circuit(parameters=[0.3, 0.2], reps=1, measure=True)

    grover = Grover(num_qubits=2, marked_states=["11"])
    grover_circuit = grover.build_circuit(marked_states=["11"], iterations=1, measure=True)

    circuit_texts = [
        ("VQE (2 qubits, reps=1)", str(vqe_circuit.draw(output="text", fold=120))),
        ("QAOA (2 qubits, reps=1)", str(qaoa_circuit.draw(output="text", fold=120))),
        ("Grover (2 qubits, 1 iteration)", str(grover_circuit.draw(output="text", fold=120))),
    ]

    line_counts = [text_payload.count("\n") + 1 for _, text_payload in circuit_texts]
    height_ratios = [max(6, line_count + 2) for line_count in line_counts]
    figure_height = max(5.8, 0.22 * sum(height_ratios) + 0.9)

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(11.4, figure_height),
        gridspec_kw={"height_ratios": height_ratios},
    )
    for ax, (title, text_payload) in zip(axes, circuit_texts):
        ax.axis("off")
        ax.set_title(title, fontsize=16, loc="left", pad=4)
        ax.text(
            0.01,
            0.92,
            text_payload,
            family="monospace",
            fontsize=11.5,
            va="top",
            ha="left",
            linespacing=1.15,
        )
    fig.suptitle("Representative Circuits Used in the Study", fontsize=22, y=0.99)
    fig.subplots_adjust(left=0.03, right=0.995, top=0.90, bottom=0.05, hspace=0.24)
    fig.savefig(
        FIGURES_DIR / "representative_circuits_2q.png",
        dpi=220,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close(fig)


def _generate_grover_success_png(results: dict, dashboard: Dashboard) -> None:
    frame = dashboard.results_to_frame(results)
    grover_frame = frame[frame["algorithm"] == "grover"].copy().sort_values("noise_profile")

    fig, ax = plt.subplots(figsize=(9.4, 5.0), constrained_layout=True)
    bars = ax.bar(
        grover_frame["noise_profile"],
        grover_frame["success_probability_mean"],
        color=["#0b7285", "#ff7f11", "#6c5ce7", "#2f9e44"],
    )
    ax.set_title("Grover Success Probability Across Noise Profiles", fontsize=18, pad=8)
    ax.set_ylabel("Mean success probability", fontsize=14)
    ax.set_xlabel("Noise profile", fontsize=14)
    ax.tick_params(axis="x", labelsize=12, rotation=18)
    ax.tick_params(axis="y", labelsize=12)
    ax.set_ylim(0.0, 1.06)
    for bar, value in zip(bars, grover_frame["success_probability_mean"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.015,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=11,
        )
    fig.savefig(FIGURES_DIR / "grover_success_probability.png", dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def _generate_energy_alignment_png(results: dict, dashboard: Dashboard) -> None:
    frame = dashboard.results_to_frame(results)
    energy = frame[frame["algorithm"].isin(["vqe", "qaoa"])].copy()
    algorithms = ["vqe", "qaoa"]
    noise_profiles = sorted(energy["noise_profile"].unique())
    x = np.arange(len(noise_profiles))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), constrained_layout=True, sharey=False)
    for ax, algo in zip(axes, algorithms):
        sub = energy[energy["algorithm"] == algo].set_index("noise_profile").reindex(noise_profiles)
        quantum_vals = sub["optimal_energy_mean"].to_numpy(dtype=float)
        classical_vals = sub["classical_optimal_energy"].to_numpy(dtype=float)

        ax.bar(x - width / 2, quantum_vals, width=width, label="quantum result", color="#0b7285")
        ax.bar(x + width / 2, classical_vals, width=width, label="classical baseline", color="#d9480f")
        ax.set_title(algo.upper(), fontsize=16)
        ax.set_xticks(x)
        ax.set_xticklabels(noise_profiles, rotation=18, ha="right", fontsize=11)
        ax.tick_params(axis="y", labelsize=11)
        ax.grid(axis="y", alpha=0.2)
        if algo == "vqe":
            ax.set_ylabel("Energy / objective value", fontsize=13)

    axes[0].legend(frameon=False, fontsize=11)
    fig.suptitle("Quantum Result vs Classical Baseline", fontsize=18)
    fig.savefig(FIGURES_DIR / "energy_vs_classical.png", dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def _generate_hardware_runtime_plot(hardware_frame) -> None:
    runtime_frame = hardware_frame[["algorithm", "hardware_runtime_s"]].sort_values(
        "hardware_runtime_s", ascending=True
    )
    fig, ax = plt.subplots(figsize=(9.4, 4.8), constrained_layout=True)
    bars = ax.barh(
        runtime_frame["algorithm"],
        runtime_frame["hardware_runtime_s"],
        color=["#0b7285", "#ff7f11", "#d9480f"],
    )
    ax.set_title("IBM Kingston Hardware Runtime by Algorithm", fontsize=18, pad=8)
    ax.set_xlabel("Execution time (s)", fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    max_runtime = float(runtime_frame["hardware_runtime_s"].max())
    for bar, value in zip(bars, runtime_frame["hardware_runtime_s"]):
        ax.text(
            value + max_runtime * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}s",
            va="center",
            fontsize=11,
        )
    fig.savefig(FIGURES_DIR / "hardware_runtime_ibm_kingston.png", dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def _generate_hardware_gap_png(hardware_frame) -> None:
    display_order = ["GROVER", "QAOA", "VQE"]
    frame = hardware_frame.set_index("algorithm").reindex(display_order)
    x = np.arange(len(display_order))
    width = 0.34

    fig, ax = plt.subplots(figsize=(9.6, 5.0), constrained_layout=True)
    sim = frame["simulator_gap_to_reference"].to_numpy(dtype=float)
    hw = frame["hardware_gap_to_reference"].to_numpy(dtype=float)
    bars1 = ax.bar(x - width / 2, sim, width=width, label="Simulator gap", color="#0b7285")
    bars2 = ax.bar(x + width / 2, hw, width=width, label="Hardware gap", color="#d9480f")

    ax.set_title("Hardware Validation: Gap to Reference", fontsize=18, pad=8)
    ax.set_ylabel("Gap to reference", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(display_order, fontsize=12)
    ax.tick_params(axis="y", labelsize=12)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, fontsize=11)

    y_max = max(float(np.max(sim)), float(np.max(hw)))
    for bars in (bars1, bars2):
        for bar in bars:
            value = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + y_max * 0.03,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=10.5,
            )

    fig.savefig(FIGURES_DIR / "hardware_gap_comparison.png", dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main() -> int:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results = _load_results()

    dashboard = Dashboard()
    dashboard.generate(results, output_dir=FIGURES_DIR)

    showcase = PortfolioReport(dashboard=dashboard)
    hardware_frame = showcase.hardware_comparison_frame(RESULTS_DIR)

    _generate_grover_success_png(results, dashboard)
    _generate_energy_alignment_png(results, dashboard)
    _generate_hardware_gap_png(hardware_frame)
    _generate_circuit_panel()
    _generate_hardware_runtime_plot(hardware_frame)
    print(f"Updated README PNG figures in {FIGURES_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
