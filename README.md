# Quantum Algorithm Benchmarking Across Simulation, Noise, and IBM Hardware

This repo compares `VQE`, `QAOA`, and `Grover` across ideal simulation, Aer noise models, and IBM Quantum runs on IBM Kingston.

<p align="center">
  <a href="notebooks/quantum_algorithm_benchmarking_study.html">Rendered Study</a> |
  <a href="notebooks/quantum_algorithm_benchmarking_study.ipynb">Notebook</a>
</p>

![Simulator-to-hardware gap comparison](notebooks/figures/hardware_gap_comparison.png)

## Overview

- One codebase for algorithm implementation, noise modeling, benchmarking, and hardware comparison.
- IBM hardware results are included alongside the simulator results.
- 2-qubit comparison cases for `Grover`, `QAOA`, and `VQE`.
- `24` passing tests.

## Final Results

| Algorithm | Simulator result | IBM hardware result | Dominant solution preserved? |
| --- | --- | --- | --- |
| `Grover` | success probability `1.0000` | success probability `0.9805` | Yes, `11` |
| `QAOA` | energy `0.9388` | energy `0.6753` | Yes, `01` |
| `VQE` | energy `-1.0201` | energy `-0.6754` | Yes, `11` |

`Grover` and `QAOA` keep their dominant solution structure on hardware, while `VQE` shows the largest simulator-to-hardware gap in this comparison.

## Plots

<p align="center">
  <img src="notebooks/figures/grover_success_probability.png" width="48%" alt="Grover success under Aer noise" />
  <img src="notebooks/figures/energy_vs_classical.png" width="48%" alt="Energy alignment with classical baselines" />
</p>
<p align="center">
  <img src="notebooks/figures/execution_time_comparison.png" width="48%" alt="Execution time comparison" />
  <img src="notebooks/figures/circuit_depth_heatmap.png" width="48%" alt="Circuit depth heatmap" />
</p>

The notebook writes the current figures to [`notebooks/figures`](notebooks/figures).

## Project Layout

```text
quantum_algorithm_benchmarking/
|- algorithms/        # VQE, QAOA, Grover, shared runtime path
|- benchmarks/        # Benchmark runner and result aggregation
|- noise_models/      # Aer-backed noise profiles
|- utils/             # Backend selection and IBM runtime support
`- visualization/     # Tables, figures, and notebook presentation helpers
results/              # Saved simulator and hardware results
notebooks/            # Study notebook, rendered HTML, and generated figures
scripts/              # Study export, reproducibility, and hardware run helpers
tests/                # 24 passing tests
```

## Files

- [`notebooks/quantum_algorithm_benchmarking_study.html`](notebooks/quantum_algorithm_benchmarking_study.html)
- [`notebooks/quantum_algorithm_benchmarking_study.ipynb`](notebooks/quantum_algorithm_benchmarking_study.ipynb)
- [`notebooks/figures/hardware_comparison_summary.csv`](notebooks/figures/hardware_comparison_summary.csv)

## Reproducibility

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-lock.txt
python -m pytest tests
python scripts/verify_reproducibility.py
python scripts/export_study.py
```

The simulator baseline can be rerun locally. The IBM hardware results are kept in the repo as recorded runs.

- `results/study_results.json` is the committed simulator baseline.
- `python scripts/verify_reproducibility.py` reruns the simulator matrix and checks the stable outputs against that baseline.
- `python scripts/export_study.py` re-executes the notebook and regenerates [`notebooks/quantum_algorithm_benchmarking_study.html`](notebooks/quantum_algorithm_benchmarking_study.html).
- The IBM Kingston results in `results/` are included directly in the repo.

Use `requirements-lock.txt` for reproduction. `requirements.txt` is the lighter install option.

## Core Stack

- `Qiskit`, `Qiskit Aer`, `Qiskit IBM Runtime`
- `NumPy`, `SciPy`, `Pandas`
- `Plotly`, `Matplotlib`
- `Jupyter`
- `Pytest`
