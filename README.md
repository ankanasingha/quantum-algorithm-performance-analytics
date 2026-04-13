# Quantum Algorithm Benchmarking Across Simulation, Noise, and IBM Hardware

This study compares `VQE`, `QAOA`, and `Grover` across ideal simulation, Aer noise models, and IBM Quantum hardware runs on `IBM Kingston`.

<p align="center">
  <a href="notebooks/quantum_algorithm_benchmarking_study.html">Rendered Study</a> |
  <a href="notebooks/quantum_algorithm_benchmarking_study.ipynb">Notebook</a>
</p>

![Simulator-to-hardware gap comparison](notebooks/figures/hardware_gap_comparison.png)

## What Is Measured

- Same 2-qubit problem scale across `Grover`, `QAOA`, and `VQE`.
- Simulator baseline, Aer noise sweeps, and IBM hardware runs are compared in one pipeline.
- Primary outcomes are objective quality, success probability, dominant bitstring stability, and runtime.
- Test status: `24` passing tests.

## Quantum Circuits Used

![Representative circuits](notebooks/figures/representative_circuits_2q.png)

The study uses representative 2-qubit circuits for each algorithm family:
- `VQE`: hardware-efficient ansatz with variational layers.
- `QAOA`: alternating cost and mixer layers for MaxCut-style structure.
- `Grover`: oracle plus diffusion amplification for a marked state.

## Hardware Execution (IBM Kingston)

- Backend: `IBM Kingston`
- Runtime stack: `qiskit==2.3.0`, `qiskit-aer==0.17.2`, `qiskit-ibm-runtime==0.46.1`
- Hardware job IDs:
  `Grover: d7bdefh5a5qc73dnbjhg`, `QAOA: d7be60jklj2c73ev5eu0`, `VQE: d7c27aj0g7hs73dq80n0`

<p align="center">
  <img src="notebooks/figures/hardware_runtime_ibm_kingston.png" width="48%" alt="IBM Kingston hardware runtime by algorithm" />
  <img src="notebooks/figures/hardware_gap_comparison.png" width="48%" alt="Simulator-to-hardware gap by algorithm" />
</p>

## Results

| Algorithm | Simulator result | IBM Kingston result | Dominant solution preserved? |
| --- | --- | --- | --- |
| `Grover` | success probability `1.0000` | success probability `0.9805` | Yes, `11` |
| `QAOA` | energy `0.9388` | energy `0.6753` | Yes, `01` |
| `VQE` | energy `-1.0201` | energy `-0.6754` | Yes, `11` |

## Research Conclusions

- `Grover` transfers most cleanly from simulator to hardware in this 2-qubit setting.
- `QAOA` keeps the correct dominant state on hardware, but objective quality degrades.
- `VQE` shows the largest sensitivity to hardware effects among the three algorithms.
- Noise-sweep behavior and IBM hardware behavior are directionally consistent: shallower structure is more robust than iterative variational optimization.

## Additional Figures

<p align="center">
  <img src="notebooks/figures/grover_success_probability.png" width="48%" alt="Grover success under Aer noise" />
  <img src="notebooks/figures/energy_vs_classical.png" width="48%" alt="Energy alignment with classical baselines" />
</p>
<p align="center">
  <img src="notebooks/figures/execution_time_comparison.png" width="48%" alt="Execution time comparison" />
  <img src="notebooks/figures/circuit_depth_heatmap.png" width="48%" alt="Circuit depth heatmap" />
</p>

## Reproducibility

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-lock.txt
python -m pytest tests
python scripts/verify_reproducibility.py
python scripts/export_study.py
```

The simulator baseline can be rerun locally. IBM hardware results are kept as recorded runs.

- `results/study_results.json` is the committed simulator baseline.
- `python scripts/verify_reproducibility.py` reruns the simulator matrix and checks the stable outputs against that baseline.
- `python scripts/export_study.py` re-executes the notebook and regenerates [`notebooks/quantum_algorithm_benchmarking_study.html`](notebooks/quantum_algorithm_benchmarking_study.html).
- The IBM Kingston results in `results/` are included directly in the repo.

Use `requirements-lock.txt` for reproduction. `requirements.txt` is the lighter install option.
