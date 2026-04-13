"""Benchmark runner for quantum and classical comparisons."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
from qiskit.quantum_info import SparsePauliOp

from quantum_algorithm_benchmarking.algorithms import Grover, QAOA, VQE
from quantum_algorithm_benchmarking.noise_models import NoiseProfile
from quantum_algorithm_benchmarking.utils import BackendManager, BackendRequest


AlgorithmName = str


@dataclass
class BenchmarkCase:
    """A single benchmark configuration."""

    label: str
    algorithm_name: AlgorithmName
    algorithm_kwargs: Dict[str, Any]
    run_kwargs: Dict[str, Any] = field(default_factory=dict)
    shots: int = 1024
    repetitions: int = 1
    noise_profile: Optional[NoiseProfile] = None
    backend_request: Any = None
    tags: List[str] = field(default_factory=list)


class BenchmarkRunner:
    """Execute benchmark cases and aggregate the results."""

    def __init__(self, results_dir: str | Path = "results"):
        self.results_dir = Path(results_dir)
        self.backend_manager = BackendManager()
        self.algorithm_registry = {
            "vqe": VQE,
            "qaoa": QAOA,
            "grover": Grover,
        }
        self.noise_profile_registry = {
            "ideal": lambda: NoiseProfile.ideal(),
            "depolarizing": lambda: NoiseProfile.depolarizing(
                single_qubit_error_rate=0.02,
                two_qubit_error_rate=0.05,
            ),
            "amplitude_damping": lambda: NoiseProfile.amplitude_damping(
                damping_probability=0.02,
                apply_to_two_qubit_gates=True,
            ),
            "phase_damping": lambda: NoiseProfile.phase_damping(
                damping_probability=0.02,
                apply_to_two_qubit_gates=True,
            ),
            "thermal_relaxation": lambda: NoiseProfile.thermal_relaxation(
                t1=100.0,
                t2=80.0,
                single_qubit_gate_time=0.1,
                two_qubit_gate_time=0.3,
            ),
        }

    def create_noise_profile(self, noise_profile: Any) -> Optional[NoiseProfile]:
        """Normalize noise profile inputs."""
        if noise_profile is None:
            return None
        if isinstance(noise_profile, NoiseProfile):
            return noise_profile
        if isinstance(noise_profile, str):
            if noise_profile not in self.noise_profile_registry:
                raise ValueError(f"Unsupported noise profile: {noise_profile}")
            return self.noise_profile_registry[noise_profile]()
        raise TypeError("noise_profile must be a NoiseProfile, string, or None.")

    def instantiate_algorithm(
        self,
        algorithm_name: AlgorithmName,
        algorithm_kwargs: Dict[str, Any],
    ):
        """Instantiate a supported quantum algorithm."""
        normalized_name = algorithm_name.lower()
        if normalized_name not in self.algorithm_registry:
            raise ValueError(f"Unsupported algorithm: {algorithm_name}")
        return self.algorithm_registry[normalized_name](**algorithm_kwargs)

    def run_case(self, case: BenchmarkCase) -> Dict[str, Any]:
        """Run one benchmark case and aggregate repetitions."""
        if case.repetitions <= 0:
            raise ValueError("repetitions must be positive.")
        if case.shots <= 0:
            raise ValueError("shots must be positive.")

        runs = []
        resolved_noise_profile = self.create_noise_profile(case.noise_profile)
        resolved_backend = self.backend_manager.get_backend(
            case.backend_request,
            num_qubits=case.algorithm_kwargs.get("num_qubits"),
        )
        backend_details = self.backend_manager.describe_backend(resolved_backend)
        if resolved_noise_profile is not None and not backend_details["is_simulator"]:
            raise ValueError("Noise profiles are only supported on simulator backends.")
        for repetition in range(case.repetitions):
            algorithm = self.instantiate_algorithm(case.algorithm_name, case.algorithm_kwargs)
            if resolved_noise_profile is not None:
                algorithm.set_noise_model(resolved_noise_profile)
            quantum_result = algorithm.run(
                backend=resolved_backend,
                shots=case.shots,
                **case.run_kwargs,
            )
            runs.append(
                {
                    "repetition": repetition + 1,
                    "metrics": self._sanitize_for_json(quantum_result["metrics"]),
                    "result": self._sanitize_for_json(quantum_result["result"]),
                }
            )

        aggregated_metrics = self._aggregate_metrics(run["metrics"] for run in runs)
        classical_baseline = self.compute_classical_baseline(case)
        return {
            "label": case.label,
            "algorithm": case.algorithm_name.lower(),
            "algorithm_kwargs": self._sanitize_for_json(case.algorithm_kwargs),
            "run_kwargs": self._sanitize_for_json(case.run_kwargs),
            "shots": case.shots,
            "repetitions": case.repetitions,
            "noise_profile": str(resolved_noise_profile) if resolved_noise_profile is not None else None,
            "backend_request": self._sanitize_for_json(case.backend_request),
            "backend_details": backend_details,
            "tags": list(case.tags),
            "runs": runs,
            "aggregate_metrics": aggregated_metrics,
            "classical_baseline": classical_baseline,
        }

    def build_default_case(
        self,
        algorithm_name: str,
        problem_size: int,
        shots: int = 1024,
        repetitions: int = 1,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> BenchmarkCase:
        """Build one default benchmark case for direct execution."""
        return self._build_default_case(
            algorithm_name=algorithm_name,
            problem_size=problem_size,
            shots=shots,
            repetitions=repetitions,
            overrides=overrides or {},
        )

    def run_suite(self, cases: Sequence[BenchmarkCase]) -> Dict[str, Any]:
        """Run a collection of benchmark cases."""
        case_results = [self.run_case(case) for case in cases]
        return {
            "num_cases": len(case_results),
            "cases": case_results,
            "summary": self._summarize_cases(case_results),
        }

    def run_benchmark(
        self,
        algorithms: Sequence[str],
        noise_profiles: Sequence[Any],
        problem_size: int,
        shots: int = 1024,
        repetitions: int = 1,
        algorithm_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
        backend_request: Any = None,
        output_path: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Run the default benchmark matrix used by the project README."""
        if problem_size <= 0:
            raise ValueError("problem_size must be positive.")

        overrides = algorithm_overrides or {}
        benchmark_cases: List[BenchmarkCase] = []
        for algorithm_name in algorithms:
            base_case = self._build_default_case(
                algorithm_name=algorithm_name,
                problem_size=problem_size,
                shots=shots,
                repetitions=repetitions,
                overrides=overrides.get(algorithm_name.lower(), {}),
            )
            for noise_profile in noise_profiles:
                resolved_noise = self.create_noise_profile(noise_profile)
                noise_name = str(resolved_noise) if resolved_noise is not None else "ideal"
                benchmark_cases.append(
                    BenchmarkCase(
                        label=f"{base_case.label}-{noise_name}",
                        algorithm_name=base_case.algorithm_name,
                        algorithm_kwargs=dict(base_case.algorithm_kwargs),
                        run_kwargs=dict(base_case.run_kwargs),
                        shots=base_case.shots,
                        repetitions=base_case.repetitions,
                        noise_profile=resolved_noise,
                        backend_request=overrides.get(algorithm_name.lower(), {}).get(
                            "backend_request",
                            backend_request,
                        ),
                        tags=list(base_case.tags) + [noise_name],
                    )
                )

        suite_result = self.run_suite(benchmark_cases)
        if output_path is not None:
            self.save_results(suite_result, output_path)
        return suite_result

    def save_results(self, results: Dict[str, Any], output_path: str | Path) -> Path:
        """Persist benchmark results as JSON."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(self._sanitize_for_json(results), indent=2),
            encoding="utf-8",
        )
        return output_path

    def compute_classical_baseline(self, case: BenchmarkCase) -> Dict[str, Any]:
        """Compute a simple classical reference for a benchmark case."""
        algorithm_name = case.algorithm_name.lower()

        if algorithm_name == "vqe":
            operator = case.run_kwargs.get("operator", case.algorithm_kwargs.get("operator"))
            matrix = operator.to_matrix()
            eigenvalues = np.linalg.eigvalsh(matrix)
            return {
                "method": "exact_diagonalization",
                "optimal_energy": float(np.min(np.real_if_close(eigenvalues))),
            }

        if algorithm_name == "qaoa":
            operator = case.run_kwargs.get(
                "cost_hamiltonian",
                case.algorithm_kwargs.get("cost_hamiltonian"),
            )
            matrix = operator.to_matrix()
            diagonal = np.real_if_close(np.diag(matrix))
            bitstrings = [format(index, f"0{case.algorithm_kwargs['num_qubits']}b") for index in range(len(diagonal))]
            sense = case.run_kwargs.get("objective_sense", "minimize")
            if sense == "minimize":
                optimum_index = int(np.argmin(diagonal))
            else:
                optimum_index = int(np.argmax(diagonal))
            return {
                "method": "exact_enumeration",
                "objective_sense": sense,
                "optimal_bitstring": bitstrings[optimum_index],
                "optimal_energy": float(diagonal[optimum_index]),
            }

        if algorithm_name == "grover":
            marked_states = case.run_kwargs.get(
                "marked_states",
                case.algorithm_kwargs.get("marked_states"),
            )
            num_qubits = case.algorithm_kwargs["num_qubits"]
            search_space_size = 2 ** num_qubits
            marked_count = len(marked_states)
            return {
                "method": "classical_search",
                "search_space_size": search_space_size,
                "marked_fraction": marked_count / search_space_size,
                "expected_queries_uniform_random": search_space_size / marked_count,
            }

        raise ValueError(f"Unsupported algorithm: {case.algorithm_name}")

    def _build_default_case(
        self,
        algorithm_name: str,
        problem_size: int,
        shots: int,
        repetitions: int,
        overrides: Dict[str, Any],
    ) -> BenchmarkCase:
        normalized_name = algorithm_name.lower()
        if normalized_name == "vqe":
            algorithm_kwargs = {
                "num_qubits": problem_size,
                "operator": self._default_vqe_hamiltonian(problem_size),
                "ansatz_reps": min(2, max(1, problem_size - 1)),
            }
            run_kwargs = {
                "optimizer_options": {"maxiter": 60},
            }
        elif normalized_name == "qaoa":
            algorithm_kwargs = {
                "num_qubits": problem_size,
                "cost_hamiltonian": self._default_qaoa_hamiltonian(problem_size),
                "reps": 1,
            }
            run_kwargs = {
                "optimizer_options": {"maxiter": 80},
                "objective_sense": "maximize",
            }
        elif normalized_name == "grover":
            algorithm_kwargs = {
                "num_qubits": problem_size,
                "marked_states": ["1" * problem_size],
            }
            run_kwargs = {}
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm_name}")

        algorithm_kwargs.update(overrides.get("algorithm_kwargs", {}))
        run_kwargs.update(overrides.get("run_kwargs", {}))
        return BenchmarkCase(
            label=normalized_name,
            algorithm_name=normalized_name,
            algorithm_kwargs=algorithm_kwargs,
            run_kwargs=run_kwargs,
            shots=overrides.get("shots", shots),
            repetitions=overrides.get("repetitions", repetitions),
            tags=[normalized_name, f"problem_size:{problem_size}"],
        )

    @staticmethod
    def _default_vqe_hamiltonian(problem_size: int):
        terms = []
        for qubit in range(problem_size):
            label = ["I"] * problem_size
            label[problem_size - 1 - qubit] = "Z"
            terms.append(("".join(label), 1.0))
        return SparsePauliOp.from_list(terms).simplify()

    @staticmethod
    def _default_qaoa_hamiltonian(problem_size: int):
        if problem_size == 1:
            return SparsePauliOp.from_list([("Z", 1.0)]).simplify()
        if problem_size == 2:
            edges = [(0, 1, 1.0)]
        else:
            edges = [
                (node, (node + 1) % problem_size, 1.0)
                for node in range(problem_size)
            ]
        return QAOA.from_maxcut_graph(problem_size, edges)

    @staticmethod
    def _aggregate_metrics(metric_dicts: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
        metric_dicts = list(metric_dicts)
        if not metric_dicts:
            return {}

        aggregated: Dict[str, Any] = {}
        for key in metric_dicts[0]:
            values = [metrics[key] for metrics in metric_dicts]
            if all(isinstance(value, (int, float, np.floating)) for value in values):
                numeric_values = [float(value) for value in values]
                aggregated[key] = {
                    "mean": mean(numeric_values),
                    "std": pstdev(numeric_values) if len(numeric_values) > 1 else 0.0,
                    "min": min(numeric_values),
                    "max": max(numeric_values),
                }
            else:
                aggregated[key] = values[0] if all(value == values[0] for value in values) else values
        return aggregated

    @staticmethod
    def _summarize_cases(case_results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        summary: Dict[str, Any] = {"algorithms": {}, "noise_profiles": {}}
        for case_result in case_results:
            algorithm = case_result["algorithm"]
            noise_profile = case_result["noise_profile"] or "ideal"
            summary["algorithms"].setdefault(algorithm, 0)
            summary["algorithms"][algorithm] += 1
            summary["noise_profiles"].setdefault(noise_profile, 0)
            summary["noise_profiles"][noise_profile] += 1
        return summary

    @staticmethod
    def _sanitize_for_json(value: Any) -> Any:
        if isinstance(value, dict):
            return {str(key): BenchmarkRunner._sanitize_for_json(inner) for key, inner in value.items()}
        if isinstance(value, (list, tuple)):
            return [BenchmarkRunner._sanitize_for_json(item) for item in value]
        if isinstance(value, BackendRequest):
            payload = asdict(value)
            if payload.get("service_token") is not None:
                payload["service_token"] = "***REDACTED***"
            return BenchmarkRunner._sanitize_for_json(payload)
        if isinstance(value, SparsePauliOp):
            return {
                "type": "SparsePauliOp",
                "num_qubits": value.num_qubits,
                "terms": [[label, {"real": float(complex(coeff).real), "imag": float(complex(coeff).imag)}] for label, coeff in value.to_list()],
            }
        if isinstance(value, NoiseProfile):
            return str(value)
        if hasattr(value, "run"):
            return {"backend": str(getattr(value, "name", value.__class__.__name__))}
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, Path):
            return str(value)
        return value
