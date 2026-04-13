"""Quantum Approximate Optimization Algorithm implementation."""

import time
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp, Statevector
from scipy.optimize import minimize

from ._common import coerce_sparse_pauli_operator, most_likely_bitstring
from .base import (
    QuantumAlgorithm,
    _align_observable_to_circuit,
    _backend_name,
    _compile_for_runtime_primitives,
    _create_runtime_estimator,
    _evaluate_runtime_estimator,
    _is_ibm_runtime_backend,
    _job_id,
)


class QAOA(QuantumAlgorithm):
    """QAOA implementation for diagonal cost Hamiltonians."""

    def __init__(
        self,
        num_qubits: int,
        cost_hamiltonian=None,
        reps: int = 1,
        backend=None,
    ):
        super().__init__(name="QAOA", num_qubits=num_qubits, backend=backend)
        if reps <= 0:
            raise ValueError("reps must be positive.")
        self.reps = reps
        self.cost_hamiltonian = (
            coerce_sparse_pauli_operator(cost_hamiltonian, num_qubits, "cost_hamiltonian")
            if cost_hamiltonian is not None
            else None
        )
        self.optimization_history = []

    @staticmethod
    def from_maxcut_graph(num_qubits: int, weighted_edges: Sequence[Tuple[int, int, float]]):
        """Construct a MaxCut cost Hamiltonian."""
        terms = [("I" * num_qubits, 0.0)]
        for source, target, weight in weighted_edges:
            if not (0 <= source < num_qubits and 0 <= target < num_qubits):
                raise ValueError("Graph edge indices must be valid qubit indices.")
            pauli = ["I"] * num_qubits
            pauli[num_qubits - 1 - source] = "Z"
            pauli[num_qubits - 1 - target] = "Z"
            label = "".join(pauli)
            terms.append(("I" * num_qubits, weight / 2.0))
            terms.append((label, -weight / 2.0))
        return SparsePauliOp.from_list(terms).simplify()

    def _resolve_cost_hamiltonian(self, cost_hamiltonian=None) -> SparsePauliOp:
        resolved = cost_hamiltonian if cost_hamiltonian is not None else self.cost_hamiltonian
        return coerce_sparse_pauli_operator(
            resolved,
            self.num_qubits,
            "cost_hamiltonian",
        )

    def _split_parameters(
        self,
        parameters=None,
        gammas=None,
        betas=None,
        reps: Optional[int] = None,
    ):
        effective_reps = reps if reps is not None else self.reps
        if parameters is not None and (gammas is not None or betas is not None):
            raise ValueError("Provide either parameters or explicit gammas/betas, not both.")

        if parameters is None:
            if gammas is None or betas is None:
                variational_parameters = ParameterVector("theta", 2 * effective_reps)
                gammas = variational_parameters[:effective_reps]
                betas = variational_parameters[effective_reps:]
            else:
                gammas = list(gammas)
                betas = list(betas)
        else:
            parameters = list(parameters)
            if len(parameters) != 2 * effective_reps:
                raise ValueError(
                    f"Expected {2 * effective_reps} parameters, received {len(parameters)}."
                )
            gammas = parameters[:effective_reps]
            betas = parameters[effective_reps:]

        if len(gammas) != effective_reps or len(betas) != effective_reps:
            raise ValueError("gammas and betas must match the number of QAOA layers.")

        return effective_reps, gammas, betas

    def _apply_pauli_phase(self, circuit: QuantumCircuit, qubits, angle) -> None:
        if not qubits:
            return
        if len(qubits) == 1:
            circuit.rz(angle, qubits[0])
            return

        target = qubits[-1]
        for control in qubits[:-1]:
            circuit.cx(control, target)
        circuit.rz(angle, target)
        for control in reversed(qubits[:-1]):
            circuit.cx(control, target)

    def _apply_cost_layer(
        self,
        circuit: QuantumCircuit,
        gamma,
        cost_hamiltonian: SparsePauliOp,
    ) -> None:
        for label, coefficient in zip(cost_hamiltonian.paulis.to_labels(), cost_hamiltonian.coeffs):
            coefficient = complex(coefficient)
            if not np.isclose(coefficient.imag, 0.0):
                raise ValueError("Cost Hamiltonian coefficients must be real.")

            active_qubits = []
            for label_index, pauli in enumerate(label):
                if pauli not in {"I", "Z"}:
                    raise ValueError(
                        "QAOA currently supports diagonal cost Hamiltonians composed of I/Z terms."
                    )
                if pauli == "Z":
                    active_qubits.append(self.num_qubits - 1 - label_index)

            if active_qubits:
                self._apply_pauli_phase(
                    circuit,
                    active_qubits,
                    2.0 * float(coefficient.real) * gamma,
                )

    def _apply_mixer_layer(self, circuit: QuantumCircuit, beta) -> None:
        for qubit in range(self.num_qubits):
            circuit.rx(2.0 * beta, qubit)

    def build_circuit(
        self,
        parameters=None,
        gammas=None,
        betas=None,
        reps: Optional[int] = None,
        cost_hamiltonian=None,
        measure: bool = False,
        **_,
    ) -> QuantumCircuit:
        """Build the QAOA circuit."""
        effective_reps, resolved_gammas, resolved_betas = self._split_parameters(
            parameters=parameters,
            gammas=gammas,
            betas=betas,
            reps=reps,
        )
        resolved_cost_hamiltonian = self._resolve_cost_hamiltonian(cost_hamiltonian)

        circuit = QuantumCircuit(self.num_qubits)
        circuit.h(range(self.num_qubits))

        for layer in range(effective_reps):
            self._apply_cost_layer(circuit, resolved_gammas[layer], resolved_cost_hamiltonian)
            self._apply_mixer_layer(circuit, resolved_betas[layer])

        if measure:
            circuit.measure_all()

        return circuit

    def evaluate_energy(
        self,
        parameters,
        cost_hamiltonian=None,
        reps: Optional[int] = None,
    ) -> float:
        """Evaluate the cost Hamiltonian expectation value."""
        resolved_cost_hamiltonian = self._resolve_cost_hamiltonian(cost_hamiltonian)
        state = Statevector.from_instruction(
            self.build_circuit(
                parameters=parameters,
                reps=reps,
                cost_hamiltonian=resolved_cost_hamiltonian,
                measure=False,
            )
        )
        return float(np.real_if_close(state.expectation_value(resolved_cost_hamiltonian)))

    def run_algorithm(self, **kwargs) -> Dict[str, Any]:
        """Return execution metadata for direct circuit runs."""
        result = kwargs["result"]
        counts = result.get_counts()
        return {
            "counts": counts,
            "most_likely_bitstring": most_likely_bitstring(counts),
        }

    def run(
        self,
        backend=None,
        shots: int = 1024,
        cost_hamiltonian=None,
        initial_point=None,
        optimizer_method: str = "COBYLA",
        optimizer_options: Optional[Dict[str, Any]] = None,
        reps: Optional[int] = None,
        objective_sense: str = "minimize",
        sample_final_state: bool = True,
        estimator_precision: Optional[float] = None,
        hardware_optimization_level: int = 1,
        hardware_session_max_time: Optional[int | str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Run the QAOA optimization loop."""
        del kwargs
        start_time = time.perf_counter()

        effective_reps = reps if reps is not None else self.reps
        resolved_cost_hamiltonian = self._resolve_cost_hamiltonian(cost_hamiltonian)

        if initial_point is None:
            initial_point = np.full(2 * effective_reps, 0.1, dtype=float)
        else:
            initial_point = np.asarray(initial_point, dtype=float)
            if initial_point.shape != (2 * effective_reps,):
                raise ValueError(
                    f"initial_point must have shape ({2 * effective_reps},), received {initial_point.shape}."
                )

        if objective_sense not in {"minimize", "maximize"}:
            raise ValueError("objective_sense must be 'minimize' or 'maximize'.")

        execution_backend = backend or self.backend
        optimization_mode = "exact_statevector"
        parameterized_circuit = None
        compiled_parameterized_circuit = None
        aligned_cost_hamiltonian = None
        runtime_session = None
        estimator = None
        final_estimator_job = None

        if _is_ibm_runtime_backend(execution_backend):
            optimization_mode = "runtime_estimator_v2"
            parameterized_circuit = self.build_circuit(
                reps=effective_reps,
                cost_hamiltonian=resolved_cost_hamiltonian,
                measure=False,
            )
            compiled_parameterized_circuit = _compile_for_runtime_primitives(
                parameterized_circuit,
                execution_backend,
                optimization_level=hardware_optimization_level,
            )
            aligned_cost_hamiltonian = _align_observable_to_circuit(
                resolved_cost_hamiltonian,
                compiled_parameterized_circuit,
            )
            runtime_session, estimator = _create_runtime_estimator(
                execution_backend,
                session_max_time=hardware_session_max_time,
            )

        self.optimization_history = []

        def objective(parameters):
            if optimization_mode == "runtime_estimator_v2":
                energy, _ = _evaluate_runtime_estimator(
                    estimator,
                    source_circuit=parameterized_circuit,
                    compiled_circuit=compiled_parameterized_circuit,
                    observable=aligned_cost_hamiltonian,
                    parameter_values=parameters,
                    precision=estimator_precision,
                )
            else:
                energy = self.evaluate_energy(
                    parameters,
                    cost_hamiltonian=resolved_cost_hamiltonian,
                    reps=effective_reps,
                )
            objective_value = energy if objective_sense == "minimize" else -energy
            self.optimization_history.append(
                {
                    "evaluation": len(self.optimization_history) + 1,
                    "parameters": np.asarray(parameters, dtype=float).tolist(),
                    "energy": energy,
                    "objective": objective_value,
                }
            )
            return objective_value

        options = {"maxiter": 200}
        if optimizer_options:
            options.update(optimizer_options)

        try:
            optimization_result = minimize(
                objective,
                x0=initial_point,
                method=optimizer_method,
                options=options,
            )

            optimal_parameters = np.asarray(optimization_result.x, dtype=float)
            if optimization_mode == "runtime_estimator_v2":
                optimal_energy, final_estimator_job = _evaluate_runtime_estimator(
                    estimator,
                    source_circuit=parameterized_circuit,
                    compiled_circuit=compiled_parameterized_circuit,
                    observable=aligned_cost_hamiltonian,
                    parameter_values=optimal_parameters,
                    precision=estimator_precision,
                )
            else:
                optimal_energy = self.evaluate_energy(
                    optimal_parameters,
                    cost_hamiltonian=resolved_cost_hamiltonian,
                    reps=effective_reps,
                )
            optimal_objective = (
                optimal_energy if objective_sense == "minimize" else -optimal_energy
            )
            _, optimal_gammas, optimal_betas = self._split_parameters(
                parameters=optimal_parameters,
                reps=effective_reps,
            )

            final_circuit = self.build_circuit(
                parameters=optimal_parameters,
                reps=effective_reps,
                cost_hamiltonian=resolved_cost_hamiltonian,
                measure=False,
            )

            if optimization_mode == "runtime_estimator_v2":
                probabilities = None
            else:
                statevector = Statevector.from_instruction(final_circuit)
                probabilities = {
                    bitstring: float(probability)
                    for bitstring, probability in statevector.probabilities_dict().items()
                }

            counts = None
            measurement_circuit = None
            measurement_job = None
            if sample_final_state:
                measurement_circuit = self.build_circuit(
                    parameters=optimal_parameters,
                    reps=effective_reps,
                    cost_hamiltonian=resolved_cost_hamiltonian,
                    measure=True,
                )
                _, measured_result, execution_backend, measurement_job = self._execute_circuit(
                    measurement_circuit,
                    backend=execution_backend,
                    shots=shots,
                )
                counts = measured_result.get_counts()
                if optimization_mode == "runtime_estimator_v2":
                    probabilities = {
                        bitstring: float(count / shots)
                        for bitstring, count in counts.items()
                    }

            execution_time = time.perf_counter() - start_time
            self.metrics = {
                "execution_time": execution_time,
                "shots": shots,
                "backend": _backend_name(execution_backend),
                "job_id": _job_id(measurement_job or final_estimator_job),
                "optimization_job_id": _job_id(final_estimator_job),
                "noise_model": str(self.noise_model) if self.noise_model else None,
                "circuit_depth": final_circuit.depth(),
                "circuit_size": final_circuit.size(),
                "optimizer_method": optimizer_method,
                "optimizer_success": bool(optimization_result.success),
                "optimizer_message": str(optimization_result.message),
                "optimizer_iterations": int(getattr(optimization_result, "nit", 0)),
                "optimizer_evaluations": int(getattr(optimization_result, "nfev", 0)),
                "optimal_energy": optimal_energy,
                "optimal_objective": optimal_objective,
                "objective_sense": objective_sense,
                "reps": effective_reps,
                "optimization_mode": optimization_mode,
                "estimator_precision": estimator_precision,
                "hardware_optimization_level": hardware_optimization_level,
            }

            return {
                "algorithm": self.name,
                "result": {
                    "optimal_energy": optimal_energy,
                    "optimal_objective": optimal_objective,
                    "optimal_parameters": optimal_parameters.tolist(),
                    "gammas": [float(gamma) for gamma in optimal_gammas],
                    "betas": [float(beta) for beta in optimal_betas],
                    "optimization_history": self.optimization_history,
                    "probabilities": probabilities,
                    "counts": counts,
                    "most_likely_bitstring": most_likely_bitstring(counts or {}),
                    "optimizer_success": bool(optimization_result.success),
                    "optimizer_message": str(optimization_result.message),
                },
                "metrics": self.metrics,
                "circuit": final_circuit,
                "measurement_circuit": measurement_circuit,
            }
        finally:
            if runtime_session is not None and hasattr(runtime_session, "close"):
                runtime_session.close()
