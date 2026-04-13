"""Variational Quantum Eigensolver implementation."""

import time
from typing import Any, Dict, Optional

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector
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


class VQE(QuantumAlgorithm):
    """Hardware-efficient VQE implementation."""

    def __init__(
        self,
        num_qubits: int,
        operator=None,
        ansatz_reps: int = 2,
        entanglement: str = "linear",
        backend=None,
    ):
        super().__init__(name="VQE", num_qubits=num_qubits, backend=backend)
        if ansatz_reps <= 0:
            raise ValueError("ansatz_reps must be positive.")
        self.ansatz_reps = ansatz_reps
        self.entanglement = entanglement
        self.operator = (
            coerce_sparse_pauli_operator(operator, num_qubits, "operator")
            if operator is not None
            else None
        )
        self.optimization_history = []

    def parameter_count(self, reps: Optional[int] = None) -> int:
        """Return the number of variational parameters."""
        effective_reps = reps if reps is not None else self.ansatz_reps
        if effective_reps <= 0:
            raise ValueError("reps must be positive.")
        return 2 * self.num_qubits * (effective_reps + 1)

    def _apply_entanglement(self, circuit: QuantumCircuit, scheme: str) -> None:
        if self.num_qubits < 2:
            return

        if scheme == "linear":
            pairs = [(index, index + 1) for index in range(self.num_qubits - 1)]
        elif scheme == "circular":
            pairs = [(index, index + 1) for index in range(self.num_qubits - 1)]
            pairs.append((self.num_qubits - 1, 0))
        elif scheme == "full":
            pairs = [
                (control, target)
                for control in range(self.num_qubits)
                for target in range(control + 1, self.num_qubits)
            ]
        else:
            raise ValueError("entanglement must be one of: linear, circular, full.")

        for control, target in pairs:
            circuit.cx(control, target)

    def build_circuit(
        self,
        parameters=None,
        reps: Optional[int] = None,
        entanglement: Optional[str] = None,
        measure: bool = False,
        **_,
    ) -> QuantumCircuit:
        """Build the parameterized VQE ansatz circuit."""
        effective_reps = reps if reps is not None else self.ansatz_reps
        effective_entanglement = entanglement or self.entanglement
        parameter_count = self.parameter_count(effective_reps)

        if parameters is None:
            resolved_parameters = ParameterVector("theta", parameter_count)
        else:
            resolved_parameters = list(parameters)
            if len(resolved_parameters) != parameter_count:
                raise ValueError(
                    f"Expected {parameter_count} parameters, received {len(resolved_parameters)}."
                )

        circuit = QuantumCircuit(self.num_qubits)
        parameter_index = 0
        for layer in range(effective_reps + 1):
            for qubit in range(self.num_qubits):
                circuit.ry(resolved_parameters[parameter_index], qubit)
                circuit.rz(resolved_parameters[parameter_index + 1], qubit)
                parameter_index += 2
            if layer < effective_reps:
                self._apply_entanglement(circuit, effective_entanglement)

        if measure:
            circuit.measure_all()

        return circuit

    def _resolve_operator(self, operator=None):
        resolved_operator = operator if operator is not None else self.operator
        return coerce_sparse_pauli_operator(resolved_operator, self.num_qubits, "operator")

    def evaluate_energy(
        self,
        parameters,
        operator=None,
        reps: Optional[int] = None,
        entanglement: Optional[str] = None,
    ) -> float:
        """Evaluate the expectation value of the Hamiltonian."""
        resolved_operator = self._resolve_operator(operator)
        state = Statevector.from_instruction(
            self.build_circuit(
                parameters=parameters,
                reps=reps,
                entanglement=entanglement,
                measure=False,
            )
        )
        return float(np.real_if_close(state.expectation_value(resolved_operator)))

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
        operator=None,
        initial_point=None,
        optimizer_method: str = "COBYLA",
        optimizer_options: Optional[Dict[str, Any]] = None,
        reps: Optional[int] = None,
        entanglement: Optional[str] = None,
        sample_final_state: bool = True,
        estimator_precision: Optional[float] = None,
        hardware_optimization_level: int = 1,
        hardware_session_max_time: Optional[int | str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Run the VQE optimization loop."""
        del kwargs
        start_time = time.perf_counter()

        effective_reps = reps if reps is not None else self.ansatz_reps
        effective_entanglement = entanglement or self.entanglement
        resolved_operator = self._resolve_operator(operator)
        parameter_count = self.parameter_count(effective_reps)

        if initial_point is None:
            initial_point = np.zeros(parameter_count, dtype=float)
        else:
            initial_point = np.asarray(initial_point, dtype=float)
            if initial_point.shape != (parameter_count,):
                raise ValueError(
                    f"initial_point must have shape ({parameter_count},), received {initial_point.shape}."
                )

        execution_backend = backend or self.backend
        optimization_mode = "exact_statevector"
        parameterized_circuit = None
        compiled_parameterized_circuit = None
        aligned_operator = None
        runtime_session = None
        estimator = None
        final_estimator_job = None

        if _is_ibm_runtime_backend(execution_backend):
            optimization_mode = "runtime_estimator_v2"
            parameterized_circuit = self.build_circuit(
                reps=effective_reps,
                entanglement=effective_entanglement,
                measure=False,
            )
            compiled_parameterized_circuit = _compile_for_runtime_primitives(
                parameterized_circuit,
                execution_backend,
                optimization_level=hardware_optimization_level,
            )
            aligned_operator = _align_observable_to_circuit(
                resolved_operator,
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
                    observable=aligned_operator,
                    parameter_values=parameters,
                    precision=estimator_precision,
                )
            else:
                energy = self.evaluate_energy(
                    parameters,
                    operator=resolved_operator,
                    reps=effective_reps,
                    entanglement=effective_entanglement,
                )
            self.optimization_history.append(
                {
                    "evaluation": len(self.optimization_history) + 1,
                    "parameters": np.asarray(parameters, dtype=float).tolist(),
                    "energy": energy,
                }
            )
            return energy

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
                    observable=aligned_operator,
                    parameter_values=optimal_parameters,
                    precision=estimator_precision,
                )
            else:
                optimal_energy = self.evaluate_energy(
                    optimal_parameters,
                    operator=resolved_operator,
                    reps=effective_reps,
                    entanglement=effective_entanglement,
                )

            final_circuit = self.build_circuit(
                parameters=optimal_parameters,
                reps=effective_reps,
                entanglement=effective_entanglement,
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
                    entanglement=effective_entanglement,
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
                "ansatz_reps": effective_reps,
                "entanglement": effective_entanglement,
                "optimization_mode": optimization_mode,
                "estimator_precision": estimator_precision,
                "hardware_optimization_level": hardware_optimization_level,
            }

            return {
                "algorithm": self.name,
                "result": {
                    "optimal_energy": optimal_energy,
                    "optimal_parameters": optimal_parameters.tolist(),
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
