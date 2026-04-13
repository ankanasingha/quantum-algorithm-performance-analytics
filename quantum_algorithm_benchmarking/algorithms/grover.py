"""Grover search implementation."""

from typing import Any, Dict, Optional

import numpy as np
from qiskit import QuantumCircuit

from ._common import most_likely_bitstring, normalize_marked_states
from .base import QuantumAlgorithm


class Grover(QuantumAlgorithm):
    """Grover search algorithm for one or more marked states."""

    def __init__(self, num_qubits: int, marked_states=None, backend=None):
        super().__init__(name="Grover", num_qubits=num_qubits, backend=backend)
        self.marked_states = (
            normalize_marked_states(marked_states, num_qubits)
            if marked_states is not None
            else None
        )

    def _resolve_marked_states(self, marked_states=None):
        resolved = marked_states if marked_states is not None else self.marked_states
        return normalize_marked_states(resolved, self.num_qubits)

    def _apply_phase_flip(self, circuit: QuantumCircuit) -> None:
        if self.num_qubits == 1:
            circuit.z(0)
            return

        target = self.num_qubits - 1
        controls = list(range(self.num_qubits - 1))
        circuit.h(target)
        circuit.mcx(controls, target)
        circuit.h(target)

    def build_oracle(self, marked_states=None) -> QuantumCircuit:
        """Build the phase oracle for the marked states."""
        resolved_marked_states = self._resolve_marked_states(marked_states)
        oracle = QuantumCircuit(self.num_qubits, name="oracle")

        for bitstring in resolved_marked_states:
            little_endian = bitstring[::-1]
            zero_qubits = [index for index, bit in enumerate(little_endian) if bit == "0"]
            for qubit in zero_qubits:
                oracle.x(qubit)
            self._apply_phase_flip(oracle)
            for qubit in zero_qubits:
                oracle.x(qubit)

        return oracle

    def build_diffusion_operator(self) -> QuantumCircuit:
        """Build the Grover diffusion operator."""
        diffusion = QuantumCircuit(self.num_qubits, name="diffusion")
        diffusion.h(range(self.num_qubits))
        diffusion.x(range(self.num_qubits))
        self._apply_phase_flip(diffusion)
        diffusion.x(range(self.num_qubits))
        diffusion.h(range(self.num_qubits))
        return diffusion

    def optimal_iterations(self, marked_states=None) -> int:
        """Estimate the optimal number of Grover iterations."""
        resolved_marked_states = self._resolve_marked_states(marked_states)
        search_space_size = 2 ** self.num_qubits
        marked_count = len(resolved_marked_states)
        if marked_count == search_space_size:
            return 0
        return max(1, int(np.floor(np.pi / 4.0 * np.sqrt(search_space_size / marked_count))))

    def build_circuit(
        self,
        marked_states=None,
        iterations: Optional[int] = None,
        measure: bool = True,
        **_,
    ) -> QuantumCircuit:
        """Build the Grover search circuit."""
        resolved_marked_states = self._resolve_marked_states(marked_states)
        resolved_iterations = (
            iterations
            if iterations is not None
            else self.optimal_iterations(resolved_marked_states)
        )
        if resolved_iterations < 0:
            raise ValueError("iterations must be non-negative.")

        oracle = self.build_oracle(resolved_marked_states)
        diffusion = self.build_diffusion_operator()

        circuit = QuantumCircuit(self.num_qubits)
        circuit.h(range(self.num_qubits))
        for _ in range(resolved_iterations):
            circuit.compose(oracle, inplace=True)
            circuit.compose(diffusion, inplace=True)

        if measure:
            circuit.measure_all()

        return circuit

    def run_algorithm(self, **kwargs) -> Dict[str, Any]:
        """Compute search success statistics from the execution result."""
        result = kwargs["result"]
        shots = kwargs["shots"]
        marked_states = self._resolve_marked_states(kwargs.get("marked_states"))
        iterations = kwargs.get("iterations")
        if iterations is None:
            iterations = self.optimal_iterations(marked_states)

        counts = result.get_counts()
        success_probability = sum(counts.get(bitstring, 0) for bitstring in marked_states) / shots

        return {
            "counts": counts,
            "marked_states": marked_states,
            "iterations": iterations,
            "most_likely_bitstring": most_likely_bitstring(counts),
            "success_probability": success_probability,
        }
