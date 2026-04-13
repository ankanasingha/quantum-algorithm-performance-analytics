"""Shared helpers for quantum algorithm implementations."""

from typing import Dict, Iterable, List, Sequence, Tuple

from qiskit.quantum_info import SparsePauliOp


def coerce_sparse_pauli_operator(
    operator,
    num_qubits: int,
    argument_name: str,
) -> SparsePauliOp:
    """Normalize supported Hamiltonian inputs to a SparsePauliOp."""
    if operator is None:
        raise ValueError(f"{argument_name} is required.")

    if isinstance(operator, SparsePauliOp):
        normalized = operator.simplify()
    else:
        pauli_terms: Sequence[Tuple[str, complex]]
        if isinstance(operator, dict):
            pauli_terms = [(label, complex(coeff)) for label, coeff in operator.items()]
        elif isinstance(operator, Iterable):
            pauli_terms = [(label, complex(coeff)) for label, coeff in operator]
        else:
            raise TypeError(
                f"{argument_name} must be a SparsePauliOp, dict, or iterable of (label, coefficient)."
            )
        normalized = SparsePauliOp.from_list(list(pauli_terms)).simplify()

    if normalized.num_qubits != num_qubits:
        raise ValueError(
            f"{argument_name} acts on {normalized.num_qubits} qubits; expected {num_qubits}."
        )
    return normalized


def most_likely_bitstring(counts: Dict[str, int]):
    """Return the most frequently observed bitstring."""
    if not counts:
        return None
    return max(counts.items(), key=lambda item: item[1])[0]


def normalize_marked_states(marked_states, num_qubits: int) -> List[str]:
    """Validate and normalize Grover target states."""
    if marked_states is None:
        raise ValueError("marked_states is required.")

    if isinstance(marked_states, str):
        states = [marked_states]
    else:
        states = list(marked_states)

    normalized: List[str] = []
    seen = set()
    for bitstring in states:
        if len(bitstring) != num_qubits or any(bit not in {"0", "1"} for bit in bitstring):
            raise ValueError(
                f"Each marked state must be a {num_qubits}-bit binary string."
            )
        if bitstring not in seen:
            normalized.append(bitstring)
            seen.add(bitstring)

    if not normalized:
        raise ValueError("At least one marked state is required.")

    return normalized
