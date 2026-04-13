"""Reusable noise profile definitions for QAPA."""

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional, Sequence

from qiskit_aer.noise import (
    NoiseModel,
    amplitude_damping_error,
    depolarizing_error,
    phase_damping_error,
    thermal_relaxation_error,
)


DEFAULT_SINGLE_QUBIT_GATES = ("id", "rz", "sx", "x", "h", "rx", "ry")
DEFAULT_TWO_QUBIT_GATES = ("cx", "cz")


def _validate_probability(value: float, argument_name: str) -> float:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{argument_name} must be between 0 and 1.")
    return float(value)


def _validate_positive(value: float, argument_name: str) -> float:
    if value <= 0.0:
        raise ValueError(f"{argument_name} must be positive.")
    return float(value)


def _normalize_gates(gates: Optional[Iterable[str]], defaults: Sequence[str]) -> Sequence[str]:
    resolved = list(gates) if gates is not None else list(defaults)
    if not resolved:
        raise ValueError("At least one gate must be provided.")
    return resolved


@dataclass
class NoiseProfile:
    """Composable wrapper around Qiskit Aer noise models."""

    name: str = "custom"
    metadata: Dict[str, Any] = field(default_factory=dict)
    _noise_model: NoiseModel = field(default_factory=NoiseModel)

    def add_depolarizing(
        self,
        single_qubit_error_rate: float,
        two_qubit_error_rate: Optional[float] = None,
        single_qubit_gates: Optional[Iterable[str]] = None,
        two_qubit_gates: Optional[Iterable[str]] = None,
    ) -> "NoiseProfile":
        """Add depolarizing noise to single- and optional two-qubit gates."""
        single_rate = _validate_probability(
            single_qubit_error_rate,
            "single_qubit_error_rate",
        )
        resolved_single_gates = _normalize_gates(
            single_qubit_gates,
            DEFAULT_SINGLE_QUBIT_GATES,
        )
        self._noise_model.add_all_qubit_quantum_error(
            depolarizing_error(single_rate, 1),
            resolved_single_gates,
        )

        if two_qubit_error_rate is not None:
            two_rate = _validate_probability(two_qubit_error_rate, "two_qubit_error_rate")
            resolved_two_qubit_gates = _normalize_gates(
                two_qubit_gates,
                DEFAULT_TWO_QUBIT_GATES,
            )
            self._noise_model.add_all_qubit_quantum_error(
                depolarizing_error(two_rate, 2),
                resolved_two_qubit_gates,
            )

        self.metadata["depolarizing"] = {
            "single_qubit_error_rate": single_rate,
            "two_qubit_error_rate": two_qubit_error_rate,
            "single_qubit_gates": list(resolved_single_gates),
            "two_qubit_gates": list(two_qubit_gates or DEFAULT_TWO_QUBIT_GATES)
            if two_qubit_error_rate is not None
            else [],
        }
        return self

    def add_amplitude_damping(
        self,
        damping_probability: float,
        excited_state_population: float = 0.0,
        single_qubit_gates: Optional[Iterable[str]] = None,
        two_qubit_gates: Optional[Iterable[str]] = None,
        apply_to_two_qubit_gates: bool = False,
    ) -> "NoiseProfile":
        """Add amplitude damping noise."""
        probability = _validate_probability(damping_probability, "damping_probability")
        population = _validate_probability(
            excited_state_population,
            "excited_state_population",
        )
        resolved_single_gates = _normalize_gates(
            single_qubit_gates,
            DEFAULT_SINGLE_QUBIT_GATES,
        )

        single_error = amplitude_damping_error(
            probability,
            excited_state_population=population,
        )
        self._noise_model.add_all_qubit_quantum_error(single_error, resolved_single_gates)

        if apply_to_two_qubit_gates:
            resolved_two_qubit_gates = _normalize_gates(
                two_qubit_gates,
                DEFAULT_TWO_QUBIT_GATES,
            )
            two_qubit_error = single_error.tensor(single_error)
            self._noise_model.add_all_qubit_quantum_error(
                two_qubit_error,
                resolved_two_qubit_gates,
            )
        else:
            resolved_two_qubit_gates = []

        self.metadata["amplitude_damping"] = {
            "damping_probability": probability,
            "excited_state_population": population,
            "single_qubit_gates": list(resolved_single_gates),
            "two_qubit_gates": list(resolved_two_qubit_gates),
        }
        return self

    def add_phase_damping(
        self,
        damping_probability: float,
        single_qubit_gates: Optional[Iterable[str]] = None,
        two_qubit_gates: Optional[Iterable[str]] = None,
        apply_to_two_qubit_gates: bool = False,
    ) -> "NoiseProfile":
        """Add phase damping noise."""
        probability = _validate_probability(damping_probability, "damping_probability")
        resolved_single_gates = _normalize_gates(
            single_qubit_gates,
            DEFAULT_SINGLE_QUBIT_GATES,
        )

        single_error = phase_damping_error(probability)
        self._noise_model.add_all_qubit_quantum_error(single_error, resolved_single_gates)

        if apply_to_two_qubit_gates:
            resolved_two_qubit_gates = _normalize_gates(
                two_qubit_gates,
                DEFAULT_TWO_QUBIT_GATES,
            )
            two_qubit_error = single_error.tensor(single_error)
            self._noise_model.add_all_qubit_quantum_error(
                two_qubit_error,
                resolved_two_qubit_gates,
            )
        else:
            resolved_two_qubit_gates = []

        self.metadata["phase_damping"] = {
            "damping_probability": probability,
            "single_qubit_gates": list(resolved_single_gates),
            "two_qubit_gates": list(resolved_two_qubit_gates),
        }
        return self

    def add_thermal_relaxation(
        self,
        t1: float,
        t2: float,
        single_qubit_gate_time: float,
        two_qubit_gate_time: Optional[float] = None,
        excited_state_population: float = 0.0,
        single_qubit_gates: Optional[Iterable[str]] = None,
        two_qubit_gates: Optional[Iterable[str]] = None,
    ) -> "NoiseProfile":
        """Add thermal relaxation noise."""
        resolved_t1 = _validate_positive(t1, "t1")
        resolved_t2 = _validate_positive(t2, "t2")
        resolved_single_time = _validate_positive(
            single_qubit_gate_time,
            "single_qubit_gate_time",
        )
        if resolved_t2 > 2.0 * resolved_t1:
            raise ValueError("t2 must be less than or equal to 2 * t1.")

        population = _validate_probability(
            excited_state_population,
            "excited_state_population",
        )
        resolved_single_gates = _normalize_gates(
            single_qubit_gates,
            DEFAULT_SINGLE_QUBIT_GATES,
        )
        single_error = thermal_relaxation_error(
            resolved_t1,
            resolved_t2,
            resolved_single_time,
            excited_state_population=population,
        )
        self._noise_model.add_all_qubit_quantum_error(single_error, resolved_single_gates)

        if two_qubit_gate_time is not None:
            resolved_two_time = _validate_positive(
                two_qubit_gate_time,
                "two_qubit_gate_time",
            )
            resolved_two_qubit_gates = _normalize_gates(
                two_qubit_gates,
                DEFAULT_TWO_QUBIT_GATES,
            )
            two_qubit_error = thermal_relaxation_error(
                resolved_t1,
                resolved_t2,
                resolved_two_time,
                excited_state_population=population,
            ).tensor(
                thermal_relaxation_error(
                    resolved_t1,
                    resolved_t2,
                    resolved_two_time,
                    excited_state_population=population,
                )
            )
            self._noise_model.add_all_qubit_quantum_error(
                two_qubit_error,
                resolved_two_qubit_gates,
            )
        else:
            resolved_two_time = None
            resolved_two_qubit_gates = []

        self.metadata["thermal_relaxation"] = {
            "t1": resolved_t1,
            "t2": resolved_t2,
            "single_qubit_gate_time": resolved_single_time,
            "two_qubit_gate_time": resolved_two_time,
            "excited_state_population": population,
            "single_qubit_gates": list(resolved_single_gates),
            "two_qubit_gates": list(resolved_two_qubit_gates),
        }
        return self

    def to_backend_noise_model(self) -> NoiseModel:
        """Return the Aer noise model for backend execution."""
        return self._noise_model

    @property
    def basis_gates(self):
        """Return basis gates introduced by this profile."""
        return list(self._noise_model.basis_gates)

    @property
    def noise_instructions(self):
        """Return instructions with configured noise."""
        return sorted(self._noise_model.noise_instructions)

    @classmethod
    def ideal(cls, name: str = "ideal") -> "NoiseProfile":
        """Return an empty noise profile."""
        return cls(name=name)

    @classmethod
    def depolarizing(
        cls,
        single_qubit_error_rate: float,
        two_qubit_error_rate: Optional[float] = None,
        single_qubit_gates: Optional[Iterable[str]] = None,
        two_qubit_gates: Optional[Iterable[str]] = None,
        name: str = "depolarizing",
    ) -> "NoiseProfile":
        """Construct a depolarizing profile."""
        return cls(name=name).add_depolarizing(
            single_qubit_error_rate=single_qubit_error_rate,
            two_qubit_error_rate=two_qubit_error_rate,
            single_qubit_gates=single_qubit_gates,
            two_qubit_gates=two_qubit_gates,
        )

    @classmethod
    def amplitude_damping(
        cls,
        damping_probability: float,
        excited_state_population: float = 0.0,
        single_qubit_gates: Optional[Iterable[str]] = None,
        two_qubit_gates: Optional[Iterable[str]] = None,
        apply_to_two_qubit_gates: bool = False,
        name: str = "amplitude_damping",
    ) -> "NoiseProfile":
        """Construct an amplitude damping profile."""
        return cls(name=name).add_amplitude_damping(
            damping_probability=damping_probability,
            excited_state_population=excited_state_population,
            single_qubit_gates=single_qubit_gates,
            two_qubit_gates=two_qubit_gates,
            apply_to_two_qubit_gates=apply_to_two_qubit_gates,
        )

    @classmethod
    def phase_damping(
        cls,
        damping_probability: float,
        single_qubit_gates: Optional[Iterable[str]] = None,
        two_qubit_gates: Optional[Iterable[str]] = None,
        apply_to_two_qubit_gates: bool = False,
        name: str = "phase_damping",
    ) -> "NoiseProfile":
        """Construct a phase damping profile."""
        return cls(name=name).add_phase_damping(
            damping_probability=damping_probability,
            single_qubit_gates=single_qubit_gates,
            two_qubit_gates=two_qubit_gates,
            apply_to_two_qubit_gates=apply_to_two_qubit_gates,
        )

    @classmethod
    def thermal_relaxation(
        cls,
        t1: float,
        t2: float,
        single_qubit_gate_time: float,
        two_qubit_gate_time: Optional[float] = None,
        excited_state_population: float = 0.0,
        single_qubit_gates: Optional[Iterable[str]] = None,
        two_qubit_gates: Optional[Iterable[str]] = None,
        name: str = "thermal_relaxation",
    ) -> "NoiseProfile":
        """Construct a thermal relaxation profile."""
        return cls(name=name).add_thermal_relaxation(
            t1=t1,
            t2=t2,
            single_qubit_gate_time=single_qubit_gate_time,
            two_qubit_gate_time=two_qubit_gate_time,
            excited_state_population=excited_state_population,
            single_qubit_gates=single_qubit_gates,
            two_qubit_gates=two_qubit_gates,
        )

    def __str__(self) -> str:
        return self.name
