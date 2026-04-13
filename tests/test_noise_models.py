"""Tests for the Phase 2 noise model implementation."""

import pytest

from quantum_algorithm_benchmarking.algorithms import Grover
from quantum_algorithm_benchmarking.noise_models import NoiseProfile


def test_depolarizing_profile_exposes_configured_noise_surface():
    profile = NoiseProfile.depolarizing(
        single_qubit_error_rate=0.1,
        two_qubit_error_rate=0.2,
        single_qubit_gates=["h"],
        two_qubit_gates=["cx"],
    )

    assert profile.noise_instructions == ["cx", "h"]
    assert "cx" in profile.basis_gates
    assert profile.metadata["depolarizing"]["single_qubit_error_rate"] == 0.1
    assert profile.metadata["depolarizing"]["two_qubit_error_rate"] == 0.2


def test_amplitude_and_phase_damping_profiles_can_be_composed():
    profile = NoiseProfile(name="relaxation_chain")
    profile.add_amplitude_damping(0.15, single_qubit_gates=["h"])
    profile.add_phase_damping(0.2, single_qubit_gates=["h", "x"])

    assert profile.noise_instructions == ["h", "x"]
    assert profile.metadata["amplitude_damping"]["damping_probability"] == 0.15
    assert profile.metadata["phase_damping"]["damping_probability"] == 0.2


def test_thermal_relaxation_rejects_invalid_coherence_times():
    with pytest.raises(ValueError, match="t2 must be less than or equal to 2 \\* t1"):
        NoiseProfile.thermal_relaxation(
            t1=10.0,
            t2=25.0,
            single_qubit_gate_time=0.1,
        )


def test_noise_profile_integrates_with_algorithm_execution():
    ideal_algorithm = Grover(num_qubits=2, marked_states=["11"])
    ideal_result = ideal_algorithm.run(shots=2048)

    noisy_algorithm = Grover(num_qubits=2, marked_states=["11"])
    noisy_algorithm.set_noise_model(
        NoiseProfile.depolarizing(
            single_qubit_error_rate=0.3,
            two_qubit_error_rate=0.3,
            single_qubit_gates=["h", "x"],
            two_qubit_gates=["cx"],
        )
    )
    noisy_result = noisy_algorithm.run(shots=2048)

    assert ideal_result["result"]["success_probability"] > 0.95
    assert noisy_result["result"]["success_probability"] < 0.75
    assert noisy_result["metrics"]["noise_model"] == "depolarizing"
