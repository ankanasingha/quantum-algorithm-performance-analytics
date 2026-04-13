"""Tests for the Phase 1 quantum algorithm implementations."""

from types import SimpleNamespace

import numpy as np
from qiskit.quantum_info import SparsePauliOp

import quantum_algorithm_benchmarking.algorithms.qaoa as qaoa_module
import quantum_algorithm_benchmarking.algorithms.vqe as vqe_module
from quantum_algorithm_benchmarking.algorithms import Grover, QAOA, VQE


def test_vqe_converges_on_single_qubit_z_hamiltonian():
    operator = SparsePauliOp.from_list([("Z", 1.0)])
    algorithm = VQE(num_qubits=1, operator=operator, ansatz_reps=1)

    result = algorithm.run(
        optimizer_options={"maxiter": 80},
        shots=512,
    )

    assert result["result"]["optimizer_success"] or result["metrics"]["optimizer_evaluations"] > 0
    assert result["result"]["optimal_energy"] < -0.95
    assert abs(sum(result["result"]["probabilities"].values()) - 1.0) < 1e-9


def test_qaoa_finds_low_energy_configuration_for_single_z_terms():
    cost_hamiltonian = SparsePauliOp.from_list([("ZI", 1.0), ("IZ", 1.0)])
    algorithm = QAOA(num_qubits=2, cost_hamiltonian=cost_hamiltonian, reps=1)

    result = algorithm.run(
        optimizer_options={"maxiter": 120},
        shots=1024,
    )

    assert result["result"]["optimizer_success"] or result["metrics"]["optimizer_evaluations"] > 0
    assert result["result"]["optimal_energy"] < -1.7
    assert result["result"]["most_likely_bitstring"] == "11"


def test_qaoa_maxcut_helper_creates_expected_hamiltonian():
    operator = QAOA.from_maxcut_graph(2, [(0, 1, 1.0)])
    expected = SparsePauliOp.from_list([("II", 0.5), ("ZZ", -0.5)]).simplify()

    assert np.allclose(operator.coeffs, expected.coeffs)
    assert operator.paulis.to_labels() == expected.paulis.to_labels()


def test_grover_amplifies_marked_state():
    algorithm = Grover(num_qubits=2, marked_states=["11"])

    result = algorithm.run(shots=1024)

    assert result["result"]["iterations"] == 1
    assert result["result"]["most_likely_bitstring"] == "11"
    assert result["result"]["success_probability"] > 0.9


def test_vqe_uses_runtime_estimator_for_ibm_backends(monkeypatch):
    class DummyIBMBackend:
        __module__ = "qiskit_ibm_runtime.fake_backend"
        simulator = False
        name = "ibm_kingston"

    class DummySession:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    class DummyEstimator:
        pass

    captured = {"estimator_calls": []}

    def fake_create_runtime_estimator(backend, session_max_time=None):
        captured["session_backend"] = backend.name
        captured["session_max_time"] = session_max_time
        session = DummySession()
        captured["session"] = session
        return session, DummyEstimator()

    def fake_evaluate_runtime_estimator(
        estimator,
        source_circuit,
        compiled_circuit,
        observable,
        parameter_values,
        precision=None,
    ):
        values = np.asarray(parameter_values, dtype=float)
        captured["estimator_calls"].append(
            {
                "precision": precision,
                "parameter_count": len(source_circuit.parameters),
                "values": values.tolist(),
            }
        )
        job_index = len(captured["estimator_calls"])
        energy = float(np.sum((values - 0.3) ** 2) - 1.0)
        return energy, SimpleNamespace(job_id=lambda: f"est-job-{job_index}")

    def fake_execute_circuit(self, circuit, backend=None, shots=1024):
        captured["measurement_shots"] = shots
        return (
            circuit,
            SimpleNamespace(get_counts=lambda: {"1": shots}),
            backend or self.backend,
            SimpleNamespace(job_id=lambda: "sample-job"),
        )

    def fake_minimize(objective, x0, method, options):
        trial_point = np.full_like(np.asarray(x0, dtype=float), 0.3)
        objective(trial_point)
        return SimpleNamespace(
            x=trial_point,
            success=True,
            message="ok",
            nit=1,
            nfev=1,
        )

    monkeypatch.setattr(
        vqe_module.VQE,
        "evaluate_energy",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("Runtime VQE path should not use exact statevector energy evaluation.")
        ),
    )
    monkeypatch.setattr(vqe_module, "_compile_for_runtime_primitives", lambda circuit, backend, optimization_level=1: circuit)
    monkeypatch.setattr(vqe_module, "_align_observable_to_circuit", lambda observable, circuit: observable)
    monkeypatch.setattr(vqe_module, "_create_runtime_estimator", fake_create_runtime_estimator)
    monkeypatch.setattr(vqe_module, "_evaluate_runtime_estimator", fake_evaluate_runtime_estimator)
    monkeypatch.setattr(vqe_module.VQE, "_execute_circuit", fake_execute_circuit)
    monkeypatch.setattr(vqe_module, "minimize", fake_minimize)

    algorithm = VQE(
        num_qubits=1,
        operator=SparsePauliOp.from_list([("Z", 1.0)]),
        ansatz_reps=1,
        backend=DummyIBMBackend(),
    )
    result = algorithm.run(
        shots=64,
        estimator_precision=0.05,
        hardware_session_max_time=300,
    )

    assert result["metrics"]["optimization_mode"] == "runtime_estimator_v2"
    assert result["metrics"]["job_id"] == "sample-job"
    assert result["metrics"]["optimization_job_id"] == "est-job-2"
    assert result["result"]["probabilities"] == {"1": 1.0}
    assert result["result"]["most_likely_bitstring"] == "1"
    assert len(captured["estimator_calls"]) == 2
    assert captured["estimator_calls"][0]["precision"] == 0.05
    assert captured["session_backend"] == "ibm_kingston"
    assert captured["session_max_time"] == 300
    assert captured["session"].closed is True


def test_qaoa_uses_runtime_estimator_for_ibm_backends(monkeypatch):
    class DummyIBMBackend:
        __module__ = "qiskit_ibm_runtime.fake_backend"
        simulator = False
        name = "ibm_kingston"

    class DummySession:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    class DummyEstimator:
        pass

    captured = {"estimator_calls": []}

    def fake_create_runtime_estimator(backend, session_max_time=None):
        captured["session_backend"] = backend.name
        captured["session_max_time"] = session_max_time
        session = DummySession()
        captured["session"] = session
        return session, DummyEstimator()

    def fake_evaluate_runtime_estimator(
        estimator,
        source_circuit,
        compiled_circuit,
        observable,
        parameter_values,
        precision=None,
    ):
        values = np.asarray(parameter_values, dtype=float)
        captured["estimator_calls"].append(
            {
                "precision": precision,
                "parameter_count": len(source_circuit.parameters),
                "values": values.tolist(),
            }
        )
        job_index = len(captured["estimator_calls"])
        energy = float(2.0 - np.sum((values - 0.2) ** 2))
        return energy, SimpleNamespace(job_id=lambda: f"qaoa-job-{job_index}")

    def fake_execute_circuit(self, circuit, backend=None, shots=1024):
        captured["measurement_shots"] = shots
        return (
            circuit,
            SimpleNamespace(get_counts=lambda: {"11": shots}),
            backend or self.backend,
            SimpleNamespace(job_id=lambda: "qaoa-sample-job"),
        )

    def fake_minimize(objective, x0, method, options):
        trial_point = np.full_like(np.asarray(x0, dtype=float), 0.2)
        objective(trial_point)
        return SimpleNamespace(
            x=trial_point,
            success=True,
            message="ok",
            nit=1,
            nfev=1,
        )

    monkeypatch.setattr(
        qaoa_module.QAOA,
        "evaluate_energy",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("Runtime QAOA path should not use exact statevector energy evaluation.")
        ),
    )
    monkeypatch.setattr(qaoa_module, "_compile_for_runtime_primitives", lambda circuit, backend, optimization_level=1: circuit)
    monkeypatch.setattr(qaoa_module, "_align_observable_to_circuit", lambda observable, circuit: observable)
    monkeypatch.setattr(qaoa_module, "_create_runtime_estimator", fake_create_runtime_estimator)
    monkeypatch.setattr(qaoa_module, "_evaluate_runtime_estimator", fake_evaluate_runtime_estimator)
    monkeypatch.setattr(qaoa_module.QAOA, "_execute_circuit", fake_execute_circuit)
    monkeypatch.setattr(qaoa_module, "minimize", fake_minimize)

    algorithm = QAOA(
        num_qubits=2,
        cost_hamiltonian=SparsePauliOp.from_list([("ZI", 1.0), ("IZ", 1.0)]),
        reps=1,
        backend=DummyIBMBackend(),
    )
    result = algorithm.run(
        shots=64,
        estimator_precision=0.02,
        objective_sense="maximize",
        hardware_session_max_time="10m",
    )

    assert result["metrics"]["optimization_mode"] == "runtime_estimator_v2"
    assert result["metrics"]["job_id"] == "qaoa-sample-job"
    assert result["metrics"]["optimization_job_id"] == "qaoa-job-2"
    assert result["result"]["probabilities"] == {"11": 1.0}
    assert result["result"]["most_likely_bitstring"] == "11"
    assert result["result"]["optimal_objective"] == -result["result"]["optimal_energy"]
    assert len(captured["estimator_calls"]) == 2
    assert captured["estimator_calls"][0]["precision"] == 0.02
    assert captured["session_backend"] == "ibm_kingston"
    assert captured["session_max_time"] == "10m"
    assert captured["session"].closed is True
