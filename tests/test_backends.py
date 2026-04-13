"""Tests for the Phase 4 backend selection layer."""

import pytest
from qiskit import QuantumCircuit

import quantum_algorithm_benchmarking.utils.backend_manager as backend_manager_module
import quantum_algorithm_benchmarking.algorithms.base as base_module
from quantum_algorithm_benchmarking.benchmarks import BenchmarkCase, BenchmarkRunner
from quantum_algorithm_benchmarking.noise_models import NoiseProfile
from quantum_algorithm_benchmarking.algorithms.base import QuantumAlgorithm
from quantum_algorithm_benchmarking.utils import BackendManager, BackendRequest


def test_backend_manager_lists_available_simulators():
    manager = BackendManager()

    available = manager.list_available_backends()

    assert available["backends"]
    assert any(backend["name"] == "aer_simulator" for backend in available["backends"])


def test_backend_manager_rejects_ibm_backend_without_runtime():
    manager = BackendManager()
    monkeypatch_target = "QiskitRuntimeService"
    original_service = getattr(backend_manager_module, monkeypatch_target)
    setattr(backend_manager_module, monkeypatch_target, None)

    try:
        with pytest.raises(RuntimeError, match="qiskit-ibm-runtime"):
            manager.get_backend(BackendRequest(platform="ibm_quantum", backend_name="ibm_brisbane"))
    finally:
        setattr(backend_manager_module, monkeypatch_target, original_service)


def test_benchmark_runner_records_selected_simulator_backend():
    runner = BenchmarkRunner()
    case = BenchmarkCase(
        label="grover-simulator",
        algorithm_name="grover",
        algorithm_kwargs={"num_qubits": 2, "marked_states": ["11"]},
        shots=256,
        repetitions=1,
        backend_request=BackendRequest(platform="simulator", backend_name="aer_simulator"),
    )

    result = runner.run_case(case)

    assert result["backend_request"]["platform"] == "simulator"
    assert result["backend_details"]["name"] == "aer_simulator"
    assert result["backend_details"]["is_simulator"] is True
    assert result["runs"][0]["metrics"]["backend"] == "aer_simulator"


def test_backend_manager_uses_environment_for_ibm_runtime_service(monkeypatch):
    captured = {}

    class DummyBackend:
        simulator = False
        name = "ibm_kingston"

    class DummyService:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

        def backend(self, backend_name):
            captured["backend_name"] = backend_name
            return DummyBackend()

    monkeypatch.setenv("QISKIT_IBM_TOKEN", "test-token")
    monkeypatch.setenv("QISKIT_IBM_CHANNEL", "ibm_quantum_platform")
    monkeypatch.setenv("QISKIT_IBM_INSTANCE", "hub/group/project")
    monkeypatch.setattr(backend_manager_module, "QiskitRuntimeService", DummyService)

    manager = BackendManager()
    backend = manager.get_backend(BackendRequest(platform="ibm_quantum", backend_name="ibm_kingston"))

    assert captured["kwargs"] == {
        "channel": "ibm_quantum_platform",
        "instance": "hub/group/project",
        "token": "test-token",
    }
    assert captured["backend_name"] == "ibm_kingston"
    assert backend.name == "ibm_kingston"


def test_benchmark_runner_rejects_noise_profiles_on_hardware(monkeypatch):
    runner = BenchmarkRunner()
    case = BenchmarkCase(
        label="grover-hardware-noise",
        algorithm_name="grover",
        algorithm_kwargs={"num_qubits": 2, "marked_states": ["11"]},
        shots=128,
        repetitions=1,
        noise_profile=NoiseProfile.depolarizing(0.01, 0.02),
        backend_request=BackendRequest(platform="ibm_quantum", backend_name="ibm_kingston"),
    )

    monkeypatch.setattr(runner.backend_manager, "get_backend", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        runner.backend_manager,
        "describe_backend",
        lambda backend: {"name": "ibm_kingston", "backend_version": None, "num_qubits": 5, "is_simulator": False, "family": "IBMBackend"},
    )

    with pytest.raises(ValueError, match="Noise profiles are only supported on simulator backends."):
        runner.run_case(case)


def test_quantum_algorithm_uses_sampler_v2_for_ibm_runtime_backends(monkeypatch):
    class DummyIBMBackend:
        __module__ = "qiskit_ibm_runtime.fake_backend"
        simulator = False
        name = "ibm_kingston"

    class DummyPrimitiveRegister:
        @staticmethod
        def get_counts():
            return {"11": 64}

    class DummyPrimitiveData:
        meas = DummyPrimitiveRegister()

    class DummyPubResult:
        data = DummyPrimitiveData()

    class DummyJob:
        @staticmethod
        def result():
            return [DummyPubResult()]

        @staticmethod
        def job_id():
            return "job-123"

    captured = {}

    class DummySampler:
        def __init__(self, mode):
            captured["mode"] = mode

        def run(self, circuits, shots):
            captured["circuits"] = circuits
            captured["shots"] = shots
            return DummyJob()

    class DummyAlgorithm(QuantumAlgorithm):
        def __init__(self):
            super().__init__(name="Dummy", num_qubits=2, backend=DummyIBMBackend())

        def build_circuit(self, **kwargs):
            circuit = QuantumCircuit(2)
            circuit.h(0)
            circuit.cx(0, 1)
            circuit.measure_all()
            return circuit

        def run_algorithm(self, **kwargs):
            return {"counts": kwargs["result"].get_counts()}

    monkeypatch.setattr(base_module, "transpile", lambda circuit, backend: circuit)
    monkeypatch.setattr(base_module, "SamplerV2", DummySampler)

    algorithm = DummyAlgorithm()
    result = algorithm.run(shots=64)

    assert captured["mode"].name == "ibm_kingston"
    assert captured["shots"] == 64
    assert result["result"]["counts"] == {"11": 64}
    assert result["metrics"]["job_id"] == "job-123"


def test_create_runtime_estimator_falls_back_to_backend_mode_for_open_plan(monkeypatch):
    class DummyBackend:
        name = "ibm_kingston"

    captured = {}

    class FailingSession:
        def __init__(self, backend, max_time=None):
            raise RuntimeError("You are not authorized to run a session when using the open plan.")

    class DummyEstimator:
        def __init__(self, mode):
            captured["mode"] = mode

    monkeypatch.setattr(base_module, "Session", FailingSession)
    monkeypatch.setattr(base_module, "EstimatorV2", DummyEstimator)

    session, estimator = base_module._create_runtime_estimator(DummyBackend(), session_max_time=120)

    assert session is None
    assert isinstance(estimator, DummyEstimator)
    assert captured["mode"].name == "ibm_kingston"
