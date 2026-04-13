"""Base class for quantum algorithms in QAPA."""

from abc import ABC, abstractmethod
import time
from typing import Any, Dict, Optional, Tuple

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

try:
    from qiskit.providers import Backend
except ImportError:  # pragma: no cover
    Backend = Any  # type: ignore[misc,assignment]

try:
    from qiskit_aer import AerSimulator
except ImportError:  # pragma: no cover
    AerSimulator = None

try:
    from qiskit.providers.basic_provider import BasicSimulator
except ImportError:  # pragma: no cover
    BasicSimulator = None

try:
    from qiskit_ibm_runtime import EstimatorV2, SamplerV2, Session
except ImportError:  # pragma: no cover
    EstimatorV2 = None
    SamplerV2 = None
    Session = None


def _build_default_backend():
    """Create a simulator backend compatible with the installed Qiskit stack."""
    if AerSimulator is not None:
        return AerSimulator()
    if BasicSimulator is not None:
        return BasicSimulator()
    raise RuntimeError("No compatible simulator backend is available.")


def _backend_name(backend: Any) -> str:
    """Return a readable backend name."""
    name = getattr(backend, "name", None)
    if callable(name):
        return str(name())
    if name is not None:
        return str(name)
    return backend.__class__.__name__


def _is_ibm_runtime_backend(backend: Any) -> bool:
    """Detect Qiskit Runtime IBM backends that require primitives."""
    return backend.__class__.__module__.startswith("qiskit_ibm_runtime")


def _backend_is_simulator(backend: Any) -> bool:
    """Detect whether a backend is a simulator backend."""
    is_simulator = getattr(backend, "simulator", None)
    if is_simulator is None and hasattr(backend, "configuration"):
        try:
            is_simulator = getattr(backend.configuration(), "simulator", False)
        except Exception:  # pragma: no cover
            is_simulator = False
    return bool(is_simulator)


def _job_id(job: Any) -> Optional[str]:
    """Return the backend job identifier when available."""
    if hasattr(job, "job_id"):
        candidate = job.job_id
        if callable(candidate):
            return str(candidate())
        return str(candidate)
    return None


def _compile_for_runtime_primitives(
    circuit: QuantumCircuit,
    backend: Any,
    optimization_level: int = 1,
) -> QuantumCircuit:
    """Compile a circuit for use with Runtime primitives on IBM backends."""
    pass_manager = generate_preset_pass_manager(
        backend=backend,
        optimization_level=optimization_level,
    )
    return pass_manager.run(circuit)


def _align_observable_to_circuit(
    observable: SparsePauliOp,
    compiled_circuit: QuantumCircuit,
) -> SparsePauliOp:
    """Map an observable onto a transpiled circuit layout when available."""
    layout = getattr(compiled_circuit, "layout", None)
    if layout is None:
        return observable
    return observable.apply_layout(layout)


def _create_runtime_estimator(
    backend: Any,
    session_max_time: Optional[int | str] = None,
):
    """Create a Runtime EstimatorV2 inside a session."""
    if EstimatorV2 is None or Session is None:
        raise RuntimeError(
            "IBM hardware optimization requires qiskit-ibm-runtime EstimatorV2 and Session support."
        )
    try:
        session = Session(backend=backend, max_time=session_max_time)
    except Exception as exc:
        message = str(exc).lower()
        if "open plan" in message and "not authorized to run a session" in message:
            return None, EstimatorV2(mode=backend)
        raise

    estimator = EstimatorV2(mode=session)
    return session, estimator


def _parameter_values_for_runtime(
    source_circuit: QuantumCircuit,
    compiled_circuit: QuantumCircuit,
    parameter_values: Any,
) -> list[float]:
    """Reorder parameter values to match a transpiled circuit parameter order."""
    values = list(parameter_values)
    source_parameter_names = [parameter.name for parameter in source_circuit.parameters]
    compiled_parameter_names = [parameter.name for parameter in compiled_circuit.parameters]

    if len(source_parameter_names) != len(values):
        raise ValueError(
            f"Expected {len(source_parameter_names)} parameter values, received {len(values)}."
        )
    if sorted(source_parameter_names) != sorted(compiled_parameter_names):
        raise ValueError("Compiled circuit parameters do not match the source circuit parameters.")

    values_by_name = dict(zip(source_parameter_names, values))
    return [float(values_by_name[name]) for name in compiled_parameter_names]


def _extract_runtime_expectation(primitive_result: Any) -> float:
    """Extract a scalar expectation value from an EstimatorV2 result."""
    pub_result = primitive_result[0]
    expectation_values = getattr(pub_result.data, "evs")

    if hasattr(expectation_values, "reshape"):
        scalar_value = expectation_values.reshape(-1)[0]
    elif isinstance(expectation_values, (list, tuple)):
        if not expectation_values:
            raise ValueError("EstimatorV2 returned no expectation values.")
        scalar_value = expectation_values[0]
    else:
        scalar_value = expectation_values

    if hasattr(scalar_value, "item"):
        scalar_value = scalar_value.item()
    return float(scalar_value)


def _evaluate_runtime_estimator(
    estimator: Any,
    source_circuit: QuantumCircuit,
    compiled_circuit: QuantumCircuit,
    observable: SparsePauliOp,
    parameter_values: Any,
    precision: Optional[float] = None,
) -> tuple[float, Any]:
    """Evaluate an observable with EstimatorV2 for one parameter vector."""
    runtime_parameter_values = _parameter_values_for_runtime(
        source_circuit=source_circuit,
        compiled_circuit=compiled_circuit,
        parameter_values=parameter_values,
    )
    run_kwargs: Dict[str, Any] = {}
    if precision is not None:
        run_kwargs["precision"] = precision

    job = estimator.run(
        [(compiled_circuit, observable, runtime_parameter_values)],
        **run_kwargs,
    )
    return _extract_runtime_expectation(job.result()), job


class _SamplerResultAdapter:
    """Wrap SamplerV2 results with a minimal Result-like interface."""

    def __init__(self, primitive_result: Any, classical_register_name: str):
        self._primitive_result = primitive_result
        self._classical_register_name = classical_register_name

    def get_counts(self) -> Dict[str, int]:
        pub_result = self._primitive_result[0]
        register_data = getattr(pub_result.data, self._classical_register_name)
        return dict(register_data.get_counts())


class QuantumAlgorithm(ABC):
    """Base class for all algorithms in the benchmarking suite."""

    def __init__(self, name: str, num_qubits: int, backend: Optional[Backend] = None):
        if num_qubits <= 0:
            raise ValueError("num_qubits must be positive.")
        self.name = name
        self.num_qubits = num_qubits
        self.backend = backend or _build_default_backend()
        self.noise_model = None
        self.metrics: Dict[str, Any] = {}

    @abstractmethod
    def build_circuit(self, **kwargs) -> QuantumCircuit:
        """Build the circuit for the algorithm."""

    @abstractmethod
    def run_algorithm(self, **kwargs) -> Dict[str, Any]:
        """Run algorithm-specific post-processing."""

    def _prepare_circuit(self, circuit: QuantumCircuit) -> QuantumCircuit:
        """Apply circuit-level noise transforms when available."""
        if self.noise_model is not None and hasattr(self.noise_model, "apply"):
            return self.noise_model.apply(circuit)
        return circuit

    def _execute_circuit(
        self,
        circuit: QuantumCircuit,
        backend: Optional[Backend] = None,
        shots: int = 1024,
    ) -> Tuple[QuantumCircuit, Any, Any, Any]:
        """Transpile and execute a circuit on the configured backend."""
        backend_to_use = backend or self.backend
        prepared_circuit = self._prepare_circuit(circuit)
        compiled_circuit = transpile(prepared_circuit, backend_to_use)

        run_kwargs: Dict[str, Any] = {"shots": shots}
        backend_noise_model = None
        if self.noise_model is not None:
            if hasattr(self.noise_model, "to_backend_noise_model"):
                backend_noise_model = self.noise_model.to_backend_noise_model()
            elif not hasattr(self.noise_model, "apply"):
                backend_noise_model = self.noise_model

        if backend_noise_model is not None:
            if not _backend_is_simulator(backend_to_use):
                raise ValueError("Noise models can only be attached to simulator backends.")
            run_kwargs["noise_model"] = backend_noise_model

        if _is_ibm_runtime_backend(backend_to_use):
            if SamplerV2 is None:
                raise RuntimeError(
                    "IBM hardware execution requires qiskit-ibm-runtime SamplerV2 support."
                )
            if not compiled_circuit.cregs:
                raise ValueError("IBM hardware execution requires a measured circuit with a classical register.")
            register_name = compiled_circuit.cregs[0].name
            sampler = SamplerV2(mode=backend_to_use)
            job = sampler.run([compiled_circuit], shots=shots)
            primitive_result = job.result()
            return (
                compiled_circuit,
                _SamplerResultAdapter(primitive_result, register_name),
                backend_to_use,
                job,
            )

        job = backend_to_use.run(compiled_circuit, **run_kwargs)
        return compiled_circuit, job.result(), backend_to_use, job

    def run(
        self,
        backend: Optional[Backend] = None,
        shots: int = 1024,
        **kwargs,
    ) -> Dict[str, Any]:
        """Run the algorithm on the specified backend with metrics collection."""
        start_time = time.perf_counter()

        circuit = self.build_circuit(**kwargs)
        compiled_circuit, result, execution_backend, job = self._execute_circuit(
            circuit,
            backend=backend or self.backend,
            shots=shots,
        )
        algorithm_result = self.run_algorithm(
            result=result,
            circuit=compiled_circuit,
            shots=shots,
            **kwargs,
        )

        execution_time = time.perf_counter() - start_time
        self.metrics = {
            "execution_time": execution_time,
            "shots": shots,
            "backend": _backend_name(execution_backend),
            "job_id": _job_id(job),
            "noise_model": str(self.noise_model) if self.noise_model else None,
            "circuit_depth": compiled_circuit.depth(),
            "circuit_size": compiled_circuit.size(),
            **algorithm_result.get("metrics", {}),
        }

        return {
            "algorithm": self.name,
            "result": algorithm_result,
            "metrics": self.metrics,
            "circuit": circuit,
            "compiled_circuit": compiled_circuit,
        }

    def set_noise_model(self, noise_model):
        """Set a noise model for execution."""
        self.noise_model = noise_model

    def get_metrics(self) -> Dict[str, Any]:
        """Get collected performance metrics."""
        return self.metrics.copy()

    def reset_metrics(self):
        """Reset collected metrics."""
        self.metrics = {}
