"""Backend selection and metadata helpers for simulator and hardware execution."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from typing import Any, Dict, Optional

try:
    from qiskit_aer import AerSimulator
except ImportError:  # pragma: no cover
    AerSimulator = None

try:
    from qiskit.providers.basic_provider import BasicSimulator
except ImportError:  # pragma: no cover
    BasicSimulator = None

try:
    from qiskit_ibm_runtime import QiskitRuntimeService
except ImportError:  # pragma: no cover
    QiskitRuntimeService = None


@dataclass
class BackendRequest:
    """Normalized backend selection input."""

    platform: str = "simulator"
    backend_name: Optional[str] = None
    num_qubits: Optional[int] = None
    seed: Optional[int] = 1234
    service_channel: Optional[str] = None
    service_instance: Optional[str] = None
    service_token: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


class BackendManager:
    """Resolve backends for simulator and IBM Quantum execution."""

    def __init__(self, default_seed: Optional[int] = 1234):
        self.default_seed = default_seed

    def get_backend(self, request: Any = None, num_qubits: Optional[int] = None):
        """Resolve a backend from a request object, dict, string, or backend instance."""
        if request is None:
            return self._create_simulator_backend(seed=self.default_seed)

        if hasattr(request, "run"):
            return request

        normalized_request = self._normalize_request(request, num_qubits=num_qubits)
        platform = normalized_request.platform.lower()

        if platform in {"simulator", "aer_simulator", "basic_simulator"}:
            return self._create_simulator_backend(
                backend_name=normalized_request.backend_name or platform,
                seed=normalized_request.seed,
            )

        if platform in {"ibm_quantum", "ibm"}:
            if not normalized_request.backend_name:
                raise ValueError("backend_name is required for IBM Quantum backends.")
            return self._create_ibm_backend(normalized_request)

        raise ValueError(f"Unsupported backend platform: {normalized_request.platform}")

    def describe_backend(self, backend: Any) -> Dict[str, Any]:
        """Return structured backend metadata."""
        is_simulator = getattr(backend, "simulator", None)
        if is_simulator is None and hasattr(backend, "configuration"):
            try:
                is_simulator = getattr(backend.configuration(), "simulator", False)
            except Exception:  # pragma: no cover
                is_simulator = False

        description = {
            "name": self._backend_name(backend),
            "backend_version": getattr(backend, "backend_version", None),
            "num_qubits": getattr(backend, "num_qubits", None),
            "is_simulator": bool(is_simulator),
            "family": backend.__class__.__name__,
        }

        operation_names = getattr(backend, "operation_names", None)
        if operation_names is not None:
            description["operation_names"] = sorted(operation_names)

        coupling_map = getattr(backend, "coupling_map", None)
        if coupling_map is not None:
            try:
                edge_list = coupling_map.get_edges()
            except AttributeError:
                edge_list = coupling_map
            description["coupling_map"] = [list(edge) for edge in edge_list]

        return description

    def list_available_backends(
        self,
        include_ibm: bool = False,
    ) -> Dict[str, Any]:
        """List backends available through the current environment."""
        backends = []
        for backend_name in ("aer_simulator", "basic_simulator"):
            try:
                backend = self.get_backend(backend_name)
            except Exception:
                continue
            backends.append(self.describe_backend(backend))

        if include_ibm and QiskitRuntimeService is not None:
            try:
                service = self._load_runtime_service()
                for backend in service.backends():
                    backends.append(self.describe_backend(backend))
            except Exception:  # pragma: no cover - depends on local IBM account state
                pass

        return {"backends": backends}

    def _normalize_request(
        self,
        request: Any,
        num_qubits: Optional[int] = None,
    ) -> BackendRequest:
        if isinstance(request, BackendRequest):
            if request.num_qubits is None and num_qubits is not None:
                request = BackendRequest(**{**asdict(request), "num_qubits": num_qubits})
            return request

        if isinstance(request, str):
            lowered = request.lower()
            if lowered in {"simulator", "aer_simulator", "basic_simulator"}:
                return BackendRequest(platform=lowered, num_qubits=num_qubits, seed=self.default_seed)
            if lowered.startswith("ibm:"):
                return BackendRequest(
                    platform="ibm_quantum",
                    backend_name=request.split(":", 1)[1],
                    num_qubits=num_qubits,
                )
            raise ValueError(f"Unsupported backend request string: {request}")

        if isinstance(request, dict):
            payload = dict(request)
            payload.setdefault("num_qubits", num_qubits)
            payload.setdefault("seed", self.default_seed)
            return BackendRequest(**payload)

        raise TypeError("request must be a backend object, BackendRequest, dict, string, or None.")

    @staticmethod
    def _normalize_service_channel(channel: Optional[str]) -> Optional[str]:
        """Map legacy IBM channel names to the current runtime API values."""
        if channel is None:
            return None
        if channel == "ibm_quantum":
            return "ibm_quantum_platform"
        return channel

    def _create_simulator_backend(
        self,
        backend_name: str = "aer_simulator",
        seed: Optional[int] = None,
    ):
        resolved_seed = self.default_seed if seed is None else seed
        if backend_name in {"simulator", "aer_simulator"}:
            if AerSimulator is not None:
                kwargs = {"seed_simulator": resolved_seed} if resolved_seed is not None else {}
                return AerSimulator(**kwargs)
        if backend_name == "basic_simulator":
            if BasicSimulator is not None:
                return BasicSimulator()
        raise RuntimeError(f"Backend '{backend_name}' is not available in this environment.")

    @staticmethod
    def _create_ibm_backend(request: BackendRequest):
        if QiskitRuntimeService is None:
            raise RuntimeError(
                "IBM Quantum runtime support is not installed. Install qiskit-ibm-runtime to use hardware backends."
            )
        service = BackendManager._load_runtime_service(request)
        try:
            return service.backend(request.backend_name)
        except Exception as exc:  # pragma: no cover - depends on account state and remote API
            raise RuntimeError(
                f"Unable to resolve IBM Quantum backend '{request.backend_name}'. "
                "Check the backend name, account access, and service instance."
            ) from exc

    @staticmethod
    def _load_runtime_service(request: Optional[BackendRequest] = None):
        service_kwargs: Dict[str, Any] = {}
        service_channel = (
            request.service_channel
            if request is not None and request.service_channel is not None
            else os.getenv("QISKIT_IBM_CHANNEL")
        )
        service_instance = (
            request.service_instance
            if request is not None and request.service_instance is not None
            else os.getenv("QISKIT_IBM_INSTANCE")
        )
        service_token = (
            request.service_token
            if request is not None and request.service_token is not None
            else os.getenv("QISKIT_IBM_TOKEN")
        )

        service_channel = BackendManager._normalize_service_channel(service_channel)

        if service_token is not None and service_channel is None:
            service_channel = "ibm_quantum_platform"

        if service_channel is not None:
            service_kwargs["channel"] = service_channel
        if service_instance is not None:
            service_kwargs["instance"] = service_instance
        if service_token is not None:
            service_kwargs["token"] = service_token

        try:
            return QiskitRuntimeService(**service_kwargs)
        except Exception as exc:  # pragma: no cover - depends on local account configuration
            raise RuntimeError(
                "Unable to initialize IBM Quantum runtime service. "
                "Configure a saved IBM Quantum account or set QISKIT_IBM_TOKEN and, if required, "
                "QISKIT_IBM_CHANNEL / QISKIT_IBM_INSTANCE."
            ) from exc

    @staticmethod
    def _backend_name(backend: Any) -> str:
        name = getattr(backend, "name", None)
        if callable(name):
            return str(name())
        if name is not None:
            return str(name)
        return backend.__class__.__name__
