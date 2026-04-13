"""Run a quantum benchmarking case on a real IBM Quantum backend."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from quantum_algorithm_benchmarking.benchmarks import BenchmarkRunner
from quantum_algorithm_benchmarking.utils import BackendRequest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one benchmark algorithm on a real IBM Quantum backend.",
    )
    parser.add_argument(
        "--backend",
        default="ibm_kingston",
        help="IBM Quantum backend name.",
    )
    parser.add_argument(
        "--algorithm",
        choices=("grover", "qaoa", "vqe"),
        default="grover",
        help="Algorithm to execute.",
    )
    parser.add_argument(
        "--problem-size",
        type=int,
        default=2,
        help="Number of qubits for the default benchmark case.",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=1024,
        help="Number of shots for the hardware run.",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=1,
        help="Number of repeated hardware executions.",
    )
    parser.add_argument(
        "--channel",
        default=None,
        help="IBM Quantum runtime channel. Defaults to QISKIT_IBM_CHANNEL or saved account settings.",
    )
    parser.add_argument(
        "--instance",
        default=None,
        help="IBM Quantum instance. Defaults to QISKIT_IBM_INSTANCE or saved account settings.",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="IBM Quantum API token. Defaults to QISKIT_IBM_TOKEN or saved account settings.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output JSON path. Defaults to results/<algorithm>_<backend>.json.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    runner = BenchmarkRunner()
    case = runner.build_default_case(
        algorithm_name=args.algorithm,
        problem_size=args.problem_size,
        shots=args.shots,
        repetitions=args.repetitions,
        overrides={},
    )
    case.backend_request = BackendRequest(
        platform="ibm_quantum",
        backend_name=args.backend,
        service_channel=args.channel,
        service_instance=args.instance,
        service_token=args.token,
    )
    case.tags.append("hardware")

    if args.algorithm in {"vqe", "qaoa"}:
        print(
            "Note: VQE and QAOA in this codebase still optimize locally with statevector expectations; "
            "the hardware run samples only the final optimized circuit."
        )

    output_path = (
        Path(args.output)
        if args.output is not None
        else runner.results_dir / f"{args.algorithm}_{args.backend}.json"
    )
    result = runner.run_case(case)
    runner.save_results(result, output_path)

    print(f"Saved result to {output_path}")
    print(f"Backend: {result['backend_details']['name']}")
    print(f"Algorithm: {result['algorithm']}")
    print(f"Job ID: {result['runs'][0]['metrics'].get('job_id')}")
    print(f"Execution time mean: {result['aggregate_metrics']['execution_time']['mean']:.4f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


