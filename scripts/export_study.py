"""Execute the study notebook and export the rendered HTML copy."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "quantum_algorithm_benchmarking_study.ipynb"
EXPORT_DIR = PROJECT_ROOT / "notebooks"
EXPORT_NAME = "quantum_algorithm_benchmarking_study"


def _run(command: list[str], env: dict[str, str]) -> None:
    completed = subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=False)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def main() -> int:
    runtime_dir = PROJECT_ROOT / ".jupyter_runtime"
    data_dir = PROJECT_ROOT / ".jupyter_data"
    ipython_dir = PROJECT_ROOT / ".ipython"
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    runtime_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    ipython_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["JUPYTER_RUNTIME_DIR"] = str(runtime_dir)
    env["JUPYTER_DATA_DIR"] = str(data_dir)
    env["IPYTHONDIR"] = str(ipython_dir)
    env["JUPYTER_ALLOW_INSECURE_WRITES"] = "true"

    _run(
        [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--inplace",
            str(NOTEBOOK_PATH),
        ],
        env,
    )
    _run(
        [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "html",
            "--output-dir",
            str(EXPORT_DIR),
            "--output",
            EXPORT_NAME,
            str(NOTEBOOK_PATH),
        ],
        env,
    )
    print(f"Updated {EXPORT_DIR / (EXPORT_NAME + '.html')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


