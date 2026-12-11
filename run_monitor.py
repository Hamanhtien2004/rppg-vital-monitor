"""Bấm nút ▶ (Run Python File) ở góc trên bên phải màn hình để chạy trực tiếp ứng dụng đo BPM & SpO2."""

import os
from pathlib import Path
import subprocess
import sys


def launch() -> int:
    root_dir = Path(__file__).resolve().parent
    app_dir = root_dir / "Heart_Rate_SpO2_Monitor"
    venv_python = app_dir / ".venv" / "Scripts" / "python.exe"
    main_script = app_dir / "main.py"

    python_exe = str(venv_python) if venv_python.is_file() else sys.executable
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"

    return subprocess.call(
        [python_exe, str(main_script), *sys.argv[1:]],
        cwd=str(app_dir),
        env=env,
    )


if __name__ == "__main__":
    raise SystemExit(launch())
