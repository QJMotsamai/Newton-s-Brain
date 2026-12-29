"""Run simulation code in a subprocess with a timeout and resource limits.

This is NOT a full security sandbox. The regex blocklist stops obvious escapes only.
For untrusted input, run the server on an isolated host with no network access.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

MAX_CODE_CHARS = 20000
MAX_OUTPUT_CHARS = 10000
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_TIMEOUT = 30

_BLOCKED = re.compile(
    r"\b(?:import|from)\s+(?:os|sys|subprocess|socket|shutil|ctypes|pathlib|importlib|builtins|"
    r"urllib|http|requests|multiprocessing|signal)\b"
    r"|__import__|__subclasses__|__globals__|__builtins__"
    r"|\bopen\s*\(|\beval\s*\(|\bexec\s*\(|\bcompile\s*\("
)


def _trim(text: Any) -> str:
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    return text[:MAX_OUTPUT_CHARS]


def _limits() -> None:  # runs in the child process before exec (POSIX only)
    import resource

    cpu = MAX_TIMEOUT + 5
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_FILE_BYTES, MAX_FILE_BYTES))


def run_simulation(code: str, timeout_seconds: int = 10) -> dict[str, Any]:
    """Execute a Python simulation script and return its stdout and stderr."""
    if not isinstance(code, str) or not code.strip():
        return {"status": "error", "message": "code must be a non-empty string"}
    if len(code) > MAX_CODE_CHARS:
        return {"status": "rejected", "message": f"code longer than {MAX_CODE_CHARS} characters"}
    blocked = _BLOCKED.search(code)
    if blocked:
        return {
            "status": "rejected",
            "message": f"blocked construct {blocked.group(0)!r}. Simulations may use pure Python and NumPy only.",
        }

    timeout = max(1, min(int(timeout_seconds), MAX_TIMEOUT))
    with tempfile.TemporaryDirectory(prefix="newton_sim_") as tmp:
        script = Path(tmp) / "simulation.py"
        script.write_text(code, encoding="utf-8")
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONHASHSEED": "0", "HOME": tmp}
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script)],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
                preexec_fn=_limits if os.name == "posix" else None,
            )
        except subprocess.TimeoutExpired as exc:
            return {"status": "timeout", "timeout_seconds": timeout,
                    "stdout": _trim(exc.stdout), "stderr": _trim(exc.stderr)}

    return {
        "status": "completed" if proc.returncode == 0 else "error",
        "returncode": proc.returncode,
        "stdout": _trim(proc.stdout),
        "stderr": _trim(proc.stderr),
    }
