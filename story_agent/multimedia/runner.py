"""Running external programs (Blender, FFmpeg) safely (roadmap 7.6).

A command is always a list of arguments built by this package from settings, ids and file paths; it is never a
shell string and never contains text written by a model. Every run has a timeout. On Windows the program runs
at below-normal priority; on POSIX it also gets a CPU-time limit and a maximum file size. Output is kept in a
log file in the job folder; only the exit code and the log's path go into the job record.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .common import ProcessError

MAX_LOG_BYTES = 256 * 1024
MAX_FILE_BYTES = 8 * 1024 ** 3  # POSIX only: no single output file above 8 GB


@dataclass(frozen=True)
class ProcessResult:
    returncode: int
    duration_s: float
    timed_out: bool
    log: str  # path of the log file ("" when none was written)


def _limits(timeout: float) -> dict:
    if sys.platform == "win32":
        return {"creationflags": getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)}

    def limit() -> None:  # runs in the child before the program starts
        import resource

        cpu = int(timeout) + 30
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_FILE_BYTES, MAX_FILE_BYTES))
        os.nice(5)

    return {"preexec_fn": limit}


def run_process(command: list[str], *, cwd: Path, timeout: float, log_path: Path | None = None) -> ProcessResult:
    """Run one program and wait for it, at most `timeout` seconds. Raises ProcessError on a bad command."""
    if not isinstance(command, list) or not command or not all(isinstance(a, str) for a in command):
        raise ProcessError("A command must be a non-empty list of strings (never a shell string).")
    if any("\x00" in a for a in command):
        raise ProcessError("A command argument contains a NUL character.")
    started = time.monotonic()
    timed_out = False
    try:
        done = subprocess.run(command, cwd=str(cwd), shell=False, stdin=subprocess.DEVNULL, capture_output=True,
                              timeout=timeout, check=False, **_limits(timeout))
        code, out, err = done.returncode, done.stdout or b"", done.stderr or b""
    except subprocess.TimeoutExpired as exc:
        timed_out, code = True, -1
        out, err = exc.stdout or b"", exc.stderr or b""
    except OSError as exc:
        raise ProcessError(f"Could not start {Path(command[0]).name}: {type(exc).__name__}.") from None
    log = ""
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        data = (out[-MAX_LOG_BYTES // 2:] + b"\n--- stderr ---\n" + err[-MAX_LOG_BYTES // 2:])
        log_path.write_bytes(data)
        log = str(log_path)
    return ProcessResult(returncode=code, duration_s=round(time.monotonic() - started, 3), timed_out=timed_out,
                         log=log)
