"""The voice cloning subprocess must never outlive the studio or hang on shutdown."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

import pytest
from studio_core.errors import StudioError
from studio_voice import clone as clone_module
from studio_voice.clone import CloneEngine
from studio_voice.library import VoiceLibrary

_REAL_POPEN = subprocess.Popen


def _install_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: str
) -> list[subprocess.Popen[str]]:
    worker = tmp_path / "fake_worker.py"
    worker.write_text(script, encoding="utf-8")
    started: list[subprocess.Popen[str]] = []

    def fake_popen(command: list[str], **kwargs: Any) -> subprocess.Popen[str]:
        assert command[0] == "uv"
        process: subprocess.Popen[str] = _REAL_POPEN([sys.executable, "-u", str(worker)], **kwargs)
        started.append(process)
        return process

    monkeypatch.setattr(clone_module.shutil, "which", lambda _: "/usr/bin/uv")
    monkeypatch.setattr(clone_module.subprocess, "Popen", fake_popen)
    return started


def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_until(condition: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return condition()


def _kill_leftover(*pids: int) -> None:
    for pid in pids:
        with suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGKILL)


def test_close_stops_the_whole_worker_process_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    child_file = tmp_path / "child.pid"
    # Simulates `uv run` spawning Python and exiting on SIGTERM without forwarding it.
    script = f"""
import json, pathlib, signal, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
pathlib.Path({str(child_file)!r}).write_text(str(child.pid))
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
for _ in sys.stdin:
    print(json.dumps({{}}), flush=True)
"""
    _install_worker(tmp_path, monkeypatch, script)
    engine = CloneEngine(VoiceLibrary(tmp_path / "voices"))
    child_pid: int | None = None
    try:
        engine._ask({"text": "hello"})
        child_pid = int(child_file.read_text())
        assert _pid_is_alive(child_pid)
        engine.close()
        assert _wait_until(lambda: not _pid_is_alive(child_pid), timeout=3.0)
    finally:
        if child_pid is not None:
            _kill_leftover(child_pid)


@pytest.mark.parametrize("parent_exits", [False, True], ids=["parent-ignores", "parent-exits"])
def test_close_force_kills_a_worker_that_ignores_sigterm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parent_exits: bool
) -> None:
    monkeypatch.setattr(clone_module, "_STOP_TIMEOUT_SECONDS", 0.3)
    child_file = tmp_path / "stubborn-child.pid"
    parent_sigterm = (
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))"
        if parent_exits
        else "signal.signal(signal.SIGTERM, signal.SIG_IGN)"
    )
    script = f"""
import json, pathlib, signal, subprocess, sys, time
{parent_sigterm}
child_code = "import signal, time; signal.signal(15, signal.SIG_IGN); time.sleep(120)"
child = subprocess.Popen([sys.executable, "-c", child_code])
pathlib.Path({str(child_file)!r}).write_text(str(child.pid))
for _ in sys.stdin:
    print(json.dumps({{}}), flush=True)
time.sleep(120)
"""
    started = _install_worker(tmp_path, monkeypatch, script)
    engine = CloneEngine(VoiceLibrary(tmp_path / "voices"))
    child_pid: int | None = None
    try:
        engine._ask({"text": "hello"})
        child_pid = int(child_file.read_text())
        assert _pid_is_alive(child_pid)
        engine.close()
        assert started[0].poll() is not None
        assert _wait_until(lambda: not _pid_is_alive(child_pid), timeout=3.0)
    finally:
        if started and started[0].poll() is None:
            started[0].kill()
            started[0].wait()
        if child_pid is not None:
            _kill_leftover(child_pid)


def test_non_json_reply_raises_studio_error_and_stops_the_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = """
import sys
for _ in sys.stdin:
    print("downloading weights...", flush=True)
"""
    started = _install_worker(tmp_path, monkeypatch, script)
    engine = CloneEngine(VoiceLibrary(tmp_path / "voices"))
    try:
        with pytest.raises(StudioError, match="unexpected"):
            engine._ask({"text": "hello"})
        assert _wait_until(lambda: started[0].poll() is not None, timeout=3.0)
    finally:
        if started and started[0].poll() is None:
            started[0].kill()
            started[0].wait()


def test_worker_dying_between_requests_or_closing_stdout_is_cleaned_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # First run answers once, spawns a child and exits; second run cleans up that group first.
    marker = tmp_path / "seen"
    orphan_file = tmp_path / "orphan.pid"
    script = f"""
import json, pathlib, subprocess, sys
flag = pathlib.Path({str(marker)!r})
for _ in sys.stdin:
    if not flag.exists():
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        pathlib.Path({str(orphan_file)!r}).write_text(str(child.pid))
        flag.write_text("1")
        print(json.dumps({{}}), flush=True)
        break
    print(json.dumps({{}}), flush=True)
"""
    started = _install_worker(tmp_path, monkeypatch, script)
    engine = CloneEngine(VoiceLibrary(tmp_path / "voices"))
    orphan_pid: int | None = None
    try:
        engine._ask({"text": "first"})
        orphan_pid = int(orphan_file.read_text())
        assert _wait_until(lambda: started[0].poll() is not None, timeout=3.0)
        assert _pid_is_alive(orphan_pid)
        engine._ask({"text": "second"})
        assert len(started) == 2
        assert started[1].pid != started[0].pid
        assert started[0].stdin is not None and started[0].stdin.closed
        assert started[0].stdout is not None and started[0].stdout.closed
        assert _wait_until(lambda: not _pid_is_alive(orphan_pid), timeout=3.0)
    finally:
        engine.close()
        if orphan_pid is not None:
            _kill_leftover(orphan_pid)

    # A worker that closes stdout without exiting must still be terminated on EOF.
    silent = """
import os, sys, time
sys.stdin.readline()
os.close(1)
time.sleep(120)
"""
    lingering = _install_worker(tmp_path, monkeypatch, silent)
    engine2 = CloneEngine(VoiceLibrary(tmp_path / "voices"))
    try:
        with pytest.raises(StudioError, match="stopped unexpectedly"):
            engine2._ask({"text": "hello"})
        assert _wait_until(lambda: lingering[0].poll() is not None, timeout=3.0)
    finally:
        if lingering and lingering[0].poll() is None:
            lingering[0].kill()
            lingering[0].wait()


def test_close_interrupts_a_request_in_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started_flag = tmp_path / "working"
    script = f"""
import pathlib, sys, time
sys.stdin.readline()
pathlib.Path({str(started_flag)!r}).write_text("1")
time.sleep(120)
"""
    started = _install_worker(tmp_path, monkeypatch, script)
    engine = CloneEngine(VoiceLibrary(tmp_path / "voices"))
    caught: list[Exception] = []

    def ask() -> None:
        try:
            engine._ask({"text": "hello"})
        except Exception as error:
            caught.append(error)

    worker_thread = threading.Thread(target=ask, daemon=True)
    closing_thread = threading.Thread(target=engine.close, daemon=True)
    try:
        worker_thread.start()
        assert _wait_until(started_flag.exists, timeout=5.0)
        closing_thread.start()
        closing_thread.join(timeout=3.0)
        assert not closing_thread.is_alive()
        worker_thread.join(timeout=3.0)
        assert not worker_thread.is_alive()
        assert caught and isinstance(caught[0], StudioError)
        assert started[0].poll() is not None
    finally:
        if started and started[0].poll() is None:
            started[0].kill()
            started[0].wait()


def test_unload_waits_for_a_request_in_progress_then_stops_the_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started_flag = tmp_path / "working"
    release_flag = tmp_path / "release"
    script = f"""
import json, pathlib, sys, time
started = pathlib.Path({str(started_flag)!r})
release = pathlib.Path({str(release_flag)!r})
for _ in sys.stdin:
    if not started.exists():
        started.write_text("1")
        while not release.exists():
            time.sleep(0.02)
    print(json.dumps({{}}), flush=True)
"""
    started = _install_worker(tmp_path, monkeypatch, script)
    engine = CloneEngine(VoiceLibrary(tmp_path / "voices"))
    caught: list[Exception] = []

    def ask() -> None:
        try:
            engine._ask({"text": "first"})
        except Exception as error:
            caught.append(error)

    worker_thread = threading.Thread(target=ask, daemon=True)
    unload_thread = threading.Thread(target=engine.unload, daemon=True)
    try:
        worker_thread.start()
        assert _wait_until(started_flag.exists, timeout=5.0)
        unload_thread.start()
        time.sleep(0.1)
        assert unload_thread.is_alive()
        assert started[0].poll() is None

        release_flag.write_text("1")
        worker_thread.join(timeout=5.0)
        unload_thread.join(timeout=5.0)
        assert not worker_thread.is_alive()
        assert not unload_thread.is_alive()
        assert not caught
        assert started[0].poll() is not None

        engine._ask({"text": "second"})
        assert len(started) == 2
        assert started[1].poll() is None
    finally:
        release_flag.write_text("1")
        engine.close()
        for process in started:
            if process.poll() is None:
                process.kill()
                process.wait()


def test_ask_after_close_does_not_start_a_new_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = _install_worker(
        tmp_path,
        monkeypatch,
        "import json, sys\nfor _ in sys.stdin:\n    print(json.dumps({}), flush=True)\n",
    )
    engine = CloneEngine(VoiceLibrary(tmp_path / "voices"))
    engine.close()
    with pytest.raises(StudioError, match="stopped"):
        engine._ask({"text": "late"})
    assert started == []
