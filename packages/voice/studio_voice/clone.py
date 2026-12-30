"""Qwen3-TTS voice cloning, on this machine only.

Qwen3-TTS pins its own versions of PyTorch and Transformers. It runs in a separate process with
its own environment, so people who never clone a voice never download two gigabytes of libraries.
"""

import json
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import weakref
from contextlib import suppress
from pathlib import Path
from typing import IO, Any

from studio_core.errors import MissingToolError, StudioError
from studio_core.media import ffmpeg
from studio_core.schema import Language, VoiceConfig

from studio_voice.library import VoiceLibrary

WORKER = Path(__file__).with_name("clone_worker.py")
_STOP_TIMEOUT_SECONDS = 10.0
_STOP_POLL_SECONDS = 0.05
_KILL_WAIT_SECONDS = 1.0
LANGUAGES = {
    Language.ENGLISH: "English",
    Language.SPANISH: "Spanish",
    Language.FRENCH: "French",
    Language.ITALIAN: "Italian",
    Language.PORTUGUESE: "Portuguese",
}


class CloneEngine:
    def __init__(self, library: VoiceLibrary) -> None:
        self._library = library
        self._process: subprocess.Popen[str] | None = None
        self._finalizer: weakref.finalize[Any, Any] | None = None
        self._closed = False
        self._request_lock = threading.Lock()
        self._process_lock = threading.Lock()

    def synthesize(self, text: str, language: Language, voice: VoiceConfig, output: Path) -> None:
        if language not in LANGUAGES:
            raise StudioError(
                f"Qwen3-TTS does not speak '{language.value}'.", hint="Use a Kokoro voice."
            )
        profile = self._library.get(voice.voice)
        with tempfile.TemporaryDirectory(prefix="studio-") as work:
            raw = Path(work) / "raw.wav"
            self._ask(
                {
                    "text": text,
                    "language": LANGUAGES[language],
                    "sample": str(self._library.sample(profile.id)),
                    "transcript": profile.transcript,
                    "output": str(raw),
                }
            )
            ffmpeg(["-i", str(raw), "-af", f"atempo={voice.speed}", str(output)])

    def _ask(self, request: dict[str, str]) -> None:
        with self._request_lock:
            process = self._running_process()
            stdin, stdout = _pipes(process)
            payload = json.dumps(request) + "\n"
            try:
                stdin.write(payload)
                stdin.flush()
                reply = stdout.readline()
            except (OSError, ValueError, RuntimeError):
                reply = ""
            if not reply:
                self._discard(process)
                raise StudioError(
                    "The voice cloning process stopped unexpectedly.",
                    hint="It needs about 4 GB of free memory. Close other programs and try again.",
                )
            try:
                parsed: object = json.loads(reply)
            except json.JSONDecodeError as error:
                self._discard(process)
                raise StudioError(
                    "The voice cloning process returned something unexpected.",
                    hint="Try again.",
                ) from error
            if not isinstance(parsed, dict):
                self._discard(process)
                raise StudioError(
                    "The voice cloning process returned something unexpected.",
                    hint="Try again.",
                )
        problem = parsed.get("error")
        if problem:
            raise StudioError(f"Voice cloning failed: {problem}")

    def _running_process(self) -> subprocess.Popen[str]:
        stale: subprocess.Popen[str] | None = None
        with self._process_lock:
            if self._closed:
                raise StudioError("Voice cloning was stopped.")
            if self._process is not None and self._process.poll() is None:
                return self._process
            stale, self._process = self._process, None
            self._detach_finalizer()
        if stale is not None:
            _stop_process(stale)
        if shutil.which("uv") is None:
            raise MissingToolError("Voice cloning needs uv.", hint="See https://docs.astral.sh/uv/")
        with self._process_lock:
            if self._closed:
                raise StudioError("Voice cloning was stopped.")
            process = subprocess.Popen(
                ["uv", "run", "--quiet", "--no-project", "--script", str(WORKER)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            self._process = process
            self._finalizer = weakref.finalize(self, _stop_process, process)
            return process

    def unload(self) -> None:
        with self._request_lock:
            self._stop_running()

    def close(self) -> None:
        with self._process_lock:
            self._closed = True
            process, self._process = self._process, None
            self._detach_finalizer()
        if process is not None:
            _stop_process(process)

    def _stop_running(self) -> None:
        with self._process_lock:
            process, self._process = self._process, None
            self._detach_finalizer()
        if process is not None:
            _stop_process(process)

    def _discard(self, process: subprocess.Popen[str]) -> None:
        with self._process_lock:
            if self._process is not process:
                return
            self._process = None
            self._detach_finalizer()
        _stop_process(process)

    def _detach_finalizer(self) -> None:
        if self._finalizer is not None:
            self._finalizer.detach()
            self._finalizer = None


def _pipes(process: subprocess.Popen[str]) -> tuple[IO[str], IO[str]]:
    if process.stdin is None or process.stdout is None:
        raise RuntimeError("the worker process was started without pipes")
    return process.stdin, process.stdout


def _stop_process(process: subprocess.Popen[str]) -> None:
    pgid = process.pid
    if process.stdin is not None:
        with suppress(OSError, ValueError, RuntimeError):
            process.stdin.close()
    _signal_group(pgid, signal.SIGTERM)
    if process.poll() is None:
        with suppress(ProcessLookupError, OSError):
            process.terminate()
    deadline = time.monotonic() + _STOP_TIMEOUT_SECONDS
    try:
        process.wait(timeout=max(0.0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        _signal_group(pgid, signal.SIGKILL)
        if process.poll() is None:
            with suppress(ProcessLookupError, OSError):
                process.kill()
        process.wait()
        _wait_for_group_exit(pgid, _KILL_WAIT_SECONDS)
    else:
        # `uv` can exit before the Python worker in its session finishes stopping.
        while _group_is_alive(pgid) and time.monotonic() < deadline:
            time.sleep(_STOP_POLL_SECONDS)
        if _group_is_alive(pgid):
            _signal_group(pgid, signal.SIGKILL)
            _wait_for_group_exit(pgid, _KILL_WAIT_SECONDS)
    if process.stdout is not None:
        with suppress(OSError, ValueError, RuntimeError):
            process.stdout.close()


def _wait_for_group_exit(pgid: int, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while _group_is_alive(pgid) and time.monotonic() < deadline:
        time.sleep(0.01)


def _signal_group(pgid: int, signum: signal.Signals) -> None:
    if pgid == os.getpgrp():
        return
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signum)


def _group_is_alive(pgid: int) -> bool:
    if pgid == os.getpgrp():
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
