"""A simulated Colab account and the services running on its VM."""

import getpass
import importlib.util
import json
import stat
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import requests
from studio_colab.api import RuntimeApi
from studio_colab.cli import ColabCli
from studio_colab.provider import ColabProvider


class FakeColab:
    """The simulated account: its state, its VM and the services on that VM."""

    def __init__(self, home: Path) -> None:
        (home / "vm").mkdir(parents=True)
        self.home = home
        self.state_path = home / "state.json"
        self.comfy_jobs: dict[str, dict[str, Any]] = {}
        self.uploads: list[bytes] = []

    def install(self) -> None:
        """Create the `colab` program that stands in for the real one."""
        spec = importlib.util.find_spec("studio_testing.fake_colab")
        assert spec is not None
        program = self.home / "colab"
        program.write_text(f'#!/bin/sh\nexec {sys.executable} {spec.origin} "$@"\n')
        program.chmod(program.stat().st_mode | stat.S_IXUSR)

    @property
    def state(self) -> dict[str, Any]:
        state: dict[str, Any] = json.loads(self.state_path.read_text())
        return state

    def configure(self, **changes: object) -> None:
        temporary = self.state_path.with_suffix(".test")
        temporary.write_text(json.dumps({**self.state, **changes}))
        temporary.replace(self.state_path)

    def wait_until_released(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while self.state["sessions"]:
            if time.monotonic() > deadline:
                return False
            time.sleep(0.1)
        return True

    def drop_connections(self) -> None:
        """Kill the SSH client, which looks the same as a network failure."""
        key = self.home.parent / "state" / "ssh"
        subprocess.run(["pkill", "-KILL", "-f", str(key)], check=True)


def serve(handler: type[BaseHTTPRequestHandler], port: int = 0) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def runtime_service(colab: FakeColab) -> type[BaseHTTPRequestHandler]:
    """The endpoint Colab gives a VM to release itself."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            assert self.path == "/unassign"
            colab.configure(sessions=[], log=[*colab.state["log"], "self-release"])
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_: object) -> None: ...

    return Handler


def comfy_service(colab: FakeColab) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.startswith("/view"):
                self._reply(b"result")
                return
            job = colab.comfy_jobs.get(self.path.rsplit("/", 1)[-1])
            self._reply(json.dumps(job or {}).encode(), 200 if job else 404)

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/upload/image":
                colab.uploads.append(body)
                self._reply(b'{"name": "keyframe.png"}')
                return
            handle = f"job-{len(colab.comfy_jobs)}"
            colab.comfy_jobs[handle] = {
                "status": "completed",
                "execution_start_time": 1000,
                "execution_end_time": 13_000,
                "workflow": json.loads(body)["prompt"],
                "preview_output": {"filename": "a.png", "subfolder": "studio", "type": "output"},
            }
            self._reply(json.dumps({"prompt_id": handle}).encode())

        def _reply(self, body: bytes, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_: object) -> None: ...

    return Handler


class FakeRuntimes(requests.Session):
    """The public Colab API, for the same simulated account."""

    def __init__(self, colab: FakeColab) -> None:
        super().__init__()
        self._colab = colab
        self.outcome: dict[str, Any] = {}
        """What the operation reports instead of a VM."""
        self.failures: dict[str, int] = {}
        """HTTP errors to answer with, by method and path."""
        self.is_cut = False
        """The next answer to a creation is lost on its way back."""
        self.is_late = False
        """The VM is not there yet when that answer is lost."""
        self.late: tuple[str, dict[str, str]] | None = None
        self.pending = 0
        """How many times the operation is still running when it is looked at."""
        self.unanswered = 0
        """How many checks fail while the API is being enabled."""
        self.names: dict[str, str] = {}
        self.calls: list[str] = []

    def request(  # type: ignore[override]
        self, method: str, url: str, **options: Any
    ) -> requests.Response:
        path = url.rsplit("/v1beta/", maxsplit=1)[-1].rsplit("/my-project/", maxsplit=1)[-1]
        self.calls.append(f"{method} {path.split('/')[0]}")
        assert options["headers"] == {"X-Goog-User-Project": "my-project"}
        status = self.failures.get(self.calls[-1])
        if status is not None:
            return _answer(status)
        if path == "subscription":
            self.unanswered -= 1
            return _answer(403 if self.unanswered >= 0 else 200)
        if path.startswith("services/"):
            return _answer(200, {})
        if method == "POST" and path == "runtimes":
            wanted = options["params"]["runtimeId"], options["json"]["runtimeSpec"]
            if self.is_late:
                self.late = wanted
            elif not self.outcome:
                self._create(*wanted)
            if self.is_cut:
                raise requests.ConnectionError
            return _answer(200, {"name": "operations/1"})
        if path == "operations/1":
            self.pending -= 1
            return _answer(200, {} if self.pending >= 0 else {"done": True, **self._result()})
        return self._named(method, path.removeprefix("runtimes/"))

    def _named(self, method: str, name: str) -> requests.Response:
        running = {item["endpoint"] for item in self._colab.state["sessions"]}
        if self.names.get(name) not in running:
            return _answer(404)
        if method == "DELETE":
            left = [s for s in self._colab.state["sessions"] if s["endpoint"] != self.names[name]]
            self._colab.configure(sessions=left, log=[*self._colab.state["log"], f"delete {name}"])
        return _answer(200, {})

    def deliver(self) -> None:
        """The late VM appears."""
        assert self.late is not None
        self._create(*self.late)

    def _create(self, name: str, spec: dict[str, str]) -> None:
        state = self._colab.state
        gpu, endpoint = spec["accelerator"], f"m-s-api-{len(state['log'])}"
        self.names[name] = endpoint
        (self._colab.home / "vm" / "content").mkdir(parents=True, exist_ok=True)
        self._colab.configure(
            sessions=[*state["sessions"], {"name": "?", "endpoint": endpoint, "gpu": gpu}],
            log=[*state["log"], f"create {gpu}"],
        )

    def _result(self) -> dict[str, Any]:
        if self.outcome:
            return self.outcome
        endpoint = list(self.names.values())[-1]
        address = f"https://8080-{endpoint}-a.example.test"
        return {"response": {"connectionInfo": {"url": address}}}


def _answer(status: int, content: object = None) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(content).encode()
    return response


def make_provider(
    colab: FakeColab, state: Path, runtimes: FakeRuntimes | None = None
) -> ColabProvider:
    def find_api() -> RuntimeApi | None:
        if runtimes is None:
            return None
        return RuntimeApi("my-project", lambda: runtimes, sleep=lambda _: None)

    return ColabProvider(
        state,
        find_api=find_api,
        cli=ColabCli(
            str(colab.home / "colab"),
            sessions_file=colab.home / "sessions.json",
            log_file=state / "colab-cli.log",
        ),
        sleep=lambda seconds: time.sleep(min(seconds, 0.2)),
        ssh_user=getpass.getuser(),
        reconnect_seconds=8,
        renew_seconds=0.5,
    )
