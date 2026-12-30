"""One private SSH connection to the VM, shared by port forwarding and commands.

`colab ssh --proxy-mode` carries the connection over an authenticated WebSocket. Nothing on the
VM listens on a public address, and the forwarded ports only exist on this machine's loopback.
"""

import shlex
import socket
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

from studio_core.compute.base import ComputeError

from studio_colab.cli import record_colab_log

_CONNECT_SECONDS = 60


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
        return port


def ensure_key(path: Path) -> Path:
    """A key used only for these VMs, so the user's own keys are never sent anywhere."""
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        subprocess.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "studio", "-f", str(path)],
            check=True,
            capture_output=True,
            stdin=subprocess.DEVNULL,
        )
    return path


class Tunnel:
    def __init__(
        self,
        colab: str,
        session: str,
        key: Path,
        forwards: dict[int, int],
        *,
        user: str = "root",
        log_file: Path | None = None,
    ) -> None:
        """`forwards` maps local ports to ports on the VM."""
        self._log_file = log_file
        # Unix socket paths are limited to about 100 characters, so stay out of deep folders.
        self._folder = tempfile.TemporaryDirectory(prefix="studio-ssh-")
        self._control = Path(self._folder.name) / "control"
        # By default, proxy mode creates a VM when the named one is gone: a reconnection could then
        # start a machine nobody approved. The mode the tool uses for `colab ssh -- COMMAND` only
        # connects to existing VMs. The option is hidden, hence the exact version requirement.
        existing_only = ["--colab-internal-mode", "cmd"]
        proxy = [colab, "ssh", "--proxy-mode", *existing_only, "-s", session, "-i", str(key)]
        self._options = [
            *("-i", str(key), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes"),
            *("-o", f"ProxyCommand={shlex.join(proxy)}"),
            # Each VM has a new host key. TLS and the session token already authenticate it.
            *("-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null"),
            *("-o", "LogLevel=ERROR", "-o", f"ControlPath={self._control}"),
        ]
        self._host = f"{user}@colab"
        self._forwards = [
            argument
            for local, remote in forwards.items()
            for argument in ("-L", f"127.0.0.1:{local}:127.0.0.1:{remote}")
        ]
        self._process: subprocess.Popen[bytes] | None = None

    def open(self) -> None:
        """Connect, or connect again. Returns once the connection is usable."""
        self._disconnect()
        self._process = subprocess.Popen(
            [
                *("ssh", "-N", "-M", *self._options, *self._forwards),
                *("-o", "ExitOnForwardFailure=yes"),
                *("-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", self._host),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        # Waits for the master connection to appear, then checks that it answers.
        for _ in range(_CONNECT_SECONDS * 2):
            if self._process.poll() is not None:
                break
            if self._control.exists() and self._ssh(["-O", "check", self._host]).returncode == 0:
                return
            try:
                self._process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                continue
        self._disconnect()
        raise ComputeError("Could not open the private connection to the VM.")

    @property
    def is_open(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def run(self, command: str, *, stdin: bytes = b"") -> str:
        """Run a shell command on the VM."""
        result = self._ssh([self._host, command], stdin=stdin)
        if result.returncode != 0:
            stderr = result.stderr.decode(errors="replace").strip()
            stdout = result.stdout.decode(errors="replace").strip()
            detail = "\n".join(part for part in (stderr, stdout) if part)
            kept = record_colab_log(
                self._log_file, "colab ssh", detail or f"exit status {result.returncode}"
            )
            hint = "Check your connection and try again, or run `uv run unspent doctor`."
            if kept is not None:
                hint = f"{hint} Details: {kept}"
            raise ComputeError("A command failed on the VM.", hint=hint)
        return result.stdout.decode(errors="replace")

    def close(self) -> None:
        self._disconnect()
        self._folder.cleanup()

    def _ssh(
        self, arguments: Sequence[str], stdin: bytes = b""
    ) -> subprocess.CompletedProcess[bytes]:
        try:
            return subprocess.run(
                ["ssh", "-o", "ControlMaster=no", *self._options, *arguments],
                input=stdin,
                capture_output=True,
                timeout=_CONNECT_SECONDS,
                check=False,
                start_new_session=True,
            )
        except subprocess.TimeoutExpired as error:
            raise ComputeError("The VM did not answer in time.") from error

    def _disconnect(self) -> None:
        if self._process is not None:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
            self._process = None
        self._control.unlink(missing_ok=True)
