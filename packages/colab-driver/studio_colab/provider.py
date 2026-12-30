"""Runs tasks on a Colab VM, and makes sure that VM does not outlive the batch."""

import json
import logging
import os
import secrets
import shlex
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path

import httpx
from pydantic import Field
from studio_core.compute.base import (
    Account,
    ComputeError,
    ConnectionLostError,
    Estimate,
    Gpu,
    GpuUnavailableError,
    InsufficientUnitsError,
    MachineState,
    NothingToStopError,
    Progress,
    SessionLimits,
    SessionState,
    SessionStatus,
    StopNotConfirmedError,
    Task,
    TaskState,
    TaskStatus,
    VideoTask,
)
from studio_core.errors import MissingToolError, NotReadyError
from studio_core.models import VideoModel
from studio_core.schema import Model
from studio_core.store import write_atomic

from studio_colab import estimates
from studio_colab.api import NotFoundError, RequestRefusedError, RuntimeApi
from studio_colab.cli import ColabCli, ColabCommandError, Session, UncertainAllocationError
from studio_colab.remote import Comfy, Watchdog
from studio_colab.tunnel import Tunnel, ensure_key, free_port
from studio_colab.workflows import WORKER, build_workflow

COMFY_PORT = 8188
WATCHDOG_PORT = 8190
LEASE_SECONDS = 300
"""How long the VM survives without news from this machine."""
_SETUP_LEASE_SECONDS = 600
_RENEW_SECONDS = 30
_WATCHDOG_START_SECONDS = 240
"""The kernel of a VM that was just created can take more than a minute to answer."""
_OPERATION_SECONDS = 60
_LISTING_CHECKS = 5
_LISTING_CHECK_SECONDS = 2
_SETUP_SECONDS = 30 * 60
_STOP_ATTEMPTS = 5
_LATE_VM_CHECKS = 13
_LATE_VM_CHECK_SECONDS = 5
_CELL_EXIT_SECONDS = 5.0
_ALLOCATION_SETTLES_SECONDS = 600
"""After this long, a VM that Colab still does not list was never created."""
_RATE_CHECK_SECONDS = 120
_REMOTE_FOLDER = "/content/studio"

logger = logging.getLogger(__name__)


class NoWatchdogError(ComputeError):
    """The VM exists but could not be made safe to use."""


class SessionRecord(Model):
    """Saved before the VM is requested, so that any process can stop it later."""

    name: str
    gpu: Gpu
    started_at: float
    endpoint: str | None = None
    """Unknown until Colab confirms the VM. It may exist all the same."""
    other_endpoints: list[str] = Field(default_factory=list)
    """VMs that were already running, which are not ours to stop."""
    reported: bool = False
    """The user knows about a session that may be this one, and has to decide about it."""
    is_named: bool = False
    """Created through the API, which knows the VM by this name."""
    operation: str | None = None
    """What the API is doing about it. It ends with a VM or with the reason why there is none."""
    is_shortage: bool = False
    """Colab said that it has no such GPU. A minute without a VM is then enough to believe it."""
    units_per_hour: float
    earlier_units: float = 0.0
    """Used by a VM that never answered, which this one replaces under the same limits."""
    earlier_seconds: float = 0.0


class ColabProvider:
    name = "colab"
    simulated = False

    def __init__(
        self,
        state_folder: Path,
        *,
        cli: ColabCli | None = None,
        find_api: Callable[[], RuntimeApi | None] = lambda: None,
        sleep: Callable[[float], None] = time.sleep,
        ssh_user: str = "root",
        reconnect_seconds: float = 180,
        renew_seconds: float = _RENEW_SECONDS,
    ) -> None:
        default_log = state_folder / "colab-cli.log"
        self._cli = cli or ColabCli(log_file=default_log)
        self._log_file = self._cli.log_file or default_log
        self._find_api = find_api
        self._sleep = sleep
        self._ssh_user = ssh_user
        self._reconnect_seconds = reconnect_seconds
        self._renew_seconds = renew_seconds
        self._record_path = state_folder / "colab-session.json"
        self._key_path = state_folder / "ssh" / "id_ed25519"
        self._measurements = estimates.Measurements(state_folder / "colab-measurements.json")
        self._record: SessionRecord | None = None
        self._ended = SessionStatus(SessionState.STOPPED)
        """The last session stopped here: a failed start stops it before the caller asks."""
        self._replaced: SessionStatus | None = None
        """A VM that never answered. The next one runs under what is left of the same limits."""
        self._state = SessionState.STOPPED
        self._tunnel: Tunnel | None = None
        self._comfy: Comfy | None = None
        self._watchdog: Watchdog | None = None
        self._cell: subprocess.Popen[bytes] | None = None
        self._tasks: dict[str, tuple[Task, float]] = {}
        self._closing = threading.Event()
        self._connection_lock = threading.Lock()
        self._keeper: threading.Thread | None = None
        self._affordable = 0.0
        self._gave_up_on = ""
        """The VM whose stop just failed: asking again at once does not need the long wait."""
        self._rate_is_exact = False
        self._gone_by: float | None = None
        """When the VM releases itself, unless it hears from this machine again."""

    # Account and cost

    def account(self) -> Account:
        try:
            usage = self._cli.usage()
            sessions = self._cli.sessions()
        except (ComputeError, MissingToolError) as error:
            return Account(
                connected=False, problem=str(error), machine=self._machine_when_offline()
            )
        return Account(
            connected=True,
            balance=usage.balance,
            active_sessions=tuple(f"{item.name} ({item.hardware})" for item in sessions),
            machine=self._machine(sessions),
        )

    def _machine_when_offline(self) -> MachineState:
        exists = self._record is not None or self._record_path.exists()
        return MachineState.UNCONFIRMED if exists else MachineState.NONE

    def _machine(self, sessions: Sequence[Session]) -> MachineState:
        """Whether one of these sessions is the studio's, which is not always known."""
        try:
            record = self._record or self._read_record()
        except (OSError, ValueError):
            return MachineState.UNCONFIRMED
        if record is None:
            return MachineState.NONE
        if _sessions_of(record, sessions):
            return MachineState.RUNNING
        if record.endpoint is not None:
            return MachineState.NONE
        if record.is_named:
            return MachineState.UNCONFIRMED
        is_unclear = not _is_settled(record) or _unidentified(record, sessions)
        return MachineState.UNCONFIRMED if is_unclear else MachineState.NONE

    def estimate(self, tasks: Sequence[Task], gpu: Gpu) -> Estimate:
        # Told now, not once the pictures these clips start from have been paid for.
        _hugging_face_token([task.model.value for task in tasks])
        return estimates.estimate(tasks, gpu, self._measurements)

    # Session

    def start(
        self,
        gpu: Gpu,
        tasks: Sequence[Task],
        limits: SessionLimits,
        progress: Progress,
        *,
        open_notebook: bool = False,
    ) -> None:
        self._ended = SessionStatus(SessionState.STOPPED)
        self._replaced = None
        models = sorted({task.model.value for task in tasks})
        token = _hugging_face_token(models)
        leftover = self._read_record()
        if leftover is not None and leftover.reported:
            # The user was told about that session, and starts again: it is not the studio's.
            self._forget_record()
        elif leftover is not None and open_notebook and _may_take_a_notebook(leftover):
            raise NothingToStopError(
                "An earlier request for a GPU may still create a VM, which the studio could not "
                "tell from your notebook.",
                hint="Disconnect the notebook, wait 10 minutes, then try again.",
            )
        elif leftover is not None:
            progress("Releasing the machine of an earlier session")
            self._release(leftover)
            self._forget_record()
        self._gone_by = None
        progress("Checking the unit balance")
        self._affordable = self._affordable_units(limits)
        began = time.time()
        try:
            try:
                self._open(gpu, limits, progress, open_notebook=open_notebook)
            except NoWatchdogError as error:
                if open_notebook:
                    raise
                began = time.time()
                self._replace_vm(gpu, tasks, limits, progress, error)
            self._connect(progress)
            self._measure_rate()
            self._install(models, token, progress)
        except BaseException:
            # Ctrl+C included: never leave without releasing the VM.
            self.stop()
            raise
        self._state = SessionState.READY
        self._measurements.add(estimates.setup_key(gpu, models), time.time() - began)

    def _open(
        self,
        gpu: Gpu,
        limits: SessionLimits,
        progress: Progress,
        *,
        open_notebook: bool = False,
    ) -> None:
        """Get a VM and make it safe: from then on, it releases itself."""
        if open_notebook:
            self._adopt(gpu, progress)
        else:
            progress(f"Asking Colab for {'another' if self._replaced else 'an'} {gpu}")
            api = self._find_api()
            if api is not None:
                self._create(api, gpu)
            else:
                self._allocate(gpu, progress)
        self._start_watchdog(limits, progress)

    def _replace_vm(
        self,
        gpu: Gpu,
        tasks: Sequence[Task],
        limits: SessionLimits,
        progress: Progress,
        error: NoWatchdogError,
    ) -> None:
        """Try one other VM, if what is left of the approved limits still covers the work."""
        lost = self.stop()
        self._affordable -= lost.units_used
        needed = self.estimate(tasks, gpu)
        minutes_left = limits.max_minutes - lost.elapsed_seconds / 60
        if needed.units > self._affordable or needed.minutes > minutes_left:
            raise error
        logger.warning("%s Trying another one.", error.message)
        try:
            self._replaced = lost
            self._open(gpu, limits, progress)
        except GpuUnavailableError:
            # Not as a shortage: another GPU would start with the full limits again.
            raise error from None

    def status(self) -> SessionStatus:
        if self._record is None:
            return SessionStatus(SessionState.STOPPED)
        return _describe(self._record, self._state, self._gone_by)

    def stop(self) -> SessionStatus:
        # Another process may have started the VM, so what this one remembers is not enough.
        record = self._record or self._read_record()
        self._disconnect()
        self._record = None
        self._state = SessionState.STOPPED
        if record is None:
            return self._ended
        final = _describe(record, SessionState.STOPPED, self._gone_by)
        self._gone_by = None
        self._release(record)
        self._forget_record()
        self._ended = final
        return final

    # Tasks

    def submit(self, task: Task) -> str:
        gpu = self._require_record().gpu

        def send(comfy: Comfy) -> str:
            keyframe = comfy.upload_image(task.keyframe) if isinstance(task, VideoTask) else None
            return comfy.submit(build_workflow(task, gpu, keyframe))

        handle = self._call(send)
        self._tasks[handle] = (task, time.monotonic())
        return handle

    def poll(self, handle: str) -> TaskStatus:
        status = self._call(lambda comfy: comfy.poll(handle))
        task, submitted = self._tasks[handle]
        gpu = self._require_record().gpu
        if status.state is TaskState.DONE:
            per_unit = status.compute_seconds / estimates.task_size(task)
            self._measurements.add(estimates.task_key(task, gpu), per_unit)
        if status.state is not TaskState.RUNNING:
            return status
        # ComfyUI only streams step counts to browsers. Time is accurate enough for a bar.
        expected = max(1.0, estimates.expected_seconds(task, gpu, self._measurements))
        elapsed = time.monotonic() - submitted
        return TaskStatus(TaskState.RUNNING, progress=min(0.95, elapsed / expected))

    def download(self, handle: str, destination: Path) -> None:
        self._call(lambda comfy: comfy.download(handle, destination))
        self._tasks.pop(handle, None)

    def cancel(self, handle: str) -> None:
        self._tasks.pop(handle, None)
        comfy = self._comfy
        if comfy is None:
            return
        try:
            comfy.cancel(handle)
        except httpx.HTTPError:
            logger.info("Could not cancel the task; the VM is about to be released anyway")

    # Start-up steps

    def _affordable_units(self, limits: SessionLimits) -> float:
        balance = self._cli.usage().balance
        if balance <= 0:
            raise InsufficientUnitsError(
                "Your Colab balance has no compute units left.",
                hint="SSH access is not allowed on the free tier. Wait for your monthly units.",
            )
        return min(balance, limits.max_units)

    def _new_record(self, gpu: Gpu) -> SessionRecord:
        replaced = self._replaced
        return SessionRecord(
            name=f"studio-{secrets.token_hex(3)}",
            gpu=gpu,
            started_at=time.time(),
            units_per_hour=estimates.reference_rate(gpu),
            earlier_units=replaced.units_used if replaced else 0.0,
            earlier_seconds=replaced.elapsed_seconds if replaced else 0.0,
        )

    def _allocate(self, gpu: Gpu, progress: Progress) -> None:
        before = {session.endpoint for session in self._cli.sessions()}
        record = self._new_record(gpu).model_copy(update={"other_endpoints": sorted(before)})
        self._save_record(record)
        self._state = SessionState.STARTING
        try:
            self._cli.new(record.name, gpu)
        except UncertainAllocationError as error:
            self._save_record(record.model_copy(update={"is_shortage": error.is_shortage}))
            progress(f"No {gpu} so far. Do not open a notebook with one for a minute")
            raise
        except GpuUnavailableError:
            # A refusal means that there is no VM. The list confirms it before the record goes. An
            # unnamed session is not ours here: the user opened a notebook meanwhile.
            if all(item.name != record.name for item in self._cli.sessions()):
                self._drop_record()
            raise
        created = next(iter(_sessions_of(record, self._cli.sessions())), None)
        if created is None:
            raise ComputeError("Colab reported a new VM, but it is not in the session list.")
        self._save_record(record.model_copy(update={"endpoint": created.endpoint}))

    def _create(self, api: RuntimeApi, gpu: Gpu) -> None:
        record = self._new_record(gpu).model_copy(update={"is_named": True})
        self._save_record(record)
        self._state = SessionState.STARTING
        try:
            record = record.model_copy(update={"operation": api.request(record.name, gpu)})
            self._save_record(record)
        except RequestRefusedError:
            self._drop_record()
            raise
        try:
            address = api.wait(str(record.operation), gpu)
        except GpuUnavailableError:
            self._drop_record()
            raise
        created = self._find_created(address)
        if created is None:
            raise ComputeError("Colab reported a new VM, but it is not in the session list.")
        self._save_record(record.model_copy(update={"endpoint": created.endpoint}))
        self._cli.adopt(record.name, created)

    def _find_created(self, address: str) -> Session | None:
        """The list can lag behind the API for a moment."""
        for _ in range(_LISTING_CHECKS):
            for item in self._cli.sessions():
                if item.endpoint in address:
                    return item
            self._sleep(_LISTING_CHECK_SECONDS)
        return None

    def _adopt(self, gpu: Gpu, progress: Progress) -> None:
        progress(f"Taking over the {gpu} opened in Colab")
        # A session with a name was made by the `colab` tool, maybe for something else.
        found = [s for s in self._cli.sessions() if s.hardware == gpu and s.name == "?"]
        if len(found) != 1:
            count = f"{len(found)} notebooks" if found else "no notebook"
            raise NotReadyError(
                f"Colab lists {count} with an {gpu}. Exactly one is needed.",
                hint=(
                    "On https://colab.research.google.com, open a new notebook, choose this GPU "
                    "under Runtime > Change runtime type, and connect."
                ),
            )
        name = f"studio-{secrets.token_hex(3)}"
        # On disk first: from here on, the studio is the one that has to stop it.
        self._save_record(
            SessionRecord(
                name=name,
                gpu=gpu,
                started_at=time.time(),
                endpoint=found[0].endpoint,
                units_per_hour=estimates.reference_rate(gpu),
            )
        )
        self._state = SessionState.STARTING
        self._cli.adopt(name, found[0])

    def _start_watchdog(self, limits: SessionLimits, progress: Progress) -> None:
        progress("Starting the watchdog")
        record = self._require_record()
        elapsed = time.time() - record.started_at
        seconds_paid_for = self._affordable / record.units_per_hour * 3600
        limit = min(limits.max_minutes * 60 - record.earlier_seconds, seconds_paid_for) - elapsed
        self._cli.upload(record.name, WORKER / "watchdog.py", "/content/watchdog.py")
        arguments = [
            *("--port", str(WATCHDOG_PORT), "--lease", str(_SETUP_LEASE_SECONDS)),
            *("--limit", f"{limit:.0f}", "--status-file", f"{_REMOTE_FOLDER}/status.json"),
        ]
        template = (WORKER / "launch_watchdog.py").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory(prefix="studio-") as name:
            script, log = Path(name) / "cell.py", Path(name) / "cell.log"
            script.write_text(template.replace("__WATCHDOG_ARGUMENTS__", repr(arguments)))
            self._cell = self._cli.start_cell(record.name, script, log)
            deadline = time.monotonic() + _WATCHDOG_START_SECONDS
            while time.monotonic() < deadline:
                if "WATCHDOG RUNNING" in log.read_text(errors="replace"):
                    return
                if self._cell.poll() is not None:
                    break
                # The same message again, so that a cancellation does not wait for minutes.
                progress("Starting the watchdog")
                self._sleep(0.5)
            has_answered = self._cell.poll() is not None
            details = self._keep_start_log(record, log)
        reason = "The watchdog did not start" if has_answered else "The VM did not answer"
        raise NoWatchdogError(
            f"{reason}, so it was released.",
            hint=f"This happens with new Colab machines. Run the step again. Details: {details}",
        )

    def _keep_start_log(self, record: SessionRecord, log: Path) -> Path:
        """Keep what the VM said. In a private file, as the output of the tool can hold tokens."""
        kept = self._record_path.with_name("colab-start.log")
        with suppress(OSError):
            kept.unlink(missing_ok=True)
            kept.touch(mode=0o600)
            header = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {record.name} ({record.gpu})\n"
            kept.write_bytes(header.encode() + log.read_bytes())
        return kept

    def _connect(self, progress: Progress) -> None:
        progress("Opening the private connection")
        comfy_port, watchdog_port = free_port(), free_port()
        self._tunnel = Tunnel(
            self._cli.program,
            self._require_record().name,
            ensure_key(self._key_path),
            {comfy_port: COMFY_PORT, watchdog_port: WATCHDOG_PORT},
            user=self._ssh_user,
            log_file=self._log_file,
        )
        self._tunnel.open()
        self._comfy = Comfy(f"http://127.0.0.1:{comfy_port}")
        self._watchdog = Watchdog(f"http://127.0.0.1:{watchdog_port}")
        self._renew(self._watchdog, _SETUP_LEASE_SECONDS)
        # A new event: the thread of an earlier session may still be waiting for an answer.
        self._closing = threading.Event()
        self._rate_is_exact = False
        self._keeper = threading.Thread(
            target=self._keep_alive, args=(self._closing,), name="colab-lease", daemon=True
        )
        self._keeper.start()

    def _measure_rate(self) -> None:
        """Replace the reference rate by what Colab reports, and the VM's deadline with it.

        Colab only gives the rate of the whole account. With another session open, it is too high
        for this VM: good enough to stop early rather than late, but not worth remembering.
        """
        asked_for = self._record
        usage = self._cli.usage()
        is_exact, rate = usage.assignments == 1, usage.units_per_hour
        with self._connection_lock:
            # Colab can take a minute to answer. A VM stopped meanwhile must not be recorded again,
            # nor get its rate mixed up with that of the next one.
            watchdog, record = self._watchdog, self._record
            if rate <= 0 or watchdog is None or record is None or asked_for is None:
                return
            if record.name != asked_for.name:
                return
            if not is_exact:
                rate = max(rate, record.units_per_hour)
            self._save_record(record.model_copy(update={"units_per_hour": rate}))
        elapsed = time.time() - record.started_at
        watchdog.tighten_limit(self._affordable / rate * 3600 - elapsed)
        if is_exact:
            self._rate_is_exact = True
            self._measurements.add(estimates.rate_key(record.gpu), rate)

    def _install(self, models: Sequence[str], token: str, progress: Progress) -> None:
        tunnel, watchdog = self._tunnel, self._watchdog
        if tunnel is None or watchdog is None:
            raise ComputeError("The VM is not connected.")
        for name in ("bootstrap.py", "models.json"):
            content = (WORKER / name).read_bytes()
            tunnel.run(f"cat > {_REMOTE_FOLDER}/{name}", stdin=content)
        command = shlex.join(["python3", f"{_REMOTE_FOLDER}/bootstrap.py", *models])
        log = f"{_REMOTE_FOLDER}/bootstrap.log"
        # The token goes through a pipe held by the shell: no file, no argument, no log.
        tunnel.run(
            f'read -r TOKEN; (echo "$TOKEN" | setsid nohup {command}) > {log} 2>&1 &',
            stdin=f"{token}\n".encode(),
        )
        deadline = time.monotonic() + _SETUP_SECONDS
        while time.monotonic() < deadline:
            status = self._retry(watchdog.setup)
            if status is not None:
                progress(status.message)
                if status.state == "ready":
                    return
                if status.state == "failed":
                    tail = tunnel.run(f"tail -n 15 {log} || true")
                    logger.error("VM setup failed:\n%s", tail)
                    raise ComputeError(f"Setting up the VM failed: {status.message}")
            else:
                progress("Setting up the VM")
            self._sleep(2)
        raise ComputeError("Setting up the VM took too long.")

    # Connection upkeep

    def _renew(self, watchdog: Watchdog, seconds: float) -> None:
        watchdog.renew(seconds)
        self._gone_by = time.time() + seconds

    def _keep_alive(self, closing: threading.Event) -> None:
        renewed = measured = time.monotonic()
        while not closing.wait(self._renew_seconds):
            watchdog = self._watchdog
            if watchdog is None:
                return
            try:
                self._renew(watchdog, LEASE_SECONDS)
                renewed = time.monotonic()
            except httpx.HTTPError:
                if time.monotonic() - renewed > LEASE_SECONDS:
                    # The VM is gone, or its watchdog is: neither may be used any longer.
                    logger.error("The watchdog has not answered for too long")  # noqa: TRY400
                    self._state = SessionState.LOST
                    return
                logger.warning("Could not renew the lease of the VM; reconnecting")
                self._reopen()
            if not self._rate_is_exact and time.monotonic() - measured > _RATE_CHECK_SECONDS:
                measured = time.monotonic()
                try:
                    self._measure_rate()
                except (ComputeError, httpx.HTTPError, OSError) as error:
                    # A full disk included: this thread also renews the lease.
                    logger.warning("Could not read the unit rate: %s", error)

    def _call[T](self, action: Callable[[Comfy], T]) -> T:
        comfy = self._comfy
        if comfy is None or self._state is not SessionState.READY:
            raise ConnectionLostError("The VM is not connected.")
        return self._retry(lambda: action(comfy))

    def _retry[T](self, action: Callable[[], T]) -> T:
        """Ride out short network failures by reopening the tunnel."""
        deadline = time.monotonic() + self._reconnect_seconds
        while True:
            try:
                return action()
            except httpx.HTTPStatusError as error:
                raise ComputeError(
                    f"The VM answered with an error {error.response.status_code}."
                ) from error
            except httpx.TransportError as error:
                if self._closing.is_set() or time.monotonic() >= deadline:
                    self._state = SessionState.LOST
                    raise ConnectionLostError(
                        "The connection to the VM was lost.",
                        hint="Finished files are safe. Run the step again to resume.",
                    ) from error
                self._reopen()
                self._sleep(2)

    def _reopen(self) -> None:
        with self._connection_lock:
            if self._tunnel is None or self._closing.is_set():
                return
            try:
                if self._watchdog is not None:
                    self._renew(self._watchdog, LEASE_SECONDS)
            except httpx.HTTPError:
                try:
                    self._tunnel.open()
                except ComputeError:
                    logger.warning("The VM is still unreachable")

    def _disconnect(self) -> None:
        self._closing.set()
        with self._connection_lock:
            for client in (self._comfy, self._watchdog):
                if client is not None:
                    client.close()
            if self._tunnel is not None:
                self._tunnel.close()
            self._tunnel = self._comfy = self._watchdog = None
        if self._keeper is not None:
            self._keeper.join(timeout=10)
            self._keeper = None
        if self._cell is not None:
            self._cell.terminate()
            try:
                self._cell.wait(timeout=_CELL_EXIT_SECONDS)
            except subprocess.TimeoutExpired:
                # Only the local client: nothing may delay the release of the VM.
                self._cell.kill()
                self._cell.wait()
            self._cell = None
        self._tasks.clear()

    # Release

    def _release_named(self, record: SessionRecord) -> None:
        """Release a VM whose creation was cut short, once it is certain whether it exists."""
        api = self._find_api()
        if api is None:
            raise StopNotConfirmedError(
                f"The studio cannot check whether the Colab VM '{record.name}' exists.",
                hint="Run `unspent connect` with your Google Cloud project, then `unspent stop`.",
            )
        again = self._gave_up_on == record.name
        attempts, late_checks = (1, 1) if again else (_STOP_ATTEMPTS, _LATE_VM_CHECKS)
        failures = checks = deletions = 0
        while failures < attempts and checks < late_checks and deletions < _STOP_ATTEMPTS:
            is_first = failures + checks + deletions == 0
            try:
                is_decided = _is_decided(
                    api, record, _OPERATION_SECONDS if is_first and not again else 0
                )
                was_running = api.delete(record.name)
            except ComputeError as error:
                logger.warning("Stopping the VM failed: %s", error)
                failures += 1
                self._sleep(2**failures)
                continue
            if was_running:
                # Look again: only an answer that it is gone counts.
                deletions += 1
                self._sleep(2**deletions)
            elif is_decided or deletions:
                return
            else:
                checks += 1
                self._sleep(_LATE_VM_CHECK_SECONDS)
        self._gave_up_on = record.name
        if checks >= late_checks:
            raise StopNotConfirmedError(
                "The request for a GPU was cut, and Colab may still create the VM.",
                hint=(
                    "Nothing else starts for 10 minutes, in case it appears. "
                    "Run `unspent stop` again then."
                ),
            )
        raise _stop_not_confirmed(record)

    def _release(self, record: SessionRecord) -> None:
        """Stop the VM and check that Colab no longer lists it."""
        if record.is_named and record.endpoint is None:
            self._release_named(record)
            return
        failures = checks = 0
        stopped: set[str] = set()
        again = self._gave_up_on == record.name
        attempts, late_checks = (1, 1) if again else (_STOP_ATTEMPTS, _LATE_VM_CHECKS)
        while failures < attempts and checks < late_checks:
            try:
                sessions = self._cli.sessions()
                running = _sessions_of(record, sessions)
                for session in running:
                    record = record.model_copy(update={"endpoint": session.endpoint})
                    try:
                        self._write_record(record)
                    except OSError:
                        logger.exception("Could not save the session record; stopping anyway")
                    self._cli.stop(session.endpoint if session.name == "?" else session.name)
            except (ColabCommandError, MissingToolError) as error:
                logger.warning("Stopping the VM failed: %s", error)
                failures += 1
                self._sleep(2**failures)
                continue
            if running:
                # Look again. A VM that is still listed after a stop counts as a failure.
                endpoints = {session.endpoint for session in running}
                if endpoints & stopped:
                    failures += 1
                    self._sleep(2**failures)
                stopped |= endpoints
                continue
            if record.endpoint is not None:
                return
            if _is_settled(record):
                self._report_unidentified(record, sessions)
                return
            # Colab never said whether it created this VM. It can still appear in the list.
            checks += 1
            self._sleep(_LATE_VM_CHECK_SECONDS)
        if record.is_shortage and checks >= late_checks:
            return
        self._gave_up_on = record.name
        if record.endpoint is None and not failures:
            raise StopNotConfirmedError(
                "Colab did not deliver the GPU, nor say whether it created the VM. None is listed "
                "so far.",
                hint=(
                    "Nothing else starts for 10 minutes, in case it appears. Until then, do not "
                    f"open a notebook with an {record.gpu}: it could be taken for this VM."
                ),
            )
        raise _stop_not_confirmed(record)

    def _report_unidentified(self, record: SessionRecord, sessions: Sequence[Session]) -> None:
        """Too late to tell a VM of ours from a notebook the user opened since: let them decide."""
        unknown = _unidentified(record, sessions)
        if not unknown:
            return
        self._write_record(record.model_copy(update={"reported": True}))
        raise StopNotConfirmedError(
            f"Colab lists a session the studio cannot identify: {', '.join(unknown)}.",
            hint=(
                "If you did not open it yourself, run `colab stop -s` with that name. "
                "Otherwise start your render again: it will be left alone."
            ),
        )

    # Session record

    def _require_record(self) -> SessionRecord:
        if self._record is None:
            raise ComputeError("There is no Colab session.")
        return self._record

    def _save_record(self, record: SessionRecord) -> None:
        self._record = record
        self._write_record(record)

    def _write_record(self, record: SessionRecord) -> None:
        write_atomic(self._record_path, record.model_dump_json(indent=2).encode())

    def _drop_record(self) -> None:
        """There is no VM after all."""
        self._record = None
        self._forget_record()

    def _forget_record(self) -> None:
        self._record_path.unlink(missing_ok=True)

    def _read_record(self) -> SessionRecord | None:
        try:
            return SessionRecord.model_validate(json.loads(self._record_path.read_bytes()))
        except FileNotFoundError:
            return None


def _stop_not_confirmed(record: SessionRecord) -> StopNotConfirmedError:
    return StopNotConfirmedError(
        f"Could not confirm that the Colab VM '{record.name}' is stopped.",
        hint=(
            "Run `unspent stop` again in a few minutes, or check with `colab sessions` and "
            "`colab stop -s`, followed by the name it shows, or by the endpoint if the name is `?`."
        ),
    )


def _is_decided(api: RuntimeApi, record: SessionRecord, seconds: float) -> bool:
    """Whether Colab is done creating this VM, or failing to."""
    if record.operation is not None:
        try:
            api.finish(record.operation, seconds)
        except NotFoundError:
            return True
        except ComputeError:
            logger.info("The creation of the VM could not be followed")
        else:
            return True
    return _is_settled(record)


def _may_take_a_notebook(record: SessionRecord) -> bool:
    """Whether releasing this VM means looking for a session without a name."""
    return record.endpoint is None and not record.is_named and not _is_settled(record)


def _describe(
    record: SessionRecord, state: SessionState, gone_by: float | None = None
) -> SessionStatus:
    """A VM that lost this machine, for example asleep, stops costing units at `gone_by`."""
    now = time.time()
    elapsed = (now if gone_by is None else min(now, gone_by)) - record.started_at
    return SessionStatus(
        state=state,
        gpu=record.gpu,
        elapsed_seconds=record.earlier_seconds + elapsed,
        units_used=round(record.earlier_units + elapsed / 3600 * record.units_per_hour, 3),
        units_per_hour=record.units_per_hour,
    )


def _sessions_of(record: SessionRecord, sessions: Sequence[Session]) -> list[Session]:
    """The VM of this record, among those Colab lists."""
    if record.endpoint is not None:
        return [item for item in sessions if record.endpoint == item.endpoint]
    named = [item for item in sessions if item.name == record.name]
    if named or record.is_named or _is_settled(record):
        return named
    # A request that timed out can still produce a VM, which then has no name.
    return [item for item in sessions if _may_be_unnamed_vm(record, item)]


def _unidentified(record: SessionRecord, sessions: Sequence[Session]) -> list[str]:
    return [item.endpoint for item in sessions if _may_be_unnamed_vm(record, item)]


def _may_be_unnamed_vm(record: SessionRecord, session: Session) -> bool:
    return (
        session.name == "?"
        and session.hardware == record.gpu
        and session.endpoint not in record.other_endpoints
    )


def _is_settled(record: SessionRecord) -> bool:
    return time.time() - record.started_at > _ALLOCATION_SETTLES_SECONDS


def _hugging_face_token(models: Sequence[str]) -> str:
    """LTX-2.5 is behind a license the user has to accept with their own account."""
    if VideoModel.LTX25.value not in models:
        return ""
    token = os.environ.get("HF_TOKEN", "")
    if not token:
        raise NotReadyError(
            "LTX-2.5 needs a Hugging Face token.",
            hint=(
                "Accept its license at https://huggingface.co/Lightricks/LTX-2.5, then set "
                "HF_TOKEN. Wan 2.2 needs no account."
            ),
        )
    return token
