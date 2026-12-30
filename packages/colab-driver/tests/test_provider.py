import errno
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from studio_colab import cli as cli_module
from studio_colab import provider as provider_module
from studio_colab import tunnel as tunnel_module
from studio_colab.cli import ColabCli, Usage, record_colab_log
from studio_colab.estimates import Measurements, task_key
from studio_colab.provider import ColabProvider, SessionRecord
from studio_colab.tunnel import Tunnel
from studio_core.compute.base import (
    ComputeError,
    ConnectionLostError,
    Gpu,
    GpuUnavailableError,
    ImageTask,
    InsufficientUnitsError,
    MachineState,
    NothingToStopError,
    SessionLimits,
    SessionState,
    SessionStatus,
    StopNotConfirmedError,
    TaskState,
    VideoTask,
)
from studio_core.errors import NotReadyError
from studio_core.models import ImageModel, VideoModel
from studio_testing.colab import FakeColab, make_provider

IMAGE = ImageTask("s1", ImageModel.FLUX2_KLEIN, "A pool", 1088, 1920, 7)
LIMITS = SessionLimits(max_minutes=60, max_units=10)
EARLIER = {"earlier_units": 0.18, "earlier_seconds": 240.0}

needs_sshd = pytest.mark.skipif(
    not Path("/usr/sbin/sshd").exists(), reason="simulating the VM needs an SSH server"
)


def start(provider: ColabProvider, gpu: Gpu = Gpu.L4, limits: SessionLimits = LIMITS) -> list[str]:
    messages: list[str] = []
    provider.start(gpu, [IMAGE], limits, messages.append)
    return messages


@needs_sshd
def test_a_gpu_opened_in_the_browser_is_used_then_released(
    colab: FakeColab, provider: ColabProvider
) -> None:
    (colab.home / "vm" / "content").mkdir(parents=True)
    other = {"name": "?", "endpoint": "m-s-other", "gpu": "L4"}
    colab.configure(sessions=[{"name": "?", "endpoint": "m-s-mine", "gpu": "A100"}, other])
    provider.start(Gpu.A100, [IMAGE], LIMITS, lambda _: None, open_notebook=True)
    assert provider.status().state is SessionState.READY
    assert provider.account().machine is MachineState.RUNNING
    [known] = json.loads((colab.home / "sessions.json").read_text()).values()
    assert known["endpoint"] == "m-s-mine"
    provider.stop()
    assert colab.state["sessions"] == [other]


@pytest.mark.parametrize("opened", [0, 2])
def test_the_gpu_to_take_over_must_be_unmistakable(
    colab: FakeColab, provider: ColabProvider, opened: int
) -> None:
    sessions = [{"name": "?", "endpoint": f"m-s-{n}", "gpu": "A100"} for n in range(opened)]
    colab.configure(sessions=sessions)
    with pytest.raises(NotReadyError, match="Exactly one is needed"):
        provider.start(Gpu.A100, [IMAGE], LIMITS, lambda _: None, open_notebook=True)
    assert colab.state["sessions"] == sessions
    assert colab.state["log"] == []


def test_a_session_made_by_the_colab_tool_is_not_taken_over(
    colab: FakeColab, provider: ColabProvider
) -> None:
    mine = {"name": "my-work", "endpoint": "m-s-work", "gpu": "A100"}
    colab.configure(sessions=[mine])
    with pytest.raises(NotReadyError, match="no notebook"):
        provider.start(Gpu.A100, [IMAGE], LIMITS, lambda _: None, open_notebook=True)
    assert colab.state["sessions"] == [mine]


def test_a_notebook_opened_after_a_cut_request_is_left_alone(
    colab: FakeColab, provider: ColabProvider, tmp_path: Path
) -> None:
    record = SessionRecord(name="studio-cut", gpu=Gpu.L4, started_at=time.time(), units_per_hour=2)
    (tmp_path / "state").mkdir(exist_ok=True)
    (tmp_path / "state" / "colab-session.json").write_text(record.model_dump_json())
    notebook = {"name": "?", "endpoint": "m-s-notebook", "gpu": "L4"}
    colab.configure(sessions=[notebook])
    with pytest.raises(NothingToStopError, match="earlier request"):
        provider.start(Gpu.L4, [IMAGE], LIMITS, lambda _: None, open_notebook=True)
    assert colab.state["sessions"] == [notebook]


@needs_sshd
def test_a_whole_session_from_start_to_confirmed_stop(
    colab: FakeColab, provider: ColabProvider, tmp_path: Path
) -> None:
    messages = start(provider)
    assert messages[-1] == "Ready"
    assert provider.status().state is SessionState.READY
    assert provider.status().units_per_hour == 2.0

    image = provider.submit(IMAGE)
    assert provider.poll(image).state is TaskState.DONE
    assert provider.poll(image).compute_seconds == 12
    provider.download(image, tmp_path / "result.png")
    assert (tmp_path / "result.png").read_bytes() == b"result"

    clip = VideoTask(
        "s1", VideoModel.WAN22, "Push in", tmp_path / "result.png", frames=49, fps=16, seed=3
    )
    workflow = colab.comfy_jobs[provider.submit(clip)]["workflow"]
    canvas = next(node for node in workflow.values() if node["class_type"] == "WanImageToVideo")
    assert canvas["inputs"]["length"] == 49
    assert canvas["inputs"]["width"] == 480
    assert b"result" in colab.uploads[0]

    assert provider.stop().state is SessionState.STOPPED
    assert colab.state["sessions"] == []
    assert colab.state["log"][0] == "new L4"
    assert "self-release" not in colab.state["log"]


@needs_sshd
def test_a_local_process_that_ignores_signals_does_not_delay_the_stop(
    colab: FakeColab, provider: ColabProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(provider_module, "_CELL_EXIT_SECONDS", 0.5)
    start(provider)
    script = "import signal, time; signal.signal(15, signal.SIG_IGN); print(1, flush=True)"
    stubborn = subprocess.Popen(
        [sys.executable, "-c", f"{script}; time.sleep(120)"], stdout=subprocess.PIPE
    )
    assert stubborn.stdout is not None
    stubborn.stdout.readline()
    monkeypatch.setattr(provider, "_cell", stubborn)

    before = time.monotonic()
    assert provider.stop().state is SessionState.STOPPED
    assert time.monotonic() - before < 30
    assert stubborn.poll() is not None
    assert colab.state["sessions"] == []


@needs_sshd
def test_the_vm_releases_itself_when_this_machine_disappears(
    colab: FakeColab, provider: ColabProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(provider_module, "LEASE_SECONDS", 3)
    start(provider)
    time.sleep(1)  # Let the first short lease replace the longer one used during setup.
    # Same effect as a power cut: no more renewals, no stop command.
    provider._closing.set()
    assert colab.wait_until_released(timeout=15)
    assert colab.state["log"] == ["new L4", "self-release"]


@needs_sshd
def test_the_vm_enforces_the_unit_limit_on_its_own(
    colab: FakeColab, provider: ColabProvider
) -> None:
    colab.configure(rate=3600.0)  # One unit per second.
    start(provider, limits=SessionLimits(max_minutes=60, max_units=8))
    assert colab.wait_until_released(timeout=15)
    assert colab.state["log"][-1] == "self-release"


@needs_sshd
def test_a_dropped_connection_is_reopened(
    colab: FakeColab, provider: ColabProvider, tmp_path: Path
) -> None:
    start(provider)
    image = provider.submit(IMAGE)
    colab.drop_connections()
    assert provider.poll(image).state is TaskState.DONE
    provider.download(image, tmp_path / "result.png")
    assert (tmp_path / "result.png").is_file()


@needs_sshd
def test_a_lost_vm_is_reported_and_still_stopped(colab: FakeColab, provider: ColabProvider) -> None:
    start(provider)
    image = provider.submit(IMAGE)
    colab.configure(offline=True)
    colab.drop_connections()
    with pytest.raises(ConnectionLostError, match="Finished files are safe"):
        provider.poll(image)
    assert provider.status().state is SessionState.LOST
    provider.stop()
    assert colab.state["sessions"] == []


@needs_sshd
def test_a_vm_costs_nothing_once_it_must_have_released_itself(
    colab: FakeColab, provider: ColabProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    start(provider)
    record = provider._require_record()
    # The computer sleeps for two hours: no renewal, then a clock that jumped.
    provider._closing.set()
    monkeypatch.setattr(provider_module.time, "time", lambda: record.started_at + 7200)
    status = provider.status()
    assert status.elapsed_seconds < 700
    assert status.units_used < 700 / 3600 * record.units_per_hour
    assert provider.stop().units_used == status.units_used
    assert colab.state["sessions"] == []


@needs_sshd
def test_a_failed_setup_releases_the_vm(colab: FakeColab, provider: ColabProvider) -> None:
    colab.configure(setup_result={"state": "failed", "message": "disk full"})
    with pytest.raises(ComputeError, match="disk full"):
        start(provider)
    assert colab.state["sessions"] == []


@needs_sshd
def test_interrupting_the_setup_releases_the_vm(colab: FakeColab, provider: ColabProvider) -> None:
    def interrupt(message: str) -> None:
        if message == "Ready":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        provider.start(Gpu.L4, [IMAGE], LIMITS, interrupt)
    assert colab.state["sessions"] == []


@needs_sshd
def test_the_hugging_face_token_only_travels_through_stdin(
    colab: FakeColab,
    provider: ColabProvider,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clip = VideoTask("s1", VideoModel.LTX25, "Pan", tmp_path / "k.png", frames=49, fps=24, seed=3)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(NotReadyError, match="Accept its license"):
        provider.estimate([clip], Gpu.L4)
    with pytest.raises(NotReadyError, match="Accept its license"):
        provider.start(Gpu.L4, [clip], LIMITS, lambda _: None)
    assert colab.state["log"] == []

    monkeypatch.setenv("HF_TOKEN", "hf_test")
    provider.start(Gpu.L4, [clip], LIMITS, lambda _: None)
    received = colab.home / "bootstrap-token"
    assert received.read_text() == "hf_test"
    leaks = [
        path
        for path in tmp_path.rglob("*")
        if path.is_file() and path != received and b"hf_test" in path.read_bytes()
    ]
    assert leaks == []
    assert "hf_test" not in caplog.text


def test_the_free_tier_is_refused_before_any_vm_exists(
    colab: FakeColab, provider: ColabProvider
) -> None:
    colab.configure(balance=0.0)
    with pytest.raises(InsufficientUnitsError, match="not allowed on the free tier"):
        start(provider)
    assert colab.state["log"] == []


def test_a_refused_gpu_is_reported_as_unavailable(
    colab: FakeColab, provider: ColabProvider
) -> None:
    colab.configure(refused_gpus=["A100"])
    with pytest.raises(GpuUnavailableError, match="no A100"):
        start(provider, Gpu.A100)


def test_a_vm_created_by_a_timed_out_request_is_released(
    colab: FakeColab, provider: ColabProvider
) -> None:
    colab.configure(slow_gpus=["A100"])
    with pytest.raises(GpuUnavailableError):
        start(provider, Gpu.A100)
    assert colab.state["log"] == ["new A100", "stop m-s-0"]
    assert colab.state["sessions"] == []


def test_a_vm_that_appears_late_is_still_released(
    colab: FakeColab, provider: ColabProvider
) -> None:
    colab.configure(slow_gpus=["A100"], late_seconds=1)
    with pytest.raises(GpuUnavailableError):
        start(provider, Gpu.A100)
    assert colab.state["log"] == ["new A100", "stop m-s-0"]


def test_an_allocation_nobody_can_confirm_is_reported_and_blocks_the_next_one(
    colab: FakeColab, provider: ColabProvider
) -> None:
    colab.configure(slow_gpus=["A100"], late_seconds=3600)
    with pytest.raises(StopNotConfirmedError):
        start(provider, Gpu.A100)
    with pytest.raises(StopNotConfirmedError):
        start(provider)
    assert colab.state["log"] == ["new A100"]
    colab.configure(sessions=[{**vm, "visible_at": 0} for vm in colab.state["sessions"]])
    provider.stop()
    assert colab.state["sessions"] == []


def test_a_refusal_after_a_hidden_success_still_releases_the_vm(
    colab: FakeColab, provider: ColabProvider
) -> None:
    colab.configure(slow_gpus=["A100"], retry_is_refused=True)
    with pytest.raises(GpuUnavailableError):
        start(provider, Gpu.A100)
    assert colab.state["log"] == ["new A100", "stop m-s-0"]


def test_a_vm_hidden_behind_a_refusal_is_released_even_when_listed_late(
    colab: FakeColab, provider: ColabProvider
) -> None:
    colab.configure(slow_gpus=["A100"], retry_is_refused=True, late_seconds=1)
    with pytest.raises(GpuUnavailableError):
        start(provider, Gpu.A100)
    assert colab.state["log"] == ["new A100", "stop m-s-0"]
    assert colab.state["sessions"] == []


@needs_sshd
def test_a_notebook_opened_meanwhile_is_never_taken_for_the_vm(
    colab: FakeColab, provider: ColabProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    notebook = {"name": "?", "endpoint": "m-s-browser", "gpu": "L4"}
    allocate = provider._cli.new

    def open_a_notebook_first(name: str, gpu: Gpu) -> None:
        colab.configure(sessions=[notebook])
        allocate(name, gpu)

    monkeypatch.setattr(provider._cli, "new", open_a_notebook_first)
    start(provider)
    assert provider.account().machine is MachineState.RUNNING
    provider.stop()
    assert colab.state["sessions"] == [notebook]
    assert provider.account().active_sessions == ("? (L4)",)
    assert provider.account().machine is MachineState.NONE


def test_a_refusal_never_stops_a_notebook_opened_meanwhile(
    colab: FakeColab, provider: ColabProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    notebook = {"name": "?", "endpoint": "m-s-browser", "gpu": "L4"}
    colab.configure(refused_gpus=["L4"])
    allocate = provider._cli.new

    def open_a_notebook_first(name: str, gpu: Gpu) -> None:
        colab.configure(sessions=[notebook])
        allocate(name, gpu)

    monkeypatch.setattr(provider._cli, "new", open_a_notebook_first)
    with pytest.raises(GpuUnavailableError):
        start(provider)
    assert colab.state["sessions"] == [notebook]
    assert provider.account().machine is MachineState.NONE


def test_an_unclear_allocation_is_never_presented_as_nothing_running(
    colab: FakeColab, provider: ColabProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    colab.configure(broken_gpus=["A100"])
    with pytest.raises(StopNotConfirmedError):
        start(provider, Gpu.A100)
    assert provider.account().active_sessions == ()
    assert provider.account().machine is MachineState.UNCONFIRMED
    colab.configure(failing_lists=1)
    assert provider.account().machine is MachineState.UNCONFIRMED
    monkeypatch.setattr(provider_module, "_ALLOCATION_SETTLES_SECONDS", 0)
    assert provider.account().machine is MachineState.NONE


def test_a_gpu_shortage_leaves_the_studio_free_to_try_another_gpu(
    colab: FakeColab, provider: ColabProvider
) -> None:
    colab.configure(short_gpus=["A100"])
    with pytest.raises(GpuUnavailableError, match="Colab has no A100"):
        start(provider, Gpu.A100)
    assert provider.account().machine is MachineState.NONE
    start(provider, Gpu.L4)
    provider.stop()
    assert colab.state["sessions"] == []


def test_one_failed_look_does_not_cancel_the_try_of_another_gpu(
    colab: FakeColab, provider: ColabProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    colab.configure(short_gpus=["A100"])
    allocate = provider._cli.new

    def drop_one_answer(name: str, gpu: Gpu) -> None:
        colab.configure(failing_lists=1)
        allocate(name, gpu)

    monkeypatch.setattr(provider._cli, "new", drop_one_answer)
    with pytest.raises(GpuUnavailableError, match="Colab has no A100"):
        start(provider, Gpu.A100)
    assert provider.account().machine is MachineState.NONE


def test_a_vm_that_follows_a_shortage_answer_is_released(
    colab: FakeColab, provider: ColabProvider
) -> None:
    colab.configure(short_gpus=["A100"], late_seconds=1)
    with pytest.raises(GpuUnavailableError):
        start(provider, Gpu.A100)
    assert colab.state["log"] == ["new A100", "stop m-s-0"]
    assert colab.state["sessions"] == []


def test_a_shortage_that_could_not_be_checked_is_not_believed(
    colab: FakeColab, provider: ColabProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    colab.configure(short_gpus=["A100"])
    allocate = provider._cli.new

    def lose_the_network(name: str, gpu: Gpu) -> None:
        colab.configure(failing_lists=100)
        allocate(name, gpu)

    monkeypatch.setattr(provider._cli, "new", lose_the_network)
    with pytest.raises(StopNotConfirmedError):
        start(provider, Gpu.A100)
    colab.configure(failing_lists=0)
    assert provider.account().machine is MachineState.UNCONFIRMED


def test_an_unclear_answer_is_waited_for_only_once(
    colab: FakeColab, provider: ColabProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    colab.configure(broken_gpus=["A100"])
    with pytest.raises(StopNotConfirmedError, match="nor say whether it created"):
        start(provider, Gpu.A100)
    lists = (colab.home / "commands.log").read_text().count("sessions")
    with pytest.raises(StopNotConfirmedError):
        provider.stop()
    assert (colab.home / "commands.log").read_text().count("sessions") == lists + 1
    # Ten minutes later, nothing has appeared: there is nothing left to stop.
    monkeypatch.setattr(provider_module, "_ALLOCATION_SETTLES_SECONDS", 0)
    provider.stop()


def test_an_old_record_never_stops_a_notebook_opened_since(
    colab: FakeColab, provider: ColabProvider, tmp_path: Path
) -> None:
    colab.configure(broken_gpus=["A100"])
    with pytest.raises(StopNotConfirmedError):
        start(provider, Gpu.A100)
    path = tmp_path / "state" / "colab-session.json"
    record = json.loads(path.read_text())
    path.write_text(json.dumps({**record, "started_at": time.time() - 86_400}))
    notebook = {"name": "?", "endpoint": "m-s-browser", "gpu": "A100"}
    colab.configure(sessions=[notebook])

    # It may still be the studio's: that stays said until the user decides.
    for _ in range(2):
        assert provider.account().machine is MachineState.UNCONFIRMED
        with pytest.raises(StopNotConfirmedError, match="cannot identify: m-s-browser"):
            provider.stop()
    colab.configure(broken_gpus=[], refused_gpus=["A100"])
    with pytest.raises(GpuUnavailableError):
        start(provider, Gpu.A100)
    assert colab.state["sessions"] == [notebook]


def test_a_full_disk_does_not_prevent_the_stop(
    colab: FakeColab, provider: ColabProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider._save_record(
        SessionRecord(name="studio-x", gpu=Gpu.L4, started_at=time.time(), units_per_hour=2)
    )
    colab.configure(sessions=[{"name": "studio-x", "endpoint": "m-s-0", "gpu": "L4"}])

    def fail(*_: object) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(provider_module, "write_atomic", fail)
    provider.stop()
    assert colab.state["sessions"] == []


def test_a_plain_refusal_leaves_nothing_to_look_for(
    colab: FakeColab, provider: ColabProvider, tmp_path: Path
) -> None:
    colab.configure(refused_gpus=["A100"])
    with pytest.raises(GpuUnavailableError):
        start(provider, Gpu.A100)
    assert not (tmp_path / "state" / "colab-session.json").exists()


@needs_sshd
def test_reconnecting_never_creates_a_vm(colab: FakeColab, provider: ColabProvider) -> None:
    start(provider)
    image = provider.submit(IMAGE)
    # Colab took the machine back.
    colab.configure(sessions=[])
    colab.drop_connections()
    with pytest.raises(ConnectionLostError):
        provider.poll(image)
    assert colab.state["log"] == ["new L4"]


@needs_sshd
def test_a_dead_watchdog_ends_the_session(
    colab: FakeColab, provider: ColabProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(provider_module, "LEASE_SECONDS", 2)
    monkeypatch.setattr(provider_module, "_SETUP_LEASE_SECONDS", 60)
    start(provider)
    subprocess.run(["pkill", "-KILL", "-f", f"{colab.home}/vm/content/watchdog.py"], check=True)
    deadline = time.monotonic() + 20
    while provider.status().state is SessionState.READY:
        assert time.monotonic() < deadline
        time.sleep(0.1)
    with pytest.raises(ConnectionLostError):
        provider.submit(IMAGE)


@needs_sshd
def test_the_limit_stays_safe_when_another_session_is_open(
    colab: FakeColab, provider: ColabProvider
) -> None:
    mine = {"name": "notebook", "endpoint": "m-s-user", "gpu": "L4"}
    colab.configure(sessions=[mine], rate=10.0)
    start(provider)
    # 10 units an hour each. The account only shows the total, which can only stop us early.
    assert provider.status().units_per_hour == 20
    provider.stop()
    assert colab.state["sessions"] == [mine]


@needs_sshd
def test_another_process_can_stop_a_vm_this_one_never_saw(
    colab: FakeColab, provider: ColabProvider, tmp_path: Path
) -> None:
    witness = make_provider(colab, tmp_path / "state")
    start(provider)
    witness.stop()
    assert colab.state["sessions"] == []


@needs_sshd
def test_a_new_session_first_releases_the_one_left_by_a_crash(
    colab: FakeColab, provider: ColabProvider, tmp_path: Path
) -> None:
    crashed = make_provider(colab, tmp_path / "state")
    start(crashed)
    crashed._closing.set()
    messages = start(provider)
    assert messages[0] == "Releasing the machine of an earlier session"
    assert len(colab.state["sessions"]) == 1
    assert [entry.split()[0] for entry in colab.state["log"]] == ["new", "stop", "new"]
    crashed._disconnect()


def test_a_vm_without_a_watchdog_is_never_kept(colab: FakeColab, provider: ColabProvider) -> None:
    colab.configure(broken_kernels=2)
    with pytest.raises(ComputeError, match="watchdog did not start"):
        start(provider)
    assert colab.state["sessions"] == []
    # The caller stops it again, and has to learn what the failed start cost.
    ended = provider.stop()
    assert ended.gpu is Gpu.L4
    assert ended.elapsed_seconds > 0
    assert ended.units_per_hour > 0


@needs_sshd
def test_a_vm_that_does_not_answer_is_replaced_once(
    colab: FakeColab, provider: ColabProvider, tmp_path: Path
) -> None:
    colab.configure(broken_kernels=1)
    messages = start(provider)
    assert provider.status().state is SessionState.READY
    assert "Asking Colab for another L4" in messages
    assert [entry.split()[0] for entry in colab.state["log"]] == ["new", "stop", "new"]
    assert len(colab.state["sessions"]) == 1
    # Both machines count towards the limits the user approved.
    record = SessionRecord.model_validate_json(
        (tmp_path / "state" / "colab-session.json").read_text()
    )
    assert record.earlier_seconds > 0
    assert provider.status().elapsed_seconds > record.earlier_seconds


def test_the_answer_of_a_broken_vm_is_kept_in_a_private_file(
    colab: FakeColab, provider: ColabProvider, tmp_path: Path
) -> None:
    colab.configure(broken_kernels=2)
    with pytest.raises(ComputeError) as caught:
        start(provider)
    log = tmp_path / "state" / "colab-start.log"
    assert str(log) in caught.value.hint
    assert "Kernel error" in log.read_text()
    assert log.stat().st_mode & 0o077 == 0


def test_a_broken_vm_is_not_replaced_beyond_the_approved_units(
    colab: FakeColab, provider: ColabProvider
) -> None:
    colab.configure(broken_kernels=1)
    estimate = provider.estimate([IMAGE], Gpu.L4)
    with pytest.raises(ComputeError, match="watchdog did not start"):
        start(provider, limits=SessionLimits(max_minutes=60, max_units=estimate.units * 0.9))
    assert [entry.split()[0] for entry in colab.state["log"]] == ["new", "stop"]


def test_a_shortage_after_a_broken_vm_does_not_start_another_gpu(
    colab: FakeColab, provider: ColabProvider
) -> None:
    def refuse_the_second(message: str) -> None:
        if "another" in message:
            colab.configure(refused_gpus=["A100"])

    colab.configure(broken_kernels=1)
    with pytest.raises(ComputeError, match="watchdog did not start") as caught:
        provider.start(Gpu.A100, [IMAGE], LIMITS, refuse_the_second)
    assert not isinstance(caught.value, GpuUnavailableError)
    assert colab.state["sessions"] == []


def test_the_units_of_a_replaced_vm_are_reported_when_the_next_one_fails(
    colab: FakeColab, provider: ColabProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    describe = provider_module._describe

    def after_four_minutes(record: SessionRecord, *others: Any) -> SessionStatus:
        aged = record if record.earlier_units else record.model_copy(update=EARLIER)
        return describe(aged, *others)

    def time_out_on_the_second(message: str) -> None:
        if "another" in message:
            monkeypatch.setattr(provider_module, "_describe", describe)
            colab.configure(slow_gpus=["L4"])

    monkeypatch.setattr(provider_module, "_describe", after_four_minutes)
    colab.configure(broken_kernels=1)
    with pytest.raises(ComputeError):
        provider.start(Gpu.L4, [IMAGE], LIMITS, time_out_on_the_second)
    assert provider.stop().units_used >= EARLIER["earlier_units"]


def test_speeds_measured_by_another_process_are_used(
    provider: ColabProvider, tmp_path: Path
) -> None:
    before = provider.estimate([IMAGE], Gpu.L4)
    other = Measurements(tmp_path / "state" / "colab-measurements.json")
    other.add(task_key(IMAGE, Gpu.L4), 500)
    assert provider.estimate([IMAGE], Gpu.L4).minutes > before.minutes + 5


def test_waiting_for_the_watchdog_can_be_cancelled(
    colab: FakeColab, provider: ColabProvider
) -> None:
    seen: list[str] = []

    def cancel_during_the_wait(message: str) -> None:
        seen.append(message)
        if seen.count("Starting the watchdog") == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        provider.start(Gpu.L4, [IMAGE], LIMITS, cancel_during_the_wait)
    assert colab.state["sessions"] == []


def test_sessions_opened_by_the_user_are_left_alone(
    colab: FakeColab, provider: ColabProvider
) -> None:
    mine = {"name": "notebook", "endpoint": "m-s-user", "gpu": "L4"}
    colab.configure(sessions=[mine], broken_kernels=2)
    with pytest.raises(ComputeError):
        start(provider)
    assert colab.state["sessions"] == [mine]


def test_stopping_is_retried_until_it_is_confirmed(
    colab: FakeColab, provider: ColabProvider
) -> None:
    colab.configure(broken_kernels=2, failing_stops=3)
    with pytest.raises(ComputeError, match="watchdog did not start"):
        start(provider)
    assert colab.state["sessions"] == []


def test_an_unconfirmed_stop_is_an_error_and_can_be_retried_later(
    colab: FakeColab, provider: ColabProvider, tmp_path: Path
) -> None:
    colab.configure(broken_kernels=2, failing_stops=99)
    with pytest.raises(StopNotConfirmedError, match="colab sessions"):
        start(provider)
    assert len(colab.state["sessions"]) == 1

    colab.configure(failing_stops=0)
    successor = make_provider(colab, tmp_path / "state")
    successor.stop()
    assert colab.state["sessions"] == []


def test_the_account_reports_why_it_is_unreachable(
    colab: FakeColab, provider: ColabProvider
) -> None:
    assert provider.account().balance == 80.0
    (colab.home / "colab").write_text(
        "#!/bin/sh\necho 'google.auth credentials missing' >&2\nexit 1"
    )
    account = provider.account()
    assert not account.connected
    assert "sign-in link" in (account.problem or "")


@needs_sshd
def test_a_rate_that_arrives_late_is_not_given_to_the_next_machine(
    provider: ColabProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    start(provider)
    usage = ColabCli.usage

    def answer_after_a_restart(cli: ColabCli) -> Usage:
        monkeypatch.setattr(ColabCli, "usage", usage)
        provider.stop()
        start(provider)
        return Usage(balance=80, units_per_hour=99, assignments=1)

    monkeypatch.setattr(ColabCli, "usage", answer_after_a_restart)
    provider._measure_rate()
    assert provider.status().units_per_hour == 2.0


@needs_sshd
def test_a_full_disk_does_not_end_the_lease_renewal(
    colab: FakeColab, provider: ColabProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Another open session keeps the rate uncertain, so it is measured again and again.
    colab.configure(sessions=[{"name": "notebook", "endpoint": "m-s-user", "gpu": "L4"}])
    monkeypatch.setattr(provider_module, "_RATE_CHECK_SECONDS", 0)
    start(provider)
    attempts: list[None] = []

    def fail() -> None:
        attempts.append(None)
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(provider, "_measure_rate", fail)
    deadline = time.monotonic() + 20
    # A second attempt proves that the thread, which also renews the lease, survived the first.
    while len(attempts) < 2:
        assert time.monotonic() < deadline
        time.sleep(0.05)


def test_raw_colab_cli_output_is_kept_out_of_errors_and_stored_privately(
    colab: FakeColab, provider: ColabProvider, tmp_path: Path
) -> None:
    secret = "ya29.super-secret-token"
    stdout_secret = "ya29.stdout-secret-token"
    (colab.home / "colab").write_text(
        f"#!/bin/sh\necho 'HTTP 500 Bearer {secret}' >&2\necho 'extra {stdout_secret}'\nexit 1\n"
    )
    account = provider.account()
    assert not account.connected
    assert secret not in (account.problem or "")
    assert stdout_secret not in (account.problem or "")
    assert "unspent doctor" in (account.problem or "")

    with pytest.raises(ComputeError) as caught:
        provider._cli.sessions()
    assert secret not in str(caught.value)
    assert stdout_secret not in str(caught.value)
    assert "Details:" in caught.value.hint

    with pytest.raises(ComputeError) as new_caught:
        provider._cli.new("studio-x", Gpu.L4)
    assert secret not in str(new_caught.value)
    assert "Details:" in new_caught.value.hint

    log = tmp_path / "state" / "colab-cli.log"
    assert str(log) in caught.value.hint
    saved = log.read_text()
    assert secret in saved
    assert stdout_secret in saved
    assert log.stat().st_mode & 0o077 == 0

    blocked = tmp_path / "not-a-dir"
    blocked.write_text("file")
    unwritable = ColabCli(str(colab.home / "colab"), log_file=blocked / "colab-cli.log")
    with pytest.raises(ComputeError) as no_log_caught:
        unwritable.sessions()
    assert secret not in str(no_log_caught.value)
    assert "Details:" not in no_log_caught.value.hint


def test_colab_cli_log_keeps_consecutive_failures_and_stays_bounded(
    colab: FakeColab, provider: ColabProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upload_secret = "ya29.upload-failure-token"
    sessions_secret = "ya29.sessions-failure-token"
    (colab.home / "colab").write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "upload" ]; then\n'
        f"  echo 'upload Bearer {upload_secret}' >&2\n"
        "else\n"
        f"  echo 'sessions Bearer {sessions_secret}' >&2\n"
        "fi\n"
        "exit 1\n"
    )
    payload = tmp_path / "payload.py"
    payload.write_text("print('hi')\n")

    with pytest.raises(ComputeError) as upload_caught:
        provider._cli.upload("studio-x", payload, "/content/payload.py")
    with pytest.raises(ComputeError) as sessions_caught:
        provider._cli.sessions()

    log = tmp_path / "state" / "colab-cli.log"
    assert upload_secret not in str(upload_caught.value)
    assert sessions_secret not in str(sessions_caught.value)
    assert str(log) in upload_caught.value.hint
    assert str(log) in sessions_caught.value.hint

    saved = log.read_text(encoding="utf-8")
    assert "colab upload" in saved
    assert upload_secret in saved
    assert "colab sessions" in saved
    assert sessions_secret in saved
    assert log.stat().st_mode & 0o077 == 0

    bounded_log = tmp_path / "state" / "bounded.log"
    monkeypatch.setattr(cli_module, "_MAX_LOG_BYTES", 500)
    monkeypatch.setattr(cli_module, "_MAX_ENTRY_BYTES", 200)
    record_colab_log(bounded_log, "colab upload", "first-important-failure")
    record_colab_log(bounded_log, "colab sessions", "noise-" + ("x" * 2000) + "-tail")
    after_big = bounded_log.read_text(encoding="utf-8")
    assert bounded_log.stat().st_size <= 500
    assert "first-important-failure" in after_big
    assert "colab sessions" in after_big
    assert "-tail" in after_big

    for index in range(10):
        record_colab_log(bounded_log, "colab sessions", f"entry-{index}-" + ("y" * 80))
    trimmed = bounded_log.read_text(encoding="utf-8")
    assert bounded_log.stat().st_size <= 500
    assert "entry-9-" in trimmed
    assert "first-important-failure" not in trimmed
    assert bounded_log.stat().st_mode & 0o077 == 0


def test_tunnel_run_keeps_raw_ssh_output_out_of_errors_and_appends_to_private_log(
    provider: ColabProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "state" / "colab-cli.log"
    assert provider._log_file == log
    earlier_secret = "ya29.earlier-upload-token"
    stderr_secret = "ya29.ssh-proxy-stderr-token"
    stdout_secret = "ya29.ssh-proxy-stdout-token"
    record_colab_log(log, "colab upload", f"earlier Bearer {earlier_secret}")

    def fake_run(*_: object, **__: object) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(
            args=["ssh"],
            returncode=255,
            stdout=f"stdout {stdout_secret}\n".encode(),
            stderr=f"colab ssh: Bearer {stderr_secret}\n".encode(),
        )

    monkeypatch.setattr(tunnel_module.subprocess, "run", fake_run)
    tunnel = Tunnel("colab", "studio-1", tmp_path / "key", {}, log_file=log)
    try:
        with pytest.raises(ComputeError) as caught:
            tunnel.run("echo hi")
    finally:
        tunnel.close()

    assert caught.value.message == "A command failed on the VM."
    assert stderr_secret not in str(caught.value)
    assert stdout_secret not in str(caught.value)
    assert "unspent doctor" in caught.value.hint
    assert str(log) in caught.value.hint

    saved = log.read_text(encoding="utf-8")
    assert earlier_secret in saved
    assert "colab ssh" in saved
    assert stderr_secret in saved
    assert stdout_secret in saved
    assert log.stat().st_mode & 0o077 == 0

    blocked = tmp_path / "not-a-dir"
    blocked.write_text("file")
    unwritable = Tunnel("colab", "studio-1", tmp_path / "key", {}, log_file=blocked / "ssh.log")
    try:
        with pytest.raises(ComputeError) as no_log_caught:
            unwritable.run("echo hi")
    finally:
        unwritable.close()
    assert stderr_secret not in str(no_log_caught.value)
    assert "Details:" not in no_log_caught.value.hint
