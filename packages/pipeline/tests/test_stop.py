"""Nothing may leave a machine running unnoticed, nor hang the program that started it."""

import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from studio_core.compute.base import SessionStatus, StopNotConfirmedError
from studio_core.compute.fake import FakeProvider
from studio_core.schema import (
    AssetState,
    Language,
    ProjectSettings,
    SceneDraft,
    VoiceConfig,
    VoiceEngineId,
)
from studio_pipeline import studio as studio_module
from studio_pipeline.jobs import Job, JobFiles, JobState
from studio_pipeline.quotes import Approval, RenderKind
from studio_pipeline.settings import ProviderId, Settings
from studio_pipeline.studio import Studio
from studio_testing import ToneVoice, finish, hears_nothing, ready_for_videos, render
from studio_voice import clone as clone_module
from studio_voice.clone import CloneEngine
from studio_voice.library import ClonedVoice, VoiceLibrary


class SlowStop(FakeProvider):
    """Takes a moment to stop, and can fail to."""

    def __init__(self, *, fails: bool) -> None:
        super().__init__()
        self.fails = fails

    def stop(self) -> SessionStatus:
        time.sleep(0.5)
        if self.fails:
            raise StopNotConfirmedError("Still listed.")
        return super().stop()


@pytest.mark.parametrize(("fails", "problems"), [(False, []), (True, ["Still listed."])])
def test_an_interrupted_stop_still_ends_and_reports(
    tmp_path: Path, fails: bool, problems: list[str]
) -> None:
    provider = SlowStop(fails=fails)
    settings = Settings(tmp_path, tmp_path / "state", ProviderId.SIMULATED)
    studio = Studio(settings, provider, {})
    threading.Timer(0.1, os.kill, [os.getpid(), signal.SIGINT]).start()
    with pytest.raises(KeyboardInterrupt):
        studio.stop_compute()
    assert provider.stop_calls == 0

    assert studio.close() == problems
    assert provider.stop_calls == (0 if fails else 1)


def test_a_failed_stop_asked_from_the_page_is_reported_at_the_exit(tmp_path: Path) -> None:
    settings = Settings(tmp_path, tmp_path / "state", ProviderId.SIMULATED)
    studio = Studio(settings, SlowStop(fails=True), {})
    with ThreadPoolExecutor() as requests:
        request = requests.submit(studio.stop_compute)
        time.sleep(0.1)
        assert studio.close() == ["Still listed."]
        assert isinstance(request.exception(), StopNotConfirmedError)


def test_a_job_whose_end_could_not_be_saved_does_not_block_the_project(
    make_studio: Callable[..., Studio], monkeypatch: pytest.MonkeyPatch
) -> None:
    studio = make_studio()
    created = studio.create_project("Full disk")
    scenes = [SceneDraft(narration="A line.", image_prompt="A pool")]
    studio.edit(created.project.id, created.etag, scenes=scenes)
    quote = studio.quote(created.project.id, RenderKind.KEYFRAMES)
    save = JobFiles.save

    def fail_at_the_end(files: JobFiles, job: Job) -> None:
        if job.state is not JobState.RUNNING and job.state is not JobState.INTERRUPTED:
            raise OSError("No space left on device")
        save(files, job)

    monkeypatch.setattr(JobFiles, "save", fail_at_the_end)
    monkeypatch.setattr(threading, "excepthook", lambda _: None)
    approval = Approval(quote_id=quote.id, gpu=quote.gpu, max_units=5)
    job = studio.start_render(created.project.id, RenderKind.KEYFRAMES, approval)
    assert studio.wait(job, timeout=30)

    closed = studio.job(created.project.id, job.id)
    assert closed.state is JobState.INTERRUPTED
    assert closed.session
    assert closed.session.stopped


def test_a_job_that_cannot_start_does_not_block_the_exit(
    make_studio: Callable[..., Studio], monkeypatch: pytest.MonkeyPatch
) -> None:
    studio = make_studio()
    created = studio.create_project("Full disk")
    scenes = [SceneDraft(narration="A line.", image_prompt="A pool")]
    studio.edit(created.project.id, created.etag, scenes=scenes)
    quote = studio.quote(created.project.id, RenderKind.KEYFRAMES)

    def fail(*_: object) -> None:
        raise OSError("No space left on device")

    monkeypatch.setattr(JobFiles, "save", fail)
    approval = Approval(quote_id=quote.id, gpu=quote.gpu, max_units=5)
    with pytest.raises(OSError, match="No space left"):
        studio.start_render(created.project.id, RenderKind.KEYFRAMES, approval)

    closing = threading.Thread(target=studio.close, daemon=True)
    closing.start()
    closing.join(timeout=5)
    assert not closing.is_alive()


def test_closing_the_studio_stops_a_voice_cloning_job_promptly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started_flag = tmp_path / "working"
    worker = tmp_path / "slow_clone.py"
    worker.write_text(
        f"import pathlib, sys, time\nsys.stdin.readline()\n"
        f"pathlib.Path({str(started_flag)!r}).write_text('1')\ntime.sleep(120)\n",
        encoding="utf-8",
    )
    real_popen = subprocess.Popen
    spawned: list[subprocess.Popen[str]] = []

    def fake_popen(command: list[str], **kwargs: Any) -> subprocess.Popen[str]:
        process: subprocess.Popen[str] = real_popen([sys.executable, "-u", str(worker)], **kwargs)
        spawned.append(process)
        return process

    monkeypatch.setattr(clone_module.shutil, "which", lambda _: "/usr/bin/uv")
    monkeypatch.setattr(clone_module.subprocess, "Popen", fake_popen)

    settings = Settings(tmp_path, tmp_path / "state", ProviderId.SIMULATED)
    voices = VoiceLibrary(settings.voices)
    folder = settings.voices / "me-123456"
    folder.mkdir(parents=True)
    voice = ClonedVoice(
        id="me-123456", name="Me", language=Language.ENGLISH, transcript="Hi.", consent="yes"
    )
    (folder / "voice.json").write_text(voice.model_dump_json(), encoding="utf-8")
    (folder / "sample.wav").write_bytes(b"")

    studio = Studio(settings, FakeProvider(), {VoiceEngineId.CLONE: CloneEngine(voices)})
    created = studio.create_project("Cloned voice")
    studio.edit(
        created.project.id,
        created.etag,
        settings=ProjectSettings(voice=VoiceConfig(engine=VoiceEngineId.CLONE, voice=voice.id)),
        scenes=[SceneDraft(narration="Hello world.", image_prompt="A pool")],
    )
    job = studio.start_voice(created.project.id)
    deadline = time.monotonic() + 5
    while not started_flag.exists():
        assert time.monotonic() < deadline
        time.sleep(0.02)

    closing = threading.Thread(target=studio.close, daemon=True)
    try:
        closing.start()
        closing.join(timeout=5)
        assert not closing.is_alive()
        assert spawned and spawned[0].poll() is not None
        assert studio.job(created.project.id, job.id).state is JobState.CANCELLED
        assert (
            studio.store.load(created.project.id).project.scenes[0].voice.state
            is AssetState.PENDING
        )
    finally:
        if spawned and spawned[0].poll() is None:
            spawned[0].kill()
            spawned[0].wait()


def _fake_clone_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started_flag: Path, release_flag: Path
) -> list[subprocess.Popen[Any]]:
    worker = tmp_path / "wav_clone.py"
    worker.write_text(
        f"""
import json, math, pathlib, struct, sys, time, wave
started = pathlib.Path({str(started_flag)!r})
release = pathlib.Path({str(release_flag)!r})
for line in sys.stdin:
    request = json.loads(line)
    if not started.exists():
        started.write_text("1")
        while not release.exists():
            time.sleep(0.02)
    rate = 16000
    frames = int(0.3 * rate)
    samples = (int(9000 * math.sin(i / rate * 440 * math.tau)) for i in range(frames))
    with wave.open(request["output"], "wb") as wav:
        wav.setparams((1, 2, rate, frames, "NONE", ""))
        wav.writeframes(b"".join(struct.pack("<h", sample) for sample in samples))
    print(json.dumps({{}}), flush=True)
""",
        encoding="utf-8",
    )
    real_popen = subprocess.Popen
    spawned: list[subprocess.Popen[Any]] = []

    def fake_popen(command: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        if isinstance(command, list) and command and command[0] == "uv":
            process: subprocess.Popen[Any] = real_popen(
                [sys.executable, "-u", str(worker)], **kwargs
            )
            spawned.append(process)
            return process
        return real_popen(command, **kwargs)

    monkeypatch.setattr(clone_module.shutil, "which", lambda _: "/usr/bin/uv")
    monkeypatch.setattr(clone_module.subprocess, "Popen", fake_popen)
    return spawned


def _add_cloned_voice(settings: Settings) -> tuple[VoiceLibrary, ClonedVoice]:
    voices = VoiceLibrary(settings.voices)
    folder = settings.voices / "me-123456"
    folder.mkdir(parents=True)
    voice = ClonedVoice(
        id="me-123456", name="Me", language=Language.ENGLISH, transcript="Hi.", consent="yes"
    )
    (folder / "voice.json").write_text(voice.model_dump_json(), encoding="utf-8")
    (folder / "sample.wav").write_bytes(b"")
    return voices, voice


def test_assembling_one_project_waits_for_another_projects_cloned_voice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started_flag = tmp_path / "working"
    release_flag = tmp_path / "release"
    spawned = _fake_clone_worker(tmp_path, monkeypatch, started_flag, release_flag)

    settings = Settings(tmp_path, tmp_path / "state", ProviderId.SIMULATED)
    voices, voice = _add_cloned_voice(settings)
    clone_engine = CloneEngine(voices)
    studio = Studio(
        settings,
        FakeProvider(),
        {VoiceEngineId.KOKORO: ToneVoice(), VoiceEngineId.CLONE: clone_engine},
        transcriber=hears_nothing,
        poll_seconds=0.01,
    )
    try:
        project_b = ready_for_videos(studio, scenes=1)
        assert finish(studio, render(studio, project_b, RenderKind.VIDEOS)).state is JobState.DONE

        created_a = studio.create_project("Cloned narration")
        project_a = created_a.project.id
        studio.edit(
            project_a,
            created_a.etag,
            settings=ProjectSettings(voice=VoiceConfig(engine=VoiceEngineId.CLONE, voice=voice.id)),
            scenes=[
                SceneDraft(narration="First line.", image_prompt="A pool"),
                SceneDraft(narration="Second line.", image_prompt="A rock"),
            ],
        )

        unload_entered = threading.Event()
        original_unload = clone_engine.unload

        def tracked_unload() -> None:
            unload_entered.set()
            original_unload()

        monkeypatch.setattr(clone_engine, "unload", tracked_unload)

        assemble_entered = threading.Event()
        worker_stopped_before_assembly: list[bool] = []
        real_assemble_short = studio_module.assemble_short

        def tracked_assemble(*args: Any, **kwargs: Any) -> str:
            assemble_entered.set()
            worker_stopped_before_assembly.append(spawned[0].poll() is not None)
            return real_assemble_short(*args, **kwargs)

        monkeypatch.setattr(studio_module, "assemble_short", tracked_assemble)

        voice_job = studio.start_voice(project_a)
        deadline = time.monotonic() + 5
        while not started_flag.exists():
            assert time.monotonic() < deadline
            time.sleep(0.02)

        assembly_job = studio.start_assembly(project_b)
        assert unload_entered.wait(timeout=5)
        time.sleep(0.1)
        assert not assemble_entered.is_set()
        assert spawned[0].poll() is None

        release_flag.write_text("1")
        assert finish(studio, assembly_job).state is JobState.DONE
        assert worker_stopped_before_assembly == [True]
        assert studio.store.load(project_b).project.export.state is AssetState.DONE

        assert finish(studio, voice_job).state is JobState.DONE
        assert all(
            scene.voice.state is AssetState.DONE
            for scene in studio.store.load(project_a).project.scenes
        )
    finally:
        release_flag.write_text("1")
        studio.close()
        for process in spawned:
            if process.poll() is None:
                process.kill()
                process.wait()
