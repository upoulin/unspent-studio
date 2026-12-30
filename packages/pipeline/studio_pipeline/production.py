"""Makes a whole video from its storyboard, after a single agreement on what it may cost.

It runs the usual jobs one after the other: narration, keyframes, clips, assembly. The person who
agreed is not there any more, so this waits for a GPU, replaces a lost machine once, and stops as
soon as the rest of the work does not fit in what is left of the approved units.
"""

import hashlib
import json
import logging
import math
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from filelock import FileLock, Timeout
from pydantic import AwareDatetime, ConfigDict, Field, ValidationError, field_validator
from studio_core.compute.base import (
    ComputeProvider,
    ConnectionLostError,
    Gpu,
    GpuUnavailableError,
    Task,
    VideoTask,
)
from studio_core.errors import ApprovalError, NotReadyError, StudioError
from studio_core.fingerprints import motion_prompt
from studio_core.models import VIDEO_MODELS
from studio_core.rules import scenes_needing_voice
from studio_core.schema import AssetState, Model, Project, Review, Scene
from studio_core.store import write_atomic
from studio_core.timing import SCENE_TAIL_SECONDS, longest_scene_seconds, plan_clip, scene_seconds

from studio_pipeline.awake import kept_awake
from studio_pipeline.jobs import (
    Job,
    JobCancelled,
    JobState,
    MachineBusyError,
    has_raw_colab_error,
    scrub_stored_error,
)
from studio_pipeline.quotes import Approval, RenderKind, build_tasks, default_gpu

if TYPE_CHECKING:
    from studio_pipeline.studio import Studio

RETRY_SECONDS = 600.0
"""Colab may block an account that keeps asking for a GPU."""
GPU_ATTEMPTS = 7
_LETTERS_PER_SECOND = 14
_POLL_SECONDS = 0.5
_LOCK_SECONDS = 5
_WORTH_WAITING = (GpuUnavailableError, MachineBusyError)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class VideoQuote:
    """What the rest of a video costs, before its narration and pictures exist."""

    id: str
    clips_gpu: Gpu
    pictures: int
    clips: int
    seconds: float
    minutes: float
    units: float
    suggested_max_units: float
    measured: bool
    simulated: bool


def quote_video(
    provider: ComputeProvider, project: Project, root: Path, gpu: Gpu | None
) -> VideoQuote:
    """Raises when a scene is incomplete, or when there is nothing left to do."""
    _require_complete(project)
    if project.export.state is AssetState.DONE:
        raise NotReadyError("This video is already finished.")
    pictures = build_tasks(project, root, RenderKind.KEYFRAMES)
    clips: list[Task] = [
        _expected_clip(project, scene)
        for scene in project.scenes
        # A finished clip is made again if the new recording lasts longer or shorter.
        if scene.video.state is not AssetState.DONE or scene.voice.state is not AssetState.DONE
    ]
    clips_gpu = gpu or default_gpu(clips)
    estimates = [
        provider.estimate(tasks, on)
        for tasks, on in ((pictures, default_gpu(pictures)), (clips, clips_gpu))
        if tasks
    ]
    units = round(sum(item.units for item in estimates), 2)
    narrations = [scene.narration for scene in project.scenes]
    voice = project.voice.model_dump(mode="json")
    tasks_left = [asdict(task) for task in (*pictures, *clips)]
    content = [provider.name, clips_gpu, narrations, voice, tasks_left]
    canonical = json.dumps(content, sort_keys=True, default=str)
    return VideoQuote(
        id=hashlib.sha256(canonical.encode()).hexdigest()[:12],
        clips_gpu=clips_gpu,
        pictures=len(pictures),
        clips=len(clips),
        seconds=round(sum(_expected_seconds(project, scene) for scene in project.scenes), 1),
        minutes=round(sum(item.minutes for item in estimates), 1),
        units=units,
        suggested_max_units=float(max(1, math.ceil(units * 1.5))),
        measured=all(item.measured for item in estimates),
        simulated=provider.simulated,
    )


def check_video_approval(quote: VideoQuote, approval: Approval) -> None:
    if approval.quote_id != quote.id:
        raise ApprovalError(
            "The work changed since this cost was approved. Nothing was started.",
            hint="Ask for a new estimate and approve it.",
        )
    if not math.isfinite(approval.max_units) or approval.max_units <= 0:
        raise ApprovalError("The unit limit must be a positive number.")
    if approval.max_units < quote.units:
        raise ApprovalError(
            f"The limit of {approval.max_units:g} units is below the estimate of {quote.units:g}.",
            hint="Raise the limit or write fewer scenes.",
        )


def _require_complete(project: Project) -> None:
    if not project.scenes:
        raise NotReadyError("The storyboard is empty.", hint="Add at least one scene.")
    for what, missing in (
        ("Narration", [scene.order for scene in project.scenes if not scene.narration]),
        ("A picture description", [s.order for s in project.scenes if not s.image_prompt]),
    ):
        if missing:
            orders = ", ".join(map(str, missing))
            raise NotReadyError(f"{what} is missing in scene {orders}.")


def _expected_seconds(project: Project, scene: Scene) -> float:
    known = scene_seconds(scene)
    if known is not None:
        return known
    spoken = len(scene.narration) / _LETTERS_PER_SECOND / project.voice.speed
    return max(spoken + SCENE_TAIL_SECONDS, scene.duration_seconds or 0.0)


def _expected_clip(project: Project, scene: Scene) -> VideoTask:
    spec = VIDEO_MODELS[scene.video_model]
    seconds = min(_expected_seconds(project, scene), longest_scene_seconds(scene))
    return VideoTask(
        scene_id=scene.id,
        model=scene.video_model,
        prompt=motion_prompt(project, scene),
        keyframe=Path(),
        frames=spec.frames_for(seconds),
        fps=spec.fps,
        seed=scene.seed,
    )


class ProductionState(StrEnum):
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


class Production(Model):
    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    state: ProductionState = ProductionState.RUNNING
    message: str = "Starting"
    max_units: float
    units_used: float = 0.0
    """By the machines already released. The job in progress has its own count."""
    next_try_at: AwareDatetime | None = None
    """Set while it waits for a GPU. No machine runs meanwhile."""
    error: str | None = None
    started_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    finished_at: AwareDatetime | None = None

    @field_validator("error", mode="after")
    @classmethod
    def _scrub_error(cls, value: str | None) -> str | None:
        return scrub_stored_error(value)


class ProductionFiles:
    """The latest production of one project. Its lock is held for as long as it runs."""

    def __init__(self, project_folder: Path) -> None:
        self._folder = project_folder / "production"
        self._record = self._folder / "latest.json"
        self._cancel = self._folder / "cancel"

    def save(self, production: Production) -> None:
        write_atomic(self._record, (production.model_dump_json(indent=2) + "\n").encode())

    def read(self) -> Production | None:
        try:
            raw = self._record.read_bytes()
            production = Production.model_validate_json(raw)
        except FileNotFoundError:
            return None
        except ValidationError:
            logger.warning("Ignoring an unreadable file: %s", self._record)
            return None
        if has_raw_colab_error(raw):
            with suppress(OSError):
                self.save(production)
        if production.state is not ProductionState.RUNNING or self._is_locked():
            return production
        # Its process died. It may also have ended between the two looks above.
        production = Production.model_validate_json(self._record.read_bytes())
        if production.state is not ProductionState.RUNNING:
            return production
        changes = {
            "state": ProductionState.INTERRUPTED,
            "message": "Interrupted. Finished files were kept: start again to continue.",
        }
        return production.model_copy(update=changes)

    def lock(self) -> FileLock:
        self._folder.mkdir(parents=True, exist_ok=True)
        # Taken by the caller, released by the thread that makes the video.
        return FileLock(self._folder / "running.lock", thread_local=False)

    def request_cancel(self) -> None:
        self._cancel.touch()

    def cancel_requested(self) -> bool:
        return self._cancel.exists()

    def clean(self) -> None:
        self._cancel.unlink(missing_ok=True)

    def _is_locked(self) -> bool:
        lock = self.lock()
        try:
            lock.acquire(timeout=0)
        except Timeout:
            return True
        lock.release()
        return False


class ProductionThread:
    """Makes one video, and guarantees that its record ends in a final state."""

    def __init__(self, studio: "Studio", project_id: str, approval: Approval) -> None:
        self._studio = studio
        self._project_id = project_id
        self._approval = approval
        self._files = ProductionFiles(studio.store.folder(project_id))
        self.production = Production(max_units=approval.max_units)
        self._lock = self._files.lock()
        self._ended = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"video-{project_id}")

    def start(self) -> None:
        try:
            # Someone who only reads the record holds the lock for an instant.
            self._lock.acquire(timeout=_LOCK_SECONDS)
        except Timeout as error:
            self._ended.set()
            raise NotReadyError("This video is already being made.") from error
        try:
            self._files.clean()
            self._files.save(self.production)
            self._thread.start()
        except BaseException:
            self._lock.release()
            self._ended.set()
            raise

    def join(self, timeout: float | None = None) -> bool:
        return self._ended.wait(timeout)

    def is_current(self) -> bool:
        """Whether this thread is the one asking."""
        return threading.current_thread() is self._thread

    def request_cancel(self) -> None:
        if not self._ended.is_set():
            self._files.request_cancel()

    def _run(self) -> None:
        state, message, error = ProductionState.DONE, "The video is ready.", None
        try:
            with kept_awake():
                self._produce()
        except JobCancelled:
            state, message = ProductionState.CANCELLED, "Cancelled. Finished files were kept."
        except Exception as failure:
            state, message, error = ProductionState.FAILED, "Failed", str(failure)
            if not isinstance(failure, StudioError):
                logger.exception("The production of %s crashed", self._project_id)
                error = f"Unexpected error: {failure!r}. See the log for details."
        try:
            self._report(
                state=state,
                message=message,
                error=error,
                next_try_at=None,
                finished_at=datetime.now(UTC),
            )
            self._files.clean()
        finally:
            self._lock.release()
            self._ended.set()

    def _report(self, **changes: object) -> None:
        self.production = self.production.model_copy(update=changes)
        self._files.save(self.production)

    def _produce(self) -> None:
        studio, project_id = self._studio, self._project_id
        if scenes_needing_voice(self._project()):
            self._run_job("Recording the narration", lambda: studio.start_voice(project_id))
        for scene in self._project().scenes:
            # Raises when a line is too long for a clip, before any picture is paid for.
            plan_clip(scene)
        if self._has_work(RenderKind.KEYFRAMES):
            self._render(RenderKind.KEYFRAMES, None)
        self._approve_pictures()
        if self._has_work(RenderKind.VIDEOS):
            self._render(RenderKind.VIDEOS, self._approval.gpu)
        if self._project().export.state is not AssetState.DONE:
            self._run_job("Assembling the video", lambda: studio.start_assembly(project_id))

    def _project(self) -> Project:
        return self._studio.store.load(self._project_id).project

    def _has_work(self, kind: RenderKind) -> bool:
        loaded = self._studio.store.load(self._project_id)
        return bool(build_tasks(loaded.project, loaded.root, kind))

    def _approve_pictures(self) -> None:
        """The person agreed to a video made without looking at its pictures first."""
        self._check_cancelled()
        seen = {
            scene.id: scene.image.fingerprint
            for scene in self._project().scenes
            if scene.image.state is AssetState.DONE
            and scene.image.review is Review.PENDING
            and scene.image.fingerprint
        }
        if seen:
            self._studio.review_keyframes(self._project_id, seen, Review.APPROVED)

    def _render(self, kind: RenderKind, gpu: Gpu | None) -> None:
        name = "pictures" if kind is RenderKind.KEYFRAMES else "clips"
        attempts, was_replaced = 1, False
        while True:
            quote = self._studio.quote(self._project_id, kind, gpu)
            left = round(self.production.max_units - self.production.units_used, 3)
            if quote.estimate.units > left:
                raise StudioError(
                    f"The {name} need about {quote.estimate.units:g} units, and {max(left, 0):g} "
                    f"of the {self.production.max_units:g} approved are left.",
                    hint="Finished files were kept. Approve a new estimate to continue.",
                )
            approval = Approval(quote.id, quote.gpu, left, max_minutes=self._approval.max_minutes)
            start = partial(self._studio.start_render, self._project_id, kind, approval)
            job, failure = self._try_job(f"Rendering the {name}", start)
            if job.state is JobState.DONE:
                return
            is_released = job.session is None or job.session.stopped
            if is_released and isinstance(failure, _WORTH_WAITING) and attempts < GPU_ATTEMPTS:
                attempts += 1
                self._pause(failure.message)
            elif is_released and isinstance(failure, ConnectionLostError) and not was_replaced:
                was_replaced = True
            else:
                raise StudioError(job.error or job.message)

    def _run_job(self, message: str, start: Callable[[], Job]) -> None:
        job, _ = self._try_job(message, start)
        if job.state is not JobState.DONE:
            raise StudioError(job.error or job.message)

    def _try_job(self, message: str, start: Callable[[], Job]) -> tuple[Job, Exception | None]:
        self._check_cancelled()
        self._report(message=message, next_try_at=None)
        started = start()
        while not self._studio.wait(started, timeout=_POLL_SECONDS):
            if self._files.cancel_requested():
                self._studio.cancel(self._project_id, started.id)
        job = self._studio.job(self._project_id, started.id)
        if job.session is not None:
            used = self.production.units_used + job.session.units_used
            self._report(units_used=round(used, 3))
        if job.state is JobState.CANCELLED:
            raise JobCancelled
        return job, self._studio.failure(started)

    def _pause(self, message: str) -> None:
        next_try = datetime.now(UTC) + timedelta(seconds=RETRY_SECONDS)
        self._report(message=message, next_try_at=next_try)
        until = time.monotonic() + RETRY_SECONDS
        while time.monotonic() < until:
            self._check_cancelled()
            time.sleep(min(_POLL_SECONDS, RETRY_SECONDS))

    def _check_cancelled(self) -> None:
        if self._files.cancel_requested():
            raise JobCancelled
