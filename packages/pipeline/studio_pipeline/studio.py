"""The studio's use cases. The CLI, the API and the MCP server are thin layers over this class."""

import hashlib
import logging
import shutil
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from filelock import FileLock, Timeout
from studio_assembler.timing import Transcriber, transcribe
from studio_core.compute.base import Account, ComputeProvider, Gpu
from studio_core.errors import NotReadyError, StudioError
from studio_core.media import probe
from studio_core.presets import PRESETS
from studio_core.rules import (
    apply_settings,
    apply_storyboard,
    release_interrupted,
    review_keyframe,
)
from studio_core.schema import (
    MAX_TEXT_LENGTH,
    MAX_TITLE_LENGTH,
    Language,
    Music,
    PresetId,
    Project,
    ProjectSettings,
    Review,
    SceneDraft,
    VoiceConfig,
    VoiceEngineId,
)
from studio_core.store import LoadedProject, ProjectStore
from studio_voice.catalog import voices_for
from studio_voice.library import ClonedVoice, VoiceLibrary

from studio_pipeline.capacity import Capacity, capacities
from studio_pipeline.jobs import (
    Job,
    JobContext,
    JobFiles,
    JobKind,
    JobState,
    JobThread,
    MachineBusyError,
    new_job,
)
from studio_pipeline.local_steps import (
    VoiceEngines,
    assemble_short,
    check_assembly,
    check_narration,
    record_narration,
)
from studio_pipeline.production import (
    Production,
    ProductionFiles,
    ProductionState,
    ProductionThread,
    VideoQuote,
    check_video_approval,
    quote_video,
)
from studio_pipeline.quotes import (
    Approval,
    Quote,
    RenderKind,
    build_tasks,
    check_approval,
    default_gpu,
    make_quote,
    require_tasks,
)
from studio_pipeline.render import RenderBatch
from studio_pipeline.results import recover_unrecorded
from studio_pipeline.settings import Settings

logger = logging.getLogger(__name__)


class Studio:
    def __init__(
        self,
        settings: Settings,
        provider: ComputeProvider,
        engines: VoiceEngines,
        *,
        transcriber: Transcriber = transcribe,
        poll_seconds: float = 1.0,
    ) -> None:
        self.settings = settings
        self.provider = provider
        self.store = ProjectStore(settings.projects, keep_simulated=provider.simulated)
        self.voices = VoiceLibrary(settings.voices)
        self._engines = engines
        self._transcriber = transcriber
        self._poll_seconds = poll_seconds
        self._threads: dict[str, JobThread] = {}
        self._productions: dict[str, ProductionThread] = {}
        self._start_lock = threading.Lock()
        self._stopper = ThreadPoolExecutor(thread_name_prefix="stop")
        self._stop_problem: str | None = None
        """Why the last stop failed, until another one succeeds or a batch takes over."""

    # Projects

    def create_project(
        self,
        title: str,
        *,
        topic: str = "",
        language: Language = Language.ENGLISH,
        preset: PresetId = PresetId.CINEMATIC,
    ) -> LoadedProject:
        title = _check_title(title)
        topic = topic.strip()
        if len(topic) > MAX_TEXT_LENGTH:
            raise StudioError(
                "The topic is too long.", hint=f"Use {MAX_TEXT_LENGTH} characters or fewer."
            )
        look = PRESETS[preset]
        voice = _default_voice(language, preset)
        return self.store.create(
            lambda project_id: Project(
                id=project_id,
                title=title,
                topic=topic,
                language=language,
                preset=preset,
                voice=VoiceConfig(voice=voice),
                captions=look.captions,
            ),
            title=title,
        )

    def edit(
        self,
        project_id: str,
        etag: str,
        *,
        settings: ProjectSettings | None = None,
        scenes: Sequence[SceneDraft] | None = None,
    ) -> LoadedProject:
        """Apply a user edit based on the version identified by `etag`."""

        def change(project: Project) -> None:
            if settings is not None:
                self._apply_settings(project, settings)
            if scenes is not None:
                apply_storyboard(project, scenes)

        return self.store.edit(project_id, etag, change)

    def _apply_settings(self, project: Project, settings: ProjectSettings) -> None:
        language, previous_voice = project.language, project.voice.voice
        apply_settings(project, settings)
        # Built-in voices speak one language, so the same one cannot be kept.
        if (
            project.language is not language
            and project.voice.voice == previous_voice
            and project.voice.engine is VoiceEngineId.KOKORO
        ):
            voice = _default_voice(project.language, project.preset)
            project.voice = project.voice.model_copy(update={"voice": voice})
        if settings.voice is not None or settings.language is not None:
            self._check_voice(project.voice, project.language)

    def delete_project(self, project_id: str) -> None:
        if self.is_busy(project_id):
            raise NotReadyError("A job is running for this project.", hint="Cancel it first.")
        self.store.delete(project_id)

    def review_keyframes(
        self, project_id: str, seen: Mapping[str, str], decision: Review
    ) -> LoadedProject:
        """Record a decision. `seen` maps scene ids to the fingerprint of the picture shown."""

        def change(project: Project) -> None:
            for scene_id, fingerprint in seen.items():
                review_keyframe(project, scene_id, fingerprint, decision)

        return self.store.update(project_id, change)

    def set_music(self, project_id: str, source: Path | None, gain_db: float = -20.0) -> None:
        """Copy a track the user has the rights to into the project, or remove it."""
        folder = self.store.folder(project_id)
        music = None
        if source is not None:
            if probe(source).audio_codec is None:
                raise StudioError(f"{source.name} has no audio.")
            with source.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()[:16]
            # The hash tells the export that the track changed, even under the same file name.
            music = Music(path=f"music/{digest}{source.suffix.lower()}", gain_db=gain_db)
            target = folder / music.path
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(source, target)
        previous = self.store.load(project_id).project.music
        self.store.update(project_id, lambda project: setattr(project, "music", music))
        if previous is not None and (music is None or previous.path != music.path):
            (folder / previous.path).unlink(missing_ok=True)

    # Voices

    def find_voice(self, voice_id: str, speed: float = 1.0) -> VoiceConfig:
        """Settings for a built-in or cloned voice, whichever has this id."""
        cloned = any(voice.id == voice_id for voice in self.voices.list())
        engine = VoiceEngineId.CLONE if cloned else VoiceEngineId.KOKORO
        return VoiceConfig(engine=engine, voice=voice_id, speed=speed)

    def adjust_voice(
        self, current: VoiceConfig, voice_id: str | None, speed: float | None
    ) -> VoiceConfig:
        """Change the voice, its speed or both. What is left out stays the same."""
        if voice_id is not None:
            return self.find_voice(voice_id, speed or current.speed)
        return current.model_copy(update={"speed": speed or current.speed})

    def _check_voice(self, voice: VoiceConfig, language: Language) -> None:
        if voice.engine is VoiceEngineId.CLONE:
            self.voices.get(voice.voice)
            return
        known = [item.id for item in voices_for(language)]
        if voice.voice not in known:
            raise StudioError(
                f"There is no voice '{voice.voice}' for the language '{language.value}'.",
                hint=f"Use one of: {', '.join(known)}.",
            )

    def preview_voice(
        self, text: str, language: Language, voice: VoiceConfig, output: Path
    ) -> None:
        self._check_voice(voice, language)
        self._engines[voice.engine].synthesize(text, language, voice, output)

    def add_voice(
        self, recording: Path, *, name: str, language: Language, transcript: str, consent: bool
    ) -> ClonedVoice:
        """Clone a voice. Without a transcript, the recording is transcribed on this machine."""
        if consent and not transcript.strip():
            words = self._transcriber(recording, language)
            transcript = " ".join(word.text for word in words)
            if not transcript:
                raise StudioError("No speech was recognized in the sample.")
        return self.voices.add(
            recording, name=name, language=language, transcript=transcript, consent=consent
        )

    # Compute

    def account(self) -> Account:
        return self.provider.account()

    def capacities(self, account: Account) -> tuple[Capacity, ...]:
        """How much video the balance covers. Empty when nothing is spent or it is unknown."""
        if self.provider.simulated or account.balance is None:
            return ()
        return capacities(self.provider, account.balance)

    def quote(self, project_id: str, kind: RenderKind, gpu: Gpu | None = None) -> Quote:
        recover_unrecorded(self.store, project_id, simulated=self.provider.simulated)
        loaded = self.store.load(project_id)
        tasks = build_tasks(loaded.project, loaded.root, kind)
        require_tasks(loaded.project, tasks, kind)
        return make_quote(self.provider, tasks, kind, gpu or default_gpu(tasks))

    def stop_compute(self) -> None:
        """Release a machine left behind by a process that died.

        It runs in its own thread, so that Ctrl+C cannot cut it short: `close` waits for its end.
        """
        self._stopper.submit(self._stop_provider).result()

    def _stop_provider(self) -> None:
        with self._compute_lock():
            try:
                self.provider.stop()
            except Exception as error:
                self._stop_problem = str(error)
                raise
            self._stop_problem = None

    # Jobs

    def start_voice(self, project_id: str) -> Job:
        scenes = check_narration(self.store.load(project_id).project)
        return self._launch(
            project_id,
            JobKind.VOICE,
            len(scenes),
            lambda context: record_narration(self.store, self._engines, context),
        )

    def start_render(self, project_id: str, kind: RenderKind, approval: Approval) -> Job:
        loaded = self.store.load(project_id)
        tasks = build_tasks(loaded.project, loaded.root, kind)
        require_tasks(loaded.project, tasks, kind)
        quote = make_quote(self.provider, tasks, kind, approval.gpu)
        limits = check_approval(quote, approval)

        def work(context: JobContext) -> str:
            with self._compute_lock():
                self._stop_problem = None
                batch = RenderBatch(
                    self.store, self.provider, context, poll_seconds=self._poll_seconds
                )
                return batch.run(
                    tasks,
                    approval.gpu,
                    limits,
                    allow_fallback=approval.allow_fallback,
                    open_notebook=approval.open_notebook,
                )

        return self._launch(project_id, JobKind(kind.value), len(tasks), work)

    def start_assembly(self, project_id: str) -> Job:
        check_assembly(self.store.load(project_id).project)

        def work(context: JobContext) -> str:
            # A voice model takes gigabytes that encoding needs. It is loaded again on demand.
            self._unload_engines()
            context.check_cancelled()
            return assemble_short(self.store, self._transcriber, context)

        return self._launch(project_id, JobKind.ASSEMBLE, 1, work)

    # Whole videos

    def quote_video(self, project_id: str, gpu: Gpu | None = None) -> VideoQuote:
        """What it takes to finish this video, narration and pictures included."""
        recover_unrecorded(self.store, project_id, simulated=self.provider.simulated)
        loaded = self.store.load(project_id)
        return quote_video(self.provider, loaded.project, loaded.root, gpu)

    def start_video(self, project_id: str, approval: Approval) -> Production:
        """Do every missing step up to the export. Pictures are not shown to anyone first."""
        check_video_approval(self.quote_video(project_id, approval.gpu), approval)
        if any(job.state is JobState.RUNNING for job in self.jobs(project_id)):
            raise NotReadyError(
                "A job is already running for this project.",
                hint="Wait for it to finish or cancel it.",
            )
        if self._is_making_video(project_id):
            raise NotReadyError("This video is already being made.")
        thread = ProductionThread(self, project_id, approval)
        # Known before it starts: its own jobs are the only ones allowed from then on.
        self._productions[project_id] = thread
        thread.start()
        return thread.production

    def production(self, project_id: str) -> Production | None:
        """The latest video made in one go, whichever process makes it."""
        return ProductionFiles(self.store.folder(project_id)).read()

    def cancel_everything(self, project_id: str) -> bool:
        """Stop the video and the job in progress, in any process. False when there is none."""
        is_making_video = self._is_making_video(project_id)
        if is_making_video:
            ProductionFiles(self.store.folder(project_id)).request_cancel()
        running = [job for job in self.jobs(project_id) if job.state is JobState.RUNNING]
        for job in running:
            self.cancel(project_id, job.id)
        return is_making_video or bool(running)

    def is_busy(self, project_id: str) -> bool:
        return self._is_making_video(project_id) or any(
            job.state is JobState.RUNNING for job in self.jobs(project_id)
        )

    def _is_making_video(self, project_id: str) -> bool:
        production = self.production(project_id)
        return production is not None and production.state is ProductionState.RUNNING

    # Running jobs

    def failure(self, job: Job) -> Exception | None:
        """Why a job started here failed."""
        thread = self._threads.get(job.id)
        return thread.failure if thread else None

    def finish(self) -> None:
        """Wait for everything started here."""
        for production in self._productions.values():
            production.join()
        for thread in self._threads.values():
            thread.join()

    def jobs(self, project_id: str) -> list[Job]:
        """Newest first. Jobs left behind by a dead process are closed on the way."""
        files = self._files(project_id)
        return [self._close_if_orphaned(files, job) for job in files.list()]

    def job(self, project_id: str, job_id: str) -> Job:
        files = self._files(project_id)
        return self._close_if_orphaned(files, files.get(job_id))

    def cancel(self, project_id: str, job_id: str) -> Job:
        """Ask a job to stop, whichever process runs it. The machine is released first.

        A video made in one go stops with it, even when this job ends before it can notice.
        """
        job = self.job(project_id, job_id)
        production = self.production(project_id)
        if (
            production is not None
            and production.state is ProductionState.RUNNING
            and job.started_at >= production.started_at
        ):
            ProductionFiles(self.store.folder(project_id)).request_cancel()
        if job.state is JobState.RUNNING:
            self._files(project_id).request_cancel(job_id)
        return job

    def wait(self, job: Job, timeout: float | None = None) -> bool:
        """Block until a job started here ends. False when `timeout` passes first."""
        thread = self._threads.get(job.id)
        return thread is None or thread.join(timeout)

    def close(self) -> list[str]:
        """Cancel running jobs and wait until their machines are released.

        Returns why, for each machine that could not be confirmed as stopped.
        """
        for production in list(self._productions.values()):
            production.request_cancel()
        for thread in list(self._threads.values()):
            thread.cancel_if_running()
        self._close_engines()
        for production in list(self._productions.values()):
            production.join()
        for thread in list(self._threads.values()):
            thread.cancel_if_running()
            self._close_engines()
            thread.finish()
        self._stopper.shutdown()
        self._close_engines()
        jobs = [thread.job for thread in list(self._threads.values())]
        problems = [
            job.error or job.message
            for job in jobs
            if job.session is not None and not job.session.stopped
        ]
        return [*problems, self._stop_problem] if self._stop_problem else problems

    def _unload_engines(self) -> None:
        for engine in self._engines.values():
            engine.unload()

    def _close_engines(self) -> None:
        for engine in self._engines.values():
            engine.close()

    def _launch(
        self, project_id: str, kind: JobKind, total: int, work: Callable[[JobContext], str]
    ) -> Job:
        own = self._productions.get(project_id)
        if (own is None or not own.is_current()) and self._is_making_video(project_id):
            raise NotReadyError(
                "This video is being made in the background.",
                hint="Wait for it to finish or cancel it.",
            )
        with self._start_lock:
            running = next(
                (job for job in self.jobs(project_id) if job.state is JobState.RUNNING), None
            )
            if running is not None:
                raise NotReadyError(
                    f"A {running.kind.value} job is already running for this project.",
                    hint="Wait for it to finish or cancel it.",
                )
            job = new_job(project_id, kind, total)
            thread = JobThread(self._files(project_id), job, work, self._release_assets)
            self._threads[job.id] = thread
            thread.start()
            return job

    def _release_assets(self, job: Job) -> None:
        self.store.update(job.project_id, release_interrupted)

    def _files(self, project_id: str) -> JobFiles:
        return JobFiles(self.store.folder(project_id))

    def _close_if_orphaned(self, files: JobFiles, job: Job) -> Job:
        thread = self._threads.get(job.id)
        # A job of this process that has ended but still claims to run could not write its file.
        if job.state is not JobState.RUNNING or (thread is not None and not thread.join(0)):
            return job
        lock = files.lock(job.id)
        try:
            lock.acquire(timeout=0)
        except Timeout:
            return job
        try:
            job = files.get(job.id)
            if job.state is not JobState.RUNNING:
                return job
            logger.warning("Job %s was interrupted; cleaning up", job.id)
            session, problem = job.session, None
            if session is not None and not session.stopped:
                try:
                    self.stop_compute()
                    session = session.model_copy(update={"stopped": True})
                except MachineBusyError:
                    # Starting that batch releases what this job left. Look again afterwards.
                    return job
                except StudioError as error:
                    problem = str(error)
            self._release_assets(job)
            closed = job.model_copy(
                update={
                    "state": JobState.INTERRUPTED,
                    "message": "Interrupted. Run the step again to continue where it stopped.",
                    "error": problem,
                    "session": session,
                }
            )
            files.save(closed)
            files.clean(job.id)
            return closed
        finally:
            lock.release()

    @contextmanager
    def _compute_lock(self) -> Iterator[None]:
        """One machine at a time, across every project and process."""
        self.settings.state.mkdir(parents=True, exist_ok=True)
        lock = FileLock(self.settings.state / "compute.lock")
        try:
            lock.acquire(timeout=0)
        except Timeout as error:
            raise MachineBusyError(
                "Another project is using the machine.", hint="Wait for its batch to finish."
            ) from error
        try:
            yield
        finally:
            lock.release()


def _check_title(title: str) -> str:
    cleaned = title.strip()
    if not cleaned:
        raise StudioError("The title cannot be empty.", hint="Give the project a title.")
    if len(cleaned) > MAX_TITLE_LENGTH:
        raise StudioError(
            "The title is too long.", hint=f"Use {MAX_TITLE_LENGTH} characters or fewer."
        )
    return cleaned


def _default_voice(language: Language, preset: PresetId) -> str:
    """Preset voices are English. Other languages start with their first voice."""
    return PRESETS[preset].voice if language is Language.ENGLISH else voices_for(language)[0].id
