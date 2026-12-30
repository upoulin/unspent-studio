"""The steps that run on this machine: narration and final assembly."""

from collections.abc import Callable, Mapping
from pathlib import Path

from studio_assembler.assemble import SceneMedia, assemble
from studio_assembler.timing import Transcriber, time_words
from studio_core.errors import NotReadyError, StudioError
from studio_core.fingerprints import export_fingerprint, voice_fingerprint
from studio_core.media import probe
from studio_core.rules import scenes_needing_voice
from studio_core.schema import AssetState, CaptionStyle, Project, Scene, VoiceEngineId
from studio_core.store import ProjectStore
from studio_core.timing import plan_clip, scene_seconds
from studio_voice.engine import VoiceEngine

from studio_pipeline.assets import install_file, partial_path
from studio_pipeline.jobs import JobContext

type VoiceEngines = Mapping[VoiceEngineId, VoiceEngine]


def check_narration(project: Project) -> list[Scene]:
    """Scenes to record. Raises when there is nothing to do or a line is missing."""
    if not project.scenes:
        raise NotReadyError("The storyboard is empty.", hint="Add at least one scene.")
    silent = [str(scene.order) for scene in project.scenes if not scene.narration]
    if silent:
        raise NotReadyError(
            f"Narration is missing in scene {', '.join(silent)}.", hint="Write it or remove them."
        )
    scenes = scenes_needing_voice(project)
    if not scenes:
        raise NotReadyError("Every narration is already recorded.")
    return scenes


def record_narration(store: ProjectStore, engines: VoiceEngines, context: JobContext) -> str:
    project_id = context.job.project_id
    loaded = store.load(project_id)
    scenes = check_narration(loaded.project)
    engine = engines[loaded.project.voice.engine]
    for index, scene in enumerate(scenes):
        context.check_cancelled()
        context.report(f"Recording scene {scene.order}", progress=index / len(scenes))
        _set_voice_state(store, project_id, scene.id, AssetState.RUNNING)
        context.check_cancelled()
        partial = partial_path(loaded.root, scene.id, "wav")
        try:
            engine.synthesize(
                scene.narration, loaded.project.language, loaded.project.voice, partial
            )
            seconds = probe(partial).seconds
        except StudioError as error:
            context.check_cancelled()
            _set_voice_state(store, project_id, scene.id, AssetState.FAILED, str(error))
            raise
        fingerprint = voice_fingerprint(loaded.project, scene)
        _save_voice(store, project_id, scene.id, partial, seconds=seconds, fingerprint=fingerprint)
        context.report(completed=index + 1)
    return f"Recorded {len(scenes)} scene{'s' if len(scenes) != 1 else ''}."


def _set_voice_state(
    store: ProjectStore, project_id: str, scene_id: str, state: AssetState, error: str | None = None
) -> None:
    def change(project: Project) -> None:
        scene = project.scene(scene_id)
        if scene is not None:
            scene.voice.state = state
            scene.voice.error = error
            scene.voice.attempts += state is AssetState.RUNNING

    store.update(project_id, change)


def _save_voice(
    store: ProjectStore,
    project_id: str,
    scene_id: str,
    partial: Path,
    *,
    seconds: float,
    fingerprint: str,
) -> None:
    folder = store.folder(project_id)

    def change(project: Project) -> None:
        scene = project.scene(scene_id)
        if scene is None:
            return
        # Edited while it was being recorded: leave it for the next run.
        if voice_fingerprint(project, scene) != fingerprint:
            scene.voice.state = AssetState.PENDING
            return
        scene.voice.path = install_file(
            partial,
            folder,
            f"assets/{scene.id}/voice-{fingerprint}.wav",
            replaces=scene.voice.path,
        )
        scene.voice.fingerprint = fingerprint
        scene.voice.media_seconds = round(seconds, 3)
        scene.voice.state = AssetState.DONE

    store.update(project_id, change)
    partial.unlink(missing_ok=True)


def check_assembly(project: Project) -> None:
    if not project.scenes:
        raise NotReadyError("The storyboard is empty.", hint="Add at least one scene.")
    missing = [
        str(scene.order)
        for scene in project.scenes
        if scene.voice.state is not AssetState.DONE or scene.video.state is not AssetState.DONE
    ]
    if missing:
        raise NotReadyError(
            f"Scene {', '.join(missing)} is not finished.",
            hint="Every scene needs a narration and a clip before assembly.",
        )


def assemble_short(store: ProjectStore, transcriber: Transcriber, context: JobContext) -> str:
    project_id = context.job.project_id
    loaded = store.load(project_id)
    project, root = loaded.project, loaded.root
    check_assembly(project)
    fingerprint = export_fingerprint(project)

    media: list[SceneMedia] = []
    for scene in project.scenes:
        context.check_cancelled()
        context.report(f"Timing captions for scene {scene.order}")
        media.append(_scene_media(project, scene, root, transcriber))

    partial = partial_path(root, "export", "mp4")
    assemble(
        media,
        partial,
        video=project.format,
        captions=project.captions,
        music=project.music,
        music_file=root / project.music.path if project.music else None,
        progress=_forward_progress(context),
    )
    seconds = probe(partial).seconds

    def change(current: Project) -> None:
        if fingerprint is None or export_fingerprint(current) != fingerprint:
            return
        current.export.path = install_file(
            partial, root, f"exports/{project_id}-{fingerprint}.mp4", replaces=current.export.path
        )
        current.export.fingerprint = fingerprint
        current.export.media_seconds = round(seconds, 3)
        current.export.state = AssetState.DONE

    updated = store.update(project_id, change)
    partial.unlink(missing_ok=True)
    context.report(completed=1)
    if updated.project.export.state is not AssetState.DONE:
        raise StudioError("The project changed during assembly.", hint="Assemble it again.")
    return f"Exported a {seconds:.0f} second short."


def _forward_progress(context: JobContext) -> Callable[[float, str], None]:
    def forward(progress: float, message: str) -> None:
        context.report(message, progress=progress)
        context.check_cancelled()

    return forward


def _scene_media(
    project: Project, scene: Scene, root: Path, transcriber: Transcriber
) -> SceneMedia:
    plan = plan_clip(scene)
    seconds = scene_seconds(scene)
    if scene.video.path is None or scene.voice.path is None or seconds is None:
        raise NotReadyError(f"Scene {scene.order} is not finished.")
    narration = root / scene.voice.path
    words = []
    if project.captions is not CaptionStyle.OFF:
        spoken = scene.voice.media_seconds or seconds
        words = time_words(scene.narration, narration, project.language, spoken, transcriber)
    return SceneMedia(
        clip=root / scene.video.path,
        narration=narration,
        seconds=seconds,
        stretch=plan.stretch,
        words=words,
    )
