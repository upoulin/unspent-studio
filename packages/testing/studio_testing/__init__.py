"""Stand-ins and shortcuts for tests that drive a whole studio."""

import math
import struct
import wave
from pathlib import Path

from studio_assembler.timing import Word
from studio_core.compute.fake import FakeProvider
from studio_core.schema import Language, Review, SceneDraft, VoiceConfig
from studio_pipeline.jobs import Job
from studio_pipeline.quotes import Approval, RenderKind
from studio_pipeline.studio import Studio

SECONDS_PER_WORD = 0.3
RATE = 16_000


class ToneVoice:
    """Speaks in beeps, one per word, so tests need no speech model."""

    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.loaded = False

    def synthesize(self, text: str, language: Language, voice: VoiceConfig, output: Path) -> None:
        self.spoken.append(text)
        self.loaded = True
        frames = int(len(text.split()) * SECONDS_PER_WORD * RATE)
        samples = (int(9000 * math.sin(i / RATE * 440 * math.tau)) for i in range(frames))
        with wave.open(str(output), "wb") as file:
            file.setparams((1, 2, RATE, frames, "NONE", ""))
            file.writeframes(b"".join(struct.pack("<h", sample) for sample in samples))

    def unload(self) -> None:
        self.loaded = False

    def close(self) -> None:
        self.unload()


def hears_nothing(recording: Path, language: Language) -> list[Word]:
    return []


def fake(studio: Studio) -> FakeProvider:
    assert isinstance(studio.provider, FakeProvider)
    return studio.provider


def add_project(studio: Studio, scenes: int = 3) -> str:
    created = studio.create_project("Tide pools")
    drafts = [
        SceneDraft(narration=f"This is line number {n}.", image_prompt=f"Pool {n}")
        for n in range(1, scenes + 1)
    ]
    studio.edit(created.project.id, created.etag, scenes=drafts)
    return created.project.id


def finish(studio: Studio, job: Job) -> Job:
    assert studio.wait(job, timeout=60)
    return studio.job(job.project_id, job.id)


def render(studio: Studio, project_id: str, kind: RenderKind) -> Job:
    quote = studio.quote(project_id, kind)
    approval = Approval(quote.id, quote.gpu, max_units=quote.suggested_max_units)
    return studio.start_render(project_id, kind, approval)


def seen(studio: Studio, project_id: str, *scene_ids: str) -> dict[str, str]:
    """The keyframes someone is looking at right now, of these scenes or of all."""
    scenes = studio.store.load(project_id).project.scenes
    return {
        scene.id: scene.image.fingerprint or ""
        for scene in scenes
        if not scene_ids or scene.id in scene_ids
    }


def approve_all(studio: Studio, project_id: str) -> None:
    studio.review_keyframes(project_id, seen(studio, project_id), Review.APPROVED)


def ready_for_videos(studio: Studio, scenes: int = 3) -> str:
    project_id = add_project(studio, scenes)
    finish(studio, studio.start_voice(project_id))
    finish(studio, render(studio, project_id, RenderKind.KEYFRAMES))
    approve_all(studio, project_id)
    return project_id
