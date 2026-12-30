"""Request and response bodies. `apps/web/src/lib/api-types.ts` mirrors this file."""

import shutil
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field
from studio_core.compute.base import Account, Estimate, Gpu
from studio_core.models import IMAGE_MODELS, VIDEO_MODELS, ImageModel, VideoModel
from studio_core.presets import PRESETS
from studio_core.schema import (
    CaptionStyle,
    Language,
    PresetId,
    Project,
    ProjectSettings,
    SceneDraft,
    Text,
    Title,
    VoiceConfig,
)
from studio_core.store import LoadedProject
from studio_core.timing import MAX_STRETCH, is_too_long, longest_scene_seconds, scene_seconds
from studio_pipeline.capacity import Capacity
from studio_pipeline.jobs import Job
from studio_pipeline.production import Production
from studio_pipeline.quotes import DEFAULT_MAX_MINUTES, Quote, RenderKind
from studio_voice.catalog import VOICES
from studio_voice.library import CONSENT_STATEMENT, ClonedVoice


class ErrorView(BaseModel):
    code: str
    message: str
    hint: str


class SceneTiming(BaseModel):
    seconds: float | None
    max_seconds: float
    too_long: bool


class ProjectView(BaseModel):
    project: Project
    etag: str
    warnings: list[str]
    timing: dict[str, SceneTiming]
    """By scene id."""

    @classmethod
    def of(cls, loaded: LoadedProject) -> "ProjectView":
        timing = {
            scene.id: SceneTiming(
                seconds=scene_seconds(scene),
                max_seconds=longest_scene_seconds(scene),
                too_long=is_too_long(scene),
            )
            for scene in loaded.project.scenes
        }
        return cls(
            project=loaded.project, etag=loaded.etag, warnings=loaded.warnings, timing=timing
        )


class ProjectSummary(BaseModel):
    id: str
    title: str
    preset: PresetId
    language: Language
    updated_at: datetime
    scene_count: int
    clips_done: int
    exported: bool
    cover: str | None
    """Path of the first finished keyframe."""


class NewProject(BaseModel):
    title: Title
    topic: Text = ""
    language: Language = Language.ENGLISH
    preset: PresetId = PresetId.CINEMATIC


class ProjectEdit(BaseModel):
    """A user edit, based on the version identified by `etag`."""

    etag: str
    settings: ProjectSettings | None = None
    scenes: list[SceneDraft] | None = None


class ReviewRequest(BaseModel):
    keyframes: Annotated[dict[str, str], Field(min_length=1)]
    """Scene id to the fingerprint of the picture on screen, so nobody approves an unseen one."""
    decision: Literal["approved", "rejected"]


class QuoteRequest(BaseModel):
    kind: RenderKind
    gpu: Gpu | None = None


class QuoteView(BaseModel):
    id: str
    kind: RenderKind
    gpu: Gpu
    scene_ids: list[str]
    estimate: Estimate
    suggested_max_units: float

    @classmethod
    def of(cls, quote: Quote) -> "QuoteView":
        return cls(
            id=quote.id,
            kind=quote.kind,
            gpu=quote.gpu,
            scene_ids=list(quote.scene_ids),
            estimate=quote.estimate,
            suggested_max_units=quote.suggested_max_units,
        )


class RenderRequest(BaseModel):
    kind: RenderKind
    quote_id: str
    gpu: Gpu
    max_units: Annotated[float, Field(gt=0)]
    max_minutes: Annotated[float, Field(gt=0, le=720)] = DEFAULT_MAX_MINUTES
    allow_fallback: bool = True


class ComputeView(BaseModel):
    provider: str
    simulated: bool
    account: Account
    capacities: tuple[Capacity, ...]


class AssistantServer(BaseModel):
    """How an assistant on this computer starts the MCP server of this studio."""

    command: str
    args: list[str]

    @classmethod
    def build(cls) -> "AssistantServer":
        root = str(Path(__file__).resolve().parents[3])
        # Applications opened from a desktop often have a shorter PATH than a terminal.
        command = shutil.which("uv") or "uv"
        run = ["run", "--quiet", "--no-dev", "--directory", root]
        return cls(command=command, args=[*run, "unspent", "mcp"])


class PresetView(BaseModel):
    id: PresetId
    name: str
    summary: str
    captions: CaptionStyle
    voice: str
    image_model: ImageModel


class VoiceView(BaseModel):
    id: str
    name: str
    language: Language
    description: str


class ImageModelView(BaseModel):
    id: ImageModel
    label: str
    license: str
    summary: str


class VideoModelView(BaseModel):
    id: VideoModel
    label: str
    license: str
    max_scene_seconds: float


class Catalogue(BaseModel):
    presets: list[PresetView]
    voices: list[VoiceView]
    image_models: list[ImageModelView]
    video_models: list[VideoModelView]
    consent_statement: str

    @classmethod
    def build(cls) -> "Catalogue":
        return cls(
            presets=[
                PresetView(
                    id=preset_id,
                    name=preset.name,
                    summary=preset.summary,
                    captions=preset.captions,
                    voice=preset.voice,
                    image_model=preset.image_model,
                )
                for preset_id, preset in PRESETS.items()
            ],
            voices=[
                VoiceView(
                    id=voice.id,
                    name=voice.name,
                    language=voice.language,
                    description=voice.description,
                )
                for voice in VOICES
            ],
            image_models=[
                ImageModelView(
                    id=image_id,
                    label=image_spec.label,
                    license=image_spec.license,
                    summary=image_spec.summary,
                )
                for image_id, image_spec in IMAGE_MODELS.items()
            ],
            video_models=[
                VideoModelView(
                    id=model_id,
                    label=spec.label,
                    license=spec.license,
                    max_scene_seconds=spec.max_seconds * MAX_STRETCH,
                )
                for model_id, spec in VIDEO_MODELS.items()
            ],
            consent_statement=CONSENT_STATEMENT,
        )


class VoicePreview(BaseModel):
    text: Annotated[str, Field(min_length=1, max_length=300)]
    language: Language
    voice: VoiceConfig


class ClonedVoiceView(BaseModel):
    id: str
    name: str
    language: Language
    created_at: datetime

    @classmethod
    def of(cls, voice: ClonedVoice) -> "ClonedVoiceView":
        return cls(
            id=voice.id, name=voice.name, language=voice.language, created_at=voice.created_at
        )


class ProjectEvent(BaseModel):
    type: Literal["project"] = "project"
    project_id: str
    etag: str


class JobEvent(BaseModel):
    type: Literal["job"] = "job"
    job: Job


class VideoEvent(BaseModel):
    type: Literal["video"] = "video"
    project_id: str
    video: Production


type Event = ProjectEvent | JobEvent | VideoEvent
