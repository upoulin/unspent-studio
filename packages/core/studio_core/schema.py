"""The versioned `project.json` format, the single source of truth of a project."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, model_validator

from studio_core.models import ImageModelChoice, VideoModel

SCHEMA_VERSION: Literal[1] = 1
MAX_TITLE_LENGTH = 120
MAX_TEXT_LENGTH = 2000

Slug = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")]
SceneId = Annotated[str, StringConstraints(pattern=r"^s[0-9a-z]{1,15}$")]
RelativePath = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9_][A-Za-z0-9._-]*(/[A-Za-z0-9_][A-Za-z0-9._-]*)*$")
]
"""Always inside the project folder: `project.json` can come from someone else."""
Title = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TITLE_LENGTH)
]
Text = Annotated[str, StringConstraints(strip_whitespace=True, max_length=MAX_TEXT_LENGTH)]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


def utc_now() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)


class Language(StrEnum):
    ENGLISH = "en"
    SPANISH = "es"
    FRENCH = "fr"
    HINDI = "hi"
    ITALIAN = "it"
    PORTUGUESE = "pt"


class PresetId(StrEnum):
    CINEMATIC = "cinematic"
    IMMERSIVE_POV = "immersive-pov"
    HORROR_MYSTERY = "horror-mystery"
    ANIME = "anime"
    PRODUCT_UGC = "product-ugc"


class VoiceEngineId(StrEnum):
    KOKORO = "kokoro"
    CLONE = "qwen3-tts"


class CaptionStyle(StrEnum):
    POP = "pop"
    CLEAN = "clean"
    OFF = "off"


class AssetState(StrEnum):
    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class Review(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class VideoFormat(Model):
    width: Literal[1080] = 1080
    height: Literal[1920] = 1920
    fps: Literal[30] = 30


class VoiceConfig(Model):
    engine: VoiceEngineId = VoiceEngineId.KOKORO
    voice: Slug = "af-heart"
    speed: Annotated[float, Field(ge=0.7, le=1.4)] = 1.0


class Music(Model):
    path: RelativePath
    gain_db: Annotated[float, Field(ge=-40, le=0)] = -20.0


class Asset(Model):
    """One generated file and what it took to make it."""

    state: AssetState = AssetState.PENDING
    path: RelativePath | None = None
    fingerprint: str | None = None
    """Hash of the inputs that produced the file. A mismatch means the file is outdated."""
    attempts: Annotated[int, Field(ge=0)] = 0
    error: str | None = None
    compute_seconds: Annotated[float, Field(ge=0)] = 0.0
    units: Annotated[float, Field(ge=0)] = 0.0
    simulated: bool = False
    """A placeholder made without a GPU. It never counts as a real render."""


class TimedAsset(Asset):
    media_seconds: Annotated[float, Field(ge=0)] | None = None


class ImageAsset(Asset):
    review: Review = Review.PENDING


class Scene(Model):
    id: SceneId
    order: Annotated[int, Field(ge=1)]
    narration: Text = ""
    image_prompt: Text = ""
    motion_prompt: Text = ""
    duration_seconds: Annotated[float, Field(ge=1, le=15)] | None = None
    """Minimum length. The scene still grows to fit its narration."""
    video_model: VideoModel = VideoModel.WAN22
    seed: Annotated[int, Field(ge=0, lt=2**32)] = 0
    voice: TimedAsset = Field(default_factory=TimedAsset)
    image: ImageAsset = Field(default_factory=ImageAsset)
    video: TimedAsset = Field(default_factory=TimedAsset)


class Project(Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    revision: Annotated[int, Field(ge=0)] = 0
    id: Slug
    title: Title
    topic: Text = ""
    language: Language = Language.ENGLISH
    format: VideoFormat = Field(default_factory=VideoFormat)
    preset: PresetId = PresetId.CINEMATIC
    image_model: ImageModelChoice = ImageModelChoice.RECOMMENDED
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
    music: Music | None = None
    captions: CaptionStyle = CaptionStyle.POP
    created_at: AwareDatetime = Field(default_factory=utc_now)
    updated_at: AwareDatetime = Field(default_factory=utc_now)
    scenes: Annotated[list[Scene], Field(max_length=30)] = Field(default_factory=list)
    export: TimedAsset = Field(default_factory=TimedAsset)

    @model_validator(mode="before")
    @classmethod
    def _read_model_kept_per_scene(cls, data: object) -> object:
        """Early versions kept the picture model in each scene. They only had one."""
        if not isinstance(data, dict) or not isinstance(data.get("scenes"), list):
            return data
        scenes = data["scenes"]
        models = [s["image_model"] for s in scenes if isinstance(s, dict) and "image_model" in s]
        if not models:
            return data
        kept = [
            {key: value for key, value in scene.items() if key != "image_model"}
            if isinstance(scene, dict)
            else scene
            for scene in scenes
        ]
        return {"image_model": models[0], **data, "scenes": kept}

    @model_validator(mode="after")
    def _scenes_are_consistent(self) -> Self:
        ids = [scene.id for scene in self.scenes]
        if len(ids) != len(set(ids)):
            raise ValueError("scene ids must be unique")
        orders = [scene.order for scene in self.scenes]
        if orders != list(range(1, len(orders) + 1)):
            raise ValueError("scenes must be listed in order, numbered 1, 2, 3...")
        return self

    def scene(self, scene_id: str) -> Scene | None:
        return next((scene for scene in self.scenes if scene.id == scene_id), None)


class SceneDraft(Model):
    """The part of a scene a person or an assistant writes."""

    id: SceneId | None = None
    """Keep the id of an existing scene to keep its finished files."""
    narration: Text
    image_prompt: Text
    motion_prompt: Text = ""
    duration_seconds: Annotated[float, Field(ge=1, le=15)] | None = None
    video_model: VideoModel = VideoModel.WAN22
    seed: Annotated[int, Field(ge=0, lt=2**32)] | None = None


class ProjectSettings(Model):
    """Project fields that can be edited. Fields left out keep their value."""

    title: Title | None = None
    topic: Text | None = None
    language: Language | None = None
    preset: PresetId | None = None
    image_model: ImageModelChoice | None = None
    voice: VoiceConfig | None = None
    captions: CaptionStyle | None = None
