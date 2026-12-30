"""What the pipeline expects from a narration engine."""

from pathlib import Path
from typing import Protocol

from studio_core.schema import Language, VoiceConfig


class VoiceEngine(Protocol):
    def synthesize(self, text: str, language: Language, voice: VoiceConfig, output: Path) -> None:
        """Write the narration of `text` to `output` as a WAV file."""
        ...

    def unload(self) -> None:
        """Free the model's memory once any request in progress finishes."""
        ...

    def close(self) -> None:
        """Stop the engine for shutdown, cutting any request in progress."""
        ...
