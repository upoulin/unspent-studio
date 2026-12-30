"""Kokoro-82M, an Apache-2.0 speech model that runs faster than real time on a laptop CPU."""

import threading
from pathlib import Path

import soundfile
from kokoro_onnx import Kokoro
from studio_core.errors import NotFoundError
from studio_core.schema import Language, VoiceConfig

from studio_voice.catalog import voices_for
from studio_voice.download import cache_dir, fetch

_RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1"
_MODEL = (
    "kokoro-v1.0.int8.onnx",
    "ae315a79b623f244700e4afb9246c46a26066782e049ba174bf3ba433970ee9c",
)
_VOICES = (
    "voices-v1.0.bin",
    "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
)
_ESPEAK_LANGUAGES = {
    Language.SPANISH: "es",
    Language.FRENCH: "fr-fr",
    Language.HINDI: "hi",
    Language.ITALIAN: "it",
    Language.PORTUGUESE: "pt-br",
}


def download_model() -> tuple[Path, Path]:
    folder = cache_dir() / "kokoro-1.1"
    model, voices = (
        fetch(f"{_RELEASE}/{name}", digest, folder / name) for name, digest in (_MODEL, _VOICES)
    )
    return model, voices


class KokoroEngine:
    def __init__(self) -> None:
        self._model: Kokoro | None = None
        self._lock = threading.Lock()

    def synthesize(self, text: str, language: Language, voice: VoiceConfig, output: Path) -> None:
        available = [item.id for item in voices_for(language)]
        if voice.voice not in available:
            raise NotFoundError(
                f"Kokoro has no '{voice.voice}' voice for language '{language.value}'.",
                hint=f"Choose one of: {', '.join(available)}.",
            )
        with self._lock:
            if self._model is None:
                model, voices = download_model()
                self._model = Kokoro(str(model), str(voices))
            samples, rate = self._model.create(
                text,
                voice=voice.voice.replace("-", "_"),
                speed=voice.speed,
                lang=_espeak_language(language, voice.voice),
            )
        soundfile.write(output, samples, rate, subtype="PCM_16")

    def unload(self) -> None:
        with self._lock:
            self._model = None

    def close(self) -> None:
        self.unload()


def _espeak_language(language: Language, voice: str) -> str:
    if language is Language.ENGLISH:
        return "en-gb" if voice.startswith("b") else "en-us"
    return _ESPEAK_LANGUAGES[language]
