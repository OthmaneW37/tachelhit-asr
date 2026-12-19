"""One object that turns a recording into Tifinagh, Latin and Arabic text.

    from tachelhit_asr.pipeline import TachelhitPipeline
    TachelhitPipeline()("clip.wav")   # {"latin": ..., "tifinagh": ..., "arabic": ...}
"""

from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download

from .data import SAMPLING_RATE, decode_audio
from .infer import load_recognizer, recognize
from .tifinagh import latin_to_tifinagh

ROOT = Path(__file__).resolve().parents[2]
HUB_MODEL = "OthmaneW/tachelhit-asr"  # Whisper at the root, MMS adapter in a subfolder
HUB_ADAPTER_FOLDER = "mms-shi-latin"
OUTPUTS = ("tifinagh", "latin", "arabic")


def _local_or(folder: str, marker: str, fallback: str) -> str:
    path = ROOT / "outputs" / folder
    return str(path) if (path / marker).is_file() else fallback


def default_arabic_model() -> str:
    """The locally trained model when there is one, otherwise the published one."""
    return _local_or("whisper-small-shi2ar", "model.safetensors", HUB_MODEL)


def default_latin_model() -> str:
    """The locally fine-tuned MMS adapter when there is one, otherwise the published one."""
    local = _local_or(HUB_ADAPTER_FOLDER, "adapter.safetensors", "")
    if local:
        return local
    root = snapshot_download(HUB_MODEL, allow_patterns=f"{HUB_ADAPTER_FOLDER}/*")
    return str(Path(root) / HUB_ADAPTER_FOLDER)


def read_audio(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"file not found: {path}")
    try:
        return decode_audio({"path": str(path)})
    except Exception as err:  # libsndfile has no useful error types
        raise ValueError(
            f"cannot read {path.name}: use wav, flac, mp3 or ogg/opus (not m4a, webm or video)"
        ) from err


class TachelhitPipeline:
    """Models are loaded on first use, so asking for Arabic only never downloads MMS."""

    def __init__(self, arabic_model: str | None = None, latin_model: str | None = None):
        self.arabic_model = arabic_model or default_arabic_model()
        self.latin_model = latin_model or default_latin_model()
        self._loaded: dict = {}

    def _recognizer(self, kind: str):
        if kind not in self._loaded:
            if kind == "latin":
                self._loaded[kind] = load_recognizer(self.latin_model)
            else:
                # The repetition guard costs nothing here and stops Whisper's endless loops.
                self._loaded[kind] = load_recognizer(
                    self.arabic_model, "arabic", no_repeat_ngram_size=3
                )
        return self._loaded[kind]

    def __call__(
        self, audio: str | Path | np.ndarray, outputs: tuple[str, ...] = OUTPUTS
    ) -> dict[str, str]:
        """`audio` is a file path or a mono 16 kHz float array, of any length."""
        array = audio if isinstance(audio, np.ndarray) else read_audio(audio)
        result = {}
        if "latin" in outputs or "tifinagh" in outputs:
            latin = recognize(self._recognizer("latin"), array)
            result = {"tifinagh": latin_to_tifinagh(latin), "latin": latin}
        if "arabic" in outputs:
            result["arabic"] = recognize(self._recognizer("arabic"), array)
        return {name: result[name] for name in outputs}


__all__ = ["SAMPLING_RATE", "TachelhitPipeline", "read_audio"]
