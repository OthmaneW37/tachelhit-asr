"""One object that turns a recording into Tifinagh, Latin, Arabic and French text.

    from tachelhit_asr.pipeline import TachelhitPipeline
    TachelhitPipeline()("clip.wav")
    # {"tifinagh": ..., "latin": ..., "arabic": ..., "french": ...}
"""

from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download

from .data import SAMPLING_RATE, decode_audio
from .infer import load_recognizer, recognize
from .tifinagh import latin_to_tifinagh
from .translate import NLLBTranslator

ROOT = Path(__file__).resolve().parents[2]
HUB_MODEL = "OthmaneW/tachelhit-asr"  # Whisper at root; MMS, KenLM and NLLB-200 in subfolders
HUB_ADAPTER_FOLDER = "mms-shi-latin"
HUB_LM_FOLDER = "lm"
HUB_MT_FOLDER = "nllb-shi2ar"
OUTPUTS = ("tifinagh", "latin", "arabic")
ALL_OUTPUTS = ("tifinagh", "latin", "arabic", "french", "english")


def _local_or(folder: str, marker: str, fallback: str) -> str:
    path = ROOT / "outputs" / folder
    return str(path) if (path / marker).is_file() else fallback


def _hub_subfolder(folder: str) -> str:
    root = snapshot_download(HUB_MODEL, allow_patterns=f"{folder}/*")
    return str(Path(root) / folder)


def default_arabic_model() -> str:
    """The locally trained Whisper model when there is one, otherwise the published one."""
    return _local_or("whisper-small-shi2ar", "model.safetensors", HUB_MODEL)


def default_latin_model() -> str:
    """Prefer the best local MMS adapter (v2-final > v2 > v1), otherwise the published one."""
    for folder in ("mms-shi-latin-v2-final", "mms-shi-latin-v2", HUB_ADAPTER_FOLDER):
        local = _local_or(folder, "adapter.safetensors", "")
        if local:
            return local
    return _hub_subfolder(HUB_ADAPTER_FOLDER)


def _has_lm_deps() -> bool:
    try:
        import kenlm  # noqa: F401
        import pyctcdecode  # noqa: F401
    except ImportError:
        return False
    return True


def default_lm_path() -> str | None:
    """Return the local Tachelhit KenLM path, or fetch it from the Hub if LM deps are installed."""
    if not _has_lm_deps():
        return None
    path = ROOT / "outputs" / "lm" / "tachelhit_3gram.arpa"
    if path.is_file():
        return str(path)
    try:
        downloaded = Path(_hub_subfolder(HUB_LM_FOLDER)) / "tachelhit_3gram.arpa"
        return str(downloaded) if downloaded.is_file() else None
    except (OSError, ValueError, RuntimeError):
        return None


def default_mt_model() -> str | None:
    """Prefer the local Souss-adapted NLLB-200 translator, otherwise fetch it from the Hub."""
    local = _local_or(HUB_MT_FOLDER, "model.safetensors", "")
    if local:
        return local
    return f"hub://{HUB_MODEL}/{HUB_MT_FOLDER}"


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
    """Models are loaded on first use.

    By default (unless `arabic_model` is explicitly overridden to a Whisper checkpoint), Arabic,
    French and English translations run in cascade from the Tifinagh transcription via our
    Souss-adapted NLLB-200 translator (`nllb-shi2ar/`).
    """

    def __init__(
        self,
        arabic_model: str | None = None,
        latin_model: str | None = None,
        lm_path: str | None = None,
        lm_alpha: float = 0.4,
        lm_beta: float = 0.0,
        mt_model: str | None = None,
    ):
        self.arabic_model = arabic_model or default_arabic_model()
        self._latin_model = latin_model
        self._lm_path = lm_path  # None = auto-detect lazily, "" = explicitly disabled
        self.lm_alpha = lm_alpha
        self.lm_beta = lm_beta
        # Respect explicit Whisper override when mt_model is not explicitly requested.
        if mt_model is not None:
            self.mt_model: str | None = mt_model or None
        elif arabic_model is not None:
            self.mt_model = None
        else:
            self.mt_model = default_mt_model()
        self._loaded: dict = {}

    @property
    def latin_model(self) -> str:
        if self._latin_model is None:
            self._latin_model = default_latin_model()
        return self._latin_model

    @property
    def lm_path(self) -> str | None:
        if self._lm_path is None:
            self._lm_path = default_lm_path() or ""
        return self._lm_path or None

    def _recognizer(self, kind: str):
        if kind not in self._loaded:
            if kind == "latin":
                kwargs = {}
                if self.lm_path:
                    kwargs = {
                        "lm_path": self.lm_path,
                        "lm_alpha": self.lm_alpha,
                        "lm_beta": self.lm_beta,
                    }
                self._loaded[kind] = load_recognizer(self.latin_model, **kwargs)
            else:
                # The repetition guard costs nothing here and stops Whisper's endless loops.
                self._loaded[kind] = load_recognizer(
                    self.arabic_model, "arabic", no_repeat_ngram_size=3
                )
        return self._loaded[kind]

    def _translator(self) -> NLLBTranslator:
        if "mt" not in self._loaded:
            if not self.mt_model:
                raise ValueError("No text translation model configured (pass mt_model=...).")
            target = (
                _hub_subfolder(HUB_MT_FOLDER)
                if self.mt_model == f"hub://{HUB_MODEL}/{HUB_MT_FOLDER}"
                else self.mt_model
            )
            self._loaded["mt"] = NLLBTranslator(target)
        return self._loaded["mt"]

    def __call__(
        self, audio: str | Path | np.ndarray, outputs: tuple[str, ...] = OUTPUTS
    ) -> dict[str, str]:
        """`audio` is a file path or a mono 16 kHz float array, of any length."""
        array = audio if isinstance(audio, np.ndarray) else read_audio(audio)
        result: dict[str, str] = {}
        need_cascade = any(o in outputs for o in ("french", "english")) or (
            "arabic" in outputs and self.mt_model is not None
        )
        if "latin" in outputs or "tifinagh" in outputs or need_cascade:
            latin = recognize(self._recognizer("latin"), array)
            result["latin"] = latin
            result["tifinagh"] = latin_to_tifinagh(latin)
        if "arabic" in outputs:
            if self.mt_model is not None:
                result["arabic"] = self._translator()(result["tifinagh"], target="arabic")
            else:
                result["arabic"] = recognize(self._recognizer("arabic"), array)
        for lang in ("french", "english"):
            if lang in outputs:
                result[lang] = self._translator()(result["tifinagh"], target=lang)
        return {name: result[name] for name in outputs}


__all__ = ["ALL_OUTPUTS", "OUTPUTS", "SAMPLING_RATE", "TachelhitPipeline", "read_audio"]
