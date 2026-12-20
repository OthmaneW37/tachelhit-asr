"""Speech recognisers behind one interface: 16 kHz arrays in, texts out.

`load_recognizer` picks the right class from the checkpoint:
- Whisper (fine-tuned here: Tachelhit speech -> Arabic text, or -> Latin transcription);
- Meta MMS, a CTC model with a Tachelhit (`shi`) adapter: speech -> Latin transcription.
"""

import json
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoConfig,
    AutoProcessor,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)
from transformers.models.wav2vec2.tokenization_wav2vec2 import Wav2Vec2CTCTokenizer

from .data import SAMPLING_RATE
from .device import setup_device
from .lm import decode_logits_with_lm, load_ctc_lm_decoder
from .tifinagh import normalize_latin

MMS_MODEL = "facebook/mms-1b-all"
MMS_LANGUAGE = "shi"
ADAPTER_INFO = "ctc_adapter.json"  # written by train_ctc.py next to the fine-tuned adapter
MAX_WINDOW_SECONDS = 28.0
SILENCE_RMS = 1e-3


class WhisperRecognizer:
    def __init__(self, model: str, language: str = "arabic", task: str = "transcribe", **generation):
        self.device, self.dtype = setup_device()
        self.processor = WhisperProcessor.from_pretrained(model)
        self.model = WhisperForConditionalGeneration.from_pretrained(model, dtype=self.dtype)
        self.model.to(self.device).eval()
        self.generation = {"language": language, "task": task, "max_length": 225, **generation}

    @torch.inference_mode()
    def __call__(self, arrays: list[np.ndarray]) -> list[str]:
        inputs = self.processor.feature_extractor(
            arrays, sampling_rate=SAMPLING_RATE, return_attention_mask=True, return_tensors="pt"
        )
        ids = self.model.generate(
            inputs.input_features.to(self.device, self.dtype),
            attention_mask=inputs.attention_mask.to(self.device),
            **self.generation,
        )
        return [t.strip() for t in self.processor.batch_decode(ids, skip_special_tokens=True)]


def load_mms(base: str = MMS_MODEL, language: str = MMS_LANGUAGE, dtype=torch.float32):
    """MMS model and processor with the adapter of one language."""
    processor = Wav2Vec2Processor(
        Wav2Vec2FeatureExtractor.from_pretrained(base),
        Wav2Vec2CTCTokenizer.from_pretrained(base, target_lang=language),
    )
    model = Wav2Vec2ForCTC.from_pretrained(
        base, target_lang=language, ignore_mismatched_sizes=True, dtype=dtype
    )
    return model, processor


@torch.inference_mode()
def ctc_transcribe(
    model: Wav2Vec2ForCTC,
    processor,
    arrays: list[np.ndarray],
    lm_decoder=None,
    beam_width: int = 50,
) -> list[str]:
    """CTC decoding (greedy or KenLM beam search), spelled with IRCAM letters."""
    texts, _ = ctc_transcribe_with_confidence(
        model, processor, arrays, lm_decoder=lm_decoder, beam_width=beam_width
    )
    return texts


@torch.inference_mode()
def ctc_transcribe_with_confidence(
    model: Wav2Vec2ForCTC,
    processor,
    arrays: list[np.ndarray],
    lm_decoder=None,
    beam_width: int = 50,
) -> tuple[list[str], list[float]]:
    """Decode CTC audio and return (texts, confidences) where confidence is mean non-blank prob."""
    inputs = processor.feature_extractor(
        arrays, sampling_rate=SAMPLING_RATE, padding=True, return_attention_mask=True,
        return_tensors="pt",
    )
    logits = model(
        inputs.input_values.to(model.device, model.dtype),
        attention_mask=inputs.attention_mask.to(model.device),
    ).logits
    # Frames that only cover padding must not be decoded.
    lengths = model._get_feat_extract_output_lengths(inputs.attention_mask.sum(-1))
    logits_f32 = logits.float()
    probs = torch.softmax(logits_f32, dim=-1)
    max_probs, ids = probs.max(dim=-1)
    pad_id = processor.tokenizer.pad_token_id
    confidences: list[float] = []
    for row_ids, row_probs, n in zip(ids.cpu(), max_probs.cpu(), lengths.tolist()):
        valid_ids = row_ids[:n]
        valid_probs = row_probs[:n]
        non_blank = valid_probs[valid_ids != pad_id]
        conf = float(non_blank.mean().item()) if len(non_blank) > 0 else 0.0
        confidences.append(conf)

    if lm_decoder is not None:
        raw_texts = decode_logits_with_lm(
            logits_f32.cpu().numpy(), lengths.tolist(), lm_decoder, beam_width=beam_width
        )
    else:
        ids_cpu = ids.cpu()
        raw_texts = [processor.tokenizer.decode(row[:n]) for row, n in zip(ids_cpu, lengths.tolist())]
    # MMS joins clitics with U+2010 hyphens; the IRCAM spelling separates them with spaces.
    texts = [" ".join(normalize_latin(t).replace("\u2010", " ").split()) for t in raw_texts]
    return texts, confidences


class CTCRecognizer:
    """MMS with its stock adapter, or with one fine-tuned by `train_ctc.py` (pass its folder)."""

    def __init__(
        self,
        model: str = MMS_MODEL,
        language: str = MMS_LANGUAGE,
        lm_path: str | Path | None = None,
        lm_alpha: float = 0.5,
        lm_beta: float = 1.0,
        beam_width: int = 50,
    ):
        self.device, self.dtype = setup_device()
        info = Path(model) / ADAPTER_INFO
        if info.is_file():
            meta = json.loads(info.read_text(encoding="utf-8"))
            self.model, _ = load_mms(meta["base_model"], meta["language"], self.dtype)
            self.processor = Wav2Vec2Processor.from_pretrained(model)
            load_adapter_weights(self.model, Path(model))
        else:
            self.model, self.processor = load_mms(model, language, self.dtype)
        self.model.to(self.device).eval()
        self.lm_decoder = None
        self.beam_width = beam_width
        self.generation: dict = {}
        if lm_path:
            lm_file = Path(lm_path)
            unigrams_file = lm_file.with_suffix(".unigrams.txt")
            unigrams = (
                unigrams_file.read_text(encoding="utf-8").splitlines()
                if unigrams_file.is_file()
                else None
            )
            self.lm_decoder = load_ctc_lm_decoder(
                self.processor, lm_file, unigrams=unigrams, alpha=lm_alpha, beta=lm_beta
            )
            self.generation = {
                "lm_path": str(lm_file),
                "lm_alpha": lm_alpha,
                "lm_beta": lm_beta,
                "beam_width": beam_width,
            }

    def __call__(self, arrays: list[np.ndarray]) -> list[str]:
        return ctc_transcribe(
            self.model, self.processor, arrays,
            lm_decoder=self.lm_decoder, beam_width=self.beam_width,
        )

    def transcribe_with_confidence(self, arrays: list[np.ndarray]) -> tuple[list[str], list[float]]:
        return ctc_transcribe_with_confidence(
            self.model, self.processor, arrays,
            lm_decoder=self.lm_decoder, beam_width=self.beam_width,
        )


def save_adapter(model: Wav2Vec2ForCTC, processor, out_dir: Path, base: str, language: str) -> None:
    """Save only what training changed (a few MB), not the 1 B-parameter base model."""
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    weights = {name: p.detach().float().cpu().contiguous() for name, p in adapter_weights(model)}
    save_file(weights, out_dir / "adapter.safetensors")
    processor.save_pretrained(out_dir)
    info = {"base_model": base, "language": language}
    (out_dir / ADAPTER_INFO).write_text(json.dumps(info, indent=2), encoding="utf-8")


def load_adapter_weights(model: Wav2Vec2ForCTC, folder: Path) -> None:
    from safetensors.torch import load_file

    weights = load_file(folder / "adapter.safetensors")
    expected = {name for name, _ in adapter_weights(model)}
    if set(weights) != expected:
        raise ValueError(f"{folder}: adapter does not match the base model")
    model.load_state_dict(weights, strict=False)


def adapter_weights(model: Wav2Vec2ForCTC) -> list[tuple[str, torch.nn.Parameter]]:
    return [
        (name, p) for name, p in model.named_parameters()
        if "adapter_layer" in name or name.startswith("lm_head")
    ]


class OmniASRRecognizer:
    """Meta Omnilingual ASR v2 LLM variant (`hf-audio/omniasr-llm-1b-v2`, Apache-2.0)."""

    def __init__(self, model: str, language: str = "shi_Latn", max_new_tokens: int = 128):
        from transformers import OmniASRForConditionalGeneration

        self.device, self.dtype = setup_device()
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = OmniASRForConditionalGeneration.from_pretrained(
            model, dtype=self.dtype
        ).to(self.device).eval()
        self.language = language
        self.max_new_tokens = max_new_tokens
        self.generation = {"language": language, "max_new_tokens": max_new_tokens}

    @torch.inference_mode()
    def __call__(self, arrays: list[np.ndarray]) -> list[str]:
        texts: list[str] = []
        for arr in arrays:
            inp = self.processor.apply_transcription_request(audio=arr, language=self.language)
            inp = {
                k: (v.to(self.device, self.dtype) if v.is_floating_point() else v.to(self.device))
                for k, v in inp.items()
            }
            out = self.model.generate(**inp, max_new_tokens=self.max_new_tokens)
            raw = self.processor.batch_decode(out, skip_special_tokens=True)[0]
            texts.append(" ".join(normalize_latin(raw).replace("\u2010", " ").split()))
        return texts


def load_recognizer(
    model: str,
    language: str = "arabic",
    task: str = "transcribe",
    lm_path: str | Path | None = None,
    lm_alpha: float = 0.5,
    lm_beta: float = 1.0,
    beam_width: int = 50,
    **generation,
) -> WhisperRecognizer | CTCRecognizer | OmniASRRecognizer:
    if (Path(model) / ADAPTER_INFO).is_file():
        return CTCRecognizer(
            model, lm_path=lm_path, lm_alpha=lm_alpha, lm_beta=lm_beta, beam_width=beam_width
        )
    model_type = AutoConfig.from_pretrained(model).model_type
    if model_type == "wav2vec2":
        return CTCRecognizer(
            model, lm_path=lm_path, lm_alpha=lm_alpha, lm_beta=lm_beta, beam_width=beam_width
        )
    if model_type == "omniasr":
        lang = language if "_" in language else "shi_Latn"
        return OmniASRRecognizer(model, language=lang)
    return WhisperRecognizer(model, language, task, **generation)


def split_long_audio(array: np.ndarray, max_seconds: float = MAX_WINDOW_SECONDS) -> list[np.ndarray]:
    """Cut long audio into windows, each cut placed at the quietest moment of the window's end."""
    size, frame = int(max_seconds * SAMPLING_RATE), SAMPLING_RATE // 20
    pieces = []
    while len(array) > size:
        tail_start = size * 2 // 3
        tail = array[tail_start:size]
        frames = tail[: len(tail) // frame * frame].reshape(-1, frame)
        quietest = int(np.argmin((frames**2).mean(axis=1)))
        cut = tail_start + quietest * frame + frame // 2
        pieces.append(array[:cut])
        array = array[cut:]
    return [*pieces, array]


def recognize(recognizer, array: np.ndarray, batch_size: int = 8) -> str:
    """Text for a recording of any length; silent windows are skipped (models invent text there)."""
    windows = [
        w for w in split_long_audio(array)
        if len(w) >= SAMPLING_RATE // 10 and float(np.sqrt((w**2).mean())) > SILENCE_RMS
    ]
    texts = []
    for start in range(0, len(windows), batch_size):
        texts += recognizer(windows[start : start + batch_size])
    return " ".join(t for t in texts if t)
