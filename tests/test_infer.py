import numpy as np
import pytest

torch = pytest.importorskip("torch")  # CI runs without PyTorch

from tachelhit_asr.data import SAMPLING_RATE
from tachelhit_asr.infer import recognize, split_long_audio
from tachelhit_asr.pipeline import TachelhitPipeline, read_audio
from tachelhit_asr.train_ctc import ctc_target


def noise(seconds: float) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.normal(0, 0.1, int(seconds * SAMPLING_RATE)).astype("float32")


def test_split_keeps_every_sample_and_cuts_in_the_silence():
    audio = noise(70)
    audio[25 * SAMPLING_RATE : 26 * SAMPLING_RATE] = 0  # a pause inside the first window's tail
    pieces = split_long_audio(audio, 28)
    assert np.array_equal(np.concatenate(pieces), audio)
    assert all(len(p) <= 28 * SAMPLING_RATE for p in pieces)
    assert 25 <= len(pieces[0]) / SAMPLING_RATE <= 26
    assert len(split_long_audio(noise(5))) == 1


def test_recognize_skips_silence_and_joins_windows():
    calls = []

    def fake(arrays):
        calls.append(len(arrays))
        return ["azul"] * len(arrays)

    assert recognize(fake, np.zeros(SAMPLING_RATE, dtype="float32")) == ""
    assert recognize(fake, np.zeros(0, dtype="float32")) == ""
    assert calls == []
    assert recognize(fake, noise(40)) == "azul azul"


def test_pipeline_loads_only_the_requested_model(monkeypatch):
    loaded = []

    def fake_load(model, *args, **kwargs):
        loaded.append(model)
        return lambda arrays: [model] * len(arrays)

    monkeypatch.setattr("tachelhit_asr.pipeline.load_recognizer", fake_load)
    pipeline = TachelhitPipeline(arabic_model="ar", latin_model="azul")
    assert pipeline(noise(1), ("arabic",)) == {"arabic": "ar"}
    assert loaded == ["ar"]
    assert pipeline(noise(1)) == {"tifinagh": "ⴰⵣⵓⵍ", "latin": "azul", "arabic": "ar"}


def test_read_audio_explains_bad_files(tmp_path):
    bad = tmp_path / "clip.m4a"
    bad.write_bytes(b"not audio")
    with pytest.raises(ValueError, match="use wav"):
        read_audio(bad)
    with pytest.raises(ValueError, match="not found"):
        read_audio(tmp_path / "missing.wav")


def test_pipeline_cascade_mt_translates_from_tifinagh(monkeypatch):
    calls = []

    def fake_load(model, *args, **kwargs):
        return lambda arrays: ["azul"] * len(arrays)

    class FakeTranslator:
        def __init__(self, model):
            self.model = model

        def __call__(self, text, target="arabic", **kwargs):
            calls.append((text, target))
            return f"{target}:{text}"

    monkeypatch.setattr("tachelhit_asr.pipeline.load_recognizer", fake_load)
    monkeypatch.setattr("tachelhit_asr.pipeline.NLLBTranslator", FakeTranslator)
    pipeline = TachelhitPipeline(latin_model="mms", lm_path="", mt_model="fake-nllb")
    out = pipeline(noise(1), ("tifinagh", "latin", "arabic", "french"))
    assert out == {
        "tifinagh": "ⴰⵣⵓⵍ",
        "latin": "azul",
        "arabic": "arabic:ⴰⵣⵓⵍ",
        "french": "french:ⴰⵣⵓⵍ",
    }
    assert calls == [("ⴰⵣⵓⵍ", "arabic"), ("ⴰⵣⵓⵍ", "french")]


def test_ctc_target_uses_mms_letters():
    vocab = set("abdefghijklmnqrstuwyzġšεḍḥḫṣṭẓ")
    assert ctc_target("Tiɣrmt, cuf [fr:telefon] 12 x!", vocab) == "tiġrmt šuf telefun ḫ"
