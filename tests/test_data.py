import io

import numpy as np
import pytest
import soundfile as sf
from datasets import Dataset

from tachelhit_asr.data import (
    SAMPLING_RATE,
    SOURCES,
    Examples,
    assign_heldout,
    audio_duration,
    decode_audio,
    quality_filter,
)


def wav_bytes(seconds: float, sr: int, channels: int = 1) -> bytes:
    samples = np.zeros((int(seconds * sr), channels), dtype="float32")
    buffer = io.BytesIO()
    sf.write(buffer, samples, sr, format="WAV")
    return buffer.getvalue()


def make_examples(rows: list[tuple[str, float]], source: str = "a") -> Examples:
    audio = Dataset.from_dict({"audio": [{"bytes": wav_bytes(0.1, 16_000)} for _ in rows]})
    return Examples(
        [(audio, "audio")],
        [
            {"part": 0, "index": i, "text": t, "source": source, "duration": d, "group": None}
            for i, (t, d) in enumerate(rows)
        ],
    )


def test_decode_audio_resamples_and_downmixes():
    array = decode_audio({"bytes": wav_bytes(1.0, 8_000, channels=2)})
    assert array.ndim == 1 and array.dtype == np.float32
    assert len(array) == SAMPLING_RATE


def test_audio_duration_reads_header():
    assert audio_duration({"bytes": wav_bytes(0.5, 44_100)}) == pytest.approx(0.5)


def test_assign_heldout_is_deterministic_and_disjoint():
    groups = [f"video{i}" for i in range(20)] * 3
    heldout = {"validation": (10, 0), "test_unseen": (10, 1)}
    assigned = assign_heldout(groups, heldout)
    assert assigned == assign_heldout(list(reversed(groups)), heldout)
    by_split = {s: {g for g, v in assigned.items() if v == s} for s in heldout}
    assert len(by_split["validation"]) == len(by_split["test_unseen"]) == 2
    assert not by_split["validation"] & by_split["test_unseen"]


def test_heldout_splits_never_overlap_within_a_source():
    for name, src in SOURCES.items():
        residues = list(src.heldout.values())
        assert len(set(residues)) == len(residues), name
        assert not set(src.heldout) & set(src.native_splits), name
        assert not src.heldout or src.group_column, name


def test_quality_filter_drops_misaligned_empty_and_long_clips():
    examples = make_examples([
        ("جملة عادية", 2.0),
        ("جملة طويلة جدا لا يمكن أن تقال في نصف ثانية", 0.5),  # misaligned subtitle
        ("   ", 2.0),
        ("قصير", 0.1),
        ("طويل", 31.0),
    ])
    kept = quality_filter(examples, min_duration=0.3, max_duration=30.0, max_chars_per_second=25)
    assert [row["text"] for row in kept.rows] == ["جملة عادية"]
    assert len(quality_filter(examples)) == 3  # defaults: only empty text and > 30 s are dropped
    assert [row["text"] for row in quality_filter(examples, max_chars=5).rows] == ["قصير"]


def test_examples_concat_keeps_each_row_on_its_own_audio():
    first, second = make_examples([("un", 1.0)], "a"), make_examples([("deux", 2.0)], "b")
    merged = Examples.concat([first, second])
    assert len(merged) == 2 and merged.hours() == pytest.approx(3 / 3600)
    item = merged[1]
    assert item["text"] == "deux" and item["source"] == "b"
    assert decode_audio(item["audio"]).shape == (1600,)
    assert merged.rows[1]["part"] == 1 and second.rows[0]["part"] == 0  # inputs are not mutated
