"""Dataset loading: every source is mapped to a common {audio, text, source, duration, group} format.

Audio stays as undecoded bytes inside the memory-mapped Arrow files and is decoded on the fly,
so nothing is copied or cached on disk beyond the Hub download.

Usage (statistics only):
    python -m tachelhit_asr.data --sources dahimi tutlait_souss --split train
"""

import argparse
import io
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from datasets import Audio, Dataset, load_dataset

from .text import clean_arabic_target
from .tifinagh import tifinagh_to_latin

SAMPLING_RATE = 16_000


@dataclass(frozen=True)
class Source:
    repo: str
    task: str  # "translation" (Arabic text) or "transcription" (Tachelhit text)
    script: str  # script of the text, also the name of its normaliser: "arabic" or "latin"
    audio_column: str = "audio"
    text_column: str = "text"
    # Dotted paths reach into struct columns, e.g. "metadata.duration".
    duration_column: str | None = None
    # Optional (column, value) filter, e.g. keep only the Souss (Tachelhit) accent.
    filter_column: str | None = None
    filter_value: str | None = None
    # What a held-out split must not share with training: a speaker, a film, a sentence.
    group_column: str | None = None
    native_splits: tuple[str, ...] = ("train",)
    # Splits carved out of the native train split: name -> (modulus, residue) over sorted groups.
    heldout: dict[str, tuple[int, int]] = field(default_factory=dict)
    text_fn: Callable[[str], str] | None = None


SOURCES: dict[str, Source] = {
    # ~15 h of Tachelhit from 60 subtitled films; text is an Arabic translation. Apache-2.0.
    # The native test split shares all its films (and 19% of its sentences) with train, so two
    # groups of 6 films are held out: "validation" for model selection, "test_unseen" for reporting.
    "dahimi": Source(
        "SoufianeDahimi/Tamazight-ASR-Dataset-v2", "translation", "arabic",
        duration_column="metadata.duration", group_column="metadata.source",
        native_splits=("train", "test"),
        heldout={"validation": (10, 0), "test_unseen": (10, 1)}, text_fn=clean_arabic_target,
    ),
    # Crowdsourced Moroccan Tamazight with Arabic translations; keep Souss speakers. CC-BY-4.0.
    "tutlait_souss": Source(
        "Ma-OpenHub/Tutlait-v1", "translation", "arabic",
        duration_column="duration", filter_column="accent", filter_value="souss",
        group_column="speaker_id", native_splits=("train", "validation", "test"),
        text_fn=clean_arabic_target,
    ),
    # 1.2 h read by 24 speakers, Tachelhit written in Arabic script (Atouf et al., 2025). MIT.
    # Every speaker reads the same sentences: held-out speakers, not held-out sentences.
    "tachelhiyt_darija": Source(
        "NoureddineMOR/tachelhiyt-darija", "transcription", "arabic",
        audio_column="tachelhit_audio", text_column="tachelhit_transcript",
        group_column="tachelhit_speaker", heldout={"validation": (6, 1), "test": (6, 0)},
        text_fn=clean_arabic_target,
    ),
    # 0.9 h of Tachelhit with a Latin transcription and an Arabic translation. Apache-2.0.
    "aitdihim_latin": Source(
        "aitdihimnassim/Tamazight-Arabic-Translation", "transcription", "latin",
        audio_column="segments", text_column="A_Transcription-txt-zgh-Latn",
        group_column="A_Transcription-txt-zgh-Latn",
        heldout={"validation": (10, 1), "test": (10, 0)},
    ),
    "aitdihim_arabic": Source(
        "aitdihimnassim/Tamazight-Arabic-Translation", "translation", "arabic",
        audio_column="segments", text_column="A_Translation-gls-ar",
        group_column="A_Transcription-txt-zgh-Latn",  # same split as aitdihim_latin
        heldout={"validation": (10, 1), "test": (10, 0)}, text_fn=clean_arabic_target,
    ),
    # 1.4 h of Standard Moroccan Amazigh read by one Souss speaker, Tifinagh text. Apache-2.0.
    "tosd": Source(
        "Tamazight-NLP/TOSD", "transcription", "latin",
        duration_column="duration", group_column="text",
        heldout={"validation": (10, 1), "test": (10, 0)}, text_fn=tifinagh_to_latin,
    ),
}


class Examples:
    """Map-style dataset over one or more Hub datasets; rows hold everything except the audio."""

    def __init__(self, parts: list[tuple[Dataset, str]], rows: list[dict]):
        self.parts = parts  # (dataset, audio column)
        self.rows = rows  # {"part", "index", "text", "source", "duration", "group"}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        row = self.rows[i]
        dataset, audio_column = self.parts[row["part"]]
        return {
            "audio": dataset[row["index"]][audio_column],
            "text": row["text"],
            "source": row["source"],
            "duration": row["duration"],
            "group": row["group"],
        }

    def filter(self, keep: Callable[[dict], bool]) -> "Examples":
        return Examples(self.parts, [row for row in self.rows if keep(row)])

    def hours(self) -> float:
        return sum(row["duration"] for row in self.rows) / 3600

    @staticmethod
    def concat(items: list["Examples"]) -> "Examples":
        parts: list[tuple[Dataset, str]] = []
        rows: list[dict] = []
        for item in items:
            rows += [{**row, "part": row["part"] + len(parts)} for row in item.rows]
            parts += item.parts
        return Examples(parts, rows)


def decode_audio(audio: dict) -> np.ndarray:
    """Decode raw audio bytes to mono float32 at 16 kHz (avoids the torchcodec/FFmpeg dependency)."""
    source = io.BytesIO(audio["bytes"]) if audio.get("bytes") else audio["path"]
    array, sr = sf.read(source, dtype="float32")
    if array.ndim > 1:
        array = array.mean(axis=1)
    if sr != SAMPLING_RATE:
        array = soxr.resample(array, sr, SAMPLING_RATE)
    return array


def audio_duration(audio: dict) -> float:
    """Duration in seconds, read from the file header without decoding the samples."""
    source = io.BytesIO(audio["bytes"]) if audio.get("bytes") else audio["path"]
    return sf.info(source).duration


def assign_heldout(groups: list, heldout: dict[str, tuple[int, int]]) -> dict:
    """Map each held-out group to its split: the i-th sorted group goes where i % modulus == residue."""
    assigned = {}
    for i, group in enumerate(sorted(set(groups))):
        for split, (modulus, residue) in heldout.items():
            if i % modulus == residue:
                assigned[group] = split
    return assigned


def _column(ds: Dataset, path: str) -> list:
    head, *keys = path.split(".")
    values = list(ds[head])
    for key in keys:
        values = [v[key] for v in values]
    return values


def load_source(name: str, split: str, max_samples: int | None = None, seed: int = 0) -> Examples:
    src = SOURCES[name]
    if split not in src.native_splits and split not in src.heldout:
        available = sorted({*src.native_splits, *src.heldout})
        raise ValueError(f"source {name!r} has no split {split!r}; available: {available}")
    native = split if split in src.native_splits else "train"
    ds = load_dataset(src.repo, split=native)

    keep = np.ones(len(ds), dtype=bool)
    if src.filter_column:
        keep &= np.array([v == src.filter_value for v in _column(ds, src.filter_column)])
    groups = _column(ds, src.group_column) if src.group_column else [None] * len(ds)
    if native == "train" and src.heldout:
        assigned = assign_heldout(groups, src.heldout)
        keep &= np.array([assigned.get(g, "train") == split for g in groups])
    indices = np.flatnonzero(keep)
    if max_samples and len(indices) > max_samples:
        indices = np.sort(np.random.default_rng(seed).choice(indices, max_samples, replace=False))

    audio = ds.select_columns([src.audio_column])
    audio = audio.cast_column(src.audio_column, Audio(decode=False))
    texts = _column(ds, src.text_column)
    durations = _column(ds, src.duration_column) if src.duration_column else None
    rows = []
    for i in map(int, indices):
        text = texts[i] or ""
        rows.append({
            "part": 0,
            "index": i,
            "text": src.text_fn(text) if src.text_fn else text,
            "source": name,
            "duration": float(
                durations[i] if durations else audio_duration(audio[i][src.audio_column])
            ),
            "group": None if groups[i] is None else str(groups[i]),
        })
    return Examples([(audio, src.audio_column)], rows)


def load_mixture(names: list[str], split: str, max_samples: int | None = None) -> Examples:
    """Concatenate sources; `max_samples` applies to each source."""
    return Examples.concat([load_source(n, split, max_samples) for n in names])


def load_pseudo_labels(manifest_path: str | Path, max_hours: float | None = None) -> Examples:
    """Load filtered pseudo-labels zero-copy from a JSONL produced by `scripts/pseudo_label.py`."""
    records = [
        json.loads(line)
        for line in Path(manifest_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if max_hours is not None:
        # Prioritise highest-confidence clips when capping pseudo-label volume.
        records.sort(key=lambda r: r.get("confidence", 0.0), reverse=True)
        selected, total_sec = [], 0.0
        for r in records:
            if total_sec + r["duration"] > max_hours * 3600:
                continue
            selected.append(r)
            total_sec += r["duration"]
        records = selected

    by_source: dict[tuple[str, str], list[dict]] = {}
    for r in records:
        by_source.setdefault((r["source"], r.get("split", "train")), []).append(r)

    parts: list[tuple[Dataset, str]] = []
    rows: list[dict] = []
    for (name, split), items in by_source.items():
        src = SOURCES[name]
        native = split if split in src.native_splits else "train"
        ds = load_dataset(src.repo, split=native).select_columns([src.audio_column])
        ds = ds.cast_column(src.audio_column, Audio(decode=False))
        part_idx = len(parts)
        parts.append((ds, src.audio_column))
        for r in items:
            rows.append({
                "part": part_idx,
                "index": int(r["index"]),
                "text": r["text"],
                "source": f"pseudo_{name}",
                "duration": float(r["duration"]),
                "group": r.get("group"),
            })
    return Examples(parts, rows)


def quality_filter(
    examples: Examples,
    min_duration: float = 0.0,
    max_duration: float = 30.0,
    max_chars_per_second: float | None = None,
    max_chars: int | None = None,
) -> Examples:
    """Drop clips that are empty, outside the duration range, or too short for their text.

    The last case catches misaligned subtitles: nobody says 40 characters in 0.6 seconds.
    `max_chars` bounds the label length, which drives decoder memory during training.
    """

    def keep(row: dict) -> bool:
        duration, text = row["duration"], row["text"].strip()
        if not text or not min_duration <= duration <= max_duration:
            return False
        if max_chars is not None and len(text) > max_chars:
            return False
        return max_chars_per_second is None or len(text) <= max_chars_per_second * duration

    return examples.filter(keep)


def main() -> None:
    parser = argparse.ArgumentParser(description="Print clip counts and hours per source.")
    parser.add_argument("--sources", nargs="+", default=list(SOURCES))
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-chars-per-second", type=float, default=25.0)
    args = parser.parse_args()
    for name in args.sources:
        try:
            examples = load_source(name, args.split)
        except ValueError as err:
            print(f"{name}: {err}")
            continue
        clean = quality_filter(examples, 0.3, 30.0, args.max_chars_per_second)
        groups = {row["group"] for row in examples.rows}
        print(
            f"{name} [{args.split}]: {len(examples)} clips, {examples.hours():.2f} h, "
            f"{len(groups)} groups; after quality filter: {len(clean)} clips, {clean.hours():.2f} h"
        )


if __name__ == "__main__":
    main()
