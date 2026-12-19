"""Build the transcription benchmark: draft transcripts with MMS, then store human corrections.

Usage:
    python -m tachelhit_asr.bench --split test     # drafts for the 150 Souss test clips
    python scripts/annotate_app.py                 # correct them in the browser
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import soundfile as sf

from .data import SAMPLING_RATE, decode_audio, load_source
from .tifinagh import latin_to_tifinagh, normalize_latin

BENCH_DIR = Path(__file__).resolve().parents[2] / "data" / "bench"
STATUSES = ("ok", "uncertain", "rejected")


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def latest_annotations(path: Path, annotator: str | None = None) -> dict[str, dict]:
    """Last annotation per clip. The file is append-only, so corrections never erase history."""
    return {
        a["id"]: a for a in read_jsonl(path) if annotator is None or a["annotator"] == annotator
    }


def save_annotation(path: Path, clip: dict, text: str, status: str, annotator: str) -> dict:
    if status not in STATUSES:
        raise ValueError(f"unknown status {status!r}")
    text = " ".join(normalize_latin(text).split())
    if status != "rejected" and not text:
        raise ValueError("empty transcript: write what is said, or reject the clip")
    if not annotator.strip():
        raise ValueError("annotator name is missing")
    record = {
        "id": clip["id"],
        "text_latin": text,
        "text_tifinagh": latin_to_tifinagh(text),
        "status": status,
        "annotator": annotator.strip(),
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def prepare(source: str, split: str, model: str | None, batch_size: int = 8) -> None:
    from .infer import load_recognizer
    from .pipeline import default_latin_model

    queue_path, audio_dir = BENCH_DIR / "queue.jsonl", BENCH_DIR / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    queue = read_jsonl(queue_path)
    known = {clip["id"] for clip in queue}
    examples = load_source(source, split)
    examples = examples.filter(
        lambda row: row["duration"] <= 30 and f"{source}-{split}-{row['index']:05d}" not in known
    )
    if not len(examples):
        print("nothing new to prepare")
        return
    model = model or default_latin_model()
    recognizer = load_recognizer(model)
    with open(queue_path, "a", encoding="utf-8") as f:
        for start in range(0, len(examples), batch_size):
            rows = examples.rows[start : start + batch_size]
            arrays = [decode_audio(examples[start + i]["audio"]) for i in range(len(rows))]
            for row, array, draft in zip(rows, arrays, recognizer(arrays)):
                clip_id = f"{source}-{split}-{row['index']:05d}"
                sf.write(audio_dir / f"{clip_id}.wav", array, SAMPLING_RATE)
                clip = {
                    "id": clip_id, "source": source, "split": split, "speaker": row["group"],
                    "duration": round(row["duration"], 2), "arabic": row["text"],
                    "draft": draft, "draft_model": Path(model).name,
                }
                f.write(json.dumps(clip, ensure_ascii=False) + "\n")
    print(f"{len(examples)} clips added to {queue_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="tutlait_souss")
    parser.add_argument("--split", default="test")
    parser.add_argument("--model", help="model writing the drafts (default: best local one)")
    args = parser.parse_args()
    prepare(args.source, args.split, args.model)


if __name__ == "__main__":
    main()
