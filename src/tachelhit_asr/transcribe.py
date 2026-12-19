"""Transcribe or translate audio files with a fine-tuned checkpoint.

Usage:
    python -m tachelhit_asr.transcribe clip.wav --model outputs/whisper-small-shi2ar
    python -m tachelhit_asr.transcribe clip.wav --model <latin model> --language hausa --tifinagh
"""

import argparse

import torch
from transformers import pipeline

from .data import SAMPLING_RATE, decode_audio
from .tifinagh import latin_to_tifinagh


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", nargs="+", help="files readable by libsndfile (wav, flac, mp3)")
    parser.add_argument("--model", default="OthmaneW/tachelhit-asr")
    parser.add_argument("--language", default="arabic", help="language token used in training")
    parser.add_argument("--task", default="transcribe")
    parser.add_argument("--tifinagh", action="store_true", help="convert Latin output to Tifinagh")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    asr = pipeline(
        "automatic-speech-recognition",
        model=args.model,
        device=device,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        chunk_length_s=30,  # long recordings are cut into overlapping 30 s windows
    )
    for path in args.audio:
        audio = {"raw": decode_audio({"path": path}), "sampling_rate": SAMPLING_RATE}
        text = asr(audio, generate_kwargs={"language": args.language, "task": args.task})["text"]
        text = text.strip()
        print(f"{path}\t{latin_to_tifinagh(text) if args.tifinagh else text}")


if __name__ == "__main__":
    main()
