"""Transcribe and translate audio files from the command line.

Usage:
    tachelhit-asr clip.wav                        # Tifinagh, Latin and Arabic
    tachelhit-asr *.wav --output arabic           # Arabic translation only
    tachelhit-asr clip.wav --json
"""

import argparse
import json
import sys

from .pipeline import OUTPUTS, TachelhitPipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Tachelhit speech to text.")
    parser.add_argument("audio", nargs="+", help="wav, flac, mp3 or ogg/opus files")
    parser.add_argument("--output", nargs="+", choices=OUTPUTS, default=list(OUTPUTS))
    parser.add_argument("--arabic-model", help="Whisper checkpoint: folder or Hub id")
    parser.add_argument("--latin-model", help="MMS adapter folder or Hub id")
    parser.add_argument("--json", action="store_true", help="one JSON object per file")
    args = parser.parse_args()

    pipeline = TachelhitPipeline(args.arabic_model, args.latin_model)
    failed = False
    for path in args.audio:
        try:
            result = pipeline(path, tuple(args.output))
        except ValueError as err:
            print(f"error: {err}", file=sys.stderr)
            failed = True
            continue
        if args.json:
            print(json.dumps({"file": path, **result}, ensure_ascii=False))
        else:
            print(path)
            for name, text in result.items():
                print(f"  {name:9} {text}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
