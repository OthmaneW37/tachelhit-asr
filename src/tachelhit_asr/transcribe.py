"""Transcribe and translate audio files from the command line.

Usage:
    tachelhit-asr clip.wav                        # Tifinagh, Latin and Arabic
    tachelhit-asr *.wav --output arabic           # Arabic translation only
    tachelhit-asr clip.wav --json
"""

import argparse
import json
import sys

from .pipeline import ALL_OUTPUTS, TachelhitPipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Tachelhit speech to text.")
    parser.add_argument("audio", nargs="+", help="wav, flac, mp3 or ogg/opus files")
    parser.add_argument(
        "--output", nargs="+", choices=ALL_OUTPUTS,
        default=["tifinagh", "latin", "arabic", "french"],
    )
    parser.add_argument("--arabic-model", help="Whisper checkpoint: folder or Hub id")
    parser.add_argument("--latin-model", help="MMS adapter / OmniASR folder or Hub id")
    parser.add_argument("--lm", help="optional KenLM ARPA path (empty string disables LM)")
    parser.add_argument("--mt-model", help="NLLB-200 translator folder or Hub id")
    parser.add_argument("--json", action="store_true", help="one JSON object per file")
    args = parser.parse_args()

    pipeline = TachelhitPipeline(
        args.arabic_model, args.latin_model, lm_path=args.lm, mt_model=args.mt_model
    )
    # If no MT model is configured and user didn't pass --output, drop french gracefully.
    outputs = tuple(
        o for o in args.output if o not in ("french", "english") or pipeline.mt_model is not None
    )
    failed = False
    for path in args.audio:
        try:
            result = pipeline(path, outputs)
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
