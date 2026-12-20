"""Evaluate a Whisper or MMS checkpoint (local folder or Hub id) on Tachelhit test sets.

Usage:
    python -m tachelhit_asr.evaluate --model openai/whisper-small --sources dahimi tutlait_souss
    python -m tachelhit_asr.evaluate --model outputs/whisper-small-shi2ar \
        --sources dahimi --split test_unseen
    python -m tachelhit_asr.evaluate --model facebook/mms-1b-all --sources aitdihim_latin tosd
"""

import argparse
import json
from pathlib import Path

from .data import SOURCES, decode_audio, load_source
from .infer import load_recognizer
from .metrics import score

TABLE_HEADER = (
    "| Model | Test set | Split | n | WER ↓ | CER ↓ | chrF ↑ | BLEU ↑ |\n"
    "|---|---|---|---|---|---|---|---|"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--sources", nargs="+", default=["dahimi", "tutlait_souss"])
    parser.add_argument("--split", default="test")
    parser.add_argument("--language", default="arabic")
    parser.add_argument("--task", default="transcribe")
    parser.add_argument("--normalizer", help="default: the script of each source")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-samples", type=int, help="random subset per source (seeded)")
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument(
        "--no-repeat-ngram-size", type=int, default=0,
        help="e.g. 3 to stop repetition loops; keep 0 for numbers comparable to other work",
    )
    parser.add_argument("--lm", help="optional KenLM ARPA/binary path for CTC beam-search decoding")
    parser.add_argument("--lm-alpha", type=float, default=0.5)
    parser.add_argument("--lm-beta", type=float, default=1.0)
    parser.add_argument("--beam-width", type=int, default=50)
    parser.add_argument("--bootstrap", type=int, default=1000, help="resamples for 95%% intervals")
    parser.add_argument("--out", default="outputs/eval")
    args = parser.parse_args()

    generation = {}
    if args.num_beams > 1:
        generation["num_beams"] = args.num_beams
    if args.no_repeat_ngram_size:
        generation["no_repeat_ngram_size"] = args.no_repeat_ngram_size
    recognizer = load_recognizer(
        args.model,
        args.language,
        args.task,
        lm_path=args.lm,
        lm_alpha=args.lm_alpha,
        lm_beta=args.lm_beta,
        beam_width=args.beam_width,
        **generation,
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in args.sources:
        ds = load_source(name, args.split, args.max_samples)
        preds = []
        for start in range(0, len(ds), args.batch_size):
            batch = [ds[i] for i in range(start, min(start + args.batch_size, len(ds)))]
            preds += recognizer([decode_audio(item["audio"]) for item in batch])
        refs = [row["text"] for row in ds.rows]
        normalizer = args.normalizer or SOURCES[name].script
        results[name] = score(preds, refs, normalizer, bootstrap=args.bootstrap)
        print(name, json.dumps(results[name]))
        with open(out_dir / f"{name}_predictions.jsonl", "w", encoding="utf-8") as f:
            for pred, row in zip(preds, ds.rows):
                record = {
                    "prediction": pred,
                    "reference": row["text"],
                    "duration": row["duration"],
                    "group": row["group"],
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = {
        "model": args.model,
        "split": args.split,
        "max_samples": args.max_samples,
        "generation": recognizer.generation,
        "results": results,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + TABLE_HEADER)
    for name, m in results.items():
        print(
            f"| {args.model} | {name} | {args.split} | {m['n']} | {m['wer']:.1f} | {m['cer']:.1f} "
            f"| {m['chrf']:.1f} | {m['bleu']:.1f} |"
        )


if __name__ == "__main__":
    main()
