"""Evaluate a Whisper checkpoint (local folder or Hub id) on Tachelhit test sets.

Usage:
    python -m tachelhit_asr.evaluate --model openai/whisper-small --sources dahimi tutlait_souss
    python -m tachelhit_asr.evaluate --model outputs/whisper-small-shi2ar \
        --sources dahimi --split test_unseen
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from .data import SAMPLING_RATE, SOURCES, decode_audio, load_source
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
    parser.add_argument("--bootstrap", type=int, default=1000, help="resamples for 95%% intervals")
    parser.add_argument("--out", default="outputs/eval")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"  # ROCm builds also report "cuda"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    processor = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(args.model, dtype=dtype).to(device)
    model.eval()
    generation = {"language": args.language, "task": args.task, "max_length": 225}
    if args.num_beams > 1:
        generation["num_beams"] = args.num_beams
    if args.no_repeat_ngram_size:
        generation["no_repeat_ngram_size"] = args.no_repeat_ngram_size

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in args.sources:
        ds = load_source(name, args.split, args.max_samples)
        preds = []
        for start in range(0, len(ds), args.batch_size):
            batch = [ds[i] for i in range(start, min(start + args.batch_size, len(ds)))]
            inputs = processor.feature_extractor(
                [decode_audio(item["audio"]) for item in batch],
                sampling_rate=SAMPLING_RATE,
                return_attention_mask=True,
                return_tensors="pt",
            )
            with torch.inference_mode():
                ids = model.generate(
                    inputs.input_features.to(device, dtype),
                    attention_mask=inputs.attention_mask.to(device),
                    **generation,
                )
            preds += processor.batch_decode(ids, skip_special_tokens=True)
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
        "generation": generation,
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
