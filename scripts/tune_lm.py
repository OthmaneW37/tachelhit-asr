"""Tune KenLM (alpha, beta) on validation CTC logits, then report test WER/CER gain.

Computes acoustic CTC logits once per split on GPU, then sweeps (alpha, beta) on CPU in seconds.

Usage:
    python scripts/tune_lm.py --model outputs/mms-shi-latin --lm outputs/lm/tachelhit_3gram.arpa
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tachelhit_asr.data import SAMPLING_RATE, decode_audio, load_source
from tachelhit_asr.infer import CTCRecognizer
from tachelhit_asr.lm import decode_logits_with_lm, load_ctc_lm_decoder
from tachelhit_asr.metrics import score
from tachelhit_asr.tifinagh import normalize_latin


@torch.inference_mode()
def extract_logits(rec: CTCRecognizer, sources: list[str], split: str, batch_size: int = 8):
    cached: dict[str, tuple[list[np.ndarray], list[int], list[str]]] = {}
    for name in sources:
        ds = load_source(name, split)
        all_logits: list[np.ndarray] = []
        all_lengths: list[int] = []
        for start in range(0, len(ds), batch_size):
            items = [ds[i] for i in range(start, min(start + batch_size, len(ds)))]
            arrays = [decode_audio(i["audio"]) for i in items]
            inputs = rec.processor.feature_extractor(
                arrays, sampling_rate=SAMPLING_RATE, padding=True,
                return_attention_mask=True, return_tensors="pt",
            )
            logits = rec.model(
                inputs.input_values.to(rec.device, rec.dtype),
                attention_mask=inputs.attention_mask.to(rec.device),
            ).logits.float().cpu().numpy()
            lengths = rec.model._get_feat_extract_output_lengths(
                inputs.attention_mask.sum(-1)
            ).tolist()
            for row, n in zip(logits, lengths):
                all_logits.append(row[:n])
                all_lengths.append(n)
        refs = [row["text"] for row in ds.rows]
        cached[name] = (all_logits, all_lengths, refs)
    return cached


def eval_greedy(rec: CTCRecognizer, cached):
    res = {}
    for name, (logits_list, lengths, refs) in cached.items():
        preds = []
        for row in logits_list:
            ids = row.argmax(-1)
            t = rec.processor.tokenizer.decode(ids)
            preds.append(" ".join(normalize_latin(t).replace("\u2010", " ").split()))
        res[name] = score(preds, refs, "latin", bootstrap=0)
    return res


def eval_lm(rec: CTCRecognizer, cached, lm_path: Path, unigrams, alpha: float, beta: float, beam: int):
    dec = load_ctc_lm_decoder(rec.processor, lm_path, unigrams=unigrams, alpha=alpha, beta=beta)
    res = {}
    for name, (logits_list, lengths, refs) in cached.items():
        raw = decode_logits_with_lm(logits_list, lengths, dec, beam_width=beam)
        preds = [" ".join(normalize_latin(t).replace("\u2010", " ").split()) for t in raw]
        res[name] = score(preds, refs, "latin", bootstrap=0)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="outputs/mms-shi-latin")
    parser.add_argument("--lm", default="outputs/lm/tachelhit_3gram.arpa")
    parser.add_argument("--sources", nargs="+", default=["tosd", "aitdihim_latin"])
    parser.add_argument("--beam-width", type=int, default=50)
    parser.add_argument("--out", default="outputs/lm/tuning.json")
    args = parser.parse_args()

    lm_path = Path(args.lm)
    unigrams_file = lm_path.with_suffix(".unigrams.txt")
    unigrams = unigrams_file.read_text(encoding="utf-8").splitlines() if unigrams_file.is_file() else None

    rec = CTCRecognizer(args.model)
    val_cached = extract_logits(rec, args.sources, "validation")
    test_cached = extract_logits(rec, args.sources, "test")

    greedy_val = eval_greedy(rec, val_cached)
    greedy_test = eval_greedy(rec, test_cached)
    print("Greedy VAL :", {k: (round(v["wer"], 1), round(v["cer"], 1)) for k, v in greedy_val.items()}, flush=True)
    print("Greedy TEST:", {k: (round(v["wer"], 1), round(v["cer"], 1)) for k, v in greedy_test.items()}, flush=True)

    best_score = float("inf")
    best_params = (0.5, 1.0)
    grid_results = []
    for alpha in [0.2, 0.4, 0.6, 0.8, 1.0]:
        for beta in [0.0, 0.5, 1.0, 1.5, 2.0]:
            r = eval_lm(rec, val_cached, lm_path, unigrams, alpha, beta, args.beam_width)
            mean_wer = sum(v["wer"] for v in r.values()) / len(r)
            mean_cer = sum(v["cer"] for v in r.values()) / len(r)
            grid_results.append({"alpha": alpha, "beta": beta, "mean_wer": mean_wer, "mean_cer": mean_cer, "val": r})
            if mean_wer < best_score:
                best_score = mean_wer
                best_params = (alpha, beta)
                print(
                    f"  NEW BEST alpha={alpha} beta={beta} -> "
                    + ", ".join(f"{k}: WER={v['wer']:.1f} CER={v['cer']:.1f}" for k, v in r.items()),
                    flush=True,
                )

    alpha, beta = best_params
    lm_test = eval_lm(rec, test_cached, lm_path, unigrams, alpha, beta, args.beam_width)
    print(
        f"\nFINAL TEST (alpha={alpha}, beta={beta}):\n"
        + "\n".join(
            f"  {k}: WER {greedy_test[k]['wer']:.1f} -> {lm_test[k]['wer']:.1f} | "
            f"CER {greedy_test[k]['cer']:.1f} -> {lm_test[k]['cer']:.1f}"
            for k in args.sources
        ),
        flush=True,
    )
    out = {
        "model": args.model,
        "lm": str(lm_path),
        "best_alpha": alpha,
        "best_beta": beta,
        "beam_width": args.beam_width,
        "greedy_test": greedy_test,
        "lm_test": lm_test,
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
