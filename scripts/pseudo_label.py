"""Generate confidence- and KenLM-filtered Tachelhit pseudo-labels on Souss audio.

Runs strictly on `train` splits (never `validation`, `test`, or `test_unseen`) of multi-speaker
Souss corpora (`tachelhiyt_darija`, `tutlait_souss`, `dahimi`) using our fine-tuned MMS adapter
+ Tachelhit 3-gram KenLM, and records acoustic confidence, KenLM score, in-vocabulary ratio,
and (for `tachelhiyt_darija`) consonant-skeleton agreement with the ground-truth Arabic-script
Tachelhit transcript.

No audio is copied on disk: the output JSONL stores `(source, split, index, text, ...)` which
can be loaded zero-copy alongside supervised datasets during CTC fine-tuning.

Usage:
    python scripts/pseudo_label.py --model outputs/mms-shi-latin \
        --lm outputs/lm/tachelhit_3gram.arpa --out outputs/pseudo_labels/souss_pseudo.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jiwer
import kenlm
import torch

from tachelhit_asr.data import SAMPLING_RATE, decode_audio, load_source
from tachelhit_asr.infer import CTCRecognizer
from tachelhit_asr.lm import clean_tachelhit_lm_text, decode_logits_with_lm
from tachelhit_asr.text import has_repetition_loop, normalize_arabic
from tachelhit_asr.tifinagh import normalize_latin

MMS_SHI_VOCAB = set("abdefghijklmnqrstuwyzâÿġšεḍḥḫṣṭẓ")

# Coarse consonant skeleton mapping to cross-check Arabic-script Tachelhit against IRCAM Latin.
_AR_CONSONANTS = {
    "ب": "b", "ت": "t", "ث": "t", "ج": "j", "ح": "h", "خ": "x", "د": "d", "ذ": "d",
    "ر": "r", "ز": "z", "س": "s", "ش": "c", "ص": "s", "ض": "d", "ط": "t", "ظ": "z",
    "ع": "e", "غ": "g", "ف": "f", "ق": "q", "ك": "k", "گ": "g", "ل": "l", "م": "m",
    "ن": "n", "ه": "h", "و": "w", "ي": "y",
}
_LAT_CONSONANTS = {
    "b": "b", "t": "t", "ṭ": "t", "j": "j", "ḥ": "h", "h": "h", "x": "x", "d": "d", "ḍ": "d",
    "r": "r", "ṛ": "r", "z": "z", "ẓ": "z", "s": "s", "ṣ": "s", "c": "c", "ɛ": "e", "ɣ": "g",
    "g": "g", "f": "f", "q": "q", "k": "k", "l": "l", "m": "m", "n": "n", "w": "w", "y": "y",
}


def _arabic_skeleton(text: str) -> str:
    norm = normalize_arabic(text)
    return "".join(_AR_CONSONANTS.get(ch, "") for ch in norm)


def _latin_skeleton(text: str) -> str:
    norm = normalize_latin(text)
    return "".join(_LAT_CONSONANTS.get(ch, "") for ch in norm)


def skeleton_cer(latin_pred: str, arabic_tachelhit_ref: str) -> float:
    ref = _arabic_skeleton(arabic_tachelhit_ref)
    hyp = _latin_skeleton(latin_pred)
    if not ref:
        return 1.0
    return float(jiwer.cer(ref, hyp))


@torch.inference_mode()
def label_source(
    rec: CTCRecognizer,
    lm_model: kenlm.Model,
    unigrams: set[str],
    source_name: str,
    split: str,
    batch_size: int,
    min_duration: float,
    max_duration: float,
    pre_conf: float,
    beam_width: int,
    max_samples: int | None = None,
) -> list[dict]:
    ds = load_source(source_name, split, max_samples=max_samples)
    # Keep only valid duration rows while preserving their original dataset index (`row["index"]`).
    eligible = [
        (i, row) for i, row in enumerate(ds.rows)
        if min_duration <= row["duration"] <= max_duration
    ]
    # Sort by duration so each batch has minimal padding (huge speedup for quadratic attention).
    eligible.sort(key=lambda x: x[1]["duration"])
    print(
        f"[{source_name}:{split}] {len(eligible)}/{len(ds)} clips in [{min_duration}, {max_duration}]s "
        f"({sum(r['duration'] for _, r in eligible) / 3600:.2f} h)",
        flush=True,
    )
    records: list[dict] = []
    t0 = time.time()
    pad_id = rec.processor.tokenizer.pad_token_id

    for start in range(0, len(eligible), batch_size):
        chunk = eligible[start : start + batch_size]
        arrays = [decode_audio(ds[i]["audio"]) for i, _ in chunk]
        inputs = rec.processor.feature_extractor(
            arrays, sampling_rate=SAMPLING_RATE, padding=True,
            return_attention_mask=True, return_tensors="pt",
        )
        logits = rec.model(
            inputs.input_values.to(rec.device, rec.dtype),
            attention_mask=inputs.attention_mask.to(rec.device),
        ).logits.float()
        lengths = rec.model._get_feat_extract_output_lengths(
            inputs.attention_mask.sum(-1)
        ).tolist()
        probs = torch.softmax(logits, dim=-1)
        max_probs, ids = probs.max(dim=-1)
        logits_np = logits.cpu().numpy()
        ids_cpu = ids.cpu()
        max_probs_cpu = max_probs.cpu()

        # Pass 1: filter low-confidence frames before running KenLM beam search.
        pass_indices = []
        pass_confs = []
        for idx_in_batch, n in enumerate(lengths):
            v_ids = ids_cpu[idx_in_batch][:n]
            v_probs = max_probs_cpu[idx_in_batch][:n]
            non_blank = v_probs[v_ids != pad_id]
            conf = float(non_blank.mean().item()) if len(non_blank) > 0 else 0.0
            if conf >= pre_conf:
                pass_indices.append(idx_in_batch)
                pass_confs.append(conf)

        if pass_indices:
            sub_logits = [logits_np[j] for j in pass_indices]
            sub_lengths = [lengths[j] for j in pass_indices]
            if rec.lm_decoder is not None:
                raw_texts = decode_logits_with_lm(
                    sub_logits, sub_lengths, rec.lm_decoder, beam_width=beam_width
                )
            else:
                raw_texts = [
                    rec.processor.tokenizer.decode(ids_cpu[j][: lengths[j]]) for j in pass_indices
                ]
            for j, conf, raw_t in zip(pass_indices, pass_confs, raw_texts):
                _, row = chunk[j]
                text_ircam = " ".join(normalize_latin(raw_t).replace("\u2010", " ").split())
                words = text_ircam.split()
                if len(words) < 2 or has_repetition_loop(text_ircam):
                    continue
                mms_clean = clean_tachelhit_lm_text(text_ircam, MMS_SHI_VOCAB)
                mms_words = mms_clean.split()
                if not mms_words:
                    continue
                lm_score = float(lm_model.score(mms_clean)) / max(len(mms_words), 1)
                in_vocab = sum(1 for w in mms_words if w in unigrams) / len(mms_words)
                cps = len(text_ircam) / max(row["duration"], 0.1)
                rec_dict = {
                    "source": source_name,
                    "split": split,
                    "index": row["index"],
                    "duration": round(float(row["duration"]), 3),
                    "group": row["group"],
                    "text": text_ircam,
                    "confidence": round(conf, 4),
                    "lm_score_per_word": round(lm_score, 3),
                    "in_vocab_ratio": round(in_vocab, 3),
                    "chars_per_sec": round(cps, 2),
                }
                if source_name == "tachelhiyt_darija":
                    rec_dict["arabic_ref"] = row["text"]
                    rec_dict["skeleton_cer"] = round(skeleton_cer(text_ircam, row["text"]), 3)
                records.append(rec_dict)

        if (start // batch_size) % 40 == 0 and start > 0:
            if rec.device == "cuda":
                torch.cuda.empty_cache()
            elapsed = time.time() - t0
            print(
                f"  [{source_name}] {start}/{len(eligible)} ({elapsed:.0f}s), "
                f"kept candidates: {len(records)}",
                flush=True,
            )

    elapsed = time.time() - t0
    print(
        f"[{source_name}:{split}] done in {elapsed:.0f}s -> {len(records)} candidates "
        f"({sum(r['duration'] for r in records) / 3600:.2f} h)",
        flush=True,
    )
    return records


def filter_records(
    records: list[dict],
    min_conf: float,
    min_in_vocab: float,
    min_lm_score: float,
    min_cps: float,
    max_cps: float,
    max_skeleton_cer: float,
) -> list[dict]:
    kept = []
    for r in records:
        if r["confidence"] < min_conf:
            continue
        if r["in_vocab_ratio"] < min_in_vocab:
            continue
        if r["lm_score_per_word"] < min_lm_score:
            continue
        if not (min_cps <= r["chars_per_sec"] <= max_cps):
            continue
        if "skeleton_cer" in r and r["skeleton_cer"] > max_skeleton_cer:
            continue
        kept.append(r)
    return kept


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="outputs/mms-shi-latin")
    parser.add_argument("--lm", default="outputs/lm/tachelhit_3gram.arpa")
    parser.add_argument("--lm-alpha", type=float, default=0.4)
    parser.add_argument("--lm-beta", type=float, default=0.0)
    parser.add_argument("--beam-width", type=int, default=25)
    parser.add_argument(
        "--sources", nargs="+", default=["tachelhiyt_darija", "tutlait_souss", "dahimi"]
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--min-duration", type=float, default=0.8)
    parser.add_argument("--max-duration", type=float, default=12.0)
    parser.add_argument("--max-vram-gb", type=float, default=8.0)
    parser.add_argument("--pre-conf", type=float, default=0.72)
    parser.add_argument("--min-conf", type=float, default=0.82)
    parser.add_argument("--min-in-vocab", type=float, default=0.60)
    parser.add_argument("--min-lm-score", type=float, default=-5.5)
    parser.add_argument("--min-cps", type=float, default=4.0)
    parser.add_argument("--max-cps", type=float, default=22.0)
    parser.add_argument("--max-skeleton-cer", type=float, default=0.35)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--out", default="outputs/pseudo_labels/souss_pseudo.jsonl")
    args = parser.parse_args()

    lm_path = Path(args.lm)
    lm_model = kenlm.Model(str(lm_path))
    unigrams_path = lm_path.with_suffix(".unigrams.txt")
    unigrams = set(unigrams_path.read_text(encoding="utf-8").splitlines())

    if torch.cuda.is_available() and args.max_vram_gb:
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_vram_gb / total))

    rec = CTCRecognizer(
        args.model,
        lm_path=lm_path,
        lm_alpha=args.lm_alpha,
        lm_beta=args.lm_beta,
        beam_width=args.beam_width,
    )

    all_raw: list[dict] = []
    for name in args.sources:
        all_raw.extend(
            label_source(
                rec, lm_model, unigrams, name, args.split,
                batch_size=args.batch_size,
                min_duration=args.min_duration,
                max_duration=args.max_duration,
                pre_conf=args.pre_conf,
                beam_width=args.beam_width,
                max_samples=args.max_samples,
            )
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = out_path.with_name(out_path.stem + "_raw.jsonl")
    with open(raw_path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in all_raw)

    filtered = filter_records(
        all_raw,
        min_conf=args.min_conf,
        min_in_vocab=args.min_in_vocab,
        min_lm_score=args.min_lm_score,
        min_cps=args.min_cps,
        max_cps=args.max_cps,
        max_skeleton_cer=args.max_skeleton_cer,
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in filtered)

    by_source = {}
    for name in args.sources:
        sub = [r for r in filtered if r["source"] == name]
        by_source[name] = {
            "clips": len(sub),
            "hours": round(sum(r["duration"] for r in sub) / 3600, 2),
        }
    stats = {
        "raw_clips": len(all_raw),
        "raw_hours": round(sum(r["duration"] for r in all_raw) / 3600, 2),
        "filtered_clips": len(filtered),
        "filtered_hours": round(sum(r["duration"] for r in filtered) / 3600, 2),
        "by_source": by_source,
    }
    out_path.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\nSUMMARY:", json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
