"""Evaluate cascaded speech translation: Tachelhit audio -> ASR (+ KenLM) -> Tifinagh -> NLLB -> Arabic/French.

Also computes unseen-speaker consonant-skeleton CER on `tachelhiyt_darija[test]`.

Usage:
    python scripts/eval_cascade.py --asr outputs/mms-shi-latin-v2 \
        --lm outputs/lm/tachelhit_3gram.arpa --mt Tamazight-NLP/NLLB-200-600M-Tamazight-16-04-2026-3-epoch \
        --out results/cascade/v2_nllb_zeroshot
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jiwer
import torch

from tachelhit_asr.data import decode_audio, load_source
from tachelhit_asr.infer import load_recognizer
from tachelhit_asr.metrics import score
from tachelhit_asr.text import normalize_arabic
from tachelhit_asr.tifinagh import latin_to_tifinagh, normalize_latin
from tachelhit_asr.translate import DEFAULT_MT_MODEL, NLLBTranslator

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


def skeleton_cer_corpus(latin_preds: list[str], arabic_refs: list[str]) -> float:
    refs, hyps = [], []
    for p, r in zip(latin_preds, arabic_refs):
        rs = "".join(_AR_CONSONANTS.get(c, "") for c in normalize_arabic(r))
        hs = "".join(_LAT_CONSONANTS.get(c, "") for c in normalize_latin(p))
        if rs:
            refs.append(rs)
            hyps.append(hs)
    return 100.0 * float(jiwer.cer(refs, hyps)) if refs else 0.0


def transcribe_source(rec, source: str, split: str, batch_size: int, max_samples: int | None):
    ds = load_source(source, split, max_samples=max_samples)
    preds = []
    for start in range(0, len(ds), batch_size):
        batch = [ds[i] for i in range(start, min(start + batch_size, len(ds)))]
        preds += rec([decode_audio(item["audio"]) for item in batch])
    return ds, preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asr", default="outputs/mms-shi-latin-v2")
    parser.add_argument("--lm", default="outputs/lm/tachelhit_3gram.arpa")
    parser.add_argument("--lm-alpha", type=float, default=0.4)
    parser.add_argument("--lm-beta", type=float, default=0.0)
    parser.add_argument("--beam-width", type=int, default=30)
    parser.add_argument("--mt", default=DEFAULT_MT_MODEL)
    parser.add_argument("--asr-batch-size", type=int, default=8)
    parser.add_argument("--mt-batch-size", type=int, default=16)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--asr-cache", default="outputs/eval/v2_asr_cache.json")
    parser.add_argument("--out", default="results/cascade/v2_nllb_zeroshot")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.asr_cache)

    eval_specs = [
        ("tutlait_souss", "test"),
        ("aitdihim_arabic", "test"),
        ("dahimi", "test_unseen"),
    ]
    if cache_path.is_file():
        blob = json.loads(cache_path.read_text(encoding="utf-8"))
        cached = {k: (v["rows"], v["preds"]) for k, v in blob["cached"].items()}
        td_skel_cer = blob["td_skel_cer"]
        print(f"Loaded cached ASR transcripts from {cache_path} (skeleton CER={td_skel_cer:.2f}%)", flush=True)
    else:
        # Step 1: Run ASR on all target splits first, then free VRAM before loading NLLB.
        rec = load_recognizer(
            args.asr,
            lm_path=args.lm or None,
            lm_alpha=args.lm_alpha,
            lm_beta=args.lm_beta,
            beam_width=args.beam_width,
        )
        cached = {}
        for src, split in eval_specs:
            ds, latin_preds = transcribe_source(
                rec, src, split, args.asr_batch_size, args.max_samples
            )
            cached[f"{src}:{split}"] = (ds.rows, latin_preds)
            print(f"[ASR] {src}:{split} -> {len(latin_preds)} clips", flush=True)

        # Also compute unseen-speaker consonant-skeleton CER on tachelhiyt_darija[test].
        td_ds, td_preds = transcribe_source(
            rec, "tachelhiyt_darija", "test", args.asr_batch_size, args.max_samples
        )
        td_skel_cer = skeleton_cer_corpus(td_preds, [r["text"] for r in td_ds.rows])
        print(
            f"[ASR unseen speakers] tachelhiyt_darija:test skeleton CER = {td_skel_cer:.2f}% "
            f"(n={len(td_preds)})",
            flush=True,
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "asr": args.asr,
                    "lm": args.lm,
                    "td_skel_cer": td_skel_cer,
                    "cached": {k: {"rows": rows, "preds": preds} for k, (rows, preds) in cached.items()},
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        del rec
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Step 2: Translate Tifinagh transcriptions -> Arabic (and sample French) with NLLB.
    mt = NLLBTranslator(args.mt)
    results = {"tachelhiyt_darija_unseen_skeleton_cer": round(td_skel_cer, 2)}
    for key, (rows, latin_preds) in cached.items():
        tifinagh_preds = [latin_to_tifinagh(p) for p in latin_preds]
        ar_preds = mt.translate(tifinagh_preds, target="arabic", batch_size=args.mt_batch_size)
        refs = [r["text"] for r in rows]
        m = score(ar_preds, refs, "arabic", bootstrap=500)
        results[key] = m
        print(
            f"[CASCADE -> AR] {key}: WER={m['wer']:.1f} CER={m['cer']:.1f} "
            f"chrF={m['chrf']:.1f} BLEU={m['bleu']:.1f} (n={m['n']})",
            flush=True,
        )
        fname = key.replace(":", "_") + "_predictions.jsonl"
        with open(out_dir / fname, "w", encoding="utf-8") as f:
            f.writelines(
                json.dumps(
                    {
                        "latin": lp,
                        "tifinagh": tp,
                        "prediction": ap,
                        "reference": r["text"],
                        "duration": r["duration"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
                for lp, tp, ap, r in zip(latin_preds, tifinagh_preds, ar_preds, rows)
            )

    # Quick qualitative check in both Arabic and French on a few famous Tachelhit sentences.
    probes = [
        "ar ttiriɣ tutlayt inu tamaziɣt",
        "azul fllak a gma, manzakmin ?",
        "mani igan tamazirt nk ?",
        "irbi ɛafam fk imik n tisnt iɣ darm tlla",
    ]
    probe_ar = mt.translate(probes, target="arabic")
    probe_fr = mt.translate(probes, target="french")
    print("\n=== Qualitative Probes (AR + FR) ===", flush=True)
    for src_t, ar_t, fr_t in zip(probes, probe_ar, probe_fr):
        print(f"  SHI: {src_t}\n  AR : {ar_t}\n  FR : {fr_t}", flush=True)

    summary = {
        "asr": args.asr,
        "lm": args.lm,
        "mt": args.mt,
        "results": results,
        "probes": [
            {"shi": s, "ar": a, "fr": f} for s, a, f in zip(probes, probe_ar, probe_fr)
        ],
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
