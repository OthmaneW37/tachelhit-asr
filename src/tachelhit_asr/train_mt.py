"""Fine-tune NLLB-200 on Souss Tachelhit (Tifinagh -> Arabic, plus English replay to keep FR/EN).

Adapts `Tamazight-NLP/NLLB-200-600M-Tamazight-16-04-2026-3-epoch` to spoken Souss Tachelhit and
real ASR transcriptions (ASR-error-aware MT), selecting the best checkpoint on held-out
`aitdihim_arabic` validation chrF.

Usage:
    python -m tachelhit_asr.train_mt --out outputs/nllb-shi2ar
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import (
    Adafactor,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    set_seed,
)

from .data import load_source
from .device import setup_device
from .metrics import score
from .text import clean_arabic_target
from .tifinagh import latin_to_tifinagh
from .translate import DEFAULT_MT_MODEL, SRC_LANG


def build_training_pairs(
    pseudo_manifest: Path | None,
    tawnza_max: int,
    tatoeba_max: int,
    seed: int = 42,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str]]]:
    """Return (train_triples[(src_tfng, tgt_text, tgt_lang)], val_pairs[(src_tfng, tgt_ar)])."""
    rng = random.Random(seed)
    train: list[tuple[str, str, str]] = []

    # 1. Gold spoken Souss pairs: aitdihim_latin <-> aitdihim_arabic (repeated 3x)
    ait_lat = load_source("aitdihim_latin", "train")
    ait_ar = load_source("aitdihim_arabic", "train")
    gold_ait = [
        (latin_to_tifinagh(r1["text"]), r2["text"], "arb_Arab")
        for r1, r2 in zip(ait_lat.rows, ait_ar.rows)
        if r1["text"].strip() and r2["text"].strip()
    ]
    train.extend(gold_ait * 3)
    print(f"  aitdihim gold: {len(gold_ait)} pairs (x3)", flush=True)

    # Validation: aitdihim_latin[validation] -> aitdihim_arabic[validation] (strictly held-out)
    val_lat = load_source("aitdihim_latin", "validation")
    val_ar = load_source("aitdihim_arabic", "validation")
    val_pairs = [
        (latin_to_tifinagh(r1["text"]), r2["text"])
        for r1, r2 in zip(val_lat.rows, val_ar.rows)
        if r1["text"].strip() and r2["text"].strip()
    ]
    print(f"  aitdihim val : {len(val_pairs)} pairs", flush=True)

    # 2. ASR-error-aware Souss pairs from pseudo-labeled dahimi[train] & tutlait_souss[train]
    if pseudo_manifest and pseudo_manifest.is_file():
        records = [
            json.loads(line)
            for line in pseudo_manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        by_src: dict[str, list[dict]] = {}
        for r in records:
            if r["source"] in {"dahimi", "tutlait_souss"} and r.get("split", "train") == "train":
                by_src.setdefault(r["source"], []).append(r)

        for src_name, items in by_src.items():
            ds = load_source(src_name, "train")
            idx_to_ar = {row["index"]: row["text"] for row in ds.rows}
            added = 0
            for r in items:
                ar = idx_to_ar.get(int(r["index"]), "").strip()
                if ar and r["text"].strip() and len(ar) <= 220:
                    train.append((latin_to_tifinagh(r["text"]), ar, "arb_Arab"))
                    added += 1
            print(f"  asr-aware {src_name}: {added} pairs", flush=True)

    # 3. Clean Moroccan Amazigh TV subtitles: TAWNZA (CC-BY-4.0)
    if tawnza_max > 0:
        try:
            tawnza = load_dataset("Tamazight-NLP/TAWNZA_TIFINAGH_ARABIC_DATASET", split="train")
            idxs = list(range(len(tawnza)))
            rng.shuffle(idxs)
            added = 0
            for i in idxs:
                row = tawnza[i]
                tfng = (row.get("target") or "").strip()
                ar = clean_arabic_target(row.get("source") or "")
                if 5 <= len(tfng) <= 200 and 5 <= len(ar) <= 200:
                    train.append((tfng, ar, "arb_Arab"))
                    added += 1
                    if added >= tawnza_max:
                        break
            print(f"  tawnza clean : {added} pairs", flush=True)
        except (OSError, ValueError, RuntimeError) as err:
            print(f"  tawnza skipped: {err}", flush=True)

    # 4. Multilingual replay (Tifinagh -> English) so FR/EN heads stay sharp
    if tatoeba_max > 0:
        try:
            p = hf_hub_download(
                "abdelhaqueidali/Tashelhit-Tifinagh-Latin-Parallel-Tatoeba-Dataset",
                "en_shi_tifinagh.tsv",
                repo_type="dataset",
            )
            en_pairs = []
            with open(p, encoding="utf-8") as f:
                reader = csv.DictReader(f, delimiter="\t")
                for row in reader:
                    tfng = (row.get("shi_tfng") or row.get("tifinagh") or "").strip()
                    en = (row.get("en") or row.get("english") or "").strip()
                    if not tfng or not en:
                        vals = list(row.values())
                        if len(vals) >= 2:
                            en, tfng = (vals[0] or "").strip(), (vals[1] or "").strip()
                    if tfng and en and len(tfng) <= 180 and len(en) <= 180:
                        en_pairs.append((tfng, en, "eng_Latn"))
            rng.shuffle(en_pairs)
            en_pairs = en_pairs[:tatoeba_max]
            train.extend(en_pairs)
            print(f"  tatoeba en   : {len(en_pairs)} pairs", flush=True)
        except (OSError, ValueError, RuntimeError) as err:
            print(f"  tatoeba en skipped: {err}", flush=True)

    rng.shuffle(train)
    print(f"Total MT train pairs: {len(train)}", flush=True)
    return train, val_pairs


@torch.inference_mode()
def eval_val(model, tokenizer, val_pairs: list[tuple[str, str]], device: str, batch_size: int = 16):
    model.eval()
    bos_id = tokenizer.convert_tokens_to_ids("arb_Arab")
    preds = []
    for start in range(0, len(val_pairs), batch_size):
        chunk = [s for s, _ in val_pairs[start : start + batch_size]]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=192)
        enc = {k: v.to(device) for k, v in enc.items()}
        ids = model.generate(
            **enc, forced_bos_token_id=bos_id, num_beams=2, no_repeat_ngram_size=3, max_new_tokens=96
        )
        preds += [t.strip() for t in tokenizer.batch_decode(ids, skip_special_tokens=True)]
    model.train()
    return score(preds, [r for _, r in val_pairs], "arabic", bootstrap=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=DEFAULT_MT_MODEL)
    parser.add_argument("--pseudo", default="outputs/pseudo_labels/souss_pseudo.jsonl")
    parser.add_argument("--tawnza-max", type=int, default=12000)
    parser.add_argument("--tatoeba-max", type=int, default=4000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--max-vram-gb", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="outputs/nllb-shi2ar")
    args = parser.parse_args()

    set_seed(args.seed)
    device, dtype = setup_device()
    if device == "cuda" and args.max_vram_gb:
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_vram_gb / total))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_data, val_pairs = build_training_pairs(
        Path(args.pseudo) if args.pseudo else None,
        tawnza_max=args.tawnza_max,
        tatoeba_max=args.tatoeba_max,
        seed=args.seed,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base, src_lang=SRC_LANG)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.base, dtype=torch.float32).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable({"use_reentrant": False})

    # Baseline validation before fine-tuning
    base_metrics = eval_val(model, tokenizer, val_pairs, device)
    best_chrf = base_metrics["chrf"]
    print(
        f"epoch 0 (base): val chrF={best_chrf:.2f} BLEU={base_metrics['bleu']:.2f} "
        f"WER={base_metrics['wer']:.1f}",
        flush=True,
    )
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    optimizer = Adafactor(
        model.parameters(),
        lr=args.lr,
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
        weight_decay=0.01,
    )
    steps_per_epoch = max(1, len(train_data) // (args.batch_size * args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=min(200, total_steps // 10), num_training_steps=total_steps
    )
    if device == "cuda":
        torch.cuda.empty_cache()

    rng = random.Random(args.seed)
    history = [{"epoch": 0, "val": base_metrics}]
    model.train()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        rng.shuffle(train_data)
        # Group batches by target language and bucket by length to minimise padding & VRAM.
        by_lang: dict[str, list[tuple[str, str]]] = {}
        for s, t, lang in train_data:
            by_lang.setdefault(lang, []).append((s, t))
        batches: list[tuple[str, list[tuple[str, str]]]] = []
        bucket_sz = args.batch_size * 32
        for lang, pairs in by_lang.items():
            for b in range(0, len(pairs), bucket_sz):
                chunk = pairs[b : b + bucket_sz]
                chunk.sort(key=lambda p: max(len(p[0]), len(p[1])))
                for i in range(0, len(chunk), args.batch_size):
                    batches.append((lang, chunk[i : i + args.batch_size]))
        rng.shuffle(batches)

        running_loss = 0.0
        opt_steps = 0
        optimizer.zero_grad()

        for step_idx, (tgt_lang, batch) in enumerate(batches, 1):
            srcs = [s for s, _ in batch]
            tgts = [t for _, t in batch]
            enc = tokenizer(srcs, return_tensors="pt", padding=True, truncation=True, max_length=128)
            tokenizer.tgt_lang = tgt_lang
            dec = tokenizer(
                text_target=tgts, return_tensors="pt", padding=True, truncation=True, max_length=128
            )
            labels = dec["input_ids"].masked_fill(dec["attention_mask"].ne(1), -100).to(device)
            with torch.autocast("cuda", dtype, enabled=device == "cuda"):
                loss = (
                    model(
                        input_ids=enc["input_ids"].to(device),
                        attention_mask=enc["attention_mask"].to(device),
                        labels=labels,
                    ).loss
                    / args.grad_accum
                )
            loss.backward()
            running_loss += loss.item() * args.grad_accum

            if step_idx % args.grad_accum == 0 or step_idx == len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_steps += 1
                if opt_steps % 200 == 0:
                    print(
                        f"  epoch {epoch} step {opt_steps}/{steps_per_epoch} "
                        f"loss={running_loss / step_idx:.3f} ({time.time() - t0:.0f}s)",
                        flush=True,
                    )

        val_m = eval_val(model, tokenizer, val_pairs, device)
        history.append({"epoch": epoch, "loss": running_loss / max(len(batches), 1), "val": val_m})
        kept = val_m["chrf"] > best_chrf
        if kept:
            best_chrf = val_m["chrf"]
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
        print(
            f"epoch {epoch}: loss={running_loss / max(len(batches), 1):.3f}, "
            f"val chrF={val_m['chrf']:.2f} BLEU={val_m['bleu']:.2f} WER={val_m['wer']:.1f}"
            f"{' (saved)' if kept else ''}, {time.time() - t0:.0f}s",
            flush=True,
        )
        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
