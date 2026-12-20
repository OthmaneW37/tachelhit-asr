"""Fine-tune the Tachelhit adapter of Meta MMS: Tachelhit speech -> Latin transcription.

Only the adapter layers and the output head train (a few million weights out of 1 B), which suits
the ~2 h of transcribed speech available. The best adapter on validation is kept.

Usage:
    python -m tachelhit_asr.train_ctc --config configs/mms-shi-latin.yaml
"""

import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import soxr
import torch
import yaml
from transformers import get_linear_schedule_with_warmup, set_seed

from .data import (
    SAMPLING_RATE,
    Examples,
    decode_audio,
    load_pseudo_labels,
    load_source,
    quality_filter,
)
from .device import setup_device
from .infer import adapter_weights, ctc_transcribe, load_adapter_weights, load_mms, save_adapter
from .metrics import score
from .text import normalize_latin_transcript

# The stock adapter spells with its own letters; keeping them lets training reuse its output head.
# `normalize_latin` maps them back. The last five have no MMS letter and lose a distinction.
_IRCAM_TO_MMS = str.maketrans({
    "ɣ": "ġ", "c": "š", "ɛ": "ε", "x": "ḫ", "ṛ": "r", "ʷ": "w", "o": "u", "p": "b", "v": "f",
})


def augment_audio(array: np.ndarray, rng: random.Random, cfg: dict | None) -> np.ndarray:
    """Light on-the-fly acoustic augmentation: speed perturbation, gain, and subtle noise."""
    if not cfg:
        return array
    speed_range = cfg.get("speed_range")
    if speed_range and rng.random() < cfg.get("speed_prob", 0.5):
        factor = rng.uniform(speed_range[0], speed_range[1])
        if abs(factor - 1.0) > 0.01:
            array = soxr.resample(array, int(SAMPLING_RATE * factor), SAMPLING_RATE).astype(np.float32)
    gain_db = cfg.get("gain_db")
    if gain_db and rng.random() < cfg.get("gain_prob", 0.5):
        db = rng.uniform(-gain_db, gain_db)
        array = array * np.float32(10 ** (db / 20.0))
    noise_snr = cfg.get("noise_snr_db")
    if noise_snr and rng.random() < cfg.get("noise_prob", 0.3):
        rms = float(np.sqrt(np.mean(array**2))) + 1e-7
        snr = rng.uniform(noise_snr[0], noise_snr[1])
        noise_rms = rms / (10 ** (snr / 20.0))
        np_rng = np.random.default_rng(rng.randrange(1 << 30))
        array = array + np_rng.normal(0.0, noise_rms, size=array.shape).astype(np.float32)
    return np.clip(array, -1.0, 1.0)


def ctc_target(text: str, vocab: set[str]) -> str:
    """Spell a transcript with the letters of the MMS Tachelhit vocabulary."""
    text = normalize_latin_transcript(text).translate(_IRCAM_TO_MMS)
    text = "".join(ch if ch in vocab or ch == " " else "" for ch in text)
    return re.sub(r" +", " ", text).strip()


def evaluate(model, processor, sets: dict[str, Examples], batch_size: int) -> dict[str, dict]:
    model.eval()
    results = {}
    for name, ds in sets.items():
        preds = []
        for start in range(0, len(ds), batch_size):
            items = [ds[i] for i in range(start, min(start + batch_size, len(ds)))]
            with torch.autocast("cuda", torch.bfloat16, enabled=model.device.type == "cuda"):
                preds += ctc_transcribe(model, processor, [decode_audio(i["audio"]) for i in items])
        results[name] = score(preds, [row["text"] for row in ds.rows], "latin")
    model.train()
    if model.device.type == "cuda":
        torch.cuda.empty_cache()
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg["seed"])
    device, dtype = setup_device()
    if device == "cuda" and cfg.get("max_vram_gb"):
        # Clips of varying length fragment the GPU cache; a cap makes PyTorch recycle it instead.
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        torch.cuda.set_per_process_memory_fraction(min(1.0, cfg["max_vram_gb"] / total))
    out_dir = Path(cfg["output_dir"])

    model, processor = load_mms(cfg["model_name"], cfg["language"], dtype)
    if cfg.get("init_adapter"):
        load_adapter_weights(model, Path(cfg["init_adapter"]))
        print(f"initialized adapter weights from {cfg['init_adapter']}", flush=True)
    vocab = {token for token in processor.tokenizer.get_vocab() if len(token) == 1} - {"|"}
    model.config.ctc_zero_infinity = True
    model.config.ctc_loss_reduction = "mean"
    aug_cfg = cfg.get("augment") or {}
    if aug_cfg.get("spec_augment", False):
        model.config.apply_spec_augment = True
        model.config.mask_time_prob = aug_cfg.get("mask_time_prob", 0.05)
        model.config.mask_feature_prob = aug_cfg.get("mask_feature_prob", 0.05)
    model.requires_grad_(False)
    params = [p for _, p in adapter_weights(model)]
    for p in params:  # frozen weights stay in bf16, trained ones need full precision
        p.data = p.data.float()
        p.requires_grad_(True)
    model.to(device).train()
    # 48 layers of activations do not fit 16 GB; recompute them during the backward pass.
    model.gradient_checkpointing_enable({"use_reentrant": False})
    print(f"training {sum(p.numel() for p in params) / 1e6:.1f} M weights")

    gold_train = Examples.concat([
        quality_filter(load_source(name, "train", cfg.get("max_train_samples")), **cfg["filters"])
        for name in cfg["train_sources"]
    ])
    gold_repeat = int(cfg.get("gold_repeat", 1))
    parts_train = [gold_train] * gold_repeat
    if cfg.get("pseudo_labels"):
        pseudo = quality_filter(
            load_pseudo_labels(cfg["pseudo_labels"], max_hours=cfg.get("max_pseudo_hours")),
            **cfg["filters"],
        )
        print(f"pseudo: {len(pseudo)} clips ({pseudo.hours():.2f} h)", flush=True)
        parts_train.append(pseudo)
    train = Examples.concat(parts_train)
    for row in train.rows:
        row["text"] = ctc_target(row["text"], vocab)
    train = train.filter(lambda row: bool(row["text"]))
    evals = {
        name: quality_filter(load_source(name, "validation", cfg.get("max_eval_samples")))
        for name in cfg["eval_sources"]
    }
    print(f"train: {len(train)} clips ({train.hours():.2f} h, gold_repeat={gold_repeat})", flush=True)

    batch_size, epochs = cfg["batch_size"], cfg["epochs"]
    eval_batch_size = max(1, batch_size // 2)  # validation clips can be twice as long
    steps_per_epoch = -(-len(train) // batch_size)
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, cfg["warmup_steps"], steps_per_epoch * epochs
    )

    def mean_cer(results: dict) -> float:
        return sum(r["cer"] for r in results.values()) / len(results)

    results = evaluate(model, processor, evals, eval_batch_size)
    best, history = mean_cer(results), [{"epoch": 0, "results": results}]
    save_adapter(model, processor, out_dir, cfg["model_name"], cfg["language"])
    print(f"epoch 0 (stock adapter): validation CER {best:.2f}", flush=True)
    rng = random.Random(cfg["seed"])
    for epoch in range(1, epochs + 1):
        started, total = time.time(), 0.0
        order = list(range(len(train)))
        rng.shuffle(order)
        # Semi-sort in buckets so batches have similar durations (2-3x faster, much less padding).
        bucket_size = batch_size * 16
        batches = []
        for b_start in range(0, len(order), bucket_size):
            bucket = order[b_start : b_start + bucket_size]
            bucket.sort(key=lambda idx: train.rows[idx]["duration"])
            for s in range(0, len(bucket), batch_size):
                batches.append(bucket[s : s + batch_size])
        rng.shuffle(batches)
        for batch_indices in batches:
            items = [train[i] for i in batch_indices]
            arrays = [augment_audio(decode_audio(i["audio"]), rng, aug_cfg) for i in items]
            inputs = processor.feature_extractor(
                arrays, sampling_rate=SAMPLING_RATE,
                padding=True, return_attention_mask=True, return_tensors="pt",
            )
            tokens = processor.tokenizer(
                [i["text"] for i in items], padding=True, return_tensors="pt"
            )
            labels = tokens.input_ids.masked_fill(tokens.attention_mask.ne(1), -100)
            with torch.autocast("cuda", torch.bfloat16, enabled=device == "cuda"):
                loss = model(
                    inputs.input_values.to(device),
                    attention_mask=inputs.attention_mask.to(device),
                    labels=labels.to(device),
                ).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total += loss.item()
        results = evaluate(model, processor, evals, eval_batch_size)
        cer = mean_cer(results)
        history.append({"epoch": epoch, "loss": total / steps_per_epoch, "results": results})
        kept = cer < best
        if kept:
            best = cer
            save_adapter(model, processor, out_dir, cfg["model_name"], cfg["language"])
        print(
            f"epoch {epoch}: loss {total / steps_per_epoch:.3f}, validation CER {cer:.2f}"
            f"{' (saved)' if kept else ''}, {time.time() - started:.0f} s", flush=True,
        )
        with open(out_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
