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

import torch
import yaml
from transformers import get_linear_schedule_with_warmup, set_seed

from .data import SAMPLING_RATE, Examples, decode_audio, load_source, quality_filter
from .device import setup_device
from .infer import adapter_weights, ctc_transcribe, load_mms, save_adapter
from .metrics import score
from .text import normalize_latin_transcript

# The stock adapter spells with its own letters; keeping them lets training reuse its output head.
# `normalize_latin` maps them back. The last five have no MMS letter and lose a distinction.
_IRCAM_TO_MMS = str.maketrans({
    "ɣ": "ġ", "c": "š", "ɛ": "ε", "x": "ḫ", "ṛ": "r", "ʷ": "w", "o": "u", "p": "b", "v": "f",
})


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
    vocab = {token for token in processor.tokenizer.get_vocab() if len(token) == 1} - {"|"}
    model.config.ctc_zero_infinity = True
    model.config.ctc_loss_reduction = "mean"
    model.requires_grad_(False)
    params = [p for _, p in adapter_weights(model)]
    for p in params:  # frozen weights stay in bf16, trained ones need full precision
        p.data = p.data.float()
        p.requires_grad_(True)
    model.to(device).train()
    # 48 layers of activations do not fit 16 GB; recompute them during the backward pass.
    model.gradient_checkpointing_enable({"use_reentrant": False})
    print(f"training {sum(p.numel() for p in params) / 1e6:.1f} M weights")

    train = Examples.concat([
        quality_filter(load_source(name, "train", cfg.get("max_train_samples")), **cfg["filters"])
        for name in cfg["train_sources"]
    ])
    for row in train.rows:
        row["text"] = ctc_target(row["text"], vocab)
    train = train.filter(lambda row: bool(row["text"]))
    evals = {
        name: quality_filter(load_source(name, "validation", cfg.get("max_eval_samples")))
        for name in cfg["eval_sources"]
    }
    print(f"train: {len(train)} clips ({train.hours():.2f} h)")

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
        for start in range(0, len(order), batch_size):
            items = [train[i] for i in order[start : start + batch_size]]
            inputs = processor.feature_extractor(
                [decode_audio(i["audio"]) for i in items], sampling_rate=SAMPLING_RATE,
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
