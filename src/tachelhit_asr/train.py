"""Fine-tune Whisper on Tachelhit speech.

Usage:
    python -m tachelhit_asr.train --config configs/whisper-small-shi2ar.yaml
    python -m tachelhit_asr.train --config configs/whisper-small-shi2ar.yaml --resume
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import (
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    set_seed,
)

from .data import SAMPLING_RATE, Examples, decode_audio, load_source, quality_filter
from .device import setup_device
from .metrics import score

MAX_LABEL_TOKENS = 448  # Whisper decoder context
MAX_AUDIO_SECONDS = 30.0  # Whisper encoder window

LORA_DEFAULTS = {
    "r": 32,
    "lora_alpha": 64,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "v_proj"],
    "bias": "none",
}


@dataclass
class SpeechCollator:
    """Decode audio, extract log-mel features and tokenise labels for one batch.

    Doing this per batch in the dataloader workers avoids caching 30 s of features per clip
    (about 1 MB each, 20 GB for the training set) and keeps data preparation instant.
    """

    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        batch = self.processor.feature_extractor(
            [decode_audio(f["audio"]) for f in features],
            sampling_rate=SAMPLING_RATE,
            return_attention_mask=True,  # lets SpecAugment skip the padded frames
            return_tensors="pt",
        )
        tokens = self.processor.tokenizer(
            [f["text"] for f in features],
            padding=True,
            truncation=True,
            max_length=MAX_LABEL_TOKENS,
            return_tensors="pt",
        )
        labels = tokens.input_ids.masked_fill(tokens.attention_mask.ne(1), -100)
        # The model prepends the start token itself during training.
        if (labels[:, 0] == self.decoder_start_token_id).all():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def build_model(cfg: dict):
    # `model_config` overrides WhisperConfig fields, e.g. SpecAugment and dropout.
    model = WhisperForConditionalGeneration.from_pretrained(
        cfg["model_name"], **cfg.get("model_config", {})
    )
    model.generation_config.language = cfg["language"]
    model.generation_config.task = cfg["task"]
    model.generation_config.forced_decoder_ids = None
    model.config.use_cache = False  # incompatible with gradient checkpointing
    if "lora" not in cfg:
        return model

    from peft import LoraConfig, get_peft_model

    def make_output_require_grad(module, inputs, output):
        if module.training:
            output.requires_grad_(True)

    # With frozen weights, checkpointed blocks need an input that requires grad,
    # otherwise no gradient reaches the adapters.
    model.model.encoder.conv1.register_forward_hook(make_output_require_grad)
    model = get_peft_model(model, LoraConfig(**{**LORA_DEFAULTS, **(cfg["lora"] or {})}))
    model.print_trainable_parameters()
    return model


def load_eval_sets(cfg: dict) -> dict[str, Examples]:
    split = cfg.get("eval_split", "validation")
    return {
        name: quality_filter(
            load_source(name, split, cfg.get("max_eval_samples")), max_duration=MAX_AUDIO_SECONDS
        )
        for name in cfg["eval_sources"]
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg.get("seed", 42))
    setup_device()

    processor = WhisperProcessor.from_pretrained(
        cfg["model_name"], language=cfg["language"], task=cfg["task"]
    )
    model = build_model(cfg)

    train_split = cfg.get("train_split", "train")
    filters = {"max_duration": MAX_AUDIO_SECONDS, **cfg.get("filters", {})}
    train_sets = []
    for name in cfg["train_sources"]:
        raw = load_source(name, train_split, cfg.get("max_train_samples"))
        clean = quality_filter(raw, **filters)
        print(f"train {name}: {len(clean)}/{len(raw)} clips kept, {clean.hours():.2f} h")
        train_sets.append(clean)
    train_ds = Examples.concat(train_sets)
    eval_sets = load_eval_sets(cfg)
    eval_ds = Examples.concat(list(eval_sets.values()))
    print(f"train: {len(train_ds)} clips ({train_ds.hours():.1f} h), eval: {len(eval_ds)} clips")

    def compute_metrics(pred):
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        preds = processor.batch_decode(pred.predictions, skip_special_tokens=True)
        refs = processor.batch_decode(label_ids, skip_special_tokens=True)
        return score(preds, refs, cfg.get("normalizer", "arabic"))

    callbacks = []
    if cfg.get("early_stopping_patience"):
        callbacks.append(EarlyStoppingCallback(cfg["early_stopping_patience"]))
    trainer = Seq2SeqTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(**cfg["training"]),
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=SpeechCollator(processor, model.config.decoder_start_token_id),
        compute_metrics=compute_metrics,
        processing_class=processor,
        callbacks=callbacks,
    )
    # Whisper's forward takes **kwargs but ignores `num_items_in_batch`, so the Trainer wrongly
    # assumes the loss is already averaged over accumulation steps and gradients come out N x too big.
    trainer.model_accepts_loss_kwargs = False
    output_dir = Path(trainer.args.output_dir)
    processor.save_pretrained(output_dir)
    trainer.train(resume_from_checkpoint=args.resume)

    if "lora" in cfg:
        # Merge the adapters so the result loads like any Whisper checkpoint.
        trainer.model = trainer.model.merge_and_unload()
    trainer.save_model()

    trainer.remove_callback(EarlyStoppingCallback)  # it only understands the combined eval set
    metrics = {
        name: trainer.evaluate(eval_dataset=ds, metric_key_prefix=f"eval_{name}")
        for name, ds in eval_sets.items()
        if len(ds)
    }
    with open(output_dir / "eval_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"split": cfg.get("eval_split", "validation"), "results": metrics}, f, indent=2)
    print(json.dumps(metrics, indent=2))
    if trainer.args.push_to_hub:
        trainer.push_to_hub()


if __name__ == "__main__":
    main()
