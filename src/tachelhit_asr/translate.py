"""Text translation from Tachelhit (Tifinagh or IRCAM Latin) to Arabic, French, and English.

Used in the cascaded speech-translation pipeline:
    Tachelhit audio -> MMS/OmniASR (+ KenLM) -> Tifinagh -> NLLB-200 -> Arabic / French / English
"""

from __future__ import annotations

import re
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .device import setup_device
from .tifinagh import latin_to_tifinagh

DEFAULT_MT_MODEL = "Tamazight-NLP/NLLB-200-600M-Tamazight-16-04-2026-3-epoch"
SRC_LANG = "tzm_Tfng"
TARGET_LANGS = {
    "arabic": "arb_Arab",
    "french": "fra_Latn",
    "english": "eng_Latn",
}
_TIFINAGH_RE = re.compile(r"[\u2D30-\u2D7F]")


def ensure_tifinagh(text: str) -> str:
    """Ensure input text is in Neo-Tifinagh (NLLB's `tzm_Tfng` script)."""
    text = text.strip()
    if not text:
        return ""
    if _TIFINAGH_RE.search(text):
        return text
    return latin_to_tifinagh(text)


class NLLBTranslator:
    """Wrapper around NLLB-200 (stock or Souss-adapted) for Tachelhit -> Arabic/French/English."""

    def __init__(self, model: str | Path = DEFAULT_MT_MODEL, src_lang: str = SRC_LANG):
        self.model_id = str(model)
        self.src_lang = src_lang
        self.device, self.dtype = setup_device()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, src_lang=self.src_lang)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            self.model_id, dtype=self.dtype
        ).to(self.device).eval()

    @torch.inference_mode()
    def translate(
        self,
        texts: list[str],
        target: str = "arabic",
        batch_size: int = 16,
        num_beams: int = 4,
        max_new_tokens: int = 128,
    ) -> list[str]:
        tgt_code = TARGET_LANGS.get(target, target)
        bos_id = self.tokenizer.convert_tokens_to_ids(tgt_code)
        if bos_id is None or bos_id == self.tokenizer.unk_token_id:
            raise ValueError(f"Unknown NLLB target language code: {tgt_code!r}")

        prepared = [ensure_tifinagh(t) for t in texts]
        non_empty_idx = [i for i, t in enumerate(prepared) if t]
        outputs = [""] * len(texts)
        if not non_empty_idx:
            return outputs

        for start in range(0, len(non_empty_idx), batch_size):
            idxs = non_empty_idx[start : start + batch_size]
            batch_texts = [prepared[i] for i in idxs]
            enc = self.tokenizer(
                batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=256
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            ids = self.model.generate(
                **enc,
                forced_bos_token_id=bos_id,
                num_beams=num_beams,
                no_repeat_ngram_size=3,
                max_new_tokens=max_new_tokens,
            )
            decoded = self.tokenizer.batch_decode(ids, skip_special_tokens=True)
            for i, tr in zip(idxs, decoded):
                outputs[i] = tr.strip()
        return outputs

    def __call__(self, text: str, target: str = "arabic", **kwargs) -> str:
        return self.translate([text], target=target, **kwargs)[0]
