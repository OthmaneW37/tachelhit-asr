---
license: cc-by-nc-4.0
language:
- shi
- ar
- fr
- en
base_model: Tamazight-NLP/NLLB-200-600M-Tamazight-16-04-2026-3-epoch
pipeline_tag: translation
---

# NLLB-200-600M Souss Tachelhit Translator (`nllb-shi2ar`, v0.2.0)

Fine-tuned from `Tamazight-NLP/NLLB-200-600M-Tamazight-16-04-2026-3-epoch` on **29,784 parallel pairs**
for spoken Souss Tachelhit (`tzm_Tfng` input → `arb_Arab`, `fra_Latn`, `eng_Latn`):
- Spoken Souss gold pairs (`aitdihim`, 3×)
- ASR-error-aware Souss pairs (`dahimi` & `tutlait_souss` train splits transcribed by MMS + KenLM)
- Clean Moroccan Amazigh TV subtitles (`Tamazight-NLP/TAWNZA_TIFINAGH_ARABIC_DATASET`, 12,000 pairs)
- Tachelhit–English Tatoeba replay (4,000 pairs) to preserve multilingual French/English transfer.

Non-commercial use only (inherited from Meta NLLB-200). Loaded automatically by
[tachelhit-asr](https://github.com/OthmaneW37/tachelhit-asr).
