---
license: cc-by-sa-4.0
language: [shi]
---

# Tachelhit 3-gram KenLM Language Model (v0.2.0)

Interpolated Kneser-Ney 3-gram ARPA language model (`tachelhit_3gram.arpa`) aligned to the Meta MMS
`shi` character vocabulary for shallow-fusion CTC beam-search decoding (`pyctcdecode` + `kenlm`).

- **Corpus:** 475,279 cleaned pure Tachelhit sentences (`shiwiki`, `English-Tashlhit-Dictionary`,
  `Tatoeba shi`, `MT560 shi`, Amazigh proverbs, and ASR `train` splits only — zero val/test overlap).
- **Vocabulary:** 55,462 unique words · 393,290 bigrams · 734,565 trigrams.
- **Impact on `tosd` test:** WER `48.3 → 34.6`, CER `10.8 → 8.1`, BLEU `29.2 → 48.3`.
