---
license: cc-by-nc-4.0
language: [shi]
base_model: facebook/mms-1b-all
pipeline_tag: automatic-speech-recognition
---

# Tachelhit transcription adapter for Meta MMS

Adapter weights (2.2 M parameters) fine-tuned from the stock `shi` adapter of
[facebook/mms-1b-all](https://huggingface.co/facebook/mms-1b-all). Non-commercial use only, as for MMS.
It is loaded by the [tachelhit-asr](https://github.com/OthmaneW37/tachelhit-asr) package.

| Test set | n | CER (stock → fine-tuned) | WER (stock → fine-tuned) |
|---|---|---|---|
| TOSD (read speech, one speaker also seen in training) | 185 | 17.1 → **11.2** | 67.9 → **50.7** |
| Tamazight-Arabic-Translation (informal spelling) | 154 | 39.3 → **32.4** | 98.7 → **85.6** |

Trained on 1.8 h from [aitdihimnassim/Tamazight-Arabic-Translation](https://huggingface.co/datasets/aitdihimnassim/Tamazight-Arabic-Translation)
and [Tamazight-NLP/TOSD](https://huggingface.co/datasets/Tamazight-NLP/TOSD) (both Apache-2.0).
Output uses IRCAM letters, except that ṛ, ʷ, o, p and v are written r, w, u, b and f.
