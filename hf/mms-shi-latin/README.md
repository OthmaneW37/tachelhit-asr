---
license: cc-by-nc-4.0
language: [shi]
base_model: facebook/mms-1b-all
pipeline_tag: automatic-speech-recognition
---

# Tachelhit transcription adapter for Meta MMS (v0.2.0)

Adapter weights (2.2 M parameters) fine-tuned from the stock `shi` adapter of
[facebook/mms-1b-all](https://huggingface.co/facebook/mms-1b-all) using semi-supervised Souss
pseudo-labeling, SpecAugment, and acoustic augmentation (speed/gain/noise). Non-commercial use
only, as for MMS. Loaded automatically by [tachelhit-asr](https://github.com/OthmaneW37/tachelhit-asr).

| Test set | n | Stock CER / WER | v0.2 greedy CER / WER | v0.2 + KenLM 3-gram CER / WER |
|---|---:|---|---|---|
| `tosd` (read speech, IRCAM spelling) | 185 | 17.1 / 67.9 | 10.8 / 48.3 | **8.1 / 34.6** |
| `aitdihim_latin` (informal spelling) | 154 | 39.3 / 98.7 | **32.3** / 86.6 | 36.9 / **85.2** |

Trained on 1.8 h human-transcribed speech (`aitdihim_latin`, `tosd`, repeated 2×) plus 4.93 h of
confidence- and KenLM-filtered multi-speaker Souss pseudo-labels (`tachelhiyt_darija`,
`tutlait_souss`, `dahimi` train splits only).
