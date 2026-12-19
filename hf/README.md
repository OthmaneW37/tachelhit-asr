---
language:
- shi
- ar
license: mit
library_name: transformers
pipeline_tag: automatic-speech-recognition
base_model: openai/whisper-small
datasets:
- SoufianeDahimi/Tamazight-ASR-Dataset-v2
- Ma-OpenHub/Tutlait-v1
- aitdihimnassim/Tamazight-Arabic-Translation
tags:
- tachelhit
- tashelhit
- amazigh
- berber
- whisper
- speech-translation
- low-resource
---

# Tachelhit ASR ⵜⴰⵛⵍⵃⵉⵜ

🚧 **Experimental: translations are often wrong. Not suitable for real use.**

Speech recognition and speech translation for **Tachelhit** (Souss Amazigh, `shi`).

- **Phase A:** Tachelhit speech → Arabic text (Whisper fine-tuned on existing open data).
- **Phase B:** Tachelhit transcription benchmark and model (IRCAM Latin, Tifinagh derived automatically).

Code, configs and roadmap: [github.com/OthmaneW37/tachelhit-asr](https://github.com/OthmaneW37/tachelhit-asr)

## Two models in this repository

| Folder | Task | Base model | Licence |
|---|---|---|---|
| root | speech → Arabic text | openai/whisper-small | MIT |
| [`mms-shi-latin/`](mms-shi-latin) | speech → Tachelhit in Latin letters (and Tifinagh) | facebook/mms-1b-all | **CC-BY-NC 4.0** |

The transcription adapter is the more accurate of the two. To use both:

```bash
pip install "tachelhit-asr @ git+https://github.com/OthmaneW37/tachelhit-asr"   # after PyTorch
tachelhit-asr clip.wav
```

## Usage of the Arabic model

The model at the root outputs **Arabic text**: it translates Tachelhit speech, it does not transcribe it.

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="OthmaneW/tachelhit-asr")
print(asr("clip.wav", generate_kwargs={"language": "arabic", "task": "transcribe"})["text"])
```

## Training data

| Dataset | Used | Licence |
|---|---|---|
| [SoufianeDahimi/Tamazight-ASR-Dataset-v2](https://huggingface.co/datasets/SoufianeDahimi/Tamazight-ASR-Dataset-v2) | 48 of 60 films; 12 held out for validation and testing | Apache-2.0 |
| [Ma-OpenHub/Tutlait-v1](https://huggingface.co/datasets/Ma-OpenHub/Tutlait-v1) | Souss accent, train split | CC-BY-4.0 |
| [aitdihimnassim/Tamazight-Arabic-Translation](https://huggingface.co/datasets/aitdihimnassim/Tamazight-Arabic-Translation) | Arabic translations, 80% of sentences | Apache-2.0 |

Clips whose subtitle cannot match the audio (more than 25 characters per second) are dropped from training.

## Results

| Test set | n | chrF ↑ (zero-shot → fine-tuned) | BLEU ↑ | WER ↓ |
|---|---|---|---|---|
| dahimi `test` (films seen in training) | 2035 | 8.7 → 16.6 | 1.1 | 120.0 |
| dahimi `test_unseen` (films not seen) | 1738 | 9.0 → 16.9 | 1.1 | 118.3 |
| tutlait_souss `test` | 150 | 11.2 → 16.2 | 0.8 | 118.8 |

## Limitations

- Most training audio comes from films: acted speech, background music, a limited set of voices.
- The Arabic references are subtitles extracted by OCR and crowdsourced translations; both contain errors.
- Other Amazigh varieties (Central Atlas Tamazight, Tarifit, Kabyle) are not covered.

## Hardware

Trained on a single AMD Radeon RX 9060 XT (16 GB) with ROCm.
