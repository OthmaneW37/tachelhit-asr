---
language:
- shi
- ar
- fr
license: mit
library_name: transformers
pipeline_tag: automatic-speech-recognition
base_model: openai/whisper-small
datasets:
- SoufianeDahimi/Tamazight-ASR-Dataset-v2
- Ma-OpenHub/Tutlait-v1
- aitdihimnassim/Tamazight-Arabic-Translation
- Tamazight-NLP/TOSD
- NoureddineMOR/tachelhiyt-darija
- Tamazight-NLP/TAWNZA_TIFINAGH_ARABIC_DATASET
tags:
- tachelhit
- tashelhit
- amazigh
- berber
- whisper
- mms
- nllb
- kenlm
- speech-translation
- low-resource
---

# Tachelhit ASR ⵜⴰⵛⵍⵃⵉⵜ (v0.2.0)

Open speech recognition and speech translation for **Tachelhit** (Souss Amazigh, `shi`):
**Tifinagh (`ⵜⴰⵛⵍⵃⵉⵜ`)**, **IRCAM Latin**, **Arabic**, and **French**.

Code, configs, training scripts and web demo: [github.com/OthmaneW37/tachelhit-asr](https://github.com/OthmaneW37/tachelhit-asr)

## Models in this repository (v0.2.0)

| Folder | Task | Base model | Licence |
|---|---|---|---|
| [`mms-shi-latin/`](mms-shi-latin) | Speech → Tachelhit (IRCAM Latin & Tifinagh) | `facebook/mms-1b-all` (v2-final semi-supervised) | **CC-BY-NC 4.0** |
| [`lm/`](lm) | 3-gram KenLM language model (475k pure Tachelhit sentences) | Kneser-Ney ARPA (`shiwiki`, Tatoeba, MT560, dict) | **CC-BY-SA 4.0** |
| [`nllb-shi2ar/`](nllb-shi2ar) | Tachelhit Tifinagh → Arabic, French & English (cascade MT) | `NLLB-200-600M-Tamazight` (Souss ASR-aware FT) | **CC-BY-NC 4.0** |
| root (`/`) | Speech → Arabic text (direct Phase A baseline) | `openai/whisper-small` | MIT |

## Quick start (full v0.2.0 cascade: Tifinagh + Latin + Arabic + French)

```bash
pip install "tachelhit-asr[lm] @ git+https://github.com/OthmaneW37/tachelhit-asr"  # after PyTorch
tachelhit-asr clip.wav
```

Or in Python:

```python
from tachelhit_asr.pipeline import TachelhitPipeline

pipe = TachelhitPipeline()
print(pipe("clip.wav", ("tifinagh", "latin", "arabic", "french")))
```

## Direct root model (Whisper speech → Arabic baseline)

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="OthmaneW/tachelhit-asr")
print(asr("clip.wav", generate_kwargs={"language": "arabic", "task": "transcribe"})["text"])
```

## Results (v0.2.0)

### Transcription: speech → Tachelhit (IRCAM Latin)

| Model | Test set | n | WER ↓ | CER ↓ | BLEU ↑ |
|---|---|---:|---:|---:|---:|
| MMS-1B stock (`shi`) | `tosd` | 185 | 67.9 | 17.1 | 11.4 |
| MMS-1B v2-final (greedy) | `tosd` | 185 | 48.3 | 10.8 | 29.2 |
| **MMS-1B v2-final + KenLM 3-gram** | `tosd` | 185 | **34.6** | **8.1** | **48.3** |
| MMS-1B stock (`shi`) | `aitdihim_latin` | 154 | 98.7 | 39.3 | 0.9 |
| MMS-1B v2-final (greedy) | `aitdihim_latin` | 154 | 86.6 | **32.3** | 2.2 |
| **MMS-1B v2-final + KenLM 3-gram** | `aitdihim_latin` | 154 | **85.2** | 36.9 | **2.7** |

### Translation: speech → Arabic (direct Whisper vs v0.2.0 Cascade)

| Model | Test set | n | WER ↓ | CER ↓ | chrF ↑ | BLEU ↑ |
|---|---|---:|---:|---:|---:|---:|
| Whisper-small (direct, fine-tuned) | `dahimi` (`test_unseen`) | 1738 | 118.3 | 88.4 | 16.9 | 1.1 |
| **Cascade v0.2 (`mms-shi-latin` + `lm` → `nllb-shi2ar`)** | `dahimi` (`test_unseen`) | 1738 | **98.4** | **72.9** | **19.3** | **2.3** |
| Whisper-small (direct, fine-tuned) | `tutlait_souss` (`test`) | 150 | 118.8 | 86.1 | 16.2 | 0.8 |
| **Cascade v0.2 (`mms-shi-latin` + `lm` → `nllb-shi2ar`)** | `tutlait_souss` (`test`) | 150 | **94.3** | **69.5** | **19.9** | **1.8** |
| **Cascade v0.2 (`mms-shi-latin` + `lm` → `nllb-shi2ar`)** | `aitdihim_arabic` (`test`) | 154 | **96.2** | **72.0** | **21.0** | **2.4** |

## Hardware

Trained on a single consumer AMD Radeon RX 9060 XT (16 GB) with ROCm 7.2.1 under WSL2.
