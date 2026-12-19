# Tachelhit ASR ⵜⴰⵛⵍⵃⵉⵜ

Open speech recognition and speech translation for **Tachelhit** (Tashelhit, *tašlḥiyt*, ISO 639-3 `shi`),
the Amazigh language of the Souss region of Morocco, spoken by millions of people but rarely written.

> 🤗 Model: [huggingface.co/OthmaneW/tachelhit-asr](https://huggingface.co/OthmaneW/tachelhit-asr) · 🚧 work in progress

## Why

Most Tachelhit speakers use the language orally. Most open data pairs Tachelhit **audio with Arabic
translations**; transcriptions in the language's own script exist only in a few small, recent corpora
(about 3.5 hours in total, in three different scripts) and there is no shared benchmark. This project aims to:

1. **Phase A — speech translation:** Tachelhit speech → Arabic text, fine-tuning Whisper on existing data.
2. **Phase B — transcription:** a Tachelhit transcription test set (IRCAM Latin script, Tifinagh derived
   automatically) and a model that transcribes Tachelhit speech, starting from the small existing corpora.

Everything is trained on a single consumer AMD GPU (Radeon RX 9060 XT, 16 GB) with ROCm.

## Data

| Source name | Dataset | Content | Text | Licence |
|---|---|---|---|---|
| `dahimi` | [SoufianeDahimi/Tamazight-ASR-Dataset-v2](https://huggingface.co/datasets/SoufianeDahimi/Tamazight-ASR-Dataset-v2) | 15.5 h from 60 subtitled films | Arabic translation | Apache-2.0 |
| `tutlait_souss` | [Ma-OpenHub/Tutlait-v1](https://huggingface.co/datasets/Ma-OpenHub/Tutlait-v1) | 6.75 h crowdsourced, Souss accent only | Arabic translation | CC-BY-4.0 |
| `aitdihim_arabic` / `aitdihim_latin` | [aitdihimnassim/Tamazight-Arabic-Translation](https://huggingface.co/datasets/aitdihimnassim/Tamazight-Arabic-Translation) | 0.9 h | Arabic translation / **Latin transcription** | Apache-2.0 |
| `tosd` | [Tamazight-NLP/TOSD](https://huggingface.co/datasets/Tamazight-NLP/TOSD) | 1.4 h read by one speaker, Standard Moroccan Amazigh | **Tifinagh transcription**, converted to Latin on load | Apache-2.0 |
| `tachelhiyt_darija` | [NoureddineMOR/tachelhiyt-darija](https://huggingface.co/datasets/NoureddineMOR/tachelhiyt-darija) | 1.2 h read by 24 speakers | **Arabic-script transcription** | MIT |

`python -m tachelhit_asr.data` prints clips and hours per source and split.

### Splits

Model selection never touches a test set:

- **`dahimi`** — the published test split shares all 60 films and 19% of its sentences with the train
  split, so scores on it are optimistic. Two groups of 6 films are therefore removed from training:
  `validation` (model selection) and `test_unseen` (reporting). The published `test` is kept for
  comparison with other work.
- **`tutlait_souss`** — the dataset's own `train` / `validation` / `test`.
- **`tachelhiyt_darija`** — held-out speakers (16 / 4 / 5). All speakers read the same sentences, so its
  test set measures new voices, not new sentences.
- **`aitdihim_*`, `tosd`** — held-out sentences (80 / 10 / 10%).

### Training filter

About 4% of `dahimi` clips have subtitles that do not match the audio (for example a 40-character
sentence on a 0.6 s clip). Training drops clips above 25 characters per second; evaluation sets are left
untouched.

## Quick start

```bash
# 1. Install PyTorch for your hardware first (ROCm: see docs/SETUP_ROCM.md)
# 2. Install the project
pip install -e ".[dev]"
python scripts/check_gpu.py

# 3. Check the pipeline end to end (tiny model, a few samples)
python -m tachelhit_asr.train --config configs/smoke-test.yaml

# 4. Baseline: zero-shot Whisper, then fine-tune (add --resume to continue an interrupted run)
python -m tachelhit_asr.evaluate --model openai/whisper-small --out outputs/eval/zeroshot
python -m tachelhit_asr.train --config configs/whisper-small-shi2ar.yaml

# 5. Score the result on the test sets, then on the films never seen in training
python -m tachelhit_asr.evaluate --model outputs/whisper-small-shi2ar
python -m tachelhit_asr.evaluate --model outputs/whisper-small-shi2ar --sources dahimi --split test_unseen

# 6. Use it
python -m tachelhit_asr.transcribe recording.wav --model outputs/whisper-small-shi2ar
```

On WSL, `scripts/run_phase_a.sh` runs steps 4–5 in one go and resumes where it stopped.

### Configs

| Config | Task | Notes |
|---|---|---|
| `smoke-test.yaml` | pipeline check | whisper-tiny, 16 clips, runs on CPU |
| `whisper-small-shi2ar.yaml` | speech → Arabic | full fine-tuning, SpecAugment, early stopping |
| `whisper-large-v3-lora-shi2ar.yaml` | speech → Arabic | LoRA adapters (`pip install -e ".[lora]"`); not yet run on 16 GB |
| `whisper-small-shi-latin.yaml` | speech → Tachelhit (Latin) | Phase B starting point on ~2 h of data |

## Results

Speech → Arabic text. Metrics are computed on normalised Arabic text (diacritics and alef/ya/ta-marbuta
variants removed); `evaluate` also reports BLEU and 95% bootstrap intervals.

| Model | Test set | n | WER ↓ | CER ↓ | chrF ↑ |
|---|---|---|---|---|---|
| whisper-small (zero-shot) | dahimi `test`, first 500 clips | 500 | 221.2 | 182.3 | 8.6 |
| whisper-small (zero-shot) | tutlait_souss `test` | 150 | 138.9 | 115.9 | 11.6 |
| whisper-small (fine-tuned) | dahimi `test` / `test_unseen` | – | – | – | – |
| whisper-small (fine-tuned) | tutlait_souss `test` | – | – | – | – |

Zero-shot error rates above 100% come from repetition loops: without fine-tuning, Whisper often repeats
one word until the length limit. `evaluate` reports how often this happens as `loop_rate`.

## Related work

- **Tachelhiyt-Darija** ([Atouf et al., ICNLSP 2025](https://aclanthology.org/2025.icnlsp-1.37.pdf)) — a
  parallel read-speech corpus and Whisper baselines; a community whisper-small fine-tune reports 27.9%
  WER on its own evaluation set. Used here as `tachelhiyt_darija`.
- **Omnilingual ASR** ([Meta, 2025](https://ai.meta.com/blog/omnilingual-asr-advancing-automatic-speech-recognition/))
  — lists Tachelhit in Latin script (`shi_Latn`) among its 1,600+ languages; the natural zero-shot
  baseline for Phase B.
- **Common Voice Spontaneous Speech — Tashlhiyt**
  ([Mozilla Data Collective](https://datacollective.mozillafoundation.org/datasets/cmmysvqya00gjmf07wtgzt1nd))
  — 1.8 h from 10 speakers, CC0, mostly untranscribed: candidate audio for the Phase B test set.
- [SoufianeDahimi/whisper-small-tamazight](https://huggingface.co/SoufianeDahimi/whisper-small-tamazight)
  — an earlier Whisper fine-tune on the `dahimi` data, published without reported scores.

## Project layout

```
configs/              training configs (YAML -> Seq2SeqTrainingArguments, model and LoRA options)
src/tachelhit_asr/
  data.py             dataset sources, leak-free splits, quality filter, 16 kHz audio decoding
  train.py            Whisper fine-tuning (full or LoRA), features computed on the fly
  evaluate.py         evaluation + prediction dumps
  transcribe.py       command-line inference, long recordings included
  metrics.py          WER / CER / chrF / BLEU, bootstrap intervals, repetition-loop rate
  text.py             Arabic, Latin and Tifinagh text normalisation
  tifinagh.py         IRCAM Latin <-> Tifinagh transliteration
docs/                 ROCm setup, roadmap, transcription guide
```

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md).

## Licence

Code under MIT. Datasets and models keep the licences of their sources.
