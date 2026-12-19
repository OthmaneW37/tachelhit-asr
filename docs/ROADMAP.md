# Roadmap

## Phase A — Speech translation (Tachelhit audio → Arabic text)
- [x] Project skeleton, data loaders, training and evaluation scripts
- [x] ROCm environment working on RX 9060 XT (`scripts/setup_wsl_rocm.sh`, `scripts/check_gpu.py`)
- [x] Smoke test passes on GPU (`configs/smoke-test.yaml`)
- [x] Leak-free splits: validation for model selection, `dahimi` films held out as `test_unseen`
- [x] Training filter for misaligned subtitles, SpecAugment, early stopping, optional LoRA
- [x] Zero-shot baseline: whisper-small (first 500 `dahimi` test clips, all `tutlait_souss` test)
- [ ] Re-run the zero-shot baseline on the full test sets and `test_unseen` (`scripts/run_phase_a.sh`)
- [ ] Fine-tune whisper-small; report WER / CER / chrF / BLEU per test set, seen vs unseen films
- [ ] Larger model: whisper-large-v3 with LoRA (`configs/whisper-large-v3-lora-shi2ar.yaml`)
- [ ] Error analysis by a native speaker (what is lost in translation?)
- [ ] Publish model + model card on the Hub

## Phase B — Transcription benchmark (Tachelhit audio → Tachelhit text)
- [x] Loaders for the existing transcribed corpora: `aitdihim_latin`, `tosd` (Tifinagh → Latin),
      `tachelhiyt_darija` (Arabic script)
- [ ] Baseline on existing data (`configs/whisper-small-shi-latin.yaml`); compare language tokens
- [ ] Zero-shot baseline with Meta Omnilingual ASR (`shi_Latn`)
- [ ] Check with a native speaker how far the three corpora follow the IRCAM orthography
- [ ] Learn the IRCAM Latin orthography ([TRANSCRIPTION_GUIDE.md](TRANSCRIPTION_GUIDE.md))
- [ ] Transcribe 2–5 h of audio (licensed sources such as Common Voice Tashlhiyt + consented recordings)
- [ ] Have a sample reviewed by a literate Tachelhit speaker; measure inter-annotator agreement
- [ ] Publish `tachelhit-asr-bench` dataset (test set first)
- [ ] Fine-tune Whisper / MMS for transcription; Tifinagh output via `tifinagh.py`
- [ ] Gradio demo on Hugging Face Spaces
- [ ] Short technical report

## Ideas for later
- Multi-task model: transcribe **and** translate (Arabic / French)
- Pseudo-label the 20 h of translation-only audio with the Phase B model, then retrain on both
- Add the other accents of `Tutlait-v1` (Central Atlas, 14 h) as auxiliary training data
- Speaker / accent robustness study (Souss sub-regions)
