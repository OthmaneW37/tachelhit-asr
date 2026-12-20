"""Record clean multi-speaker Souss Tachelhit clips (read prompts + spontaneous questions).

Designed for short 5-10 min micro-sessions across multiple speakers (family, friends, different
Souss towns) to avoid single-speaker overfitting. Audio is saved at 16 kHz mono WAV alongside a
JSONL manifest (`data/recordings/manifest.jsonl`).

Usage:
    python scripts/record_app.py        # then open http://localhost:7862
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gradio as gr
import soundfile as sf

from tachelhit_asr.data import SAMPLING_RATE, decode_audio
from tachelhit_asr.tifinagh import latin_to_tifinagh

REC_DIR = Path("data/recordings")
MANIFEST = REC_DIR / "manifest.jsonl"

# Curated pure Souss Tachelhit prompts: everyday speech, emphatics (ḍ ṭ ṣ ẓ ṛ), labialised (gʷ kʷ),
# numbers, code-switching, and open-ended spontaneous prompts.
PROMPTS: list[dict[str, str]] = [
    {"id": "read_01", "style": "read", "text": "azul fllak a gma, manzakmin ?", "hint": "Salut mon frère, comment vas-tu ?"},
    {"id": "read_02", "style": "read", "text": "labas lḥamdulillah, mani tddit ass ad ?", "hint": "Ça va dieu merci, où es-tu allé aujourd'hui ?"},
    {"id": "read_03", "style": "read", "text": "ar ttiriɣ tutlayt inu tamaziɣt bzzaf", "hint": "J'aime beaucoup ma langue amazighe"},
    {"id": "read_04", "style": "read", "text": "mani igan tamazirt nk ? nkkini n agadir", "hint": "D'où viens-tu ? Moi je suis d'Agadir"},
    {"id": "read_05", "style": "read", "text": "irbi ɛafak fk iyi imik n waman iɣ dark llan", "hint": "S'il te plaît donne-moi un peu d'eau si tu en as"},
    {"id": "read_06", "style": "read", "text": "atay ak isrbḥ rbbi, bla skkʷar", "hint": "Un thé s'il te plaît, sans sucre"},
    {"id": "read_07", "style": "read", "text": "mnck a iswa uyad ? is iɣla nɣ d rxa ?", "hint": "Combien coûte ceci ? Est-ce cher ou bon marché ?"},
    {"id": "read_08", "style": "read", "text": "ad dduɣ s ssuq azkka ɣ tufat", "hint": "J'irai au marché demain matin"},
    {"id": "read_09", "style": "read", "text": "ur ssinɣ ma rad skrɣ ɣila", "hint": "Je ne sais pas quoi faire maintenant"},
    {"id": "read_10", "style": "read", "text": "aḍaṛ inu ar iyi itqraḥ zɣ iḍgam", "hint": "Mon pied me fait mal depuis hier"},
    {"id": "read_11", "style": "read", "text": "agʷmar amllal izzl ɣ tgant", "hint": "Le cheval blanc court dans la forêt"},
    {"id": "read_12", "style": "read", "text": "tiɣrmt n tiznit tfulki bzzaf ɣ tgrst", "hint": "La ville de Tiznit est très belle en hiver"},
    {"id": "read_13", "style": "read", "text": "yan sin kraḍ kkuẓ smmus sḍis sa tam tẓa mraw", "hint": "Nombres de 1 à 10"},
    {"id": "read_14", "style": "read", "text": "is tẓṛit baba d immi ɣ tgmmi ?", "hint": "As-tu vu papa et maman à la maison ?"},
    {"id": "read_15", "style": "read", "text": "waxxa ɣila, rad ak d ɣrɣ ɣ ttdggʷat", "hint": "D'accord maintenant, je t'appellerai ce soir"},
    {"id": "read_16", "style": "read", "text": "taslit n unzar tban d ḍaṛat n unẓaṛ", "hint": "L'arc-en-ciel est apparu après la pluie"},
    {"id": "read_17", "style": "read", "text": "iɣzzif ur ili amalu", "hint": "Long sans ombre (proverbe)"},
    {"id": "read_18", "style": "read", "text": "tarudant d tafrawt d cttuka gant timizar n sus", "hint": "Taroudant, Tafraout et Chtouka sont des régions du Souss"},
    {"id": "read_19", "style": "read", "text": "ar ttdduɣ s tmdint s ṭṭumubil nɣ d lkar", "hint": "Je vais en ville en voiture ou en car"},
    {"id": "read_20", "style": "read", "text": "tanmmirt bahra a ultma, ak iɛawn rbbi", "hint": "Merci beaucoup ma sœur, que Dieu t'aide"},
    {"id": "spont_01", "style": "spontaneous", "text": "", "hint": "[Parole libre 10-20s] Décris en tachelhit ce que tu as fait aujourd'hui."},
    {"id": "spont_02", "style": "spontaneous", "text": "", "hint": "[Parole libre 10-20s] Parle de ta ville ou de ton village d'origine dans le Souss."},
    {"id": "spont_03", "style": "spontaneous", "text": "", "hint": "[Parole libre 10-20s] Explique comment préparer ton plat préféré (tajine, amlou, couscous…)."},
    {"id": "spont_04", "style": "spontaneous", "text": "", "hint": "[Parole libre 10-20s] Raconte un souvenir ou un voyage récent en tachelhit."},
    {"id": "spont_05", "style": "spontaneous", "text": "", "hint": "[Parole libre 10-20s] Explique ton travail ou tes études en quelques phrases naturelles."},
]

REGIONS = ["Agadir", "Tiznit", "Taroudant", "Tafraout", "Chtouka / Biougra", "Inezgane / Ait Melloul", "Essaouira / Haha", "Ouarzazate / Tata", "Autre Souss"]


def count_saved(speaker: str) -> int:
    if not MANIFEST.is_file():
        return 0
    return sum(
        1 for line in MANIFEST.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("speaker_id") == speaker
    )


def build() -> gr.Blocks:
    def show(idx: int, speaker: str):
        idx = max(0, min(int(idx), len(PROMPTS) - 1))
        p = PROMPTS[idx]
        done = count_saved(speaker.strip())
        header = (
            f"**Prompt {idx + 1} / {len(PROMPTS)}** · `{p['id']}` ({p['style']}) · "
            f"{done} clips enregistrés par `{speaker.strip() or '?'}`"
        )
        return idx, header, p["hint"], p["text"], latin_to_tifinagh(p["text"]), None

    def save_clip(idx: int, speaker: str, gender: str, region: str, text: str, audio_path: str | None):
        speaker = speaker.strip()
        if not speaker:
            raise gr.Error("Entre un identifiant locuteur (ex: othmane, mama, karim).")
        if not audio_path:
            raise gr.Error("Enregistre d'abord un clip au micro avant de sauvegarder.")
        array = decode_audio({"path": audio_path})
        duration = round(len(array) / SAMPLING_RATE, 3)
        if duration < 0.5:
            raise gr.Error("Enregistrement trop court (< 0.5 s).")

        p = PROMPTS[int(idx)]
        ts = int(time.time() * 1000)
        clip_id = f"{speaker}_{p['id']}_{ts}"
        wav_dir = REC_DIR / "audio"
        wav_dir.mkdir(parents=True, exist_ok=True)
        out_wav = wav_dir / f"{clip_id}.wav"
        sf.write(out_wav, array, SAMPLING_RATE, subtype="PCM_16")

        record = {
            "id": clip_id,
            "audio_path": str(out_wav.as_posix()),
            "prompt_id": p["id"],
            "style": p["style"],
            "text_latin": text.strip(),
            "text_tifinagh": latin_to_tifinagh(text.strip()) if text.strip() else "",
            "speaker_id": speaker,
            "gender": gender,
            "region": region,
            "duration": duration,
            "license": "CC-BY-4.0",
        }
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        with open(MANIFEST, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        gr.Info(f"Enregistré : {clip_id} ({duration} s)")
        return show((int(idx) + 1) % len(PROMPTS), speaker)

    with gr.Blocks(title="Collecte vocale Tachelhit (Souss)") as demo:
        idx = gr.State(0)
        gr.Markdown(
            "# Collecte vocale Tachelhit du Souss ⵜⴰⵛⵍⵃⵉⵜ\n"
            "Objectif : **micro-sessions de 5–10 min par locuteur** (varier les voix, âges et villes du Souss)."
        )
        with gr.Row():
            speaker = gr.Textbox(label="Locuteur (pseudo)", value="locuteur1")
            gender = gr.Dropdown(["homme", "femme", "autre"], label="Genre", value="homme")
            region = gr.Dropdown(REGIONS, label="Ville / région du Souss", value="Agadir")
        header = gr.Markdown()
        hint = gr.Textbox(label="Consigne / sens en français", interactive=False)
        text = gr.Textbox(label="Texte à lire (ou transcription libre en latin IRCAM)", lines=2)
        tifinagh = gr.Textbox(label="Aperçu tifinagh", interactive=False)
        audio = gr.Audio(sources=["microphone"], type="filepath", label="Enregistrement micro")
        with gr.Row():
            prev_btn = gr.Button("← Précédent")
            save_btn = gr.Button("Sauvegarder & Suivant →", variant="primary")
            skip_btn = gr.Button("Passer →")

        view = [idx, header, hint, text, tifinagh, audio]
        text.change(latin_to_tifinagh, text, tifinagh)
        prev_btn.click(lambda i, s: show(i - 1, s), [idx, speaker], view)
        skip_btn.click(lambda i, s: show(i + 1, s), [idx, speaker], view)
        save_btn.click(save_clip, [idx, speaker, gender, region, text, audio], view)
        demo.load(lambda s: show(0, s), speaker, view)
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7862)
    args = parser.parse_args()
    build().launch(server_port=args.port)
