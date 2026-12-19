"""Local web demo: record or upload Tachelhit speech, read it in Tifinagh, Latin and Arabic.

Usage:
    python app.py            # then open http://localhost:7860
"""

import argparse
from pathlib import Path

import gradio as gr

from tachelhit_asr.pipeline import TachelhitPipeline

EXAMPLES = Path(__file__).parent / "data" / "examples"


def build(pipeline: TachelhitPipeline) -> gr.Blocks:
    def run(path: str | None):
        if not path:
            raise gr.Error("Enregistre ou dépose d'abord un fichier audio.")
        try:
            # Transcription first: it shows up while the translation is still running.
            text = pipeline(path, ("tifinagh", "latin"))
            yield text["tifinagh"], text["latin"], "…"
            arabic = pipeline(path, ("arabic",))["arabic"]
        except ValueError as err:
            raise gr.Error(str(err)) from err
        if not (text["latin"] or arabic):
            gr.Warning("Aucune parole détectée : l'enregistrement est-il silencieux ?")
        yield text["tifinagh"], text["latin"], arabic

    with gr.Blocks(title="Tachelhit ASR") as demo:
        gr.Markdown(
            "# Tachelhit ASR ⵜⴰⵛⵍⵃⵉⵜ\n"
            "Parle en tachelhit : transcription en tifinagh et en latin, traduction en arabe. "
            "Modèles expérimentaux, les erreurs sont fréquentes."
        )
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Audio")
                button = gr.Button("Transcrire et traduire", variant="primary")
            with gr.Column():
                tifinagh = gr.Textbox(label="Tifinagh", lines=2)
                latin = gr.Textbox(label="Latin (IRCAM)", lines=2)
                arabic = gr.Textbox(label="Traduction arabe", lines=2, rtl=True)
        clips = sorted(str(p) for p in EXAMPLES.glob("*.wav"))
        if clips:
            gr.Examples(clips, inputs=audio, label="Exemples")
        gr.Markdown(
            f"Transcription : `{Path(pipeline.latin_model).name}` · "
            f"traduction : `{Path(pipeline.arabic_model).name}`"
        )
        button.click(run, audio, [tifinagh, latin, arabic])
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arabic-model")
    parser.add_argument("--latin-model")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build(TachelhitPipeline(args.arabic_model, args.latin_model)).launch(server_port=args.port)
