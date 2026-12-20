"""Local web demo: record or upload Tachelhit speech, read it in Tifinagh, Latin, Arabic & French.

Usage:
    python app.py            # then open http://localhost:7860
"""

import argparse
from pathlib import Path

import gradio as gr

from tachelhit_asr.pipeline import TachelhitPipeline

EXAMPLES = Path(__file__).parent / "data" / "examples"


def build(pipeline: TachelhitPipeline) -> gr.Blocks:
    has_mt = pipeline.mt_model is not None

    def run(path: str | None):
        if not path:
            raise gr.Error("Enregistre ou dépose d'abord un fichier audio.")
        try:
            # Transcription first: appears immediately while translation runs.
            text = pipeline(path, ("tifinagh", "latin"))
            yield text["tifinagh"], text["latin"], "…", "…" if has_mt else ""
            if has_mt:
                tr = pipeline._translator()
                arabic = tr(text["tifinagh"], target="arabic") if text["tifinagh"] else ""
                french = tr(text["tifinagh"], target="french") if text["tifinagh"] else ""
            else:
                arabic = pipeline(path, ("arabic",))["arabic"]
                french = ""
        except ValueError as err:
            raise gr.Error(str(err)) from err
        if not (text["latin"] or arabic):
            gr.Warning("Aucune parole détectée : l'enregistrement est-il silencieux ?")
        yield text["tifinagh"], text["latin"], arabic, french

    with gr.Blocks(title="Tachelhit ASR ⵜⴰⵛⵍⵃⵉⵜ") as demo:
        gr.Markdown(
            "# Tachelhit ASR ⵜⴰⵛⵍⵃⵉⵜ\n"
            "Parle en tachelhit du Souss : **transcription** en tifinagh et latin IRCAM "
            "(MMS fine-tuné + modèle de langue KenLM), puis **traduction** en arabe et en français "
            "(NLLB-200 adapté au Souss)."
        )
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Audio")
                button = gr.Button("Transcrire et traduire", variant="primary")
            with gr.Column():
                tifinagh = gr.Textbox(label="Tifinagh (ⵜⴰⵛⵍⵃⵉⵜ)", lines=2)
                latin = gr.Textbox(label="Latin (IRCAM)", lines=2)
                arabic = gr.Textbox(label="Traduction arabe (العربية)", lines=2, rtl=True)
                french = gr.Textbox(label="Traduction française", lines=2)
        clips = sorted(str(p) for p in EXAMPLES.glob("*.wav"))
        if clips:
            gr.Examples(clips, inputs=audio, label="Exemples")
        lm_tag = f" + `{Path(pipeline.lm_path).name}`" if pipeline.lm_path else ""
        tr_tag = (
            f"`{Path(pipeline.mt_model).name}` (cascade)"
            if has_mt
            else f"`{Path(pipeline.arabic_model).name}` (Whisper)"
        )
        gr.Markdown(
            f"Transcription : `{Path(pipeline.latin_model).name}`{lm_tag} · "
            f"traduction : {tr_tag}"
        )
        button.click(run, audio, [tifinagh, latin, arabic, french])
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arabic-model")
    parser.add_argument("--latin-model")
    parser.add_argument("--lm")
    parser.add_argument("--mt-model")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    pipeline = TachelhitPipeline(
        args.arabic_model, args.latin_model, lm_path=args.lm, mt_model=args.mt_model
    )
    build(pipeline).launch(server_port=args.port)
