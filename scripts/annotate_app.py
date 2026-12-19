"""Correct draft transcripts in the browser. Run `python -m tachelhit_asr.bench` first.

Usage:
    python scripts/annotate_app.py      # then open http://localhost:7861
"""

import argparse

import gradio as gr

from tachelhit_asr.bench import BENCH_DIR, latest_annotations, read_jsonl, save_annotation
from tachelhit_asr.tifinagh import latin_to_tifinagh

ANNOTATIONS = BENCH_DIR / "annotations.jsonl"


def build(queue: list[dict]) -> gr.Blocks:
    def show(index: int, annotator: str):
        index = max(0, min(int(index), len(queue) - 1))
        clip = queue[index]
        done = latest_annotations(ANNOTATIONS, annotator.strip())
        saved = done.get(clip["id"])
        text = saved["text_latin"] if saved else clip["draft"]
        state = f"déjà annoté ({saved['status']})" if saved else "à faire"
        progress = (
            f"**Clip {index + 1} / {len(queue)}** · {clip['id']} · {clip['duration']} s · {state} · "
            f"{len(done)} annotés"
        )
        audio = str(BENCH_DIR / "audio" / f"{clip['id']}.wav")
        return index, progress, audio, text, latin_to_tifinagh(text), clip["arabic"]

    def next_todo(index: int, annotator: str):
        done = latest_annotations(ANNOTATIONS, annotator.strip())
        order = [*range(int(index) + 1, len(queue)), *range(int(index) + 1)]
        todo = next((i for i in order if queue[i]["id"] not in done), None)
        if todo is None:
            gr.Info("Tous les clips sont annotés.")
            todo = index
        return show(todo, annotator)

    def save(status: str):
        def handler(index: int, annotator: str, text: str):
            try:
                save_annotation(ANNOTATIONS, queue[int(index)], text, status, annotator)
            except ValueError as err:
                raise gr.Error(str(err)) from err
            return next_todo(index, annotator)

        return handler

    with gr.Blocks(title="Annotation tachelhit") as demo:
        index = gr.State(0)
        gr.Markdown(
            "# Annotation tachelhit\nÉcoute, corrige le brouillon en latin IRCAM, puis valide. "
            "Règles : `docs/TRANSCRIPTION_GUIDE.md`."
        )
        annotator = gr.Textbox(label="Annotateur (pseudo)", value="annotateur1")
        progress = gr.Markdown()
        audio = gr.Audio(label="Clip", type="filepath", interactive=False)
        text = gr.Textbox(label="Transcription (latin IRCAM)", lines=2)
        tifinagh = gr.Textbox(label="Aperçu tifinagh", interactive=False)
        arabic = gr.Textbox(label="Traduction arabe (contexte)", interactive=False, rtl=True)
        view = [index, progress, audio, text, tifinagh, arabic]
        with gr.Row():
            previous = gr.Button("← Précédent")
            ok = gr.Button("Valider", variant="primary")
            uncertain = gr.Button("Incertain")
            rejected = gr.Button("Rejeter (bruit)", variant="stop")
            following = gr.Button("Suivant →")
        text.change(latin_to_tifinagh, text, tifinagh)
        previous.click(lambda i, a: show(i - 1, a), [index, annotator], view)
        following.click(lambda i, a: show(i + 1, a), [index, annotator], view)
        for button, status in ((ok, "ok"), (uncertain, "uncertain"), (rejected, "rejected")):
            button.click(save(status), [index, annotator, text], view)
        annotator.submit(lambda a: next_todo(-1, a), annotator, view)
        demo.load(lambda a: next_todo(-1, a), annotator, view)
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args()
    clips = read_jsonl(BENCH_DIR / "queue.jsonl")
    if not clips:
        raise SystemExit("No clips yet: run `python -m tachelhit_asr.bench` first.")
    build(clips).launch(server_port=args.port, allowed_paths=[str(BENCH_DIR)])
