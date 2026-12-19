import pytest

from tachelhit_asr.bench import latest_annotations, save_annotation


def test_annotations_are_append_only_and_last_one_wins(tmp_path):
    path = tmp_path / "annotations.jsonl"
    clip = {"id": "clip-1"}
    save_annotation(path, clip, "azul", "uncertain", "a")
    save_annotation(path, clip, "azul  Fllawn", "ok", "a")
    save_annotation(path, clip, "azul flla", "ok", "b")
    mine = latest_annotations(path, "a")["clip-1"]
    assert mine["text_latin"] == "azul fllawn" and mine["status"] == "ok"
    assert mine["text_tifinagh"] == "ⴰⵣⵓⵍ ⴼⵍⵍⴰⵡⵏ"
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3


def test_annotations_reject_empty_text_unless_the_clip_is_rejected(tmp_path):
    path = tmp_path / "annotations.jsonl"
    with pytest.raises(ValueError):
        save_annotation(path, {"id": "x"}, "  ", "ok", "a")
    with pytest.raises(ValueError):
        save_annotation(path, {"id": "x"}, "azul", "ok", " ")
    save_annotation(path, {"id": "x"}, "", "rejected", "a")
    assert latest_annotations(path)["x"]["status"] == "rejected"
