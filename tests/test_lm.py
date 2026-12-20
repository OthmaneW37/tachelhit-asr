import pytest

from tachelhit_asr.lm import build_arpa_lm, clean_tachelhit_lm_text, mms_decoder_labels


def test_clean_tachelhit_lm_text_handles_mt560_and_mms_vocab():
    vocab = set("abdefghijklmnqrstuwyzâÿġšεḍḥḫṣṭẓ")
    raw = "a @-@ ur @-@ ntɛjjab ig ̇ z ̣ h ̱ š"
    assert clean_tachelhit_lm_text(raw, vocab) == "a ur ntεjjab iġ ẓ ḥ š"


def test_build_arpa_lm_writes_valid_arpa(tmp_path):
    arpa = tmp_path / "tiny.arpa"
    sentences = [
        "azul fllak a gma",
        "azul fllak a ultma",
        "ar ttiriġ tutlayt inu tamaziġt",
        "ar ttiriġ tamazirt inu",
    ]
    summary = build_arpa_lm(sentences, arpa, order=3, min_unigram_count=1)
    assert summary["1"] >= 10 and summary["2"] >= 10 and summary["3"] >= 8
    content = arpa.read_text(encoding="utf-8")
    assert "\\data\\" in content and "\\3-grams:" in content and "\\end\\" in content

    kenlm = pytest.importorskip("kenlm")
    model = kenlm.Model(str(arpa))
    assert model.order == 3
    assert model.score("azul fllak a gma") > model.score("gma fllak azul")


def test_mms_decoder_labels_has_no_multichar_entries():
    class FakeTok:
        pad_token_id = 0
        word_delimiter_token = "|"

        def get_vocab(self):
            return {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4, "a": 5, "b": 6}

    class FakeProc:
        tokenizer = FakeTok()

    labels = mms_decoder_labels(FakeProc())
    assert labels[0] == ""
    assert labels[4] == " "
    assert all(len(lbl) <= 1 for lbl in labels)
