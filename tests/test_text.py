from tachelhit_asr.metrics import score
from tachelhit_asr.text import (
    clean_arabic_target,
    has_repetition_loop,
    normalize_arabic,
    normalize_latin_transcript,
    normalize_tifinagh,
)
from tachelhit_asr.tifinagh import latin_to_tifinagh, tifinagh_to_latin


def test_tifinagh_basic_word():
    assert latin_to_tifinagh("azul") == "ⴰⵣⵓⵍ"


def test_tifinagh_emphatics_and_labialised():
    assert latin_to_tifinagh("aḍaṛ") == "ⴰⴹⴰⵕ"
    assert latin_to_tifinagh("agʷmar") == "ⴰⴳⵯⵎⴰⵔ"


def test_tifinagh_ascii_fallbacks():
    # "gh" -> ɣ, "3" -> ɛ
    assert latin_to_tifinagh("tighrmt") == latin_to_tifinagh("tiɣrmt")
    assert latin_to_tifinagh("3li") == "ⵄⵍⵉ"


def test_tifinagh_chat_digits_only_inside_words():
    assert latin_to_tifinagh("7mad i9qur") == latin_to_tifinagh("ḥmad iqqur")
    assert latin_to_tifinagh("3 irgazn") == "3 ⵉⵔⴳⴰⵣⵏ"  # a standalone digit stays a number


def test_tifinagh_combining_dot_is_composed():
    assert latin_to_tifinagh("aḍar") == "ⴰⴹⴰⵔ"


def test_tifinagh_to_latin_round_trip():
    for word in ["azul", "aḍaṛ", "agʷmar", "tiɣrmt", "ɛli", "mad ak ism ?"]:
        assert tifinagh_to_latin(latin_to_tifinagh(word)) == word
    assert tifinagh_to_latin("ⴷⴰⵔⵉ ⵢⴰⵏ ⵓⵎⵓⴽⵔⵉⵙ") == "dari yan umukris"


def test_normalize_arabic_removes_diacritics_and_variants():
    assert normalize_arabic("أَهْلاً، يا رقية؟") == "اهلا يا رقيه"


def test_clean_arabic_target_keeps_spelling_and_punctuation():
    assert clean_arabic_target("عَبُّوشُ (عَائِشَةُ)،\n تَفَضَّلِي") == "عبوش (عائشة)، تفضلي"


def test_normalize_latin_keeps_special_letters():
    assert normalize_latin_transcript("Ad-iɣ, ḍaṛ!") == "ad iɣ ḍaṛ"
    assert normalize_latin_transcript("ur\u2010ssinġ") == "ur ssinɣ"


def test_normalize_tifinagh_strips_punctuation():
    assert normalize_tifinagh("ⵎⴰⴷ ⴰⴽ ⵉⵙⵎ ?") == "ⵎⴰⴷ ⴰⴽ ⵉⵙⵎ"
    assert normalize_tifinagh("ⴰⴳⵯⵎⴰⵔ.") == "ⴰⴳⵯⵎⴰⵔ"  # the labialisation mark is kept


def test_repetition_loop_detection():
    assert has_repetition_loop("ونحن " + "نحن " * 10)
    assert has_repetition_loop("من الأمر من الأمر من الأمر من الأمر")
    assert not has_repetition_loop("لا لا لا يا رقية")
    assert not has_repetition_loop("نادي على القاضي عبو والداغور")


def test_score_perfect_match():
    m = score(["اهلا بك"], ["أهلاً بك"])
    assert m["wer"] == 0 and m["cer"] == 0 and m["n"] == 1
    assert m["chrf"] == 100 and m["loop_rate"] == 0


def test_score_counts_errors_over_the_corpus():
    m = score(["a b c d", "x"], ["a b c e", "x"], "latin", bootstrap=200)
    assert m["wer"] == 20  # 1 error over 5 reference words
    assert m["wer_ci95"][0] <= m["wer"] <= m["wer_ci95"][1]
    assert score(["a b"], ["a b"], "latin", bootstrap=50)["wer_ci95"] == [0, 0]


def test_score_skips_empty_references_and_flags_loops():
    m = score(["نحن نحن نحن نحن نحن", "مرحبا"], ["اهلا", "  "])
    assert m["n"] == 1 and m["loop_rate"] == 100 and m["wer"] > 100
    assert score(["x"], [""])["n"] == 0


def test_latin_scoring_follows_the_transcription_guide_tags():
    assert normalize_latin_transcript("iwi [fr:telefon] ns [noise]") == "iwi telefun ns"
    assert normalize_latin_transcript("[ar: lḥamdulillah ] [?] *tagant") == "lḥamdulillah tagant"
    assert normalize_latin_transcript("[music]") == ""


def test_latin_scoring_unifies_spelling_conventions():
    # Meta MMS writes ġ š ε ḫ where IRCAM uses ɣ c ɛ x: not recognition errors.
    assert normalize_latin_transcript("iġ šuf ε ḫ") == "iɣ cuf ɛ x"


def test_tifinagh_drops_annotation_tags():
    assert latin_to_tifinagh("*azul [noise] [fr:telefon]") == "ⴰⵣⵓⵍ ⵜⴻⵍⴻⴼⵓⵏ"
