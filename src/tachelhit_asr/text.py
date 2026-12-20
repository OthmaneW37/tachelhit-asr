"""Text normalisation used before computing metrics."""

import re
import unicodedata

from .tifinagh import normalize_latin, strip_annotation_tags

_ARABIC_DIACRITICS = re.compile(r"[ً-ْٰـ]")  # harakat, dagger alef, tatweel
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_SPACES = re.compile(r"\s+")
# A phrase of 1-4 words said 4+ times in a row: the usual shape of a Whisper hallucination loop.
_LOOP = re.compile(r"(\S+(?: \S+){0,3})(?: \1){3,}")


def normalize_arabic(text: str) -> str:
    """Normalise Arabic text so metrics ignore spelling variants that carry no meaning."""
    text = unicodedata.normalize("NFKC", text)
    text = _ARABIC_DIACRITICS.sub("", text)
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    text = text.replace("؟", " ").replace("،", " ").replace("؛", " ")
    text = _PUNCT.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def clean_arabic_target(text: str) -> str:
    """Light cleaning of Arabic training targets: no diacritics or tatweel, single spaces.

    A few sources are fully vowelled, which doubles the label length and teaches the model to
    emit diacritics now and then; the metrics ignore them anyway.
    """
    return _SPACES.sub(" ", _ARABIC_DIACRITICS.sub("", text)).strip()


def normalize_latin_transcript(text: str) -> str:
    """Normalise Latin Tachelhit transcripts to IRCAM letters, without annotation marks.

    "o" counts as "u": Tachelhit does not contrast them, and informal transcripts use both.
    """
    text = normalize_latin(strip_annotation_tags(text)).replace("o", "u")
    text = text.replace("-", " ").replace("\u2010", " ")
    text = _PUNCT.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def normalize_tifinagh(text: str) -> str:
    """Normalise Tifinagh transcripts (the script has no case)."""
    text = _PUNCT.sub(" ", unicodedata.normalize("NFC", text))
    return _SPACES.sub(" ", text).strip()


def has_repetition_loop(text: str) -> bool:
    """True when the text contains a short phrase repeated at least four times in a row."""
    return bool(_LOOP.search(_SPACES.sub(" ", text).strip()))


NORMALIZERS = {
    "arabic": normalize_arabic,
    "latin": normalize_latin_transcript,
    "tifinagh": normalize_tifinagh,
}
