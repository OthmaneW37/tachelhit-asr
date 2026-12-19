"""Latin (IRCAM convention) <-> Neo-Tifinagh transliteration.

Transcriptions are written in the IRCAM Latin alphabet (easier to type and learn);
Tifinagh is derived from it deterministically, so a model only needs to learn one script.
The reverse direction lets Tifinagh-script corpora (e.g. TOSD) be used as Latin training data.
"""

import re
import unicodedata

# Ordered so that multi-character sequences (labialised consonants) match first.
_LATIN_TO_TIFINAGH: list[tuple[str, str]] = [
    ("gʷ", "ⴳⵯ"), ("kʷ", "ⴽⵯ"), ("ɣʷ", "ⵖⵯ"), ("xʷ", "ⵅⵯ"), ("qʷ", "ⵇⵯ"),
    ("a", "ⴰ"), ("b", "ⴱ"), ("g", "ⴳ"), ("d", "ⴷ"), ("ḍ", "ⴹ"), ("e", "ⴻ"),
    ("f", "ⴼ"), ("k", "ⴽ"), ("h", "ⵀ"), ("ḥ", "ⵃ"), ("ɛ", "ⵄ"), ("x", "ⵅ"),
    ("q", "ⵇ"), ("i", "ⵉ"), ("j", "ⵊ"), ("l", "ⵍ"), ("m", "ⵎ"), ("n", "ⵏ"),
    ("u", "ⵓ"), ("r", "ⵔ"), ("ṛ", "ⵕ"), ("ɣ", "ⵖ"), ("s", "ⵙ"), ("ṣ", "ⵚ"),
    ("c", "ⵛ"), ("t", "ⵜ"), ("ṭ", "ⵟ"), ("w", "ⵡ"), ("y", "ⵢ"), ("z", "ⵣ"),
    ("ẓ", "ⵥ"), ("ʷ", "ⵯ"),
    # Outside the 33 IRCAM letters, but found in loanwords.
    ("p", "ⵒ"), ("v", "ⵠ"),
]

_TIFINAGH_TO_LATIN = {tfng: latin for latin, tfng in _LATIN_TO_TIFINAGH if len(tfng) == 1}

# Spellings people type instead of the IRCAM letters: other scholarly conventions and chat ASCII.
_LETTER_VARIANTS = {
    "γ": "ɣ", "ġ": "ɣ", "ǧ": "j", "ε": "ɛ", "ʕ": "ɛ", "š": "c", "ž": "j", "ḫ": "x", "°": "ʷ",
    "gh": "ɣ", "kh": "x", "ch": "c",
}
# Chat-alphabet digits stand for letters only when they touch a letter ("3li" but not "3 irgazn").
_DIGIT_LETTERS = {"3": "ɛ", "7": "ḥ", "9": "q"}
_DIGIT_IN_WORD = re.compile(r"(?<=[^\W\d_])[379]|[379](?=[^\W\d_])")


def normalize_latin(text: str) -> str:
    """Lowercase and map common informal spellings to IRCAM letters."""
    text = unicodedata.normalize("NFC", text).lower()
    for src, dst in _LETTER_VARIANTS.items():
        text = text.replace(src, dst)
    return _DIGIT_IN_WORD.sub(lambda m: _DIGIT_LETTERS[m.group()], text)


def latin_to_tifinagh(text: str) -> str:
    """Transliterate IRCAM Latin text to Neo-Tifinagh. Unknown characters pass through."""
    text = normalize_latin(text)
    out: list[str] = []
    i = 0
    while i < len(text):
        for latin, tifinagh in _LATIN_TO_TIFINAGH:
            if text.startswith(latin, i):
                out.append(tifinagh)
                i += len(latin)
                break
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def tifinagh_to_latin(text: str) -> str:
    """Transliterate Neo-Tifinagh to IRCAM Latin. Unknown characters pass through."""
    return "".join(_TIFINAGH_TO_LATIN.get(ch, ch) for ch in unicodedata.normalize("NFC", text))
