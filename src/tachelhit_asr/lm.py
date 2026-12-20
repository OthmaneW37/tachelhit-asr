"""N-gram language model (ARPA / KenLM) and beam-search CTC decoding for Tachelhit.

CTC acoustic models predict one character per frame and often misplace word boundaries or drop
letters on low-resource languages. Shallow fusion with a Tachelhit n-gram language model via
`pyctcdecode` + `kenlm` fixes word boundaries and spelling without needing extra audio.

The ARPA file is built with interpolated Kneser-Ney smoothing in pure Python so it runs anywhere
without compiling KenLM's C++ `lmplz` binary, while `kenlm` + `pyctcdecode` load it directly.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .text import normalize_latin_transcript

# Same mapping as train_ctc.py so LM words match the MMS `shi` CTC character vocabulary.
_IRCAM_TO_MMS = str.maketrans({
    "ɣ": "ġ", "c": "š", "ɛ": "ε", "x": "ḫ", "ṛ": "r", "ʷ": "w", "o": "u", "p": "b", "v": "f",
})

# Combining diacritics sometimes found in linguistic / MT560 Tachelhit corpora (e.g. ġ, ẓ, ẖ).
_COMBINING_FIXES = (
    ("g\u0307", "ɣ"), ("g\u0323", "ɣ"),
    ("z\u0323", "ẓ"), ("s\u0323", "ṣ"), ("t\u0323", "ṭ"), ("d\u0323", "ḍ"), ("r\u0323", "ṛ"),
    ("h\u0323", "ḥ"), ("h\u0331", "ḥ"), ("h\u032c", "ḥ"),
    ("y\u02b7", "w"),
)
_SPACES = re.compile(r"\s+")


def clean_tachelhit_lm_text(text: str, vocab: set[str] | None = None) -> str:
    """Clean raw Tachelhit text (Wikipedia, Tatoeba, MT560, transcripts) for LM training."""
    # Moses-style detached hyphens ("a @-@ ur @-@ ...") and standalone combining diacritics.
    text = text.replace("@-@", " ").replace(" \u0307", "\u0307").replace(" \u0323", "\u0323")
    text = text.replace(" \u0331", "\u0331").replace(" \u032c", "\u032c")
    for src, dst in _COMBINING_FIXES:
        text = text.replace(src, dst)
    text = normalize_latin_transcript(text)
    if vocab is not None:
        text = text.translate(_IRCAM_TO_MMS)
        text = "".join(ch if ch in vocab or ch == " " else " " for ch in text)
    return _SPACES.sub(" ", text).strip()


def build_arpa_lm(
    sentences: Iterable[str],
    out_path: str | Path,
    order: int = 3,
    min_unigram_count: int = 1,
) -> dict[str, int]:
    """Train an interpolated Kneser-Ney n-gram language model and write a standard ARPA file.

    Returns counts per n-gram order (`{"1": ..., "2": ..., ...}`).
    """
    if order < 2 or order > 5:
        raise ValueError("order must be between 2 and 5")

    tokenized: list[list[str]] = []
    word_counts: Counter[str] = Counter()
    for line in sentences:
        words = line.strip().split()
        if not words:
            continue
        tokenized.append(words)
        word_counts.update(words)

    vocab = {w for w, c in word_counts.items() if c >= min_unigram_count}
    if not vocab:
        raise ValueError("no tokens left to build the language model")

    # Collect n-gram counts for orders 1..order using <s> and </s> boundary markers.
    counts: list[Counter[tuple[str, ...]]] = [Counter() for _ in range(order + 1)]
    for words in tokenized:
        mapped = [w if w in vocab else "<unk>" for w in words]
        seq = ["<s>"] + mapped + ["</s>"]
        for n in range(1, order + 1):
            for i in range(len(seq) - n + 1):
                counts[n][tuple(seq[i : i + n])] += 1

    # Discount D_n = n1 / (n1 + 2 * n2), clipped to a safe range for small corpora.
    discounts: dict[int, float] = {}
    for n in range(2, order + 1):
        n1 = sum(1 for c in counts[n].values() if c == 1)
        n2 = sum(1 for c in counts[n].values() if c == 2)
        d = n1 / (n1 + 2 * n2) if (n1 + 2 * n2) > 0 else 0.75
        discounts[n] = min(max(d, 0.25), 0.95)

    # Kneser-Ney continuation counts for unigrams: number of distinct left contexts per word.
    left_contexts: dict[str, int] = defaultdict(int)
    for w1, w2 in counts[2]:
        left_contexts[w2] += 1
    total_bigrams = max(len(counts[2]), 1)

    # Compute unigram probabilities (continuation-based, with tiny floor for <unk> and <s>).
    unigrams = sorted(counts[1].keys())
    probs: dict[tuple[str, ...], float] = {}
    backoffs: dict[tuple[str, ...], float] = {}

    unk_prob = 1e-6
    for (w,) in unigrams:
        if w == "<s>":
            probs[(w,)] = 1e-6  # KenLM expects <s> in 1-grams with a low/dummy probability
        elif w == "<unk>":
            probs[(w,)] = unk_prob
        else:
            cont = left_contexts.get(w, 0)
            # Fall back smoothly to MLE if a word only appears at sentence start.
            p = cont / total_bigrams if cont > 0 else counts[1][(w,)] / max(sum(counts[1].values()), 1)
            probs[(w,)] = max(p, 1e-7)
    if ("<unk>",) not in probs:
        probs[("<unk>",)] = unk_prob
        counts[1][("<unk>",)] = 1

    # Helper maps: history -> total count, history -> number of distinct continuations.
    hist_total: list[dict[tuple[str, ...], int]] = [defaultdict(int) for _ in range(order + 1)]
    hist_unique: list[dict[tuple[str, ...], int]] = [defaultdict(int) for _ in range(order + 1)]
    for n in range(2, order + 1):
        for ng, c in counts[n].items():
            h = ng[:-1]
            hist_total[n][h] += c
            hist_unique[n][h] += 1

    # Interpolated Kneser-Ney probabilities for orders 2..order and backoff weights for 1..order-1.
    for n in range(2, order + 1):
        d = discounts[n]
        for h, tot in hist_total[n].items():
            uniq = hist_unique[n][h]
            backoffs[h] = max((d * uniq) / tot, 1e-7)
        for ng, c in counts[n].items():
            h = ng[:-1]
            lower = ng[1:]
            lam = backoffs[h]
            p_lower = probs.get(lower, unk_prob)
            p = max(c - d, 0.0) / hist_total[n][h] + lam * p_lower
            probs[ng] = max(p, 1e-9)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, int] = {}
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n\\data\\\n")
        for n in range(1, order + 1):
            summary[str(n)] = len(counts[n])
            f.write(f"ngram {n}={len(counts[n])}\n")
        for n in range(1, order + 1):
            f.write(f"\n\\{n}-grams:\n")
            for ng in sorted(counts[n].keys()):
                logp = math.log10(probs[ng])
                text = " ".join(ng)
                if n < order and ng in backoffs:
                    logb = math.log10(backoffs[ng])
                    f.write(f"{logp:.6f}\t{text}\t{logb:.6f}\n")
                else:
                    f.write(f"{logp:.6f}\t{text}\n")
        f.write("\n\\end\\\n")
    return summary


def mms_decoder_labels(processor) -> list[str]:
    """Ordered CTC vocabulary labels matching Wav2Vec2/MMS logits for `pyctcdecode`."""
    vocab = processor.tokenizer.get_vocab()
    pad_id = processor.tokenizer.pad_token_id
    word_delim = getattr(processor.tokenizer, "word_delimiter_token", "|")
    size = max(vocab.values()) + 1
    id_to_token = {idx: tok for tok, idx in vocab.items()}
    # pyctcdecode treats multi-char tokens as BPE unless mapped to single-char placeholders.
    special_placeholders = {"<s>": "\u2047", "</s>": "\u2048", "<unk>": "\u2049"}
    labels: list[str] = []
    for idx in range(size):
        tok = id_to_token.get(idx, "")
        if idx == pad_id:
            labels.append("")  # CTC blank
        elif tok == word_delim:
            labels.append(" ")
        elif tok in special_placeholders:
            labels.append(special_placeholders[tok])
        else:
            labels.append(tok)
    return labels


def load_ctc_lm_decoder(
    processor,
    lm_path: str | Path,
    unigrams: list[str] | None = None,
    alpha: float = 0.5,
    beta: float = 1.0,
):
    """Build a `pyctcdecode` beam-search decoder backed by a KenLM ARPA/binary model."""
    from pyctcdecode import build_ctcdecoder

    labels = mms_decoder_labels(processor)
    return build_ctcdecoder(
        labels=labels,
        kenlm_model_path=str(lm_path),
        unigrams=unigrams,
        alpha=alpha,
        beta=beta,
    )


def decode_logits_with_lm(
    logits: np.ndarray,
    lengths: list[int],
    decoder,
    beam_width: int = 50,
) -> list[str]:
    """Beam-search decode a batch of unnormalised CTC logits (`[B, T, V]`) using KenLM."""
    out: list[str] = []
    for row, n in zip(logits, lengths):
        text = decoder.decode(row[:n], beam_width=beam_width)
        out.append(text)
    return out
