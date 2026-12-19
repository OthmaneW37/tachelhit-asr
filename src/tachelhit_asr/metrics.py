"""WER / CER / chrF / BLEU on normalised text, with bootstrap confidence intervals."""

import jiwer
import numpy as np
import sacrebleu

from .text import NORMALIZERS, has_repetition_loop


def _error_counts(preds: list[str], refs: list[str], unit: str) -> np.ndarray:
    """Per-utterance (errors, reference length) in words or characters."""
    process = jiwer.process_words if unit == "word" else jiwer.process_characters
    rows = []
    for pred, ref in zip(preds, refs):
        out = process(ref, pred)
        errors = out.substitutions + out.deletions + out.insertions
        rows.append((errors, out.hits + out.substitutions + out.deletions))
    return np.array(rows, dtype=np.float64).reshape(-1, 2)


def _bootstrap_ci(counts: np.ndarray, n_resamples: int, seed: int = 0) -> list[float]:
    """95% interval of a corpus-level error rate, resampling utterances with replacement."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(counts), size=(n_resamples, len(counts)))
    sums = counts[idx].sum(axis=1)
    rates = 100 * sums[:, 0] / np.maximum(sums[:, 1], 1)
    return [float(x) for x in np.percentile(rates, [2.5, 97.5])]


def score(
    predictions: list[str], references: list[str], normalizer: str = "arabic", bootstrap: int = 0
) -> dict:
    """Corpus-level metrics. `bootstrap` > 0 adds 95% confidence intervals for WER and CER."""
    norm = NORMALIZERS[normalizer]
    # jiwer rejects empty references; keep pairs with a non-empty reference only.
    pairs = [(norm(p), norm(r)) for p, r in zip(predictions, references)]
    pairs = [(p, r) for p, r in pairs if r]
    if not pairs:
        return {"wer": float("nan"), "cer": float("nan"), "chrf": 0.0, "bleu": 0.0, "n": 0}
    preds, refs = [p for p, _ in pairs], [r for _, r in pairs]
    words, chars = _error_counts(preds, refs, "word"), _error_counts(preds, refs, "char")
    result = {
        "wer": 100 * words[:, 0].sum() / words[:, 1].sum(),
        "cer": 100 * chars[:, 0].sum() / chars[:, 1].sum(),
        # chrF and BLEU suit the speech-translation setting, where many wordings are valid.
        "chrf": sacrebleu.corpus_chrf(preds, [refs]).score,
        "bleu": sacrebleu.corpus_bleu(preds, [refs], tokenize="none").score,
        # Share of outputs stuck in a repetition loop; these dominate WER when it exceeds 100%.
        "loop_rate": 100 * float(np.mean([has_repetition_loop(p) for p in preds])),
        "n": len(refs),
    }
    if bootstrap:
        result["wer_ci95"] = _bootstrap_ci(words, bootstrap)
        result["cer_ci95"] = _bootstrap_ci(chars, bootstrap)
    return result
