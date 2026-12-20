"""Build a Tachelhit n-gram KenLM ARPA language model for CTC beam-search decoding.

Collects open Tachelhit text corpora (Tachelhit Wikipedia, MT560, Tatoeba, Pontoon `en-shi`,
English-Tashlhit Dictionary, Amazigh Proverbs, plus the *train* splits of our local ASR datasets),
converts Tifinagh to IRCAM Latin, normalises to the MMS `shi` character vocabulary, and writes
an interpolated Kneser-Ney ARPA model + unigram list.

Usage:
    python scripts/build_lm.py --out outputs/lm/tachelhit_3gram.arpa
"""

from __future__ import annotations

import argparse
import bz2
import csv
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download

from tachelhit_asr.data import load_source
from tachelhit_asr.lm import build_arpa_lm, clean_tachelhit_lm_text
from tachelhit_asr.tifinagh import tifinagh_to_latin

# MMS `shi` single-character vocabulary (without word delimiter `|`).
MMS_SHI_VOCAB = set("abdefghijklmnqrstuwyzâÿġšεḍḥḫṣṭẓ")

SHIWIKI_URL = "https://dumps.wikimedia.org/shiwiki/latest/shiwiki-latest-pages-articles.xml.bz2"

_TIFINAGH_RE = re.compile(r"[\u2D30-\u2D7F]")
_WIKI_LINK = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]")
_WIKI_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
_WIKI_TAG = re.compile(r"<ref[^>]*>.*?</ref>|<[^>]+>", re.DOTALL)
_WIKI_FILE = re.compile(
    r"\[\[(?:File|Image|Afaylu|Tawlaft|Category|Taggayt):[^\]]+\]\]", re.IGNORECASE
)
_SENT_SPLIT = re.compile(r"[.!?\n;]+")


def _to_latin(text: str) -> str:
    if _TIFINAGH_RE.search(text):
        text = tifinagh_to_latin(text)
    return text


def _strip_wiki(raw: str) -> list[str]:
    text = _WIKI_TAG.sub(" ", raw)
    text = _WIKI_FILE.sub(" ", text)
    # Remove nested templates up to 3 levels.
    for _ in range(3):
        text = _WIKI_TEMPLATE.sub(" ", text)
    text = _WIKI_LINK.sub(r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"''+", "", text)
    out = []
    for sent in _SENT_SPLIT.split(text):
        sent = sent.strip()
        if len(sent) < 6 or sent.startswith(("=", "*", "|", "!", "#")):
            continue
        out.append(_to_latin(sent))
    return out


def collect_shiwiki(cache_dir: Path) -> list[str]:
    dump = cache_dir / "shiwiki-latest-pages-articles.xml.bz2"
    if not dump.is_file():
        print("Downloading shiwiki dump...", flush=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(
            SHIWIKI_URL,
            headers={"User-Agent": "tachelhit-asr/0.1 (https://github.com/OthmaneW37/tachelhit-asr)"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp, open(dump, "wb") as out:
            out.write(resp.read())
    sentences: list[str] = []
    with bz2.open(dump, "rb") as f:
        for _, elem in ET.iterparse(f, events=("end",)):
            if elem.tag.endswith("}page"):
                ns = elem.findtext("{*}ns")
                text = elem.findtext("{*}revision/{*}text") or ""
                if ns == "0" and text and not text.lstrip().lower().startswith("#redirect"):
                    sentences.extend(_strip_wiki(text))
                elem.clear()
    print(f"  shiwiki: {len(sentences)} raw sentences", flush=True)
    return sentences


def collect_hf_corpora() -> dict[str, list[str]]:
    buckets: dict[str, list[str]] = {}

    # 1. MT560 English-Tachelhit (15,288 pure Tachelhit sentences)
    try:
        ds = load_dataset("michsethowusu/english-tachelhit_sentence-pairs_mt560", split="train")
        buckets["mt560"] = [_to_latin(s) for s in ds["shi"] if s]
        print(f"  mt560: {len(buckets['mt560'])} sentences", flush=True)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"  mt560 skipped: {e}", flush=True)

    # 2. Tatoeba Tashelhit Tifinagh/Latin
    try:
        p = hf_hub_download(
            "abdelhaqueidali/Tashelhit-Tifinagh-Latin-Parallel-Tatoeba-Dataset",
            "shi_tifinagh.tsv",
            repo_type="dataset",
        )
        lines = []
        with open(p, encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                lat = (row.get("shi_latn") or "").strip()
                tfng = (row.get("shi_tfng") or "").strip()
                if lat:
                    lines.append(lat)
                elif tfng:
                    lines.append(_to_latin(tfng))
        buckets["tatoeba"] = lines
        print(f"  tatoeba: {len(lines)} sentences", flush=True)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"  tatoeba skipped: {e}", flush=True)

    # 3. Pontoon en-shi
    try:
        p = hf_hub_download("Tamazight-NLP/Pontoon-Translations", "en-shi.tsv", repo_type="dataset")
        lines = []
        with open(p, encoding="utf-8") as f:
            for row in csv.reader(f, delimiter="\t"):
                if len(row) >= 2 and row[1].strip():
                    lines.append(_to_latin(row[1]))
        buckets["pontoon_shi"] = lines
        print(f"  pontoon_shi: {len(lines)} lines", flush=True)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"  pontoon_shi skipped: {e}", flush=True)

    # 4. English-Tashlhit Dictionary
    try:
        p = hf_hub_download(
            "Tamazight-NLP/English-Tashlhit-Dictionary",
            "data/entries.jsonl",
            repo_type="dataset",
        )
        lines = []
        with open(p, encoding="utf-8") as f:
            for raw in f:
                obj = json.loads(raw)
                for sense in obj.get("senses", []):
                    for tr in sense.get("translations", []):
                        for key in ("tashlhit", "example"):
                            val = (tr.get(key) or "").strip()
                            if val:
                                lines.append(_to_latin(val))
                        tfng_ex = (tr.get("example_tifinagh") or "").strip()
                        if tfng_ex:
                            lines.append(_to_latin(tfng_ex))
        buckets["dictionary"] = lines
        print(f"  dictionary: {len(lines)} entries/examples", flush=True)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"  dictionary skipped: {e}", flush=True)

    # 5. 1002 Amazigh Proverbs (Tachelhit entries)
    try:
        p = hf_hub_download("Tamazight-NLP/1002-Amazigh-Proverbs", "data.json", repo_type="dataset")
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        lines = []
        items = data if isinstance(data, list) else data.values()
        for item in items:
            if not isinstance(item, dict):
                continue
            for key in ("tachelhit", "shi", "tifinagh", "latin", "amazigh", "tamazight"):
                val = item.get(key)
                if isinstance(val, str) and val.strip():
                    lines.append(_to_latin(val))
        buckets["proverbs"] = lines
        print(f"  proverbs: {len(lines)} lines", flush=True)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"  proverbs skipped: {e}", flush=True)

    # 6. Train splits ONLY of local ASR transcription sources (no validation/test leakage!)
    for src_name in ("aitdihim_latin", "tosd"):
        try:
            ex = load_source(src_name, "train")
            # Upweight real spoken train transcripts slightly (3x) so conversational phrases score well.
            lines = [row["text"] for row in ex.rows if row["text"]]
            buckets[f"asr_train_{src_name}"] = lines * 3
            print(f"  asr_train_{src_name}: {len(lines)} sentences (x3)", flush=True)
        except (OSError, ValueError, RuntimeError) as e:
            print(f"  asr_train_{src_name} skipped: {e}", flush=True)

    return buckets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/lm/tachelhit_3gram.arpa")
    parser.add_argument("--order", type=int, default=3)
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--cache-dir", default="data/cache/lm")
    args = parser.parse_args()

    out_path = Path(args.out)
    cache_dir = Path(args.cache_dir)

    all_raw: list[str] = []
    source_counts: dict[str, int] = {}

    try:
        wiki = collect_shiwiki(cache_dir)
        all_raw.extend(wiki)
        source_counts["shiwiki"] = len(wiki)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"  shiwiki skipped: {e}", flush=True)

    for name, lines in collect_hf_corpora().items():
        all_raw.extend(lines)
        source_counts[name] = len(lines)

    # Clean into MMS `shi` character vocabulary and remove lines with < 2 words (except dict words).
    cleaned: list[str] = []
    for line in all_raw:
        c = clean_tachelhit_lm_text(line, MMS_SHI_VOCAB)
        words = c.split()
        if len(words) >= 2 and len(words) <= 80:
            cleaned.append(c)

    print(f"\nTotal cleaned sentences for LM: {len(cleaned)}", flush=True)
    summary = build_arpa_lm(cleaned, out_path, order=args.order, min_unigram_count=args.min_count)
    print(f"Wrote ARPA LM to {out_path}: {summary}", flush=True)

    # Save unigrams list (helps pyctcdecode trie construction).
    unigrams = sorted({w for line in cleaned for w in line.split()})
    unigrams_path = out_path.with_suffix(".unigrams.txt")
    unigrams_path.write_text("\n".join(unigrams) + "\n", encoding="utf-8")

    # Verify KenLM can load the generated ARPA file.
    import kenlm

    model = kenlm.Model(str(out_path))
    test_sent = clean_tachelhit_lm_text("ar ttiriɣ tutlayt inu tamaziɣt", MMS_SHI_VOCAB)
    print(f"KenLM load OK! order={model.order}, score('{test_sent}')={model.score(test_sent):.2f}")

    stats = {
        "out": str(out_path),
        "order": args.order,
        "min_count": args.min_count,
        "sources": source_counts,
        "cleaned_sentences": len(cleaned),
        "unique_words": len(unigrams),
        "ngrams": summary,
    }
    out_path.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
