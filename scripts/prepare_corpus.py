"""Stream and clean public Chinese corpora (Wikipedia + conversational Q&A) for ZianAndroid B2 training.

Outputs:
  tools/zdict_trainer/.cache/corpus_train.txt  (95% sentences)
  tools/zdict_trainer/.cache/corpus_val.txt    (5% held-out validation sentences for Early Stopping)
"""

from __future__ import annotations

import json
import random
import re
import urllib.request
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache"

WIKI_URL = "https://huggingface.co/datasets/pleisto/wikipedia-cn-20230720-filtered/resolve/main/wikipedia-cn-20230720-filtered.json"
BELLE_URL = "https://huggingface.co/datasets/BelleGroup/train_0.5M_CN/resolve/main/Belle_open_source_0.5M.json"

SENT_SPLIT_RE = re.compile(r"[。！？；\n\r\t]+")
NON_HAN_RE = re.compile(r"[^\u4e00-\u9fff]+")


def extract_clean_sentences(text: str, out: list[str]) -> None:
    for part in SENT_SPLIT_RE.split(text):
        # Keep pure Chinese runs (split on punctuation/digits/Latin so word boundaries stay clean)
        for run in NON_HAN_RE.split(part):
            if 4 <= len(run) <= 80:
                out.append(run)


def stream_belle_jsonl(url: str, max_sentences: int = 350000) -> list[str]:
    print(f"[stream] Belle conversational CN (target {max_sentences} sentences)...")
    req = urllib.request.Request(url, headers={"User-Agent": "ZianAndroid-Trainer/1.0"})
    sentences: list[str] = []
    with urllib.request.urlopen(req, timeout=60) as resp:
        for raw_line in resp:
            if len(sentences) >= max_sentences:
                break
            try:
                obj = json.loads(raw_line.decode("utf-8", errors="ignore"))
            except json.JSONDecodeError:
                continue
            for key in ("instruction", "input", "output"):
                val = obj.get(key)
                if isinstance(val, str) and val:
                    extract_clean_sentences(val, sentences)
    print(f"  collected {len(sentences)} conversational sentences")
    return sentences


def stream_wiki_json(url: str, max_sentences: int = 250000) -> list[str]:
    """Stream JSON array items incrementally without downloading the whole file."""
    print(f"[stream] Wikipedia CN filtered (target {max_sentences} sentences)...")
    req = urllib.request.Request(url, headers={"User-Agent": "ZianAndroid-Trainer/1.0"})
    sentences: list[str] = []
    completion_re = re.compile(r'"completion"\s*:\s*"((?:\\.|[^"\\])*)"')
    buf = ""
    with urllib.request.urlopen(req, timeout=60) as resp:
        while len(sentences) < max_sentences:
            chunk = resp.read(262144)
            if not chunk:
                break
            buf += chunk.decode("utf-8", errors="ignore")
            last_end = 0
            for m in completion_re.finditer(buf):
                last_end = m.end()
                try:
                    text = json.loads('"' + m.group(1) + '"')
                except json.JSONDecodeError:
                    continue
                extract_clean_sentences(text, sentences)
                if len(sentences) >= max_sentences:
                    break
            if last_end > 0:
                buf = buf[last_end:]
            elif len(buf) > 2_000_000:
                buf = buf[-100_000:]
    print(f"  collected {len(sentences)} encyclopedia sentences")
    return sentences


def main() -> int:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    train_path = CACHE_DIR / "corpus_train.txt"
    val_path = CACHE_DIR / "corpus_val.txt"
    if train_path.exists() and val_path.exists() and train_path.stat().st_size > 1_000_000:
        print(f"[cached] {train_path} ({train_path.stat().st_size} bytes)")
        return 0

    all_sents: list[str] = []
    try:
        all_sents.extend(stream_belle_jsonl(BELLE_URL, max_sentences=350000))
    except Exception as exc:
        print(f"[warn] Belle stream failed: {exc}")
    try:
        all_sents.extend(stream_wiki_json(WIKI_URL, max_sentences=250000))
    except Exception as exc:
        print(f"[warn] Wiki stream failed: {exc}")

    if len(all_sents) < 50000:
        raise RuntimeError(f"Insufficient corpus sentences collected: {len(all_sents)}")

    rng = random.Random(42)
    rng.shuffle(all_sents)
    val_size = max(5000, len(all_sents) // 20)
    val_sents = all_sents[:val_size]
    train_sents = all_sents[val_size:]

    train_path.write_text("\n".join(train_sents) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(val_sents) + "\n", encoding="utf-8")
    print(f"[done] train={len(train_sents)} sentences ({train_path.stat().st_size / 1e6:.2f} MB), "
          f"val={len(val_sents)} sentences ({val_path.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
