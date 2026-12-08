"""Standalone builder for zian_frost.zdict (GPL-3.0) based on gaboolic/rime-frost.

Usage:
  1. Export Frost vocabulary for model training:
       python scripts/build_frost_pack.py --export-vocab-only
  2. Prepare public Chinese corpus and train models (requires PyTorch):
       python scripts/prepare_corpus.py
       python scripts/train_models.py --profile frost --vocab-file .cache/frost_vocab.txt --max-vocab 45000
  3. Compile final dist/zian_frost.zdict:
       python scripts/build_frost_pack.py
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import unicodedata
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

from build_zdict import load_english_list, load_pairs_tsv, load_tsv_or_rime_lexicon
from syllables import normalize_syllable
from zdict_writer import SEC_NN_FORWARD, SEC_TOPIC_EMB, build_zdict, inspect_zdict

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO_ROOT / ".cache"
FROST_CACHE = CACHE_DIR / "rime_frost"
DATA_DIR = REPO_ROOT / "data"
DIST_DIR = REPO_ROOT / "dist"

AI_HEADER_STRUCT = struct.Struct("<6IfI")

TONE_MAP = str.maketrans(
    "āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜńňǹḿ",
    "aaaaeeeeiiiioooouuuuvvvvnnnm",
)

PINYIN_SOURCES = [
    ("https://raw.githubusercontent.com/mozillazg/pinyin-data/master/pinyin.txt", "pinyin.txt"),
    ("https://raw.githubusercontent.com/mozillazg/phrase-pinyin-data/master/large_pinyin.txt", "large_pinyin.txt"),
]

FROST_BASE_URL = "https://raw.githubusercontent.com/gaboolic/rime-frost/master"
FROST_FILES = [
    ("LICENSE", "LICENSE"),
    ("cn_dicts/8105.dict.yaml", "8105.dict.yaml"),
    ("cn_dicts/base.dict.yaml", "base.dict.yaml"),
    ("cn_dicts/ext.dict.yaml", "ext.dict.yaml"),
    ("cn_dicts/tencent.dict.yaml", "tencent.dict.yaml"),
    ("cn_dicts/others.dict.yaml", "others.dict.yaml"),
]


def strip_tone(raw: str) -> str:
    s = unicodedata.normalize("NFC", raw.strip().lower()).translate(TONE_MAP)
    return s.replace("ü", "v")


def is_all_han(text: str) -> bool:
    if not text:
        return False
    return all(0x4E00 <= ord(ch) <= 0x9FFF or 0x3400 <= ord(ch) <= 0x4DBF for ch in text)


def download_if_missing(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 100:
        print(f"  [cached] {dst.name} ({dst.stat().st_size // 1024} KB)")
        return
    print(f"  [downloading] {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "zian_ime_dicts/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        dst.write_bytes(resp.read())
    print(f"  [saved] {dst.name} ({dst.stat().st_size // 1024} KB)")


def fetch_sources() -> None:
    for url, name in PINYIN_SOURCES:
        download_if_missing(url, CACHE_DIR / name)
    for remote_rel, local_name in FROST_FILES:
        download_if_missing(f"{FROST_BASE_URL}/{remote_rel}", FROST_CACHE / local_name)


def load_char_pinyin(path: Path) -> dict[str, list[str]]:
    table: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8", errors="ignore") as fp:
        for line in fp:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            code_part = line.split("#", 1)[0]
            if ":" not in code_part:
                continue
            hex_code, pys = code_part.split(":", 1)
            hex_code = hex_code.strip()
            if not hex_code.startswith("U+"):
                continue
            ch = chr(int(hex_code[2:], 16))
            vals: list[str] = []
            for tok in pys.split(","):
                ns = normalize_syllable(strip_tone(tok))
                if ns and ns not in vals:
                    vals.append(ns)
            if vals:
                table[ch] = vals
    return table


def load_phrase_pinyin(path: Path) -> dict[str, list[str]]:
    table: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8", errors="ignore") as fp:
        for line in fp:
            line = line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            word, py_str = line.split(":", 1)
            word = word.strip()
            if not is_all_han(word) or len(word) > 8:
                continue
            syls: list[str] = []
            ok = True
            for tok in py_str.strip().split():
                ns = normalize_syllable(strip_tone(tok))
                if ns is None:
                    ok = False
                    break
                syls.append(ns)
            if ok and len(syls) == len(word):
                table[word] = syls
    return table


def annotate_word(word: str, phrase_py: dict[str, list[str]], char_py: dict[str, list[str]]) -> list[str] | None:
    if word in phrase_py:
        return phrase_py[word]
    syls: list[str] = []
    for ch in word:
        cands = char_py.get(ch)
        if not cands:
            return None
        syls.append(cands[0])
    return syls


def derive_bigrams_from_lexicon(
    word_freqs: dict[str, float],
    max_edges: int = 280000,
    max_per_prev: int = 16,
) -> list[tuple[str, str, float]]:
    valid_sub = {w: f for w, f in word_freqs.items() if 1 <= len(w) <= 4 and f >= 30.0}
    pair_weights: dict[tuple[str, str], float] = defaultdict(float)
    for word, freq in word_freqs.items():
        n = len(word)
        if n < 3 or n > 8 or freq < 15.0:
            continue
        best_split: tuple[str, str] | None = None
        best_score = -1.0
        for cut in range(1, n):
            left, right = word[:cut], word[cut:]
            fl, fr = valid_sub.get(left), valid_sub.get(right)
            if fl is None or fr is None:
                continue
            balance = 2.0 if (len(left) >= 2 and len(right) >= 2) else 1.0
            score = balance * (math.log10(fl + 1.0) + math.log10(fr + 1.0))
            if score > best_score:
                best_score = score
                best_split = (left, right)
        if best_split is not None:
            pair_weights[best_split] += freq

    by_prev: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for (u, v), w in pair_weights.items():
        by_prev[u].append((v, w))
    candidates: list[tuple[str, str, float]] = []
    for u, items in by_prev.items():
        items.sort(key=lambda kv: -kv[1])
        for v, w in items[:max_per_prev]:
            candidates.append((u, v, w))
    candidates.sort(key=lambda t: -t[2])
    return candidates[:max_edges]


def _parse_finite_float(text: str) -> float | None:
    """Parse finite numeric weight; reject 'nan'/'inf' so pinyin 'nan' is never treated as a weight."""
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def parse_rime_dict_yaml(
    path: Path,
    phrase_py: dict[str, list[str]],
    char_py: dict[str, list[str]],
    weight_scale: float = 1.0,
) -> list[tuple[str, list[str], float]]:
    rows: list[tuple[str, list[str], float]] = []
    in_body = False
    with path.open("r", encoding="utf-8", errors="ignore") as fp:
        for raw in fp:
            line = raw.strip()
            if not in_body:
                if line == "...":
                    in_body = True
                continue
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            word = parts[0].strip()
            if not is_all_han(word) or len(word) > 8:
                continue
            syls: list[str] | None = None
            freq = 100.0
            if len(parts) >= 2:
                col1 = parts[1].strip()
                parsed_weight = _parse_finite_float(col1)
                if parsed_weight is not None:
                    freq = parsed_weight
                    syls = annotate_word(word, phrase_py, char_py)
                else:
                    cand = [normalize_syllable(t) for t in col1.split()]
                    if all(c is not None for c in cand) and len(cand) == len(word):
                        syls = [c for c in cand if c is not None]
                    if len(parts) >= 3:
                        parsed_freq = _parse_finite_float(parts[2].strip())
                        freq = parsed_freq if parsed_freq is not None else 100.0
            else:
                syls = annotate_word(word, phrase_py, char_py)
            if syls is None or len(syls) != len(word):
                continue
            rows.append((word, syls, max(freq, 1.0) * weight_scale))
    return rows


def collect_frost_lexicon(max_words: int = 520000):
    char_py = load_char_pinyin(CACHE_DIR / "pinyin.txt")
    phrase_py = load_phrase_pinyin(CACHE_DIR / "large_pinyin.txt")
    entry_freqs: dict[tuple[str, tuple[str, ...]], float] = defaultdict(float)
    word_freqs: dict[str, float] = defaultdict(float)

    for fname, scale in [
        ("8105.dict.yaml", 2.0),
        ("base.dict.yaml", 1.5),
        ("ext.dict.yaml", 1.0),
        ("tencent.dict.yaml", 0.8),
        ("others.dict.yaml", 0.8),
    ]:
        p = FROST_CACHE / fname
        if not p.exists():
            continue
        parsed = parse_rime_dict_yaml(p, phrase_py, char_py, weight_scale=scale)
        print(f"  parsed {fname}: {len(parsed)} entries")
        for w, syls, f in parsed:
            key = (w, tuple(syls))
            if f > entry_freqs[key]:
                entry_freqs[key] = f
            if f > word_freqs[w]:
                word_freqs[w] = f

    for w, syls, f in load_tsv_or_rime_lexicon(DATA_DIR / "modern_words.tsv"):
        if is_all_han(w) and len(w) <= 8:
            key = (w, tuple(syls))
            entry_freqs[key] = max(entry_freqs[key], f * 2.0)
            word_freqs[w] = max(word_freqs[w], f * 2.0)

    single_entries = [(w, list(syls), f) for (w, syls), f in entry_freqs.items() if len(w) == 1]
    multi_entries = [(w, list(syls), f) for (w, syls), f in entry_freqs.items() if len(w) >= 2]
    multi_entries.sort(key=lambda t: -t[2])
    lexicon_rows = single_entries + multi_entries[:max_words]
    selected_word_freqs: dict[str, float] = {}
    for w, _, f in lexicon_rows:
        if f > selected_word_freqs.get(w, 0.0):
            selected_word_freqs[w] = f
    print(f"Total Frost lexicon: {len(single_entries)} single chars + {len(multi_entries[:max_words])} phrases = {len(lexicon_rows)}")
    return lexicon_rows, selected_word_freqs


def main() -> int:
    parser = argparse.ArgumentParser(description="Build standalone GPL-3.0 zian_frost.zdict")
    parser.add_argument("--export-vocab-only", action="store_true")
    parser.add_argument("--max-words", type=int, default=520000)
    args = parser.parse_args()

    print("[1/3] Fetching rime-frost (GPL-3.0) & pinyin tables (MIT)...")
    fetch_sources()

    print("[2/3] Parsing Frost dictionaries...")
    lexicon_rows, selected_word_freqs = collect_frost_lexicon(max_words=args.max_words)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    vocab_out = CACHE_DIR / "frost_vocab.txt"
    with vocab_out.open("w", encoding="utf-8") as fp:
        for w in selected_word_freqs:
            if 1 <= len(w) <= 6:
                fp.write(f"{w}\n")
    print(f"  exported {vocab_out}")
    if args.export_vocab_only:
        return 0

    print("[3/3] Building dist/zian_frost.zdict...")
    derived_bigrams = derive_bigrams_from_lexicon(selected_word_freqs, max_edges=280000)
    corpus_bi_path = CACHE_DIR / "frost_corpus_bigrams.tsv"
    corpus_bigrams = load_pairs_tsv(corpus_bi_path) if corpus_bi_path.exists() else []
    core_bigrams = load_pairs_tsv(DATA_DIR / "core_bigrams.tsv")
    all_bigrams = (
        [(u, v, w * 5000.0) for u, v, w in core_bigrams]
        + [(u, v, w * 100.0) for u, v, w in corpus_bigrams]
        + derived_bigrams
    )
    english = load_english_list(DATA_DIR / "dict_en.txt")

    def build_ai_sections(word_to_id: dict[str, int]) -> dict[int, tuple[bytes, int]]:
        out_secs: dict[int, tuple[bytes, int]] = {}
        fwd_path = CACHE_DIR / "frost_nn_forward.npz"
        if fwd_path.exists():
            data = np.load(fwd_path, allow_pickle=True)
            words, u_q, v_q, b_q = data["words"], data["u_q"], data["v_q"], data["b_q"]
            scale = float(data["scale"])
            mapped = sorted((word_to_id[str(w)], idx) for idx, w in enumerate(words) if str(w) in word_to_id)
            if mapped:
                wids = np.array([m[0] for m in mapped], dtype="<u4")
                idxs = np.array([m[1] for m in mapped], dtype=np.int64)
                dim = int(u_q.shape[1])
                hdr = AI_HEADER_STRUCT.pack(2, 1, dim, 0, dim, len(mapped), scale, 0)
                payload = hdr + b"\x00" * (64 - len(hdr)) + wids.tobytes() + u_q[idxs].tobytes() + v_q[idxs].tobytes() + b_q[idxs].astype("<i2").tobytes()
                out_secs[SEC_NN_FORWARD] = (payload, len(mapped))

        topic_path = CACHE_DIR / "frost_topic_emb.npz"
        if topic_path.exists():
            data = np.load(topic_path, allow_pickle=True)
            words, emb_q = data["words"], data["emb_q"]
            scale = float(data["scale"])
            mapped = sorted((word_to_id[str(w)], idx) for idx, w in enumerate(words) if str(w) in word_to_id)
            if mapped:
                wids = np.array([m[0] for m in mapped], dtype="<u4")
                idxs = np.array([m[1] for m in mapped], dtype=np.int64)
                dim = int(emb_q.shape[1])
                hdr = AI_HEADER_STRUCT.pack(1, 1, 0, 0, dim, len(mapped), scale, 0)
                payload = hdr + b"\x00" * (64 - len(hdr)) + wids.tobytes() + emb_q[idxs].tobytes()
                out_secs[SEC_TOPIC_EMB] = (payload, len(mapped))
        return out_secs

    DIST_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DIST_DIR / "zian_frost.zdict"
    summary = build_zdict(
        output_path=out_path,
        lexicon=lexicon_rows,
        bigrams=all_bigrams,
        english=english,
        metadata={
            "name": "白霜现代大词库",
            "pack_id": "zian-frost-v1",
            "version": "1.0.1",
            "description": "基于开源白霜词库（50万+现代词汇），支持智能整句排序与上下文联想",
            "license": "GPL-3.0 (gaboolic/rime-frost; standalone external pack)",
        },
        ai_section_builder=build_ai_sections,
    )
    info = inspect_zdict(out_path)
    assert info["valid"], "Generated zian_frost.zdict failed validation!"
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
