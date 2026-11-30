"""CLI tool to build and inspect ZianAndroid .zdict v1 packs.

Supports:
  - Standard TSV / Rime dict.yaml word tables (word<TAB>pinyin<TAB>freq)
  - AOSP libpinyinime UTF-16 rawdict files (word freq gb_flag pinyin...)
  - Bigram / association TSV files (prev_word<TAB>next_word<TAB>weight)
  - English word lists (word or word<TAB>freq)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from zdict_writer import build_zdict, inspect_zdict


def load_tsv_or_rime_lexicon(path: Path) -> list[tuple[str, list[str], float]]:
    entries: list[tuple[str, list[str], float]] = []
    in_yaml_header = False
    with path.open("r", encoding="utf-8", errors="ignore") as fp:
        for line_no, raw in enumerate(fp, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line == "---":
                in_yaml_header = True
                continue
            if line == "...":
                in_yaml_header = False
                continue
            if in_yaml_header:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            word = parts[0].strip()
            pinyin = parts[1].strip().split()
            freq = 100.0
            if len(parts) >= 3 and parts[2].strip():
                try:
                    freq = float(parts[2].strip().rstrip("%"))
                except ValueError:
                    freq = 100.0
            if word and pinyin:
                entries.append((word, pinyin, freq))
    return entries


def load_aosp_rawdict(path: Path) -> list[tuple[str, list[str], float]]:
    """Parse AOSP rawdict_utf16_65105_freq.txt (UTF-16LE with BOM)."""
    entries: list[tuple[str, list[str], float]] = []
    text = path.read_text(encoding="utf-16")
    for raw in text.splitlines():
        parts = raw.strip().split()
        if len(parts) < 4:
            continue
        word = parts[0]
        try:
            freq = float(parts[1])
        except ValueError:
            continue
        pinyin = parts[3:]
        entries.append((word, pinyin, freq))
    return entries


def load_pairs_tsv(path: Path) -> list[tuple[str, str, float]]:
    pairs: list[tuple[str, str, float]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as fp:
        for raw in fp:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                parts = line.split()
            if len(parts) < 2:
                continue
            w1, w2 = parts[0].strip(), parts[1].strip()
            weight = 10.0
            if len(parts) >= 3:
                try:
                    weight = float(parts[2])
                except ValueError:
                    weight = 10.0
            if w1 and w2:
                pairs.append((w1, w2, weight))
    return pairs


def load_english_list(path: Path) -> list[tuple[str, float]]:
    words: list[tuple[str, float]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as fp:
        lines = [ln.strip() for ln in fp if ln.strip() and not ln.lstrip().startswith("#")]
    total = max(len(lines), 1)
    for rank, line in enumerate(lines):
        parts = line.split("\t") if "\t" in line else line.split()
        word = parts[0]
        if len(parts) >= 2:
            try:
                freq = float(parts[1])
            except ValueError:
                freq = float(total - rank)
        else:
            # Rank-based Zipf decay when no explicit frequency is given
            freq = 100000.0 / (rank + 10.0)
        words.append((word, freq))
    return words


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or inspect ZianAndroid .zdict v1 packs.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build a .zdict file from text sources")
    p_build.add_argument("-o", "--output", required=True, type=Path, help="Output .zdict file path")
    p_build.add_argument("--lexicon", action="append", default=[], type=Path, help="TSV / Rime dict.yaml file(s)")
    p_build.add_argument("--aosp-rawdict", action="append", default=[], type=Path, help="AOSP UTF-16 rawdict file(s)")
    p_build.add_argument("--bigram", action="append", default=[], type=Path, help="Bigram TSV file(s)")
    p_build.add_argument("--assoc", action="append", default=[], type=Path, help="Association TSV file(s)")
    p_build.add_argument("--english", action="append", default=[], type=Path, help="English word list file(s)")
    p_build.add_argument("--name", default="Zian Base Pinyin")
    p_build.add_argument("--pack-id", default="zian-base-v1")
    p_build.add_argument("--version", default="1.0.0")
    p_build.add_argument("--license", default="Apache-2.0 / MIT / BSD / CC0")

    p_inspect = sub.add_parser("inspect", help="Validate and inspect an existing .zdict file")
    p_inspect.add_argument("path", type=Path, help="Path to .zdict file")

    args = parser.parse_args(argv)
    if args.cmd == "inspect":
        info = inspect_zdict(args.path)
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0

    lexicon: list[tuple[str, list[str], float]] = []
    for p in args.lexicon:
        lexicon.extend(load_tsv_or_rime_lexicon(p))
    for p in args.aosp_rawdict:
        lexicon.extend(load_aosp_rawdict(p))

    bigrams: list[tuple[str, str, float]] = []
    for p in args.bigram:
        bigrams.extend(load_pairs_tsv(p))

    assocs: list[tuple[str, str, float]] | None = None
    if args.assoc:
        assocs = []
        for p in args.assoc:
            assocs.extend(load_pairs_tsv(p))

    english: list[tuple[str, float]] = []
    for p in args.english:
        english.extend(load_english_list(p))

    summary = build_zdict(
        output_path=args.output,
        lexicon=lexicon,
        bigrams=bigrams,
        assocs=assocs,
        english=english,
        metadata={
            "name": args.name,
            "pack_id": args.pack_id,
            "version": args.version,
            "license": args.license,
        },
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
