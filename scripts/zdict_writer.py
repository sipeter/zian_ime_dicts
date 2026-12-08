"""Binary writer and validator for ZianAndroid .zdict v1 mmap dictionary packs."""

from __future__ import annotations

import hashlib
import json
import math
import struct
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from syllables import STANDARD_SYLLABLES, SYLLABLE_TO_ID, normalize_syllable, to_t9_digits

MAGIC = b"ZDICT01\x00"
FORMAT_VERSION = 1
SECTION_ALIGN = 64

SEC_METADATA = 0x0001
SEC_SYLLABLE = 0x0002
SEC_LEXICON = 0x0003
SEC_BIGRAM_ASSOC = 0x0004
SEC_ENGLISH = 0x0005
SEC_NN_FORWARD = 0x0101
SEC_NN_BACKWARD = 0x0102
SEC_NN_KEYCORR = 0x0103
SEC_TOPIC_EMB = 0x0104

FLAG_HAS_ENGLISH = 1 << 0
FLAG_HAS_NN_FORWARD = 1 << 1
FLAG_HAS_NN_BACKWARD = 1 << 2
FLAG_HAS_NN_KEYCORR = 1 << 3
FLAG_HAS_TOPIC_EMB = 1 << 4

HEADER_STRUCT = struct.Struct("<8sIIIIQ32s")       # 64 bytes
SECTION_STRUCT = struct.Struct("<IIQQII")         # 32 bytes
SYLLABLE_ENTRY_STRUCT = struct.Struct("<8s8s")    # 16 bytes
LEX_HEADER_STRUCT = struct.Struct("<8I")          # 32 bytes
TRIE_NODE_STRUCT = struct.Struct("<HHIHH2x")      # wait: let's match spec exact 16 bytes!


# Exact 16-byte TrieNode per spec:
# uint16_t syllable_id, uint16_t child_count, uint32_t first_child_idx,
# uint32_t first_entry_idx, uint16_t entry_count, uint16_t flags
TRIE_NODE_STRUCT = struct.Struct("<HHIIHH")       # 16 bytes
# Exact 12-byte LexEntry per spec:
# uint32_t text_offset, uint16_t text_len, uint16_t unigram_cost,
# uint8_t char_len, uint8_t flags, uint16_t reserved
LEX_ENTRY_STRUCT = struct.Struct("<IHHBBH")       # 12 bytes
BIGRAM_HEADER_STRUCT = struct.Struct("<8I")       # 32 bytes
EDGE_STRUCT = struct.Struct("<IHH")               # 8 bytes (BigramEdge & AssocEdge)
EN_HEADER_STRUCT = struct.Struct("<4I")           # 16 bytes
EN_ENTRY_STRUCT = struct.Struct("<IHH")           # 8 bytes

MAX_WORD_LEN = 8
MAX_COST = 65535


def _align_up(value: int, alignment: int = SECTION_ALIGN) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def _freq_to_cost(freq: float, total_freq: float) -> int:
    prob = max(freq, 0.5) / max(total_freq, 1.0)
    cost = int(round(-math.log10(prob) * 1000.0))
    return max(0, min(MAX_COST, cost))


@dataclass
class _BuildNode:
    syllable_id: int
    children: dict[int, "_BuildNode"] = field(default_factory=dict)
    entries: list[tuple[str, float, int]] = field(default_factory=list)  # (text, freq, flags)


def _pack_syllable_section() -> tuple[bytes, int]:
    buf = bytearray(struct.pack("<II", len(STANDARD_SYLLABLES), 0))
    for syl in STANDARD_SYLLABLES:
        t9 = to_t9_digits(syl)
        b_syl = syl.encode("ascii")
        b_t9 = t9.encode("ascii")
        if len(b_syl) >= 8 or len(b_t9) >= 8:
            raise ValueError(f"Syllable exceeds 7 ASCII bytes: {syl}")
        buf.extend(SYLLABLE_ENTRY_STRUCT.pack(b_syl, b_t9))
    return bytes(buf), len(STANDARD_SYLLABLES)


def _pack_lexicon_section(
    lexicon: Iterable[tuple[str, Sequence[str], float]],
    max_word_len: int = MAX_WORD_LEN,
) -> tuple[bytes, dict[str, int], int]:
    # Deduplicate (word, syllable_id_tuple) by summing frequencies
    merged: dict[tuple[str, tuple[int, ...]], float] = {}
    for word, raw_syls, freq in lexicon:
        word = word.strip()
        if not word or len(word) > max_word_len or not math.isfinite(freq) or freq <= 0:
            continue
        syl_ids: list[int] = []
        valid = True
        for s in raw_syls:
            ns = normalize_syllable(s)
            if ns is None:
                valid = False
                break
            syl_ids.append(SYLLABLE_TO_ID[ns])
        if not valid or len(syl_ids) != len(word):
            continue
        key = (word, tuple(syl_ids))
        merged[key] = merged.get(key, 0.0) + float(freq)

    if not merged:
        raise ValueError("Lexicon has no valid entries after filtering")

    total_freq = sum(merged.values())
    root = _BuildNode(syllable_id=0)
    for (word, syl_ids), freq in merged.items():
        node = root
        for sid in syl_ids:
            child = node.children.get(sid)
            if child is None:
                child = _BuildNode(syllable_id=sid)
                node.children[sid] = child
            node = child
        node.entries.append((word, freq, 1 if freq >= 100 else 0))

    # Breadth-first flattening so every node's children are contiguous and sorted by syllable_id
    flat_nodes: list[_BuildNode] = [root]
    node_child_start: list[int] = [0]
    node_child_count: list[int] = [0]

    idx = 0
    while idx < len(flat_nodes):
        cur = flat_nodes[idx]
        if cur.children:
            sorted_sids = sorted(cur.children.keys())
            node_child_start[idx] = len(flat_nodes)
            node_child_count[idx] = len(sorted_sids)
            for sid in sorted_sids:
                flat_nodes.append(cur.children[sid])
                node_child_start.append(0)
                node_child_count.append(0)
        idx += 1

    # Flatten LexEntry array and UTF-8 string pool
    string_pool = bytearray()
    string_offsets: dict[str, tuple[int, int]] = {}
    lex_entries_buf = bytearray()
    trie_nodes_buf = bytearray()

    # Best (highest freq) word_id per text for Bigram/Assoc mapping
    word_best: dict[str, tuple[float, int]] = {}
    entry_count = 0

    for i, node in enumerate(flat_nodes):
        first_entry_idx = entry_count
        if node.entries:
            # Sort homophones by descending frequency, then lexicographically for determinism
            node.entries.sort(key=lambda item: (-item[1], item[0]))
            for word, freq, flags in node.entries:
                off_len = string_offsets.get(word)
                if off_len is None:
                    encoded = word.encode("utf-8")
                    off_len = (len(string_pool), len(encoded))
                    string_pool.extend(encoded)
                    string_offsets[word] = off_len
                cost = _freq_to_cost(freq, total_freq)
                lex_entries_buf.extend(
                    LEX_ENTRY_STRUCT.pack(off_len[0], off_len[1], cost, len(word), flags, 0)
                )
                prev_best = word_best.get(word)
                if prev_best is None or freq > prev_best[0]:
                    word_best[word] = (freq, entry_count)
                entry_count += 1
        trie_nodes_buf.extend(
            TRIE_NODE_STRUCT.pack(
                node.syllable_id,
                node_child_count[i],
                node_child_start[i],
                first_entry_idx,
                len(node.entries),
                0,
            )
        )

    nodes_offset = LEX_HEADER_STRUCT.size
    entries_offset = nodes_offset + len(trie_nodes_buf)
    string_pool_offset = entries_offset + len(lex_entries_buf)

    header = LEX_HEADER_STRUCT.pack(
        len(flat_nodes),
        entry_count,
        len(string_pool),
        max_word_len,
        nodes_offset,
        entries_offset,
        string_pool_offset,
        0,
    )
    payload = header + bytes(trie_nodes_buf) + bytes(lex_entries_buf) + bytes(string_pool)
    word_to_id = {w: wid for w, (_, wid) in word_best.items()}
    return payload, word_to_id, entry_count


def _pack_bigram_assoc_section(
    word_count: int,
    word_to_id: dict[str, int],
    bigrams: Iterable[tuple[str, str, float]],
    assocs: Iterable[tuple[str, str, float]] | None = None,
) -> tuple[bytes, int, int]:
    # Aggregate Bigrams by prev_word_id
    bi_map: dict[int, dict[int, float]] = defaultdict(dict)
    for prev_w, next_w, weight in bigrams:
        if weight <= 0:
            continue
        u = word_to_id.get(prev_w)
        v = word_to_id.get(next_w)
        if u is None or v is None:
            continue
        bi_map[u][v] = bi_map[u].get(v, 0.0) + float(weight)

    assoc_map: dict[int, dict[int, float]] = defaultdict(dict)
    if assocs is not None:
        for prev_w, next_w, score in assocs:
            if score <= 0:
                continue
            u = word_to_id.get(prev_w)
            v = word_to_id.get(next_w)
            if u is None or v is None:
                continue
            assoc_map[u][v] = max(assoc_map[u].get(v, 0.0), float(score))
    else:
        # Derive default association edges from Bigram weights
        for u, edges in bi_map.items():
            for v, w in edges.items():
                assoc_map[u][v] = w

    bigram_row_ptr = bytearray()
    bigram_edges = bytearray()
    bi_edge_total = 0

    for u in range(word_count):
        bigram_row_ptr.extend(struct.pack("<I", bi_edge_total))
        edges = bi_map.get(u)
        if edges:
            row_sum = sum(edges.values())
            for v in sorted(edges.keys()):
                cost = _freq_to_cost(edges[v], row_sum)
                bigram_edges.extend(EDGE_STRUCT.pack(v, cost, 0))
                bi_edge_total += 1
    bigram_row_ptr.extend(struct.pack("<I", bi_edge_total))

    assoc_row_ptr = bytearray()
    assoc_edges = bytearray()
    assoc_edge_total = 0

    for u in range(word_count):
        assoc_row_ptr.extend(struct.pack("<I", assoc_edge_total))
        edges = assoc_map.get(u)
        if edges:
            max_w = max(edges.values())
            # Sort by descending score, then ascending word_id
            sorted_items = sorted(edges.items(), key=lambda kv: (-kv[1], kv[0]))
            for v, w in sorted_items:
                norm_score = max(1, min(65535, int(round((w / max_w) * 65535.0))))
                assoc_edges.extend(EDGE_STRUCT.pack(v, norm_score, 0))
                assoc_edge_total += 1
    assoc_row_ptr.extend(struct.pack("<I", assoc_edge_total))

    bigram_row_ptr_offset = BIGRAM_HEADER_STRUCT.size
    bigram_edges_offset = bigram_row_ptr_offset + len(bigram_row_ptr)
    assoc_row_ptr_offset = bigram_edges_offset + len(bigram_edges)
    assoc_edges_offset = assoc_row_ptr_offset + len(assoc_row_ptr)

    header = BIGRAM_HEADER_STRUCT.pack(
        word_count,
        bi_edge_total,
        assoc_edge_total,
        bigram_row_ptr_offset,
        bigram_edges_offset,
        assoc_row_ptr_offset,
        assoc_edges_offset,
        0,
    )
    payload = (
        header
        + bytes(bigram_row_ptr)
        + bytes(bigram_edges)
        + bytes(assoc_row_ptr)
        + bytes(assoc_edges)
    )
    return payload, bi_edge_total, assoc_edge_total


def _pack_english_section(english: Iterable[tuple[str, float]]) -> tuple[bytes, int]:
    merged: dict[str, tuple[str, float]] = {}
    for raw_word, freq in english:
        w = raw_word.strip()
        if not w or freq <= 0 or not w.isascii():
            continue
        low = w.lower()
        prev = merged.get(low)
        if prev is None or freq > prev[1]:
            merged[low] = (w, float(freq))
        else:
            merged[low] = (prev[0], prev[1] + float(freq))

    if not merged:
        return b"", 0

    total_freq = sum(v[1] for v in merged.values())
    sorted_keys = sorted(merged.keys())
    entries_buf = bytearray()
    string_pool = bytearray()
    for low in sorted_keys:
        display_word, freq = merged[low]
        encoded = display_word.encode("ascii")
        off = len(string_pool)
        string_pool.extend(encoded)
        cost = _freq_to_cost(freq, total_freq)
        entries_buf.extend(EN_ENTRY_STRUCT.pack(off, len(encoded), cost))

    entries_offset = EN_HEADER_STRUCT.size
    string_pool_offset = entries_offset + len(entries_buf)
    header = EN_HEADER_STRUCT.pack(len(sorted_keys), entries_offset, string_pool_offset, len(string_pool))
    return header + bytes(entries_buf) + bytes(string_pool), len(sorted_keys)


def build_zdict(
    output_path: Path | str,
    lexicon: Iterable[tuple[str, Sequence[str], float]],
    bigrams: Iterable[tuple[str, str, float]] = (),
    assocs: Iterable[tuple[str, str, float]] | None = None,
    english: Iterable[tuple[str, float]] = (),
    metadata: dict | None = None,
    ai_section_builder: callable | None = None,
) -> dict:
    """Compile dictionary inputs into a .zdict v1 binary file and return summary stats.

    Optional `ai_section_builder(word_to_id: dict[str, int]) -> dict[int, tuple[bytes, int]]`
    builds reserved AI sections (SEC_NN_FORWARD, SEC_TOPIC_EMB, etc.) aligned to final word_ids.
    """
    syl_payload, syl_count = _pack_syllable_section()
    lex_payload, word_to_id, word_count = _pack_lexicon_section(lexicon)
    bi_payload, bi_count, assoc_count = _pack_bigram_assoc_section(word_count, word_to_id, bigrams, assocs)
    en_payload, en_count = _pack_english_section(english)

    ai_sections_built: dict[int, tuple[bytes, int]] = {}
    if ai_section_builder is not None:
        ai_sections_built = ai_section_builder(word_to_id) or {}

    flags = 0
    if en_count > 0:
        flags |= FLAG_HAS_ENGLISH
    ai_names: list[str] = []
    for sid, flag, label in (
        (SEC_NN_FORWARD, FLAG_HAS_NN_FORWARD, "NN_FORWARD"),
        (SEC_NN_BACKWARD, FLAG_HAS_NN_BACKWARD, "NN_BACKWARD"),
        (SEC_NN_KEYCORR, FLAG_HAS_NN_KEYCORR, "NN_KEYCORR"),
        (SEC_TOPIC_EMB, FLAG_HAS_TOPIC_EMB, "TOPIC_EMB"),
    ):
        if sid in ai_sections_built:
            flags |= flag
            ai_names.append(label)

    meta_obj = dict(metadata or {})
    meta_obj.setdefault("name", "Zian Pinyin Pack")
    meta_obj.setdefault("pack_id", "zian-custom-v1")
    meta_obj.setdefault("version", "1.0.0")
    meta_obj.setdefault("license", "Permissive")
    meta_obj["syllable_count"] = syl_count
    meta_obj["word_count"] = word_count
    meta_obj["bigram_count"] = bi_count
    meta_obj["assoc_count"] = assoc_count
    meta_obj["english_count"] = en_count
    meta_obj["ai_sections"] = ai_names
    meta_payload = json.dumps(meta_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    sections: list[tuple[int, bytes, int]] = [
        (SEC_METADATA, meta_payload, 1),
        (SEC_SYLLABLE, syl_payload, syl_count),
        (SEC_LEXICON, lex_payload, word_count),
        (SEC_BIGRAM_ASSOC, bi_payload, bi_count + assoc_count),
    ]
    if en_count > 0:
        sections.append((SEC_ENGLISH, en_payload, en_count))
    for sid in sorted(ai_sections_built.keys()):
        payload, item_cnt = ai_sections_built[sid]
        sections.append((sid, payload, item_cnt))

    table_end = HEADER_STRUCT.size + SECTION_STRUCT.size * len(sections)
    first_section_offset = _align_up(table_end)

    cur_offset = first_section_offset
    section_records: list[tuple[int, int, int, int, int, int]] = []
    body = bytearray()

    for sec_id, payload, item_count in sections:
        aligned = _align_up(cur_offset)
        if aligned > cur_offset:
            body.extend(b"\x00" * (aligned - cur_offset))
            cur_offset = aligned
        section_records.append((sec_id, 1, cur_offset, len(payload), item_count, 0))
        body.extend(payload)
        cur_offset += len(payload)

    file_size = cur_offset
    content_sha256 = hashlib.sha256(body).digest()

    section_table_bytes = b"".join(SECTION_STRUCT.pack(*rec) for rec in section_records)
    header_zero_crc = HEADER_STRUCT.pack(
        MAGIC,
        FORMAT_VERSION,
        flags,
        len(sections),
        0,
        file_size,
        content_sha256,
    )
    crc32 = zlib.crc32(header_zero_crc + section_table_bytes) & 0xFFFFFFFF
    header_final = HEADER_STRUCT.pack(
        MAGIC,
        FORMAT_VERSION,
        flags,
        len(sections),
        crc32,
        file_size,
        content_sha256,
    )

    pad_before_body = b"\x00" * (first_section_offset - table_end)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as fp:
        fp.write(header_final)
        fp.write(section_table_bytes)
        fp.write(pad_before_body)
        fp.write(body)

    return {
        "path": str(out),
        "file_size": file_size,
        "sha256": content_sha256.hex(),
        **meta_obj,
    }


def inspect_zdict(path: Path | str) -> dict:
    """Validate a .zdict v1 file (magic, size, alignment, CRC32, SHA-256) and return metadata."""
    p = Path(path)
    data = p.read_bytes()
    if len(data) < HEADER_STRUCT.size:
        raise ValueError("File too small for .zdict header")

    magic, version, flags, sec_count, crc32, file_size, sha256_bytes = HEADER_STRUCT.unpack_from(data, 0)
    if magic != MAGIC:
        raise ValueError(f"Invalid magic: {magic!r}")
    if version != FORMAT_VERSION:
        raise ValueError(f"Unsupported format version: {version}")
    if file_size != len(data):
        raise ValueError(f"File size mismatch: header={file_size}, actual={len(data)}")

    table_end = HEADER_STRUCT.size + sec_count * SECTION_STRUCT.size
    if table_end > len(data):
        raise ValueError("Section table truncated")

    header_zero_crc = HEADER_STRUCT.pack(magic, version, flags, sec_count, 0, file_size, sha256_bytes)
    calc_crc = zlib.crc32(header_zero_crc + data[HEADER_STRUCT.size:table_end]) & 0xFFFFFFFF
    if calc_crc != crc32:
        raise ValueError(f"Header CRC32 mismatch: header={crc32:#x}, actual={calc_crc:#x}")

    sections: dict[int, tuple[int, int, int, int]] = {}
    first_off: int | None = None
    for i in range(sec_count):
        sec_id, sec_ver, off, size, item_count, sec_flags = SECTION_STRUCT.unpack_from(
            data, HEADER_STRUCT.size + i * SECTION_STRUCT.size
        )
        if off % SECTION_ALIGN != 0:
            raise ValueError(f"Section {sec_id:#x} offset {off} is not {SECTION_ALIGN}-byte aligned")
        if off + size > len(data):
            raise ValueError(f"Section {sec_id:#x} exceeds EOF")
        if first_off is None or off < first_off:
            first_off = off
        sections[sec_id] = (off, size, item_count, sec_ver)

    if first_off is None:
        raise ValueError("No sections in file")

    calc_sha = hashlib.sha256(data[first_off:]).digest()
    if calc_sha != sha256_bytes:
        raise ValueError("Content SHA-256 mismatch")

    for req in (SEC_METADATA, SEC_SYLLABLE, SEC_LEXICON, SEC_BIGRAM_ASSOC):
        if req not in sections:
            raise ValueError(f"Missing required section {req:#x}")

    meta_off, meta_size, _, _ = sections[SEC_METADATA]
    metadata = json.loads(data[meta_off:meta_off + meta_size].decode("utf-8"))
    return {
        "valid": True,
        "file_size": file_size,
        "flags": flags,
        "section_ids": sorted(sections.keys()),
        "sha256": sha256_bytes.hex(),
        "metadata": metadata,
    }
