// Offline converter: Rime wanxiang-lts-zh-hans.gram (Rime::Grammar/1.0 darts-clone)
// -> Zian compact mmap-friendly ZGRAM01 binary pack (~25-37 MB for 4.56M collocations).
//
// Build (MSVC):
//   cl /O2 /EHsc /std:c++17 tools/build_zgram.cpp /Fe:build/build_zgram.exe
// Usage:
//   build_zgram.exe <input.gram> <output.zgram> [max_entries=4560000]

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace {

constexpr char kZgramMagic[8] = {'Z', 'G', 'R', 'A', 'M', '0', '1', '\0'};
constexpr uint32_t kZgramVersion = 1;
constexpr uint32_t kBucketBits = 16;
constexpr uint32_t kBucketCount = 1u << kBucketBits;  // 65536 buckets

#pragma pack(push, 1)
struct ZgramHeader {
    char magic[8];
    uint32_t version;
    uint32_t bucket_bits;
    uint32_t entry_count;
    uint32_t min_len;
    uint32_t max_len;
    uint32_t score_scale;  // Stored uint16 score = round(log_val * score_scale)
    uint32_t reserved[8];
};
static_assert(sizeof(ZgramHeader) == 64, "ZgramHeader must be 64 bytes");
#pragma pack(pop)

// FNV-1a 64-bit hash + SplitMix64 finalizer for uniform bucket distribution and minimal 48-bit collisions.
inline uint64_t hashCollocationUtf8(const uint8_t* data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

inline void appendUtf8(uint32_t cp, std::string& out) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

// Decode librime-octagram encoded bytes into UTF-8; returns Hanzi char count, or 0 if not pure CJK (2..5 chars).
int decodePureHanzi(const uint8_t* buf, size_t len, std::string& utf8_out) {
    utf8_out.clear();
    int chars = 0;
    size_t i = 0;
    while (i < len) {
        const uint8_t b0 = buf[i];
        uint32_t cp = 0;
        if ((b0 & 0x80) == 0) {
            return 0;  // ASCII (e.g. '$', punctuation, digits)
        } else if (b0 == 0xE1 && i + 1 < len) {
            const uint8_t b1 = buf[i + 1];
            if (b1 < 0x80) return 0;
            cp = static_cast<uint32_t>(b1 - 0x40) << 8;
            i += 2;
        } else if ((b0 & 0xF0) == 0xE0) {
            return 0;  // Non-BMP / special encoding
        } else {
            if (i + 1 >= len) return 0;
            if (b0 < 0x80 || b0 >= 0xE0) return 0;
            cp = (static_cast<uint32_t>(b0 - 0x40) << 8) | buf[i + 1];
            i += 2;
        }
        const bool is_han = (cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0x3400u && cp <= 0x4DBFu);
        if (!is_han) return 0;
        appendUtf8(cp, utf8_out);
        ++chars;
        if (chars > 5) return 0;
    }
    return chars;
}

struct RawRecord {
    uint64_t hash;
    uint16_t score;
    uint8_t char_len;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: build_zgram <input.gram> <output.zgram> [max_entries=4560000]\n";
        return 1;
    }
    const std::string in_path = argv[1];
    const std::string out_path = argv[2];
    const size_t max_entries = (argc >= 4) ? static_cast<size_t>(std::strtoull(argv[3], nullptr, 10)) : 4560000ULL;

    HANDLE hFile = CreateFileA(in_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) {
        std::cerr << "Failed to open input .gram: " << in_path << "\n";
        return 1;
    }
    LARGE_INTEGER fsz {};
    GetFileSizeEx(hFile, &fsz);
    HANDLE hMap = CreateFileMappingW(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) {
        CloseHandle(hFile);
        std::cerr << "CreateFileMapping failed\n";
        return 1;
    }
    const uint8_t* base = static_cast<const uint8_t*>(MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0));
    if (!base) {
        CloseHandle(hMap);
        CloseHandle(hFile);
        std::cerr << "MapViewOfFile failed\n";
        return 1;
    }

    if (fsz.QuadPart < 44 || std::memcmp(base, "Rime::Grammar/", 14) != 0) {
        std::cerr << "Invalid Rime::Grammar header\n";
        return 1;
    }
    uint32_t unit_cnt = 0;
    std::memcpy(&unit_cnt, base + 36, sizeof(uint32_t));
    const uint32_t* units = reinterpret_cast<const uint32_t*>(base + 44);
    std::cout << "Loaded .gram: " << unit_cnt << " double-array units (" << (fsz.QuadPart / (1024 * 1024)) << " MB)\n";

    std::vector<RawRecord> by_len[6];
    by_len[2].reserve(100000);
    by_len[3].reserve(4500000);
    by_len[4].reserve(10000000);
    by_len[5].reserve(1000000);

    uint64_t total_leaves = 0;
    uint64_t len_hist[8] = {};

    // Iterative DFS over darts-clone double-array trie (max encoded key bytes <= 8 for 2..4 Hanzi)
    struct Frame {
        uint32_t node_pos;
        uint32_t offset;
        uint16_t next_b;
    };
    std::vector<Frame> stack;
    stack.reserve(16);
    std::vector<uint8_t> key_buf;
    key_buf.reserve(16);
    std::string utf8_tmp;
    utf8_tmp.reserve(32);

    const uint32_t root_unit = units[0];
    const uint32_t root_off = (root_unit >> 10) << ((root_unit & (1u << 9)) >> 6);
    stack.push_back({0, root_off, 1});

    while (!stack.empty()) {
        auto& top = stack.back();
        if (top.next_b > 255) {
            stack.pop_back();
            if (!key_buf.empty()) key_buf.pop_back();
            continue;
        }
        const uint32_t b = top.next_b++;
        // Prune: pure 2..4 Hanzi encoded in librime-octagram never exceeds 8 bytes,
        // and never starts with ASCII (< 0x80) or >= 0xE2.
        if (key_buf.empty() && (b < 0x80 || b > 0xE1)) {
            continue;
        }
        if (key_buf.size() >= 8) {
            continue;
        }
        const uint32_t nxt = top.node_pos ^ top.offset ^ b;
        if (nxt >= unit_cnt) continue;
        const uint32_t nu = units[nxt];
        if ((nu & 0x80000000u) != 0 || (nu & 0xFFu) != b) continue;

        key_buf.push_back(static_cast<uint8_t>(b));
        const uint32_t noff = (nu >> 10) << ((nu & (1u << 9)) >> 6);

        if (nu & (1u << 8)) {
            ++total_leaves;
            const uint32_t raw_val = units[nxt ^ noff] & 0x7FFFFFFFu;
            const int han_len = decodePureHanzi(key_buf.data(), key_buf.size(), utf8_tmp);
            if (han_len >= 2 && han_len <= 4 && raw_val > 0) {
                ++len_hist[han_len];
                uint32_t q = (raw_val + 5u) / 10u;
                if (q > 65535u) q = 65535u;
                const uint64_t h = hashCollocationUtf8(reinterpret_cast<const uint8_t*>(utf8_tmp.data()), utf8_tmp.size());
                by_len[han_len].push_back({h, static_cast<uint16_t>(q), static_cast<uint8_t>(han_len)});
            }
        }

        if (key_buf.size() < 8) {
            stack.push_back({nxt, noff, 1});
        } else {
            key_buf.pop_back();
        }
    }

    UnmapViewOfFile(base);
    CloseHandle(hMap);
    CloseHandle(hFile);

    std::cout << "Traversed leaves: " << total_leaves << "\n";
    for (int l = 2; l <= 4; ++l) {
        std::cout << "  raw len=" << l << ": " << len_hist[l] << "\n";
    }

    // Per-length quota pruning so higher-score 4-char/5-char baselines never crowd out 2-char/3-char/4-char collocations!
    // Default 4.56M budget: all len=2 (~74K) + top 1.48M len=3 + top 3.00M len=4.
    const size_t quota2 = by_len[2].size();
    const size_t rem_after_2 = (max_entries > quota2) ? (max_entries - quota2) : 0;
    const size_t quota3 = std::min(by_len[3].size(), rem_after_2 / 3);
    const size_t quota4 = std::min(by_len[4].size(), (rem_after_2 > quota3) ? (rem_after_2 - quota3) : 0);

    auto pruneByScore = [](std::vector<RawRecord>& vec, size_t keep) {
        if (vec.size() > keep) {
            std::nth_element(vec.begin(), vec.begin() + keep, vec.end(),
                             [](const RawRecord& a, const RawRecord& b) { return a.score > b.score; });
            vec.resize(keep);
        }
    };
    pruneByScore(by_len[3], quota3);
    pruneByScore(by_len[4], quota4);

    std::cout << "Selected quotas: len2=" << by_len[2].size()
              << ", len3=" << by_len[3].size()
              << ", len4=" << by_len[4].size() << "\n";

    std::vector<RawRecord> records;
    records.reserve(by_len[2].size() + by_len[3].size() + by_len[4].size());
    for (int l = 2; l <= 4; ++l) {
        records.insert(records.end(), by_len[l].begin(), by_len[l].end());
        by_len[l].clear();
        by_len[l].shrink_to_fit();
    }

    // Sort by full 64-bit hash ascending so bucket offsets and binary search work directly on mmap!
    std::sort(records.begin(), records.end(), [](const RawRecord& a, const RawRecord& b) {
        if (a.hash != b.hash) return a.hash < b.hash;
        return a.score > b.score;
    });

    // Deduplicate identical 64-bit hashes (keeping highest score)
    size_t write = 0;
    for (size_t i = 0; i < records.size(); ++i) {
        if (write == 0 || records[i].hash != records[write - 1].hash) {
            records[write++] = records[i];
        }
    }
    records.resize(write);

    std::vector<uint32_t> bucket_offsets(kBucketCount + 1, 0);
    for (const auto& r : records) {
        const uint32_t b = static_cast<uint32_t>(r.hash >> (64 - kBucketBits));
        bucket_offsets[b + 1]++;
    }
    for (uint32_t b = 0; b < kBucketCount; ++b) {
        bucket_offsets[b + 1] += bucket_offsets[b];
    }

    // Pack each entry into 8 bytes: high 48 bits = low 48 bits of hash, low 16 bits = uint16 score.
    // Because records are sorted by full 64-bit hash, within each bucket the packed uint64 values
    // are strictly ascending by their top 48 bits!
    std::vector<uint64_t> packed(records.size());
    for (size_t i = 0; i < records.size(); ++i) {
        const uint64_t suffix48 = records[i].hash & 0x0000FFFFFFFFFFFFULL;
        packed[i] = (suffix48 << 16) | static_cast<uint64_t>(records[i].score);
    }

    ZgramHeader hdr {};
    std::memcpy(hdr.magic, kZgramMagic, 8);
    hdr.version = kZgramVersion;
    hdr.bucket_bits = kBucketBits;
    hdr.entry_count = static_cast<uint32_t>(packed.size());
    hdr.min_len = 2;
    hdr.max_len = 4;
    hdr.score_scale = 1000;

    std::ofstream fout(out_path, std::ios::binary | std::ios::trunc);
    if (!fout.is_open()) {
        std::cerr << "Failed to open output: " << out_path << "\n";
        return 1;
    }
    fout.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    fout.write(reinterpret_cast<const char*>(bucket_offsets.data()), bucket_offsets.size() * sizeof(uint32_t));
    fout.write(reinterpret_cast<const char*>(packed.data()), packed.size() * sizeof(uint64_t));
    fout.close();

    const size_t total_bytes = sizeof(hdr) + bucket_offsets.size() * sizeof(uint32_t) + packed.size() * sizeof(uint64_t);
    std::cout << "Wrote " << out_path << ": " << packed.size() << " entries, "
              << (total_bytes / (1024.0 * 1024.0)) << " MB\n";
    return 0;
}
