# Third-Party Notices

This repository builds `zian_frost.zdict`, an independent GPL-3.0 external dictionary pack for ZianIME (0.9.8.0+).

## Upstream Lexicon & Data Sources

1. **rime-frost (白霜拼音词库)**
   - Repository: https://github.com/gaboolic/rime-frost
   - License: GNU General Public License v3.0 (GPL-3.0)
   - Usage: Primary Chinese single-character and modern phrase lexicon (`8105.dict.yaml`, `base.dict.yaml`, `ext.dict.yaml`, `tencent.dict.yaml`, `others.dict.yaml`).
   - Full license text: see [LICENSE](LICENSE).

2. **pinyin-data & phrase-pinyin-data**
   - Repositories:
     - https://github.com/mozillazg/pinyin-data
     - https://github.com/mozillazg/phrase-pinyin-data
   - License: MIT License
   - Usage: Fallback Pinyin annotation for entries without explicit pronunciation columns.

3. **Public Chinese Corpora (for model training & association statistics)**
   - **BELLE open_source_0.5M**: https://huggingface.co/datasets/BelleGroup/train_0.5M_CN (Apache-2.0)
   - **Chinese Wikipedia filtered dump**: https://huggingface.co/datasets/pleisto/wikipedia-cn-20230720-filtered (CC BY-SA 4.0)
   - Usage: Used offline by `scripts/prepare_corpus.py` and `scripts/train_models.py` to compute association pairs and train compact int8 neural scoring weights embedded in `zian_frost.zdict`.

4. **rime-wanxiang-data (万象中文语法模型 `wanxiang-lts-zh-hans.gram`)**
   - Repository: https://github.com/amzxyz/rime-wanxiang-data (LTS Release)
   - License: Creative Commons Attribution 4.0 International (CC-BY-4.0) — https://creativecommons.org/licenses/by/4.0/
   - Modifications & Usage: Converted offline by `scripts/build_zgram.cpp` from Rime `Rime::Grammar/1.0` Double-Array Trie into ZianIME's compact read-only `ZGRAM01` hash-bucket format (`zian_wanxiang.zgram`), pruned by per-length score quotas to the top 4,560,000 Chinese 2–4 character contextual collocations for zero-copy `mmap` lookup on Android and Windows.
