# zian_ime_dicts（ZianIME 开源扩展词库与语法增强包）

本仓库为 **ZianIME（Android 0.9.8.0+ & Windows 0.1.1+）** 提供独立、只读的外部拼音扩展词库与上下文语法增强包：
- **白霜现代大词库（`zian_frost.zdict`）**：基于开源 **白霜词库（[gaboolic/rime-frost](https://github.com/gaboolic/rime-frost)）** 构建（GPL-3.0）。
- **万象上下文语法增强包（`zian_wanxiang.zgram`）**：基于开源 **万象中文语法模型（[amzxyz/rime-wanxiang-data](https://github.com/amzxyz/rime-wanxiang-data)）** 转换构建（CC-BY-4.0），大幅提升连打长句同音词首选准确率。

> **合规与独立性说明**：所有扩展词库包、语法包及构建脚本均按各自开源协议独立分发，不包含在 ZianIME 主安装包内。用户可按需下载并作为外部只读数据文件导入，不影响您的个人用户词库。

---

## 一、白霜现代大词库（`zian_frost.zdict` v1.0.1）

- **文件大小**：35.1 MB（单文件 `mmap` 只读挂载）
- **词条数量**：528,327 条（8,327 规范单字 + 520,000 现代词组）
- **联想搭配**：217,710 条
- **端侧打分权重**：前向语义排序（32 维 int8，44,892 词）+ 上下文主题向量（64 维 int8，44,892 词）
- **适用模式**：同时支持 ZianIME 的 **26 键全拼、9 键拼音、小鹤双拼**

---

## 二、万象上下文语法增强包（`zian_wanxiang.zgram` v1.0.0）

- **文件大小**：35.0 MB（单文件 `ZGRAM01` 紧凑哈希分桶格式，`mmap` 按需直读不占常驻内存）
- **搭配数量**：4,560,000 条高频中文上下文搭配（2 字全量 7.4 万 + 3 字 Top 149.5 万 + 4 字 Top 299 万）
- **核心效果**：自动区分高频同音长句（如「制定计划 / 指定地点」「耗费精力 / 人生经历」「及时反映 / 保护视力 / 增强实力」）
- **适用版本**：ZianIME Android `0.9.8.2+`、ZianIME Windows `0.1.1+`（可与内置词库或白霜词库自由叠加，随时开关或卸载）

---

## 下载与导入方式

1. 前往本仓库的 **[Releases](../../releases)** 页面下载 `zian_frost.zdict` 和/或 `zian_wanxiang.zgram`。
2. **Android 端**：打开 **ZianIME → 设置 → 拼音设置 → 词库包 → 导入词库或语法包（.zdict / .zgram）**，直接选择下载的文件即可即时生效。
3. **Windows 端**：打开 **ZianIME 设置 → 词库与短语 → 导入词库/语法**，选择 `.zdict` 或 `.zgram` 文件即可生效。

---

## 从源码复现构建

### 1. 构建 `zian_frost.zdict`

```bash
# 依赖：Python 3.10+, numpy, torch (建议 CUDA GPU)
pip install numpy torch

# 1. 拉取白霜词库并导出训练词表
python scripts/build_frost_pack.py --export-vocab-only

# 2. 拉取公开中文语料并基于白霜词表训练端侧权重
python scripts/prepare_corpus.py
python scripts/train_models.py --profile frost --vocab-file .cache/frost_vocab.txt --max-vocab 45000

# 3. 打包生成 dist/zian_frost.zdict
python scripts/build_frost_pack.py
```

### 2. 构建 `zian_wanxiang.zgram`

```powershell
# 1. 从 amzxyz/rime-wanxiang-data LTS Release 下载 wanxiang-lts-zh-hans.gram
curl.exe -L -o .cache\wanxiang-lts-zh-hans.gram https://github.com/amzxyz/rime-wanxiang-data/releases/download/LTS/wanxiang-lts-zh-hans.gram

# 2. 编译 C++ 离线转换器（MSVC）并生成 dist/zian_wanxiang.zgram（Top 456 万条搭配）
cl /O2 /EHsc /std:c++17 scripts\build_zgram.cpp /Fe:build_zgram.exe
.\build_zgram.exe .cache\wanxiang-lts-zh-hans.gram dist\zian_wanxiang.zgram 4560000
```

---

## English Summary

`zian_ime_dicts` provides independent, read-only external Pinyin dictionary & grammar packs for **ZianIME (Android & Windows)**:

- **`zian_frost.zdict` (GPL-3.0, v1.0.1)**: 528,327 entries, 217,710 association links, compact int8 forward & topic weights, 35.1 MB single `mmap` file, built from [gaboolic/rime-frost](https://github.com/gaboolic/rime-frost).
- **`zian_wanxiang.zgram` (CC-BY-4.0)**: 4,560,000 Chinese contextual collocations in compact `ZGRAM01` `mmap` format (35.0 MB), converted and pruned from [amzxyz/rime-wanxiang-data](https://github.com/amzxyz/rime-wanxiang-data) (`wanxiang-lts-zh-hans.gram`).
- **Install**: Download from [Releases](../../releases) and import via **ZianIME Settings → Pinyin → Import dictionary or grammar pack (.zdict / .zgram)**.
- **Licenses**: See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
