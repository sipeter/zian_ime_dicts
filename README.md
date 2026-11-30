# zian_ime_dicts（ZianIME 开源扩展词库包）

本仓库为 **ZianIME（0.9.8.0 及以上）** 提供独立、只读的外部拼音扩展词库包（首个发布包为 `zian_frost.zdict`），基于开源 **白霜词库（[gaboolic/rime-frost](https://github.com/gaboolic/rime-frost)）** 构建，并附带基于公开中文语料训练的端侧轻量语义排序与上下文联想权重。

> **合规与独立性说明**：本词库包及构建脚本按 **GPL-3.0** 协议独立开源分发，不包含在 ZianIME 安装包内。用户可按需下载并作为外部只读数据文件导入，不影响您的个人用户词库。

---

## 词库规格（v1.0.0）

- **文件大小**：35.1 MB（单文件 `mmap` 只读挂载）
- **词条数量**：528,316 条（8,327 规范单字 + 520,000 现代词组）
- **联想搭配**：217,650 条
- **端侧打分权重**：前向语义排序（32 维 int8，44,889 词）+ 上下文主题向量（64 维 int8，44,889 词）
- **适用模式**：同时支持 ZianIME 的 **26 键全拼、9 键拼音、小鹤双拼**

---

## 下载与导入方式

1. 前往本仓库的 **[Releases](../../releases)** 页面下载最新版本的 `zian_frost.zdict`。
2. 在手机上打开 **ZianIME → 设置 → 拼音设置 → 词库包（.zdict）→ 导入外部词库包**（或通过键盘左上角「快捷面板 → 词库 → 管理 >」直达）。
3. 选择刚下载的 `zian_frost.zdict` 即可生效，之后可在快捷面板「词库」中与内置词库一键切换。

---

## 从源码复现构建

本仓库包含完整的离线构建与训练脚本，任何人均可从公开上游重新构建 `zian_frost.zdict`：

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

---

## English Summary

`zian_ime_dicts` provides independent, read-only external Pinyin dictionary packs (starting with `zian_frost.zdict`) for **ZianIME (0.9.8.0+)**, built from [gaboolic/rime-frost](https://github.com/gaboolic/rime-frost) under **GPL-3.0**.

- **Specs (v1.0.0)**: 528,316 entries, 217,650 association links, compact int8 forward & topic scoring weights (44,889-word vocab), 35.1 MB single `mmap` file. Works across 26-key full Pinyin, 9-key T9 Pinyin, and Xiaohe double Pinyin.
- **Install**: Download `zian_frost.zdict` from [Releases](../../releases) and import it via **ZianIME Settings → Pinyin → Dictionary pack (.zdict)**.
- **License**: GPL-3.0. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
