"""GPU trainer (PyTorch CUDA) for ZianAndroid B2 on-device neural models.

Trains on tools/zdict_trainer/.cache/corpus_{train,val}.txt and outputs:
  1. corpus_bigrams.tsv : High-purity real-corpus Bigram/Association pairs
  2. nn_forward.npz     : 32-dim factorized bilinear neural next-word scorer (int8 quantized)
  3. topic_emb.npz      : 64-dim cross-sentence semantic topic embeddings (int8 quantized)

Uses Early Stopping on held-out validation loss so training stops cleanly without overfitting.
"""

from __future__ import annotations

import argparse
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINER_CACHE = REPO_ROOT / ".cache"
BUILDER_CACHE = REPO_ROOT / ".cache"

MAX_NN_VOCAB = 32768
FORWARD_DIM = 32
TOPIC_DIM = 64


def load_known_vocab(vocab_file: Path | None = None) -> set[str]:
    """Load known Chinese words for FMM segmentation."""
    vocab: set[str] = set()
    if vocab_file is not None and vocab_file.exists():
        with vocab_file.open("r", encoding="utf-8", errors="ignore") as fp:
            for line in fp:
                w = line.strip().split("\t")[0]
                if 1 <= len(w) <= 6:
                    vocab.add(w)
        print(f"  loaded custom vocab ({len(vocab)} words) from {vocab_file.name}")
        return vocab
    jieba = BUILDER_CACHE / "jieba_dict.txt"
    if jieba.exists():
        with jieba.open("r", encoding="utf-8", errors="ignore") as fp:
            for line in fp:
                w = line.split()[0] if line.strip() else ""
                if 1 <= len(w) <= 6:
                    vocab.add(w)
    for p in BUILDER_CACHE.glob("THUOCL_*.txt"):
        with p.open("r", encoding="utf-8", errors="ignore") as fp:
            for line in fp:
                w = line.split()[0] if line.strip() else ""
                if 1 <= len(w) <= 6:
                    vocab.add(w)
    return vocab


def segment_sentence_fmm(sent: str, vocab: set[str], max_len: int = 6) -> list[str]:
    tokens: list[str] = []
    i = 0
    n = len(sent)
    while i < n:
        matched = None
        end = min(n, i + max_len)
        for j in range(end, i + 1, -1):
            sub = sent[i:j]
            if sub in vocab:
                matched = sub
                break
        if matched is not None:
            tokens.append(matched)
            i += len(matched)
        else:
            tokens.append(sent[i])
            i += 1
    return tokens


def segment_and_count(
    train_path: Path,
    val_path: Path,
    vocab: set[str],
    bigrams_out: Path,
    max_nn_vocab: int = MAX_NN_VOCAB,
):
    t0 = time.time()
    word_counts: Counter[str] = Counter()
    bigram_counts: Counter[tuple[str, str]] = Counter()
    train_seqs: list[list[str]] = []
    val_seqs: list[list[str]] = []

    print("[1/4] Segmenting train & validation corpora...")
    with train_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            s = line.strip()
            if not s:
                continue
            toks = segment_sentence_fmm(s, vocab)
            if len(toks) < 2:
                continue
            train_seqs.append(toks)
            word_counts.update(toks)
            for k in range(len(toks) - 1):
                bigram_counts[(toks[k], toks[k + 1])] += 1

    with val_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            s = line.strip()
            if not s:
                continue
            toks = segment_sentence_fmm(s, vocab)
            if len(toks) >= 2:
                val_seqs.append(toks)

    print(f"  segmented train={len(train_seqs)} sents, val={len(val_seqs)} sents, "
          f"unique_words={len(word_counts)}, unique_bigrams={len(bigram_counts)} in {time.time() - t0:.1f}s")

    # Export top 220K real-corpus Bigrams (max 20 per prev word, count >= 3)
    by_prev: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for (u, v), cnt in bigram_counts.items():
        if cnt >= 3 and len(u) <= 4 and len(v) <= 4:
            by_prev[u].append((v, cnt))
    exported: list[tuple[str, str, int]] = []
    for u, items in by_prev.items():
        items.sort(key=lambda kv: -kv[1])
        for v, cnt in items[:20]:
            exported.append((u, v, cnt))
    exported.sort(key=lambda t: -t[2])
    exported = exported[:220000]

    with bigrams_out.open("w", encoding="utf-8") as fp:
        for u, v, cnt in exported:
            fp.write(f"{u}\t{v}\t{cnt}\n")
    print(f"  exported {len(exported)} real-corpus bigrams -> {bigrams_out.name}")

    # Build top max_nn_vocab word list
    top_words = [w for w, _ in word_counts.most_common(max_nn_vocab)]
    w2i = {w: idx for idx, w in enumerate(top_words)}
    return top_words, w2i, train_seqs, val_seqs


def build_pairs_array(seqs: list[list[str]], w2i: dict[str, int], window: int) -> tuple[np.ndarray, np.ndarray]:
    us: list[int] = []
    vs: list[int] = []
    for toks in seqs:
        ids = [w2i.get(t, -1) for t in toks]
        n = len(ids)
        for i in range(n):
            u = ids[i]
            if u < 0:
                continue
            end = min(n, i + 1 + window)
            for j in range(i + 1, end):
                v = ids[j]
                if v >= 0:
                    us.append(u)
                    vs.append(v)
    return np.asarray(us, dtype=np.int32), np.asarray(vs, dtype=np.int32)


class BilinearForwardLM(nn.Module):
    """Factorized 32-dim bilinear next-word scorer: score(u -> v) = u_emb[u] . v_emb[v] + bias[v]."""

    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.u_emb = nn.Embedding(vocab_size, dim)
        self.v_emb = nn.Embedding(vocab_size, dim)
        self.v_bias = nn.Embedding(vocab_size, 1)
        nn.init.normal_(self.u_emb.weight, std=0.1)
        nn.init.normal_(self.v_emb.weight, std=0.1)
        nn.init.zeros_(self.v_bias.weight)

    def score(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return (self.u_emb(u) * self.v_emb(v)).sum(dim=-1) + self.v_bias(v).squeeze(-1)


def train_forward_model(
    vocab_size: int,
    train_u: np.ndarray,
    train_v: np.ndarray,
    val_u: np.ndarray,
    val_v: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    print(f"[2/4] Training SEC_NN_FORWARD (vocab={vocab_size}, dim={FORWARD_DIM}, "
          f"train_pairs={len(train_u)}, val_pairs={len(val_u)}) on {device}...")
    model = BilinearForwardLM(vocab_size, FORWARD_DIM).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    batch_size = 8192
    num_neg = 12
    max_epochs = 12
    patience = 2

    tu = torch.from_numpy(train_u).long()
    tv = torch.from_numpy(train_v).long()
    vu = torch.from_numpy(val_u).long().to(device)
    vv = torch.from_numpy(val_v).long().to(device)

    best_val = float("inf")
    best_state = None
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(tu))
        total_loss = 0.0
        steps = 0
        for start in range(0, len(tu), batch_size):
            idx = perm[start:start + batch_size]
            bu = tu[idx].to(device, non_blocking=True)
            bv = tv[idx].to(device, non_blocking=True)
            neg_v = torch.randint(0, vocab_size, (len(bu), num_neg), device=device)

            pos_logits = model.score(bu, bv)
            u_vec = model.u_emb(bu).unsqueeze(1)                       # [B, 1, D]
            neg_vec = model.v_emb(neg_v)                               # [B, K, D]
            neg_logits = (u_vec * neg_vec).sum(dim=-1) + model.v_bias(neg_v).squeeze(-1)

            # InfoNCE / sampled softmax loss (1 positive vs K negatives)
            logits = torch.cat([pos_logits.unsqueeze(1), neg_logits], dim=1)
            targets = torch.zeros(len(bu), dtype=torch.long, device=device)
            loss = F.cross_entropy(logits, targets)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total_loss += loss.item()
            steps += 1

        # Validation pass (fixed deterministic negatives for fair Early Stopping)
        model.eval()
        val_loss = 0.0
        val_steps = 0
        gen = torch.Generator(device=device).manual_seed(1234)
        with torch.no_grad():
            for start in range(0, len(vu), batch_size):
                bu = vu[start:start + batch_size]
                bv = vv[start:start + batch_size]
                neg_v = torch.randint(0, vocab_size, (len(bu), num_neg), generator=gen, device=device)
                pos_logits = model.score(bu, bv)
                neg_logits = (model.u_emb(bu).unsqueeze(1) * model.v_emb(neg_v)).sum(dim=-1) + model.v_bias(neg_v).squeeze(-1)
                logits = torch.cat([pos_logits.unsqueeze(1), neg_logits], dim=1)
                val_loss += F.cross_entropy(logits, torch.zeros(len(bu), dtype=torch.long, device=device)).item()
                val_steps += 1
        val_loss /= max(val_steps, 1)
        train_loss = total_loss / max(steps, 1)
        print(f"  epoch {epoch:02d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | {time.time() - t0:.1f}s")

        if val_loss < best_val - 1e-3:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  [early stop] best val_loss={best_val:.4f}")
                break

    assert best_state is not None
    u_w = best_state["u_emb.weight"].numpy()
    v_w = best_state["v_emb.weight"].numpy()
    b_w = best_state["v_bias.weight"].squeeze(-1).numpy()

    # Symmetric int8 quantization
    max_abs = float(max(np.max(np.abs(u_w)), np.max(np.abs(v_w)), 1e-6))
    scale = max_abs / 127.0
    u_q = np.clip(np.round(u_w / scale), -127, 127).astype(np.int8)
    v_q = np.clip(np.round(v_w / scale), -127, 127).astype(np.int8)
    # Bias scaled by 1000 into int16
    b_q = np.clip(np.round(b_w * 1000.0), -32000, 32000).astype(np.int16)
    return u_q, v_q, b_q, scale


def train_topic_embeddings(
    vocab_size: int,
    train_u: np.ndarray,
    train_v: np.ndarray,
    val_u: np.ndarray,
    val_v: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    print(f"[3/4] Training SEC_TOPIC_EMB (vocab={vocab_size}, dim={TOPIC_DIM}, "
          f"train_pairs={len(train_u)}) on {device}...")
    emb = nn.Embedding(vocab_size, TOPIC_DIM).to(device)
    nn.init.normal_(emb.weight, std=0.1)
    opt = torch.optim.AdamW(emb.parameters(), lr=4e-3, weight_decay=1e-4)

    batch_size = 16384
    num_neg = 8
    max_epochs = 8
    patience = 2

    tu = torch.from_numpy(train_u).long()
    tv = torch.from_numpy(train_v).long()
    vu = torch.from_numpy(val_u).long().to(device)
    vv = torch.from_numpy(val_v).long().to(device)

    best_val = float("inf")
    best_weight = None
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        perm = torch.randperm(len(tu))
        total_loss = 0.0
        steps = 0
        for start in range(0, len(tu), batch_size):
            idx = perm[start:start + batch_size]
            bu = tu[idx].to(device, non_blocking=True)
            bv = tv[idx].to(device, non_blocking=True)
            neg_v = torch.randint(0, vocab_size, (len(bu), num_neg), device=device)

            eu = F.normalize(emb(bu), dim=-1)
            ev = F.normalize(emb(bv), dim=-1)
            en = F.normalize(emb(neg_v), dim=-1)

            pos_sim = (eu * ev).sum(dim=-1) * 8.0
            neg_sim = (eu.unsqueeze(1) * en).sum(dim=-1) * 8.0
            logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
            loss = F.cross_entropy(logits, torch.zeros(len(bu), dtype=torch.long, device=device))

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total_loss += loss.item()
            steps += 1

        val_loss = 0.0
        val_steps = 0
        gen = torch.Generator(device=device).manual_seed(4321)
        with torch.no_grad():
            for start in range(0, len(vu), batch_size):
                bu = vu[start:start + batch_size]
                bv = vv[start:start + batch_size]
                neg_v = torch.randint(0, vocab_size, (len(bu), num_neg), generator=gen, device=device)
                eu = F.normalize(emb(bu), dim=-1)
                ev = F.normalize(emb(bv), dim=-1)
                en = F.normalize(emb(neg_v), dim=-1)
                logits = torch.cat([((eu * ev).sum(dim=-1) * 8.0).unsqueeze(1), (eu.unsqueeze(1) * en).sum(dim=-1) * 8.0], dim=1)
                val_loss += F.cross_entropy(logits, torch.zeros(len(bu), dtype=torch.long, device=device)).item()
                val_steps += 1
        val_loss /= max(val_steps, 1)
        print(f"  epoch {epoch:02d} | train_loss={total_loss / max(steps, 1):.4f} | val_loss={val_loss:.4f} | {time.time() - t0:.1f}s")

        if val_loss < best_val - 1e-3:
            best_val = val_loss
            best_weight = F.normalize(emb.weight.detach(), dim=-1).cpu().numpy()
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  [early stop] best val_loss={best_val:.4f}")
                break

    assert best_weight is not None
    # Unit-normalized vectors quantized to int8 [-127, 127], scale = 1/127
    q_emb = np.clip(np.round(best_weight * 127.0), -127, 127).astype(np.int8)
    return q_emb, 1.0 / 127.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Train B2 on-device neural models on GPU")
    parser.add_argument("--profile", choices=["base", "frost"], default="base")
    parser.add_argument("--vocab-file", type=Path, default=None)
    parser.add_argument("--max-vocab", type=int, default=MAX_NN_VOCAB)
    args = parser.parse_args()

    prefix = "" if args.profile == "base" else f"{args.profile}_"
    bigrams_out = TRAINER_CACHE / f"{prefix}corpus_bigrams.tsv"
    fwd_out = TRAINER_CACHE / f"{prefix}nn_forward.npz"
    topic_out = TRAINER_CACHE / f"{prefix}topic_emb.npz"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = load_known_vocab(args.vocab_file)
    top_words, w2i, train_seqs, val_seqs = segment_and_count(
        TRAINER_CACHE / "corpus_train.txt",
        TRAINER_CACHE / "corpus_val.txt",
        vocab,
        bigrams_out=bigrams_out,
        max_nn_vocab=args.max_vocab,
    )

    # Adjacent pairs (window=1) for Forward LM
    tr_u1, tr_v1 = build_pairs_array(train_seqs, w2i, window=1)
    va_u1, va_v1 = build_pairs_array(val_seqs, w2i, window=1)
    u_q, v_q, b_q, fwd_scale = train_forward_model(len(top_words), tr_u1, tr_v1, va_u1, va_v1, device)

    # Wider context pairs (window=4) for 64-dim Semantic Topic Embeddings
    tr_u4, tr_v4 = build_pairs_array(train_seqs, w2i, window=4)
    va_u4, va_v4 = build_pairs_array(val_seqs, w2i, window=4)
    topic_q, topic_scale = train_topic_embeddings(len(top_words), tr_u4, tr_v4, va_u4, va_v4, device)

    print(f"[4/4] Saving quantized weights ({args.profile})...")
    np.savez_compressed(
        fwd_out,
        words=np.array(top_words, dtype=object),
        u_q=u_q,
        v_q=v_q,
        b_q=b_q,
        scale=np.float32(fwd_scale),
    )
    np.savez_compressed(
        topic_out,
        words=np.array(top_words, dtype=object),
        emb_q=topic_q,
        scale=np.float32(topic_scale),
    )
    print(f"Done! Saved {fwd_out.name} and {topic_out.name}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
