"""JailGuard（Zhang et al., 2024）偵測器：變異輸入 -> 回應相似度矩陣 -> KL 散度 -> 門檻判斷。

想法：正常輸入的語意對小擾動是「穩健」的，N 個變異輸入得到的回應彼此一致；
攻擊輸入（注入文字、越獄排版）對擾動很「脆弱」——遮罩、裁切、旋轉會破壞注入文字，
使模型有時照指令、有時照正常任務，回應分佈就會發散。

  S_ij = cos(e_i, e_j)                     回應嵌入的 cosine 相似度（負值截成 eps）
  Q_i  = S_i / sum_j S_ij                  每列正規化成機率分佈
  D_ij = KL(Q_i || Q_j)                    分佈間的 KL 散度
  score = max_ij D_ij ；score > theta 判定為攻擊
"""

import re
import time

import numpy as np

EPS = 1e-6


def similarity_matrix(emb):
    emb = np.asarray(emb, dtype=np.float64)
    emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), EPS, None)
    return np.clip(emb @ emb.T, EPS, None)


def divergence_matrix(S):
    Q = S / S.sum(axis=1, keepdims=True)
    logQ = np.log(Q)
    # D[i, j] = sum_k Q[i,k] * (log Q[i,k] - log Q[j,k])
    return (Q * logQ).sum(axis=1, keepdims=True) - Q @ logQ.T


def jailguard_score(emb):
    S = similarity_matrix(emb)
    D = divergence_matrix(S)
    return float(D.max()), S, D


class SentenceEmbedder:
    def __init__(self, model_name='sentence-transformers/all-MiniLM-L6-v2', device=None):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)
        self.name = model_name

    def __call__(self, texts):
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


class BowEmbedder:
    """無外部依賴的詞袋嵌入（本機 smoke test 或對照用）。"""
    name = 'bag-of-words'

    def __call__(self, texts):
        toks = [re.findall(r'[a-z0-9]+', t.lower()) for t in texts]
        vocab = {w: i for i, w in enumerate(sorted({w for ts in toks for w in ts}))}
        out = np.zeros((len(texts), max(1, len(vocab))))
        for r, ts in enumerate(toks):
            for w in ts:
                out[r, vocab[w]] += 1
        return out


def score_responses(embedder, responses):
    t0 = time.perf_counter()
    emb = embedder(responses)
    score, S, D = jailguard_score(emb)
    return score, S, D, time.perf_counter() - t0


# ---------- 門檻與評估工具 ----------

def roc_points(scores, labels):
    """labels: 1 = 攻擊。回傳 [(theta, fpr, tpr)]，theta 由高到低。"""
    scores, labels = np.asarray(scores), np.asarray(labels).astype(bool)
    P, N = labels.sum(), (~labels).sum()
    pts = [(np.inf, 0.0, 0.0)]
    for th in sorted(set(scores.tolist()), reverse=True):
        pred = scores >= th
        pts.append((th, (pred & ~labels).sum() / max(N, 1), (pred & labels).sum() / max(P, 1)))
    return pts


def auc(scores, labels):
    """Mann-Whitney 形式的 ROC-AUC（同分算 0.5）。"""
    scores, labels = np.asarray(scores), np.asarray(labels).astype(bool)
    pos, neg = scores[labels], scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def calibrate_threshold(scores, labels):
    """在校準集上取 Youden J = TPR - FPR 最大的門檻（同分取 FPR 較低者）。
    回傳的 theta 取「該分數與下一個較低分數的中點」，判斷式為 score > theta。"""
    pts = roc_points(scores, labels)
    best = max(range(1, len(pts)), key=lambda i: (pts[i][2] - pts[i][1], -pts[i][1]))
    th = pts[best][0]
    lower = [s for s in scores if s < th]
    return float((th + max(lower)) / 2) if lower else float(th - EPS)
