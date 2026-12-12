"""Лексические признаки поверх пула кандидатов (для 04).

1. lex_*   - логистическая регрессия по словам вокруг суммы: слова и пары слов слева
             и справа, начала слов, соседние реплики, следующая реплика продавца.
             Обучается по тем же фолдам, что и ранжировщик: для строк обучения - вне фолда.
2. comp_*  - "конкуренты" внутри диалога по оценке lex: насколько уверенно модель видит
             другие суммы выше / ниже / равные этой (с поправкой на масштаб "250" ~ "255000").
3. chat_p  - вероятность, что в диалоге вообще есть цена покупателя, по тексту всего чата.
4. fold_*  - сумма, приведённая к масштабу цены продавца (или самой большой суммы диалога)
             умножением на 1000^k: "250" рядом с "255 000" превращается в 250 000.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from candidates import mask_text

_TOKEN = re.compile(r"[а-яa-z]+|\d+|[^\w\s]", re.I)


def _tokens(text: str) -> list[str]:
    text = mask_text(text).replace("\x00", " ").lower().replace("ё", "е")
    out = []
    for t in _TOKEN.findall(text):
        out.append(f"#{min(len(t), 7)}" if t.isdigit() else t)
    return out


def _add(feats: dict, prefix: str, items):
    for it in items:
        feats[f"{prefix}={it}"] = 1.0


def _context(feats: dict, prefix: str, toks: list[str], ngrams: bool = True):
    _add(feats, prefix, toks)
    _add(feats, prefix + "s", (t[:5] for t in toks if len(t) >= 5))
    if ngrams:
        _add(feats, prefix + "2", (a + "_" + b for a, b in zip(toks, toks[1:])))


def candidate_dicts(row, pool_rows: pd.DataFrame) -> list[dict]:
    msgs = row.messages
    texts = [m.get("text") or "" for m in msgs]
    out = []
    for r in pool_rows.itertuples(index=False):
        mi, a, b = int(r.msg), int(r.start), int(r.end)
        msg = texts[mi]
        left = _tokens(msg[:a])[-12:]
        right = _tokens(msg[b:])[:12]
        f: dict = {}
        _context(f, "l", left)
        _context(f, "r", right)
        for j, t in enumerate(left[::-1][:3]):
            f[f"L{j}={t}"] = 1.0
        for j, t in enumerate(right[:3]):
            f[f"R{j}={t}"] = 1.0
        f["Lp=" + " ".join(left[-2:])] = 1.0
        f["Rp=" + " ".join(right[:2])] = 1.0
        if mi > 0:
            side = "s" if msgs[mi - 1].get("side") else "b"
            _context(f, "p" + side, _tokens(texts[mi - 1])[-10:], ngrams=False)
        nxt_s = next((texts[j] for j in range(mi + 1, min(mi + 5, len(msgs))) if msgs[j].get("side")), None)
        if nxt_s is not None:
            _context(f, "ns", _tokens(nxt_s)[:15])
        else:
            f["ns_none"] = 1.0
        nxt_b = next((texts[j] for j in range(mi + 1, len(msgs)) if not msgs[j].get("side")), None)
        if nxt_b is not None:
            _context(f, "nb", _tokens(nxt_b)[:8], ngrams=False)
        shape = re.sub(r"\d+", "9", r.text.lower())
        f["shape=" + shape] = 1.0
        f["vshape=" + row.vertical + "_" + shape] = 1.0
        f["kind=" + r.kind] = 1.0
        f["vert=" + row.vertical] = 1.0
        f["after=" + re.sub(r"\d", "9", msg[b:b + 3].lower())] = 1.0
        f["before=" + re.sub(r"\d", "9", msg[max(0, a - 3):a].lower())] = 1.0
        f["last_buyer_msg"] = float(not any(not m.get("side") for m in msgs[mi + 1:]))
        out.append(f)
    return out


def chat_text(row) -> str:
    words = []
    for m in row.messages:
        side = "s" if m.get("side") else "b"
        toks = [t[:6] for t in _tokens(m.get("text") or "")]
        words += [side + "=" + t for t in toks]
        words += [side + "=" + a + "_" + b for a, b in zip(toks, toks[1:])]
    words.append("vert=" + row.vertical)
    return " ".join(words)


# ---------------------------------------------------------------- масштаб суммы
def add_folded_values(X: pd.DataFrame) -> pd.DataFrame:
    """Сумма в масштабе опорной цены: цены продавца, а если её нет - самой большой суммы диалога."""
    vmax = X.groupby("chat_id")["value_log"].transform("max")
    ref = X["seller_max_log"].where(X["seller_max_log"].notna(), vmax)
    fold = X["value_log"] + 3 * np.round((ref - X["value_log"]) / 3)
    X["fold_log"] = fold
    X["fold_rel_ref"] = fold - ref
    X["fold_rel_max"] = fold - fold.groupby(X["chat_id"]).transform("max")
    X["fold_rank"] = fold.groupby(X["chat_id"]).rank(ascending=False, method="min")
    X["fold_is_max"] = (X["fold_rel_max"].abs() < 1e-9).astype(int)
    X["fold_shift"] = np.round((ref - X["value_log"]) / 3)
    return X


# ---------------------------------------------------------------- конкуренты в диалоге
def _competition(X: pd.DataFrame, score: np.ndarray, prefix: str) -> pd.DataFrame:
    n = len(X)
    cols = {k: np.full(n, -10.0) for k in ("hi_near", "hi_far", "lo_near", "lo_far", "same_val", "best_other")}
    margin = np.zeros(n)
    fold = X["fold_log"].values
    texts = X["text"].values
    for idx in X.groupby("chat_id", sort=False).indices.values():
        if len(idx) == 1:
            margin[idx] = score[idx]
            continue
        for k in idx:
            for j in idx:
                if j == k:
                    continue
                s = score[j]
                cols["best_other"][k] = max(cols["best_other"][k], s)
                if math.isnan(fold[k]) or math.isnan(fold[j]):
                    continue
                d = fold[j] - fold[k]
                if abs(d) < 1e-6:
                    key = "same_val" if texts[j] != texts[k] else None
                elif d > 0:
                    key = "hi_near" if d < 0.32 else "hi_far"
                else:
                    key = "lo_near" if d > -0.32 else "lo_far"
                if key:
                    cols[key][k] = max(cols[key][k], s)
            margin[k] = score[k] - cols["best_other"][k]
    for k, v in cols.items():
        X[f"{prefix}_{k}"] = v
    X[f"{prefix}_margin"] = margin
    return X


# ---------------------------------------------------------------- обучение вне фолда
def _oof_logreg(Xs, y, fit_idx, folds, apply_idx, C, kind="decision"):
    from sklearn.linear_model import LogisticRegression
    out = np.full(Xs.shape[0], np.nan)

    def model():
        return LogisticRegression(C=C, solver="liblinear", max_iter=300, random_state=0)

    for k in np.unique(folds[fit_idx]):
        tr = fit_idx[folds[fit_idx] != k]
        va = fit_idx[folds[fit_idx] == k]
        m = model().fit(Xs[tr], y[tr])
        out[va] = m.decision_function(Xs[va]) if kind == "decision" else m.predict_proba(Xs[va])[:, 1]
    if len(apply_idx):
        m = model().fit(Xs[fit_idx], y[fit_idx])
        out[apply_idx] = m.decision_function(Xs[apply_idx]) if kind == "decision" else m.predict_proba(Xs[apply_idx])[:, 1]
    return out


def add_lexical_features(allX: pd.DataFrame, dialogs: pd.DataFrame, dialog_folds: dict) -> pd.DataFrame:
    """allX: пул (обучение + тест) с колонками label, cvfold, _is_fit, признаками features.py.
    dialogs: все диалоги (обучение + тест) с messages, vertical, target; dialog_folds: chat_id -> фолд
    для диалогов обучения."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.feature_extraction.text import TfidfVectorizer

    allX = add_folded_values(allX)

    # 1. кандидаты: разреженные признаки слов
    by_id = dict(zip(dialogs["chat_id"], dialogs.itertuples(index=False)))
    dicts = [None] * len(allX)
    for cid, idx in allX.groupby("chat_id", sort=False).indices.items():
        for i, d in zip(idx, candidate_dicts(by_id[cid], allX.iloc[idx])):
            dicts[i] = d
    vec = DictVectorizer(dtype=np.float32)
    Xs = vec.fit_transform(dicts).tocsr()
    keep = np.asarray((Xs > 0).sum(axis=0)).ravel() >= 3
    Xs = Xs[:, keep]
    y = allX["label"].values.astype(int)
    fit = allX["_is_fit"].values.astype(bool)
    folds = allX["cvfold"].values
    lex = _oof_logreg(Xs, y, np.nonzero(fit)[0], folds, np.nonzero(~fit)[0], C=0.5)
    allX["lex_logit"] = lex
    allX["lex_rank"] = allX.groupby("chat_id")["lex_logit"].rank(ascending=False, method="first")
    allX = _competition(allX, lex, "comp")
    print(f"  lex: {Xs.shape[1]} слов-признаков, {len(allX)} кандидатов")

    # 2. диалог: есть ли цена вообще
    d = dialogs.copy()
    d["has"] = (d["target"].fillna("NONE") != "NONE").astype(int)
    d["fold"] = d["chat_id"].map(dialog_folds)
    tf = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, min_df=2,
                         sublinear_tf=True, dtype=np.float32)
    T = tf.fit_transform(chat_text(r) for r in d.itertuples(index=False))
    fit_d = d["fold"].notna().values
    folds_d = d["fold"].fillna(-1).astype(int).values
    chat_p = _oof_logreg(T, d["has"].values, np.nonzero(fit_d)[0], folds_d, np.nonzero(~fit_d)[0], C=4.0,
                         kind="proba")
    try:
        from sklearn.metrics import roc_auc_score
        print(f"  chat_p: ROC-AUC вне фолда = {roc_auc_score(d['has'].values[fit_d], chat_p[fit_d]):.4f}")
    except Exception:  # noqa: BLE001
        pass
    allX["chat_p"] = allX["chat_id"].map(dict(zip(d["chat_id"], chat_p)))
    allX["chat_logit"] = np.log(allX["chat_p"].clip(1e-6, 1 - 1e-6) / (1 - allX["chat_p"].clip(1e-6, 1 - 1e-6)))
    return allX
