"""Второй этап решения "цена или NONE" (07).

1. Модель-привратник на уровне диалога. Ранжировщик оценивает каждого кандидата отдельно, и решение
   "цена / NONE" сейчас - порог на вероятность лучшего. Привратник видит диалог целиком: лучший кандидат
   и все его признаки, отрыв от второго, сумму вероятностей, вероятность "цены нет" от каждой модели,
   длину диалога - и предсказывает, верен ли лучший кандидат. Учится вне фолда на OOF ранжировщика.

2. Поправка на сдвиг доли цен (label shift). Доля диалогов с ценой разная: в услугах 12.9% в train,
   7.9% в val, в тесте неизвестно. EM (Saerens et al., 2002) оценивает долю в новых данных по самим
   предсказаниям и пересчитывает вероятности под неё; затем порог выбирается так, чтобы максимизировать
   ожидаемый F1 = 2*sum(q)/(k + E[T]) прямо на этих данных.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C
from metric import apply_thresholds, fit_thresholds, macro_f1

GATE_PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=40,
                   feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                   verbose=-1, num_threads=0)
GATE_MAX_ROUNDS = 1200
GATE_CHECK_ROUNDS = (100, 200, 300, 400, 600, 800, 1200)


# ---------------------------------------------------------------- таблица диалогов
def dialog_table(dialogs: pd.DataFrame, X: pd.DataFrame, p: np.ndarray, feats: list[str]) -> pd.DataFrame:
    """По строке на диалог: признаки лучшего кандидата + сводка по всем кандидатам диалога.
    Диалоги без кандидатов остаются с p1 = NaN (для них ответ всегда NONE)."""
    t = X[["chat_id", "text"] + feats].copy()
    t["p"] = np.asarray(p)
    t = t.sort_values(["chat_id", "p"], ascending=[True, False], kind="mergesort")
    t["_rank"] = t.groupby("chat_id", sort=False).cumcount()
    agg = t.groupby("chat_id").agg(p_sum=("p", "sum"), n_cands=("p", "size"))
    p2 = t[t["_rank"] == 1].set_index("chat_id")["p"].rename("p2")
    top = t[t["_rank"] == 0].drop(columns="_rank").set_index("chat_id").rename(columns={"p": "p1"})
    top = top.drop(columns=[c for c in ("p_sum", "n_cands", "p2") if c in top.columns])
    top = top.join(agg).join(p2)
    top["p2"] = top["p2"].fillna(0.0)
    top["margin"] = top["p1"] - top["p2"]
    top["p1_share"] = top["p1"] / top["p_sum"].clip(lower=1e-6)

    cols = [c for c in ["chat_id", "vertical", "target", "split", "fold"] if c in dialogs.columns]
    d = dialogs[cols].copy()
    msgs = dialogs["messages"]
    d["dlg_n_msgs"] = msgs.map(len).values
    d["dlg_n_buyer_msgs"] = msgs.map(lambda ms: sum(1 for m in ms if not m.get("side"))).values
    d["dlg_vert_id"] = d["vertical"].map({v: i for i, v in enumerate(C.VERTICALS)}).fillna(-1)
    out = d.merge(top.reset_index(), on="chat_id", how="left")
    if "target" in out:
        out["correct"] = ((out["text"] == out["target"]) & (out["target"] != "NONE")).astype(int)
        out["has_price"] = (out["target"] != "NONE").astype(int)
    return out


def gate_features(feats: list[str]) -> list[str]:
    extra = ["p1", "p2", "margin", "p_sum", "n_cands", "p1_share", "dlg_n_msgs", "dlg_n_buyer_msgs", "dlg_vert_id"]
    return extra + [f for f in feats if f not in extra]


# ---------------------------------------------------------------- привратник
def gate_oof(D: pd.DataFrame, gfeats: list[str]) -> tuple[np.ndarray, int, dict]:
    """OOF-вероятность "лучший кандидат верен" по фолдам D['fold']. Число деревьев выбирается
    по OOF log loss (не по F1: он шумнее). Возвращает (вероятности, число деревьев, log loss по числам)."""
    import lightgbm as lgb
    has = D["p1"].notna().values
    y = D["correct"].values
    preds = {r: np.full(len(D), np.nan) for r in GATE_CHECK_ROUNDS}
    for k in sorted(D.loc[has, "fold"].unique()):
        tr = has & (D["fold"].values != k)
        va = has & (D["fold"].values == k)
        m = lgb.train(dict(GATE_PARAMS, seed=C.SEED), lgb.Dataset(D.loc[tr, gfeats], y[tr]), GATE_MAX_ROUNDS)
        for r in GATE_CHECK_ROUNDS:
            preds[r][va] = m.predict(D.loc[va, gfeats], num_iteration=r)
    eps = 1e-6
    losses = {}
    for r, pr in preds.items():
        q = np.clip(pr[has], eps, 1 - eps)
        losses[r] = float(-np.mean(y[has] * np.log(q) + (1 - y[has]) * np.log(1 - q)))
    best = min(losses, key=losses.get)
    g = np.where(has, preds[best], 0.0)
    return g, best, losses


def gate_fit_predict(D: pd.DataFrame, Dt: pd.DataFrame, gfeats: list[str], n_rounds: int) -> np.ndarray:
    import lightgbm as lgb
    has = D["p1"].notna().values
    m = lgb.train(dict(GATE_PARAMS, seed=C.SEED), lgb.Dataset(D.loc[has, gfeats], D.loc[has, "correct"].values),
                  n_rounds)
    has_t = Dt["p1"].notna().values
    g = np.zeros(len(Dt))
    g[has_t] = m.predict(Dt.loc[has_t, gfeats])
    return g


# ---------------------------------------------------------------- ранжировщик: среднее фолд-моделей на тесте
def cv_ranker_predict(Xo: pd.DataFrame, Xt: pd.DataFrame, feats: list[str], fold_of: dict,
                      models: list[str], weights: dict) -> tuple[np.ndarray, np.ndarray]:
    """Те же фолд-модели ранжировщика, что дали OOF в 04 (те же признаки, ранняя остановка по фолду),
    но на тест - среднее 5 моделей вместо одной дообученной на всём. Вероятности теста тогда в той же
    шкале, что OOF, по которым подбирались пороги. Возвращает (OOF заново, тест)."""
    from rankers import blend, predict, train_one
    folds = Xo["chat_id"].map(fold_of).values
    ks = sorted(set(folds))
    oof = {m: np.zeros(len(Xo)) for m in models}
    tst = {m: np.zeros(len(Xt)) for m in models}
    for m in models:
        for k in ks:
            tr, va = folds != k, folds == k
            mdl = train_one(m, Xo[tr], Xo.loc[tr, "label"], feats, Xo[va], Xo.loc[va, "label"])
            oof[m][va] = predict(mdl, Xo[va], feats)
            tst[m] += predict(mdl, Xt, feats) / len(ks)
    return blend(oof, weights), blend(tst, weights)


# ---------------------------------------------------------------- решения
def as_dlg(D: pd.DataFrame, prob: np.ndarray) -> pd.DataFrame:
    """Формат metric.fit_thresholds / apply_thresholds: text, prob, vertical, target."""
    cols = [c for c in ["chat_id", "vertical", "target", "split", "text"] if c in D.columns]
    out = D[cols].copy()
    out["prob"] = np.where(D["p1"].notna(), prob, 0.0)
    return out


def fixed_predict(src: pd.DataFrame, tgt: pd.DataFrame, n_boot=None) -> tuple[pd.Series, dict]:
    th = fit_thresholds(src, n_boot=n_boot)
    return apply_thresholds(tgt, th), th


def _em_prior(p: np.ndarray, pi_s: float, n_iter: int = 200, max_ratio: float = 2.5) -> tuple[float, np.ndarray]:
    """EM Saerens: доля положительных в новых данных и вероятности, пересчитанные под неё.
    Доля ограничена [pi_s / max_ratio, pi_s * max_ratio]: на малых выборках EM может уйти в 0."""
    pi_s = float(np.clip(pi_s, 1e-4, 1 - 1e-4))
    lo, hi = pi_s / max_ratio, min(0.999, pi_s * max_ratio)
    pi_t, q = pi_s, p
    for _ in range(n_iter):
        w1, w0 = pi_t / pi_s, (1 - pi_t) / (1 - pi_s)
        q = w1 * p / np.maximum(w1 * p + w0 * (1 - p), 1e-12)
        new = float(np.clip(q.mean(), lo, hi))
        if abs(new - pi_t) < 1e-7:
            break
        pi_t = new
    w1, w0 = pi_t / pi_s, (1 - pi_t) / (1 - pi_s)
    q = w1 * p / np.maximum(w1 * p + w0 * (1 - p), 1e-12)
    return pi_t, q


def shift_predict(src: pd.DataFrame, tgt: pd.DataFrame, use_em: bool = True) -> tuple[pd.Series, pd.DataFrame]:
    """Решение на tgt без его разметки. По каждой вертикали:
    1) калибровка вероятности (изотоническая регрессия на src: prob -> "лучший кандидат верен");
    2) EM: доля верных в tgt, вероятности пересчитываются под неё (если use_em);
    3) порог, максимизирующий ожидаемый F1 = 2*sum(q[:k]) / (k + E[T]) на tgt,
       E[T] - ожидаемое число цен: sum(q) / rho (rho - доля "лучший верен" среди диалогов с ценой в src)
       + цены в диалогах без кандидатов (их доля в src)."""
    from sklearn.isotonic import IsotonicRegression
    pred = pd.Series("NONE", index=tgt.index, dtype=object)
    info = []
    for v in C.VERTICALS:
        s = src[src["vertical"] == v]
        t = tgt[tgt["vertical"] == v]
        if s.empty or t.empty:
            continue
        s_c, t_c = s[s["text"].notna()], t[t["text"].notna()]
        y = ((s_c["text"] == s_c["target"]) & (s_c["target"] != "NONE")).astype(float).values
        iso = IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip").fit(s_c["prob"].values, y)
        p_src = iso.predict(s_c["prob"].values)
        p_tgt = iso.predict(t_c["prob"].values)
        pi_s = float(p_src.mean())
        pi_t, q = _em_prior(p_tgt, pi_s) if use_em else (float(p_tgt.mean()), p_tgt)
        has_s = s_c["target"] != "NONE"
        rho = float(y.sum() / max(has_s.sum(), 1))
        nocand_rate = float((s.loc[s["text"].isna(), "target"] != "NONE").mean()) if s["text"].isna().any() else 0.0
        e_true = q.sum() / max(rho, 1e-6) + nocand_rate * int(t["text"].isna().sum())
        order = np.argsort(-q)
        cs = np.cumsum(q[order])
        k = np.arange(1, len(q) + 1)
        ef1 = np.r_[0.0, 2 * cs / (k + e_true)]
        kb = int(np.argmax(ef1))
        thr = float(q[order][kb - 1]) if kb > 0 else 1.01
        take = q >= thr
        pred.loc[t_c.index[take]] = t_c["text"].values[take]
        info.append(dict(vertical=v, src_rate=round(float(s["target"].ne("NONE").mean()), 4),
                         pi_src=round(pi_s, 4), pi_tgt=round(pi_t, 4),
                         exp_prices=round(e_true, 1), predicted=int(take.sum()), exp_f1=round(float(ef1[kb]), 4)))
    return pred, pd.DataFrame(info)


def score(tgt: pd.DataFrame, pred: pd.Series) -> tuple[float, dict]:
    return macro_f1(tgt.assign(pred=pred.values))
