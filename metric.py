"""Метрика Stepik и подбор порогов "цена / NONE".

F1 по вертикали = 2C / (P + T): P - сколько раз вернули цену, T - сколько цен в эталоне,
C - сколько возвращённых цен посимвольно совпали. Итог - среднее по 4 вертикалям.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C


def f1_counts(pred: pd.Series, true: pd.Series):
    p = pred != "NONE"
    t = true != "NONE"
    c = p & t & (pred == true)
    return int(p.sum()), int(t.sum()), int(c.sum())


def macro_f1(df: pd.DataFrame, pred_col: str = "pred", true_col: str = "target") -> tuple[float, dict]:
    per = {}
    for v in C.VERTICALS:
        d = df[df["vertical"] == v]
        if d.empty:
            continue
        P, T, Cc = f1_counts(d[pred_col], d[true_col])
        per[v] = 2 * Cc / (P + T) if P + T else 0.0
    return (float(np.mean(list(per.values()))) if per else 0.0), per


def report(df: pd.DataFrame, pred_col: str = "pred", title: str = "") -> float:
    score, per = macro_f1(df, pred_col)
    parts = " ".join(f"{v[:5]}={per[v]:.4f}" for v in per)
    print(f"{title:<34} macro-F1={score:.4f} | {parts}")
    return score


# ---------------------------------------------------------------- пороги
def _f1_curve(prob, correct, n_true, grid):
    """F1 при пороге из grid: цена возвращается, если prob >= порога."""
    order = np.argsort(-prob)
    p_sorted, c_sorted = prob[order], np.cumsum(correct[order])
    k = np.searchsorted(-p_sorted, -grid, side="right")      # сколько prob >= g
    cc = np.where(k > 0, c_sorted[np.maximum(k - 1, 0)], 0)
    return np.where(k + n_true > 0, 2 * cc / np.maximum(k + n_true, 1), 0.0)


def best_threshold(prob, correct, has_true, n_boot: int = 0, seed: int = 0) -> tuple[float, float]:
    """prob - уверенность в лучшем кандидате диалога, correct - он совпал с эталоном,
    has_true - в эталоне есть цена. Возвращает (порог, F1 на этих данных)."""
    prob, correct, has_true = map(np.asarray, (prob, correct, has_true))
    grid = np.unique(np.concatenate([np.linspace(0, 1, 201), np.quantile(prob, np.linspace(0, 1, 101))]))
    curve = _f1_curve(prob, correct.astype(float), has_true.sum(), grid)
    if n_boot:
        rng = np.random.default_rng(seed)
        acc = np.zeros_like(curve)
        n = len(prob)
        for _ in range(n_boot):
            i = rng.integers(0, n, n)
            acc += _f1_curve(prob[i], correct[i].astype(float), has_true[i].sum(), grid)
        smooth = acc / n_boot
    else:
        smooth = curve
    j = int(np.argmax(smooth))
    return float(grid[j]), float(curve[j])


def fit_thresholds(dlg: pd.DataFrame, prob_col="prob", text_col="text", n_boot=None) -> dict:
    """Порог по каждой вертикали. dlg - по строке на диалог с лучшим кандидатом."""
    n_boot = C.THRESH_BOOTSTRAP if n_boot is None else n_boot
    th = {}
    for v in C.VERTICALS:
        d = dlg[dlg["vertical"] == v]
        if d.empty:
            th[v] = 0.5
            continue
        correct = (d[text_col].fillna("") == d["target"]).values & (d["target"] != "NONE").values
        th[v], _ = best_threshold(d[prob_col].fillna(0).values, correct, (d["target"] != "NONE").values, n_boot)
    return th


def apply_thresholds(dlg: pd.DataFrame, th: dict, prob_col="prob", text_col="text") -> pd.Series:
    thr = dlg["vertical"].map(th).fillna(0.5)
    ok = dlg[text_col].notna() & (dlg[prob_col].fillna(0) >= thr)
    return dlg[text_col].where(ok, "NONE")
