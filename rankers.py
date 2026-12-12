"""Классификаторы кандидатов и их бленд.

lgb_binary  LightGBM, "кандидат совпадает с эталоном / нет"
catboost    CatBoostClassifier, Logloss

Вероятность лучшего кандидата диалога сравнивается с порогом вертикали: выше - цена,
ниже - NONE. Поэтому нужны вероятности, а не ранги (как в RRF), и бленд - взвешенное
среднее вероятностей; вес подбирается на OOF.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import config as C

CAT_FEATURES = ["vert", "kind_id", "unit_class", "prev_char", "next_char"]
LGB_BINARY = dict(objective="binary", metric="binary_logloss", learning_rate=0.03, num_leaves=31,
                  min_data_in_leaf=30, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l2=3.0, verbose=-1, seed=0)
CATBOOST = dict(loss_function="Logloss", learning_rate=0.05, depth=6, l2_leaf_reg=3, random_seed=1)
MAX_ITER = 5000
EARLY_STOP = 200


class Model:
    def __init__(self, name, model, n_iter):
        self.name, self.model, self.n_iter = name, model, n_iter

    def predict(self, X):
        if self.name == "lgb_binary":
            return self.model.predict(X, num_iteration=self.n_iter)
        return self.model.predict_proba(X)[:, 1]

    def save(self, dir_):
        os.makedirs(dir_, exist_ok=True)
        if self.name == "lgb_binary":
            fname = "lgb_binary.txt"
            self.model.save_model(os.path.join(dir_, fname), num_iteration=self.n_iter)
        else:
            fname = "catboost.cbm"
            self.model.save_model(os.path.join(dir_, fname))
        return fname

    @staticmethod
    def load(name, path):
        if name == "lgb_binary":
            import lightgbm as lgb
            m = lgb.Booster(model_file=path)
            return Model(name, m, m.current_iteration())
        from catboost import CatBoostClassifier
        m = CatBoostClassifier()
        m.load_model(path)
        return Model(name, m, m.tree_count_)


def available_models():
    out = []
    for name in C.RANKER_MODELS:
        try:
            __import__("lightgbm" if name == "lgb_binary" else "catboost")
            out.append(name)
        except ImportError:
            print(f"  {name}: библиотека не установлена, пропуск")
    return out


def train_one(name, Xtr, ytr, feats, Xva=None, yva=None, n_iter=None) -> Model:
    cats = [c for c in CAT_FEATURES if c in feats]
    if name == "lgb_binary":
        import lightgbm as lgb
        dtr = lgb.Dataset(Xtr[feats], label=ytr, categorical_feature=cats, free_raw_data=False)
        if Xva is not None and n_iter is None:
            dva = lgb.Dataset(Xva[feats], label=yva, categorical_feature=cats, reference=dtr)
            m = lgb.train(LGB_BINARY, dtr, MAX_ITER, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
            return Model(name, m, m.best_iteration or m.current_iteration())
        m = lgb.train(LGB_BINARY, dtr, n_iter or 1000)
        return Model(name, m, m.current_iteration())
    from catboost import CatBoostClassifier, Pool
    Xtr_c = Xtr[feats].copy()
    for c in cats:
        Xtr_c[c] = Xtr_c[c].fillna(-1).astype(int)
    ptr = Pool(Xtr_c, ytr, cat_features=cats)
    params = dict(CATBOOST, task_type=C.CATBOOST_TASK_TYPE, verbose=0, allow_writing_files=False)
    if Xva is not None and n_iter is None:
        Xva_c = Xva[feats].copy()
        for c in cats:
            Xva_c[c] = Xva_c[c].fillna(-1).astype(int)
        m = CatBoostClassifier(iterations=MAX_ITER, od_type="Iter", od_wait=EARLY_STOP, use_best_model=True, **params)
        m.fit(ptr, eval_set=Pool(Xva_c, yva, cat_features=cats))
        return Model(name, m, m.get_best_iteration() + 1)
    m = CatBoostClassifier(iterations=n_iter or 1000, **params)
    m.fit(ptr)
    return Model(name, m, m.tree_count_)


def predict(model: Model, X, feats):
    Xc = X[feats]
    if model.name == "catboost":
        Xc = Xc.copy()
        for c in [c for c in CAT_FEATURES if c in feats]:
            Xc[c] = Xc[c].fillna(-1).astype(int)
    return model.predict(Xc)


def blend(preds: dict, weights: dict):
    tot = sum(weights.get(k, 0) for k in preds)
    return sum(weights.get(k, 0) * v for k, v in preds.items()) / max(tot, 1e-9)


def save_meta(dir_, meta):
    os.makedirs(dir_, exist_ok=True)
    with open(os.path.join(dir_, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def load_meta(dir_):
    with open(os.path.join(dir_, "meta.json"), encoding="utf-8") as f:
        return json.load(f)


def top_per_dialog(dialogs: pd.DataFrame, X: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    """Лучший кандидат на диалог по p; диалоги без кандидатов - text=None, prob=0."""
    t = X[["chat_id", "text"]].copy()
    t["prob"] = p
    t = t.sort_values("prob", ascending=False).drop_duplicates("chat_id")
    cols = [c for c in ["chat_id", "vertical", "target", "split", "fold"] if c in dialogs.columns]
    out = dialogs[cols].merge(t, on="chat_id", how="left")
    out["prob"] = out["prob"].fillna(0.0)
    return out
