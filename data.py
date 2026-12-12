"""Загрузка диалогов, разбиение на фолды, текст диалога для моделей."""
from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd

import config as C
from candidates import clean_for_model, extract_candidates

BUYER, SELLER = "Покупатель", "Продавец"


def read_split(name: str) -> pd.DataFrame:
    path = os.path.join(C.DATA_DIR, f"{name}.csv")
    # dtype=str: chat_id вроде "007" должен остаться строкой; keep_default_na=False: "NONE"/"NA" - не пропуски
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    if C.SMOKE_ROWS:
        df = df.sample(min(C.SMOKE_ROWS, len(df)), random_state=0).reset_index(drop=True)
    df["split"] = name
    if "target" not in df.columns:
        df["target"] = None
    df["messages"] = [json.loads(p) for p in df["payload"]]
    return df.drop(columns=["payload"])


def load_labeled() -> pd.DataFrame:
    """train + val с колонкой fold (см. C.CV_MODE).

    В train 10 chat_id повторяются (тот же диалог), у 3 из них разная разметка:
    повторы удаляются, противоречивые диалоги выбрасываются (всё дальше индексируется по chat_id).
    """
    df = pd.concat([read_split("train"), read_split("val")], ignore_index=True)
    n_tgt = df.groupby("chat_id")["target"].transform("nunique")
    df = df[n_tgt == 1].drop_duplicates("chat_id").reset_index(drop=True)
    return assign_folds(df)


def load_test() -> pd.DataFrame:
    df = read_split("test")
    df["fold"] = -2
    return df


def assign_folds(df: pd.DataFrame) -> pd.DataFrame:
    """kfold: стратификация по (вертикаль, есть цена, файл), фолды 0..N-1.
    holdout: train -> -1 (только обучение), val -> 0 (единственный отложенный фолд)."""
    df = df.copy()
    if C.CV_MODE == "holdout":
        df["fold"] = np.where(df["split"] == "val", 0, -1)
        return df
    from sklearn.model_selection import StratifiedKFold
    strata = df["vertical"] + "_" + (df["target"] != "NONE").astype(str) + "_" + df["split"]
    skf = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED)
    df["fold"] = -1
    for k, (_, idx) in enumerate(skf.split(df, strata)):
        df.loc[df.index[idx], "fold"] = k
    return df


def eval_folds() -> list[int]:
    return [0] if C.CV_MODE == "holdout" else list(range(C.N_FOLDS))


# ---------------------------------------------------------------- текст диалога
def build_context(messages: list[dict], seller_max_chars: int = C.SELLER_MAX_CHARS):
    """Диалог одной строкой: "Покупатель: ...\\nПродавец: ...".

    Реплики покупателя копируются без изменения длины (эмодзи-эскейпы заменены
    символом той же длины), поэтому позиция в контексте = начало сегмента + позиция
    в сообщении. Возвращает (context, segments), segment = (msg_idx, is_buyer, start, end).
    """
    parts, segments, pos = [], [], 0
    for i, m in enumerate(messages):
        is_buyer = not m.get("side")
        text = m.get("text") or ""
        if is_buyer:
            body = clean_for_model(text)
        else:
            body = clean_for_model(text)
            if len(body) > seller_max_chars:
                body = body[:seller_max_chars] + "…"
        prefix = f"{BUYER if is_buyer else SELLER}: "
        start = pos + len(prefix)
        parts.append(prefix + body + "\n")
        segments.append((i, is_buyer, start, start + len(body)))
        pos += len(prefix) + len(body) + 1
    return "".join(parts), segments


def question_for(vertical: str) -> str:
    return f"Категория: {C.VERT_RU.get(vertical, vertical)}. Максимальная цена, которую назвал покупатель?"


# ---------------------------------------------------------------- разметка позиций ответа
_DIGIT = re.compile(r"\d")


def gold_spans(messages: list[dict], target: str | None, cands=None):
    """Позиции ответа в репликах покупателя: (msg_idx, start, end).

    Сначала совпадения среди кандидатов (у них корректные границы чисел: "500" не
    найдётся внутри "1500"), иначе поиск подстроки с проверкой, что по краям нет цифр.
    """
    if not target or target == "NONE":
        return []
    if cands is None:
        cands = extract_candidates(messages)
    spans = [(c.msg, c.start, c.end) for c in cands if c.text == target]
    if spans:
        return spans
    out = []
    for i, m in enumerate(messages):
        if m.get("side"):
            continue
        text = m.get("text") or ""
        s = text.find(target)
        while s >= 0:
            e = s + len(target)
            left_ok = s == 0 or not (_DIGIT.match(text[s - 1]) and _DIGIT.match(target[0]))
            right_ok = e == len(text) or not (_DIGIT.match(text[e]) and _DIGIT.match(target[-1]))
            if left_ok and right_ok:
                out.append((i, s, e))
            s = text.find(target, s + 1)
    return out


def postprocess_answer(text: str) -> str:
    """Правила формата из условия: без пробелов по краям и без завершающего '?'."""
    t = text.strip()
    while t.endswith("?"):
        t = t[:-1].rstrip()
    return t
