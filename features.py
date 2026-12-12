"""Пул кандидатов и признаки пары (диалог, текст кандидата) для ранжировщика.

Кандидат - уникальный текст внутри диалога (одна и та же сумма может стоять в
нескольких репликах). Источники: regex-кандидаты + спаны span-моделей, которых
regex не нашёл.
"""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

import config as C
from candidates import SUFFIX_RE, extract_candidates, extract_from_message, mask_text
from values import parse_value

KINDS = ["num", "num+unit", "num+word", "range", "compound", "word", "qa"]
KIND_ID = {k: i for i, k in enumerate(KINDS)}
VERT_ID = {v: i for i, v in enumerate(C.VERTICALS)}


# ---------------------------------------------------------------- пул
def build_pool(df: pd.DataFrame, extra: pd.DataFrame | None = None) -> pd.DataFrame:
    """Строка = (chat_id, text) с первым и последним вхождением.
    extra - спаны моделей (chat_id, text, msg, start, end), добавляются с kind="qa"."""
    rows = []
    extra_by = {}
    if extra is not None and len(extra):
        for r in extra.itertuples(index=False):
            extra_by.setdefault(r.chat_id, []).append(r)
    for row in df.itertuples(index=False):
        occ = {}
        for c in extract_candidates(row.messages):
            occ.setdefault(c.text, []).append((c.msg, c.start, c.end, c.kind))
        for r in extra_by.get(row.chat_id, []):
            if r.text not in occ:
                occ[r.text] = [(int(r.msg), int(r.start), int(r.end), "qa")]
        for text, lst in occ.items():
            lst.sort()
            kinds = {k for *_, k in lst}
            kind = next((k for k in KINDS if k in kinds), "qa")
            f, l = lst[0], lst[-1]
            rows.append((row.chat_id, text, kind, f[0], f[1], f[2], l[0], len(lst)))
    return pd.DataFrame(rows, columns=["chat_id", "text", "kind", "msg", "start", "end", "last_msg", "n_occ"])


# ---------------------------------------------------------------- словари контекста
def _rx(p):
    return re.compile(p, re.I)


LEFT = {
    "l_za": _rx(r"(?:^|\s)(?:за|по)\s*$"),
    "l_do": _rx(r"(?:^|\s)до\s*$"),
    "l_max": _rx(r"макс|не больше|не более|потолок|край|предел|выше не|лимит"),
    "l_budget": _rx(r"бюджет|располага|наличи|на руках|имею|есть\s*$|насоби|наскреб|собрал|денег"),
    "l_offer": _rx(r"предлага|предлож|могу|готов|отдад|отдаш|отдай|уступ|прода|сдад|сдаш|возьм|забер|забир|"
                   r"рассмотр|договор|устро|соглас|давайте|давай|отдадите|купл|куплю|приеду|заплачу|оплач"),
    "l_discount": _rx(r"скидк|скин|скинь|сбавь|сбрось|дешевле на|минус|уступите на"),
    "l_delivery": _rx(r"доставк|достав|пересыл|отправ|сдэк|сдек|почт|такси|бензин"),
    "l_swap": _rx(r"обмен|доплат|доплач|плюс\s*$|\+\s*$|разниц"),
    "l_nonprice": _rx(r"год|пробег|км|размер|этаж|комнат|кв\.?\s?м|площад|объ[её]м|мощн|л\.с|номер|артикул|"
                      r"дом\s*$|кв\s*$|улиц|тел|\d\s*$"),
    "l_seller_price": _rx(r"стоит|цена|ценник|за сколько|сколько|просите|просишь|продаете за|у вас"),
    "l_neg": _rx(r"не\s*$|нет\s|не за\s*$"),
}
RIGHT = {
    "r_q": _rx(r"^\s*\?"),
    "r_offer": _rx(r"отдад|отдаш|уступ|прода|сдад|сдаш|возьм|забер|рассмотр|договор|устро|интерес|подойд|"
                   r"готов|могу|сможем|налич|сегодня|завтра|приед|заберу|куплю|и по рукам|пойд[её]т|норм"),
    "r_max": _rx(r"макс|край|не больше|потолок|предел|последн"),
    "r_nonprice": _rx(r"^\s*(?:км|год|г\.|лет|шт|кг|см|мм|л\.?\s?с|%|м2|кв|этаж|раз|дн|час|мин|л\b|литр|"
                      r"тонн|кубов|куб|сот|га|человек|чел|комн|ч\b|мес(?!т)|штук|метр|м\b)"),
    "r_period": _rx(r"^\s*(?:в|за|/)\s*(?:месяц|мес|сутки|час|день|ноч)"),
    "r_seller_resp": _rx(r"вы\s|ваш|у вас"),
}
REFUSE = _rx(r"\bнет\b|не могу|не отдам|неинтерес|не интерес|дешевле не|ниже не|не готов|мало|не продам|не уступ")
AGREE = _rx(r"\bда\b|давайте|хорошо|договорились|\bок\b|окей|согласен|согласна|по рукам|забирайте|приезжайте")
BUYER_TOO_EXPENSIVE = _rx(r"дорого|не потяну|не готов|подумаю|жаль|не подходит")
UNIT_CLASS = [
    (_rx(r"млн|мил|лям|лимон|миллион|кк|(?<![а-яё])[мл](?![а-яё])"), 2),
    (_rx(r"тыс|тыщ|тысч|тыч|тис|тсч|тч|т\.?\s?р|(?<![а-яё])т(?![а-яё])|(?<![а-яё])[кk](?![а-яё])"), 1),
    (_rx(r"руб|₽|(?<![а-яё])р(?![а-яё])|\$|€|usd|евро|долл"), 3),
]


def _char_class(ch):
    if not ch:
        return 0
    if ch.isspace():
        return 1
    if ch.isalpha():
        return 2
    if ch.isdigit():
        return 3
    if ch == "?":
        return 4
    if ch in ".,!":
        return 5
    return 6


def _unit_class(text):
    for rx, cl in UNIT_CLASS:
        if rx.search(re.sub(r"^[\d\s.,]+", "", text)):
            return cl
    return 4 if re.search(r"[а-яёa-z]", text, re.I) else 0


def _log(v):
    return math.log10(v) if v and v > 0 and not math.isnan(v) else np.nan


def _shape(text):
    return re.sub(r"\d+", "9", text.lower())


# ---------------------------------------------------------------- признаки
def dialog_features(row, pool_rows: pd.DataFrame) -> list[dict]:
    msgs = row.messages
    n_msgs = len(msgs)
    buyer_idx = [i for i, m in enumerate(msgs) if not m.get("side")]
    buyer_rank = {m: k for k, m in enumerate(buyer_idx)}
    texts = [m.get("text") or "" for m in msgs]

    # числа продавца
    seller_vals, seller_texts = [], []
    for i, m in enumerate(msgs):
        if m.get("side"):
            for c in extract_from_message(texts[i], i):
                if c.kind in ("num", "num+unit", "word", "compound"):
                    v = parse_value(c.text)
                    if not math.isnan(v):
                        seller_vals.append((i, v))
                    seller_texts.append(c.text)
    seller_last = seller_vals[-1][1] if seller_vals else np.nan
    seller_max = max((v for _, v in seller_vals), default=np.nan)
    seller_set = set(seller_texts)

    # значения кандидатов диалога
    vals = {r.text: parse_value(r.text) for r in pool_rows.itertuples(index=False)}
    finite = sorted({v for v in vals.values() if not math.isnan(v) and v > 0}, reverse=True)
    vmax = finite[0] if finite else np.nan
    vmin = finite[-1] if finite else np.nan
    starts_in_msg = {}
    for r in pool_rows.itertuples(index=False):
        starts_in_msg.setdefault(r.msg, set()).add(r.start)
    by_start = {}
    for r in pool_rows.itertuples(index=False):
        by_start.setdefault((r.msg, r.start), []).append(r.end)
    order = pool_rows.sort_values(["msg", "start"]).reset_index(drop=True)
    order_idx = {t: k for k, t in enumerate(order["text"])}

    out = []
    for r in pool_rows.itertuples(index=False):
        t, mi, a, b = r.text, int(r.msg), int(r.start), int(r.end)
        msg = texts[mi]
        left = mask_text(msg[max(0, a - 35):a])
        right = mask_text(msg[b:b + 35])
        v = vals[t]
        lv = _log(v)
        f = dict(
            vert=VERT_ID.get(row.vertical, -1), kind_id=KIND_ID.get(r.kind, 6),
            len_chars=len(t), n_digits=sum(ch.isdigit() for ch in t), n_words=len(t.split()),
            has_space=int(" " in t or " " in t), has_dot=int("." in t), has_comma=int("," in t),
            ends_dot=int(t.endswith(".")), starts_digit=int(t[:1].isdigit()), ends_digit=int(t[-1:].isdigit()),
            unit_class=_unit_class(t),
            unit_follows=int(bool(SUFFIX_RE.match(mask_text(msg[b:b + 12])))) if t[-1:].isdigit() else 0,
            prev_char=_char_class(msg[a - 1] if a > 0 else ""), next_char=_char_class(msg[b] if b < len(msg) else ""),
            is_longest_variant=int(b == max(by_start[(mi, a)])), n_variants=len(by_start[(mi, a)]),
            value_log=lv,
            value_rank=(finite.index(v) if v in finite else np.nan),
            value_rel_max=lv - _log(vmax) if finite else np.nan,
            value_rel_min=lv - _log(vmin) if finite else np.nan,
            is_max_value=int(bool(finite) and v == vmax), n_values=len(finite),
            seller_n=len(seller_vals), seller_last_log=_log(seller_last), seller_max_log=_log(seller_max),
            rel_seller_last=lv - _log(seller_last), rel_seller_max=lv - _log(seller_max),
            in_seller=int(t in seller_set),
            msg_idx=mi, msg_from_end=n_msgs - 1 - mi, n_msgs=n_msgs, n_buyer=len(buyer_idx),
            buyer_rank=buyer_rank.get(mi, -1), buyer_from_end=len(buyer_idx) - 1 - buyer_rank.get(mi, 0),
            last_msg_from_end=n_msgs - 1 - int(r.last_msg),
            pos_in_msg=a / max(1, len(msg)), msg_len=len(msg),
            msg_only_number=int(re.sub(r"[\s?!.,)(]+", "", msg) == re.sub(r"[\s?!.,)(]+", "", t)),
            n_cands_msg=len(starts_in_msg.get(mi, ())), cand_order=order_idx.get(t, -1),
            cand_order_end=len(order_idx) - 1 - order_idx.get(t, 0), n_cands_dialog=len(pool_rows),
            prev_is_seller=int(mi > 0 and bool(msgs[mi - 1].get("side"))),
            prev_seller_has_num=int(mi > 0 and bool(msgs[mi - 1].get("side")) and bool(re.search(r"\d", texts[mi - 1]))),
        )
        # ближайшая следующая реплика продавца и следующая реплика покупателя
        nxt_s = next((texts[j] for j in range(mi + 1, n_msgs) if msgs[j].get("side")), None)
        nxt_b = next((texts[j] for j in range(mi + 1, n_msgs) if not msgs[j].get("side")), None)
        f["seller_refuses"] = int(bool(nxt_s and REFUSE.search(nxt_s)))
        f["seller_agrees"] = int(bool(nxt_s and AGREE.search(nxt_s)))
        f["seller_replied"] = int(nxt_s is not None)
        f["buyer_later_expensive"] = int(bool(nxt_b and BUYER_TOO_EXPENSIVE.search(nxt_b)))
        f["buyer_later_has_num"] = int(bool(nxt_b and re.search(r"\d", mask_text(nxt_b))))
        for k, rx in LEFT.items():
            f[k] = int(bool(rx.search(left)))
        for k, rx in RIGHT.items():
            f[k] = int(bool(rx.search(right)))
        out.append(f)
    return out


def build_features(df: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame:
    """pool -> pool + признаки (порядок строк сохраняется)."""
    feats = []
    groups = dict(tuple(pool.groupby("chat_id", sort=False)))
    idx_order = []
    for row in df.itertuples(index=False):
        g = groups.get(row.chat_id)
        if g is None:
            continue
        feats += dialog_features(row, g)
        idx_order += list(g.index)
    F = pd.DataFrame(feats, index=idx_order)
    out = pool.join(F)
    out["shape"] = out["text"].map(_shape)
    return out


# ---------------------------------------------------------------- признаки моделей
def add_model_features(X: pd.DataFrame, name: str, spans: pd.DataFrame, null: pd.DataFrame,
                       prob_col="prob", null_col="null_prob", score_col="score") -> pd.DataFrame:
    """Вероятности текста от одной модели + относительные признаки внутри диалога."""
    cols = ["chat_id", "text", prob_col] + ([score_col] if score_col in spans.columns else [])
    m = spans[cols].rename(columns={prob_col: f"{name}_prob", score_col: f"{name}_score"})
    X = X.merge(m, on=["chat_id", "text"], how="left")
    X = X.merge(null[["chat_id", null_col]].rename(columns={null_col: f"{name}_null"}), on="chat_id", how="left")
    p = X[f"{name}_prob"].fillna(0.0)
    X[f"{name}_prob"] = p
    g = X.groupby("chat_id")[f"{name}_prob"]
    X[f"{name}_rank"] = g.rank(ascending=False, method="first")
    top = g.transform("max")
    X[f"{name}_is_top"] = (X[f"{name}_rank"] == 1).astype(int)
    second = g.transform(lambda s: s.nlargest(2).iloc[-1] if len(s) > 1 else 0.0)
    X[f"{name}_margin"] = np.where(X[f"{name}_is_top"] == 1, p - second, p - top)
    X[f"{name}_share"] = p / (1 - X[f"{name}_null"].fillna(0.0)).clip(lower=1e-6)
    # "самая высокая из правдоподобных": ранг значения среди кандидатов с p >= 0.05
    plaus = X["value_log"].where(p >= 0.05)
    X[f"{name}_plaus_valrank"] = plaus.groupby(X["chat_id"]).rank(ascending=False, method="min")
    X[f"{name}_plaus_n"] = (p >= 0.05).groupby(X["chat_id"]).transform("sum")
    return X


def add_shape_prior(X: pd.DataFrame, fit_mask: np.ndarray, fold: np.ndarray | None, alpha=20.0):
    """P(кандидат верный | форма текста), форма = цифры заменены на 9 ("12,5к" -> "9,9к").
    Для строк обучения считается вне фолда (без утечки метки), для теста - по всем."""
    y = X["label"].values if "label" in X else np.zeros(len(X))
    prior = np.full(len(X), np.nan)
    base = y[fit_mask].mean() if fit_mask.any() else 0.0
    shape = X["shape"].values

    def enc(train_idx, apply_idx):
        s = pd.DataFrame({"s": shape[train_idx], "y": y[train_idx]}).groupby("s")["y"].agg(["sum", "count"])
        rate = (s["sum"] + alpha * base) / (s["count"] + alpha)
        prior[apply_idx] = pd.Series(shape[apply_idx]).map(rate).fillna(base).values

    fit_idx = np.nonzero(fit_mask)[0]
    other = np.nonzero(~fit_mask)[0]
    if fold is not None:
        for k in np.unique(fold[fit_idx]):
            tr = fit_idx[fold[fit_idx] != k]
            ap = fit_idx[fold[fit_idx] == k]
            enc(tr, ap)
    if len(other):
        enc(fit_idx, other)
    X["shape_prior"] = prior
    return X
