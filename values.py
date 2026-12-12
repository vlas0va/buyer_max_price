"""Rough numeric value of a price string, used only as a feature.

"12,5к" -> 12500, "1.5 млн" -> 1.5e6, "2 500 000" -> 2.5e6, "миллион" -> 1e6.
Bare small numbers stay as written ("15" -> 15): the scale is ambiguous and the
ranker sees the vertical and the seller's numbers to resolve it.
"""
from __future__ import annotations

import math
import re

_MULT = [
    (re.compile(r"(млн|мил|миллион|милион|мильон|лям|лимон|кк|(?<![а-яё])[мл](?![а-яё]))", re.I), 1e6),
    (re.compile(r"(тыс|тыщ|тысч|тыч|тис|тсч|тч|(?<![а-яё])т\.?\s?р|(?<![а-яё])тр(?![а-яё])|"
                r"(?<![а-яё])т(?![а-яё])|(?<![а-яё])[кk](?![а-яёa-z])|косар)", re.I), 1e3),
]
_WORDS = {
    "один": 1, "одна": 1, "одну": 1, "два": 2, "две": 2, "двух": 2, "три": 3, "трех": 3, "трёх": 3,
    "четыре": 4, "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9, "десять": 10,
    "десятку": 10, "десятка": 10, "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50,
    "пятьсят": 50, "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
    "сто": 100, "сотку": 100, "сотка": 100, "двести": 200, "двестиписят": 250, "триста": 300,
    "трехсот": 300, "трёхсот": 300, "четыреста": 400, "пятьсот": 500, "шестьсот": 600,
    "семьсот": 700, "восемьсот": 800, "девятьсот": 900, "полтинник": 50, "пятихатку": 500,
    "полтора": 1.5, "полторы": 1.5, "тысячу": 1000, "тысяча": 1000, "косарь": 1000,
    "миллион": 1e6, "мильон": 1e6, "милион": 1e6, "лям": 1e6, "лямон": 1e6, "полмиллиона": 5e5,
}


def _parse_number(s: str) -> float | None:
    s = s.replace(" ", " ").replace(" ", " ").replace("’", "").replace("'", "")
    m = re.search(r"\d[\d .,:]*\d|\d", s)
    if not m:
        return None
    t = m.group(0).replace(":", "")
    t = re.sub(r"\s*([.,])\s*", r"\1", t)
    # groups of exactly 3 digits after separators -> thousands separators
    if re.fullmatch(r"\d{1,4}([ .,]\d{3})+", t):
        return float(re.sub(r"[ .,]", "", t))
    t = t.replace(" ", "")
    if re.fullmatch(r"\d+[.,]\d+", t):
        return float(t.replace(",", "."))
    t = re.sub(r"[.,]", "", t)
    return float(t) if t.isdigit() else None


def parse_value(text: str) -> float:
    """Value in the units written (rubles where a multiplier is present). NaN if unknown."""
    low = text.lower()
    num = _parse_number(low)
    if num is None:
        words = re.findall(r"[а-яё]+", low)
        tot, seen = 0.0, False
        for w in words:
            if w in _WORDS:
                v = _WORDS[w]
                if v >= 1000 and tot > 0:
                    tot *= v
                else:
                    tot += v
                seen = True
        return tot if seen else float("nan")
    rest = low[low.find(re.search(r"\d", low).group(0)):]
    for rx, mult in _MULT:
        if rx.search(rest):
            # "1 млн 200" -> 1.2e6 ; "2м 400" -> 2.4e6
            m = re.search(r"\d+(?:[.,]\d+)?\D{1,12}?(\d{1,3})(?!\d)", rest)
            if mult == 1e6 and m and re.search(r"(млн|мил|лям|м)", rest[: m.start(1)]):
                head = _parse_number(rest[: m.start(1)]) or 0
                return head * 1e6 + float(m.group(1)) * 1e3
            return num * mult
    return num


def log_value(text: str) -> float:
    v = parse_value(text)
    return math.log10(v) if v and v > 0 and not math.isnan(v) else float("nan")
