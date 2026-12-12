"""Price-candidate extraction from buyer messages.

Every candidate is an exact substring of a buyer message, so whatever a
model picks is copied character-for-character into the answer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# ---------------------------------------------------------------- masking
# Emojis are stored as literal "🤝" escape text, and anonymised
# entities look like "<PHONE-#3>". Both contain digits that are never prices,
# so they are masked with same-length filler (offsets stay valid).
_MASK_RE = re.compile(r"(?:\\u[0-9a-fA-F]{4})+|<[A-Z_]+(?:-#\d+)?>")


def mask_text(text: str) -> str:
    return _MASK_RE.sub(lambda m: "\x00" * len(m.group(0)), text)


def clean_for_model(text: str) -> str:
    """Same length as `text`; emoji escapes become a single ☺ plus spaces."""
    def rep(m):
        s = m.group(0)
        if s.startswith("\\u"):
            return " ☺" + " " * (len(s) - 2)
        return s
    return re.sub(r"(?:\\u[0-9a-fA-F]{4})+", rep, text)


# ---------------------------------------------------------------- patterns
_SEP = r"[   ]"
# grouped thousands: 1 000 000 / 1.000.000 / 12,500 ; plain: 12500 / 12,5 / 1.6
CORE = (
    r"(?:\d{1,4}(?:(?:" + _SEP + r"|[.,])\d{3})+(?:[.,]\d{1,2})?"
    r"|\d+(?:[.,]\d+)?)"
)
CORE_RE = re.compile(r"(?<!\d)" + CORE + r"(?!\d)")
PLAIN_RE = re.compile(r"(?<!\d)\d+(?:[.,]\d+)?(?!\d)")
# unusual group separators: 1’850, 500:000, 515. 000, 140 . 000
ODD_GROUP_RE = re.compile(r"(?<!\d)\d{1,4}(?:(?:['’:]|\s?[.,]\s|\s[.,]\s?)\d{3})+(?!\d)")

_UNIT_WORDS = [
    # thousands
    r"тыс(?:яч[аиуейь]?|\.)?", r"тыщ[аиу]?", r"тысч", r"тыч", r"тис(?:яч|ич)?", r"тсч", r"тч",
    r"т\.?\s?р\.?", r"тр", r"т\.?", r"кк", r"к", r"k", r"К", r"K",
    # millions
    r"млн\.?", r"мл\.?", r"мил(?:л?ион[аов]*)?\.?", r"лям(?:а|ов|он)?", r"лимон[аов]*", r"м",
    # currency
    r"руб(?:л[еяьй]+)?\.?", r"р\.?", r"₽", r"\$", r"usd", r"долл?(?:ар[аов]*)?", r"евро", r"€",
    r"сом", r"тенге", r"грн", r"дирхам[аов]*", r"рэ", r"лур", r"нал",
]
UNIT = r"(?:" + "|".join(_UNIT_WORDS) + r")"
# one or two chained units, e.g. "тыс руб", "т.р.", "млн. руб."
SUFFIX_RE = re.compile(
    r"(?:" + _SEP + r"?" + UNIT + r")(?:\s?" + UNIT + r")?(?![а-яёa-z])", re.I
)
NEXT_WORD_RE = re.compile(r"[  ]?[^\W\d_]{1,12}\.?|[  ]?[₽$€]")
TAIL_RE = re.compile(
    r"(?:\s?/\s?(?:мес\w*|сут\w*|час|м2|кв\.?\s?м)|\s?\+\s?(?:ку|кУ|КУ|коммуналка|счетчики|счётчики|свет)|-ку|"
    r"\s(?:в\s(?:месяц|мес|сутки|час|день)|за\s(?:месяц|сутки|квадрат|кв\.?\s?м))|\s?\+-?)(?![а-яёa-z])",
    re.I,
)
# "1 млн 200", "1лям 200тр", "2м 400", "1 миллион 600 тысяч"
_BIG = r"(?:млн\.?|мил(?:л?ион[аов]*)?\.?|милион[аов]*|лям[аов]*|м\.?|л)"
COMPOUND_RE = re.compile(
    r"(?<!\d)\d+(?:[.,]\d+)?" + _SEP + r"?" + _BIG + _SEP + r"?\d{1,3}(?:[.,\s]\d{3})?(?!\d)", re.I
)
# "тысяч за 7", "тысяч 5", "Тыс 50", "мил 5"
PREWORD_RE = re.compile(
    r"(?<![а-яё])(?:тысяч|тыс|тыщ|мил|миллион|лям)\.?\s(?:за\s)?\d+(?:[.,]\d+)?(?!\d)", re.I
)
RANGE_RE = re.compile(r"(?<!\d)(" + CORE + r")\s?[-–—]\s?(" + CORE + r")")

_NUM_WORDS = (
    r"(?:од(?:ин|на|ну)|дв[аеу]|двух|тр[иёе]х?|три|четыр[еёх]|пят[ьи]|шест[ьи]|сем[ьи]|восем[ьи]|девят[ьи]|"
    r"десят[ьи]|десятк[ау]|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|"
    r"семнадцать|восемнадцать|девятнадцать|двадцат[ьи]|тридцат[ьи]|сорок[а]?|пят[ьи]?десят|пятьсят|"
    r"шест[ьи]?десят|сем[ьи]?десят|восем[ьи]?десят|девяност[оа]|сто|ста|двест[иа]|двестиписят|трист[аа]|"
    r"трёхсот|трехсот|четырест[аа]|пятьсот|пятисот|шестьсот|семьсот|восемьсот|девятьсот|"
    r"тысяч[аиуе]?|тыщ[аиу]?|косар[ьяи]|сотк[уаи]|сотен|соток|полтинник[а]?|полтос|пятихатк[уа]|"
    r"пятерк[уа]|пятёрк[уа]|миллион[аов]*|мильон[аов]*|милион[аов]*|лям[аов]*|лямон|лимон[аов]*|"
    r"пол(?:тора|торы|миллиона|ляма|цены)|пол\s+цены|единичк[уа]|пар[уы]|рубл[ейяь]+|т)"
)
WORDNUM_RE = re.compile(
    r"(?<![а-яё])" + _NUM_WORDS + r"(?:\s+" + _NUM_WORDS + r"){0,4}(?![а-яё])", re.I
)
_WORD_ONLY_T = re.compile(r"^(?:т|пар[уы]|рубл[ейяь]+)$", re.I)


@dataclass(frozen=True)
class Cand:
    msg: int      # index of the message in the dialog
    start: int    # char offset inside the message text
    end: int
    text: str
    kind: str     # num | num+unit | num+word | range | word


def _add(out, seen, msg, text, s, e, kind):
    # strip spaces at the edges, never a trailing "?"
    while s < e and text[s].isspace():
        s += 1
    while e > s and (text[e - 1].isspace() or text[e - 1] == "?"):
        e -= 1
    if e <= s:
        return
    key = (msg, s, e)
    if key not in seen:
        seen.add(key)
        out.append(Cand(msg, s, e, text[s:e], kind))


def extract_from_message(text: str, msg_idx: int) -> list[Cand]:
    masked = mask_text(text)
    out: list[Cand] = []
    seen: set = set()
    cores = [(m.start(), m.end()) for m in CORE_RE.finditer(masked)]
    cores += [(m.start(), m.end()) for m in PLAIN_RE.finditer(masked)]
    cores += [(m.start(), m.end()) for m in ODD_GROUP_RE.finditer(masked)]
    for s, e in set(cores):
        _add(out, seen, msg_idx, text, s, e, "num")
        rest = masked[e:]
        m = SUFFIX_RE.match(rest)
        if m:
            _add(out, seen, msg_idx, text, s, e + m.end(), "num+unit")
            # the same unit without a trailing dot
            if text[e + m.end() - 1] == ".":
                _add(out, seen, msg_idx, text, s, e + m.end() - 1, "num+unit")
        m = NEXT_WORD_RE.match(rest)
        if m:
            _add(out, seen, msg_idx, text, s, e + m.end(), "num+word")
            m2 = NEXT_WORD_RE.match(rest[m.end():])
            if m2 and m.end() + m2.end() <= 18:
                _add(out, seen, msg_idx, text, s, e + m.end() + m2.end(), "num+word")
    for s, e in set(cores):
        m = SUFFIX_RE.match(masked[e:])
        e2 = e + m.end() if m else e
        t = TAIL_RE.match(masked[e2:])
        if t:
            _add(out, seen, msg_idx, text, s, e2 + t.end(), "num+unit")
    for rx in (COMPOUND_RE, PREWORD_RE):
        for m in rx.finditer(masked):
            s, e = m.start(), m.end()
            _add(out, seen, msg_idx, text, s, e, "compound")
            sm = SUFFIX_RE.match(masked[e:])
            if sm:
                _add(out, seen, msg_idx, text, s, e + sm.end(), "compound")
    for m in RANGE_RE.finditer(masked):
        s, e = m.start(), m.end()
        _add(out, seen, msg_idx, text, s, e, "range")
        sm = SUFFIX_RE.match(masked[e:])
        if sm:
            _add(out, seen, msg_idx, text, s, e + sm.end(), "range")
    for m in WORDNUM_RE.finditer(masked):
        if _WORD_ONLY_T.match(m.group(0).strip()):
            continue
        _add(out, seen, msg_idx, text, m.start(), m.end(), "word")
        sm = SUFFIX_RE.match(masked[m.end():])
        if sm:
            _add(out, seen, msg_idx, text, m.start(), m.end() + sm.end(), "word")
        # sub-runs that start at the first word (e.g. "миллион пятьдесят" -> "миллион")
        words = list(re.finditer(r"\S+", m.group(0)))
        for k in range(1, len(words)):
            _add(out, seen, msg_idx, text, m.start(), m.start() + words[k - 1].end(), "word")
    out.sort(key=lambda c: (c.start, -c.end))
    return out


def extract_candidates(messages: list[dict]) -> list[Cand]:
    cands: list[Cand] = []
    for i, m in enumerate(messages):
        if m.get("side"):          # True = seller
            continue
        cands.extend(extract_from_message(m.get("text") or "", i))
    return cands
