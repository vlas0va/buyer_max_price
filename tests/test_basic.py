"""Проверки на синтетических примерах (без данных задачи): python -m pytest -q"""
import io
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from candidates import extract_candidates  # noqa: E402
from data import gold_spans, postprocess_answer  # noqa: E402
from metric import best_threshold, macro_f1  # noqa: E402
from values import parse_value  # noqa: E402


def texts(*msgs, side=False):
    return {c.text for c in extract_candidates([{"side": side, "text": m} for m in msgs])}


def test_metric_example_from_statement():
    # пример из условия: Товары, эталон / ответ
    df = pd.DataFrame({
        "vertical": ["Goods"] * 5,
        "target": ["13 тысяч", "NONE", "8.5к", "шесть сотен", "NONE"],
        "pred": ["13 тысяч", "1 лям", "8к", "NONE", "NONE"],
    })
    score, per = macro_f1(df)
    assert abs(per["Goods"] - 1 / 3) < 1e-9


def test_candidates_keep_written_form():
    assert "12,5к" in texts("За 12,5к заберу")
    assert "13 тысяч" in texts("Ну максимум 13 тысяч.")
    assert "1 500 000" in texts("Готов за 1 500 000 сегодня")
    assert "65 тыс" in texts("Рассмотрю 60-65 тыс")            # диапазон -> верхняя граница с единицей
    assert "миллион" in texts("За миллион отдадите?")
    assert "5000₽" in texts("Могу предложить 5000₽?")


def test_masks_emoji_escapes_and_placeholders():
    t = texts("\\uD83E\\uDD1D100 ?", "мой номер <PHONE-#3>")
    assert "100" in t
    assert not any(x in t for x in ("83", "1", "3"))


def test_seller_messages_ignored():
    assert texts("За 14 отдам", side=True) == set()


def test_gold_span_respects_number_boundaries():
    msgs = [{"side": False, "text": "Было 1500, давайте 500"}]
    spans = gold_spans(msgs, "500")
    assert spans == [(0, 19, 22)]


def test_postprocess():
    assert postprocess_answer(" 13 тысяч? ") == "13 тысяч"


def test_values():
    assert parse_value("12,5к") == 12500
    assert parse_value("1.5 млн") == 1.5e6
    assert parse_value("2 500 000") == 2.5e6
    assert parse_value("1 млн 200") == 1.2e6


def test_threshold_picks_separating_value():
    prob = [0.9, 0.8, 0.3, 0.2]
    correct = [True, True, False, False]
    has_true = [True, True, False, False]
    th, f1 = best_threshold(prob, correct, has_true)
    assert 0.3 < th <= 0.8 and f1 == 1.0


def test_csv_roundtrip_with_comma_and_leading_zero():
    ans = pd.DataFrame({"chat_id": ["007", "012"], "target_price": ["13 тысяч", "12,5к"]})
    buf = io.StringIO()
    ans.to_csv(buf, index=False)
    assert '"12,5к"' in buf.getvalue()
    back = pd.read_csv(io.StringIO(buf.getvalue()), dtype=str, keep_default_na=False)
    assert back["chat_id"].tolist() == ["007", "012"] and back["target_price"].tolist() == ["13 тысяч", "12,5к"]
