"""Параметры пайплайна. Общие для обучения (01-04) и предсказания (05).

SMOKE=1 в окружении - быстрый прогон всего пайплайна на нескольких сотнях диалогов
(1 эпоха, 2 фолда), чтобы проверить код до многочасового обучения. Качество в этом
режиме не имеет смысла.
"""
import os

# Загрузка моделей с Hugging Face: обычный HTTP вместо Xet CDN (Xet падал с "CAS Client Error").
# config импортируется в ноутбуках раньше transformers, поэтому настройка успевает примениться.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

DATA_DIR = "./data"           # train.csv, val.csv, test.csv
ART = "./artifacts"           # всё, что считается: пулы, OOF-предсказания, модели
WORK_DIR = f"{ART}/work"
ANSWER_PATH = "./answer.csv"
SEED = 42

VERTICALS = ["Goods", "Transport", "Realty", "Services"]
VERT_RU = {"Goods": "Товары", "Transport": "Транспорт", "Realty": "Недвижимость", "Services": "Услуги"}

# ---------------------------------------------------------------- валидация
# "kfold":   train+val делятся на N_FOLDS фолдов; каждая модель даёт OOF-предсказания
#            для всех 23.5к диалогов, на тест - среднее N_FOLDS моделей. Максимальное качество.
# "holdout": модели учатся на train, OOF только для val, ранжировщик учится на val
#            (внутренний CV). В ~N_FOLDS раз быстрее, для итераций над идеями.
CV_MODE = os.environ.get("CV_MODE", "kfold")
N_FOLDS = 5
if CV_MODE == "holdout":        # отдельная папка, чтобы не смешать с артефактами kfold
    ART = "./artifacts_holdout"
    WORK_DIR = f"{ART}/work"

# ---------------------------------------------------------------- span-модели (02)
# Энкодер + линейная голова start/end, как в extractive QA. Начало и конец ответа
# выбираются только среди токенов реплик покупателя; [CLS] = "цены нет".
# Нужен BPE-токенизатор с разбиением цифр и букв (RoBERTa / ModernBERT): тогда
# граница "2500|р" всегда совпадает с границей токенов.
QA_MODELS = {
    # основная модель: 355M, ~40 мин на фолд на RTX 3060 Laptop 6 ГБ
    "rurob": dict(
        backbone="ai-forever/ruRoberta-large",
        max_len=384, stride=128,
        batch=8, accum=2,               # эффективный батч 16
        lr=1.5e-5, head_lr=1e-4, llrd=0.9,  # llrd - затухание lr по слоям к эмбеддингам
        epochs=3, warmup=0.1, weight_decay=0.01,
        grad_ckpt=True,
        optim="adamw8bit",              # bitsandbytes; без него Adam large не помещается в 6 ГБ
        eval_batch=32,
    ),
    # тот же ruRoberta-large с другим сидом: среднее двух сидов - отдельный источник "rurobE" в 04
    "rurob2": dict(
        backbone="ai-forever/ruRoberta-large",
        max_len=384, stride=128,
        batch=8, accum=2,
        lr=1.5e-5, head_lr=1e-4, llrd=0.9,
        epochs=3, warmup=0.1, weight_decay=0.01,
        grad_ckpt=True,
        optim="adamw8bit",
        eval_batch=32,
        seed=2026,
    ),
    # ruRoberta-large, дообученная на текстах диалогов (02t, TAPT), потом span-модель (02d)
    "rurob_tapt": dict(
        backbone="./artifacts/tapt/ruRoberta-large-avito",
        max_len=384, stride=128,
        batch=8, accum=2,
        lr=1.5e-5, head_lr=1e-4, llrd=0.9,
        epochs=3, warmup=0.1, weight_decay=0.01,
        grad_ckpt=True,
        optim="adamw8bit",
        eval_batch=32,
        seed=7,
    ),
    # второй сид span-модели из доученной ruRoberta (02f): лучшая span-модель, среднее двух сидов - taptE
    "rurob_tapt2": dict(
        backbone="./artifacts/tapt/ruRoberta-large-avito",
        max_len=384, stride=128,
        batch=8, accum=2,
        lr=1.5e-5, head_lr=1e-4, llrd=0.9,
        epochs=3, warmup=0.1, weight_decay=0.01,
        grad_ckpt=True,
        optim="adamw8bit",
        eval_batch=32,
        seed=8,
    ),
    # Не вошла: на первом фолде 0.877 против 0.884-0.889 у обычной ruRoberta-large.
    # ruRoberta-large, уже дообученная на SberQuAD (вопрос-ответ по тексту), потом span-модель (02e)
    "rurob_sq": dict(
        backbone="Mathnub/ruRoberta-sberquad",
        max_len=384, stride=128,
        batch=8, accum=2,
        lr=1.5e-5, head_lr=1e-4, llrd=0.9,
        epochs=3, warmup=0.1, weight_decay=0.01,
        grad_ckpt=True,
        optim="adamw8bit",
        eval_batch=32,
        seed=11,
        head="geglu",                   # GeGLU-блок перед start/end вместо одного линейного слоя
    ),
    # Не вошла: токенизатор режет суммы не по границам ответа (оракул 0.81), на Windows 3 ч на фолд,
    # отложенный фолд 0.79 против 0.88 у ruRoberta.
    "modern": dict(
        backbone="deepvk/RuModernBERT-base",
        max_len=512, stride=128,
        batch=16, accum=1,
        lr=4e-5, head_lr=2e-4, llrd=0.95,
        epochs=3, warmup=0.1, weight_decay=0.01,
        grad_ckpt=False,
        optim="adamw",
        eval_batch=64,
    ),
}
SELLER_MAX_CHARS = 300        # реплики продавца обрезаются: ответ всегда в репликах покупателя
QA_TOPK = 20                  # top-k начал и концов при декодировании
QA_MAX_SPAN_TOKENS = 16
QA_EASY_NEG_KEEP = 0.3        # доля диалогов без единого числа, которые остаются в обучении

# ---------------------------------------------------------------- TAPT (02t)
# Дообучение ruRoberta-large на текстах диалогов задачей MLM, без разметки. include_test=True -
# в обучение идут и тексты теста (без ответов): так модель видит и тот язык, на котором её проверяют.
TAPT = dict(
    backbone="ai-forever/ruRoberta-large",
    out="./artifacts/tapt/ruRoberta-large-avito",
    include_test=True,
    block=256,
    epochs=6,
    batch=16, accum=2,
    lr=5e-5, warmup=0.06, weight_decay=0.01,
    mlm_prob=0.15,
    grad_ckpt=True,
    optim="adamw8bit",
    seed=42,
)

# ---------------------------------------------------------------- LLM (03, необязательно)
# LoRA поверх небольшой LLM. Не генерирует, а оценивает правдоподобие каждого
# кандидата и "NONE" -> распределение по вариантам, признак для ранжировщика.
LLM = dict(
    model="Qwen/Qwen3-1.7B",      # bf16 ~3.4 ГБ; "Qwen/Qwen3-4B" с load_4bit=True - сильнее и в ~2 раза медленнее
    load_4bit=False,
    lora_r=16, lora_alpha=32, lora_dropout=0.05,
    lr=2e-4, epochs=1, batch=4, accum=4, warmup=0.05,   # эффективный батч 16
    max_prompt_chars=2500,        # длинные диалоги: начало + конец
    folds=2,                      # OOF по 2 фолдам: каждая LLM учится на половине данных
    neg_keep=0.5,                 # доля NONE-диалогов с кандидатами в обучении
    max_options=40,
    grad_ckpt=True,
)

# Вторая LLM: Qwen3-4B в 4 битах (QLoRA). Сильнее 1.7B; в 8 ГБ помещается только в 4 битах.
LLM2 = dict(LLM, model="Qwen/Qwen3-4B", load_4bit=True, batch=2, accum=8, lr=1.5e-4)
# Та же Qwen3-1.7B, но 5 фолдов вместо 2: каждая модель учится на 80% диалогов, а не на 40-60%.
# Признаки для ранжировщика сильнее, на тест - среднее 5 адаптеров. ~3.5 ч на RTX 5060.
LLM5 = dict(LLM, folds=N_FOLDS)
LLMS = {"llm": LLM, "llm2": LLM2, "llm5": LLM5}   # имя -> настройки; результаты в artifacts/<имя>/

# ---------------------------------------------------------------- ранжировщик (04)
# Какие модели дают признаки. Отсутствующие (не обучены) пропускаются с предупреждением:
# без них работает базовая версия только на ручных признаках кандидатов (CPU, минуты).
RANKER_SOURCES = ["rurob", "rurob2", "rurob_tapt", "rurob_tapt2", "llm", "llm2", "llm5"]
# средние нескольких span-моделей - отдельные источники (04): (состав, сколько участников нужно минимум)
SEED_GROUPS = {"rurobE": (["rurob", "rurob2"], 2),
               "taptE": (["rurob_tapt", "rurob_tapt2"], 2),
               "spanE": (["rurob", "rurob2", "rurob_tapt", "rurob_tapt2"], 3)}
QA_EXTRA_MIN_PROB = 0.02      # спаны span-моделей, которых нет среди regex-кандидатов, добавляются в пул
RANKER_MODELS = ["lgb_binary", "catboost"]
CATBOOST_TASK_TYPE = "CPU"    # "GPU" быстрее; на результат почти не влияет
REFIT_ITER_MULT = 1.1         # дообучение на всех данных: число итераций x1.1
# Пороги "цена / NONE" подбираются по вертикалям на OOF:
# "all" - по всем диалогам train+val, "val" - только по val (распределение ближе к тесту, но шумнее)
THRESH_ROWS = "all"
THRESH_BOOTSTRAP = 300        # усреднение кривой F1 по бутстрепу - порог стабильнее

if os.environ.get("SMOKE"):
    N_FOLDS = 2
    for _cfg in QA_MODELS.values():
        _cfg.update(epochs=1, batch=4, accum=1, max_len=256, eval_batch=8)
    LLM.update(folds=2, accum=2)
    THRESH_BOOTSTRAP = 20
    SMOKE_ROWS = 300          # диалогов из каждого файла
    ART = "./artifacts_smoke" + ("_holdout" if CV_MODE == "holdout" else "")
    WORK_DIR = f"{ART}/work"
    ANSWER_PATH = "./answer_smoke.csv"
    # подмена бэкбонов локальными папками (для проверки без интернета)
    if os.environ.get("SMOKE_QA_BACKBONE"):
        for _cfg in QA_MODELS.values():
            _cfg["backbone"] = os.environ["SMOKE_QA_BACKBONE"]
            _cfg["optim"] = "adamw"
            _cfg["grad_ckpt"] = False
        TAPT.update(backbone=os.environ["SMOKE_QA_BACKBONE"], grad_ckpt=False, optim="adamw")
    TAPT.update(epochs=1, batch=8, accum=1, out=f"{ART}/tapt/smoke-tapt")
    QA_MODELS["rurob_tapt"]["backbone"] = TAPT["out"]
    QA_MODELS["rurob_tapt2"]["backbone"] = TAPT["out"]
    LLM2.update(folds=2, accum=2)
    LLM5.update(folds=N_FOLDS, accum=2)
    if os.environ.get("SMOKE_LLM"):
        LLM["model"] = os.environ["SMOKE_LLM"]
        LLM["grad_ckpt"] = False
        LLM2.update(model=os.environ["SMOKE_LLM"], grad_ckpt=False, load_4bit=False)
        LLM5.update(model=os.environ["SMOKE_LLM"], grad_ckpt=False)
else:
    SMOKE_ROWS = None

# ---------------------------------------------------------------- журнал
# Весь print() ноутбуков дублируется в artifacts/logs/run.log: многочасовое обучение
# можно смотреть, не открывая ноутбук, и лог остаётся после перезапуска ядра.
import datetime as _dt
import sys as _sys


class _Tee:
    _is_price_tee = True

    def __init__(self, stream, path):
        self._stream = stream
        self._file = open(path, "a", encoding="utf-8", buffering=1)

    def write(self, text):
        self._stream.write(text)
        self._file.write(text)
        return len(text)

    def flush(self):
        self._stream.flush()
        self._file.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


if not getattr(_sys.stdout, "_is_price_tee", False) and os.environ.get("PRICE_LOG", "1") == "1":
    os.makedirs(f"{ART}/logs", exist_ok=True)
    _sys.stdout = _Tee(_sys.stdout, f"{ART}/logs/run.log")
    print(f"\n=== {_dt.datetime.now():%Y-%m-%d %H:%M:%S} CV_MODE={CV_MODE} SMOKE={bool(SMOKE_ROWS)} ===")
