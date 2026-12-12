"""LoRA поверх небольшой LLM: правдоподобие каждого варианта ответа.

Модель не генерирует ответ. Для диалога строятся варианты: все regex-кандидаты и "NONE";
для каждого считается log P(вариант | диалог), softmax по вариантам даёт распределение.
Так ответ всегда - точная подстрока диалога, а вероятности идут признаками в ранжировщик.

Левое выравнивание (padding слева) + logits_to_keep: логиты считаются только для
последних токенов, где стоит ответ. Иначе логиты [batch, длина, 150к словаря] не
помещаются в 6 ГБ.
"""
from __future__ import annotations

import math
import random
import re
import time

import numpy as np
import pandas as pd
import torch

import config as C
from candidates import extract_candidates

_ESC = re.compile(r"(?:\\u[0-9a-fA-F]{4})+")
_KIND_PRIORITY = {"num": 0, "num+unit": 0, "compound": 0, "range": 1, "word": 1, "num+word": 2}


# ---------------------------------------------------------------- тексты
def dialog_text(messages, max_chars):
    lines = []
    for m in messages:
        t = _ESC.sub("☺", m.get("text") or "").strip()
        buyer = not m.get("side")
        lim = 500 if buyer else 200
        if len(t) > lim:
            t = t[:lim] + "…"
        lines.append(("П: " if buyer else "С: ") + t)
    body = "\n".join(lines)
    if len(body) > max_chars:                       # начало + конец диалога
        head = int(max_chars * 0.35)
        body = body[:head] + "\n…\n" + body[-(max_chars - head):]
    return body


def make_prompt(vertical, messages, max_chars):
    return (f"Категория: {C.VERT_RU.get(vertical, vertical)}\n"
            f"Диалог на Авито (П - покупатель, С - продавец):\n{dialog_text(messages, max_chars)}\n\n"
            "Максимальная цена, которую покупатель сам предложил или назвал приемлемой "
            "(точно как в тексте), или NONE:")


def options_for(messages, max_options):
    seen = []
    for c in sorted(extract_candidates(messages), key=lambda c: _KIND_PRIORITY.get(c.kind, 3)):
        if c.text not in seen:
            seen.append(c.text)
    return seen[:max_options]


# ---------------------------------------------------------------- модель
def _dtype():
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_llm(cfg, adapter_dir=None, train=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    kw = {}
    if cfg.get("load_4bit") and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=_dtype())
        kw["device_map"] = {"": 0}
    # use_kernels=False: иначе transformers на GPU подгружает liger-ядра, которым нужен triton (под Windows его нет)
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=_dtype(), use_kernels=False, **kw)
    if "device_map" not in kw:
        model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.config.use_cache = False

    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    if adapter_dir:
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=train)
    else:
        if kw.get("quantization_config") is not None:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg["grad_ckpt"])
        elif cfg["grad_ckpt"]:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        lcfg = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                          task_type="CAUSAL_LM")
        model = get_peft_model(model, lcfg)
    return model, tok


def _encode(tok, prompt, answer):
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(" " + answer, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return p, a


def _batch(pairs, pad_id, device):
    seqs = [p + a for p, a in pairs]
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, L - len(s):] = torch.tensor(s)
        att[i, L - len(s):] = 1
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    return ids.to(device), att.to(device), pos.to(device)


def _forward_last(model, ids, att, pos, keep):
    try:
        out = model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=keep, use_cache=False)
    except TypeError:                               # старые transformers
        out = model(input_ids=ids, attention_mask=att, position_ids=pos, num_logits_to_keep=keep, use_cache=False)
    return out.logits


def answer_token_logprobs(model, pairs, pad_id, device):
    """log P токенов ответа: список тензоров длины len(ответа)."""
    ids, att, pos = _batch(pairs, pad_id, device)
    k = max(len(a) for _, a in pairs)
    logits = _forward_last(model, ids, att, pos, k + 1)[:, -(k + 1):]   # [n, k+1, V]
    lp = torch.log_softmax(logits.float(), -1)
    out = []
    for i, (_, a) in enumerate(pairs):
        n = len(a)
        idx = torch.arange(k - n, k, device=device)
        tgt = ids[i, -n:]
        out.append(lp[i, idx].gather(-1, tgt[:, None]).squeeze(-1))
    return out


# ---------------------------------------------------------------- обучение
def build_train_pairs(df, tok, cfg, seed=0):
    rng = random.Random(seed)
    pairs = []
    for row in df.itertuples(index=False):
        has_c = len(extract_candidates(row.messages)) > 0
        pos = row.target != "NONE"
        if not pos and (not has_c or rng.random() > cfg["neg_keep"]):
            continue
        prompt = make_prompt(row.vertical, row.messages, cfg["max_prompt_chars"])
        if pos and row.target not in prompt:         # ответ вырезан обрезкой длинного диалога
            continue
        pairs.append(_encode(tok, prompt, row.target))
    return pairs


def train_llm(model, tok, pairs, cfg, log_prefix=""):
    device = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    order = list(range(len(pairs)))
    total = math.ceil(len(order) / cfg["batch"] / cfg["accum"]) * cfg["epochs"]
    w = max(1, int(total * cfg["warmup"]))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / w if s < w else max(0.0, (total - s) / max(1, total - w)))
    pad_id = tok.pad_token_id
    model.train()
    for ep in range(cfg["epochs"]):
        rng = random.Random(C.SEED + ep)
        rng.shuffle(order)
        # батчи из близких по длине примеров
        chunks = [order[i:i + cfg["batch"] * 64] for i in range(0, len(order), cfg["batch"] * 64)]
        batches = []
        for ch in chunks:
            ch = sorted(ch, key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
            batches += [ch[i:i + cfg["batch"]] for i in range(0, len(ch), cfg["batch"])]
        rng.shuffle(batches)
        t0, run = time.time(), 0.0
        opt.zero_grad(set_to_none=True)
        for bi, b in enumerate(batches):
            with torch.autocast(device_type=device.type, dtype=_dtype(), enabled=device.type == "cuda"):
                lps = answer_token_logprobs(model, [pairs[i] for i in b], pad_id, device)
            loss = -torch.cat(lps).mean()
            (loss / cfg["accum"]).backward()
            if (bi + 1) % cfg["accum"] == 0 or bi + 1 == len(batches):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            run += loss.item()
            if (bi + 1) % 500 == 0:
                print(f"{log_prefix} {bi + 1}/{len(batches)} loss={run / (bi + 1):.4f} {time.time() - t0:.0f} c")
        print(f"{log_prefix} эпоха {ep}: loss={run / max(len(batches), 1):.4f}, {time.time() - t0:.0f} c")
    model.eval()
    return model


# ---------------------------------------------------------------- оценка вариантов
@torch.no_grad()
def _score_dialog_cached(model, prompt_ids, options, pad_id, device, chunk=12, kv_tokens=3000):
    """log P(вариант | диалог) для всех вариантов одного диалога: диалог читается один раз,
    его кэш ключей/значений копируется на каждую пачку вариантов."""
    import copy
    ids = torch.tensor([prompt_ids], device=device)
    with torch.autocast(device_type=device.type, dtype=_dtype(), enabled=device.type == "cuda"):
        out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    first_lp = torch.log_softmax(out.logits[0, -1].float(), -1)
    L = len(prompt_ids)
    # копия кэша занимает (пачка x длина диалога) токенов: для длинных диалогов пачка меньше
    chunk = max(1, min(chunk, kv_tokens // max(L, 1)))
    scores = []
    for s0 in range(0, len(options), chunk):
        part = options[s0:s0 + chunk]
        n = len(part)
        m = max(len(o) - 1 for o in part)
        inp = torch.full((n, m), pad_id, dtype=torch.long)
        att = torch.zeros((n, L + m), dtype=torch.long)
        att[:, :L] = 1
        for i, o in enumerate(part):
            k = len(o) - 1
            inp[i, :k] = torch.tensor(o[:-1])
            att[i, L:L + k] = 1
        pos = (L + torch.arange(m)).unsqueeze(0).expand(n, m)
        c = copy.deepcopy(cache)
        c.batch_repeat_interleave(n)
        with torch.autocast(device_type=device.type, dtype=_dtype(), enabled=device.type == "cuda"):
            o2 = model(input_ids=inp.to(device), attention_mask=att.to(device), position_ids=pos.to(device),
                       past_key_values=c, use_cache=True)
        lp = torch.log_softmax(o2.logits.float(), -1)
        for i, o in enumerate(part):
            tot = first_lp[o[0]].item()
            if len(o) > 1:
                tgt = torch.tensor(o[1:], device=device)
                tot += lp[i, torch.arange(len(o) - 1, device=device), tgt].sum().item()
            scores.append(tot)
        del c, o2, lp
    return scores


@torch.no_grad()
def score_options(model, tok, df, cfg, token_budget=4000):
    """-> opts (chat_id, text, llm_lp, llm_prob), null (chat_id, llm_null_prob).

    Основной путь - с кэшем диалога (в разы быстрее). Если он не сработал в этой версии
    transformers, оценка идёт старым способом: диалог целиком на каждый вариант."""
    device = next(model.parameters()).device
    model.eval()
    dialogs, no_cand = [], []
    for row in df.itertuples(index=False):
        opts = options_for(row.messages, cfg["max_options"])
        if not opts:
            no_cand.append(row.chat_id)
            continue
        prompt = make_prompt(row.vertical, row.messages, cfg["max_prompt_chars"])
        texts = opts + ["NONE"]
        pairs = [_encode(tok, prompt, o) for o in texts]
        dialogs.append((row.chat_id, texts, pairs))
    res = []
    t0 = time.time()
    use_cache = cfg.get("prefix_cache", True)
    if use_cache and dialogs:
        try:
            cid, texts, pairs = dialogs[0]
            fast = _score_dialog_cached(model, pairs[0][0], [a for _, a in pairs], tok.pad_token_id, device)
            slow = [float(lp.sum()) for lp in answer_token_logprobs(model, pairs[:4], tok.pad_token_id, device)]
            diff = max(abs(a - b) for a, b in zip(fast[:4], slow))
            print(f"  оценка с кэшем диалога: расхождение со старым способом {diff:.4f}")
            if diff > 0.5:
                raise RuntimeError(f"расхождение {diff:.3f}")
        except Exception as ex:  # noqa: BLE001
            print(f"  кэш диалога не работает ({type(ex).__name__}: {str(ex)[:200]}), старый способ")
            use_cache = False
    if use_cache:
        for k, (cid, texts, pairs) in enumerate(dialogs):
            sc = _score_dialog_cached(model, pairs[0][0], [a for _, a in pairs], tok.pad_token_id, device)
            res += [(cid, t, s) for t, s in zip(texts, sc)]
            if (k + 1) % 1000 == 0:
                print(f"  {k + 1}/{len(dialogs)} диалогов, {time.time() - t0:.0f} c")
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        n_items = sum(len(t) for _, t, _ in dialogs)
    else:
        items = [(cid, t, p) for cid, texts, pairs in dialogs for t, p in zip(texts, pairs)]
        items.sort(key=lambda x: len(x[2][0]) + len(x[2][1]))
        i = 0
        while i < len(items):
            j, L = i, 0
            while j < len(items):
                L = max(L, len(items[j][2][0]) + len(items[j][2][1]))
                if (j - i + 1) * L > token_budget and j > i:
                    break
                j += 1
            chunk = items[i:j]
            with torch.autocast(device_type=device.type, dtype=_dtype(), enabled=device.type == "cuda"):
                lps = answer_token_logprobs(model, [x[2] for x in chunk], tok.pad_token_id, device)
            res += [(x[0], x[1], float(lp.sum())) for x, lp in zip(chunk, lps)]
            i = j
        n_items = len(items)
    print(f"  оценено {n_items} вариантов за {time.time() - t0:.0f} c")
    r = pd.DataFrame(res, columns=["chat_id", "text", "llm_lp"])
    if len(r):
        r["llm_prob"] = r.groupby("chat_id")["llm_lp"].transform(lambda s: np.exp(s - s.max()) / np.exp(s - s.max()).sum())
    else:
        r["llm_prob"] = []
    null = r[r["text"] == "NONE"][["chat_id", "llm_prob"]].rename(columns={"llm_prob": "llm_null_prob"})
    null = pd.concat([null, pd.DataFrame({"chat_id": no_cand, "llm_null_prob": 1.0})], ignore_index=True)
    return r[r["text"] != "NONE"].reset_index(drop=True), null
