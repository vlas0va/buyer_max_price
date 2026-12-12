"""Span-модель: энкодер + линейная голова start/end (extractive QA).

Вход: "Категория: ... Максимальная цена...?" + диалог "Покупатель: ...\\nПродавец: ...".
Начало и конец ответа предсказываются только на токенах реплик покупателя, позиция 0
([CLS]) означает "цены нет". Если ответ встречается в диалоге несколько раз, все
вхождения считаются правильными (loss = -log сумма вероятностей вхождений).

Выход predict(): для каждого диалога вероятности текстов-кандидатов (regex-кандидаты
плюс лучшие свободные спаны модели) и вероятность "цены нет".
"""
from __future__ import annotations

import math
import random
import re
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

import config as C
from candidates import extract_candidates
from data import build_context, gold_spans, postprocess_answer, question_for

NEG = -1e4


# ---------------------------------------------------------------- модель
class GeGLUBlock(nn.Module):
    """GeGLU с residual и LayerNorm (как DoubleGeGLUHead из прошлого проекта, но на каждом токене)."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(dim, hidden)
        self.up = nn.Linear(dim, hidden)
        self.down = nn.Linear(hidden, dim)
        self.norm = nn.LayerNorm(dim)
        self.act = nn.GELU()

    def forward(self, x):
        return self.norm(x + self.down(self.gate(x) * self.act(self.up(x))))


class SpanModel(nn.Module):
    def __init__(self, backbone: str, grad_ckpt: bool = False, head: str = "linear"):
        super().__init__()
        from transformers import AutoModel
        # use_kernels=False: не тянуть ускоренные ядра с Hugging Face (на Windows им нужен triton,
        # а без интернета или при лимите запросов загрузка падает с 429)
        self.encoder = AutoModel.from_pretrained(backbone, use_kernels=False)
        self.encoder.float()                      # мастер-веса fp32, вычисления в autocast
        if grad_ckpt:
            self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.block = GeGLUBlock(hidden, 2 * hidden) if head == "geglu" else None
        self.head = nn.Linear(hidden, 2)

    def forward(self, input_ids, attention_mask, allowed):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = self.dropout(h)
        if self.block is not None:
            h = self.block(h)
        logits = self.head(h).float()
        s = logits[..., 0].masked_fill(~allowed, NEG)
        e = logits[..., 1].masked_fill(~allowed, NEG)
        return s, e


def multi_pos_nll(logits, gold):
    return (torch.logsumexp(logits, -1) - torch.logsumexp(logits.masked_fill(~gold, NEG), -1)).mean()


# ---------------------------------------------------------------- признаки окон
def _tok_containing(tok_s, tok_e, ch):
    idx = np.nonzero((tok_s <= ch) & (tok_e > ch))[0]
    return int(idx[0]) if len(idx) else None


def _start_tok(tok_s, tok_e, cs, ce):
    t = _tok_containing(tok_s, tok_e, cs)
    if t is None:                                  # начало на пробеле - первый токен после
        idx = np.nonzero((tok_s >= cs) & (tok_s < ce))[0]
        t = int(idx[0]) if len(idx) else None
    return t


def _end_tok(tok_s, tok_e, cs, ce):
    t = _tok_containing(tok_s, tok_e, ce - 1)
    if t is None:
        idx = np.nonzero((tok_e <= ce) & (tok_e > cs))[0]
        t = int(idx[-1]) if len(idx) else None
    return t


def encode(df: pd.DataFrame, tok, cfg: dict, with_labels: bool):
    """-> (windows, dialogs). Окно = один кусок диалога длиной <= max_len токенов."""
    windows, dialogs = [], []
    for row in df.itertuples(index=False):
        msgs = row.messages
        ctx, segs = build_context(msgs)
        seg_start = {s[0]: s[2] for s in segs}
        buyer = [(s[2], s[3], s[0]) for s in segs if s[1]]
        cands = extract_candidates(msgs)
        target = getattr(row, "target", None)
        golds = gold_spans(msgs, target, cands) if with_labels else []
        gold_ctx = [(seg_start[m] + a, seg_start[m] + b) for m, a, b in golds]
        cand_ctx = [(seg_start[c.msg] + c.start, seg_start[c.msg] + c.end, c) for c in cands]
        di = len(dialogs)
        dialogs.append(dict(chat_id=row.chat_id, msgs=msgs, segs=segs, buyer=buyer, cands=cand_ctx,
                            n_cands=len(cands), has_target=bool(target) and target != "NONE",
                            n_gold=len(gold_ctx)))
        enc = tok(question_for(row.vertical), ctx, truncation="only_second", max_length=cfg["max_len"],
                  stride=cfg["stride"], return_overflowing_tokens=True, return_offsets_mapping=True,
                  padding=False)
        for w in range(len(enc["input_ids"])):
            seq_ids = enc.sequence_ids(w)
            offs = enc["offset_mapping"][w]
            L = len(offs)
            tok_s = np.full(L, -1, dtype=np.int64)
            tok_e = np.full(L, -1, dtype=np.int64)
            for t in range(L):
                a, b = offs[t]
                if seq_ids[t] == 1 and b > a:
                    tok_s[t], tok_e[t] = a, b
            seg_of = np.full(L, -1, dtype=np.int64)
            for a, b, mi in buyer:
                seg_of[(tok_s >= a) & (tok_s < b)] = mi
            allowed = seg_of >= 0
            allowed[0] = True
            start_t = np.zeros(L, dtype=bool)
            end_t = np.zeros(L, dtype=bool)
            covered = tok_s[tok_s >= 0]
            lo, hi = (covered.min(), tok_e.max()) if len(covered) else (0, -1)
            for cs, ce in gold_ctx:
                if cs < lo or ce > hi:
                    continue
                ts, te = _start_tok(tok_s, tok_e, cs, ce), _end_tok(tok_s, tok_e, cs, ce)
                if ts is not None and te is not None and ts <= te and allowed[ts] and allowed[te]:
                    start_t[ts] = end_t[te] = True
            if not start_t.any():
                start_t[0] = end_t[0] = True
            windows.append(dict(input_ids=enc["input_ids"][w], allowed=allowed, start=start_t, end=end_t,
                                dlg=di, tok_s=tok_s, tok_e=tok_e, seg_of=seg_of))
    return windows, dialogs


def collate(batch, pad_id):
    L = max(len(b["input_ids"]) for b in batch)
    n = len(batch)
    ids = torch.full((n, L), pad_id, dtype=torch.long)
    att = torch.zeros((n, L), dtype=torch.long)
    allowed = torch.zeros((n, L), dtype=torch.bool)
    st = torch.zeros((n, L), dtype=torch.bool)
    en = torch.zeros((n, L), dtype=torch.bool)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k] = torch.tensor(b["input_ids"])
        att[i, :k] = 1
        allowed[i, :k] = torch.from_numpy(b["allowed"])
        st[i, :k] = torch.from_numpy(b["start"])
        en[i, :k] = torch.from_numpy(b["end"])
    return ids, att, allowed, st, en


def length_batches(windows, batch, shuffle, seed=0):
    idx = list(range(len(windows)))
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(idx)
        chunks = [idx[i:i + batch * 50] for i in range(0, len(idx), batch * 50)]
        out = []
        for ch in chunks:
            ch.sort(key=lambda i: len(windows[i]["input_ids"]))
            out += [ch[i:i + batch] for i in range(0, len(ch), batch)]
        rng.shuffle(out)
        return out
    idx.sort(key=lambda i: len(windows[i]["input_ids"]))
    return [idx[i:i + batch] for i in range(0, len(idx), batch)]


# ---------------------------------------------------------------- обучение
def _device_amp():
    if torch.cuda.is_available():
        dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.device("cuda"), dt
    return torch.device("cpu"), None


def _param_groups(model: SpanModel, cfg):
    n_layers = getattr(model.encoder.config, "num_hidden_layers", 12)
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith(("head", "block")):
            lr = cfg["head_lr"]
        else:
            m = re.search(r"\.layers?\.(\d+)\.", n)
            if m:
                depth = n_layers - 1 - int(m.group(1))
            elif "embed" in n:
                depth = n_layers
            else:
                depth = 0
            lr = cfg["lr"] * cfg.get("llrd", 1.0) ** depth
        no_wd = p.ndim == 1 or n.endswith(".bias") or "norm" in n.lower()
        key = (lr, 0.0 if no_wd else cfg["weight_decay"])
        groups.setdefault(key, []).append(p)
    return [dict(params=ps, lr=lr, weight_decay=wd) for (lr, wd), ps in groups.items()]


def _optimizer(model, cfg):
    groups = _param_groups(model, cfg)
    if cfg.get("optim") == "adamw8bit" and torch.cuda.is_available():
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(groups, lr=cfg["lr"], betas=(0.9, 0.98), eps=1e-6)
        except Exception as ex:  # noqa: BLE001
            print(f"  bitsandbytes недоступен ({ex}); обычный AdamW (может не хватить 6 ГБ для large)")
    return torch.optim.AdamW(groups, lr=cfg["lr"], betas=(0.9, 0.98), eps=1e-6)


def _scheduler(opt, total, warmup):
    """Линейный разогрев, затем линейное затухание до нуля."""
    w = max(1, int(total * warmup))

    def f(step):
        if step < w:
            return (step + 1) / w
        return max(0.0, (total - step) / max(1, total - w))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def train_model(cfg: dict, train_df: pd.DataFrame, valid_df: pd.DataFrame | None, tok, log_prefix=""):
    seed = cfg.get("seed", C.SEED)          # разные сиды одной модели -> ансамбль; фолды те же
    torch.manual_seed(seed)
    device, amp = _device_amp()
    # лёгкие негативы (в диалоге нет ни одного числа) частично выбрасываются
    has_digit = train_df["messages"].map(lambda ms: len(extract_candidates(ms)) > 0)
    keep = has_digit | (np.random.default_rng(seed).random(len(train_df)) < C.QA_EASY_NEG_KEEP)
    tr = train_df[keep.values]
    t0 = time.time()
    windows, _ = encode(tr, tok, cfg, with_labels=True)
    print(f"{log_prefix} train: {len(tr)} диалогов, {len(windows)} окон, токенизация {time.time() - t0:.0f} c")

    model = SpanModel(cfg["backbone"], cfg.get("grad_ckpt", False), cfg.get("head", "linear")).to(device)
    opt = _optimizer(model, cfg)
    steps_per_epoch = math.ceil(math.ceil(len(windows) / cfg["batch"]) / cfg["accum"])
    sched = _scheduler(opt, steps_per_epoch * cfg["epochs"], cfg["warmup"])
    scaler = torch.amp.GradScaler("cuda") if amp == torch.float16 else None
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    for ep in range(cfg["epochs"]):
        model.train()
        batches = length_batches(windows, cfg["batch"], shuffle=True, seed=seed + ep)
        t0, run, n = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for bi, b in enumerate(batches):
            ids, att, allowed, st, en = (x.to(device) for x in collate([windows[i] for i in b], pad_id))
            with torch.autocast(device_type=device.type, dtype=amp, enabled=amp is not None):
                s, e = model(ids, att, allowed)
            loss = (multi_pos_nll(s, st) + multi_pos_nll(e, en)) / 2
            (scaler.scale(loss / cfg["accum"]) if scaler else loss / cfg["accum"]).backward()
            if (bi + 1) % cfg["accum"] == 0 or bi + 1 == len(batches):
                if scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scaler:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            run += loss.item()
            n += 1
            if (bi + 1) % 200 == 0:
                print(f"{log_prefix} ep{ep} {bi + 1}/{len(batches)} loss={run / n:.4f} {time.time() - t0:.0f} c")
        print(f"{log_prefix} эпоха {ep}: loss={run / max(n, 1):.4f}, {time.time() - t0:.0f} c")
        if valid_df is not None and len(valid_df):
            spans, null = predict(model, valid_df, tok, cfg)
            from metric import fit_thresholds, macro_f1, apply_thresholds
            dlg = top_per_dialog(valid_df, spans)
            th = fit_thresholds(dlg, n_boot=0)
            dlg["pred"] = apply_thresholds(dlg, th)
            score, per = macro_f1(dlg)
            print(f"{log_prefix} эпоха {ep}: отложенный фолд macro-F1={score:.4f} "
                  + " ".join(f"{k[:5]}={v:.3f}" for k, v in per.items()))
    return model


# ---------------------------------------------------------------- предсказание
@torch.no_grad()
def predict(model: SpanModel, df: pd.DataFrame, tok, cfg: dict):
    """-> spans (chat_id, text, prob, score, is_cand, msg, start, end), null (chat_id, null_prob)."""
    device, amp = _device_amp()
    model.eval()
    has_cand = df["messages"].map(lambda ms: len(extract_candidates(ms)) > 0).values
    work = df[has_cand]
    windows, dialogs = encode(work, tok, cfg, with_labels=False)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    per_dlg = [dict(null=math.inf, keys={}) for _ in dialogs]

    for b in length_batches(windows, cfg.get("eval_batch", 32), shuffle=False):
        ids, att, allowed, _, _ = (x.to(device) for x in collate([windows[i] for i in b], pad_id))
        with torch.autocast(device_type=device.type, dtype=amp, enabled=amp is not None):
            s, e = model(ids, att, allowed)
        s_lp = torch.log_softmax(s.float(), -1).cpu().numpy()
        e_lp = torch.log_softmax(e.float(), -1).cpu().numpy()
        for j, wi in enumerate(b):
            w = windows[wi]
            L = len(w["input_ids"])
            _decode_window(w, dialogs[w["dlg"]], per_dlg[w["dlg"]], s_lp[j, :L], e_lp[j, :L])

    rows, nulls = [], []
    for d, acc in zip(dialogs, per_dlg):
        keys = list(acc["keys"].items())
        null = acc["null"] if math.isfinite(acc["null"]) else 0.0
        scores = np.array([null] + [v[1] for _, v in keys])
        p = np.exp(scores - scores.max())
        p /= p.sum()
        nulls.append((d["chat_id"], float(p[0])))
        for (key, (text, sc, is_cand)), pk in zip(keys, p[1:]):
            rows.append((d["chat_id"], text, float(pk), float(sc), is_cand, key[0], key[1], key[2]))
    spans = pd.DataFrame(rows, columns=["chat_id", "text", "prob", "score", "is_cand", "msg", "start", "end"])
    # один текст в нескольких местах: вероятности складываются, позиция - лучшая
    if len(spans):
        spans = spans.sort_values("score", ascending=False)
        agg = spans.groupby(["chat_id", "text"], sort=False).agg(
            prob=("prob", "sum"), score=("score", "max"), is_cand=("is_cand", "max"),
            msg=("msg", "first"), start=("start", "first"), end=("end", "first")).reset_index()
    else:
        agg = spans
    null_df = pd.DataFrame(nulls, columns=["chat_id", "null_prob"])
    # диалоги без единого числа: цены нет с вероятностью 1
    rest = df.loc[~has_cand, ["chat_id"]].assign(null_prob=1.0)
    return agg, pd.concat([null_df, rest], ignore_index=True)


def _decode_window(w, dlg, acc, s_lp, e_lp):
    allowed = w["allowed"]
    tok_s, tok_e, seg_of = w["tok_s"], w["tok_e"], w["seg_of"]
    acc["null"] = min(acc["null"], float(s_lp[0] + e_lp[0]))
    msgs = dlg["msgs"]
    seg_start = {s[0]: s[2] for s in dlg["segs"]}
    keys = acc["keys"]

    def put(key, text, sc, is_cand):
        old = keys.get(key)
        if old is None:
            keys[key] = (text, sc, is_cand)
        else:
            keys[key] = (old[0], max(old[1], sc), old[2] or is_cand)

    # regex-кандидаты: оценка = logP(начало) + logP(конец)
    covered = tok_s >= 0
    if covered.any():
        lo, hi = tok_s[covered].min(), tok_e.max()
        for cs, ce, c in dlg["cands"]:
            if cs < lo or ce > hi:
                continue
            ts, te = _start_tok(tok_s, tok_e, cs, ce), _end_tok(tok_s, tok_e, cs, ce)
            if ts is None or te is None or ts > te or not (allowed[ts] and allowed[te]):
                continue
            put((c.msg, c.start, c.end), c.text, float(s_lp[ts] + e_lp[te]), True)

    # свободные спаны: top-k начал x top-k концов внутри одной реплики
    cand_idx = np.nonzero(allowed)[0]
    cand_idx = cand_idx[cand_idx > 0]
    if not len(cand_idx):
        return
    k = min(C.QA_TOPK, len(cand_idx))
    top_s = cand_idx[np.argsort(-s_lp[cand_idx])[:k]]
    top_e = cand_idx[np.argsort(-e_lp[cand_idx])[:k]]
    for ts in top_s:
        for te in top_e:
            if te < ts or te - ts >= C.QA_MAX_SPAN_TOKENS or seg_of[ts] != seg_of[te]:
                continue
            mi = int(seg_of[ts])
            a = int(tok_s[ts]) - seg_start[mi]
            b = int(tok_e[te]) - seg_start[mi]
            raw = msgs[mi].get("text") or ""
            text = postprocess_answer(raw[a:b])
            if not text or not re.search(r"\d|[а-яё]", text, re.I):
                continue
            # позиция после обрезки пробелов и "?"
            a2 = raw.find(text, a)
            put((mi, a2, a2 + len(text)), text, float(s_lp[ts] + e_lp[te]), False)


def top_per_dialog(df: pd.DataFrame, spans: pd.DataFrame, prob_col="prob") -> pd.DataFrame:
    """Лучший текст на диалог (для оценки span-модели без ранжировщика)."""
    base = df[["chat_id", "vertical", "target"]].copy()
    if len(spans):
        top = spans.sort_values(prob_col, ascending=False).drop_duplicates("chat_id")[["chat_id", "text", prob_col]]
        base = base.merge(top, on="chat_id", how="left")
    else:
        base["text"], base[prob_col] = None, 0.0
    if prob_col != "prob":
        base = base.rename(columns={prob_col: "prob"})
    base["prob"] = base["prob"].fillna(0.0)
    return base


def oracle_check(df: pd.DataFrame, tok, cfg: dict, n: int = 500) -> float:
    """Доля диалогов с ценой, где идеальные start/end дают точный текст ответа.
    Проверяет, что границы токенов совпадают с границами ответов (~0.996 для BPE
    RoBERTa/ModernBERT; остаток - ответы, которых нет в репликах покупателя)."""
    pos = df[df["target"] != "NONE"]
    pos = pos.sample(min(n, len(pos)), random_state=0)
    windows, dialogs = encode(pos, tok, cfg, with_labels=True)
    acc = [dict(null=math.inf, keys={}) for _ in dialogs]
    for w in windows:
        s = np.where(w["allowed"], np.where(w["start"], 0.0, -20.0), NEG)
        e = np.where(w["allowed"], np.where(w["end"], 0.0, -20.0), NEG)
        s = s - np.log(np.exp(s).sum())
        e = e - np.log(np.exp(e).sum())
        _decode_window(w, dialogs[w["dlg"]], acc[w["dlg"]], s, e)
    ok = 0
    for a, t in zip(acc, pos["target"]):
        if a["keys"]:
            best = max(a["keys"].values(), key=lambda v: v[1])
            ok += best[0] == t and best[1] > a["null"]
    return ok / max(len(pos), 1)
