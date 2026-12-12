"""Дообучение энкодера на текстах диалогов перед span-моделью (TAPT, task-adaptive pretraining).

Та же задача, на которой учился ruRoberta: закрыть 15% токенов и угадать их. Разметка не нужна,
поэтому используются тексты всех диалогов (train + val и, если C.TAPT["include_test"], test -
только тексты, без ответов). Модель привыкает к языку чатов Авито ("отдадите за 15к?", "торг
уместен", опечатки), потом из неё учится span-модель (02d) как из обычного ruRoberta.

Тексты собираются в том же виде, что вход span-модели: "Покупатель: ...\\nПродавец: ...".
"""
from __future__ import annotations

import math
import os
import random
import time

import numpy as np
import torch

import config as C
from data import build_context, load_labeled, load_test


def dialog_texts(include_test: bool) -> list[str]:
    dfs = [load_labeled()] + ([load_test()] if include_test else [])
    return [build_context(row.messages)[0] for df in dfs for row in df.itertuples(index=False)]


def make_blocks(texts, tok, block: int) -> list[list[int]]:
    """Диалоги подряд, разделённые </s>, нарезаются на куски по block токенов."""
    sep = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
    cls = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
    stream = []
    for t in texts:
        stream.extend(tok(t, add_special_tokens=False)["input_ids"] + [sep])
    inner = block - 2
    return [[cls] + stream[i:i + inner] + [sep] for i in range(0, len(stream) - inner + 1, inner)]


def mask_tokens(ids: torch.Tensor, tok, prob: float, special: torch.Tensor):
    """BERT-маскирование: из выбранных 15% - 80% <mask>, 10% случайный токен, 10% как было."""
    labels = ids.clone()
    p = torch.full(ids.shape, prob)
    p[special] = 0.0
    chosen = torch.bernoulli(p).bool()
    labels[~chosen] = -100
    ids = ids.clone()
    to_mask = torch.bernoulli(torch.full(ids.shape, 0.8)).bool() & chosen
    ids[to_mask] = tok.mask_token_id
    to_rand = torch.bernoulli(torch.full(ids.shape, 0.5)).bool() & chosen & ~to_mask
    ids[to_rand] = torch.randint(len(tok), ids.shape)[to_rand]
    return ids, labels


def run_tapt(cfg: dict = None) -> str:
    cfg = cfg or C.TAPT
    out = cfg["out"]
    if os.path.exists(os.path.join(out, "tapt_done.txt")):
        print(f"TAPT уже готов: {out}")
        return out
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    seed = cfg.get("seed", C.SEED)
    torch.manual_seed(seed)
    random.seed(seed)
    tok = AutoTokenizer.from_pretrained(cfg["backbone"])
    t0 = time.time()
    blocks = make_blocks(dialog_texts(cfg["include_test"]), tok, cfg["block"])
    random.Random(seed).shuffle(blocks)
    n_eval = max(1, len(blocks) // 50)
    eval_blocks, train_blocks = blocks[:n_eval], blocks[n_eval:]
    print(f"TAPT: {len(train_blocks)} кусков по {cfg['block']} токенов (+{n_eval} для контроля), "
          f"подготовка {time.time() - t0:.0f} c")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type == "cuda" else None
    model = AutoModelForMaskedLM.from_pretrained(cfg["backbone"], use_kernels=False)
    model.float()
    if cfg.get("grad_ckpt"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)

    no_decay = [p for n, p in model.named_parameters() if p.ndim == 1 or "norm" in n.lower() or n.endswith(".bias")]
    nd_ids = {id(p) for p in no_decay}
    decay = [p for p in model.parameters() if id(p) not in nd_ids]
    groups = [dict(params=decay, weight_decay=cfg["weight_decay"]), dict(params=no_decay, weight_decay=0.0)]
    opt = None
    if cfg.get("optim") == "adamw8bit" and device.type == "cuda":
        try:
            import bitsandbytes as bnb
            opt = bnb.optim.AdamW8bit(groups, lr=cfg["lr"], betas=(0.9, 0.98), eps=1e-6)
        except Exception as ex:  # noqa: BLE001
            print(f"  bitsandbytes недоступен ({ex}), обычный AdamW")
    if opt is None:
        opt = torch.optim.AdamW(groups, lr=cfg["lr"], betas=(0.9, 0.98), eps=1e-6)
    steps_per_epoch = math.ceil(len(train_blocks) / cfg["batch"] / cfg["accum"])
    total = steps_per_epoch * cfg["epochs"]
    warm = max(1, int(total * cfg["warmup"]))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    scaler = torch.amp.GradScaler("cuda") if amp == torch.float16 else None
    special_ids = torch.tensor(sorted(set(tok.all_special_ids)))

    def batch_tensors(chunk):
        ids = torch.tensor(chunk, dtype=torch.long)
        special = torch.isin(ids, special_ids)
        return ids, special

    # контрольные куски маскируются один раз, чтобы loss по эпохам был сравним
    torch.manual_seed(0)
    eval_batches = []
    for i in range(0, len(eval_blocks), cfg["batch"]):
        ids, special = batch_tensors(eval_blocks[i:i + cfg["batch"]])
        eval_batches.append(mask_tokens(ids, tok, cfg["mlm_prob"], special))
    torch.manual_seed(seed)

    @torch.no_grad()
    def eval_loss():
        model.eval()
        tot = 0.0
        for mids, labels in eval_batches:
            with torch.autocast(device_type=device.type, dtype=amp, enabled=amp is not None):
                tot += model(input_ids=mids.to(device), labels=labels.to(device)).loss.item()
        model.train()
        return tot / max(len(eval_batches), 1)

    print(f"  до дообучения: loss на контроле = {eval_loss():.4f}")
    model.train()
    for ep in range(cfg["epochs"]):
        random.Random(seed + ep).shuffle(train_blocks)
        t0, run, k = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        nb = math.ceil(len(train_blocks) / cfg["batch"])
        for bi in range(nb):
            ids, special = batch_tensors(train_blocks[bi * cfg["batch"]:(bi + 1) * cfg["batch"]])
            mids, labels = mask_tokens(ids, tok, cfg["mlm_prob"], special)
            with torch.autocast(device_type=device.type, dtype=amp, enabled=amp is not None):
                loss = model(input_ids=mids.to(device), labels=labels.to(device)).loss
            (scaler.scale(loss / cfg["accum"]) if scaler else loss / cfg["accum"]).backward()
            if (bi + 1) % cfg["accum"] == 0 or bi + 1 == nb:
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
            k += 1
            if (bi + 1) % 200 == 0:
                print(f"[tapt] ep{ep} {bi + 1}/{nb} loss={run / k:.4f} {time.time() - t0:.0f} c")
        print(f"[tapt] эпоха {ep}: loss={run / max(k, 1):.4f}, контроль={eval_loss():.4f}, {time.time() - t0:.0f} c")

    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    with open(os.path.join(out, "tapt_done.txt"), "w", encoding="utf-8") as f:
        f.write(f"backbone={cfg['backbone']} epochs={cfg['epochs']} blocks={len(train_blocks)}\n")
    print(f"TAPT сохранён: {out}")
    return out
