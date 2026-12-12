"""Скачивает все модели пайплайна в кэш Hugging Face заранее.

Запуск: python download_models.py (или ноутбук 00_download_models.ipynb).
Повторный запуск докачивает только недостающее. Дальше ноутбуки берут модели из кэша.
"""
import time

import config as C  # noqa: F401  (выставляет HF_HUB_DISABLE_XET до импорта huggingface_hub)
from huggingface_hub import HfApi, snapshot_download

# модели, которые идут в ранжировщик, + основа для TAPT; локальные папки (./artifacts/...) пропускаются
names = [cfg["backbone"] for name, cfg in C.QA_MODELS.items() if name in C.RANKER_SOURCES]
names += [C.TAPT["backbone"]] + [cfg["model"] for name, cfg in C.LLMS.items() if name in C.RANKER_SOURCES]
MODELS = [m for m in dict.fromkeys(names) if not m.startswith((".", "/")) and ":" not in m[:3]]
SKIP = ["*.h5", "*.msgpack", "*.onnx", "*.ot", "*.tflite", "*.gguf", "onnx/*", "openvino/*", "coreml/*",
        "checkpoint-*/*", "runs/*", "training_args.bin", "optimizer.pt", "scheduler.pt", "rng_state*"]

api = HfApi()
for repo in MODELS:
    files = api.list_repo_files(repo)
    ignore = SKIP + (["*.bin", "*.pth"] if any(f.endswith(".safetensors") for f in files) else [])
    for attempt in range(1, 6):
        try:
            t0 = time.time()
            path = snapshot_download(repo, ignore_patterns=ignore)
            print(f"OK  {repo} ({time.time() - t0:.0f} c) -> {path}", flush=True)
            break
        except Exception as ex:  # noqa: BLE001
            print(f"попытка {attempt}/5 {repo}: {type(ex).__name__}: {str(ex)[:300]}", flush=True)
            time.sleep(15)
    else:
        raise SystemExit(f"не скачалось: {repo}")
print("все модели в кэше")
