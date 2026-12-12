#!/usr/bin/env bash
# Весь пайплайн без открытия Jupyter: ноутбуки выполняются по очереди, вывод сохраняется в них же.
#   ./run_all.sh          - полная версия (GPU, ~19 ч на RTX 5060 8 ГБ), итог как v8
#   ./run_all.sh fast     - без нейросетей: 00, 01, 04, 05, 06 (CPU, ~10 мин), итог как v1
#   SMOKE=1 ./run_all.sh  - проверка кода на 300 диалогах; вывод в artifacts_smoke/notebooks, ноутбуки не меняются
# То же с промежуточными версиями v1-v8 и журналом - run_all.ipynb. Готовые фолды пропускаются,
# после сбоя достаточно запустить ещё раз.
set -euo pipefail
export PYTHONIOENCODING=utf-8
if [ -n "${SMOKE:-}" ]; then
  OUT=(--output-dir artifacts_smoke/notebooks)
else
  OUT=(--inplace)
fi
run() {
  echo "== $1 ($(date +%H:%M))"
  jupyter nbconvert --to notebook --execute "${OUT[@]}" --ExecutePreprocessor.timeout=-1 "$1"
}
run 00_diagnostics.ipynb
run 01_candidates.ipynb
if [ "${1:-full}" != "fast" ]; then
  run 02a_train_qa_rurob.ipynb      # ruRoberta-large, сид 42
  run 02c_train_qa_rurob2.ipynb     # ruRoberta-large, сид 2026
  run 02t_tapt.ipynb                # MLM-доучивание ruRoberta-large на текстах диалогов
  run 02d_train_qa_tapt.ipynb       # span-модель из TAPT-ruRoberta, сид 7
  run 02f_train_qa_tapt2.ipynb      # то же, сид 8
  run 03_train_llm.ipynb            # Qwen3-1.7B + LoRA, 2 фолда
  run 03b_train_llm2.ipynb          # Qwen3-4B 4 бита + LoRA, 2 фолда
  run 03c_train_llm5.ipynb          # Qwen3-1.7B + LoRA, 5 фолдов
fi
run 04_train_ranker.ipynb
run 05_predict.ipynb
run 06_analyze_errors.ipynb
