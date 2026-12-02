#!/bin/bash
# Сетка эксперимента на LLM: zero-shot (1 раз, детерминирован) +
# seed x (LoRA last 25/50/75/100%, LoRA first 50%, full fine-tuning)
# SEEDS="0" bash run_all_llm.sh  -> только seed 0 (так сетку удобно гонять кусками по ~30-50 мин).
# Уже записанные в CSV запуски пропускаются, прерванный LoRA-запуск продолжается с чекпоинта.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODEL=${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}
OUT=${OUT:-results_llm/results.csv}
SEEDS=${SEEDS:-"0 1 2"}
EXTRA="--skip_existing ${EXTRA:-}"
python lora_depth_llm.py --model $MODEL --mode zeroshot --seed 0 --out $OUT $EXTRA
for SEED in $SEEDS; do
  for F in 0.25 0.5 0.75 1.0; do
    python lora_depth_llm.py --model $MODEL --mode lora --fraction $F --position last --seed $SEED --out $OUT $EXTRA
  done
  python lora_depth_llm.py --model $MODEL --mode lora --fraction 0.5 --position first --seed $SEED --out $OUT $EXTRA
  python lora_depth_llm.py --model $MODEL --mode full --seed $SEED --out $OUT $EXTRA
done
