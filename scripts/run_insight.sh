#!/usr/bin/env bash
# Step 1 of the reading-pattern study (2026-11-24): log, per decode step and
# layer, what attention reads, on tasks with different reading patterns.
#
# The base cache is 16-bit (near lossless) and nothing is refined, so each
# run is the base method's own run; the log is purely observational. Each
# sample's per-token counters go to DARTKV_REFINE_DUMP (one .pt per sample).
#
#   usage: run_insight.sh <math500|factcover|ruler32k|ruler32k_think|longbench|aime>
#   (CUDA_VISIBLE_DEVICES and the thermal limits come from the caller.
#    INSIGHT_N / INSIGHT_SEED / INSIGHT_TAG override the sample count, the
#    sampling seed and the tag suffix, for a second batch of the same task)
set -u
cd /home/daodao/Develop/DartKVMQ
T="$1"
N="${INSIGHT_N:-20}"; SEED="${INSIGHT_SEED:-0}"; SUF="${INSIGHT_TAG:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: "${DARTKV_TMAX:=85}" "${DARTKV_TRESUME:=78}" "${DARTKV_TINTRA:=90}" "${DARTKV_TINTRA_RESUME:=84}" "${DARTKV_COOLDOWN:=0}"
export DARTKV_TMAX DARTKV_TRESUME DARTKV_TINTRA DARTKV_TINTRA_RESUME DARTKV_COOLDOWN
PY=/home/daodao/anaconda3/envs/dart312/bin/python
LLAMA=/mnt/new1t/models/Meta-Llama-3.1-8B-Instruct
QWEN=/mnt/new1t/models/Qwen3-4B-Thinking-2507
LROT=configs/oscar/llama31_8b_wikitext_official.pt
QROT=external/oscar-rotationzoo/Qwen3-4B-Thinking-2507/seq20000_prompt83_group128
OUT=results/insight_reads
mkdir -p "$OUT"
# every reading-pattern task shares: 16-bit base, OSCAR's sink/recent split,
# top-256 per layer and KV head, hot = attention mass > 1e-3
common=(--param-dtype bf16 --phase A --out "$OUT" --method oscar_refine --bits 16
        --oscar-sink 64 --oscar-recent 256 --oscar-refine-topk 256 --oscar-refine-hot-thr 1e-3)
# INSIGHT_LITE=1: only the token-level hot set, no per-layer log (about twice
# the decode speed on long generations), and every activation saved as
# (token, step, lift) for the re-activation signal study
# (scripts/analyze_signal.py). Use another INSIGHT_TAG so the dumps and the
# result file do not mix with a full-log run of the same task.
if [ "${INSIGHT_LITE:-0}" = 1 ]; then
  common+=(--oscar-refine-topk 0)
  export DARTKV_REFINE_TIMELINE=1
fi
case "$T" in
  math500)     # long chain-of-thought, Qwen3 thinking: reads nearby reasoning and revisits earlier steps
    export DARTKV_REFINE_DUMP="$OUT/math500_qwen3think${SUF}"
    exec "$PY" -u -I scripts/run_bench.py --model "$QWEN" --task math500 \
      --n "$N" --seed "$SEED" --max-new 16384 --temperature 0.6 --top-p 0.95 --top-k 20 "${common[@]}" \
      --oscar-k-rot "$QROT/k_rotation_qqt_r_h_pbr.pt" \
      --oscar-v-rot "$QROT/v_rotation_sst_r_h_pbr.pt" \
      --tag "insight_math500_qwen3think${SUF}" ;;
  factcover)   # consumption: 60 access codes listed one after another
    export DARTKV_REFINE_DUMP="$OUT/factcover60_llama${SUF}"
    exec "$PY" -u -I scripts/run_bench.py --model "$LLAMA" --task fail_exam \
      --exam factcover --exam-size 60 --n "$N" --task-seed "$SEED" --max-new 768 --greedy "${common[@]}" \
      --oscar-k-rot "$LROT" --oscar-v-rot "$LROT" \
      --tag "insight_factcover60_llama${SUF}" ;;
  ruler32k)    # retrieval: a few needles stay hot, the filler never does
    export DARTKV_REFINE_DUMP="$OUT/ruler32k_llama${SUF}"
    exec "$PY" -u -I scripts/run_bench.py --model "$LLAMA" --task ruler_niah \
      --ruler-length 32768 --n "$N" --seed "$SEED" --max-new 64 --no-chat --greedy "${common[@]}" \
      --oscar-k-rot "$LROT" --oscar-v-rot "$LROT" \
      --tag "insight_ruler32k_llama${SUF}" ;;
  ruler32k_think)  # retrieval inside a long <think>: the same needles, read for a thousand steps
    export DARTKV_REFINE_DUMP="$OUT/ruler32k_think_qwen3think${SUF}"
    exec "$PY" -u -I scripts/run_bench.py --model "$QWEN" --task ruler_niah \
      --ruler-length 32768 --n "$N" --seed "$SEED" --max-new 2048 "${common[@]}" \
      --oscar-k-rot "$QROT/k_rotation_qqt_r_h_pbr.pt" \
      --oscar-v-rot "$QROT/v_rotation_sst_r_h_pbr.pt" \
      --tag "insight_ruler32k_think_qwen3think${SUF}" ;;
  longbench)   # summarisation: a little of everything gets read
    export DARTKV_REFINE_DUMP="$OUT/longbench_llama${SUF}"
    exec "$PY" -u -I scripts/run_bench.py --model "$LLAMA" --task longbench \
      --datasets gov_report qmsum --n "$N" --seed "$SEED" --greedy "${common[@]}" \
      --oscar-k-rot "$LROT" --oscar-v-rot "$LROT" \
      --tag "insight_longbench_llama${SUF}" ;;
  aime)        # the longest chain of thought in the suite (about 13k generated tokens)
    export DARTKV_REFINE_DUMP="$OUT/aime_qwen3think${SUF}"
    exec "$PY" -u -I scripts/run_bench.py --model "$QWEN" --task aime \
      --aime-official external/PM-KVQ/datasets/aime --n 10 --repeats 1 --seed "$SEED" \
      --max-new 32768 --temperature 0.6 --top-p 0.95 --top-k 20 "${common[@]}" \
      --oscar-k-rot "$QROT/k_rotation_qqt_r_h_pbr.pt" \
      --oscar-v-rot "$QROT/v_rotation_sst_r_h_pbr.pt" \
      --tag "insight_aime_qwen3think${SUF}" ;;
  *) echo "unknown task $T" >&2; exit 2 ;;
esac
