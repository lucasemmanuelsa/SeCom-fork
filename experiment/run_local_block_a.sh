#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# SeCom Local Reproduction Pipeline — Block A (Long-MT-Bench+)
# 100% Local | Zero OpenAI API | 4-bit Quantized Mistral-7B-Instruct-v0.3
# Safe for RTX 3090 (24 GB VRAM) + 12 GB System RAM (strict staged execution)
# ==============================================================================
#
# Usage:
#   cd experiment
#   bash run_local_block_a.sh --smoke       # Fast 1-conversation end-to-end test
#   bash run_local_block_a.sh --main-only   # Table 1 + Table 2 + Table 4 + Figs 1,2,3,5
#   bash run_local_block_a.sh --full        # Everything above + Context Budget sweep (Table 3 + Fig 4)
#
# Optional environment overrides:
#   MODEL_NAME="unsloth/mistral-7b-instruct-v0.3-bnb-4bit"
#   LLM_BACKEND="transformers"              # or "vllm" (with e.g. solidrust/Mistral-7B-Instruct-v0.3-AWQ)
#   COMPRESS_RATE="0.75"
#   MAX_TOKENS="512"
#   TEMPERATURE="0.0"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODE="${1:---main-only}"
LIMIT=0
RUN_BUDGET=0

case "$MODE" in
  --smoke)
    LIMIT=1
    RUN_BUDGET=0
    ;;
  --main-only)
    LIMIT=0
    RUN_BUDGET=0
    ;;
  --full)
    LIMIT=0
    RUN_BUDGET=1
    ;;
  *)
    echo "Usage: bash run_local_block_a.sh [--smoke | --main-only | --full]"
    exit 1
    ;;
esac

MODEL_NAME="${MODEL_NAME:-unsloth/mistral-7b-instruct-v0.3-bnb-4bit}"
LLM_BACKEND="${LLM_BACKEND:-transformers}"
COMPRESS_RATE="${COMPRESS_RATE:-0.75}"
MAX_TOKENS="${MAX_TOKENS:-512}"
TEMPERATURE="${TEMPERATURE:-0.0}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
RAG_BATCH_SIZE="${RAG_BATCH_SIZE:-4}"
BERTSCORE_BS="${BERTSCORE_BS:-16}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

DATA_FILE="data/mtbp/mtbp.jsonl"
RES_DIR="result/mtbp"
if [[ "$LIMIT" -gt 0 ]]; then
  RES_DIR="result/mtbp_smoke"
fi

SEG_FILE="${RES_DIR}/mistral_seg_mtbp.jsonl"
COMP_FILE="${RES_DIR}/llmlingua2comp_r075_mtbp.jsonl"
EVAL_DIR="${RES_DIR}/eval"
REPORT_DIR="${RES_DIR}/report_assets"

mkdir -p "$RES_DIR" "$EVAL_DIR"

echo "=================================================================="
echo "SeCom Local Reproduction — Block A (Long-MT-Bench+)"
echo "Mode:          $MODE (limit=$LIMIT, budget_sweep=$RUN_BUDGET)"
echo "Model:         $MODEL_NAME (backend=$LLM_BACKEND, 4-bit, ctx=$MAX_MODEL_LEN)"
echo "Compress rate: $COMPRESS_RATE | RAG batch_size: $RAG_BATCH_SIZE"
echo "Output dir:    $RES_DIR"
echo "=================================================================="

# Helper: run retrieve -> generate -> evaluate in 3 separate OS processes
# so RAM/VRAM is completely released between stages.
run_experiment() {
  local exp_id="$1"
  local exp_group="$2"
  local retriever="$3"      # bm25 | mpnet | none
  local granularity="$4"    # segment | session | turn | zero | full
  local topk="$5"
  local use_comp="$6"       # true | false

  local cfg="../secom/configs/local_bm25.yaml"
  if [[ "$retriever" == "mpnet" ]]; then
    cfg="../secom/configs/local_mpnet.yaml"
  fi

  local comp_flag="--use_comp_key"
  if [[ "$use_comp" == "false" ]]; then
    comp_flag="--no-use_comp_key"
  fi

  local bs="$RAG_BATCH_SIZE"
  if [[ "$granularity" == "full" ]]; then
    bs=1
  fi

  local ret_path="${RES_DIR}/retrieval/${exp_id}.jsonl"
  local ret_metrics="${RES_DIR}/retrieval/metrics/${exp_id}.json"
  local gen_path="${RES_DIR}/generation/${exp_id}.jsonl"
  local eval_path="${EVAL_DIR}/${exp_id}.json"

  echo ""
  echo "------------------------------------------------------------------"
  echo "[Experiment] ${exp_id} (group=${exp_group}, ret=${retriever}, gran=${granularity}, k=${topk}, denoise=${use_comp}, bs=${bs})"
  echo "------------------------------------------------------------------"

  python3 retrieve.py \
    --load_path "$COMP_FILE" \
    --secom_config_path "$cfg" \
    --granularity "$granularity" \
    --topk "$topk" \
    $comp_flag \
    --save_path "$ret_path" \
    --limit "$LIMIT"

  python3 chat.py \
    --load_path "$ret_path" \
    --model_name_or_path "$MODEL_NAME" \
    --backend "$LLM_BACKEND" \
    --load_in_4bit \
    --max_model_len "$MAX_MODEL_LEN" \
    --batch_size "$bs" \
    --temperature "$TEMPERATURE" \
    --max_tokens "$MAX_TOKENS" \
    --skip_eval \
    --save_path "$gen_path" \
    --limit "$LIMIT"

  python3 evaluate_run.py \
    --pred_path "$gen_path" \
    --retrieval_metrics_path "$ret_metrics" \
    --save_path "$eval_path" \
    --experiment_name "$exp_id" \
    --experiment_group "$exp_group" \
    --retriever "$retriever" \
    --granularity "$granularity" \
    --topk "$topk" \
    $comp_flag \
    --bertscore_batch_size "$BERTSCORE_BS"
}

# ------------------------------------------------------------------------------
# Stage 1: Download Long-MT-Bench+
# ------------------------------------------------------------------------------
if [[ ! -f "$DATA_FILE" ]]; then
  echo "[Stage 1/5] Downloading panzs19/Long-MT-Bench-Plus..."
  python3 download_data.py --save_path "$DATA_FILE"
else
  echo "[Stage 1/5] Dataset already exists at $DATA_FILE (skipping download)."
fi

# ------------------------------------------------------------------------------
# Stage 2: Conversation Segmentation (Local Quantized Mistral-7B-Instruct-v0.3)
# ------------------------------------------------------------------------------
echo "[Stage 2/5] Running local conversation segmentation..."
python3 segment.py \
  --load_path "$DATA_FILE" \
  --save_path "$SEG_FILE" \
  --secom_config_path ../secom/configs/local_mpnet.yaml \
  --model_name_or_path "$MODEL_NAME" \
  --backend "$LLM_BACKEND" \
  --load_in_4bit \
  --limit "$LIMIT"

# ------------------------------------------------------------------------------
# Stage 3: Compression-based Memory Denoising (LLMLingua-2, rate=0.75)
# ------------------------------------------------------------------------------
echo "[Stage 3/5] Running LLMLingua-2 denoising compression (rate=${COMPRESS_RATE})..."
python3 compress.py \
  --load_path "$SEG_FILE" \
  --save_path "$COMP_FILE" \
  --secom_config_path ../secom/configs/local_mpnet.yaml \
  --compress_rate "$COMPRESS_RATE" \
  --limit "$LIMIT"

# ------------------------------------------------------------------------------
# Stage 4a: Table 1 — Main Results (Baselines + Granularities x BM25 & MPNet)
# Paper Table 3 budget on Long-MT-Bench+: ~1k tokens (segment k=1, session k=1, turn k=3)
# ------------------------------------------------------------------------------
echo "[Stage 4/5] Running Table 1 (Main Results) & Table 2 (Denoising Ablation)..."

# Baselines
run_experiment "zero_history"            "main" "none"  "zero"    0 false
run_experiment "full_history"            "main" "none"  "full"    0 false

# BM25 (with denoising)
run_experiment "bm25_turn_k3_denoise"    "main" "bm25"  "turn"    3 true
run_experiment "bm25_session_k1_denoise" "main" "bm25"  "session" 1 true
run_experiment "bm25_segment_k1_denoise" "main" "bm25"  "segment" 1 true

# MPNet (with denoising)
run_experiment "mpnet_turn_k3_denoise"    "main" "mpnet" "turn"    3 true
run_experiment "mpnet_session_k1_denoise" "main" "mpnet" "session" 1 true
run_experiment "mpnet_segment_k1_denoise" "main" "mpnet" "segment" 1 true

# ------------------------------------------------------------------------------
# Stage 4b: Table 2 — Compression-based Denoising Ablation (- Denoise, rate=1.0)
# ------------------------------------------------------------------------------
run_experiment "bm25_segment_k1_nodenoise"  "ablation" "bm25"  "segment" 1 false
run_experiment "mpnet_segment_k1_nodenoise" "ablation" "mpnet" "segment" 1 false
run_experiment "bm25_turn_k3_nodenoise"     "ablation" "bm25"  "turn"    3 false
run_experiment "mpnet_turn_k3_nodenoise"    "ablation" "mpnet" "turn"    3 false
run_experiment "bm25_session_k1_nodenoise"  "ablation" "bm25"  "session" 1 false
run_experiment "mpnet_session_k1_nodenoise" "ablation" "mpnet" "session" 1 false

# ------------------------------------------------------------------------------
# Stage 4c (Optional --full): Figure 5 / Table 3 — Context Budget Sweep
# Compares Segment vs Turn vs Session across growing context budgets (~1k, ~2k, ~4k tokens)
# ------------------------------------------------------------------------------
if [[ "$RUN_BUDGET" -eq 1 ]]; then
  echo "[Stage 4c] Running Context Budget Sweep (for Table 3 & Figure 4)..."
  for ret in bm25 mpnet; do
    # Segment k=2, k=4 (k=1 already computed above)
    run_experiment "${ret}_segment_k2_denoise" "budget" "$ret" "segment" 2 true
    run_experiment "${ret}_segment_k4_denoise" "budget" "$ret" "segment" 4 true
    # Turn k=1, k=6, k=12 (k=3 already computed above)
    run_experiment "${ret}_turn_k1_denoise"    "budget" "$ret" "turn"    1 true
    run_experiment "${ret}_turn_k6_denoise"    "budget" "$ret" "turn"    6 true
    run_experiment "${ret}_turn_k12_denoise"   "budget" "$ret" "turn"    12 true
    # Session k=2 (k=1 already computed above)
    run_experiment "${ret}_session_k2_denoise" "budget" "$ret" "session" 2 true
  done
fi

# ------------------------------------------------------------------------------
# Stage 5: Generate Tables (MD/CSV/LaTeX) & Figures (PNG/PDF)
# ------------------------------------------------------------------------------
echo "[Stage 5/5] Generating report tables and figures..."
python3 generate_report_assets.py \
  --eval_dir "$EVAL_DIR" \
  --result_dir "$RES_DIR" \
  --output_dir "$REPORT_DIR"

echo ""
echo "=================================================================="
echo "DONE! All reproduction assets are ready at: ${SCRIPT_DIR}/${REPORT_DIR}"
echo "  - Summary Markdown: ${REPORT_DIR}/summary_report.md"
echo "  - Tables (MD/CSV/TEX): ${REPORT_DIR}/tables/"
echo "  - Figures (PNG/PDF):   ${REPORT_DIR}/figures/"
echo "=================================================================="
