#!/usr/bin/env bash
# Chạy toàn bộ pipeline trên một dataset (DATASET=novelty | semantic-qa-150): sinh mẫu đa ngôn ngữ -> Distinct -> Similarity -> in bảng.
# Mọi tham số đều chỉnh qua biến môi trường; giá trị mặc định = cấu hình bài báo.
#   Ví dụ (GPU 8GB):
#   MODEL=Qwen/Qwen3-1.7B MAX_MODEL_LEN=8192 MAX_TOKENS=4096 GPU_UTIL=0.85 \
#   EMBED_MODEL=Qwen/Qwen3-Embedding-0.6B bash run_pipeline.sh
# Chạy lại được giữa chừng: ngôn ngữ nào đã có file output sẽ được bỏ qua.
set -euo pipefail
cd "$(dirname "$0")"

DATASET=${DATASET:-novelty}          # novelty (100 câu) | semantic-qa-150 (150 câu)
MODEL=${MODEL:-Qwen/Qwen3-8B}
SAMPLE_NUM=${SAMPLE_NUM:-20}        # >= 15 (bảng kết quả dùng 15 mẫu đầu)
TEMPERATURE=${TEMPERATURE:-0.6}
NUM_QUESTIONS=${NUM_QUESTIONS:-0}   # 0 = toàn bộ câu hỏi của dataset
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
MAX_TOKENS=${MAX_TOKENS:-8192}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-64}
GPU_UTIL=${GPU_UTIL:-0.95}
EMBED_MODEL=${EMBED_MODEL:-Qwen/Qwen3-Embedding-8B}
EMBED_OFFLOAD_GB=${EMBED_OFFLOAD_GB:-0}
EMBED_MAX_LEN=${EMBED_MAX_LEN:-8192}
# Mỗi dataset một thư mục riêng, vì tên file output không ghi tên dataset
GEN_DIR=${GEN_DIR:-outputs/$DATASET/repro_output}
RES_DIR=${RES_DIR:-outputs/$DATASET/repro_evaluation_results}
STEPS=${STEPS:-"generate distinct similarity show"}
# Mixed-Language Sampling cần đủ 15 ngôn ngữ dưới đây (danh sách cố định trong evaluate_*.py)
LANGS=(${LANGS:-en it ms zh ru de iw bg da no sv es tl oc fr})

case "$DATASET" in novelty|semantic-qa-150) ;; *) echo "DATASET không hợp lệ: $DATASET" >&2; exit 1 ;; esac

TAG=$(basename "$MODEL")
EVAL_DIR="${GEN_DIR}_english_answer"
COMMON=(--temperature "$TEMPERATURE" --sample_num "$SAMPLE_NUM" --flag 0 --model "$TAG")
log() { echo "[$(date '+%F %T')] $*"; }

if [[ " $STEPS " == *" generate "* ]]; then
  for lang in "${LANGS[@]}"; do
    f="$EVAL_DIR/${TAG}_${lang}_${TEMPERATURE}_${SAMPLE_NUM}_0_dp_rank_0.jsonl"
    if [[ -s "$f" ]]; then log "skip generate $lang (đã có)"; continue; fi
    log "generate $lang"
    VLLM_USE_V1=0 python multilingual_repeated_sampling.py \
      --model "$MODEL" --data_name "$DATASET" --dp-size 1 --output_path "$GEN_DIR" \
      --language "$lang" --sample_num "$SAMPLE_NUM" --temperature "$TEMPERATURE" --flag 0 \
      --max-model-len "$MAX_MODEL_LEN" --max-tokens "$MAX_TOKENS" \
      --max-num-seqs "$MAX_NUM_SEQS" --gpu-memory-utilization "$GPU_UTIL" \
      --num-questions "$NUM_QUESTIONS"
  done
fi

if [[ " $STEPS " == *" distinct "* ]]; then
  [[ -d deberta-v3 ]] || huggingface-cli download yimingzhang/deberta-v3-large-generation-similarity --local-dir deberta-v3
  for lang in "${LANGS[@]}"; do
    [[ -s "$RES_DIR/${TAG}_${lang}_${TEMPERATURE}_${SAMPLE_NUM}_0_distinct.jsonl" ]] && continue
    log "distinct $lang"
    python evaluate_distinct.py --output-dir "$RES_DIR" --eval-dir "$EVAL_DIR" --language "$lang" "${COMMON[@]}"
  done
  if [[ ${#LANGS[@]} -eq 15 && ! -s "$RES_DIR/${TAG}_multilingual_${TEMPERATURE}_${SAMPLE_NUM}_0_distinct.jsonl" ]]; then
    log "distinct mixed-language"
    python evaluate_distinct.py --output-dir "$RES_DIR" --eval-dir "$EVAL_DIR" --multilingual "${COMMON[@]}"
  fi
fi

if [[ " $STEPS " == *" similarity "* ]]; then
  EMB=(--embed-model "$EMBED_MODEL" --cpu-offload-gb "$EMBED_OFFLOAD_GB" --max-model-len "$EMBED_MAX_LEN" --gpu-memory-utilization "$GPU_UTIL")
  for lang in "${LANGS[@]}"; do
    [[ -s "$RES_DIR/${TAG}_${lang}_${TEMPERATURE}_${SAMPLE_NUM}_0_similarity.jsonl" ]] && continue
    log "similarity $lang"
    VLLM_USE_V1=0 python evaluate_similarity.py --output-dir "$RES_DIR" --eval-dir "$EVAL_DIR" --language "$lang" "${COMMON[@]}" "${EMB[@]}"
  done
  if [[ ${#LANGS[@]} -eq 15 && ! -s "$RES_DIR/${TAG}_multilingual_${TEMPERATURE}_${SAMPLE_NUM}_0_similarity.jsonl" ]]; then
    log "similarity mixed-language"
    VLLM_USE_V1=0 python evaluate_similarity.py --output-dir "$RES_DIR" --eval-dir "$EVAL_DIR" --multilingual "${COMMON[@]}" "${EMB[@]}"
  fi
fi

if [[ " $STEPS " == *" show "* ]]; then
  log "Distinct Score (cao hơn = đa dạng hơn):"
  python show_distinct.py   --model "$TAG" --temperature "$TEMPERATURE" --sample_num "$SAMPLE_NUM" --output-dir "$RES_DIR"
  log "Similarity Score (thấp hơn = đa dạng hơn):"
  python show_similarity.py --model "$TAG" --temperature "$TEMPERATURE" --sample_num "$SAMPLE_NUM" --output-dir "$RES_DIR" || true
fi
