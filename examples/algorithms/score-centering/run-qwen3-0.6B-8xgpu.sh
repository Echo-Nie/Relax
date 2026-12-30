#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Countdown: GRPO, RLOO or Score Centering on 1/2/4/8 colocated GPUs.
# USE_SC=0 USE_TIS=1 bash scripts/entrypoint/ray-job.sh examples/algorithms/score-centering/run-qwen3-0.6B-8xgpu.sh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd -P)"
RELAX_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." &>/dev/null && pwd -P)"
source "${RELAX_ROOT}/scripts/models/qwen3-0.6B.sh"
: "${MODEL_DIR:?Set MODEL_DIR to the model root}"
: "${DATA_DIR:?Set DATA_DIR to the Countdown JSONL directory}"

die() { echo "$*" >&2; exit 2; }

SMOKE_TEST="${SMOKE_TEST:-0}"
USE_SC="${USE_SC:-0}"
USE_TIS="${USE_TIS:-0}"
NUM_STEPS_PER_ROLLOUT="${NUM_STEPS_PER_ROLLOUT:-1}"
N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-8}"
[[ "$SMOKE_TEST" =~ ^[01]$ ]] || die "SMOKE_TEST must be 0 or 1"
if [[ "$SMOKE_TEST" == 1 ]]; then
    NUM_GPUS="${NUM_GPUS:-1}"
    ROLLOUT_DTYPE="${ROLLOUT_DTYPE:-bf16}"
    ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-8}"
    NUM_ROLLOUT="${NUM_ROLLOUT:-2}"
    ADVANTAGE_ESTIMATOR="${ADVANTAGE_ESTIMATOR:-grpo}"
else
    : "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"
    NUM_GPUS="${NUM_GPUS:-8}"
    ROLLOUT_DTYPE="${ROLLOUT_DTYPE:-fp8}"
    ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-64}"
    NUM_ROLLOUT="${NUM_ROLLOUT:-400}"
    ADVANTAGE_ESTIMATOR="${ADVANTAGE_ESTIMATOR:-rloo}"
fi

[[ "$NUM_GPUS" =~ ^[1248]$ ]] || die "NUM_GPUS must be 1, 2, 4 or 8"
[[ "$ROLLOUT_DTYPE" == bf16 || "$ROLLOUT_DTYPE" == fp8 ]] || die "ROLLOUT_DTYPE must be bf16 or fp8"
[[ "$USE_SC:$USE_TIS" =~ ^[01]:[01]$ ]] || die "USE_SC and USE_TIS must each be 0 or 1"
for key in ROLLOUT_BATCH_SIZE N_SAMPLES_PER_PROMPT NUM_STEPS_PER_ROLLOUT NUM_ROLLOUT; do
    [[ "${!key}" =~ ^[1-9][0-9]*$ ]] || die "$key must be a positive integer"
done
(( N_SAMPLES_PER_PROMPT >= 2 )) || die "Group advantages require at least two responses per prompt"
(( ROLLOUT_BATCH_SIZE % NUM_STEPS_PER_ROLLOUT == 0 )) || die "NUM_STEPS_PER_ROLLOUT must divide ROLLOUT_BATCH_SIZE"
global_batch_size=$((ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT / NUM_STEPS_PER_ROLLOUT))
(( global_batch_size % NUM_GPUS == 0 )) || die "Global batch size $global_batch_size must be divisible by DP=$NUM_GPUS"

if [[ "$USE_SC" == 1 ]]; then
    ADVANTAGE_ESTIMATOR=score_centering
fi
case "$ADVANTAGE_ESTIMATOR" in
    rloo)
        (( NUM_STEPS_PER_ROLLOUT == 1 )) || die "On-policy RLOO requires NUM_STEPS_PER_ROLLOUT=1"
        ARM=rloo ;;
    grpo) ARM=grpo ;;
    score_centering) ARM=sc ;;
    *) die "ADVANTAGE_ESTIMATOR must be rloo, grpo or score_centering" ;;
esac
if [[ "$USE_TIS" == 1 ]]; then
    ARM+=_tis
fi
# Recent Megatron versions require a positive seed. Keep seed 0 for the published FP8 recipe.
if [[ "$SMOKE_TEST" == 0 && "$ROLLOUT_DTYPE" == fp8 ]]; then
    SEED="${SEED:-0}"
else
    SEED="${SEED:-1234}"
fi
PROJECT_NAME="${PROJECT_NAME:-Relax/validation/pr440-native-countdown}"
EXP_NAME="${EXP_NAME:-qwen3-06b-countdown-${NUM_GPUS}gpu-${ARM}-s${SEED}}"
now=$(date -u +%Y%m%dT%H%M%SZ)
export RAY_NO_WAIT="${RAY_NO_WAIT-}"

MODEL="${MODEL_DIR}/Qwen3-0.6B"
SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 1 --sglang-mem-fraction-static 0.3
    --sglang-sampling-backend pytorch
)
if [[ "$ROLLOUT_DTYPE" == fp8 ]]; then
    HF_CHECKPOINT="${MODEL}-FP8"
    SGLANG_ARGS+=(--sglang-fp8-gemm-backend triton --sglang-kv-cache-dtype fp8_e4m3)
else
    HF_CHECKPOINT="$MODEL"
    SGLANG_ARGS+=(--sglang-kv-cache-dtype bfloat16)
fi
CKPT_ARGS=(
    --hf-checkpoint "$HF_CHECKPOINT" --ref-load "$MODEL"
    --megatron-to-hf-mode bridge --warm-hf-checkpoint-page-cache
)
ROLLOUT_ARGS=(
    --prompt-data "${DATA_DIR}/countdown-train.jsonl"
    --input-key prompt --label-key label --apply-chat-template
    --apply-chat-template-kwargs '{"enable_thinking":false}'
    --custom-rm-path examples.algorithms.score-centering.recipe.signed_reward
    --custom-generate-function-path examples.algorithms.score-centering.recipe.generate_bounded
    --rollout-seed 0 --num-rollout "$NUM_ROLLOUT"
    --rollout-batch-size "$ROLLOUT_BATCH_SIZE" --n-samples-per-prompt "$N_SAMPLES_PER_PROMPT"
    --num-steps-per-rollout "$NUM_STEPS_PER_ROLLOUT"
    --rollout-max-response-len 512 --rollout-temperature 1 --rollout-top-p 1 --rollout-top-k -1
    --balance-data --reward-num-workers 4 --reward-max-concurrency 8
)
EVAL_ARGS=()
METRICS_ARGS=()
if [[ "$SMOKE_TEST" == 1 ]]; then
    SGLANG_ARGS+=(--sglang-max-running-requests 16 --sglang-cuda-graph-max-bs-decode 16)
else
    CKPT_ARGS+=(
        --load "${SAVE_DIR}/${EXP_NAME}/checkpoint"
        --save "${SAVE_DIR}/${EXP_NAME}/checkpoint"
        --save-interval "${SAVE_INTERVAL:-100}" --max-actor-ckpt-to-keep 1
        --save-hf "${SAVE_DIR}/${EXP_NAME}/hf/{rollout_id}" --save-hf-dtype bf16
    )
    ROLLOUT_ARGS+=(--rollout-result-dir "${SAVE_DIR}/${EXP_NAME}/rollouts")
    EVAL_ARGS=(
        --eval-interval "${EVAL_INTERVAL:-25}"
        --eval-prompt-data dev "${DATA_DIR}/countdown-dev.jsonl"
        --n-samples-per-eval-prompt 8 --eval-temperature 1 --eval-top-p 1 --eval-top-k -1
        --eval-max-response-len 512
    )
    METRICS_ARGS=(
        --use-clearml --use-metrics-service
        --tb-project-name "$PROJECT_NAME" --tb-experiment-name "${EXP_NAME}-${now}"
    )
fi
ALGO_ARGS=(--advantage-estimator "$ADVANTAGE_ESTIMATOR" --kl-coef 0 --entropy-coef 0 --clip-grad 0)
if [[ "$ADVANTAGE_ESTIMATOR" == score_centering ]]; then
    ALGO_ARGS+=(--rollout-top-logprobs-num 128 --use-rollout-logprobs --get-mismatch-metrics)
    if [[ "$USE_TIS" == 1 ]]; then
        ALGO_ARGS+=(--score-centering-is tis --score-centering-tis-clip 2)
    else
        ALGO_ARGS+=(--score-centering-is none)
    fi
elif [[ "$USE_TIS" == 1 ]]; then
    ALGO_ARGS+=(--use-tis --tis-clip 2 --tis-clip-low 0)
fi
OPTIMIZER_ARGS=(
    --optimizer sgd --sgd-momentum 0 --lr 0.01 --lr-decay-style constant
    --weight-decay 0 --seed "$SEED" --bf16
)
PERF_ARGS=(
    --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1
    --expert-model-parallel-size 1 --expert-tensor-parallel-size 1
    --calculate-per-token-loss --use-dynamic-batch-size
    --max-tokens-per-gpu 4096 --log-probs-max-tokens-per-gpu 4096 --log-probs-chunk-size 4
    --update-weight-buffer-size 134217728 --train-memory-margin-bytes 536870912
    --recompute-loss-function --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
)
MISC_ARGS=(
    --attention-dropout 0 --hidden-dropout 0 --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32 --attention-backend flash
)
printf -v RESOURCE '{"actor":[1,%d],"rollout":[1,%d]}' "$NUM_GPUS" "$NUM_GPUS"
TRAIN_ARGS=(
    --resource "$RESOURCE" --max-staleness 0 --colocate
    --num-data-storage-units 1 --use-health-check
    "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${ROLLOUT_ARGS[@]}" "${EVAL_ARGS[@]}"
    "${ALGO_ARGS[@]}" "${OPTIMIZER_ARGS[@]}" "${PERF_ARGS[@]}" "${SGLANG_ARGS[@]}"
    "${METRICS_ARGS[@]}" "${MISC_ARGS[@]}" "$@"
)
echo "GPUs=$NUM_GPUS, global batch=$global_batch_size, updates per rollout=$NUM_STEPS_PER_ROLLOUT"
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' python -m relax.entrypoints.train "${TRAIN_ARGS[@]}"
    echo
    exit 0
fi

: "${RAY_ADDRESS:?Set RAY_ADDRESS to the Ray Jobs HTTP address}"
if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    export RELAX_SKIP_CLUSTER_CLEANUP="${RELAX_SKIP_CLUSTER_CLEANUP:-$SMOKE_TEST}"
    NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-}"
    source "${RELAX_ROOT}/scripts/entrypoint/ray-job.sh"
fi
# Probabilities must describe the distribution actually sampled, including FP8 effects.
RUNTIME_ENV_JSON=$(python - "$RUNTIME_ENV_JSON" <<'PY'
import json, sys
env = json.loads(sys.argv[1])
env["env_vars"]["SGLANG_RETURN_ORIGINAL_LOGPROB"] = "0"
print(json.dumps(env))
PY
)
mkdir -p "${SCRIPT_DIR}/log"
ray job submit ${RAY_NO_WAIT:+--no-wait} --address="$RAY_ADDRESS" \
    --submission-id "${SUBMISSION_ID:-${EXP_NAME}-${now}}" \
    ${WORKING_DIR:+--working-dir "$WORKING_DIR"} --runtime-env-json="$RUNTIME_ENV_JSON" \
    -- python -m relax.entrypoints.train "${TRAIN_ARGS[@]}" \
    2>&1 | tee "${SCRIPT_DIR}/log/${EXP_NAME}-${now}.log"
