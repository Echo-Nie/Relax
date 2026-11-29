#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Invoke once per arm inside its private Ray instance. --plan only prints the training command.
set -eo pipefail
source "${RELAX_ENV_SH:?Set RELAX_ENV_SH to the environment setup script}"
repo=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$repo"
source scripts/models/qwen35-35B-A3B.sh
: "${FP8_MODEL:?}" "${BF16_MODEL:?}" "${PROMPT_SET:?}" "${RUN_DIR:?}" "${EXP_MODE:?}"
name="${PROJECT_RUN:?}-$EXP_MODE"
method=(--advantage-estimator grpo --get-mismatch-metrics --custom-tis-function-path relax.backends.megatron.loss.vanilla_tis_function --tis-clip-low 1 --tis-clip 1)
case "$EXP_MODE" in
    vanilla) ;;
    r3) method+=(--use-rollout-routing-replay) ;;
    r3_sr) method+=(--use-rollout-routing-replay --use-rollout-sampling-replay) ;;
    r3_sc) method=(--use-rollout-routing-replay --advantage-estimator score_centering --score-centering-is none --rollout-top-logprobs-num 128 --get-mismatch-metrics) ;;
    *) echo "Unknown EXP_MODE=$EXP_MODE" >&2; exit 2 ;;
esac
system_prompt="A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer here </answer>"
train=(python -m relax.entrypoints.train
    --resource '{"actor":[1,8],"rollout":[1,8]}' --max-staleness 0 --num-data-storage-units 1 --colocate
    "${MODEL_ARGS[@]}"
    --hf-checkpoint "$BF16_MODEL" --sglang-hf-checkpoint "$FP8_MODEL" --megatron-to-hf-mode bridge --warm-hf-checkpoint-page-cache
    --prompt-data "$PROMPT_SET" --input-key prompt --label-key label --multimodal-keys '{"image":"image"}'
    --apply-chat-template --system-prompt "$system_prompt" --rollout-shuffle --rm-type openr1mm
    --num-rollout "${NUM_ROLLOUT:-100}" --rollout-batch-size 64 --n-samples-per-prompt 8 --global-batch-size 512
    --rollout-max-response-len 2048 --rollout-max-prompt-len 2048 --rollout-temperature 1
    --seed 0 --rollout-seed 0 --sglang-random-seed 0 --rollout-top-p 0.95 --rollout-top-k 64 --sglang-sampling-backend pytorch
    --use-streaming-dataset --balance-data --use-fault-tolerance --no-rope-fusion
    --tensor-model-parallel-size 2 --sequence-parallel --pipeline-model-parallel-size 1 --context-parallel-size 1
    --expert-model-parallel-size 8 --expert-tensor-parallel-size 1 --calculate-per-token-loss
    --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
    --use-dynamic-batch-size --max-tokens-per-gpu 8192 --moe-token-dispatcher-type flex --moe-flex-dispatcher-backend deepep
    --true-on-policy-mode --kl-loss-coef 0 --entropy-coef 0 --eps-clip 0.2 --eps-clip-high 0.28 "${method[@]}"
    --optimizer adam --lr "${LR:-1e-6}" --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98
    --optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer
    --moe-router-load-balancing-type none --moe-aux-loss-coeff 0
    # Share the checkpoint's FP32 block-scale layout across online weight updates and FP8 inference.
    # Compile inside the actor; forked Inductor workers can inherit a locked ProcessPoolExecutor.
    --train-env-vars '{"SGLANG_ENABLE_JIT_DEEPGEMM":"0","TORCHINDUCTOR_COMPILE_THREADS":"1"}'
    --rollout-num-gpus-per-engine 2 --sglang-mem-fraction-static 0.8
    --sglang-fp8-gemm-backend triton --sglang-moe-runner-backend triton
    --attention-dropout 0 --hidden-dropout 0 --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 --attention-backend flash
    --use-clearml --use-metrics-service --use-tensorboard --tensorboard-dir "$RUN_DIR/tensorboard"
    --tb-project-name "${PROJECT_NAME:-Relax/OpenR1MM-Qwen35-MoE}" --tb-experiment-name "$name"
)
if [[ ${1:-} == --plan ]]; then
    printf '%s\0' "${train[@]}"
    exit 0
fi
: "${INSTANCE:?}" "${JOB_ID:?}" "${RUNTIME_ENV_FILE:?}"
python -c 'from pathlib import Path; import sys; from scripts.tools.sampling_replay_isolated import checked_state; checked_state(Path(sys.argv[1]), inside=True)' "$INSTANCE"
ray job submit --address http://127.0.0.1:8265 --submission-id "$JOB_ID" --no-wait \
    --runtime-env "$RUNTIME_ENV_FILE" -- "${train[@]}" 2>&1 | tee "$RUN_DIR/submit-$EXP_MODE.log"
