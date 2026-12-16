#!/bin/bash
set -eo pipefail

usage() {
cat << EOF
usage: bash ./launcher.sh [config-override [config-override ...]]
config-override  (Optional) A Megatron-Bridge Hydra override. E.g. dataset.F_latents=21.
EOF
}

config_overrides=()
while [[ "$1" != "" ]]; do
  case $(grep -o "=" <<< "$1" | wc -l) in
    1)
      config_overrides+=("$1")
      ;;
    *)
      echo "Invalid config override: $1"
      usage
      exit 1
      ;;
  esac
  shift
done

if [[ -z "${config_overrides[*]}" ]]; then
  echo "No Megatron-Bridge config overrides specified"
else
  echo "Megatron-Bridge config overrides:"
  echo "  ${config_overrides[*]}"
fi

export LD_LIBRARY_PATH="/usr/local/cuda/compat/lib:/usr/lib/$(uname -m)-linux-gnu:${NCCL_PLUGIN_PATH}:${LD_LIBRARY_PATH}"
ldconfig "$LD_LIBRARY_PATH" || true

if [[ -n "${EXPLICIT_LOG_DIR}" ]]; then
  explicit_log_dir="${EXPLICIT_LOG_DIR}"
else
  explicit_log_dir="workload_logs"
fi
if [[ "$explicit_log_dir" != /* ]]; then
  explicit_log_dir="${PWD}/${explicit_log_dir}"
fi
mkdir -p "${explicit_log_dir}"
echo "Logging to ${explicit_log_dir}"

echo "Launching Torch distributed on node rank ${JOB_COMPLETION_INDEX} out of ${NNODES} nodes"

export NVTE_FWD_LAYERNORM_SM_MARGIN=16
export NVTE_BWD_LAYERNORM_SM_MARGIN=16
export NVTE_NORM_FWD_USE_CUDNN=1
export NVTE_NORM_BWD_USE_CUDNN=1
export NVTE_FUSED_ATTN=1

cd /opt/Megatron-Bridge

# Patch WanMockDataModule to generate 48-channel latents for Wan 2.2 TI2V-5B (4x16x16 VAE, z_dim=48).
python3 -c '
p = "/opt/Megatron-Bridge/src/megatron/bridge/diffusion/data/wan/wan_mock_datamodule.py"
with open(p, "r") as f:
    s = f.read()
old = "torch.randn(16, F_latents, H_latents, W_latents"
new = "torch.randn(48, F_latents, H_latents, W_latents"
if new not in s:
    assert old in s, f"Expected pattern not found in {p}"
    s = s.replace(old, new, 1)
    with open(p, "w") as f:
        f.write(s)
    print("Patched wan_mock_datamodule.py for 48-channel Wan 2.2 TI2V-5B latents")
'

worker_command=$(cat <<- EOM
  set -eo pipefail
  cd /opt/Megatron-Bridge
  export MEGATRON_CONFIG_LOCK_DIR="/tmp/\$LOCAL_RANK"
  mkdir -p "\$MEGATRON_CONFIG_LOCK_DIR"

  numactl \
    --cpunodebind=\$((LOCAL_RANK/2)) \
    --membind=\$((LOCAL_RANK/2)) \
  nice -10 \
  python scripts/performance/bootstrap.py \
    --model_family_name wan \
    --model_recipe_name wan_14b \
    --gpu gb200 \
    --num_gpus 32 \
    --gpus_per_node 4 \
    --compute_dtype bf16 \
    --domain diffusion \
    --global_batch_size 64 \
    --micro_batch_size 1 \
    --tensor_model_parallel_size 1 \
    --pipeline_model_parallel_size 1 \
    --context_parallel_size 1 \
    --use_megatron_fsdp true \
    --max_steps 30 \
    logger.log_throughput=True \
    logger.log_interval=1 \
    train.manual_gc_interval=100 \
    model.num_layers=30 \
    model.hidden_size=3072 \
    model.ffn_hidden_size=14336 \
    model.num_attention_heads=24 \
    model.crossattn_emb_size=3072 \
    model.in_channels=48 \
    model.out_channels=48 \
    model.patch_temporal=1 \
    model.patch_spatial=2 \
    model.recompute_granularity=null \
    model.recompute_method=null \
    model.recompute_num_layers=null \
    scheduler.lr_decay_style=constant \
    scheduler.lr_warmup_iters=0 \
    optimizer.lr=5e-6 \
    optimizer.min_lr=5e-6 \
    dataset.global_batch_size=64 \
    dataset.micro_batch_size=1 \
    dataset.F_latents=31 \
    dataset.H_latents=44 \
    dataset.W_latents=80 \
    dist.use_megatron_fsdp=True \
    checkpoint.ckpt_format=fsdp_dtensor \
    ${config_overrides[*]}
EOM
)

echo "$worker_command" > /tmp/worker_command.sh
chmod +x /tmp/worker_command.sh

torchrun \
  --nproc-per-node="${GPUS_PER_NODE:-4}" \
  --nnodes="${NNODES:-8}" \
  --node_rank="${JOB_COMPLETION_INDEX}" \
  --rdzv_id="${JOB_IDENTIFIER:-wan22-ti2v-5b}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  --no-python bash /tmp/worker_command.sh

if [[ "$JOB_COMPLETION_INDEX" == "0" && -n "${ARTIFACT_DIR}" ]]; then
  if mkdir -p "${ARTIFACT_DIR}" 2>/dev/null; then
    cp -r "${explicit_log_dir}"/* "${ARTIFACT_DIR}/" 2>/dev/null || true
    env > "${ARTIFACT_DIR}/environ.txt" 2>/dev/null || true
  fi
fi

echo "Training completed"
echo "Pod on $(hostname --fqdn) is exiting"
