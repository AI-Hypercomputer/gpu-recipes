<!-- mdformat global-off -->
# Pretrain Wan 2.2 TI2V-5B (BF16, 32 GPUs, GBS=64) on A4X (GB200) GKE with Megatron-Bridge (NeMo 26.08)

This recipe benchmarks **Wan 2.2 TI2V-5B** (`5.02B` parameters, the Wan 2.2 video-diffusion backbone used by LingBot-VA) on **32× NVIDIA GB200** (8 nodes, single NVLink subblock) on GKE using **Megatron-Bridge** in `nvcr.io/nvidia/nemo:26.08.01`.

## Model Architecture (`Wan2.2-TI2V-5B`)

Matches the official [`Wan-Video/Wan2.2`](https://github.com/Wan-Video/Wan2.2/blob/main/wan/configs/wan_ti2v_5B.py) `ti2v_5B` DiT architecture (`5.02B` parameters):

- `num_layers = 30`, `hidden_size = 3072`, `ffn_hidden_size = 14336`, `num_attention_heads = 24` (`head_dim = 128`)
- `crossattn_emb_size = 3072`, `text_len = 512`, `text_dim = 4096` (UMT5-XXL)
- `in_channels = 48`, `out_channels = 48` (Wan 2.2 high-compression `4×16×16` VAE, `z_dim = 48`)
- `patch_size = (1, 2, 2)`, `qk_layernorm = True`, `RMSNorm`, non-gated GELU FFN, 3D RoPE

### Latent Shape & Sequence Length

- **Default (720p @ 24fps, 121 frames)**: `704×1280×121` → VAE `(4, 16, 16)` gives `F=31, H=44, W=80` → patch `(1, 2, 2)` gives `seq_length = (31 × 44 × 80) / 4 = 27,280` tokens (`~1,551 TFLOPs/sample` fwd+bwd).
- **81-frame 720p override**: pass `dataset.F_latents=21` → `F=21, H=44, W=80` → `seq_length = 18,480` tokens.

## Verified Performance (32× GB200, `a4x-baker`, NeMo 26.08.01)

Parallelism: `TP=1, PP=1, CP=1, Megatron-FSDP=True` (`DP=32`), `GBS=64, MBS=1`, BF16 compute & BF16 grad reduce (FP32 master weights), activation recompute disabled (`null`).

| Configuration | Latents (`F×H×W`, `C=48`) | `seq_length` | Step Time (steps 5–30) | Model TFLOP/s/GPU | MFU (2450 TFLOP/s peak) | Peak Alloc / Reserved HBM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 720p @ 121 frames (native) | `31×44×80` | `27,280` | `3.359 s` (±0.008 s) | `923.65` | **37.70%** | `139.29 / 139.96 GB` |
| 720p @ 81 frames (`dataset.F_latents=21`) | `21×44×80` | `18,480` | `1.918 s` (±0.005 s) | `908.80` | **37.09%** | `96.15 / 96.49 GB` |

## Run the recipe

```bash
export WORKLOAD_NAME=$USER-a4x-wan22-ti2v-5b-8node
export KUEUE_NAME=tas-lq

helm install $WORKLOAD_NAME . -f values.yaml \
  --set-file workload_launcher=launcher.sh \
  --set queue=${KUEUE_NAME}
```

To run the 81-frame 720p variant:

```bash
helm install $WORKLOAD_NAME . -f values.yaml \
  --set-file workload_launcher=launcher.sh \
  --set queue=${KUEUE_NAME} \
  --set workload.arguments[0]="dataset.F_latents=21"
```

### Clean up

```bash
helm uninstall $WORKLOAD_NAME
```
