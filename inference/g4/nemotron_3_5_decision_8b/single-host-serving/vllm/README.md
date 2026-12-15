# Serve and benchmark NVIDIA Nemotron 3.5 Decision 8B on G4 with vLLM

This recipe serves NVIDIA Nemotron 3.5 Decision 8B (`NemotronForDecision`, 8.49B dense bidirectional Transformer) on GKE G4 (`nvidia-rtx-pro-6000`, 96 GB GDDR7, SM 120) with vLLM.

Nemotron 3.5 Decision scores typed questions (`choice`, `noul`, `score`) over a state, through `/v1/systemone` and `/v1/decisions`. Because the model allocates no KV cache (`is_causal: false`, `use_cache: false`) and fits on a single 96 GB RTX PRO 6000 in BF16, FP8, or NVFP4, deploy stateless 1-GPU replicas behind a Kubernetes Service or raw-JSON pass-through Gateway instead of KV-aware routing.

Public checkpoints are published on Hugging Face ([`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4) and [`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16)) and in [Google Cloud Model Garden](https://console.cloud.google.com/agent-platform/publishers/nvidia/model-garden/nemotron-3.5).

> [!NOTE]
> On GKE nodes running NVIDIA driver `580.x` (CUDA 13.0) with a CUDA 13.2+ vLLM container whose FlashAttention-2 binary lacks native `sm_120` cubins, set `VLLM_ENABLE_CUDA_COMPATIBILITY=1` (default in both manifests; no `LD_LIBRARY_PATH` override is needed with `vllm serve`). Remove `VLLM_ENABLE_CUDA_COMPATIBILITY=1` once the host driver moves to `R595+`, or omit it and pass `--attention-backend TRITON_ATTN` as a fallback for unpacked requests only (packed requests require `FLASH_ATTN` and return HTTP 400 on `TRITON_ATTN`).

> [!IMPORTANT]
> Configure any HTTP proxy or gateway in front of `/v1/systemone` for raw JSON pass-through. Sorting keys alphabetically inside `choice.criteria` can alter model outputs.

<a name="table-of-contents"></a>
## Table of Contents

* [1. Environment](#environment)
* [2. What the Recipe Configures](#configuration)
  * [2.1. Precision Options](#precision-options)
  * [2.2. Packing Options and Attention Backend](#packing-options)
* [3. Environment Setup](#environment-setup)
  * [3.1. Clone the Repository](#clone-repo)
  * [3.2. Connect to your GKE Cluster](#connect-cluster)
  * [3.3. Create Hugging Face Secret (Optional)](#setup-hf-secret)
* [4. Deploy on GKE](#deploy)
* [5. Validate and Benchmark `/v1/systemone`](#benchmark)
  * [5.1. Quick Sweep and Boundary Checks (`bench_systemone.py`)](#bench-systemone)
  * [5.2. Benchmarking with NVIDIA AIPerf (Optional)](#bench-aiperf)
* [6. Cleanup](#cleanup)

<a name="environment"></a>
## 1. Environment

[Back to Top](#table-of-contents)

* GKE with Container-Optimized OS and NVIDIA GPU driver `580.x` (CUDA 13.0; tested on `580.105.08` and `580.173.02`).
* G4 node pool (`g4-standard-48` with 1x NVIDIA RTX PRO 6000 Blackwell Server Edition, or `g4-standard-384` with 8x RTX PRO 6000 for multi-replica horizontal scaling).
* Node boot disk for NVFP4: each replica caches `~7 GiB` (`~56 GiB` across 8 pod-scoped `emptyDir` replicas on one `g4-standard-384` node, plus unpacked container image layers); `--disk-size=200` covers both single-replica and 8-replica NVFP4 deployments.
* Node boot disk for BF16 or FP8 at load: each replica caches `~16 GiB` (`~127 GiB` across 8 pod-scoped `emptyDir` replicas on one `g4-standard-384` node). Provision at least `--disk-size=200` for single-replica nodes and at least `--disk-size=400` for 8-replica nodes, attach Local SSDs with `--ephemeral-storage-local-ssd=count=32` (`count=4` on `g4-standard-48`; omitting `count` attaches zero Local SSDs on G4), or switch `model-cache` in the manifest to a node-shared `hostPath`.
* Public vLLM container [`vllm/vllm-openai:nemotron-3.5-decision-8b`](https://hub.docker.com/r/vllm/vllm-openai/tags?name=nemotron-3.5-decision-8b) (`vllm >= 0.35`, CUDA 13.2). One container image serves NVFP4 (`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4`), FP8 at load, and BF16 (`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`). Both manifests are preconfigured with these public assets; pin the image by digest for production rollouts.

<a name="configuration"></a>
## 2. What the Recipe Configures

[Back to Top](#table-of-contents)

| File | Purpose |
| :--- | :--- |
| [`vllm-deployment-nvfp4.yaml`](vllm-deployment-nvfp4.yaml) | Single-GPU GKE Deployment and ClusterIP Service for the NVFP4 checkpoint on Blackwell (`VLLM_BATCH_INVARIANT=1`, no `--dtype` or `--quantization`). |
| [`vllm-deployment.yaml`](vllm-deployment.yaml) | Single-GPU GKE Deployment and ClusterIP Service for the BF16 checkpoint quantized to FP8 at load (`--quantization fp8_per_tensor`) or served in BF16. |
| [`bench_systemone.py`](bench_systemone.py) | Stdlib-only closed-loop `/v1/systemone` concurrency sweep, boundary probe, and AIPerf `inputs-json` exporter. |

Apply one manifest per namespace because both create the same `nemotron-3-5-decision-vllm` Deployment and ClusterIP Service on port `8000`. Both manifests share these operational defaults:

* `--max-model-len 131072 --max-num-batched-tokens 131072` keeps the serving limit aligned with the checkpoint maximum so requests above 8,192 tokens do not fail with HTTP 400 when bidirectional attention disables chunked prefill. The serving limit only controls which requests the server accepts. Check the model card for validated input lengths, and verify decision quality on your own long inputs before relying on requests near the limit.
* `VLLM_ENABLE_CUDA_COMPATIBILITY=1` activates the container's CUDA 13.2 forward-compatibility library on GKE `580.x` drivers for default `FLASH_ATTN` without modifying `LD_LIBRARY_PATH`. Remove `VLLM_ENABLE_CUDA_COMPATIBILITY=1` once GKE node drivers reach `R595+` (or once FlashAttention-2 ships native `sm_120` cubins).
* Horizontal scaling uses `spec.replicas` (up to 8 replicas per `g4-standard-384` node) with zero inter-GPU communication.
* Cap per-replica concurrency at your gateway or autoscaler rather than relying on `--max-num-seqs 1024` to avoid unbounded queueing latency.
* `/v1/systemone` enforces a 256-option cap per `choice` question, and `/v1/decisions` enforces a 26-option cap.

<a name="precision-options"></a>
### 2.1. Precision Options

The same vLLM container image serves all three precisions. Pick the manifest that matches your checkpoint and accuracy or throughput goal:

| Precision | Manifest | Checkpoint | Key settings | Accuracy and speed profile |
| :--- | :--- | :--- | :--- | :--- |
| NVFP4 (highest throughput on Blackwell) | [`vllm-deployment-nvfp4.yaml`](vllm-deployment-nvfp4.yaml) | [`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4) | Omit `--dtype` and `--quantization`; set `VLLM_BATCH_INVARIANT=1` on RTX PRO 6000 | Close to BF16 accuracy; highest throughput and lowest GPU weight memory on Blackwell GPUs. |
| FP8 at load | [`vllm-deployment.yaml`](vllm-deployment.yaml) | [`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) | `--dtype bfloat16 --quantization fp8_per_tensor` | Very close to BF16 accuracy; higher throughput and lower GPU weight memory than BF16. |
| BF16 | [`vllm-deployment.yaml`](vllm-deployment.yaml) | [`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) | `--dtype bfloat16` (remove `--quantization fp8_per_tensor`) | Reference accuracy baseline. |

On NVIDIA RTX PRO 6000, set `VLLM_BATCH_INVARIANT=1` when serving the NVFP4 checkpoint (already set in `vllm-deployment-nvfp4.yaml`). Without `VLLM_BATCH_INVARIANT=1`, NVFP4 answers for the same question can shift depending on other questions in the batch. With `VLLM_BATCH_INVARIANT=1`, a question returns identical probabilities whether asked alone or batched with other questions. This variable is not needed for BF16 or FP8 at load.

<a name="packing-options"></a>
### 2.2. Packing Options and Attention Backend

A `/v1/systemone` request can ask several questions about one state using either the unpacked or packed attention layout across NVFP4, FP8 at load, and BF16:

| Layout | Value | How the state is read | Accuracy and speed profile |
| :--- | :--- | :--- | :--- |
| Unpacked (default) | `state_sees_own_question` | Once per question | Highest accuracy, especially on long inputs and policy checks. |
| Packed | `state_sees_no_questions` | Once for all questions in the request | Similar accuracy on short inputs and lower accuracy on long inputs; substantially faster on long multi-question requests. |

You can choose the layout in two ways:

* Set the server default with `--hf-overrides.decision_attention_layout` in the Deployment manifest (`state_sees_own_question` by default, or `state_sees_no_questions`).
* Override the layout per request on `/v1/systemone` by adding `read_kwargs` to the JSON request body without changing the server configuration.

Example `/v1/systemone` request overriding to packed layout per request:

```json
{
  "model": "nemotron-decide",
  "state": "Customer says: I was charged twice for my order and want a refund.",
  "questions": {
    "refund": {
      "type": "noul",
      "instructions": "Is the customer asking for a refund?"
    },
    "team": {
      "type": "choice",
      "instructions": "Which team should handle this ticket?",
      "criteria": {
        "billing": "payments and refunds",
        "shipping": "delivery problems",
        "tech": "technical issues"
      }
    }
  },
  "read_kwargs": {
    "decision_attention_layout": "state_sees_no_questions"
  }
}
```

Packed requests require the default `FLASH_ATTN` backend. If you run without `VLLM_ENABLE_CUDA_COMPATIBILITY=1` on GKE `580.x` drivers by passing `--attention-backend TRITON_ATTN` as a fallback, unpacked requests are served normally while packed requests return HTTP 400 by design.

<a name="environment-setup"></a>
## 3. Environment Setup

[Back to Top](#table-of-contents)

<a name="clone-repo"></a>
### 3.1. Clone the Repository

```bash
git clone https://github.com/AI-Hypercomputer/gpu-recipes.git
cd gpu-recipes
export RECIPE_ROOT="$(pwd)/inference/g4/nemotron_3_5_decision_8b/single-host-serving/vllm"
```

<a name="connect-cluster"></a>
### 3.2. Connect to your GKE Cluster

```bash
export PROJECT_ID="<PROJECT_ID>"
export CLUSTER_LOCATION="<CLUSTER_ZONE_OR_REGION>"
export CLUSTER_NAME="<CLUSTER_NAME>"

gcloud config set project "${PROJECT_ID}"
gcloud container clusters get-credentials "${CLUSTER_NAME}" --location "${CLUSTER_LOCATION}"
```

<a name="setup-hf-secret"></a>
### 3.3. Create Hugging Face Secret (Optional)

Both Hugging Face checkpoints are public and ungated, so anonymous pulls work out of the box. Optionally create `hf-secret` to avoid anonymous Hugging Face Hub download rate limits:

```bash
export HF_TOKEN="<YOUR_HUGGINGFACE_TOKEN>"

kubectl create secret generic hf-secret \
  --from-literal=hf_api_token="${HF_TOKEN}" \
  --dry-run=client -o yaml | kubectl apply -f -
```

<a name="deploy"></a>
## 4. Deploy on GKE

[Back to Top](#table-of-contents)

1. Apply your chosen manifest. Both manifests reference `vllm/vllm-openai:nemotron-3.5-decision-8b` and the public Hugging Face model IDs directly. Use [`vllm-deployment-nvfp4.yaml`](vllm-deployment-nvfp4.yaml) for the NVFP4 checkpoint (highest throughput on Blackwell G4), or [`vllm-deployment.yaml`](vllm-deployment.yaml) for FP8 at load (or BF16 by removing `--quantization fp8_per_tensor`):

```bash
cd "${RECIPE_ROOT}"

# NVFP4 checkpoint (highest throughput on Blackwell):
kubectl apply -f vllm-deployment-nvfp4.yaml

# BF16 checkpoint served as FP8 at load (or BF16 without --quantization):
# kubectl apply -f vllm-deployment.yaml

kubectl rollout status deployment/nemotron-3-5-decision-vllm --timeout=900s
```

2. Send a warmup and smoke request via port-forward (the first request after `/health` triggers one-time kernel warmup and runs slower than subsequent warm requests):

```bash
kubectl port-forward svc/nemotron-3-5-decision-vllm 8000:8000 &
PF_PID=$!
sleep 2

curl -sS http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nemotron-decide",
    "state": "Customer says: I was charged twice for my order and want a refund.",
    "questions": {
      "team": {
        "type": "choice",
        "instructions": "Which team should handle this ticket?",
        "criteria": {
          "billing": "payments and refunds",
          "shipping": "delivery problems",
          "tech": "technical issues"
        }
      },
      "refund": {
        "type": "noul",
        "instructions": "Is the customer asking for a refund?"
      },
      "severity": {
        "type": "score",
        "instructions": "How severe is the problem for the customer?",
        "criteria": ["Minor annoyance", "Needs attention", "Critical"]
      }
    }
  }'

kill "${PF_PID}"
```

3. To scale across all 8 GPUs on a `g4-standard-384` node (increase `maxUnavailable` in the Deployment manifest for parallel rollouts):

```bash
kubectl scale deployment/nemotron-3-5-decision-vllm --replicas=8
```

<a name="benchmark"></a>
## 5. Validate and Benchmark `/v1/systemone`

[Back to Top](#table-of-contents)

Run the benchmark client from an in-cluster CPU pod on a non-GPU system node to eliminate wide-area network RTT (if your cluster has GPU nodes only, add a `nvidia.com/gpu:NoSchedule` toleration or run via `kubectl port-forward`):

```bash
kubectl run nemotron-bench-client \
  --image=python:3.11 \
  --restart=Never \
  --overrides='{"spec":{"containers":[{"name":"nemotron-bench-client","image":"python:3.11","command":["sleep","infinity"],"env":[{"name":"HF_TOKEN","valueFrom":{"secretKeyRef":{"name":"hf-secret","key":"hf_api_token","optional":true}}}],"resources":{"requests":{"cpu":"4","memory":"4Gi"}}}]}}'
kubectl wait --for=condition=Ready pod/nemotron-bench-client --timeout=120s
kubectl cp "${RECIPE_ROOT}/bench_systemone.py" nemotron-bench-client:/tmp/bench_systemone.py
```

<a name="bench-systemone"></a>
### 5.1. Quick Sweep and Boundary Checks (`bench_systemone.py`)

[`bench_systemone.py`](bench_systemone.py) uses Python stdlib only and checks `/v1/systemone` sweeps plus `/v1/decisions`, long-context, and 256/257 option-ceiling probes. Pass `--decision-attention-layout state_sees_no_questions` (or `state_sees_own_question`) to attach a per-request `read_kwargs` layout override to `/v1/systemone` requests while leaving `/v1/decisions` unchanged:

```bash
# Short-prompt Q=3 sweep plus /v1/decisions, 2K-32K context, and 256/257 option probes
# (any --state-tokens <= 250 sends the base ticket, ~510 input tokens across 3 questions):
kubectl exec nemotron-bench-client -- python3 /tmp/bench_systemone.py \
  --base-url http://nemotron-3-5-decision-vllm:8000 \
  --model nemotron-decide \
  --questions-per-req 3 \
  --state-tokens 200 \
  --concurrencies 1,4,8,16,32,64 \
  --min-requests 120 \
  --warmup 5 \
  --boundaries

# Long-context 16K sweep (~16K input tokens per request):
kubectl exec nemotron-bench-client -- python3 /tmp/bench_systemone.py \
  --base-url http://nemotron-3-5-decision-vllm:8000 \
  --model nemotron-decide \
  --questions-per-req 1 \
  --state-tokens 16270 \
  --concurrencies 1,4 \
  --min-requests 16 \
  --warmup 5

# Optional per-request packed sweep (4K state, 8 questions per request, FLASH_ATTN backend):
kubectl exec nemotron-bench-client -- python3 /tmp/bench_systemone.py \
  --base-url http://nemotron-3-5-decision-vllm:8000 \
  --model nemotron-decide \
  --questions-per-req 8 \
  --state-tokens 4096 \
  --concurrencies 1,4,8,16 \
  --min-requests 64 \
  --warmup 5 \
  --decision-attention-layout state_sees_no_questions
```

<a name="bench-aiperf"></a>
### 5.2. Benchmarking with NVIDIA AIPerf (Optional)

You can also benchmark `/v1/systemone` with [AIPerf](https://github.com/ai-dynamo/aiperf) (`>= 0.13.0`) using its `raw` endpoint and `inputs-json` payload loader. Export a payload file with `bench_systemone.py --export-aiperf-inputs` (optionally adding `--decision-attention-layout state_sees_no_questions` to include per-request `read_kwargs`) or supply your own `{"data": [{"session_id": ..., "payloads": [...]}]}` JSON. Pass `--extra-inputs response_field:id` so AIPerf's `raw` endpoint extracts non-OpenAI `/v1/systemone` JSON responses, and point `--tokenizer` at `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` (or `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`, or a local tokenizer directory). With `--endpoint-type raw`, AIPerf records request throughput, latency percentiles, and error rate, while OpenAI chat token-throughput fields remain unset for `/v1/systemone`:

```bash
kubectl exec nemotron-bench-client -- pip install -q "aiperf>=0.13.0"

# Generate 64 packed multi-question payloads (4,096-token state, 8 questions per request; requires FLASH_ATTN, omit --decision-attention-layout on TRITON_ATTN):
kubectl exec nemotron-bench-client -- python3 /tmp/bench_systemone.py \
  --model nemotron-decide \
  --questions-per-req 8 \
  --state-tokens 4096 \
  --min-requests 64 \
  --decision-attention-layout state_sees_no_questions \
  --export-aiperf-inputs /tmp/aiperf_inputs.json

kubectl exec nemotron-bench-client -- aiperf profile \
  --url http://nemotron-3-5-decision-vllm:8000 \
  --endpoint-type raw \
  --endpoint /v1/systemone \
  --custom-dataset-type inputs-json \
  --input-file /tmp/aiperf_inputs.json \
  --extra-inputs response_field:id \
  --model nemotron-decide \
  --tokenizer "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4" \
  --use-server-token-count \
  --concurrency 8 \
  --warmup-request-count 8 \
  --request-count 64 \
  --artifact-dir /tmp/aiperf_out
```

<a name="cleanup"></a>
## 6. Cleanup

[Back to Top](#table-of-contents)

```bash
kubectl delete deployment,service -l app=nemotron-3-5-decision-vllm --ignore-not-found
kubectl delete pod nemotron-bench-client --ignore-not-found
kubectl delete secret hf-secret --ignore-not-found
```
