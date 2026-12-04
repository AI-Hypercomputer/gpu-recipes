# Serve and benchmark NVIDIA Nemotron 3.5 Decision 8B on G4 with vLLM

This recipe serves NVIDIA Nemotron 3.5 Decision 8B (`NemotronForDecision`, 8.49B dense bidirectional Transformer) on GKE G4 (`nvidia-rtx-pro-6000`, 96 GB GDDR7, SM 120) with vLLM.

Nemotron 3.5 Decision scores typed questions (`choice`, `noul`, `score`) over a state, through `/v1/systemone` and `/v1/decisions`. Because the model allocates no KV cache (`is_causal: false`, `use_cache: false`) and fits on a single 96 GB RTX PRO 6000 in BF16 or FP8, deploy stateless 1-GPU replicas behind a Kubernetes Service or raw-JSON pass-through Gateway instead of KV-aware routing.

> [!NOTE]
> On GKE nodes running NVIDIA driver `580.x` (CUDA 13.0) with a CUDA 13.2+ vLLM container whose FlashAttention-2 binary lacks native `sm_120` cubins, set `VLLM_ENABLE_CUDA_COMPATIBILITY=1` (default in `vllm-deployment.yaml`; no `LD_LIBRARY_PATH` override is needed with `vllm serve`). Remove `VLLM_ENABLE_CUDA_COMPATIBILITY=1` once the host driver moves to `R595+`, or omit it and pass `--attention-backend TRITON_ATTN` as a fallback.

> [!IMPORTANT]
> Configure any HTTP proxy or gateway in front of `/v1/systemone` for raw JSON pass-through. Sorting keys alphabetically inside `choice.criteria` can alter model outputs.

<a name="table-of-contents"></a>
## Table of Contents

* [1. Environment](#environment)
* [2. What the Recipe Configures](#configuration)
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
* Node boot disk: provision at least `--disk-size=200` for single-replica nodes (image layers plus one `~16 GiB` checkpoint and compile cache). When scaling to 8 pod-scoped `emptyDir` replicas on a single `g4-standard-384` node (`~127 GiB` cached weights plus unpacked image), provision at least `--disk-size=300`, attach Local SSDs with `--ephemeral-storage-local-ssd=count=32` (`count=4` on `g4-standard-48`; omitting `count` attaches zero Local SSDs on G4), or switch `model-cache` in `vllm-deployment.yaml` to a node-shared `hostPath`.
* vLLM container with `NemotronForDecision` support (`vllm >= 0.34`, CUDA 13.2). Replace `<VLLM_IMAGE>` and `<MODEL_URI>` in [`vllm-deployment.yaml`](vllm-deployment.yaml) with the published GA container digest and model reference.

<a name="configuration"></a>
## 2. What the Recipe Configures

[Back to Top](#table-of-contents)

| File | Purpose |
| :--- | :--- |
| [`vllm-deployment.yaml`](vllm-deployment.yaml) | Single-GPU GKE Deployment and ClusterIP Service serving `/v1/systemone` and `/v1/decisions` on port `8000`. |
| [`bench_systemone.py`](bench_systemone.py) | Stdlib-only closed-loop `/v1/systemone` concurrency sweep and boundary probe script. |

Key serving flags and options in `vllm-deployment.yaml`:

* `--hf-overrides.decision_attention_layout state_sees_own_question` (default, unpacked) reads the state independently with each question for the highest accuracy, especially on long inputs and policy checks. To trade a small amount of accuracy for lower latency on long multi-question requests, switch to `--hf-overrides.decision_attention_layout state_sees_no_questions` (packed), which reads the state once across all questions in a request.
* `--quantization fp8_per_tensor` with `--dtype bfloat16` quantizes the BF16 checkpoint to per-tensor FP8 at load on SM 120, reducing weight memory relative to BF16. Remove `--quantization fp8_per_tensor` to serve reference BF16 precision from the same checkpoint.
* `--max-model-len 131072 --max-num-batched-tokens 131072` prevents HTTP 400 errors on prompts longer than 8,192 tokens because bidirectional attention disables chunked prefill.
* `VLLM_ENABLE_CUDA_COMPATIBILITY=1` activates the container's CUDA 13.2 forward-compatibility library on GKE `580.x` drivers for default `FLASH_ATTN` without modifying `LD_LIBRARY_PATH`. Remove `VLLM_ENABLE_CUDA_COMPATIBILITY=1` once GKE node drivers reach `R595+` (or once FlashAttention-2 ships native `sm_120` cubins). To run without CUDA compatibility on `580.x`, remove `VLLM_ENABLE_CUDA_COMPATIBILITY` and add `--attention-backend TRITON_ATTN` as a fallback.
* Horizontal scaling uses `spec.replicas` (up to 8 replicas per `g4-standard-384` node) with zero inter-GPU communication.
* Cap per-replica concurrency at your gateway or autoscaler rather than relying on `--max-num-seqs 1024` to avoid unbounded queueing latency.
* `/v1/systemone` enforces a 256-option cap per `choice` question, and `/v1/decisions` enforces a 26-option cap.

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

If your model URI pulls from Hugging Face, create `hf-secret` to avoid anonymous download rate limits:

```bash
export HF_TOKEN="<YOUR_HUGGINGFACE_TOKEN>"

kubectl create secret generic hf-secret \
  --from-literal=hf_api_token="${HF_TOKEN}" \
  --dry-run=client -o yaml | kubectl apply -f -
```

<a name="deploy"></a>
## 4. Deploy on GKE

[Back to Top](#table-of-contents)

1. Set `<VLLM_IMAGE>` and `<MODEL_URI>` in `vllm-deployment.yaml`, then apply the manifest:

```bash
cd "${RECIPE_ROOT}"
kubectl apply -f vllm-deployment.yaml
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

3. To scale across all 8 GPUs on a `g4-standard-384` node (increase `maxUnavailable` in `vllm-deployment.yaml` for parallel rollouts):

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

[`bench_systemone.py`](bench_systemone.py) uses Python stdlib only and checks `/v1/systemone` sweeps plus `/v1/decisions`, long-context, and 256/257 option-ceiling probes:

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
```

<a name="bench-aiperf"></a>
### 5.2. Benchmarking with NVIDIA AIPerf (Optional)

You can also benchmark `/v1/systemone` with [AIPerf](https://github.com/ai-dynamo/aiperf) (`>= 0.13.0`) using its `raw` endpoint and `inputs-json` payload loader. Export a payload file with `bench_systemone.py --export-aiperf-inputs` (or supply your own `{"data": [{"session_id": ..., "payloads": [...]}]}` JSON). Pass `--extra-inputs response_field:id` so AIPerf's `raw` endpoint extracts non-OpenAI `/v1/systemone` JSON responses, and point `--tokenizer` at `<MODEL_URI>` (using `hf-secret` if gated) or a local tokenizer directory. With `--endpoint-type raw`, AIPerf records request throughput, latency percentiles, and error rate, while OpenAI chat token-throughput fields remain unset for `/v1/systemone`:

```bash
kubectl exec nemotron-bench-client -- pip install -q "aiperf>=0.13.0"

# Generate 64 multi-question payloads (4,096-token state, 8 questions per request):
kubectl exec nemotron-bench-client -- python3 /tmp/bench_systemone.py \
  --model nemotron-decide \
  --questions-per-req 8 \
  --state-tokens 4096 \
  --min-requests 64 \
  --export-aiperf-inputs /tmp/aiperf_inputs.json

kubectl exec nemotron-bench-client -- aiperf profile \
  --url http://nemotron-3-5-decision-vllm:8000 \
  --endpoint-type raw \
  --endpoint /v1/systemone \
  --custom-dataset-type inputs-json \
  --input-file /tmp/aiperf_inputs.json \
  --extra-inputs response_field:id \
  --model nemotron-decide \
  --tokenizer "<MODEL_URI>" \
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
kubectl delete -f "${RECIPE_ROOT}/vllm-deployment.yaml" --ignore-not-found
kubectl delete pod nemotron-bench-client --ignore-not-found
kubectl delete secret hf-secret --ignore-not-found
```
