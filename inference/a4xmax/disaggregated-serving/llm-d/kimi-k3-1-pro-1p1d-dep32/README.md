# Kimi-K3.1-Pro on A4X-MAX (NVIDIA GB300 NVL72) with vLLM: llm-d prefill/decode disaggregation (1P1D DEP32), Mooncake RDMA, AgentX benchmark

This recipe serves [`moonshotai/Kimi-K3.1-Pro`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) (~2.8T total / ~104B active hybrid MLA + KDA linear-attention MoE model) at **1,048,576 (`1M`) context length** with [vLLM](https://github.com/vllm-project/vllm) on GKE A4X-MAX (`a4x-max-highgpu-4g`, NVIDIA GB300 NVL72) using [llm-d](https://github.com/llm-d/llm-d) `v1.0.0` prefill/decode (P/D) disaggregation, and benchmarks it with the InferenceX **AgentX** agentic-coding workload.

- **Topology (1P1D DEP32 across 16 nodes / 64× GB300 GPUs)**:
  - **Prefill (`1× DEP32`, 8 nodes / 32 GPUs)**: one `LeaderWorkerSet` replica (`size: 8` nodes / 32 GPUs), tensor parallel 1 (TP1), data parallel 32 (`data_parallel_size_local=4` with `--data-parallel-hybrid-lb`), and expert parallel 32 (EP32) over Multi-Node NVLink (`ComputeDomain`), `deep_gemm_mega_moe` with EPLB (`symm_mem`), FP8 KV cache (`80 GiB`/GPU) with MXFP4 sparse indexer (`deep_select`), adaptive long-prefill chunking (`long_prefill_token_threshold=512`), `FULL_AND_PIECEWISE` CUDA graphs up to 2048 tokens, prefix caching enabled (`block-size=16384`, `prefix-match-unit=512`), and `DSpark` (`K=5`, `rejection_sample_method: "block"`) speculative decoding. Each of the 8 prefill pods serves its 4 local DP ranks on port `:8000`.
  - **Decode (`1× DEP32`, 8 nodes / 32 GPUs)**: one `LeaderWorkerSet` replica (`size: 8` nodes / 32 GPUs), TP1/DP32/EP32 (`data_parallel_size_local=4`, `--data-parallel-hybrid-lb`) over MNNVL, `deep_gemm_mega_moe` with EPLB, FP8 KV cache (`~91 GiB`/GPU), `latency_specialized` decode backend, `use-replayssm` for KDA linear-attention state replay, prefix caching enabled, CUDA graphs in multiples of 6 up to 192, and `DSpark` (`K=5`, `rejection_sample_method: "block"`) speculative decoding. Each of the 8 decode pods runs `vllm serve` on `:8001` behind an `llm-d-router-disagg-sidecar` (`routing-proxy`) container on `:8000`.
- **KV cache & transfer (`MultiConnector`: NIXL + Mooncake RDMA)**:
  - `NixlConnector` (`kv_buffer_device: "cuda"`) transfers freshly computed KV blocks from prefill to decode over GPUDirect RDMA RoCE (`mrdma.google.com`).
  - `MooncakeStoreConnector` connects all 64 engine ranks to a distributed **Mooncake RDMA DRAM store** (`160 GB` host DRAM segment per GPU rank = **10.24 TB** cluster-wide Tier-2 KV store coordinated by `mooncake_master` on `:8700`, `eviction_high_watermark_ratio=0.98`, `eviction_ratio=0.05`) with asynchronous prefetching (`lookup_prefetch_limit=16`, `store_chunk_size=4096`) and sliding-window draft tail caching so multi-turn prefixes are fetched over RDMA instead of recomputed.
- **Router (`llm-d v1.0.0`)**: the llm-d Endpoint Picker (EPP) in **standalone** mode paired with an Envoy proxy in the same pod, dynamically discovering all **16 endpoints** (8 prefill pods + 8 decode pods on `:8000`) without requiring Gateway API CRDs or a cloud load balancer:
  - **Prefill profile**: `active-request-scorer` (weight `16`), `queue-scorer` (weight `8`), and `session-affinity-scorer` (weight `4`, keyed on the `x-session-id` header with `evictionTtlSeconds: 1`).
  - **Decode profile**: `active-request-scorer` (weight `5`), `queue-scorer` (weight `3`), and `kv-cache-utilization-scorer` (weight `3`).
  - Scrapes only the three needed vLLM Prometheus metrics (`vllm:num_requests_waiting`, `vllm:num_requests_running`, `vllm:kv_cache_usage_perc`).
- **Client**: [`aiperf`](https://github.com/ai-dynamo/aiperf) running the `inferencex-agentx-mvp` scenario on the [`semianalysisai/cc-traces-weka-062126`](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126) 1M-context traces (multi-turn coding sessions averaging ~116k input tokens and ~900 output tokens per request), streaming, at **concurrency 960** for 3600 s after a per-lane warmup.

```mermaid
flowchart LR
  C["AgentX client (c=960)"] -->|":8000"| SVC["Service &lt;release&gt;-epp"]
  subgraph R["Pod: &lt;release&gt;-epp (router)"]
    E["Envoy :8081"] <-->|"ext_proc :9002"| P["EPP v1.0.0 :9002<br/>load + session-affinity routing"]
  end
  SVC --> E
  subgraph D["LWS: decode (1x 8 nodes = 32x GB300, DEP32 hybrid LB)"]
    S["8x routing-proxy sidecar :8000"] --> DE["8x vLLM decode :8001<br/>DP32/EP32 + DSpark K=5"]
  end
  subgraph PF["LWS: prefill (1x 8 nodes = 32x GB300, DEP32 hybrid LB)"]
    PE["8x vLLM prefill :8000<br/>DP32/EP32 + DSpark K=5"]
  end
  subgraph MC["Mooncake RDMA Store (10.24 TB Host DRAM)"]
    MM["mooncake_master :8700"]
  end
  P -.->|"metrics scrape :8000/metrics"| PE
  P -.->|"metrics scrape :8000/metrics"| S
  E -->|"x-gateway-destination-endpoint"| S
  S -->|"1. prefill pass :8000"| PE
  PE <==>|"RDMA Tier-2 KV"| MM
  DE <==>|"RDMA Tier-2 KV"| MM
  PE ==>|"2. NIXL / Mooncake RDMA KV transfer"| DE
```

For each request, the EPP selects one of the 8 prefill pods (balancing active in-flight load, queue depth, and short-TTL `x-session-id` affinity) and one of the 8 decode pods (balancing active load, queue depth, and KV-cache utilization). Envoy forwards the request to the `routing-proxy` sidecar (`:8000`) on the chosen decode pod, which runs the prefill pass on the chosen prefill pod (`:8000`), transfers the KV cache over GPUDirect RDMA (NIXL / Mooncake), and streams generated tokens from the local decode engine (`:8001`).

## Versions

This recipe was validated with:

| Component | Image |
| --- | --- |
| vLLM (prefill, decode, and Mooncake master) | `docker.io/vllm/vllm-openai:kimi-k31-mc-f4c9618@sha256:01257a77db1a749f97a542431d40c89cbec750c2f1585282e5975b4872ea7b19` |
| llm-d Endpoint Picker (EPP v1.0.0) | `ghcr.io/llm-d/llm-d-router-endpoint-picker:v1.0.0@sha256:024188e998f516879f68532016ca24fabca00afbdcc2af9a61b17634e197df2c` |
| llm-d routing sidecar (v1.0.0) | `ghcr.io/llm-d/llm-d-router-disagg-sidecar:v1.0.0@sha256:83cdf20199485329baca89b69d78f695735855ed93412aeaeec325d2374ced04` |
| Envoy | `docker.io/envoyproxy/envoy:distroless-v1.33.2` |
| Benchmark client (AIPerf AgentX) | `docker.io/library/python:3.12` (installs `aiperf` [`1dfaea5f`](https://github.com/ai-dynamo/aiperf/commit/1dfaea5fef059d32b7198b3da5325ae415be80c9) at startup) |

## Prerequisites

- A GKE cluster with **16 `a4x-max-highgpu-4g` (NVIDIA GB300 NVL72) nodes** (64 GPUs total) in the same NVLink domain, plus a system/CPU node (or spare capacity) for the router, Mooncake master, and client pods.
- [LeaderWorkerSet](https://lws.sigs.k8s.io/docs/installation/) controller installed on the cluster.
- NVIDIA DRA driver (`resource.nvidia.com/v1beta1` `ComputeDomain` for MNNVL) and GKE DRANET RDMA driver (`mrdma.google.com` `ResourceClaimTemplate` for `gpu0`..`gpu3` RoCE NICs) installed on the cluster.
- Egress from the cluster to Hugging Face, Docker Hub, `ghcr.io`, PyPI, and GitHub (unless weights and a pre-built `client.image` are pre-staged).
- A Hugging Face token with read access to `moonshotai/Kimi-K3.1-Pro`, `Inferact/Kimi-K3.1-Pro-DSpark`, and `semianalysisai/cc-traces-weka-062126`.

Placeholders in `values.yaml`:

| Value | Default | Set it to |
| --- | --- | --- |
| `hf_token` | `""` | Your Hugging Face token. Pass it with `--set hf_token=${HF_TOKEN}`. |
| `reservation` | `""` | Optional: your A4X-MAX GCE reservation name. |
| `node_selector` | `{}` | Optional: extra nodeSelector labels for GPU pods (e.g., `--set node_selector."cloud\.google\.com/gke-nodepool"=np-1`). |
| `service_account` | `""` | Optional: Kubernetes ServiceAccount for pods. |
| `kueue.queue_name`, `kueue.priority_class` | `""` | Optional: your Kueue LocalQueue and priority class, if the cluster uses Kueue. |
| `data_volume.host_path`, `model_path` | `""` | Optional: host directory on node local SSD (e.g., `/mnt/stateful_partition/kube-ephemeral-ssd/llmd-k3-cache`) and pre-staged model path (e.g., `/data/models/Kimi-K3.1-Pro`) to skip cold Hugging Face downloads across restarts. |
| `engine.image`, `client.image` | see [Versions](#versions) | Images your cluster can pull. |

## Deploy

### Configure kubectl to communicate with your cluster

```shell
gcloud container clusters get-credentials ${CLUSTER_NAME} --location=${LOCATION} --project=${PROJECT_ID}
```

### Install the chart

In this directory, run:

```shell
export RUN_NAME="kimi-k31-pd"
export HF_TOKEN="<YOUR_HF_TOKEN>"

helm install ${RUN_NAME} . --set hf_token=${HF_TOKEN}
```

If targeting a specific node pool (such as `np-1`) or pre-staged local SSD cache, pass:

```shell
helm install ${RUN_NAME} . \
  --set hf_token=${HF_TOKEN} \
  --set node_selector."cloud\.google\.com/gke-nodepool"=np-1 \
  --set data_volume.host_path=/mnt/stateful_partition/kube-ephemeral-ssd/llmd-k3-cache
```

The chart creates:
- `${RUN_NAME}-compute-domain` (`ComputeDomain` spanning 16 nodes) and `${RUN_NAME}-gke-rdma-claim-gb300` (`ResourceClaimTemplate`),
- `${RUN_NAME}-llm-d-mooncake-master` (`Deployment` + `Service`) and `${RUN_NAME}-llm-d-mooncake-config` (`ConfigMap`),
- `${RUN_NAME}-llm-d-prefill` (`LeaderWorkerSet`, `replicas: 1`, `size: 8` = 8 pods / 32 GPUs),
- `${RUN_NAME}-llm-d-decode` (`LeaderWorkerSet`, `replicas: 1`, `size: 8` = 8 pods / 32 GPUs, each with `vllm` on `:8001` and `routing-proxy` on `:8000`),
- `${RUN_NAME}-epp` (`Deployment` + `Service` on `:8000`, `:80`, and `:9090`) and `${RUN_NAME}-model-server-svc` (`Service` on `:8000`),
- `${RUN_NAME}-client` (`Job`).

Every object is labelled `app.kubernetes.io/instance=${RUN_NAME}`:

```shell
kubectl get pods -l app.kubernetes.io/instance=${RUN_NAME} -o wide
```

Monitor the prefill and decode leader startup logs:

```shell
kubectl logs -f ${RUN_NAME}-llm-d-prefill-0 -c vllm
kubectl logs -f ${RUN_NAME}-llm-d-decode-0 -c vllm
```

> [!IMPORTANT]
> Send traffic only to the `${RUN_NAME}-epp` Service (port `8000` or `80`). Sending traffic directly to decode port `8001` or to the prefill pods skips P/D disaggregation.

## Verify P/D, Mooncake RDMA, and NIXL KV Transfer

1. Confirm that the EPP discovered all 16 ready endpoints (8 prefill + 8 decode) and send a test chat completion request through the router:

   ```shell
   kubectl port-forward svc/${RUN_NAME}-epp 8000:8000 9090:9090 &
   curl -s http://localhost:9090/metrics | grep llm_d_epp_ready_endpoints
   curl -s http://localhost:8000/v1/models
   curl -s http://localhost:8000/v1/chat/completions \
     -H 'Content-Type: application/json' \
     -d '{
       "model": "moonshotai/Kimi-K3.1-Pro",
       "messages": [{"role": "user", "content": "Write a Python function to merge two sorted lists."}],
       "max_tokens": 256
     }'
   ```

2. Confirm that all 64 engine ranks registered with the Mooncake RDMA master and inspect the EPP router logs:

   ```shell
   kubectl logs deploy/${RUN_NAME}-llm-d-mooncake-master | tail -20
   kubectl logs deploy/${RUN_NAME}-epp -c router | tail -20
   ```

3. Confirm `DSpark` speculative decoding (`K=5`, block rejection) and prefix-cache hit metrics on the decode leader pod:

   ```shell
   kubectl logs ${RUN_NAME}-llm-d-decode-0 -c vllm | grep -E "SpecDecoding metrics|External prefix cache hit rate" | tail -10
   ```

## Run the Benchmark

The `${RUN_NAME}-client` Job waits until the EPP reports all 16 endpoints ready on `:9090/metrics` and `http://${RUN_NAME}-epp:8000/v1/chat/completions` serves a warmup completion, warms up each of the **960** concurrent agent lanes, runs the 3600 s measurement window against the 1M-context AgentX dataset (`semianalysis_cc_traces_weka_062126`), and prints an AIPerf JSON summary at the end:

```shell
kubectl logs -f job/${RUN_NAME}-client
```

### Customize the Benchmark

All settings live in [`values.yaml`](./values.yaml):

- `client.concurrency`, `client.benchmark_duration_s`, `client.warmup_requests_per_lane`: the AgentX load. Set `client.enabled=false` to deploy only the serving stack.
- `mooncake.protocol`, `mooncake.global_segment_size`, `mooncake.eviction_high_watermark_ratio`, `mooncake.eviction_ratio`, `mooncake.donor_replicas`: Mooncake distributed DRAM store configuration.
- `engine.env` / `engine.args`: environment variables and `vllm serve` flags shared by both prefill and decode engines. `prefill.*` and `decode.*` hold role-specific replica counts, KV-cache memory budgets, CUDA graph capture sizes, and `vllm serve` flags.
- [`files/epp-config.yaml`](./files/epp-config.yaml): the llm-d `v1.0.0` EPP scheduling profiles (`active-request-scorer`, `queue-scorer`, `session-affinity-scorer`, `kv-cache-utilization-scorer`, and `utilization-detector`).

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| Engine pods stay `Pending` with `untolerated taint` or node affinity mismatch | Verify that your GB300 node pool has 16 free nodes and pass `--set node_selector."cloud\.google\.com/gke-nodepool"=<POOL_NAME>` if needed. |
| Engine pods stay `ContainerCreating` waiting on `ResourceClaim` | Check `kubectl get resourceclaims` and verify that the GKE DRANET (`mrdma.google.com`) and NVIDIA `ComputeDomain` drivers are healthy on all 16 nodes. |
| `Couldn't instantiate the backend tokenizer` on startup | The leader and worker startup scripts prewarm `trust_remote_code` (`AutoConfig`, `AutoTokenizer`, `AutoProcessor`) in a single process before launching `vllm serve`. Ensure `engine.image` includes `sentencepiece` and `tiktoken` (pre-installed in the default image) and that cluster egress to Hugging Face is available unless weights and tokenizer files are pre-staged with `data_volume.hf_hub_offline=true`. |
| EPP reports fewer than 16 ready endpoints | Check `kubectl get pods -l app.kubernetes.io/instance=${RUN_NAME},app.kubernetes.io/name=llm-d-model-server` and `kubectl logs deploy/${RUN_NAME}-epp -c router`. All 8 prefill pods (`vllm` on `:8000`) and all 8 decode pods (`routing-proxy` on `:8000` -> `vllm` on `:8001`) must pass their readiness probes before the EPP routes traffic to them. |

## Cleanup

Remove all resources created by the chart with:

```shell
helm uninstall ${RUN_NAME}
```
