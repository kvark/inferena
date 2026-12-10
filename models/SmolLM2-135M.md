---
layout: default
title: SmolLM2-135M
permalink: /models/SmolLM2-135M
---

# SmolLM2-135M

[HuggingFaceTB/SmolLM2-135M](https://hf.co/HuggingFaceTB/SmolLM2-135M) — 134.5M parameter decoder-only language model.

## Results

Benchmark config: seq_len=128, input=[0,1,...,127]. The full forward is a
128-token prefill. The minimal measurement is a stateless one-token forward
without a KV cache; it is not decode latency. The historical table below
predates the current timing and precision metadata; regenerate it from one
pinned revision before using it in a publication.

**RTX 5080 rows** were regenerated on 2026-12-10 in a single run of the
current harness (accelerated profile; at least 10 s warmup, median of 20
runs). Every engine with numbers there matches PyTorch's strict-f32
reference (<1% output and loss; <5% gradients where training runs);
"—" in the training column means the engine has no training path here.
Rows for other platforms are historical.

| Platform | Framework | Compile (s) | Prefill (ms) | Stateless 1-token (ms) | Training (ms) | Loss |
|----------|-----------|:-----------:|:------------:|:----------------------:|:-------------:|:----:|
| Intel Xeon @ 2.10GHz | [PyTorch 2.11.0+cu130](https://github.com/pytorch/pytorch/releases/tag/v2.11.0) (CPU) | 135.63 | 188 | **18** | **486** | 10.98 |
| | [ONNX Runtime 1.24.4](https://github.com/microsoft/onnxruntime) (CPU) | 65.50 | **118** | 20 | — | 10.98 |
| | [JAX 0.9.2](https://github.com/jax-ml/jax) (CPU) | 6.79 | 194 | 31 | 2107 | 10.98 |
| | [Candle](https://github.com/huggingface/candle/tree/6b4d8a1) (CPU) | **0.31** | 453 | 61 | — | 11.11 |
| | [Luminal](https://github.com/luminal-ai/luminal/tree/f32161d) (CPU) | 3.37 | 17006 | — | 14459 | 10.81 |
| | [Burn](https://github.com/tracel-ai/burn/tree/ed72d2b) (wgpu/Lavapipe) | ~~0.00~~ | ~~2369~~ | ~~320~~ | ~~5700~~ | ~~11.73~~ |
| | [Meganeura](https://github.com/kvark/meganeura/tree/0b91e08) (Vulkan/Lavapipe) | 7.29 | 3933 | 852 | 3651 | 10.99 |
| | [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/5a0ed51) (CPU) | 0.10 | 221 | 24 | — | 10.98 |
| AMD Radeon 890M Graphics | [PyTorch 2.10.0](https://github.com/pytorch/pytorch/releases/tag/v2.10.0) (ROCm 7.2.53210) | 51.07 | 64 | 27 | 119 | 8.35 |
| | [Burn](https://github.com/tracel-ai/burn/tree/ed72d2b) (wgpu/vulkan) | ~~0.00~~ | ~~182~~ | ~~31~~ | ~~206~~ | ~~11.55~~ |
| | [Inferi](https://github.com/dimforge/inferi) | ✗ | ✗ | ✗ | ✗ | |
| | [Meganeura](https://github.com/kvark/meganeura/tree/ef9c251) (Vulkan) | 0.59 | **26** | **9.1** | **92** | 8.64 |
| | [ONNX Runtime](https://github.com/microsoft/onnxruntime) | ✗ | ✗ | ✗ | ✗ | |
| Apple M3 | [PyTorch 2.11.0](https://github.com/pytorch/pytorch/releases/tag/v2.11.0) (MPS) | 0.00 | 356 | 71 | 699 | 8.35 |
| | [MLX](https://github.com/ml-explore/mlx) (MLX) | 0.00 | 97 | — | **253** | 8.64 |
| | [Candle](https://github.com/huggingface/candle/tree/6b4d8a1) (Metal) | ~~0.02~~ | ~~22~~ | ~~2.8~~ | ~~—~~ | ~~10.80~~ |
| | [Burn](https://github.com/tracel-ai/burn/tree/ed72d2b) (wgpu/metal) | ~~0.00~~ | ~~873~~ | ~~39~~ | ~~905~~ | ~~11.59~~ |
| | [Inferi](https://github.com/dimforge/inferi) | ✗ | ✗ | ✗ | ✗ | |
| | [Luminal](https://github.com/luminal-ai/luminal) | ✗ | ✗ | ✗ | ✗ | |
| | [Meganeura](https://github.com/kvark/meganeura/tree/ef9c251) (Metal) | 1.50 | 201 | **9.1** | 464 | 8.65 |
| | [GGML](https://github.com/ggerganov/ggml/tree/0.3.20) (Metal) | 0.38 | **49** | 11 | — | 8.69 |
| | [JAX](https://github.com/jax-ml/jax) (METAL) | ~~3.13~~ | ~~47~~ | ~~21~~ | ~~253~~ | ~~5.79~~ |
| NVIDIA GeForce RTX 5080 | [PyTorch 2.13.0+cu130](https://github.com/pytorch/pytorch/releases/tag/v2.13.0) (CUDA 13.0) | 35.85 | 2.5 | 1.5 | **7.1** | 6.03 |
| | [Candle](https://github.com/huggingface/candle/tree/31f35b1) (CUDA) | **0.05** | 8.9 | 2.6 | — | 6.01 |
| | [Burn](https://github.com/tracel-ai/burn/tree/406374e) (wgpu (vulkan)) | 0.30 | 50 | 20 | 127 | 6.01 |
| | [Luminal](https://github.com/luminal-ai/luminal) | — | — | — | — | |
| | [Meganeura](https://github.com/kvark/meganeura/tree/dc363ad) (Vulkan) | 68.26 | 2.3 | 1.1 | 8.7 | 6.01 |
| | [GGML](https://github.com/ggerganov/ggml/tree/0.3.34) (Vulkan) | 0.13 | 9.0 | 1.5 | — | 6.01 |
| | [ONNX Runtime 1.27.0](https://github.com/microsoft/onnxruntime) (CUDAExecutionProvider) | 3.39 | 3.1 | 2.3 | — | 6.01 |
| | [MAX 26.7.0](https://github.com/modular/modular) (CUDA) | 44.03 | 3.7 | **0.8** | — | 6.02 |
| | [JAX 0.11.0](https://github.com/jax-ml/jax) (CUDA) | 16.17 | **2.1** | 1.5 | 11 | 6.01 |
| NVIDIA GeForce RTX 3050 (Windows) | [PyTorch 2.11.0+cu128](https://github.com/pytorch/pytorch/releases/tag/v2.11.0) (CUDA 12.8) | 0.00 | **11** | 5.1 | **51** | 8.35 |
| | [Burn](https://github.com/tracel-ai/burn/tree/ed72d2b) (wgpu/vulkan) | ~~0.00~~ | ~~125~~ | ~~28~~ | ~~138~~ | ~~11.76~~ |
| | [Inferi](https://github.com/dimforge/inferi) | ✗ | ✗ | ✗ | ✗ | |
| | [Meganeura](https://github.com/kvark/meganeura/tree/ef9c251) (Vulkan/DX12) | 1.40 | 13 | **3.6** | 58 | 8.63 |
| | [GGML](https://github.com/ggerganov/ggml/tree/0.3.4) (CUDA) | 0.31 | 132 | 5.9 | — | 8.69 |
| | [ONNX Runtime](https://github.com/microsoft/onnxruntime) (CUDAExecutionProvider) | ~~39.92~~ | ~~18~~ | ~~14~~ | ~~—~~ | ~~6.01~~ |
| | [JAX](https://github.com/jax-ml/jax) | ✗ | ✗ | ✗ | ✗ | |
| Intel(R) Graphics (RPL-U) | [PyTorch 2.11.0+xpu](https://github.com/pytorch/pytorch/releases/tag/v2.11.0) (CPU) | 0.00 | 541 | 126 | 1130 | 8.35 |
| | [Candle](https://github.com/huggingface/candle/tree/6b4d8a1) (CPU) | ~~0.41~~ | ~~524~~ | ~~76~~ | ~~—~~ | ~~12.16~~ |
| | [Burn](https://github.com/tracel-ai/burn/tree/ed72d2b) (wgpu/vulkan) | ~~0.00~~ | ~~604~~ | ~~83~~ | ~~1437~~ | ~~11.79~~ |
| | [Inferi](https://github.com/dimforge/inferi/tree/a8b1df8) (Vulkan) | ~~1.06~~ | ~~25769~~ | ~~9.1~~ | ~~—~~ | ~~15.16~~ |
| | [Luminal](https://github.com/luminal-ai/luminal/tree/f32161d) (CPU) | ~~3.57~~ | ~~15551~~ | ~~—~~ | ~~15473~~ | ~~10.81~~ |
| | [Meganeura](https://github.com/kvark/meganeura/tree/8042e00) (Vulkan) | 1.74 | **172** | 52 | **700** | 8.64 |
| | [GGML](https://github.com/ggerganov/ggml/tree/0.3.20) (CPU) | 0.11 | 433 | **33** | — | 8.69 |
| | [ONNX Runtime](https://github.com/microsoft/onnxruntime) (CPUExecutionProvider) | ~~66.86~~ | ~~381~~ | ~~64~~ | ~~—~~ | ~~6.01~~ |
| | [MAX](https://github.com/modular/modular) | ✗ | ✗ | ✗ | ✗ | |
| | [JAX](https://github.com/jax-ml/jax) (CPU) | ~~9.97~~ | ~~589~~ | ~~176~~ | ~~1412~~ | ~~5.79~~ |
| AMD Radeon RX 7900 XT | [PyTorch 2.10.0+rocm7.1](https://github.com/pytorch/pytorch/releases/tag/v2.10.0) (ROCm 7.1.25424) | 73.03 | 10 | 6.8 | 23 | 8.35 |
| | [Burn](https://github.com/tracel-ai/burn/tree/ed72d2b) (wgpu/vulkan) | ~~0.00~~ | ~~172~~ | ~~25~~ | ~~181~~ | ~~11.76~~ |
| | [Inferi](https://github.com/dimforge/inferi) | ✗ | ✗ | ✗ | ✗ | |
| | [Meganeura](https://github.com/kvark/meganeura/tree/8042e00) (Vulkan) | 0.99 | **7.3** | **2.1** | **21** | 8.64 |
| | [GGML](https://github.com/ggerganov/ggml/tree/0.3.20) (ROCm) | **0.11** | 259 | 3.4 | — | 8.69 |
| | [MAX](https://github.com/modular/modular) | — | — | — | — | |

**Historical correctness note:** the old validator sampled the first 16
flattened logits, all from sequence position 0, and could accept a backend
when only its loss was close. Those PASS/CLOSE labels are not
publication-grade. The current harness samples across the complete output and
requires both output and loss agreement, plus gradient-norm agreement when
available.

**MAX rows:** the earlier RTX 5080 and RX 7900 XT MAX rows were withdrawn.
That runner could not read the bf16 checkpoint and silently ran all-zero
weights (loss 10.80 = ln 49152) on the CPU while reporting "GPU", so its
timings were meaningless. The rewritten runner is in the RTX 5080 group
above; the inference-only comparison below adds its precision details.

### MAX, current harness (RTX 5080, 2026-12-09)

All three engines ran in one harness invocation (`--inference-only`,
accelerated profile; 10 s warmup, median of 20 runs; cold compile caches),
checked against PyTorch's strict-f32 reference. MAX has no autograd, so
there is no training column.

| Engine | Precision | Compile (s) | Prefill (ms) | Stateless 1-token (ms) | Logit drift vs f32 | Loss |
|--------|-----------|:-----------:|:------------:|:----------------------:|:------------------:|:----:|
| [PyTorch 2.13.0+cu130](https://github.com/pytorch/pytorch/releases/tag/v2.13.0) (CUDA 13.0) | bf16 autocast | **16.1** | **2.48** | 1.46 | 1.02% | 6.03 |
| [Meganeura](https://github.com/kvark/meganeura/tree/567028b) (Vulkan) | qualified f32/f16/bf16 search | 33.6 | 3.07 | 1.12 | **0.07%** | 6.01 |
| [MAX 26.7.0](https://github.com/modular/modular) (CUDA) | bf16 matmuls, f32 residual/norms | 43.7 | 3.65 | **0.79** | 0.94% | 6.02 |

- **Strict f32 is unavailable on NVIDIA.** MAX's f32 matmul shows 7.7e-4
  relative error (TF32 inputs) with no switch to disable it, so the runner
  refuses `--strict`. In the same session's strict run, PyTorch prefill was
  4.80 ms and Meganeura 4.93 ms.
- **Precision policy.** The default mirrors PyTorch autocast. MAX's
  serving-style all-bf16 policy (`INFERENA_MAX_PRECISION=bf16`) is slightly
  faster (3.47 / 0.74 ms) but drifts 1.96%, which the harness rejects.
- **Graph.** q/k/v and gate/up projections are fused at load time, as in
  MAX's own Llama pipeline, and attention uses `flash_attention_gpu` with
  native grouped-query heads.
- **Where the prefill gap comes from.** On sm_120, MAX routes every narrow
  GEMM (N ≤ ~960: fused QKV, o_proj, down_proj) to a vendored Ampere
  CUTLASS `wmma` kernel preceded by a 14.7 µs device memset — 35% of GPU
  time. `flash_attention_gpu` also falls back to separate QKᵀ / softmax / PV
  kernels on this architecture. Without the memsets MAX would be roughly at
  PyTorch's prefill time.

## Architecture

LLaMA-family transformer with Grouped Query Attention:

| Parameter | Value |
|-----------|-------|
| Hidden size | 576 |
| Layers | 30 |
| Attention heads | 9 (3 KV heads, GQA) |
| FFN intermediate | 1536 |
| Vocab size | 49152 |
| Context length | 8192 |
| Activations | SiLU / SwiGLU |
| Normalization | RMSNorm |
| Position encoding | RoPE, θ=100000 |

## What this exercises

- Matrix multiplications (Q/K/V projections, FFN up/gate/down)
- Grouped Query Attention with causal masking
- Rotary Position Embeddings
- RMSNorm (2 per layer, 60 total)
- SwiGLU activation fusion
- Embedding lookup + tied lm_head

## Caveats

- **PyTorch** and **Meganeura** load real model weights and run the full
  architecture — their outputs match.
- **Candle** runs the real LLaMA architecture with the same safetensors
  weights, but its `forward()` returns last-position logits only (private
  fields prevent getting all-position logits). Loss is computed on 1
  position vs 128 for others — hence DIFFERENT MODEL in correctness check.
  Timing is valid. Backward not yet wired.
- **Burn** and **Luminal** use a simplified model (single-head attention,
  no RoPE/RMSNorm) with random weights.
- Luminal backward is estimated as a second forward pass.
