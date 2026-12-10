---
layout: default
title: SmolVLA
permalink: /models/SmolVLA
---

# SmolVLA Action Expert

[lerobot/smolvla_base](https://hf.co/lerobot/smolvla_base) — a matched
99,848,592-parameter SmolVLA-style action expert workload for robotics.

## Results

Benchmark config: batch=1, chunk_size=50, vlm_seq_len=16, float32,
deterministic matched weights, MSE loss.

The table below predates the current timing and validation metadata. Its
timings and historical `CLOSE` label are exploratory; regenerate the table
from one revision before using it in a publication.

**RTX 5080 rows** were regenerated on 2026-12-10 in a single run of the
current harness (accelerated profile; at least 10 s warmup, median of 20
runs). Every engine with numbers there matches PyTorch's strict-f32
reference (<1% output and loss; <5% gradients where training runs);
"—" in the training column means the engine has no training path here.
Rows for other platforms are historical.

| Platform | Framework | Compile (s) | Inference (ms) | Latency (ms) | Training (ms) | Loss |
|----------|-----------|:-----------:|:--------------:|:------------:|:-------------:|:----:|
| Intel Xeon @ 2.10GHz | [PyTorch 2.11.0+cu130](https://github.com/pytorch/pytorch/releases/tag/v2.11.0) (CPU) | 51.63 | **40** | **11** | **116** | 0.00 |
| | [Meganeura](https://github.com/kvark/meganeura/tree/0b91e08) (Vulkan/Lavapipe) | **2.75** | 696 | — | 3850 | 0.01 |
| | [ONNX Runtime](https://github.com/microsoft/onnxruntime) (CPU) | ✗ | ✗ | ✗ | ✗ | |
| | [JAX](https://github.com/jax-ml/jax) (CPU) | ✗ | ✗ | ✗ | ✗ | |
| | [Candle](https://github.com/huggingface/candle) (CPU) | ✗ | ✗ | ✗ | ✗ | |
| | [Burn](https://github.com/tracel-ai/burn) (wgpu) | ✗ | ✗ | ✗ | ✗ | |
| | [Luminal](https://github.com/luminal-ai/luminal) (CPU) | ✗ | ✗ | ✗ | ✗ | |
| AMD Radeon 890M Graphics | [PyTorch 2.10.0](https://github.com/pytorch/pytorch/releases/tag/v2.10.0) (ROCm 7.2.53210) | 19.72 | 27 | 14 | 49 | 0.00 |
| | [Candle](https://github.com/huggingface/candle) | — | — | — | — | |
| | [Burn](https://github.com/tracel-ai/burn) | — | — | — | — | |
| | [Inferi](https://github.com/dimforge/inferi) | ✗ | ✗ | ✗ | ✗ | |
| | [Luminal](https://github.com/luminal-ai/luminal) | — | — | — | — | |
| | [Meganeura](https://github.com/kvark/meganeura/tree/ef9c251) (Vulkan) | **0.12** | 15 | **6.7** | **47** | 0.00 |
| | [GGML](https://github.com/ggerganov/ggml) | — | — | — | — | |
| | [ONNX Runtime](https://github.com/microsoft/onnxruntime) (MIGraphXExecutionProvider) | 19.38 | **10** | — | — | 0.00 |
| Apple M3 | [PyTorch 2.11.0](https://github.com/pytorch/pytorch/releases/tag/v2.11.0) (MPS) | 0.00 | 173 | 9.1 | 117 | 0.00 |
| | [MLX](https://github.com/ml-explore/mlx) (MLX) | 0.00 | **13** | — | **24** | 0.00 |
| | [Candle](https://github.com/huggingface/candle) | — | — | — | — | |
| | [Burn](https://github.com/tracel-ai/burn) | — | — | — | — | |
| | [Inferi](https://github.com/dimforge/inferi) | ✗ | ✗ | ✗ | ✗ | |
| | [Luminal](https://github.com/luminal-ai/luminal) | — | — | — | — | |
| | [Meganeura](https://github.com/kvark/meganeura/tree/ef9c251) (Metal) | 0.12 | 34 | **6.4** | 170 | 0.00 |
| | [GGML](https://github.com/ggerganov/ggml) | — | — | — | — | |
| | [ONNX Runtime](https://github.com/microsoft/onnxruntime) (CoreMLExecutionProvider) | 7.96 | 86 | — | — | 0.00 |
| | [JAX](https://github.com/jax-ml/jax) (METAL) | 1.17 | 15 | — | 147 | 0.00 |
| NVIDIA GeForce RTX 5080 | [PyTorch 2.13.0+cu130](https://github.com/pytorch/pytorch/releases/tag/v2.13.0) (CUDA 13.0) | 19.91 | 1.3 | 1.0 | **3.1** | 0.00 |
| | [Candle](https://github.com/huggingface/candle) | — | — | — | — | |
| | [Burn](https://github.com/tracel-ai/burn) | — | — | — | — | |
| | [Luminal](https://github.com/luminal-ai/luminal) | — | — | — | — | |
| | [Meganeura](https://github.com/kvark/meganeura/tree/dc363ad) (Vulkan) | 71.91 | 1.2 | **0.8** | 3.5 | 0.00 |
| | [GGML](https://github.com/ggerganov/ggml) | — | — | — | — | |
| | [ONNX Runtime 1.27.0](https://github.com/microsoft/onnxruntime) (CUDAExecutionProvider) | **1.23** | 1.4 | 1.2 | — | 0.00 |
| | [MAX](https://github.com/modular/modular) | — | — | — | — | |
| | [JAX 0.11.0](https://github.com/jax-ml/jax) (CUDA) | 15.52 | **1.0** | 1.0 | 4.0 | 0.00 |
| NVIDIA GeForce RTX 3050 (Windows) | [PyTorch 2.11.0+cu128](https://github.com/pytorch/pytorch/releases/tag/v2.11.0) (CUDA 12.8) | 0.00 | **4.5** | 3.5 | **22** | 0.00 |
| | [Candle](https://github.com/huggingface/candle) | — | — | — | — | |
| | [Burn](https://github.com/tracel-ai/burn) | — | — | — | — | |
| | [Inferi](https://github.com/dimforge/inferi) | ✗ | ✗ | ✗ | ✗ | |
| | [Luminal](https://github.com/luminal-ai/luminal) | — | — | — | — | |
| | [Meganeura](https://github.com/kvark/meganeura/tree/ef9c251) (Vulkan/DX12) | 0.70 | 4.9 | **2.9** | 23 | 0.00 |
| | [GGML](https://github.com/ggerganov/ggml) | — | — | — | — | |
| | [ONNX Runtime](https://github.com/microsoft/onnxruntime) (CUDAExecutionProvider) | 4.14 | 4.9 | — | — | 0.00 |
| | [JAX](https://github.com/jax-ml/jax) | ✗ | ✗ | ✗ | ✗ | |
| Intel(R) Graphics (RPL-U) | [PyTorch 2.11.0+xpu](https://github.com/pytorch/pytorch/releases/tag/v2.11.0) (CPU) | 0.00 | 183 | 72 | 388 | 0.00 |
| | [Candle](https://github.com/huggingface/candle) | — | — | — | — | |
| | [Burn](https://github.com/tracel-ai/burn) | — | — | — | — | |
| | [Inferi](https://github.com/dimforge/inferi) | — | — | — | — | |
| | [Luminal](https://github.com/luminal-ai/luminal) | — | — | — | — | |
| | [Meganeura](https://github.com/kvark/meganeura/tree/8042e00) (Vulkan) | 0.39 | **73** | **40** | **222** | 0.00 |
| | [GGML](https://github.com/ggerganov/ggml) | — | — | — | — | |
| | [ONNX Runtime](https://github.com/microsoft/onnxruntime) (CPUExecutionProvider) | 10.33 | 86 | — | — | 0.00 |
| | [MAX](https://github.com/modular/modular) | ✗ | ✗ | ✗ | ✗ | |
| | [JAX](https://github.com/jax-ml/jax) (CPU) | 3.86 | 162 | — | 471 | 0.00 |
| AMD Radeon RX 7900 XT | [PyTorch 2.10.0+rocm7.1](https://github.com/pytorch/pytorch/releases/tag/v2.10.0) (ROCm 7.1.25424) | 9.23 | **4.8** | 4.1 | **8.1** | 0.00 |
| | [Candle](https://github.com/huggingface/candle) | — | — | — | — | |
| | [Burn](https://github.com/tracel-ai/burn) | — | — | — | — | |
| | [Inferi](https://github.com/dimforge/inferi) | ✗ | ✗ | ✗ | ✗ | |
| | [Luminal](https://github.com/luminal-ai/luminal) | — | — | — | — | |
| | [Meganeura](https://github.com/kvark/meganeura/tree/8042e00) (Vulkan) | **0.81** | 5.1 | **1.5** | 9.9 | 0.00 |
| | [GGML](https://github.com/ggerganov/ggml) | — | — | — | — | |
| | [MAX](https://github.com/modular/modular) | — | — | — | — | |

**Historical correctness:** PyTorch vs Meganeura was reported as **CLOSE**
(loss diff 1e-5, max error 4.6e-3) under the old validator. The current
harness rechecks output samples distributed across the tensor, loss, total
gradient norm, and per-parameter gradient norms.

**MAX rows:** withdrawn. The old runner executed on the CPU while reporting
"GPU" and used the retired sinusoidal initializer. The rewritten MAX runner
covers only the SmolLM2 family.

## Architecture

Transformer action expert with alternating self-attention and cross-attention:

| Parameter | Value |
|-----------|-------|
| Hidden size | 720 |
| Layers | 16 (even: self-attn, odd: cross-attn) |
| Query heads | 15 |
| KV heads | 5 (GQA) |
| Head dim | 64 |
| FFN intermediate | 2048 |
| Activations | SiLU / SwiGLU |
| Normalization | RMSNorm |
| Action dim | 32 |
| Chunk size | 50 |
| Parameters | 99,848,592 |

## What this exercises

Compared to [SmolLM2-135M](SmolLM2-135M):

- **Cross-attention** (action tokens attending to VLM context) — not just self-attention
- **Alternating attention patterns** (self-attn on even layers, cross-attn on odd)
- **Timestep conditioning** via sinusoidal embeddings concatenated to input
- **MSE loss** (regression) instead of cross-entropy (classification)
- **GQA with 15/5 heads** (different ratio than SmolLM2's 9/3)
- Exercises the same SwiGLU, RMSNorm, and matmul kernels as SmolLM2

This is the model that [Meganeura benchmarks against PyTorch](https://github.com/kvark/meganeura/tree/main/bench)
in its `compare.sh` pipeline.

## Caveats

- **PyTorch** and **Meganeura** implement the full action expert architecture
  and should produce matching outputs.
- **Burn** and **Luminal** do not implement this architecture yet (reported as ✗).
- Inputs are synthetic: random noisy actions, sinusoidal timestep, random VLM context.
