---
layout: default
title: Scaled Stable Diffusion 1.x U-Net
permalink: /models/StableDiffusion
---

# Scaled Stable Diffusion 1.x U-Net

The CLI retains the historical `StableDiffusion` workload name. The matched
PyTorch/Meganeura workload is now a scaled, conditioned latent-diffusion U-Net,
not the earlier generic convolutional U-Net and not the complete Stable
Diffusion 1.5 pipeline.

It retains the denoiser features that materially change the compiler workload:
timestep conditioning in every residual block, spatial self-attention,
77-token text cross-attention, transformer feed-forward blocks, convolutional
down/up paths, GroupNorm, and U-Net skip connections.

## Results

The previous table measured the superseded 5.29M-parameter convolution-only
workload and has been removed to prevent accidental comparison.

**RTX 5080 rows** were regenerated on 2026-12-10 in a single run of the
current harness (accelerated profile; at least 10 s warmup, median of 20
runs). Every engine with numbers there matches PyTorch's strict-f32
reference (<1% output and loss; <5% gradients where training runs);
"—" in the training column means the engine has no training path here.
Other platforms have not been rerun on this workload yet.

| Platform | Framework | Compile (s) | Inference (ms) | Latency (ms) | Training (ms) | Loss |
|----------|-----------|:-----------:|:--------------:|:------------:|:-------------:|:----:|
| NVIDIA GeForce RTX 5080 | [PyTorch 2.13.0+cu130](https://github.com/pytorch/pytorch/releases/tag/v2.13.0) (CUDA 13.0) | 25.04 | **0.6** | **0.6** | **2.0** | 0.50 |
| | [Candle](https://github.com/huggingface/candle/tree/31f35b1) (CUDA) | **0.06** | 2.5 | 2.5 | — | 0.50 |
| | [Burn](https://github.com/tracel-ai/burn) | — | — | — | — | |
| | [Luminal](https://github.com/luminal-ai/luminal) | — | — | — | — | |
| | [Meganeura](https://github.com/kvark/meganeura/tree/dc363ad) (Vulkan) | 71.52 | 0.8 | 0.8 | 2.1 | 0.50 |
| | [GGML](https://github.com/ggerganov/ggml) | — | — | — | — | |
| | [ONNX Runtime 1.27.0](https://github.com/microsoft/onnxruntime) (CUDAExecutionProvider) | 0.45 | 1.1 | 1.1 | — | 0.50 |
| | [MAX](https://github.com/modular/modular) | — | — | — | — | |
| | [JAX 0.11.0](https://github.com/jax-ml/jax) (CUDA) | 22.98 | 1.1 | 1.1 | 3.0 | 0.50 |

Freeze one Meganeura revision and rerun both practical-default and strict
configurations on every platform before publishing new results:

```bash
./run.sh -m StableDiffusion -f pytorch,meganeura
./run.sh -m StableDiffusion -f pytorch,meganeura --strict
```

During development, strict-f32 cross-engine validation on an NVIDIA RTX 5080
reached approximately `1.2e-5` forward relative L2 error and `8.1e-5`
per-parameter gradient-vector relative L2 error. These are correctness smoke
results from a dirty development revision, not frozen performance results.

The legacy Candle runner uses a much larger SD 1.5-like U-Net and is not
comparable to this matched workload.

## Matched architecture

| Component | Parameter | Value |
|-----------|-----------|-------|
| **U-Net** | Input/output channels | 4 (latent space) |
| | Base channels | 64 |
| | Channel multipliers | [1, 2, 4] |
| | Levels | 3 |
| | GroupNorm groups | 16 |
| | Parameters | 10,928,768 |
| **Conditioning** | Timestep input / MLP width | 64 / 256 |
| | Text context | 77 × 768 |
| **Attention** | Spatial resolutions | 16×16 and 8×8, plus middle block |
| | Head width | 32 |
| | Blocks | self-attention + text cross-attention + GELU FFN |
| **Input** | Latent | batch 1, 4 × 32 × 32 |
| | Training objective | MSE noise prediction |

Batch 1 is currently required because Meganeura's differentiable attention
primitive represents one sequence per operation. For this workload, inference
and latency therefore use the same shape.

## What this exercises

- 3×3 and 1×1 Conv2D, including stride-2 downsampling
- nearest-neighbor upsampling and channel-wise U-Net skip concatenation
- GroupNorm and token-wise LayerNorm
- timestep projection and spatial broadcast into residual blocks
- non-causal self-attention and 77-token cross-attention
- dense GELU feed-forward expansion and contraction
- end-to-end autodiff through the combined convolution/attention graph

This operator mix is intentionally complementary to the transformer-only
SmolLM2 and SmolVLA workloads.

## Scope and caveats

- This is a scaled research workload, not an SD 1.5 checkpoint-compatible
  architecture. SD 1.5's U-Net alone is roughly two orders of magnitude larger
  and contains more blocks.
- Only the denoising U-Net is represented. The VAE, CLIP text encoder,
  scheduler, classifier-free guidance, and iterative denoising loop are out of
  scope.
- The feed-forward activation is GELU rather than SD 1.x's GEGLU because the
  reduced workload stays within Meganeura's current primitive set.
- Inputs and parameters are deterministic synthetic values. The benchmark
  checks matched computation and gradients; it does not generate an image or
  make a quality claim.
- Normalization scales use identity initialization and normalization biases
  use zero initialization. Other parameters use matched canonical-name-seeded
  values at scale 0.02.
