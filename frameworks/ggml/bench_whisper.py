#!/usr/bin/env python3
"""Whisper-tiny encoder benchmark via CTranslate2 (the faster-whisper engine).

Workload (identical to frameworks/pytorch/bench.py): the Whisper-tiny encoder
with the cross-framework name-seeded synthetic weights, a deterministic
(1, 80, 3000) sine mel input, output = encoder hidden state [1, 1500, 384],
loss = mean(output ** 2).

whisper.cpp itself does not expose encoder hidden states through any public
API, so the comparable tensor is produced with CTranslate2's
`Whisper.encode`, which is what faster-whisper runs underneath. The synthetic
HF model is converted in memory to a CTranslate2 spec (no tokenizer or
download needed). Inference only: CTranslate2 has no autograd.
"""

import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
import time

import numpy as np

PROTOCOL = "inferena-ggml-v2"
WARMUP_SECONDS = float(os.environ.get("INFERENA_WARMUP_SECONDS", "10"))

# Keep in sync with frameworks/pytorch/bench.py (_parameter_values et al.).
_INIT_AMPLITUDE = 0.024494898
_TRANSPOSED_SUFFIXES = ("q_proj.weight", "k_proj.weight", "v_proj.weight", "out_proj.weight",
                        "fc1.weight", "fc2.weight")


def log(msg):
    print(f"[ggml] {msg}", file=sys.stderr)


def _parameter_values(name, count, amplitude=_INIT_AMPLITUDE):
    """Rust-compatible wrapping-u32 hash of (name, index) -> uniform f32."""
    seed = 0
    for byte in name.encode("utf-8"):
        seed = (seed * 31 + byte) & 0xFFFFFFFF
    value = (np.arange(count, dtype=np.int64) & 0xFFFFFFFF) ^ seed
    value = ((value ^ (value >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    value = ((value ^ (value >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    value ^= value >> 16
    return ((value >> 8).astype(np.float32) * np.float32(1.0 / 8388608.0) - np.float32(1.0)) * np.float32(amplitude)


def build_synthetic_whisper():
    import torch
    from transformers import WhisperConfig, WhisperForConditionalGeneration

    config = WhisperConfig(
        d_model=384, encoder_layers=4, decoder_layers=4,
        encoder_attention_heads=6, decoder_attention_heads=6,
        encoder_ffn_dim=1536, decoder_ffn_dim=1536,
        vocab_size=51865, max_source_positions=1500,
        max_target_positions=448, num_mel_bins=80,
    )
    torch.manual_seed(0)  # decoder weights are unused by the encoder workload
    model = WhisperForConditionalGeneration(config)
    with torch.no_grad():
        for name, p in model.get_encoder().named_parameters():
            if name.endswith(_TRANSPOSED_SUFFIXES):
                out_f, in_f = p.shape
                p.copy_(torch.from_numpy(_parameter_values(name, p.numel()).reshape(in_f, out_f).T.copy()))
            else:
                p.copy_(torch.from_numpy(_parameter_values(name, p.numel()).reshape(tuple(p.shape))))
    return model


class _StubTokenizer:
    """The converter only needs a vocabulary; the encoder never uses it."""
    additional_special_tokens = []

    def __init__(self, vocab_size):
        self.vocab_size = vocab_size

    def get_vocab(self):
        return {f"<tok_{i}>": i for i in range(self.vocab_size)}


def mel_input():
    n_mels, mel_len = 80, 3000
    return np.sin(np.arange(n_mels * mel_len, dtype=np.float64) * 0.001).astype(np.float32).reshape(1, n_mels, mel_len)


def quantile(samples, q):
    ordered = sorted(samples)
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] * (1.0 - (pos - lo)) + ordered[hi] * (pos - lo)


def summary(samples):
    return {"median": quantile(samples, 0.5), "p25": quantile(samples, 0.25),
            "p75": quantile(samples, 0.75), "min": min(samples), "max": max(samples)}


def measure(fn, warmup_runs, measurement_runs):
    """Count- and time-bounded warmup, then host wall time per call.
    CTranslate2's encode() returns only after the device work completes."""
    last, samples, runs = None, [], 0
    start = time.perf_counter()
    while runs < warmup_runs or time.perf_counter() - start < WARMUP_SECONDS:
        last = fn()
        runs += 1
    warmup = {"runs": runs, "seconds": time.perf_counter() - start}
    for _ in range(measurement_runs):
        t0 = time.perf_counter()
        last = fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return last, samples, warmup


def strided_sample(flat, count=256):
    n = flat.size
    if n <= count:
        return flat.tolist()
    return [float(flat[i * (n - 1) // (count - 1)]) for i in range(count)]


def main():
    import ctranslate2
    from ctranslate2.converters.transformers import WhisperLoader

    strict = os.environ.get("INFERENA_STRICT", "0") == "1"
    training_requested = os.environ.get("INFERENA_INFERENCE_ONLY", "0") != "1"
    warmup_runs = int(os.environ.get("INFERENA_WARMUP_RUNS", "5"))
    measurement_runs = int(os.environ.get("INFERENA_MEASUREMENT_RUNS", "20"))

    # CTranslate2 supports only NVIDIA CUDA (no ROCm/Metal). A ROCm torch
    # build reports torch.cuda.is_available(), so ask ctranslate2 directly.
    device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    compute_type = "float32" if strict or device == "cpu" else "float16"
    log(f"device={device}, compute_type={compute_type}, profile={'strict-f32' if strict else 'accelerated'}")

    # compile_s: synthetic HF model -> CTranslate2 spec -> device load.
    ct2_dir = tempfile.mkdtemp(prefix="inferena_whisper_ct2_")
    try:
        t0 = time.perf_counter()
        hf_model = build_synthetic_whisper()
        spec = WhisperLoader()(hf_model, _StubTokenizer(hf_model.config.vocab_size))
        spec.validate()
        spec.optimize(quantization=None)
        spec.save(ct2_dir)
        del hf_model, spec
        model = ctranslate2.models.Whisper(ct2_dir, device=device, compute_type=compute_type)
        compile_s = time.perf_counter() - t0
    finally:
        shutil.rmtree(ct2_dir, ignore_errors=True)
    log(f"converted + loaded in {compile_s:.2f}s")

    mel = mel_input()
    if device == "cuda":
        import torch
        resident = torch.from_numpy(mel).cuda().contiguous()  # resident input, no per-call upload
        features = ctranslate2.StorageView.from_array(resident)
    else:
        features = ctranslate2.StorageView.from_array(mel)

    def forward():
        return model.encode(features, to_cpu=False)

    out, inf_samples, inf_warmup = measure(forward, warmup_runs, measurement_runs)
    if device == "cuda":
        import torch
        hidden = torch.as_tensor(out, device="cuda").float().cpu().numpy()
    else:
        hidden = np.array(out, dtype=np.float32)
    hidden = hidden.astype(np.float32)
    loss = float(np.mean(np.square(hidden.astype(np.float64))))
    log(f"inference median {quantile(inf_samples, 0.5):.3f} ms, output {list(hidden.shape)}, loss {loss:.9f}")

    # PyTorch's Whisper latency workload is the same full encoder call.
    _, lat_samples, lat_warmup = measure(forward, warmup_runs, measurement_runs)

    gpu_name = "cpu"
    if device == "cuda":
        try:
            import torch
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = "cuda"
    flat = hidden.astype("<f4").ravel()
    inf_summary, lat_summary = summary(inf_samples), summary(lat_samples)
    reduced = compute_type != "float32"
    result = {
        "framework": "ggml",
        "ctranslate2_version": ctranslate2.__version__,
        "model": "Whisper-tiny",
        "device": device,
        "gpu_name": gpu_name,
        "backend": f"faster-whisper (CTranslate2, {device.upper()})",
        "status": "partial" if training_requested else "ok",
        "training_unavailable": "CTranslate2 has no autograd; inference only" if training_requested else None,
        "protocol": {
            "name": PROTOCOL,
            "training_requested": training_requested,
            "training_supported": False,
            "warmup_runs": warmup_runs,
            "warmup_seconds": WARMUP_SECONDS,
            "warmup": {"inference": inf_warmup, "latency": lat_warmup},
            "measurement_runs": measurement_runs,
            "statistic": "median",
            "timing_scope": "host wall time of a blocking Whisper.encode; resident input; output left on device",
            "compile_scope": "synthetic HF model build + CTranslate2 conversion + model load",
            "engine": "CTranslate2 (faster-whisper); whisper.cpp exposes no encoder hidden state",
            "workload": "encoder only, (1, 80, 3000) mel, loss = mean(hidden ** 2)",
        },
        "precision": {
            "comparison_class": "strict-f32" if strict else "accelerated",
            "tensor_storage": "f16" if reduced else "f32",
            # CTranslate2 runs f16 GEMMs with f16 compute unless
            # CT2_CUDA_TRUE_FP16_GEMM=0 (library default: true).
            "accumulation": ("f16" if reduced and os.environ.get("CT2_CUDA_TRUE_FP16_GEMM", "1") != "0"
                             else "f32"),
            "output": "f16" if reduced else "f32",
            "reduced_precision_allowed": not strict,
            "compute_type": compute_type,
        },
        "environment": {"python_version": platform.python_version(), "platform": platform.platform()},
        "timings": {
            "compile_s": round(compile_s, 3),
            "inference_ms": round(inf_summary["median"], 3),
            "latency_ms": round(lat_summary["median"], 3),
            "training_ms": None,
        },
        "timing_samples_ms": {"inference": inf_samples, "latency": lat_samples, "training": None},
        "timing_summary_ms": {"inference": inf_summary, "latency": lat_summary, "training": None},
        "outputs": {
            "logits_hash": "sha256:" + hashlib.sha256(flat.tobytes()).hexdigest(),
            "output_shape": list(hidden.shape),
            "logits_sample": [round(v, 6) for v in strided_sample(flat)],
            "loss": round(loss, 6),
            "grad_norm": None,
            "gradient_norms": {},
        },
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
