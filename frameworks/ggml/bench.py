#!/usr/bin/env python3
"""llama.cpp benchmark wrapper for inferena.

Uses llama-cpp-python bindings for proper inference with logit output.
Backward pass is not supported (inference-only framework). Workload and loss
mirror frameworks/pytorch/bench.py: input_ids = arange(128), labels =
(i + 1) % vocab, f32 cross-entropy over all positions.
"""

import hashlib
import json
import os
import platform
import sys
import time

import numpy as np

PROTOCOL = "inferena-ggml-v2"
WARMUP_SECONDS = float(os.environ.get("INFERENA_WARMUP_SECONDS", "10"))
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1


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
    """Count- and time-bounded warmup, then host wall time per call. eval()
    blocks on the logits readback, so each sample is synchronized."""
    samples, runs = [], 0
    start = time.perf_counter()
    while runs < warmup_runs or time.perf_counter() - start < WARMUP_SECONDS:
        fn()
        runs += 1
    warmup = {"runs": runs, "seconds": time.perf_counter() - start}
    for _ in range(measurement_runs):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return samples, warmup


def cross_entropy(logits_2d, labels):
    x = logits_2d.astype(np.float64)
    mx = x.max(axis=-1, keepdims=True)
    lse = mx[:, 0] + np.log(np.exp(x - mx).sum(axis=-1))
    return float(np.mean(lse - x[np.arange(len(labels)), labels]))


def strided_sample(flat, count=256):
    n = flat.size
    if n <= count:
        return flat.tolist()
    return [float(flat[i * (n - 1) // (count - 1)]) for i in range(count)]


def main():
    if len(sys.argv) < 3:
        print("Usage: bench.py <model_name> <gguf_path>", file=sys.stderr)
        sys.exit(1)

    model_name = sys.argv[1]
    gguf_path = sys.argv[2]

    # On Windows, prebuilt CUDA wheels link against CUDA runtime DLLs that
    # aren't on PATH. PyTorch's CUDA wheels bundle them in torch/lib — expose
    # that directory so llama_cpp's CDLL load can resolve cudart/cublas.
    if sys.platform == "win32":
        try:
            import torch
            torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
            if os.path.isdir(torch_lib):
                os.add_dll_directory(torch_lib)
        except ImportError:
            pass

    strict = os.environ.get("INFERENA_STRICT", "0") == "1"
    if strict:
        # Engine defaults let the Vulkan backend run f32 matmuls through
        # f16 cooperative-matrix shaders (logits come back f16-rounded,
        # ~0.4% relative L2 vs f32). Strict mode turns those paths off; it
        # must happen before libggml-vulkan initialises.
        for knob in ("GGML_VK_DISABLE_COOPMAT", "GGML_VK_DISABLE_COOPMAT2", "GGML_VK_DISABLE_F16"):
            os.environ.setdefault(knob, "1")

    try:
        from llama_cpp import Llama
    except ImportError:
        print("[ggml] llama-cpp-python not installed (pip install llama-cpp-python)", file=sys.stderr)
        sys.exit(1)

    training_requested = os.environ.get("INFERENA_INFERENCE_ONLY", "0") != "1"
    warmup_runs = int(os.environ.get("INFERENA_WARMUP_RUNS", "5"))
    measurement_runs = int(os.environ.get("INFERENA_MEASUREMENT_RUNS", "20"))
    seq_len = 128

    # --- Load model ---
    # Offload all layers to GPU when available (-1 = all layers).
    n_gpu = -1
    try:
        from llama_cpp import llama_supports_gpu_offload
        if not llama_supports_gpu_offload():
            n_gpu = 0
    except (ImportError, AttributeError):
        n_gpu = 0

    # The KV cache is f16 by default in llama.cpp; strict mode keeps it f32.
    kv_type = GGML_TYPE_F32 if strict else GGML_TYPE_F16
    print(f"[llama-cpp] loading {gguf_path} (n_gpu_layers={n_gpu}, kv={'f32' if strict else 'f16'})...",
          file=sys.stderr)
    t0 = time.perf_counter()
    llm = Llama(
        model_path=gguf_path,
        n_ctx=seq_len + 1,
        n_batch=seq_len + 1,
        n_ubatch=seq_len + 1,
        logits_all=True,
        verbose=False,
        n_gpu_layers=n_gpu,
        type_k=kv_type,
        type_v=kv_type,
    )
    compile_s = time.perf_counter() - t0
    print(f"[llama-cpp] loaded in {compile_s:.2f}s", file=sys.stderr)

    # --- Deterministic input (same as frameworks/pytorch/bench.py) ---
    # Token ids go straight to llama_decode: no tokenizer, no BOS.
    vocab_size = llm.n_vocab()
    input_ids = list(range(seq_len))
    labels = np.array([(i + 1) % vocab_size for i in range(seq_len)])

    def prefill():
        # Stateless: reset() makes eval() drop the KV cache from position 0.
        llm.reset()
        llm.eval(input_ids)

    def one_token():
        llm.reset()
        llm.eval([0])

    print(f"[llama-cpp] timing prefill (seq_len={seq_len})...", file=sys.stderr)
    inf_samples, inf_warmup = measure(prefill, warmup_runs, measurement_runs)
    # llama-cpp-python copies every position's logits into llm.scores.
    logits = np.array(llm.scores[:seq_len], dtype=np.float32).reshape(1, seq_len, vocab_size)
    loss = cross_entropy(logits[0], labels)
    print(f"[llama-cpp] prefill median {quantile(inf_samples, 0.5):.3f} ms, loss {loss:.6f}", file=sys.stderr)

    lat_samples, lat_warmup = measure(one_token, warmup_runs, measurement_runs)
    print(f"[llama-cpp] one-token median {quantile(lat_samples, 0.5):.3f} ms", file=sys.stderr)

    backend, gpu_name = detect_backend()
    try:
        import llama_cpp as _lc
        framework_rev = getattr(_lc, "__version__", "")
    except ImportError:
        framework_rev = ""

    flat = logits.astype("<f4").ravel()
    inf_summary, lat_summary = summary(inf_samples), summary(lat_samples)
    result = {
        "framework": "ggml",
        "framework_rev": framework_rev,
        "model": model_name,
        "device": backend.lower(),
        "gpu_name": gpu_name,
        "backend": backend,
        "status": "partial" if training_requested else "ok",
        "training_unavailable": "llama.cpp has no autograd; inference only" if training_requested else None,
        "protocol": {
            "name": PROTOCOL,
            "training_requested": training_requested,
            "training_supported": False,
            "warmup_runs": warmup_runs,
            "warmup_seconds": WARMUP_SECONDS,
            "warmup": {"inference": inf_warmup, "latency": lat_warmup},
            "measurement_runs": measurement_runs,
            "statistic": "median",
            "timing_scope": ("host wall time of a stateless llama_decode (KV cache cleared first), "
                             "including llama.cpp's mandatory logits readback to host"),
            "compile_scope": "GGUF load + device upload + context creation",
            "weights": "HF safetensors converted to f32 GGUF (q/k rows permuted for GGML RoPE)",
        },
        "precision": {
            "comparison_class": "strict-f32" if strict else "accelerated",
            "tensor_storage": "f32",
            "kv_cache": "f32" if strict else "f16",
            # Accelerated: the backend's default kernels, which may run f32
            # weights through f16 matmul paths (Vulkan cooperative matrix on
            # NVIDIA returns f16-rounded logits). Strict disables them on
            # Vulkan; residual GPU-vs-f32 error there is ~3e-4 relative L2.
            "matmul_inputs": "f32" if strict else "engine default (f16 paths allowed)",
            "accumulation": "f32" if strict else "engine default",
            "output": "f32",
            "reduced_precision_allowed": not strict,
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
            "output_shape": list(logits.shape),
            "logits_sample": [round(v, 6) for v in strided_sample(flat)],
            "loss": round(loss, 6),
            "grad_norm": None,
            "gradient_norms": {},
        },
        "workload_metrics": {
            "prefill_ms": round(inf_summary["median"], 3),
            "prefill_tokens": seq_len,
            "stateless_one_token_ms": round(lat_summary["median"], 3),
            "has_kv_cache": False,
            "decode_ms": None,
        },
    }
    print(json.dumps(result))


def detect_backend():
    """Which ggml GPU backend llama-cpp-python was built with, and the device
    llama.cpp picks (the first discrete GPU; integrated GPUs are skipped when
    one exists)."""
    try:
        import llama_cpp as _lc
        if not _lc.llama_supports_gpu_offload():
            return "CPU", platform.processor() or "cpu"
        if platform.system() == "Darwin":
            return "Metal", "metal"
        # torch.cuda.is_available() says nothing about the llama.cpp build.
        lib_dir = os.path.join(os.path.dirname(_lc.__file__), "lib")
        has_lib = lambda name: os.path.isfile(os.path.join(lib_dir, name))
        if has_lib("libggml-cuda.so") or has_lib("ggml-cuda.dll"):
            backend = "CUDA"
        elif has_lib("libggml-vulkan.so") or has_lib("ggml-vulkan.dll"):
            backend = "Vulkan"
        else:
            backend = "GPU"
        return backend, ggml_gpu_description(lib_dir) or backend.lower()
    except (AttributeError, ImportError):
        return "CPU", "cpu"


def ggml_gpu_description(lib_dir):
    import ctypes
    for name in ("libggml.so", "ggml.dll", "libggml.dylib"):
        path = os.path.join(lib_dir, name)
        if not os.path.isfile(path):
            continue
        try:
            lib = ctypes.CDLL(path)
            lib.ggml_backend_dev_count.restype = ctypes.c_size_t
            lib.ggml_backend_dev_get.argtypes = [ctypes.c_size_t]
            lib.ggml_backend_dev_get.restype = ctypes.c_void_p
            lib.ggml_backend_dev_type.argtypes = [ctypes.c_void_p]
            lib.ggml_backend_dev_type.restype = ctypes.c_int
            lib.ggml_backend_dev_description.argtypes = [ctypes.c_void_p]
            lib.ggml_backend_dev_description.restype = ctypes.c_char_p
            devices = [lib.ggml_backend_dev_get(i) for i in range(lib.ggml_backend_dev_count())]
            for wanted in (1, 2):  # GGML_BACKEND_DEVICE_TYPE_GPU, then _IGPU
                for dev in devices:
                    if lib.ggml_backend_dev_type(dev) == wanted:
                        return lib.ggml_backend_dev_description(dev).decode("utf-8", "replace")
        except (OSError, AttributeError):
            return None
    return None


if __name__ == "__main__":
    main()
