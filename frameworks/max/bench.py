#!/usr/bin/env python3
"""MAX (Modular) runner for inferena: SmolLM2 stateless forward, inference only.

The Llama-architecture graph is built with MAX's Graph API on top of its Mojo
kernel library (matmul, rms_norm and, on GPUs, flash_attention_gpu). It runs
the same workload as the PyTorch runner: batch 1, input_ids = arange(128),
labels shifted by one, f32 cross-entropy, plus a separate one-token graph for
latency. Weights come from the pinned safetensors in models/<name>/.

MAX has no autograd, so there is no training phase. When the harness requests
training the runner still reports inference with status "partial".

Precision profiles (INFERENA_STRICT):
  strict-f32  : f32 weights (exact bf16 upcast), f32 activations. Refused when
                the device's f32 matmul probe shows reduced (TF32-like) error.
  accelerated : INFERENA_MAX_PRECISION selects the policy.
                mixed (default) mirrors PyTorch bf16 autocast: f32 embedding,
                residual stream and RMSNorm; bf16 weights and inputs for every
                matmul and for attention; f32 residual adds.
                bf16 keeps everything in bf16, as MAX would serve the model.
"""

import hashlib
import json
import math
import os
import platform
import struct
import sys
import tempfile
import time

import numpy as np

SEQ_LEN = 128
PROTOCOL = "inferena-max-v1"
WARMUP_SECONDS = float(os.environ.get("INFERENA_WARMUP_SECONDS", "10"))


def log(msg):
    print(f"[max] {msg}", file=sys.stderr, flush=True)


def model_dir(model_name):
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(root, "models", model_name)


# ── Weights ───────────────────────────────────────────────────────────

def read_safetensors(path):
    """Return {name: (dtype_tag, ndarray)} without materializing copies.

    numpy has no bfloat16, so BF16 tensors come back as their uint16 bits.
    """
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    raw = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + header_len)
    views = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32}
    tensors = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if meta["dtype"] not in views:
            raise ValueError(f"{name}: unsupported safetensors dtype {meta['dtype']}")
        start, end = meta["data_offsets"]
        tensors[name] = (meta["dtype"], raw[start:end].view(views[meta["dtype"]]).reshape(meta["shape"]))
    return tensors


def bf16_bits_to_f32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_bits(x):
    """Round-to-nearest-even, matching torch's f32 -> bf16 conversion."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounded = u + 0x7FFF + ((u >> 16) & 1)
    return (rounded >> 16).astype(np.uint16)


def as_storage(tag, array, bf16):
    """Convert one checkpoint tensor to the profile's storage (f32 or bf16 bits)."""
    if bf16:
        if tag == "BF16":
            return np.ascontiguousarray(array)
        return f32_to_bf16_bits(array.astype(np.float32))
    if tag == "BF16":
        return bf16_bits_to_f32(array)
    return np.ascontiguousarray(array, dtype=np.float32)


# ── Device / precision ────────────────────────────────────────────────

def open_device():
    from max.driver import CPU, Accelerator, accelerator_count
    if accelerator_count() > 0:
        acc = Accelerator()
        api = str(getattr(acc, "api", "gpu")).lower()
        backend = {"cuda": "CUDA", "hip": "ROCm", "metal": "Metal"}.get(api, api.upper())
        return acc, backend, True
    return CPU(), "CPU", False


def f32_matmul_probe(device, device_ref):
    """Measure f32 matmul error against float64 to detect TF32-style inputs.

    IEEE f32 with K=4096 lands near 1e-7 relative error; TF32 (10-bit
    mantissa inputs) lands near 1e-4 or above.
    """
    from max.driver import CPU, Buffer
    from max.dtype import DType
    from max.engine import InferenceSession
    from max.graph import Graph, TensorType, ops

    m, k, n = 128, 4096, 128
    rng = np.random.default_rng(0)
    a = rng.standard_normal((m, k)).astype(np.float32)
    b = rng.standard_normal((k, n)).astype(np.float32)
    graph = Graph(
        "f32_matmul_probe", lambda x, y: ops.matmul(x, y),
        input_types=[TensorType(DType.float32, [m, k], device=device_ref),
                     TensorType(DType.float32, [k, n], device=device_ref)],
    )
    probe = InferenceSession(devices=[device]).load(graph)
    out = probe.execute(Buffer.from_numpy(a).to(device), Buffer.from_numpy(b).to(device))[0]
    got = out.to(CPU()).to_numpy().astype(np.float64)
    ref = a.astype(np.float64) @ b.astype(np.float64)
    rel = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
    return {"relative_l2_error": rel, "verdict": "ieee-f32" if rel < 1e-5 else "reduced-precision-inputs"}


# ── Graph ─────────────────────────────────────────────────────────────

def rope_tables(cfg, seq_len):
    """HF Llama rotate-half RoPE tables, computed in f32 like transformers."""
    hd = cfg["hidden_size"] // cfg["num_attention_heads"]
    base = np.float32(cfg.get("rope_theta", 10000.0))
    inv_freq = (np.float32(1.0) / (base ** (np.arange(0, hd, 2).astype(np.float32) / np.float32(hd)))).astype(np.float32)
    freqs = np.arange(seq_len, dtype=np.float32)[:, None] * inv_freq[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def build_graph(cfg, seq_len, mm, res, device_ref, gpu, weight_names):
    """mm: dtype of matmul/attention weights and inputs; res: dtype of the
    embedding, residual stream and RMSNorm."""
    from max.dtype import DType
    from max.graph import Graph, TensorType, Weight, ops
    from max.nn.attention import MHAMaskVariant

    dim = cfg["hidden_size"]
    n_heads, n_kv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    hd = dim // n_heads
    eps = cfg["rms_norm_eps"]
    vocab = cfg["vocab_size"]
    scale = 1.0 / math.sqrt(hd)
    kv_rep = n_heads // n_kv

    with Graph(f"smollm2_s{seq_len}",
               input_types=[TensorType(DType.int64, [1, seq_len], device=device_ref)]) as g:
        def w(name, shape, dtype):
            return g.add_weight(Weight(name, dtype, shape, device=device_ref),
                                force_initial_weight_on_host=False)

        def linear(x, name, out_f, in_f):
            return x.cast(mm) @ w(name, [out_f, in_f], mm).T

        def norm(x, name):
            return ops.rms_norm(x, w(name, [dim], res), eps)

        cos_np, sin_np = rope_tables(cfg, seq_len)
        cos = ops.constant(cos_np.reshape(1, seq_len, 1, hd), DType.float32, device=device_ref).cast(mm)
        sin = ops.constant(sin_np.reshape(1, seq_len, 1, hd), DType.float32, device=device_ref).cast(mm)

        def rope(x):
            x1, x2 = ops.chunk(x, 2, axis=-1)
            return x * cos + ops.concat([-x2, x1], axis=-1) * sin

        if not gpu:
            mask = ops.constant(np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float32), k=1)
                                .reshape(1, 1, seq_len, seq_len), DType.float32, device=device_ref).cast(mm)

        ids = g.inputs[0].tensor
        embed = w("model.embed_tokens.weight", [vocab, dim], res)
        h = ops.gather(embed, ids, axis=0)  # [1, S, dim]

        for li in range(cfg["num_hidden_layers"]):
            p = f"model.layers.{li}"
            x = norm(h, f"{p}.input_layernorm.weight")
            qkv = linear(x, f"{p}.self_attn.{QKV}", (n_heads + 2 * n_kv) * hd, dim)
            q, k, v = ops.split(qkv, [n_heads * hd, n_kv * hd, n_kv * hd], axis=-1)
            q = rope(ops.reshape(q, [1, seq_len, n_heads, hd]))
            k = rope(ops.reshape(k, [1, seq_len, n_kv, hd]))
            v = ops.reshape(v, [1, seq_len, n_kv, hd])
            if gpu:
                # The kernel handles grouped-query attention natively.
                from max.nn.kernels import flash_attention_gpu
                o = flash_attention_gpu(q, k, v, mask_variant=MHAMaskVariant.CAUSAL_MASK, scale=scale)
            else:
                if kv_rep > 1:
                    k = ops.repeat_interleave(k, kv_rep, axis=2)
                    v = ops.repeat_interleave(v, kv_rep, axis=2)
                qt, kt, vt = (ops.permute(t, [0, 2, 1, 3]) for t in (q, k, v))
                probs = ops.softmax((qt @ ops.permute(kt, [0, 1, 3, 2])) * scale + mask)
                o = ops.permute(probs @ vt, [0, 2, 1, 3])
            o = ops.reshape(o, [1, seq_len, n_heads * hd])
            h = h + linear(o, f"{p}.self_attn.o_proj.weight", dim, n_heads * hd).cast(res)

            x = norm(h, f"{p}.post_attention_layernorm.weight")
            gate, up = ops.chunk(linear(x, f"{p}.mlp.{GATE_UP}", 2 * cfg["intermediate_size"], dim), 2, axis=-1)
            h = h + linear(ops.silu(gate) * up, f"{p}.mlp.down_proj.weight", dim,
                           cfg["intermediate_size"]).cast(res)

        h = norm(h, "model.norm.weight")
        # SmolLM2 ties lm_head to the embedding table; under a mixed policy the
        # head reads a separate matmul-dtype copy (see weight_dtype()).
        if "lm_head.weight" in weight_names:
            head = w("lm_head.weight", [vocab, dim], mm)
        elif mm == res:
            head = embed
        else:
            head = w(TIED_HEAD, [vocab, dim], mm)
        logits = h.cast(mm) @ head.T
        g.output(ops.cast(logits, DType.float32))
    return g


TIED_HEAD = "lm_head.weight(tied)"
QKV = "qkv_proj.weight(fused)"
GATE_UP = "gate_up_proj.weight(fused)"


def fuse_projections(checkpoint, n_layers):
    """Concatenate q/k/v and gate/up rows into single GEMM operands at load
    time, as MAX's own Llama pipeline does. Each output element is the same
    dot product as before; only the launch count changes."""
    fused = dict(checkpoint)
    for li in range(n_layers):
        for prefix, parts, name in ((f"model.layers.{li}.self_attn.", ("q_proj", "k_proj", "v_proj"), QKV),
                                    (f"model.layers.{li}.mlp.", ("gate_proj", "up_proj"), GATE_UP)):
            tensors = [fused.pop(f"{prefix}{part}.weight") for part in parts]
            tags = {tag for tag, _ in tensors}
            assert len(tags) == 1, f"{prefix}: mixed checkpoint dtypes {tags}"
            fused[prefix + name] = (tags.pop(), np.concatenate([a for _, a in tensors], axis=0))
    return fused


def weight_dtype(name, mm, res):
    """Norms and the gathered embedding use the residual dtype; the rest feed matmuls."""
    return res if name.endswith("norm.weight") or name == "model.embed_tokens.weight" else mm


# ── Measurement ───────────────────────────────────────────────────────

def quantile(samples, q):
    ordered = sorted(samples)
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] * (1.0 - (pos - lo)) + ordered[hi] * (pos - lo)


def summary(samples):
    return {"median": quantile(samples, 0.5), "p25": quantile(samples, 0.25),
            "p75": quantile(samples, 0.75), "min": min(samples), "max": max(samples)}


def measure(fn, sync, warmup_runs, measurement_runs):
    """Same loop as the PyTorch runner: count- and time-bounded warmup, then
    synchronized host wall time per call, resident inputs, no readback."""
    last, samples = None, []
    start = time.perf_counter()
    runs = 0
    while runs < warmup_runs or time.perf_counter() - start < WARMUP_SECONDS:
        last = fn()
        sync()
        runs += 1
    warmup = {"runs": runs, "seconds": time.perf_counter() - start}
    for _ in range(measurement_runs):
        sync()
        t0 = time.perf_counter()
        last = fn()
        sync()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return last, samples, warmup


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


# ── Main ──────────────────────────────────────────────────────────────

def bench_smollm2(model_name):
    import max as max_pkg  # noqa: F401  (version lookup below)
    from importlib.metadata import version
    from max.driver import CPU, Buffer
    from max.dtype import DType
    from max.engine import InferenceSession
    from max.graph import DeviceRef

    strict = os.environ.get("INFERENA_STRICT", "0") == "1"
    training_requested = os.environ.get("INFERENA_INFERENCE_ONLY", "0") != "1"
    warmup_runs = int(os.environ.get("INFERENA_WARMUP_RUNS", "5"))
    measurement_runs = int(os.environ.get("INFERENA_MEASUREMENT_RUNS", "20"))

    mdir = model_dir(model_name)
    with open(os.path.join(mdir, "config.json")) as f:
        cfg = json.load(f)
    if cfg.get("rope_scaling") or cfg.get("rope_interleaved"):
        raise SystemExit(f"[max] {model_name}: rope_scaling/interleaved RoPE not implemented")

    device, backend, gpu = open_device()
    device_ref = DeviceRef.GPU() if gpu else DeviceRef.CPU()
    sync = device.synchronize if gpu else (lambda: None)
    log(f"device: {backend} ({device.architecture_name if gpu else 'host'}), "
        f"profile: {'strict-f32' if strict else 'accelerated'}")

    probe = f32_matmul_probe(device, device_ref) if gpu else {"verdict": "ieee-f32", "relative_l2_error": None}
    log(f"f32 matmul probe: {probe}")
    if strict and probe["verdict"] != "ieee-f32":
        raise SystemExit("[max] strict-f32 refused: this device's f32 matmul uses reduced-precision "
                         f"inputs (relative error {probe['relative_l2_error']:.2e})")

    policy = "f32" if strict else os.environ.get("INFERENA_MAX_PRECISION", "mixed")
    if policy not in ("f32", "mixed", "bf16"):
        raise SystemExit(f"[max] INFERENA_MAX_PRECISION={policy!r}; expected mixed or bf16")
    if policy != "f32" and not gpu:
        raise SystemExit("[max] accelerated profiles require a GPU; use --strict on CPU")
    mm = DType.float32 if policy == "f32" else DType.bfloat16
    res = DType.bfloat16 if policy == "bf16" else DType.float32

    def upload(tag, array, dtype):
        bf16 = dtype == DType.bfloat16
        buf = Buffer.from_numpy(as_storage(tag, array, bf16))
        return (buf.view(DType.bfloat16) if bf16 else buf).to(device)

    t0 = time.perf_counter()
    checkpoint = fuse_projections(read_safetensors(os.path.join(mdir, "model.safetensors")),
                                  cfg["num_hidden_layers"])
    registry = {name: upload(tag, array, weight_dtype(name, mm, res))
                for name, (tag, array) in checkpoint.items()}
    if "lm_head.weight" not in checkpoint and mm != res:
        registry[TIED_HEAD] = upload(*checkpoint["model.embed_tokens.weight"], mm)
    sync()
    load_s = time.perf_counter() - t0
    log(f"loaded {len(registry)} tensors to device in {load_s:.2f}s")

    session = InferenceSession(devices=[device])
    t0 = time.perf_counter()
    model = session.load(build_graph(cfg, SEQ_LEN, mm, res, device_ref, gpu, registry.keys()),
                         weights_registry=registry)
    compile_s = time.perf_counter() - t0
    log(f"compiled seq_len={SEQ_LEN} graph in {compile_s:.2f}s")

    vocab = cfg["vocab_size"]
    ids = Buffer.from_numpy(np.arange(SEQ_LEN, dtype=np.int64).reshape(1, SEQ_LEN)).to(device)
    labels = (np.arange(1, SEQ_LEN + 1) % vocab).astype(np.int64)

    out, inf_samples, inf_warmup = measure(lambda: model.execute(ids)[0], sync, warmup_runs, measurement_runs)
    logits = out.to(CPU()).to_numpy()
    loss = cross_entropy(logits[0], labels)
    log(f"inference median {quantile(inf_samples, 0.5):.3f} ms, loss {loss:.6f}")

    # One-token latency: its own static graph; compile time not counted, as in
    # the other runners.
    t0 = time.perf_counter()
    lat_model = session.load(build_graph(cfg, 1, mm, res, device_ref, gpu, registry.keys()),
                             weights_registry=registry)
    lat_compile_s = time.perf_counter() - t0
    lat_ids = Buffer.from_numpy(np.zeros((1, 1), dtype=np.int64)).to(device)
    _, lat_samples, lat_warmup = measure(lambda: lat_model.execute(lat_ids)[0], sync, warmup_runs, measurement_runs)
    log(f"latency median {quantile(lat_samples, 0.5):.3f} ms")

    flat = logits.astype("<f4").ravel()
    precision = {
        "comparison_class": "strict-f32" if strict else "accelerated",
        "policy": policy,
        "tensor_storage": {"f32": "f32", "mixed": "mixed", "bf16": "bf16"}[policy],
        "accumulation": "f32",
        "output": "f32" if policy == "f32" else "bf16",
        "matmul_inputs": "f32" if policy == "f32" else "bf16",
        "attention_inputs": "f32" if policy == "f32" else "bf16",
        "residual_and_norm": "bf16" if policy == "bf16" else "f32",
        "reduced_precision_allowed": not strict,
        "f32_matmul_probe": probe,
    }
    if policy != "f32":
        precision["storage_dtypes"] = ["bf16"] if policy == "bf16" else ["f32", "bf16"]
    inf_summary, lat_summary = summary(inf_samples), summary(lat_samples)
    result = {
        "framework": "max",
        "model": model_name,
        "device": backend.lower(),
        "gpu_name": device.model_name if gpu else (platform.processor() or "cpu"),
        "backend": backend,
        "max_version": version("max"),
        "status": "partial" if training_requested else "ok",
        "training_unavailable": "MAX has no autograd; inference only" if training_requested else None,
        "protocol": {
            "name": PROTOCOL,
            "training_requested": training_requested,
            "training_supported": False,
            "warmup_runs": warmup_runs,
            "warmup_seconds": WARMUP_SECONDS,
            "warmup": {"inference": inf_warmup, "latency": lat_warmup},
            "measurement_runs": measurement_runs,
            "statistic": "median",
            "timing_scope": "synchronized host wall time; resident inputs; no readback",
            "compile_scope": ("MAX graph compilation of the seq_len=128 graph; the one-token graph is excluded; "
                              + ("developer kernel cache reused" if os.environ.get("INFERENA_MAX_KEEP_CACHE") == "1"
                                 else "empty per-run kernel cache")),
            "attention": "flash_attention_gpu (causal, native GQA)" if gpu else "matmul + softmax",
            "graph": "HF Llama forward; q/k/v and gate/up projections fused at load time",
        },
        "precision": precision,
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
        "load_s": round(load_s, 3),
        "latency_compile_s": round(lat_compile_s, 3),
        "workload_metrics": {
            "prefill_ms": round(inf_summary["median"], 3),
            "prefill_tokens": SEQ_LEN,
            "stateless_one_token_ms": round(lat_summary["median"], 3),
            "has_kv_cache": False,
            "decode_ms": None,
        },
    }
    print(json.dumps(result))


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "SmolLM2-135M"
    if not name.startswith("SmolLM2-"):
        print(f"[max] {name}: unsupported model (only the SmolLM2 family is implemented)", file=sys.stderr)
        sys.exit(1)
    # Like the PyTorch runner, compile into an empty cache owned by this run
    # (MAX otherwise reuses ~/.cache/modular and reports ~1 s warm compiles).
    keep_cache = os.environ.get("INFERENA_MAX_KEEP_CACHE") == "1"
    cache = None if keep_cache else tempfile.TemporaryDirectory(prefix="inferena-max-")
    if cache is not None:
        os.environ["MODULAR_CACHE_DIR"] = cache.name
    bench_smollm2(name)
