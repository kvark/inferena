#!/usr/bin/env python3
"""JAX benchmark runner for inferena.

Implements every workload of the PyTorch runner in pure JAX with the same
inputs, weights and losses:

  SmolLM2-135M     HF Llama forward from models/<name>/model.safetensors
  SmolVLA          action expert (frameworks/pytorch ActionExpert)
  StableDiffusion  conditioned U-Net (frameworks/pytorch SDUNet)
  ResNet-50        torchvision ResNet-50 with BatchNorm folded to a bias
  Whisper-tiny     HF Whisper encoder (4 layers)

Synthetic fixtures use the cross-framework "name-index-uniform-v1"
initializer keyed by canonical parameter names, so outputs and per-parameter
gradient norms are directly comparable with PyTorch's strict-f32 oracle.

Each phase (inference, training = forward + loss + backward without an
optimizer update, latency) is jit-compiled once ahead of time and measured as
synchronized host wall time (block_until_ready) over resident inputs.

Precision profiles (INFERENA_STRICT):
  strict-f32  : jax_default_matmul_precision="highest" (true f32 dot/conv).
  accelerated : XLA default precision; TF32 dot/conv inputs on Ampere+ GPUs.
"""

import hashlib
import json
import math
import os
import platform
import struct
import sys
import time

import numpy as np

STRICT = os.environ.get("INFERENA_STRICT", "0") == "1"

import jax  # noqa: E402

if STRICT:
    jax.config.update("jax_default_matmul_precision", "highest")

import jax.numpy as jnp  # noqa: E402
import jaxlib  # noqa: E402

PROTOCOL = "inferena-jax-v2"
SYNTHETIC_PARAMETER_INIT = "name-index-uniform-v1"
# Uniform variance is amplitude²/3; matches the PyTorch runner exactly.
INIT_AMPLITUDE = 0.024494898
WARMUP_SECONDS = float(os.environ.get("INFERENA_WARMUP_SECONDS", "10"))
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ALL_MODELS = ["SmolLM2-135M", "SmolVLA", "StableDiffusion", "ResNet-50", "Whisper-tiny"]


def log(msg):
    print(f"[jax] {msg}", file=sys.stderr, flush=True)


# ── Deterministic synthetic parameters (matches PyTorch/meganeura) ───

def parameter_values(name, count, amplitude=INIT_AMPLITUDE):
    """Rust-compatible wrapping u32 hash, exact 24-bit f32 conversion."""
    seed = 0
    for byte in name.encode("utf-8"):
        seed = (seed * 31 + byte) & 0xFFFFFFFF
    v = (np.arange(count, dtype=np.uint64) & 0xFFFFFFFF) ^ np.uint64(seed)
    v = ((v ^ (v >> np.uint64(16))) * np.uint64(0x7FEB352D)) & np.uint64(0xFFFFFFFF)
    v = ((v ^ (v >> np.uint64(15))) * np.uint64(0x846CA68B)) & np.uint64(0xFFFFFFFF)
    v ^= v >> np.uint64(16)
    unit = (v >> np.uint64(8)).astype(np.float32) * np.float32(1.0 / 8388608.0) - np.float32(1.0)
    return unit * np.float32(amplitude)


def seeded(name, shape, amplitude=INIT_AMPLITUDE):
    """Name-seeded values in PyTorch layout."""
    return parameter_values(name, int(np.prod(shape)), amplitude).reshape(shape)


def linear(name, out_f, in_f, amplitude=INIT_AMPLITUDE):
    """Transposed init: values are laid out [in, out], which is exactly the
    matrix JAX multiplies by (PyTorch stores its transpose)."""
    return parameter_values(name, out_f * in_f, amplitude).reshape(in_f, out_f)


def sinusoid(n, step, fn=np.sin):
    """PyTorch's `torch.tensor([i * step ...], float32).sin()` inputs."""
    return fn((np.arange(n, dtype=np.float64) * step).astype(np.float32))


# ── Shared layers ─────────────────────────────────────────────────────

def conv2d(x, w, stride=1, padding=0):
    return jax.lax.conv_general_dilated(
        x, w, (stride, stride), [(padding, padding), (padding, padding)],
        dimension_numbers=("NCHW", "OIHW", "NCHW"))


def conv1d(x, w, b, stride=1, padding=0):
    y = jax.lax.conv_general_dilated(x, w, (stride,), [(padding, padding)],
                                     dimension_numbers=("NCH", "OIH", "NCH"))
    return y + b[None, :, None]


def rms_norm(x, w, eps):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps) * w


def layer_norm(x, w, b, eps=1e-5):
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(x - mean), axis=-1, keepdims=True)
    return (x - mean) * jax.lax.rsqrt(var + eps) * w + b


def group_norm(x, w, b, groups, eps=1e-5):
    n, c, h, wd = x.shape
    g = x.reshape(n, groups, c // groups, h, wd)
    mean = jnp.mean(g, axis=(2, 3, 4), keepdims=True)
    var = jnp.mean(jnp.square(g - mean), axis=(2, 3, 4), keepdims=True)
    g = (g - mean) * jax.lax.rsqrt(var + eps)
    return g.reshape(n, c, h, wd) * w[None, :, None, None] + b[None, :, None, None]


def gelu(x):
    return jax.nn.gelu(x, approximate=False)


def attention(q, k, v, causal=False):
    """q: [Sq, H, D], k/v: [Sk, Hkv, D]; GQA heads repeat-interleaved."""
    rep = q.shape[1] // k.shape[1]
    if rep > 1:
        k = jnp.repeat(k, rep, axis=1)
        v = jnp.repeat(v, rep, axis=1)
    scores = jnp.einsum("qhd,khd->hqk", q, k) * (q.shape[-1] ** -0.5)
    if causal:
        sq, sk = q.shape[0], k.shape[0]
        mask = jnp.arange(sk)[None, :] <= jnp.arange(sq)[:, None]
        scores = jnp.where(mask[None], scores, -jnp.inf)
    weights = jax.nn.softmax(scores, axis=-1)
    return jnp.einsum("hqk,khd->qhd", weights, v)


def cross_entropy(logits, labels):
    logp = jax.nn.log_softmax(logits, axis=-1)
    return -jnp.mean(jnp.take_along_axis(logp, labels[:, None], axis=-1))


# ── SmolLM2 (HF Llama) ────────────────────────────────────────────────

def read_safetensors_f32(path):
    """{name: f32 ndarray}; BF16/F16 checkpoints are upcast exactly."""
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    raw = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + header_len)
    tensors = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        start, end = meta["data_offsets"]
        data = raw[start:end]
        if meta["dtype"] == "BF16":
            array = (data.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif meta["dtype"] in ("F16", "F32"):
            array = data.view(np.float16 if meta["dtype"] == "F16" else np.float32).astype(np.float32)
        else:
            raise ValueError(f"{name}: unsupported safetensors dtype {meta['dtype']}")
        tensors[name] = array.reshape(meta["shape"])
    return tensors


def build_smollm2(model_name):
    mdir = os.path.join(ROOT_DIR, "models", model_name)
    if not os.path.isfile(os.path.join(mdir, "config.json")):
        raise SystemExit(f"[jax] prepare local weights first: python scripts/prepare_models.py {model_name}")
    with open(os.path.join(mdir, "config.json")) as f:
        cfg = json.load(f)
    if cfg.get("rope_scaling") or cfg.get("rope_interleaved"):
        raise SystemExit(f"[jax] {model_name}: rope_scaling/interleaved RoPE not implemented")
    tensors = read_safetensors_f32(os.path.join(mdir, "model.safetensors"))
    n_layers = cfg["num_hidden_layers"]
    n_heads, n_kv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    dim = cfg["hidden_size"]
    head_dim = cfg.get("head_dim") or dim // n_heads
    eps, theta, vocab = cfg["rms_norm_eps"], cfg.get("rope_theta", 10000.0), cfg["vocab_size"]
    tied = cfg.get("tie_word_embeddings", False)

    params = {}
    for name, array in tensors.items():
        if tied and name == "lm_head.weight":
            continue
        # Linear weights become [in, out]; gradient norms are layout-invariant.
        params[name] = array.T.copy() if array.ndim == 2 and name != "model.embed_tokens.weight" else array

    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.int64).astype(np.float32) / head_dim))

    def rope(x, cos, sin):
        half = x.shape[-1] // 2
        rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
        return x * cos[:, None, :] + rotated * sin[:, None, :]

    def forward(p, inputs):
        ids = inputs["input_ids"][0]
        seq = ids.shape[0]
        freqs = jnp.arange(seq, dtype=jnp.float32)[:, None] * jnp.asarray(inv_freq)[None, :]
        emb = jnp.concatenate([freqs, freqs], axis=-1)
        cos, sin = jnp.cos(emb), jnp.sin(emb)
        x = p["model.embed_tokens.weight"][ids]
        for i in range(n_layers):
            pf = f"model.layers.{i}."
            h = rms_norm(x, p[pf + "input_layernorm.weight"], eps)
            q = (h @ p[pf + "self_attn.q_proj.weight"]).reshape(seq, n_heads, head_dim)
            k = (h @ p[pf + "self_attn.k_proj.weight"]).reshape(seq, n_kv, head_dim)
            v = (h @ p[pf + "self_attn.v_proj.weight"]).reshape(seq, n_kv, head_dim)
            out = attention(rope(q, cos, sin), rope(k, cos, sin), v, causal=True)
            x = x + out.reshape(seq, n_heads * head_dim) @ p[pf + "self_attn.o_proj.weight"]
            h = rms_norm(x, p[pf + "post_attention_layernorm.weight"], eps)
            gate = jax.nn.silu(h @ p[pf + "mlp.gate_proj.weight"])
            x = x + (gate * (h @ p[pf + "mlp.up_proj.weight"])) @ p[pf + "mlp.down_proj.weight"]
        x = rms_norm(x, p["model.norm.weight"], eps)
        head = p["model.embed_tokens.weight"].T if tied else p["lm_head.weight"]
        return (x @ head)[None]

    seq_len = 128
    inputs = {
        "input_ids": np.arange(seq_len, dtype=np.int32)[None],
        "labels": (np.arange(1, seq_len + 1) % vocab).astype(np.int32)[None],
    }
    return {
        "params": params, "const": {}, "inputs": inputs,
        "latency_inputs": {"input_ids": np.zeros((1, 1), dtype=np.int32)},
        "forward": lambda p, c, x: forward(p, x),
        "loss": lambda out, x: cross_entropy(out[0], x["labels"][0]),
        "workload": {"prefill_tokens": seq_len},
        "description": "HF Llama forward from local safetensors (bf16 checkpoint upcast to f32), tied head",
    }


# ── SmolVLA action expert ─────────────────────────────────────────────

def build_smolvla():
    action_dim, dim, inter, n_layers = 32, 720, 2048, 16
    n_heads, n_kv, head_dim, kv_dim = 15, 5, 64, 320
    chunk, vlm_seq = 50, 16
    params = {}

    def lin(name, out_f, in_f, bias):
        params[f"{name}.weight"] = linear(f"{name}.weight", out_f, in_f)
        if bias:
            params[f"{name}.bias"] = seeded(f"{name}.bias", (out_f,))

    lin("model.action_in_proj", dim, action_dim, True)
    lin("model.action_time_mlp_in", dim, 2 * dim, True)
    lin("model.action_time_mlp_out", dim, dim, True)
    lin("model.action_out_proj", action_dim, dim, True)
    for i in range(n_layers):
        pf = f"model.vlm_with_expert.lm_expert.layers.{i}"
        cross = i % 2 != 0
        params[f"{pf}.input_layernorm.weight"] = seeded(f"{pf}.input_layernorm.weight", (dim,))
        params[f"{pf}.post_attention_layernorm.weight"] = seeded(f"{pf}.post_attention_layernorm.weight", (dim,))
        lin(f"{pf}.self_attn.q_proj", n_heads * head_dim, dim, False)
        lin(f"{pf}.self_attn.k_proj", n_kv * head_dim, kv_dim if cross else dim, False)
        lin(f"{pf}.self_attn.v_proj", n_kv * head_dim, kv_dim if cross else dim, False)
        lin(f"{pf}.self_attn.o_proj", dim, n_heads * head_dim, False)
        lin(f"{pf}.mlp.gate_proj", inter, dim, False)
        lin(f"{pf}.mlp.up_proj", inter, dim, False)
        lin(f"{pf}.mlp.down_proj", dim, inter, False)

    def forward(p, inputs):
        noisy, timestep, vlm = inputs["noisy_actions"][0], inputs["timestep"][0], inputs["vlm_kv"][0]
        x = noisy @ p["model.action_in_proj.weight"] + p["model.action_in_proj.bias"]
        t = jax.nn.silu(timestep @ p["model.action_time_mlp_in.weight"] + p["model.action_time_mlp_in.bias"])
        x = x + (t @ p["model.action_time_mlp_out.weight"] + p["model.action_time_mlp_out.bias"])
        for i in range(n_layers):
            pf = f"model.vlm_with_expert.lm_expert.layers.{i}."
            cross = i % 2 != 0
            h = rms_norm(x, p[pf + "input_layernorm.weight"], 1e-5)
            kv = vlm if cross else h
            q = (h @ p[pf + "self_attn.q_proj.weight"]).reshape(h.shape[0], n_heads, head_dim)
            k = (kv @ p[pf + "self_attn.k_proj.weight"]).reshape(kv.shape[0], n_kv, head_dim)
            v = (kv @ p[pf + "self_attn.v_proj.weight"]).reshape(kv.shape[0], n_kv, head_dim)
            out = attention(q, k, v, causal=not cross).reshape(h.shape[0], n_heads * head_dim)
            x = x + out @ p[pf + "self_attn.o_proj.weight"]
            h = rms_norm(x, p[pf + "post_attention_layernorm.weight"], 1e-5)
            gate = jax.nn.silu(h @ p[pf + "mlp.gate_proj.weight"])
            x = x + (gate * (h @ p[pf + "mlp.up_proj.weight"])) @ p[pf + "mlp.down_proj.weight"]
        return (x @ p["model.action_out_proj.weight"] + p["model.action_out_proj.bias"])[None]

    f32 = np.float32
    inputs = {
        "noisy_actions": np.sin(np.arange(chunk * action_dim, dtype=f32) * f32(0.01)).reshape(1, chunk, action_dim),
        "timestep": np.sin(np.arange(2 * dim, dtype=f32) * f32(0.005)).reshape(1, 1, 2 * dim),
        "vlm_kv": np.cos(np.arange(vlm_seq * kv_dim, dtype=f32) * f32(0.01)).reshape(1, vlm_seq, kv_dim),
    }
    latency_inputs = dict(inputs, noisy_actions=inputs["noisy_actions"][:, :1])
    return {
        "params": params, "const": {}, "inputs": inputs, "latency_inputs": latency_inputs,
        "forward": lambda p, c, x: forward(p, x),
        "loss": lambda out, x: jnp.mean(jnp.square(out)),
        "description": "SmolVLA action expert: 16 layers, causal self-attention / VLM cross-attention alternating",
    }


# ── Conditioned SD U-Net ──────────────────────────────────────────────

def build_sd():
    in_c, base, levels, groups = 4, 64, 3, 16
    t_in, t_dim, ctx_dim, head_dim = 64, 256, 768, 32
    params = {}

    def lin(name, out_f, in_f, bias=True):
        params[f"{name}.weight"] = linear(f"{name}.weight", out_f, in_f)
        if bias:
            params[f"{name}.bias"] = seeded(f"{name}.bias", (out_f,))

    def conv(name, out_c, in_c_, k):
        params[f"{name}.weight"] = seeded(f"{name}.weight", (out_c, in_c_, k, k))

    def norm(name, c):
        params[f"{name}.weight"] = np.ones(c, np.float32)
        params[f"{name}.bias"] = np.zeros(c, np.float32)

    def resblock_params(pf, ic, oc):
        norm(f"{pf}.norm1", ic)
        conv(f"{pf}.conv1", oc, ic, 3)
        lin(f"{pf}.time_proj", oc, t_dim)
        norm(f"{pf}.norm2", oc)
        conv(f"{pf}.conv2", oc, oc, 3)
        if ic != oc:
            conv(f"{pf}.res_conv", oc, ic, 1)

    def attn_params(pf, c):
        norm(f"{pf}.norm", c)
        conv(f"{pf}.proj_in", c, c, 1)
        conv(f"{pf}.proj_out", c, c, 1)
        tf = f"{pf}.transformer"
        for n in ("norm1", "norm2", "norm3"):
            norm(f"{tf}.{n}", c)
        for kind, kv_in in (("self_attn", c), ("cross_attn", ctx_dim)):
            lin(f"{tf}.{kind}.q_proj", c, c, False)
            lin(f"{tf}.{kind}.k_proj", c, kv_in, False)
            lin(f"{tf}.{kind}.v_proj", c, kv_in, False)
            lin(f"{tf}.{kind}.out_proj", c, c, False)
        lin(f"{tf}.ff.fc1", 4 * c, c)
        lin(f"{tf}.ff.fc2", c, 4 * c)

    lin("time_mlp.fc1", t_dim, t_in)
    lin("time_mlp.fc2", t_dim, t_dim)
    conv("conv_in", base, in_c, 3)
    chans = [base << level for level in range(levels)]
    prev = base
    for level, c in enumerate(chans):
        resblock_params(f"encoder.{level}.resblock", prev, c)
        if level > 0:
            attn_params(f"encoder.{level}.attn", c)
        if level < levels - 1:
            conv(f"encoder.{level}.downsample", c, c, 3)
        prev = c
    resblock_params("middle.resblock", prev, prev)
    attn_params("middle.attn", prev)
    for level in reversed(range(levels)):
        c = chans[level]
        resblock_params(f"decoder.{level}.resblock", prev + c, c)
        if level > 0:
            attn_params(f"decoder.{level}.attn", c)
        prev = c
    norm("conv_out.norm", base)
    conv("conv_out", in_c, base, 3)

    def dense(p, name, x, bias=True):
        y = x @ p[f"{name}.weight"]
        return y + p[f"{name}.bias"] if bias else y

    def resblock(p, pf, x, temb):
        h = conv2d(jax.nn.silu(group_norm(x, p[f"{pf}.norm1.weight"], p[f"{pf}.norm1.bias"], groups)),
                   p[f"{pf}.conv1.weight"], padding=1)
        h = h + dense(p, f"{pf}.time_proj", temb)[:, :, None, None]
        h = conv2d(jax.nn.silu(group_norm(h, p[f"{pf}.norm2.weight"], p[f"{pf}.norm2.bias"], groups)),
                   p[f"{pf}.conv2.weight"], padding=1)
        shortcut = conv2d(x, p[f"{pf}.res_conv.weight"]) if f"{pf}.res_conv.weight" in p else x
        return h + shortcut

    def mha(p, pf, query, context):
        heads = query.shape[-1] // head_dim
        q = dense(p, f"{pf}.q_proj", query, False).reshape(query.shape[0], heads, head_dim)
        k = dense(p, f"{pf}.k_proj", context, False).reshape(context.shape[0], heads, head_dim)
        v = dense(p, f"{pf}.v_proj", context, False).reshape(context.shape[0], heads, head_dim)
        out = attention(q, k, v).reshape(query.shape[0], -1)
        return dense(p, f"{pf}.out_proj", out, False)

    def spatial(p, pf, x, context):
        _, c, hh, ww = x.shape
        h = conv2d(group_norm(x, p[f"{pf}.norm.weight"], p[f"{pf}.norm.bias"], groups), p[f"{pf}.proj_in.weight"])
        t = h.reshape(c, hh * ww).T
        tf = f"{pf}.transformer"
        n = layer_norm(t, p[f"{tf}.norm1.weight"], p[f"{tf}.norm1.bias"])
        t = t + mha(p, f"{tf}.self_attn", n, n)
        t = t + mha(p, f"{tf}.cross_attn", layer_norm(t, p[f"{tf}.norm2.weight"], p[f"{tf}.norm2.bias"]), context)
        n = layer_norm(t, p[f"{tf}.norm3.weight"], p[f"{tf}.norm3.bias"])
        t = t + dense(p, f"{tf}.ff.fc2", gelu(dense(p, f"{tf}.ff.fc1", n)))
        h = t.T.reshape(1, c, hh, ww)
        return x + conv2d(h, p[f"{pf}.proj_out.weight"])

    def forward(p, inputs):
        context = inputs["text_context"]
        temb = dense(p, "time_mlp.fc2", jax.nn.silu(dense(p, "time_mlp.fc1", inputs["timestep_embedding"])))
        x = conv2d(inputs["noisy_latent"], p["conv_in.weight"], padding=1)
        skips = []
        for level in range(levels):
            x = resblock(p, f"encoder.{level}.resblock", x, temb)
            if level > 0:
                x = spatial(p, f"encoder.{level}.attn", x, context)
            skips.append(x)
            if level < levels - 1:
                x = conv2d(x, p[f"encoder.{level}.downsample.weight"], stride=2, padding=1)
        x = resblock(p, "middle.resblock", x, temb)
        x = spatial(p, "middle.attn", x, context)
        for level in reversed(range(levels)):
            if level < levels - 1:
                x = jnp.repeat(jnp.repeat(x, 2, axis=2), 2, axis=3)
            x = jnp.concatenate([x, skips[level]], axis=1)
            x = resblock(p, f"decoder.{level}.resblock", x, temb)
            if level > 0:
                x = spatial(p, f"decoder.{level}.attn", x, context)
        x = jax.nn.silu(group_norm(x, p["conv_out.norm.weight"], p["conv_out.norm.bias"], groups))
        return conv2d(x, p["conv_out.weight"], padding=1)

    n = in_c * 32 * 32
    inputs = {
        "noisy_latent": sinusoid(n, 0.01).reshape(1, in_c, 32, 32),
        "noise_target": sinusoid(n, 0.007, np.cos).reshape(1, in_c, 32, 32),
        "timestep_embedding": sinusoid(t_in, 0.005).reshape(1, t_in),
        "text_context": sinusoid(77 * ctx_dim, 0.003, np.cos).reshape(77, ctx_dim) * np.float32(0.1),
    }
    return {
        "params": params, "const": {}, "inputs": inputs, "latency_inputs": inputs,
        "forward": lambda p, c, x: forward(p, x),
        "loss": lambda out, x: jnp.mean(jnp.square(out - x["noise_target"])),
        "description": "conditioned latent-diffusion U-Net (SDUNetConfig::small), batch 1, 32x32 latent",
    }


# ── ResNet-50 (torchvision, BatchNorm folded to a channel bias) ───────

def build_resnet():
    amplitude = INIT_AMPLITUDE * 0.5
    params = {"conv1.weight": seeded("conv1.weight", (64, 3, 7, 7), amplitude),
              "bn1.fused_bias": np.zeros(64, np.float32)}
    blocks = []
    in_c = 64
    for stage, (mid, n, stride) in enumerate(((64, 3, 1), (128, 4, 2), (256, 6, 2), (512, 3, 2))):
        out_c = mid * 4
        for i in range(n):
            pf = f"layer{stage + 1}.{i}"
            s = stride if i == 0 else 1
            for j, (oc, ic, k) in enumerate(((mid, in_c, 1), (mid, mid, 3), (out_c, mid, 1)), 1):
                params[f"{pf}.conv{j}.weight"] = seeded(f"{pf}.conv{j}.weight", (oc, ic, k, k), amplitude)
                params[f"{pf}.bn{j}.fused_bias"] = np.zeros(oc, np.float32)
            has_ds = i == 0
            if has_ds:
                params[f"{pf}.downsample.0.weight"] = seeded(f"{pf}.downsample.0.weight", (out_c, in_c, 1, 1), amplitude)
                params[f"{pf}.downsample.1.fused_bias"] = np.zeros(out_c, np.float32)
            blocks.append((pf, s, has_ds))
            in_c = out_c
    params["fc.weight"] = linear("fc.weight", 1000, 2048, amplitude)
    params["fc.bias"] = seeded("fc.bias", (1000,), amplitude)

    def bias(x, b):
        return x + b[None, :, None, None]

    def forward(p, inputs):
        x = jax.nn.relu(bias(conv2d(inputs["images"], p["conv1.weight"], 2, 3), p["bn1.fused_bias"]))
        x = jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, (1, 1, 3, 3), (1, 1, 2, 2),
                                  ((0, 0), (0, 0), (1, 1), (1, 1)))
        for pf, s, has_ds in blocks:
            h = jax.nn.relu(bias(conv2d(x, p[f"{pf}.conv1.weight"]), p[f"{pf}.bn1.fused_bias"]))
            h = jax.nn.relu(bias(conv2d(h, p[f"{pf}.conv2.weight"], s, 1), p[f"{pf}.bn2.fused_bias"]))
            h = bias(conv2d(h, p[f"{pf}.conv3.weight"]), p[f"{pf}.bn3.fused_bias"])
            if has_ds:
                x = bias(conv2d(x, p[f"{pf}.downsample.0.weight"], s), p[f"{pf}.downsample.1.fused_bias"])
            x = jax.nn.relu(h + x)
        return jnp.mean(x, axis=(2, 3)) @ p["fc.weight"] + p["fc.bias"]

    batch = 4
    inputs = {"images": sinusoid(batch * 3 * 224 * 224, 0.001).reshape(batch, 3, 224, 224),
              "labels": (np.arange(batch) % 1000).astype(np.int32)}
    return {
        "params": params, "const": {}, "inputs": inputs,
        "latency_inputs": {"images": np.zeros((1, 3, 224, 224), np.float32)},
        "forward": lambda p, c, x: forward(p, x),
        "loss": lambda out, x: cross_entropy(out, x["labels"]),
        "description": "torchvision ResNet-50 v1.5, BatchNorm folded to trainable channel bias, batch 4",
    }


# ── Whisper-tiny encoder (HF WhisperEncoder) ──────────────────────────

def build_whisper():
    d, ffn, n_layers, heads, mels, positions = 384, 1536, 4, 6, 80, 1500
    params = {}

    def lin(name, out_f, in_f, bias=True):
        params[f"model.encoder.{name}.weight"] = linear(f"{name}.weight", out_f, in_f)
        if bias:
            params[f"model.encoder.{name}.bias"] = seeded(f"{name}.bias", (out_f,))

    def vec(name, n):
        params[f"model.encoder.{name}"] = seeded(name, (n,))

    params["model.encoder.conv1.weight"] = seeded("conv1.weight", (d, mels, 3))
    params["model.encoder.conv1.fused_bias"] = seeded("conv1.bias", (d,))
    params["model.encoder.conv2.weight"] = seeded("conv2.weight", (d, d, 3))
    params["model.encoder.conv2.fused_bias"] = seeded("conv2.bias", (d,))
    for i in range(n_layers):
        pf = f"layers.{i}"
        vec(f"{pf}.self_attn_layer_norm.weight", d)
        vec(f"{pf}.self_attn_layer_norm.bias", d)
        lin(f"{pf}.self_attn.q_proj", d, d)
        lin(f"{pf}.self_attn.k_proj", d, d, bias=False)
        lin(f"{pf}.self_attn.v_proj", d, d)
        lin(f"{pf}.self_attn.out_proj", d, d)
        vec(f"{pf}.final_layer_norm.weight", d)
        vec(f"{pf}.final_layer_norm.bias", d)
        lin(f"{pf}.fc1", ffn, d)
        lin(f"{pf}.fc2", d, ffn)
    vec("layer_norm.weight", d)
    vec("layer_norm.bias", d)
    # Frozen in HF (requires_grad=False): a constant, not a trainable leaf.
    const = {"embed_positions": seeded("embed_positions.weight", (positions, d))}

    def forward(p, c, inputs):
        e = "model.encoder."
        x = gelu(conv1d(inputs["input_features"], p[e + "conv1.weight"], p[e + "conv1.fused_bias"], 1, 1))
        x = gelu(conv1d(x, p[e + "conv2.weight"], p[e + "conv2.fused_bias"], 2, 1))
        x = x[0].T + c["embed_positions"]
        for i in range(n_layers):
            pf = f"{e}layers.{i}."
            h = layer_norm(x, p[pf + "self_attn_layer_norm.weight"], p[pf + "self_attn_layer_norm.bias"])
            q = (h @ p[pf + "self_attn.q_proj.weight"] + p[pf + "self_attn.q_proj.bias"]).reshape(positions, heads, -1)
            k = (h @ p[pf + "self_attn.k_proj.weight"]).reshape(positions, heads, -1)
            v = (h @ p[pf + "self_attn.v_proj.weight"] + p[pf + "self_attn.v_proj.bias"]).reshape(positions, heads, -1)
            out = attention(q, k, v).reshape(positions, d)
            x = x + out @ p[pf + "self_attn.out_proj.weight"] + p[pf + "self_attn.out_proj.bias"]
            h = layer_norm(x, p[pf + "final_layer_norm.weight"], p[pf + "final_layer_norm.bias"])
            h = gelu(h @ p[pf + "fc1.weight"] + p[pf + "fc1.bias"])
            x = x + h @ p[pf + "fc2.weight"] + p[pf + "fc2.bias"]
        return layer_norm(x, p[e + "layer_norm.weight"], p[e + "layer_norm.bias"])[None]

    inputs = {"input_features": sinusoid(mels * 3000, 0.001).reshape(1, mels, 3000)}
    return {
        "params": params, "const": const, "inputs": inputs, "latency_inputs": inputs,
        "forward": forward,
        "loss": lambda out, x: jnp.mean(jnp.square(out)),
        "description": "HF Whisper-tiny encoder (4 layers, d=384), 30 s log-mel input",
    }


def build(model_name):
    if model_name.startswith("SmolLM2-"):
        return build_smollm2(model_name)
    return {"SmolVLA": build_smolvla, "StableDiffusion": build_sd,
            "ResNet-50": build_resnet, "Whisper-tiny": build_whisper}[model_name]()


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


def measure(fn, warmup_runs, measurement_runs):
    """At least `warmup_runs` and WARMUP_SECONDS of warmup, then timed runs."""
    last, samples, warmup = None, [], None
    for stage, count in (("warmup", warmup_runs), ("measure", measurement_runs)):
        stage_start = time.perf_counter()
        runs = 0
        while runs < count or (stage == "warmup" and time.perf_counter() - stage_start < WARMUP_SECONDS):
            start = time.perf_counter()
            last = jax.block_until_ready(fn())
            elapsed = (time.perf_counter() - start) * 1000.0
            if stage == "measure":
                samples.append(elapsed)
            runs += 1
        if stage == "warmup":
            warmup = {"runs": runs, "seconds": time.perf_counter() - stage_start}
    return last, samples, warmup


def matmul_probe(device):
    """Relative L2 error of a device f32 matmul against an f64 host result."""
    rng = np.random.default_rng(0)
    a = rng.standard_normal((256, 256)).astype(np.float32)
    b = rng.standard_normal((256, 256)).astype(np.float32)
    got = np.asarray(jax.jit(jnp.matmul)(jax.device_put(a, device), jax.device_put(b, device)), np.float64)
    want = a.astype(np.float64) @ b.astype(np.float64)
    rel = float(np.linalg.norm(got - want) / np.linalg.norm(want))
    return {"relative_l2_error": rel, "verdict": "ieee-f32" if rel < 1e-5 else "reduced-precision-inputs"}


def strided_sample(flat, count=256):
    n = flat.size
    if n <= count:
        return flat.tolist()
    return [float(flat[i * (n - 1) // (count - 1)]) for i in range(count)]


def backend_label(device):
    if device.platform == "gpu":
        kind = getattr(device.client, "platform_version", "").lower()
        return "ROCM" if "rocm" in kind or "hip" in kind else "CUDA"
    return device.platform.upper()


def bench(model_name):
    training_requested = os.environ.get("INFERENA_INFERENCE_ONLY", "0") != "1"
    warmup_runs = int(os.environ.get("INFERENA_WARMUP_RUNS", "5"))
    measurement_runs = int(os.environ.get("INFERENA_MEASUREMENT_RUNS", "20"))
    if warmup_runs < 0 or measurement_runs < 1:
        raise ValueError("warmups must be >= 0 and measurement runs must be >= 1")
    if not math.isfinite(WARMUP_SECONDS) or WARMUP_SECONDS <= 0:
        raise ValueError("INFERENA_WARMUP_SECONDS must be a positive number")

    device = jax.devices()[0]
    backend = backend_label(device)
    gpu_name = device.device_kind if device.platform != "cpu" else (platform.processor() or "cpu")
    probe = matmul_probe(device)
    log(f"device: {gpu_name} ({backend}), jax {jax.__version__}, "
        f"profile: {'strict-f32' if STRICT else 'accelerated'}, f32 matmul probe: {probe}")
    if STRICT and probe["verdict"] != "ieee-f32":
        raise SystemExit("[jax] strict-f32 refused: f32 matmul shows reduced-precision inputs "
                         f"(relative error {probe['relative_l2_error']:.2e})")

    t0 = time.perf_counter()
    spec = build(model_name)
    params = jax.device_put({k: np.ascontiguousarray(v) for k, v in spec["params"].items()}, device)
    const = jax.device_put(spec["const"], device)
    inputs = jax.device_put(spec["inputs"], device)
    latency_inputs = jax.device_put(spec["latency_inputs"], device)
    jax.block_until_ready((params, const, inputs, latency_inputs))
    load_s = time.perf_counter() - t0
    log(f"{model_name}: {len(params)} parameter tensors, "
        f"{sum(int(np.prod(v.shape)) for v in params.values()):,} values, loaded in {load_s:.2f}s")

    forward, loss_of = spec["forward"], spec["loss"]

    def train_step(p, c, x):
        return jax.value_and_grad(lambda q: loss_of(forward(q, c, x), x))(p)

    # Ahead-of-time compile every requested phase once; timing reuses the
    # compiled executables, so no tracing or recompilation is ever measured.
    t0 = time.perf_counter()
    infer_exe = jax.jit(forward).lower(params, const, inputs).compile()
    train_exe = jax.jit(train_step).lower(params, const, inputs).compile() if training_requested else None
    latency_exe = jax.jit(forward).lower(params, const, latency_inputs).compile()
    compile_s = time.perf_counter() - t0
    log(f"compiled {'3' if training_requested else '2'} phases in {compile_s:.2f}s")
    loss_exe = jax.jit(loss_of)

    out, inf_samples, inf_warmup = measure(lambda: infer_exe(params, const, inputs), warmup_runs, measurement_runs)
    loss = float(loss_exe(out, inputs))
    logits = np.asarray(out, dtype=np.float32)
    log(f"inference median {quantile(inf_samples, 0.5):.3f} ms, loss {loss:.6f}")

    train_samples, train_warmup, grad_norm, gradient_norms = None, None, None, {}
    if training_requested:
        (_, grads), train_samples, train_warmup = measure(
            lambda: train_exe(params, const, inputs), warmup_runs, measurement_runs)
        for name, g in grads.items():
            gradient_norms[name] = float(np.sqrt(np.sum(np.square(np.asarray(g, np.float64)))))
        grad_norm = math.sqrt(sum(v * v for v in gradient_norms.values()))
        log(f"training median {quantile(train_samples, 0.5):.3f} ms, grad norm {grad_norm:.6f}")

    _, lat_samples, lat_warmup = measure(
        lambda: latency_exe(params, const, latency_inputs), warmup_runs, measurement_runs)
    log(f"latency median {quantile(lat_samples, 0.5):.3f} ms")

    accelerated_inputs = "f32" if probe["verdict"] == "ieee-f32" else "TF32 (XLA default precision)"
    precision = {
        "comparison_class": "strict-f32" if STRICT else "accelerated",
        "tensor_storage": "f32",
        "matmul_inputs": accelerated_inputs,
        "convolution_inputs": accelerated_inputs,
        "accumulation": "f32",
        "output": "f32",
        "loss": "f32",
        "reduced_precision_allowed": not STRICT,
        "jax_default_matmul_precision": jax.config.jax_default_matmul_precision or "default",
        "f32_matmul_probe": probe,
    }
    flat = logits.astype("<f4").ravel()
    inf_summary, lat_summary = summary(inf_samples), summary(lat_samples)
    train_summary = summary(train_samples) if train_samples else None
    result = {
        "status": "ok",
        "framework": "jax",
        "framework_rev": jax.__version__,
        "model": model_name,
        "device": gpu_name,
        "gpu_name": gpu_name,
        "backend": backend,
        "jax_version": jax.__version__,
        "jaxlib_version": jaxlib.__version__,
        "protocol": {
            "name": PROTOCOL,
            "synthetic_parameter_init": None if model_name.startswith("SmolLM2-") else SYNTHETIC_PARAMETER_INIT,
            "workload": spec["description"],
            "training_requested": training_requested,
            "training_supported": True,
            "training_scope": "forward + loss + backward (jax.value_and_grad); no optimizer update"
                              if training_requested else None,
            "warmup_runs": warmup_runs,
            "warmup_seconds": WARMUP_SECONDS,
            "warmup": {"inference": inf_warmup, "training": train_warmup, "latency": lat_warmup},
            "measurement_runs": measurement_runs,
            "statistic": "median",
            "timing_scope": "synchronized host wall time (block_until_ready); resident inputs; no readback",
            "compile_scope": "XLA ahead-of-time compilation of every requested phase",
        },
        "precision": precision,
        "environment": {"python_version": platform.python_version(), "platform": platform.platform(),
                        "jax_platform": device.platform,
                        "platform_version": getattr(device.client, "platform_version", None)},
        "timings": {
            "compile_s": round(compile_s, 3),
            "inference_ms": round(inf_summary["median"], 3),
            "latency_ms": round(lat_summary["median"], 3),
            "training_ms": round(train_summary["median"], 3) if train_summary else None,
        },
        "timing_samples_ms": {"inference": inf_samples, "latency": lat_samples, "training": train_samples},
        "timing_summary_ms": {"inference": inf_summary, "latency": lat_summary, "training": train_summary},
        "outputs": {
            "logits_hash": "sha256:" + hashlib.sha256(flat.tobytes()).hexdigest(),
            "output_shape": list(logits.shape),
            "logits_sample": [round(v, 6) for v in strided_sample(flat)],
            "loss": round(loss, 6),
            "grad_norm": round(grad_norm, 6) if grad_norm is not None else None,
            "gradient_norms": {k: round(v, 9) for k, v in sorted(gradient_norms.items())},
        },
        "load_s": round(load_s, 3),
    }
    if "workload" in spec:
        result["workload_metrics"] = {
            "prefill_ms": round(inf_summary["median"], 3),
            "prefill_tokens": spec["workload"]["prefill_tokens"],
            "stateless_one_token_ms": round(lat_summary["median"], 3),
            "has_kv_cache": False,
            "decode_ms": None,
        }
    print(json.dumps(result))


if __name__ == "__main__":
    model_name = sys.argv[1] if len(sys.argv) > 1 else "SmolLM2-135M"
    if model_name not in ALL_MODELS:
        print(f"Unknown model: {model_name}. Available: {ALL_MODELS}", file=sys.stderr)
        sys.exit(1)
    if os.environ.get("INFERENA_DRY_RUN") == "1":
        print(f"[jax] dry-run OK: {model_name}", file=sys.stderr)
        sys.exit(0)
    bench(model_name)
