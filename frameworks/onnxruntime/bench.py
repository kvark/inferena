#!/usr/bin/env python3
"""ONNX Runtime benchmark runner for inferena.

The model, its synthetic or checkpoint weights, the inputs and the loss are
taken verbatim from the PyTorch runner (frameworks/pytorch/bench.py), exported
to ONNX with static shapes, and executed with onnxruntime. ONNX Runtime has no
training here: the runner reports inference and one-call latency only.
"""

import hashlib
import importlib.util
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
PYTORCH_DIR = ROOT_DIR / "frameworks" / "pytorch"
PROTOCOL = "inferena-onnxruntime-v1"
WARMUP_SECONDS = float(os.environ.get("INFERENA_WARMUP_SECONDS", "10"))
SAMPLE_COUNT = 256

SUPPORTED_MODELS = ("SmolLM2-135M", "SmolVLA", "StableDiffusion", "ResNet-50", "Whisper-tiny")
# Inputs that only feed the loss, never the forward graph.
LOSS_ONLY_INPUTS = ("labels", "noise_target")


def log(message):
    print(f"[onnxruntime] {message}", file=sys.stderr)


def load_pytorch_runner():
    """Import the PyTorch runner as a library so the workload definition is shared."""
    # Its sibling modules (execution, budget, amp, ...) are plain top-level imports.
    if str(PYTORCH_DIR) not in sys.path:
        sys.path.insert(1, str(PYTORCH_DIR))
    spec = importlib.util.spec_from_file_location("inferena_pytorch_bench", PYTORCH_DIR / "bench.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── Providers ─────────────────────────────────────────────────────────

def select_providers(strict):
    """Best available execution provider, with explicit f32 math options."""
    import onnxruntime as ort
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        # TF32 is ORT's CUDA default; make the choice explicit either way.
        options = {"use_tf32": "0" if strict else "1"}
        return [("CUDAExecutionProvider", options), "CPUExecutionProvider"], "cuda"
    for name in ("ROCMExecutionProvider", "MIGraphXExecutionProvider", "DmlExecutionProvider",
                 "CoreMLExecutionProvider"):
        if name in available:
            return [name, "CPUExecutionProvider"], "cpu"
    return ["CPUExecutionProvider"], "cpu"


def device_label(session):
    active = session.get_providers()[0]
    if active == "CPUExecutionProvider":
        return "cpu", platform.processor() or "cpu", active
    gpu_name = "gpu"
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return "gpu", gpu_name, active


# ── Export ────────────────────────────────────────────────────────────

def export(pt, model_type, model, inputs, path):
    """Export the PyTorch runner's forward (logits only) with static shapes."""
    import torch

    names = [name for name in inputs if name not in LOSS_ONLY_INPUTS]

    class Forward(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, *args):
            batch = dict(zip(names, args))
            return pt._benchmark_logits(model_type, pt._benchmark_forward(model_type, self.model, batch))

    with torch.no_grad():
        torch.onnx.export(Forward(), tuple(inputs[name] for name in names), str(path),
                          input_names=names, output_names=["output"], opset_version=17,
                          dynamo=False)
    return names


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


class BoundSession:
    """Device-resident inputs and outputs via IOBinding; Run() synchronizes."""

    def __init__(self, session, names, inputs, device):
        import onnxruntime as ort
        self.session = session
        self.binding = session.io_binding()
        self.values = {}
        for name in names:
            array = np.ascontiguousarray(inputs[name].detach().cpu().numpy())
            value = ort.OrtValue.ortvalue_from_numpy(array, device, 0)
            self.values[name] = value
            self.binding.bind_ortvalue_input(name, value)
        self.binding.bind_output("output", device)

    def __call__(self):
        self.session.run_with_iobinding(self.binding)

    def output(self):
        value = self.binding.copy_outputs_to_cpu()[0]
        return np.asarray(value.numpy() if hasattr(value, "numpy") else value, dtype=np.float32)


def measure(fn, warmup_runs, measurement_runs):
    start = time.perf_counter()
    runs = 0
    while runs < warmup_runs or time.perf_counter() - start < WARMUP_SECONDS:
        fn()
        runs += 1
    warmup = {"runs": runs, "seconds": time.perf_counter() - start}
    samples = []
    for _ in range(measurement_runs):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return samples, warmup


def strided_sample(flat, count=SAMPLE_COUNT):
    n = flat.size
    if n <= count:
        return flat.tolist()
    return [float(flat[i * (n - 1) // (count - 1)]) for i in range(count)]


# ── Main ──────────────────────────────────────────────────────────────

def bench(model_name):
    import onnxruntime as ort
    import torch

    strict = os.environ.get("INFERENA_STRICT", "0") == "1"
    training_requested = os.environ.get("INFERENA_INFERENCE_ONLY", "0") != "1"
    warmup_runs = int(os.environ.get("INFERENA_WARMUP_RUNS", "5"))
    measurement_runs = int(os.environ.get("INFERENA_MEASUREMENT_RUNS", "20"))
    if warmup_runs < 0 or measurement_runs < 1:
        raise SystemExit("[onnxruntime] warmups must be >= 0 and measurement runs >= 1")

    pt = load_pytorch_runner()
    spec = pt.MODEL_REGISTRY[model_name]
    model_type = spec["type"]
    providers, io_device = select_providers(strict)
    log(f"providers: {providers}, profile: {'strict-f32' if strict else 'accelerated'}")

    # Same weights and inputs as the PyTorch runner, built on the host in f32.
    t0 = time.perf_counter()
    with torch.no_grad():
        model = pt.load_model(model_name, spec, "cpu").float().eval()
    if model_type == "causal_lm":
        # SDPA's traced masking path does not export; eager attention is the
        # same math.
        model.config._attn_implementation = "eager"
    load_s = time.perf_counter() - t0
    inputs = pt.prepare_inputs(model_type, model, "cpu")
    latency_inputs = pt.prepare_latency_inputs(model_type, model, inputs, "cpu")
    latency_shared = latency_inputs is inputs

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    with tempfile.TemporaryDirectory(prefix="inferena-onnx-") as workdir:
        # Cold start: export plus session creation (graph optimization, kernel
        # selection) of the measured graph.
        t0 = time.perf_counter()
        names = export(pt, model_type, model, inputs, Path(workdir) / "model.onnx")
        session = ort.InferenceSession(str(Path(workdir) / "model.onnx"), options, providers=providers)
        compile_s = time.perf_counter() - t0
        log(f"active providers: {session.get_providers()}; export + session {compile_s:.2f}s")
        lat_compile_s = 0.0
        if latency_shared:
            lat_session, lat_names = session, names
        else:
            t0 = time.perf_counter()
            lat_names = export(pt, model_type, model, latency_inputs, Path(workdir) / "latency.onnx")
            lat_session = ort.InferenceSession(str(Path(workdir) / "latency.onnx"), options,
                                               providers=providers)
            lat_compile_s = time.perf_counter() - t0
    del model

    device, gpu_name, backend = device_label(session)
    if device == "cpu":
        io_device = "cpu"

    run = BoundSession(session, names, inputs, io_device)
    inf_samples, inf_warmup = measure(run, warmup_runs, measurement_runs)
    output = run.output()
    loss = float(pt._benchmark_loss(model_type, torch.from_numpy(output), inputs))
    log(f"inference median {quantile(inf_samples, 0.5):.3f} ms, loss {loss:.6f}")

    lat_run = run if latency_shared else BoundSession(lat_session, lat_names, latency_inputs, io_device)
    lat_samples, lat_warmup = measure(lat_run, warmup_runs, measurement_runs)
    log(f"latency median {quantile(lat_samples, 0.5):.3f} ms")

    cuda = backend == "CUDAExecutionProvider"
    matmul = "f32" if strict or not cuda else "tf32"
    precision = {
        "comparison_class": "strict-f32" if strict else "accelerated",
        "tensor_storage": "f32",
        "accumulation": "f32",
        "output": "f32",
        "matmul_inputs": matmul,
        "convolution_inputs": matmul,
        "reduced_precision_allowed": matmul != "f32",
        "provider_options": {"use_tf32": not strict} if cuda else None,
    }
    flat = output.astype("<f4").ravel()
    inf_summary, lat_summary = summary(inf_samples), summary(lat_samples)
    result = {
        "framework": "onnxruntime",
        "model": model_name,
        "device": device,
        "gpu_name": gpu_name,
        "backend": backend,
        "onnxruntime_version": ort.__version__,
        "status": "partial" if training_requested else "ok",
        "training_unavailable": "ONNX Runtime runner is inference only" if training_requested else None,
        "protocol": {
            "name": PROTOCOL,
            "training_requested": training_requested,
            "training_supported": False,
            "synthetic_parameter_init": pt.SYNTHETIC_PARAMETER_INIT,
            "warmup_runs": warmup_runs,
            "warmup_seconds": WARMUP_SECONDS,
            "warmup": {"inference": inf_warmup, "latency": lat_warmup},
            "measurement_runs": measurement_runs,
            "statistic": "median",
            "timing_scope": "host wall time of a synchronous Run(); device-resident inputs via IOBinding; "
                            "no output readback",
            "compile_scope": "torch.onnx export plus InferenceSession creation of the measured graph; "
                             "the separate static latency graph is excluded",
            "graph": "PyTorch runner's model and inputs, exported with static shapes (opset 17)",
        },
        "precision": precision,
        "environment": {"python_version": platform.python_version(), "platform": platform.platform(),
                        "torch_version": torch.__version__},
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
            "output_shape": list(output.shape),
            "logits_sample": [round(v, 6) for v in strided_sample(flat)],
            "loss": round(loss, 6),
            "grad_norm": None,
            "gradient_norms": {},
        },
        "load_s": round(load_s, 3),
        "latency_compile_s": round(lat_compile_s, 3),
    }
    if model_type == "causal_lm":
        result["workload_metrics"] = {
            "prefill_ms": round(inf_summary["median"], 3),
            "prefill_tokens": int(inputs["input_ids"].shape[1]),
            "stateless_one_token_ms": round(lat_summary["median"], 3),
            "has_kv_cache": False,
            "decode_ms": None,
        }
    print(json.dumps(result))


def main():
    model_name = sys.argv[1] if len(sys.argv) > 1 else "SmolLM2-135M"
    if model_name not in SUPPORTED_MODELS:
        log(f"unsupported model: {model_name}. Available: {list(SUPPORTED_MODELS)}")
        sys.exit(1)
    if os.environ.get("INFERENA_DRY_RUN") == "1":
        log(f"dry-run OK: {model_name}")
        sys.exit(0)
    bench(model_name)


if __name__ == "__main__":
    main()
