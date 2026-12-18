# inferena

[![CI](https://github.com/kvark/inferena/actions/workflows/ci.yml/badge.svg)](https://github.com/kvark/inferena/actions/workflows/ci.yml)

Single-GPU ML systems benchmark for matched inference and training workloads.

The collection workflow adds validated whole-phase GPU graph replay to the
PyTorch comparison and includes Quest 3S through Android Vulkan. See the
[protocol, controls and scaling results](EXPERIMENT.md). Generated records
stay outside Git; submitted results remain reproducible at `paper-arxiv-1`.

PyTorch and Meganeura currently report the complete timing, precision,
environment, output, and gradient metadata used for strict cross-engine
validation. Other runners remain available while their reporting is brought
up to the same standard.

Inspired by [meganeura's bench/compare.sh](https://github.com/kvark/meganeura/tree/main/bench) pipeline.

## Frameworks

All Rust frameworks use bleeding-edge git dependencies pinned to specific
revisions in `Cargo.toml`. The harness reads these at build time — framework
links in the results tables always point to the exact revision tested.

| Framework | Language | GPU Backend |
|-----------|----------|-------------|
| [PyTorch](https://pytorch.org/) | Python | CUDA / ROCm / XPU / MPS |
| [Candle](https://github.com/huggingface/candle) | Rust | CUDA / Metal / CPU |
| [Burn](https://github.com/tracel-ai/burn) | Rust | wgpu (Vulkan / Metal / DX12) |
| [Luminal](https://github.com/luminal-ai/luminal) | Rust | CUDA / Metal |
| [Meganeura](https://github.com/kvark/meganeura) | Rust | blade (Vulkan / Metal) |
| [Inferi](https://github.com/dimforge/inferi)[^inferi] | Rust | wgpu (Vulkan / Metal) / CUDA |
| [npu](https://github.com/kvark/npu)[^npu] | Rust | NPU: AMD XDNA / Intel NPU 4 / Apple Neural Engine / Hexagon |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | C++ | CUDA / Metal / Vulkan / CPU |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | Python/C++ | CUDA / TensorRT / DirectML / CPU |
| [JAX](https://github.com/jax-ml/jax) | Python | CUDA / TPU / CPU |
| [MAX](https://github.com/modular/modular)[^max] | Python (Mojo kernels) | CUDA / ROCm / CPU |
| [MLX](https://github.com/ml-explore/mlx) | Python | Metal (Apple Silicon only) |

[^inferi]: Opt-in. Inferi compiles its shaders through rust-gpu, and the
    build script installs that toolchain, prompting for consent when it is
    missing — which fails in a build script, since there is no TTY. Install
    it first, then opt in:
    `cargo install cargo-gpu --version 0.10.0-alpha.1 && cargo gpu install`,
    then set `INFERENA_ENABLE_INFERI=1`. Other frameworks are unaffected;
    `run.sh` builds only the crates the requested `--frameworks` need.

[^npu]: Inference only, on a neural processing unit rather than a GPU: npu
    generates the NPU's code itself, through the kernel driver, with no
    vendor SDK. The runner covers the SmolLM2 family, which joins
    `--inference-only` comparisons, Whisper-tiny's encoder and SmolVLA's
    action expert. SmolLM2 weights stay in the checkpoint's bf16; the shared
    synthetic matrices of the others are rounded to bf16, their vectors kept
    in f32. XDNA and Intel NPU 4 multiply bf16 into f32 sums, the Neural
    Engine computes in fp16, so the strict-f32 profile is refused.
    Operations the NPU does not take, or that npu's cost model finds faster
    on the host, run on the CPU; each result lists where every operation ran
    and why (`INFERENA_NPU_CPU_WEIGHT=inf` puts all it can on the NPU).
    Results tables give its rows a platform section of their own, headed
    `NPU: <device> + <host CPU>`, with their own best values, so an NPU is
    never ranked against the machine's GPU. It refuses to run without an
    NPU, since its CPU path is a reference rather than the engine under
    test. On Linux it needs `/dev/accel/accel0`, usually through the
    `render` group.

[^max]: Inference only — MAX has no autograd. The runner covers the SmolLM2
    family and joins `--inference-only` comparisons. Its strict-f32 profile
    is refused on devices whose f32 matmul probe shows TF32-like error (NVIDIA
    GPUs as of MAX 26.7). The accelerated profile mirrors PyTorch bf16
    autocast by default; `INFERENA_MAX_PRECISION=bf16` runs everything in
    bf16, as MAX would serve the model (about 2% logit drift, which the
    harness rejects).

## Platform support

| Framework | Linux | macOS | Windows |
|-----------|:-----:|:-----:|:-------:|
| PyTorch | CUDA, ROCm, XPU, CPU | MPS, CPU | CUDA, XPU, CPU |
| ONNX Runtime | CUDA, TensorRT, CPU | CoreML, CPU | DirectML, CPU |
| JAX | CUDA, TPU, CPU | CPU | CPU |
| MAX | CUDA, ROCm, CPU | CPU | — |
| Candle | CUDA, CPU | Metal, CPU | CPU |
| Burn | Vulkan, CPU | Metal, CPU | — |
| Luminal | CUDA | Metal | — |
| Meganeura | Vulkan | Metal | Vulkan |
| Inferi | CUDA, Vulkan | Metal | CUDA, Vulkan |
| npu | AMD XDNA, Intel NPU 4 | Neural Engine | — |
| llama.cpp | CUDA, Vulkan, CPU | Metal, CPU | CUDA, Vulkan, CPU |
| MLX | — | Metal | — |

Frameworks that can't run on a given platform are reported as `✗` in the results.

## Models

Each model has its own page with architecture details, benchmark caveats,
and results tables.

The paired runners also support pinned **SmolLM2-360M and SmolLM2-1.7B** base
checkpoints. These opt-in scaling workloads are not part of the historical
results table. Use `--inference-only` for the same forward-only protocol across
sizes when f32 training does not fit; absent training is not a validated result.
The measured 1.7B workload exposes host-backed buffer placement on the RTX 5070;
see the experiment notes before treating it as an all-VRAM scaling point.

| Model | Type | Params | Results |
|-------|------|-------:|---------|
| [SmolLM2-135M](models/SmolLM2-135M.md) | Text LLM | 135M | [results](models/SmolLM2-135M.md#results) |
| [SmolVLA](models/SmolVLA.md) | Robotics Action Expert | 99.85M | [results](models/SmolVLA.md#results) |
| [Conditioned diffusion U-Net](models/StableDiffusion.md) | Conv + attention U-Net | 10.93M | [results](models/StableDiffusion.md#results) |
| [ResNet-50](models/ResNet-50.md) | Image Classification (CNN) | 25.53M | [results](models/ResNet-50.md#results) |
| [Whisper-tiny encoder](models/Whisper-tiny.md) | Speech Encoder | 8.21M | [results](models/Whisper-tiny.md#results) |

## What it measures

For each instrumented framework and model, Inferena records:

1. **Compile** — Graph/compiler specialization and executable preparation
   (seconds). The JSON describes the scope: Meganeura includes parameter/input
   upload, calibrated search and construction qualification; PyTorch includes
   first specializations of the requested phases. PyTorch reports capture and
   validation separately.
2. **Inference** — A no-gradient full forward pass with fixed deterministic
   input (milliseconds). For decoder LLMs this is explicitly the 128-token
   prefill measurement.
3. **Latency** — A matched single-token or minimal-batch workload
   (milliseconds). The current LLM workload is a stateless one-token forward
   without a KV cache, so it is not reported as decode latency.
4. **Training** — Forward, loss, and backward together, without an optimizer
   update (milliseconds).

Each series uses configurable warmups followed by retained raw samples and
reports the median and interquartile range. Correctness requires agreement in
canonical output shape, loss, and a deterministic 256-value sample spanning
the output tensor. The audited runners must also report total and
per-parameter gradient norms. A close loss by itself is not enough to validate
a result, and inference and training validity are recorded independently.

Precision is part of every result:

- The default is the practical **accelerated** configuration. It permits AMP,
  bf16/fp16 storage and arithmetic, and hardware acceleration, subject to the
  recorded numerical gates. PyTorch uses native bf16 when supported, otherwise
  fp16. Its frozen `auto` recipe uses F32 for SmolLM2-135M one-token latency,
  which is faster than the qualified FP16/F32 projection-wrapper recipe on both
  local GPUs; prefill and training retain the default dtype.
  FP16 training uses gradient scaling.
  Meganeura's default `Auto` path keeps f32 storage and searches eligible f16
  and bf16 matrix inputs, subject to device, accuracy and timing checks.
  Every result records the arithmetic actually used.
- `--strict` disables those paths for an f32 control run. PyTorch TF32 and
  Meganeura f16 cooperative-matrix paths are disabled. Native f32 cooperative
  matrices remain allowed.

These are the only two collection profiles. Accelerated permits each engine's
available optimizations; it does not require identical internal dtypes.
BF16 permission does not force a conversion or add a collection column.
Mixed storage receipts list their actual dtypes; strict mode rejects BF16.
The collector's `--autocast bf16`, `--autocast fp16` or `--autocast off` fixes
ordinary PyTorch autocast before collection; the default `auto` selects a declared model/backend recipe,
with no retry in another dtype after a numerical or compilation failure. Strict remains f32. CPU-only
correctness references remain f32 and supply no GPU comparison timings.

Accelerated PyTorch uses a strict-f32 forward oracle and a common training
gate for TF32, BF16 and FP16. SmolLM2-135M, 360M and 1.7B run 256 matched real-text updates,
with fixed probe and held-out checks; other models retain the 32-update
synthetic numerical check. Qualification restores the checkpoint before timing.
Each engine's original f32 oracle supplies the cross-engine output and gradient
checks. Accelerated pretrained language-model outputs must preserve the full
probability distribution and labelled loss against that oracle; raw-logit error
is diagnostic. Every training/probe/held-out loss must meet the 2% bound;
curve L2 is diagnostic. Non-language outputs retain the tensor-fidelity gate.
Graph replay includes forward/loss/scaled backward; scaler housekeeping runs
after replay inside the measured step.

The development collection protocol is **v33**, still 30 pairs per GPU.
PyTorch qualifies both inference and latency against F32, including the smaller
ResNet batch and shorter SmolVLA action sequence. Each receipt records the checked
output shape; failed latency leaves its timings empty.
Native candidates also pass a full-output/gradient check against the original
graph in F32, including the first candidate and cached decisions. This adds
reference preparation time, recorded in `compile_s`, before the 30-second search.
Search refreshes inputs before each step to match benchmark execution.
`scripts/amp_reference.py` provides optional dtype and `--repeated-batch`
diagnostics; `scripts/convergence.py` separately compares both engines on real
text. Native search checks each candidate against F32 and repeats two fresh
executions of the selected program. See the [current protocol](EXPERIMENT.md#development-v33-repeat-the-final-selected-program).
The completed October 11 v18 cohort retains its frozen source and arithmetic
policy. Keep its records separate from the new qualification protocol.

Native precision experiments use `INFERENA_MEGANEURA_PRECISION`:
`auto` searches qualified BF16 forward matrix multiplication alongside the
existing F32/FP16 paths; `fp16` also permits reduced derivative kernels;
`bf16-forward` converts supported forward matrices/convolutions;
`bf16` also narrows eligible dense derivatives; `bf16-inputs` keeps matrix
results in f32 while narrowing operands. Parameters, accumulation, losses and
master gradients remain f32. BF16 requires native storage and 16×16×16,
8×16×16 (B570), or 8×8×8 (Apple) BF16/F32 cooperative matrices. Conversion
costs are included in every step.
Auto can also narrow private Winograd transform buffers and products while
retaining F32 graph interfaces; each candidate must pass the same F32 gate.
See the [M3 diagnostic](EXPERIMENT.md#m3-checked-cooperative-matrix-diagnostic)
for qualified search results.

```sh
INFERENA_MEGANEURA_PRECISION=bf16-inputs MEGANEURA_TUNE=0 \
  frameworks/meganeura/run.sh Whisper-tiny
```

These overrides emit diagnostic receipts and the paired collector rejects
them. They must pass the original-graph F32 check before timing; that arithmetic
check does not establish training convergence or an independent implementation
comparison. The optional experiments add no columns. The
[BF16 investigation](ANALYSIS.md#rectangular-bf16-and-cohort-qualification-october-14-2026)
records the current evidence for choosing candidates.

PyTorch uses `torch.compile` in `default` mode, including on Windows and MPS.
CUDA, HIP and XPU runs use explicit whole-phase graph replay by default.
MPS and CPU have no equivalent replay API here. Before timing, the runner
checks repeated outputs and every participating gradient, then checks replay
against ordinary execution. This repeatability check is separate from
cross-engine validation and Quest's full-tensor host CPU oracle.

A requested compiler or backend failure is an error. A training qualification
failure preserves already-qualified inference as `status: partial`; failed and
unattempted phases have null timings. Runtime failures such as OOM and device
loss remain errors with their tracebacks. For diagnosis, request eager explicitly
in a separate results directory:

```bash
INFERENA_TORCH_MODE=eager INFERENA_GRAPH_REPLAY=0 INFERENA_REFERENCE_DIAGNOSTIC=1 \
  ./run.sh -m Whisper-tiny -f pytorch --results-dir ../eager-diagnostic
```

## Prerequisites

- **Rust** toolchain (for Candle, Burn, Luminal, Meganeura)
- **uv** for automatic installation of the Python version in `.python-version`
- **GPU drivers** for your hardware

### RunPod setup

Based on Ubuntu-22 template:
```bash
apt update
apt install vulkan-tools libvulkan-dev glslang-tools libssl-dev pkg-config nvidia-cuda-toolkit
curl -LsSf https://astral.sh/uv/install.sh | sh
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source ~/.bashrc
```

### Ubuntu/Debian system packages

```bash
# Common (Vulkan for Burn, Meganeura)
sudo apt install vulkan-tools libvulkan-dev glslc libssl-dev pkg-config

# NVIDIA GPU:
sudo apt install nvidia-driver-595          # driver (version may vary)
sudo apt install nvidia-cuda-toolkit        # nvcc — needed for Candle, Luminal
# CUDA runtime libraries are provided by pip packages (nvidia-cublas-cu12, etc.)

# AMD GPU:
# sudo apt install rocm-dev libdrm-common librocm-core1
# Some ROCm-built shared libs look for amdgpu.ids under /opt/amdgpu (AMD's
# prefix), but Ubuntu installs it under /usr/share. Symlink once:
#   sudo mkdir -p /opt/amdgpu/share/libdrm
#   sudo ln -s /usr/share/libdrm/amdgpu.ids /opt/amdgpu/share/libdrm/amdgpu.ids
# JAX's ROCm plugin hard-links rocprofiler-sdk + roctracer. On Ubuntu 26.04
# (resolute) those aren't packaged yet — AMD's official apt repo ships them
# only for noble/24.04. Without them JAX falls back to CPU; to get GPU JAX,
# manually `dpkg -i` the `~24.04_amd64.deb` files from
# https://repo.radeon.com/rocm/apt/7.1/pool/main/r/ for rocprofiler-register,
# rocprofiler-sdk, roctracer, rocm-core (ROCm-compatible but unmanaged).

# Intel GPU (Arc, Data Center GPU, Xe iGPU):
# sudo apt install libze-intel-gpu1 libze1 intel-opencl-icd intel-ocloc
# intel-opencl-icd supplies the shared IGC compiler used by Level Zero; this
# benchmark does not submit OpenCL work. intel-ocloc is needed by Triton XPU.
# SYCL/oneMKL runtime libs ship as dependencies of the torch+xpu wheel.

# Enable torch.compile on CPU (Inductor needs Python headers + g++):
# sudo apt install python3-dev g++
# Requested compilation fails explicitly if these are missing; no eager fallback.
```

Run `./run.sh --check` after setup to verify what's working and get
install hints for anything missing.

## Quick start

For a standalone comparison, install
[uv](https://docs.astral.sh/uv/getting-started/installation/) and run:

```bash
bash scripts/setup.sh cu130                 # or rocm7.2, xpu, mps, cpu
source .venv/bin/activate
python scripts/prepare_models.py SmolLM2-135M
./run.sh -f pytorch,meganeura
```

On Windows, use `scripts/setup.ps1 cu130` (or `xpu`, `cpu`) from PowerShell,
then `.venv/Scripts/python.exe scripts/prepare_models.py SmolLM2-135M`.
Run `bash run.sh -f pytorch,meganeura` through Git Bash. The wrapper finds
`.venv`; an explicit `PYTHON` takes precedence.
Setup refuses to overwrite an existing environment. Pass a new path as its
second argument to keep multiple vendor environments. Drivers and SDKs remain
system prerequisites.

### Full cohort collection

The collection source is maintained on one branch while the protocol settles.
The provisional collection tags were removed; use the same full branch revision
on every machine, and check the current readiness finding before collecting:

```sh
git fetch origin
git switch experiment/p3hpc-cuda-graphs
git pull --ff-only
```

Read the [current protocol and readiness notes](EXPERIMENT.md) before starting
a cohort. Qualify the pinned revision on each platform first; previous-cohort
success does not qualify a new compiler.

For the paired P3HPC campaign, install [uv](https://docs.astral.sh/uv/getting-started/installation/)
once, then let the setup script install Python and the pinned requirements:

```bash
bash scripts/setup.sh cu130                 # new .venv; Python downloaded automatically
# Other wheel backends: xpu, rocm7.2, cpu; mps uses the macOS PyPI wheel.
.venv/bin/python scripts/p3hpc.py
```

On native Windows, from PowerShell:

```powershell
.\scripts\setup.ps1 cu130
.\.venv\Scripts\python.exe scripts\p3hpc.py
```

After activating that environment, the collection command on every platform is
simply **`python scripts/p3hpc.py`**. Run it from a clean checkout of the same
collection revision on each machine. It prepares missing pinned 135M weights,
or verifies/adopts an exact legacy cache, detects the reference backend and
matching native GPU, and validates all five common models in both precision
classes inside three fresh-process measurement replicates
per condition (at least 5 warmup calls and 10 seconds, then 20 samples). No CPU/eager timing substitution, automatic model
exclusion, discarded sample, or retry is allowed. Strict gradients must pass
the 5% gate in every process. Accelerated gradients retain every sample under
a 10% safety ceiling, then require the median cross-engine error to remain
below 5% across the three processes. Every raw result remains in the campaign.
The primary matrix has 30 paired processes per device. Meganeura always uses
qualified calibrated graph/kernel/submission search, with submission counts
from 1 through 64 (powers of two) available on every GPU.
The v18 native policy retains up to 16 graph/schedule forms and compares
qualified programs after two warmup pairs and at least 250 ms, within the
shared 30-second per-session budget. A campaign-local kernel memo lets runs 2/3
reuse completed kernel comparisons; whole-program search and fresh numerical
checks still run. Receipts distinguish cold and warm preparation. Use
`--no-kernel-memo` for an independent-search study. Qualify the new pin before
collection; do not mix v18 records with earlier campaigns.
Quest 3S joins through `--backend android --adb-serial <IP>:5555 --android-ndk <NDK-r27>`.
It uses the same native search/measurement policy and a full-tensor host CPU f64
correctness oracle. Its timings have no paired PyTorch GPU ratio. See the
[Quest setup and collection instructions](EXPERIMENT.md#quest-3s).
PyTorch uses default compilation
with a 120-second compilation deadline, not max-autotune. CUDA, ROCm and XPU
use qualified whole-phase graph replay; MPS compiles without an equivalent
public replay API. No `--no-max-autotune` argument is needed. Optional search
and replay ablations are separate overrides, not the primary matrix.
ROCm Whisper uses ordinary compiled automatic SDPA, with HIP graph replay
enabled; the eager-efficient SDPA workaround did not restore repeatability.
No `--sdpa` argument is needed. Classified numerical failures are retained
per phase, and the remaining planned conditions continue. One separate eager,
uncaptured, same-GPU math-attention diagnostic can validate native outputs,
but its timings never replace failed compiled timings. Unknown execution or
configuration errors still stop the campaign. See [the failure policy](EXPERIMENT.md#failed-references-and-the-separate-eager-diagnostic).

The printed `../inferena-results/<host>-<UTC>-<source>/` directory contains the
manifest, records and logs. Records are written atomically after each completed
engine. A 1,200-second watchdog bounds each paired process and its workers;
`watchdog.json` preserves timeouts, which stop collection without retrying.
Use `--run-seconds N` to declare a different process safety limit.
Keep that whole directory; `campaign.json` must say
`"status": "complete"` for all gates to have passed. `complete-with-failures`
means all planned conditions were attempted, with failures preserved and
exit code 1. Incomplete phase replicate groups are not aggregate timings. Nothing is
added to Git; `../inferena-results/latest.tgz` is replaced with an archive of
the latest run's reports, records, logs and validation receipts. Raw tensors,
reference arrays, source snapshots and executables remain in the original result
directory and are omitted from the tgz. Older result directories remain intact.
Copy that archive before another run. Optional `--qualify-only --models ResNet-50
--precisions strict` provides a short new-device check; it does not collect
publication timings. Larger SmolLM2 sizes are a separate opt-in
cloud-GPU-only collection: `python scripts/p3hpc.py --models SmolLM2-360M SmolLM2-1.7B`.

Windows still needs Git for Windows: the Python collector locates Git Bash for
the underlying runners. CUDA setup also installs the matching Windows Triton
compiler; it is not included by the PyTorch wheel. Existing environments are
never replaced; pass a second argument to choose a new path. Setup verifies the
common PyTorch source and runs a small
forward/backward probe in each reference mode, including CUDA Graph replay.
GPU drivers and Rust's platform build tools remain system prerequisites.
See [Windows collection](EXPERIMENT.md#windows-nvidia) and
[XPU and Nsight instructions](EXPERIMENT.md).

Requirements files cannot select/install an interpreter by themselves. For
the broader, non-paper runner dependencies, `uv venv .venv` also reads
`.python-version` and downloads Python, then install the desired requirements:

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -r requirements-nvidia.txt    # NVIDIA CUDA; other vendor files are separate cohorts
./run.sh                                     # practical defaults, all models/frameworks
./run.sh -m SmolLM2-135M                     # single model
./run.sh -m SmolLM2-135M -f pytorch          # single model + framework
./run.sh --json                              # machine-readable output
./run.sh --strict                            # controlled f32 comparison
./run.sh --warmup-runs 5 --measurement-runs 20
./run.sh --results-dir ../paper-results       # preserve a named experiment
./run.sh -f meganeura -m Whisper-tiny --profile --profile-samples 5
```

`--profile` retains the ordinary grouped-pass timing as the reported benchmark,
then asks Meganeura to collect repeated per-dispatch hardware timestamps for
inference, latency, and training. Structured JSON sidecars are written under
`<results-dir>/profiles/` and referenced by the Meganeura result artifact.
They include the selected pipeline variants, phase and kernel-family
breakdowns, workgroup geometry, driver pipeline statistics when available,
and the instrumentation-overhead ratio. Capture tools such as RenderDoc are
not required. PyTorch writes a separate profiler timeline after its ordinary
measurements. GPU pass intervals are not kernel-only time, and subtracting
their sum from wall time does not measure CPU overhead or barriers.
Summarize one Meganeura profile or compare two revisions with:

```bash
python3 scripts/profile_report.py results/profiles/<profile>.json
python3 scripts/profile_report.py before.json after.json --top 20
```

For Nsight Systems, choose a fresh directory and one model per invocation:

```bash
mkdir -p ../nsys-smollm
INFERENA_NSYS="$(command -v nsys)" INFERENA_NSYS_DIR="$(cd ../nsys-smollm && pwd)" \
  ./run.sh -m SmolLM2-135M -f pytorch,meganeura --results-dir ../nsys-smollm
```

These runs are marked diagnostic, excluded from charts, and cannot use
`--update`. Their timings must not replace ordinary measurements.

### Select a backend or larger model

Set `INFERENA_TORCH_BACKEND=cuda|rocm|xpu|mps|cpu` to require that backend.
On multi-GPU machines, use the vendor's visibility variables for PyTorch and
`MEGANEURA_DEVICE_ID` for Meganeura. List native adapters with:

```bash
cargo run --release --locked -p inferena-meganeura -- --list-devices
```

The wrapper leaves Vulkan driver visibility unchanged. Use
`--allow-integrated-gpu` to disable the harness's discrete-GPU preference.
Larger SmolLM2 models are opt-in:

```bash
python scripts/prepare_models.py SmolLM2-360M SmolLM2-1.7B
./run.sh -m SmolLM2-360M -f pytorch,meganeura
./run.sh -m SmolLM2-1.7B -f pytorch,meganeura --inference-only
```

`--inference-only` reports training as unrequested. Standalone runs can override
the two-second minimum warmup with `INFERENA_WARMUP_SECONDS`; cohort collection
rejects this override to preserve its fixed protocol.

Inferena normally builds the Meganeura revision pinned in `Cargo.toml`. When
developing both sibling repositories, opt into the local working tree
explicitly; the result records the revision with a `-dirty` suffix when
appropriate:

```bash
INFERENA_MEGANEURA_PATH=../meganeura ./run.sh -f pytorch,meganeura
```

### Download pre-trained weights

```bash
python scripts/prepare_models.py SmolLM2-135M
```

This downloads an immutable revision, verifies file hashes and writes
`models/<name>/source.json`. Existing mismatched files are rejected.
`./run.sh --download` uses the same helper. SmolLM2-360M uses the base
checkpoint; move old Instruct weights aside before preparing that model.

Or generate random-init weights locally (no network needed):

```bash
python3 models/generate_weights.py SmolLM2-135M
```

Synthetic SmolVLA, diffusion, ResNet and Whisper parameters use the shared
`name-index-uniform-v1` initializer. Earlier sine-fixture results belong to a
different workload and must not be mixed into a new cohort.

### Fast regression checks

```bash
cargo test --locked -p inferena-harness -p inferena-meganeura
python -m unittest discover -s frameworks/pytorch -p 'test_*.py'
python -m unittest discover -s scripts -p 'test_android.py'
python scripts/check_environment.py --backend cpu
```

CI publishes Python coverage for the runners. GPU replay still requires a
backend-specific qualification; run the environment probe with your actual
backend before collecting data. `--mode eager --no-replay` is available for
an explicit diagnostic probe.

## Project structure

```
./
├── run.sh                    # Main entry point
├── .github/workflows/ci.yml  # CI: build check + smoke test with Lavapipe
├── harness/                  # Rust: orchestration, timing, output comparison
├── frameworks/
│   ├── pytorch/              # Python + bash wrapper (HF transformers)
│   ├── burn/                 # Rust (wgpu backend, LLaMA-style model)
│   ├── luminal/              # Rust (graph-compiled, e-graph optimized)
│   └── meganeura/            # Rust (blade-graphics, graph compiled)
├── models/
│   ├── SmolLM2-135M.md       # Model description + results
│   ├── SmolVLA.md            # Model description + results
│   ├── download.sh           # HuggingFace model downloader
│   └── generate_weights.py   # Generate random-init weights locally
└── results/                  # Benchmark output (gitignored, per-run)
```

## License

MIT
