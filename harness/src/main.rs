#![allow(clippy::print_literal)]

use clap::Parser;
use serde::{Deserialize, Serialize};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Workload/validation contract; the PyTorch execution protocol is versioned separately.
pub const PAPER_PROTOCOL: &str = "inferena-paper-v6";

/// Result produced by each framework benchmark runner.
/// Every runner must print exactly one JSON object matching this schema to stdout.
/// Extra framework-specific fields (e.g. torch_version) are preserved in `extra`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchResult {
    pub framework: String,
    pub model: String,
    pub device: String,
    pub gpu_name: String,
    pub timings: Timings,
    pub outputs: Outputs,
    /// GPU memory usage, when the runner can report it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory: Option<MemoryReport>,
    /// Framework-specific extra fields (torch_version, driver_name, etc.).
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Timings {
    /// Time to compile/optimize the model (seconds).
    pub compile_s: f64,
    /// Inference (full forward pass) time (milliseconds).
    pub inference_ms: f64,
    /// Single-token / minimal-input latency (milliseconds).
    #[serde(default)]
    pub latency_ms: Option<f64>,
    /// Forward/loss/backward time, absent when unrequested or unqualified.
    #[serde(default)]
    pub training_ms: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Outputs {
    /// SHA-256 hash of the full logits tensor (flattened, f32 little-endian bytes).
    pub logits_hash: String,
    /// Canonical logical shape of the output tensor.
    #[serde(default)]
    pub output_shape: Vec<usize>,
    /// Deterministic sample of output values for numerical comparison.
    pub logits_sample: Vec<f64>,
    /// Scalar loss value from the fake training step.
    pub loss: f64,
    /// L2 norm of all parameter gradients after the measured training step.
    #[serde(default)]
    pub grad_norm: Option<f64>,
    /// Per-parameter gradient L2 norms keyed by canonical parameter name.
    #[serde(default)]
    pub gradient_norms: std::collections::BTreeMap<String, f64>,
}

/// GPU memory usage for one framework run.
///
/// The two engines account for memory differently and their per-phase
/// figures must not be placed in a single table column without their
/// `basis` label: Meganeura reports what its execution plan allocates,
/// while PyTorch reports a caching-allocator high-water mark.
///
/// `device.process_bytes` is the cross-engine comparable number. It is the
/// driver's own per-process figure, so it includes context, pipeline, and
/// driver overhead that neither engine's internal accounting sees, and it
/// is not disturbed by an unrelated workload sharing the GPU.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryReport {
    #[serde(default)]
    pub device: Option<DeviceMemory>,
    /// Per-phase engine accounting, keyed by `inference`/`latency`/`training`.
    #[serde(default)]
    pub phases: std::collections::BTreeMap<String, PhaseMemory>,
    /// Caveats a reader needs to interpret the figures, such as residency
    /// carried over from an earlier phase.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceMemory {
    /// Total physical device memory, in bytes, where the engine can report
    /// it. Vulkan reports a per-process budget instead; see `budget_bytes`.
    #[serde(default)]
    pub total_bytes: Option<u64>,
    /// Device-local memory this process may use, in bytes. Not the same
    /// quantity as `total_bytes` and not interchangeable with it.
    #[serde(default)]
    pub budget_bytes: Option<u64>,
    /// Device memory attributed to this process, in bytes.
    #[serde(default)]
    pub process_bytes: Option<u64>,
    /// How `process_bytes` was obtained, e.g. `vulkan-memory-budget`,
    /// `metal-current-allocated`, `nvml-per-process`. Absent when the
    /// platform could not report a per-process figure — which is recorded
    /// as missing rather than as zero.
    #[serde(default)]
    pub process_source: Option<String>,
    /// When the sample was taken, e.g. `after-training`.
    #[serde(default)]
    pub sampled_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhaseMemory {
    /// Bytes this engine accounts for in this phase.
    pub allocated_bytes: u64,
    /// What `allocated_bytes` counts. Required, so that no cell can be
    /// published without saying what it measured.
    pub basis: String,
    /// Engine-specific detail (plan buffer counts, reserved bytes, ...).
    #[serde(flatten)]
    pub detail: serde_json::Map<String, serde_json::Value>,
}

/// Outcome for a framework: either a result or a failure reason.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status")]
#[allow(clippy::large_enum_variant)]
pub enum FrameworkOutcome {
    #[serde(rename = "ok")]
    Ok(BenchResult),
    /// Earlier phases passed; a later qualification failed.
    #[serde(rename = "partial")]
    Partial(BenchResult),
    #[serde(rename = "error")]
    Error {
        framework: String,
        model: String,
        error: String,
    },
    #[serde(rename = "skipped")]
    Skipped {
        framework: String,
        model: String,
        reason: String,
    },
}

#[derive(Parser)]
#[command(name = "inferena", about = "Inference Arena")]
struct Cli {
    /// Which frameworks to benchmark (omit for all).
    #[arg(short, long, value_delimiter = ',')]
    frameworks: Option<Vec<String>>,

    /// Model to benchmark.
    #[arg(short, long, default_value = "SmolLM2-135M")]
    model: String,

    /// Path to the project root (auto-detected if omitted).
    #[arg(long)]
    root: Option<PathBuf>,

    /// Output results as JSON array instead of a human-readable table.
    #[arg(long)]
    json: bool,

    /// Directory for per-framework JSON artifacts.
    #[arg(long)]
    results_dir: Option<PathBuf>,

    /// Compare two preserved result files without executing either engine.
    #[arg(long, num_args = 2)]
    compare_results: Vec<PathBuf>,

    /// Compare a preserved native result with an untimed F32 oracle sidecar.
    #[arg(long, num_args = 2, conflicts_with = "compare_results")]
    compare_oracle: Vec<PathBuf>,

    /// Dry-run: validate framework+model support without running benchmarks.
    #[arg(long)]
    dry_run: bool,

    /// Disable the default discrete-GPU preference (lets backends pick an
    /// integrated GPU / APU if that's what their default selection returns).
    #[arg(long)]
    allow_integrated_gpu: bool,

    /// Disable reduced-input hardware paths for a controlled f32 comparison.
    /// The practical hardware-accelerated configuration is the default.
    #[arg(long)]
    strict: bool,

    /// Run only forward workloads (currently the paired SmolLM2 family).
    #[arg(long)]
    inference_only: bool,

    /// Untimed executions before each measurement series.
    #[arg(long, default_value_t = 5)]
    warmup_runs: usize,

    /// Timed executions retained for each measurement series.
    #[arg(long, default_value_t = 20)]
    measurement_runs: usize,

    /// Collect each supported runner's diagnostic profile after each
    /// normal benchmark series.
    #[arg(long)]
    profile: bool,

    /// Retained hardware-timestamp samples per structured profile.
    #[arg(long, default_value_t = 3)]
    profile_samples: usize,
}

fn all_frameworks() -> Vec<&'static str> {
    let mut v = vec![
        "pytorch",
        "candle",
        "burn",
        "inferi",
        "luminal",
        "meganeura",
        "npu",
        "ggml",
        "onnxruntime",
        "max",
        "jax",
    ];
    if cfg!(target_os = "macos") {
        v.insert(1, "mlx"); // after pytorch
    }
    v
}

/// Framework metadata: (display_name, repo_url).
fn framework_meta(name: &str) -> (&'static str, &'static str) {
    match name {
        "pytorch" => ("PyTorch", "https://github.com/pytorch/pytorch"),
        "mlx" => ("MLX", "https://github.com/ml-explore/mlx"),
        "candle" => ("Candle", "https://github.com/huggingface/candle"),
        "burn" => ("Burn", "https://github.com/tracel-ai/burn"),
        "luminal" => ("Luminal", "https://github.com/luminal-ai/luminal"),
        "meganeura" => ("Meganeura", "https://github.com/kvark/meganeura"),
        "inferi" => ("Inferi", "https://github.com/dimforge/inferi"),
        "npu" => ("npu", "https://github.com/kvark/npu"),
        "ggml" => ("GGML", "https://github.com/ggerganov/ggml"),
        "onnxruntime" => ("ONNX Runtime", "https://github.com/microsoft/onnxruntime"),
        "max" => ("MAX", "https://github.com/modular/modular"),
        "jax" => ("JAX", "https://github.com/jax-ml/jax"),
        _ => ("unknown", ""),
    }
}

/// Format framework name as a markdown link with backend.
/// Revision comes from the runner's JSON output ("framework_rev" field),
/// which each run.sh extracts from Cargo.lock. Python frameworks instead
/// report their installed package version as a "<name>_version" field
/// (e.g. "onnxruntime_version", "jax_version", "mlx_version") — pytorch is
/// the one special case that links straight to its GitHub release tag.
fn framework_md_link(name: &str, extra: &serde_json::Map<String, serde_json::Value>) -> String {
    let (display, url) = framework_meta(name);
    if url.is_empty() {
        return display.to_string();
    }

    let rev = extra
        .get("framework_rev")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let version_field = format!("{name}_version");
    let version = extra
        .get(&version_field)
        .and_then(|v| v.as_str())
        .unwrap_or("");

    let link = if name == "pytorch" {
        let ver = extra
            .get("torch_version")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if !ver.is_empty() {
            let base_ver = ver.split('+').next().unwrap_or(ver);
            format!("[{display} {ver}]({url}/releases/tag/v{base_ver})")
        } else {
            format!("[{display}]({url})")
        }
    } else if !version.is_empty() {
        format!("[{display} {version}]({url})")
    } else if rev.is_empty() {
        format!("[{display}]({url})")
    } else {
        format!("[{display}]({url}/tree/{rev})")
    };

    // Append backend in parens if available.
    let backend = extra.get("backend").and_then(|v| v.as_str()).unwrap_or("");
    if !backend.is_empty() {
        format!("{link} ({backend})")
    } else {
        // For Rust frameworks, infer backend from framework name.
        let inferred = match name {
            "candle" => "CPU",
            "burn" => "wgpu",
            "luminal" => "CPU",
            "meganeura" => {
                if cfg!(target_os = "macos") {
                    "Metal"
                } else {
                    "Vulkan"
                }
            }
            "inferi" => {
                if cfg!(target_os = "macos") {
                    "Metal"
                } else {
                    "Vulkan"
                }
            }
            "mlx" => "MLX",
            "npu" => "NPU",
            "ggml" => "CPU",
            "onnxruntime" => "CPU",
            "max" => "CPU",
            "jax" => "CPU",
            _ => "",
        };
        if inferred.is_empty() {
            link
        } else {
            format!("{link} ({inferred})")
        }
    }
}

fn project_root(cli_root: Option<&Path>) -> PathBuf {
    if let Some(r) = cli_root {
        // Don't canonicalize — on Windows, std::fs::canonicalize returns paths
        // with the `\\?\` extended-length prefix, which git-bash's bash cannot
        // open. Callers already pass an absolute path.
        return r.to_path_buf();
    }
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("."));
    let mut dir = exe.parent().unwrap_or(Path::new(".")).to_path_buf();
    for _ in 0..5 {
        if dir.join("Cargo.toml").exists() && dir.join("frameworks").exists() {
            return dir;
        }
        if !dir.pop() {
            break;
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

/// On Linux/Mesa, parse `vulkaninfo --summary` for the first DISCRETE_GPU and
/// return its `vendorID:deviceID` pair (lowercase hex, no `0x`), shaped for
/// `MESA_VK_DEVICE_SELECT`. Returns None if vulkaninfo is missing or no
/// discrete device is visible — callers should then leave the env alone.
fn discover_discrete_gpu_pci_id() -> Option<String> {
    let output = Command::new("vulkaninfo").arg("--summary").output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);

    let extract_hex = |line: &str| -> Option<String> {
        line.split('=')
            .nth(1)?
            .trim()
            .strip_prefix("0x")
            .map(|s| s.to_lowercase())
    };

    let mut vendor: Option<String> = None;
    let mut device: Option<String> = None;
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with("GPU") && t.ends_with(':') {
            vendor = None;
            device = None;
        } else if t.starts_with("vendorID") {
            vendor = extract_hex(t);
        } else if t.starts_with("deviceID") {
            device = extract_hex(t);
        } else if t.starts_with("deviceType")
            && t.contains("DISCRETE_GPU")
            && let (Some(v), Some(d)) = (vendor.as_ref(), device.as_ref())
        {
            return Some(format!("{v}:{d}"));
        }
    }
    None
}

/// Validate the arithmetic contract reported by an instrumented runner.
///
/// A comparison-class label alone is insufficient evidence: a CUDA
/// environment variable or backend flag can silently re-enable TF32. Keep
/// this independent of numerical agreement so a close answer obtained under
/// the wrong arithmetic policy is still rejected.
fn precision_contract_error(result: &BenchResult, requested: &str) -> Option<String> {
    let Some(precision) = result
        .extra
        .get("precision")
        .and_then(serde_json::Value::as_object)
    else {
        return Some("missing precision object".to_string());
    };
    let text = |key: &str| precision.get(key).and_then(serde_json::Value::as_str);
    let flag = |key: &str| precision.get(key).and_then(serde_json::Value::as_bool);

    let accelerated = requested == "accelerated";
    for key in ["tensor_storage", "accumulation", "output"] {
        let permitted = match key {
            "tensor_storage" => [
                "f32",
                "f16",
                "bf16",
                "mixed",
                "f32 parameters; autocast activations",
            ]
            .as_slice(),
            "accumulation" => ["f32", "backend autocast policy"].as_slice(),
            _ => ["f32", "f16", "bf16", "operator-dependent"].as_slice(),
        };
        if !text(key).is_some_and(|value| {
            if accelerated {
                permitted.contains(&value)
            } else {
                value == "f32"
            }
        }) {
            return Some(format!(
                "precision.{key}={:?}; unsupported arithmetic for {requested}",
                text(key)
            ));
        }
    }

    let mixed_storage = text("tensor_storage") == Some("mixed");
    if (mixed_storage || precision.contains_key("storage_dtypes"))
        && !precision
            .get("storage_dtypes")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|types| {
                types.len() >= if mixed_storage { 2 } else { 1 }
                    && types.iter().all(|dtype| {
                        dtype.as_str().is_some_and(|name| {
                            ["f32", "f16", "bf16"].contains(&name)
                                && (accelerated || name == "f32")
                                && match text("tensor_storage") {
                                    Some(label @ ("f32" | "f16" | "bf16")) => name == label,
                                    _ => true,
                                }
                        })
                    })
            })
    {
        return Some("storage_dtypes must match the storage label and requested precision".into());
    }

    if flag("reduced_precision_allowed") != Some(accelerated) {
        return Some(format!(
            "precision.reduced_precision_allowed={:?}; expected {accelerated}",
            flag("reduced_precision_allowed")
        ));
    }

    let backend = result
        .extra
        .get("backend")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default();
    match (result.framework.as_str(), requested) {
        ("pytorch", "strict-f32") if backend.starts_with("CUDA") => {
            for key in ["cuda_matmul_allow_tf32", "cudnn_allow_tf32"] {
                if flag(key) != Some(false) {
                    return Some(format!(
                        "precision.{key}={:?}; strict CUDA requires false",
                        flag(key)
                    ));
                }
            }
            if text("nvidia_tf32_override") != Some("0") {
                return Some(format!(
                    "precision.nvidia_tf32_override={:?}; strict CUDA requires 0",
                    text("nvidia_tf32_override")
                ));
            }
        }
        ("pytorch", "accelerated") if backend.starts_with("CUDA") && text("autocast").is_none() => {
            for key in ["cuda_matmul_allow_tf32", "cudnn_allow_tf32"] {
                if flag(key) != Some(true) {
                    return Some(format!(
                        "precision.{key}={:?}; accelerated CUDA requires true",
                        flag(key)
                    ));
                }
            }
            if text("nvidia_tf32_override") == Some("0") {
                return Some(
                    "precision.nvidia_tf32_override=0 disables the requested accelerated path"
                        .to_string(),
                );
            }
        }
        ("meganeura", "strict-f32") if flag("f16_cooperative_matrix_permitted") != Some(false) => {
            return Some(format!(
                "precision.f16_cooperative_matrix_permitted={:?}; strict mode requires false",
                flag("f16_cooperative_matrix_permitted")
            ));
        }
        ("meganeura", "strict-f32")
            if flag("bf16_permitted") == Some(true)
                || flag("bf16_graph_conversion") == Some(true) =>
        {
            return Some(format!(
                "precision.bf16_permitted={:?}; strict mode forbids BF16",
                flag("bf16_permitted")
            ));
        }
        _ => {}
    }

    if !accelerated
        && result.framework == "meganeura"
        && flag("persistent_f16_tensors") != Some(false)
    {
        return Some(format!(
            "precision.persistent_f16_tensors={:?}; strict mode requires false",
            flag("persistent_f16_tensors")
        ));
    }

    if result.framework == "pytorch" && (accelerated || text("autocast").is_some()) {
        let dtype = text("autocast");
        if dtype.is_some()
            && (!accelerated
                || !matches!(dtype, Some("bf16" | "fp16"))
                || text("loss") != Some("f32"))
        {
            return Some("autocast requires the accelerated profile and f32 losses".into());
        }
        if dtype.is_some()
            && backend.starts_with("CUDA")
            && (flag("cuda_matmul_allow_tf32") != Some(false)
                || flag("cudnn_allow_tf32") != Some(false))
        {
            return Some("AMP's remaining f32 operations require TF32 disabled".into());
        }
        let execution = result
            .extra
            .get("execution")
            .unwrap_or(&serde_json::Value::Null);
        let gate = &execution["precision_qualification"];
        let training = result
            .extra
            .get("protocol")
            .and_then(|p| p["training_requested"].as_bool())
            == Some(true);
        if !matches!(gate["status"].as_str(), Some("pass" | "partial"))
            || gate["reference"].as_str() != Some("eager strict f32")
            || (dtype.is_some()
                && execution["gradient_scaler"]["enabled"].as_bool() != Some(dtype == Some("fp16")))
            || (training && !matches!(gate["training"]["status"].as_str(), Some("pass" | "failed")))
            || (result.timings.training_ms.is_some()
                && gate["training"]["status"].as_str() != Some("pass"))
        {
            return Some(
                "accelerated reference lacks its output/training qualification or scaling receipt"
                    .into(),
            );
        }
    }
    if accelerated && matches!(result.framework.as_str(), "pytorch" | "meganeura") {
        let training = result
            .extra
            .get("protocol")
            .and_then(|p| p["training_requested"].as_bool())
            == Some(true);
        let Some(outputs) = oracle_outputs(result) else {
            return Some("accelerated reference lacks a strict-f32 correctness reference".into());
        };
        let oracle = &result.extra["correctness_reference"];
        if oracle["precision"].as_str() != Some("strict-f32")
            || oracle["prepared_before_candidate_compilation"].as_bool() != Some(true)
            || oracle["training_requested"].as_bool() != Some(training)
            || outputs.output_shape != result.outputs.output_shape
            || outputs.logits_sample.len() != 256
            || !outputs.loss.is_finite()
            || outputs.logits_sample.iter().any(|x| !x.is_finite())
            || (training
                && (outputs.grad_norm.is_none_or(|x| !x.is_finite())
                    || outputs.gradient_norms.is_empty()
                    || outputs.gradient_norms.values().any(|x| !x.is_finite())))
        {
            return Some("invalid strict-f32 correctness reference".into());
        }
    }

    None
}

#[allow(clippy::too_many_arguments)]
fn run_framework(
    root: &Path,
    framework: &str,
    model: &str,
    dry_run: bool,
    prefer_discrete_gpu: bool,
    discrete_gpu_pci_id: Option<&str>,
    strict: bool,
    inference_only: bool,
    warmup_runs: usize,
    measurement_runs: usize,
    profile_dir: Option<&Path>,
    profile_samples: usize,
) -> FrameworkOutcome {
    let precision = if strict { "strict-f32" } else { "accelerated" };
    let fw_dir = root.join("frameworks").join(framework);
    let run_script = fw_dir.join("run.sh");

    if !run_script.exists() {
        return FrameworkOutcome::Skipped {
            framework: framework.to_string(),
            model: model.to_string(),
            reason: format!("run.sh not found at {}", run_script.display()),
        };
    }

    if dry_run {
        eprintln!("[{framework}] dry-run for {model} ...");
    } else {
        eprintln!("[{framework}] running benchmark for {model} ...");
    }

    // Always use bash (Git Bash on Windows).
    // Inherits environment so WGPU_BACKEND, HSA_OVERRIDE_GFX_VERSION, etc. propagate.
    let mut cmd = Command::new(std::env::var_os("INFERENA_BASH").unwrap_or_else(|| "bash".into()));
    let script = if cfg!(windows) {
        run_script.to_string_lossy().replace('\\', "/")
    } else {
        run_script.to_string_lossy().into_owned()
    };
    cmd.arg(script).arg(model).current_dir(&fw_dir);
    cmd.env("INFERENA_STRICT", if strict { "1" } else { "0" })
        .env(
            "INFERENA_AUTOCAST",
            if strict {
                "off".into()
            } else {
                std::env::var("INFERENA_AUTOCAST").unwrap_or_else(|_| "auto".into())
            },
        )
        .env(
            "INFERENA_INFERENCE_ONLY",
            if inference_only { "1" } else { "0" },
        )
        .env("INFERENA_WARMUP_RUNS", warmup_runs.to_string())
        .env("INFERENA_MEASUREMENT_RUNS", measurement_runs.to_string());
    if let Some(profile_dir) = profile_dir {
        cmd.env("INFERENA_PROFILE_DIR", profile_dir)
            .env("INFERENA_PROFILE_SAMPLES", profile_samples.to_string());
        if framework == "meganeura" {
            cmd.env("MEGANEURA_GPU_TIMING", "1");
        }
    }
    if dry_run {
        cmd.env("INFERENA_DRY_RUN", "1");
    }
    // Steer adapter selection at the discrete GPU on hybrid systems. wgpu's
    // env-driven power preference is a soft hint; on Linux/Mesa we also set
    // MESA_VK_DEVICE_SELECT, which filters adapters at the Vulkan loader so
    // even frameworks that don't plumb env into request_adapter get the
    // discrete device. Caller overrides win.
    if prefer_discrete_gpu {
        if std::env::var_os("WGPU_POWER_PREFERENCE").is_none() {
            cmd.env("WGPU_POWER_PREFERENCE", "high");
        }
        if let Some(pci) = discrete_gpu_pci_id
            && std::env::var_os("MESA_VK_DEVICE_SELECT").is_none()
        {
            cmd.env("MESA_VK_DEVICE_SELECT", pci);
        }
    }
    let output = cmd.output();

    let output = match output {
        Ok(o) => o,
        Err(e) => {
            return FrameworkOutcome::Error {
                framework: framework.to_string(),
                model: model.to_string(),
                error: format!("failed to execute run.sh: {e}"),
            };
        }
    };

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let combined = format!("{stderr}\n{stdout}");
        // Audited runners fail explicitly: a capture error can itself contain
        // "unsupported". Keep the full traceback, including its final cause.
        let lower = combined.to_lowercase();
        if !matches!(framework, "pytorch" | "meganeura")
            && (lower.contains("unknown model") || lower.contains("unsupported"))
        {
            return FrameworkOutcome::Skipped {
                framework: framework.to_string(),
                model: model.to_string(),
                reason: format!("model not supported by {framework}"),
            };
        }

        return FrameworkOutcome::Error {
            framework: framework.to_string(),
            model: model.to_string(),
            error: format!("{}: {}", output.status, combined.trim()),
        };
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let json_str = match stdout
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with('{'))
    {
        Some(s) => s,
        None => {
            // In dry-run, no JSON output is fine — the framework validated OK.
            if dry_run {
                return FrameworkOutcome::Skipped {
                    framework: framework.to_string(),
                    model: model.to_string(),
                    reason: "dry-run OK (no benchmark data)".to_string(),
                };
            }
            return FrameworkOutcome::Error {
                framework: framework.to_string(),
                model: model.to_string(),
                error: "no JSON found in stdout".to_string(),
            };
        }
    };

    match serde_json::from_str::<BenchResult>(json_str) {
        Ok(mut r) => {
            let partial =
                r.extra.remove("status").as_ref().and_then(|v| v.as_str()) == Some("partial");
            if matches!(framework, "pytorch" | "meganeura") {
                let expected_protocol = if framework == "pytorch" {
                    include_str!("../../frameworks/pytorch/PROTOCOL").trim()
                } else {
                    PAPER_PROTOCOL
                };
                let reported_protocol = r
                    .extra
                    .get("protocol")
                    .and_then(|value| value.get("name"))
                    .and_then(|value| value.as_str());
                let expected_class = if precision == "strict-f32" {
                    "strict-f32"
                } else {
                    "accelerated"
                };
                let reported_class = r
                    .extra
                    .get("precision")
                    .and_then(|value| value.get("comparison_class"))
                    .and_then(|value| value.as_str());
                if reported_protocol != Some(expected_protocol)
                    || reported_class != Some(expected_class)
                {
                    return FrameworkOutcome::Error {
                        framework: framework.to_string(),
                        model: model.to_string(),
                        error: format!(
                            "runner reported protocol={reported_protocol:?}, \
                             precision class={reported_class:?}; expected \
                             {expected_protocol}/{expected_class}"
                        ),
                    };
                }
                if let Some(error) = precision_contract_error(&r, precision) {
                    return FrameworkOutcome::Error {
                        framework: framework.to_string(),
                        model: model.to_string(),
                        error: format!("precision contract failed: {error}"),
                    };
                }
                if r.framework != framework
                    || r.model != model
                    || r.outputs.output_shape.is_empty()
                    || r.outputs.logits_sample.len() != 256
                    || !r.timings.compile_s.is_finite()
                    || r.timings.compile_s < 0.0
                    || !r.timings.inference_ms.is_finite()
                    || r.timings.inference_ms < 0.0
                    || [r.timings.latency_ms, r.timings.training_ms]
                        .into_iter()
                        .flatten()
                        .any(|ms| !ms.is_finite() || ms < 0.0)
                    || !r.outputs.loss.is_finite()
                    || r.outputs
                        .logits_sample
                        .iter()
                        .any(|value| !value.is_finite())
                    || r.extra["protocol"]["training_requested"].as_bool() != Some(!inference_only)
                    || (!partial && r.timings.training_ms.is_some() == inference_only)
                    || (r.timings.training_ms.is_some()
                        && (r
                            .outputs
                            .grad_norm
                            .is_none_or(|norm| !norm.is_finite() || norm < 0.0)
                            || r.outputs.gradient_norms.is_empty()
                            || r.outputs
                                .gradient_norms
                                .values()
                                .any(|norm| !norm.is_finite() || *norm < 0.0)))
                    || (inference_only
                        && (r.outputs.grad_norm.is_some() || !r.outputs.gradient_norms.is_empty()))
                {
                    return FrameworkOutcome::Error {
                        framework: framework.to_string(),
                        model: model.to_string(),
                        error: format!(
                            "instrumented result is incomplete: output_shape={:?}, \
                             output_samples={}, grad_norm={}, parameter_gradients={}",
                            r.outputs.output_shape,
                            r.outputs.logits_sample.len(),
                            r.outputs.grad_norm.is_some(),
                            r.outputs.gradient_norms.len()
                        ),
                    };
                }
            }
            if partial {
                FrameworkOutcome::Partial(r)
            } else {
                FrameworkOutcome::Ok(r)
            }
        }
        Err(e) => FrameworkOutcome::Error {
            framework: framework.to_string(),
            model: model.to_string(),
            error: format!("JSON parse error: {e}"),
        },
    }
}

/// Save each framework's result as a separate JSON file in results/.
fn save_results(results_dir: &Path, model: &str, outcomes: &[FrameworkOutcome]) -> io::Result<()> {
    std::fs::create_dir_all(results_dir)?;

    for outcome in outcomes {
        let (fw, content) = match outcome {
            FrameworkOutcome::Ok(r) | FrameworkOutcome::Partial(r) => {
                (&r.framework, serde_json::to_string_pretty(outcome).unwrap())
            }
            FrameworkOutcome::Error { framework, .. } => {
                (framework, serde_json::to_string_pretty(outcome).unwrap())
            }
            FrameworkOutcome::Skipped { framework, .. } => {
                (framework, serde_json::to_string_pretty(outcome).unwrap())
            }
        };
        let path = results_dir.join(format!("{model}_{fw}.json"));
        atomic_write(&path, &content)?;
    }

    // Also save a combined summary.
    let summary_path = results_dir.join(format!("{model}_summary.json"));
    let summary = serde_json::to_string_pretty(outcomes).unwrap();
    atomic_write(&summary_path, &summary)
}

fn atomic_write(path: &Path, content: &str) -> io::Result<()> {
    let mut temporary = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
    temporary.write_all(content.as_bytes())?;
    temporary.as_file().sync_all()?;
    temporary.persist(path).map_err(|error| error.error)?;
    #[cfg(unix)]
    std::fs::File::open(path.parent().unwrap())?.sync_all()?;
    Ok(())
}

/// Compute error metrics between two logit sample vectors.
fn compute_errors(a: &[f64], b: &[f64]) -> (f64, f64, f64, f64) {
    let n = a.len().min(b.len());
    if n == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut max_err = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut sum_ref_sq = 0.0f64;
    for i in 0..n {
        let diff = (a[i] - b[i]).abs();
        max_err = max_err.max(diff);
        sum_abs += diff;
        sum_sq += diff * diff;
        sum_ref_sq += a[i] * a[i];
    }
    let mae = sum_abs / n as f64;
    let rmse = (sum_sq / n as f64).sqrt();
    let rel = if sum_ref_sq > 0.0 {
        (sum_sq / sum_ref_sq).sqrt()
    } else if sum_sq > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    (max_err, mae, rmse, rel)
}

fn relative_scalar_error(reference: f64, other: f64) -> f64 {
    (reference - other).abs() / reference.abs().max(other.abs()).max(1e-12)
}

fn compare_gradient_norms(
    reference: &std::collections::BTreeMap<String, f64>,
    other: &std::collections::BTreeMap<String, f64>,
) -> f64 {
    if reference.is_empty() && other.is_empty() {
        return f64::NAN;
    }
    if reference.keys().ne(other.keys()) {
        return f64::INFINITY;
    }
    let mut difference_sq = 0.0;
    let mut reference_sq = 0.0;
    for (name, reference_norm) in reference {
        let difference = reference_norm - other[name];
        difference_sq += difference * difference;
        reference_sq += reference_norm * reference_norm;
    }
    if reference_sq > 0.0 {
        (difference_sq / reference_sq).sqrt()
    } else if difference_sq > 0.0 {
        f64::INFINITY
    } else {
        0.0
    }
}

struct ComparisonMetrics {
    hash_match: bool,
    output_shape_match: bool,
    output_sample_count_match: bool,
    loss_diff: f64,
    loss_relative_error: f64,
    max_error: f64,
    mae: f64,
    rmse: f64,
    output_relative_l2_error: f64,
    total_gradient_relative_error: f64,
    parameter_gradient_relative_l2_error: f64,
    gradients_available: bool,
    forward_valid: bool,
    training_valid: bool,
    status: &'static str,
}

fn oracle_outputs(reference: &BenchResult) -> Option<Outputs> {
    // Every accelerated arithmetic policy uses a separate f32 oracle so
    // reduced precision cannot become another engine's gradient ground truth.
    let oracle = reference.extra.get("correctness_reference")?;
    if reference.extra.get("precision")?["comparison_class"].as_str() != Some("accelerated")
        || oracle["precision"].as_str() != Some("strict-f32")
    {
        return None;
    }
    serde_json::from_value(oracle["outputs"].clone()).ok()
}

/// Inference-only engines (no autograd) declare this so a missing training
/// time is reported as unsupported rather than as a failed run.
fn training_unsupported(result: &BenchResult) -> bool {
    result
        .extra
        .get("protocol")
        .and_then(|p| p.get("training_supported"))
        == Some(&serde_json::Value::Bool(false))
}

fn compare_result(reference: &BenchResult, other: &BenchResult) -> ComparisonMetrics {
    let oracle = oracle_outputs(reference).map(|outputs| BenchResult {
        outputs,
        ..reference.clone()
    });
    let reference = oracle.as_ref().unwrap_or(reference);
    let other_oracle = oracle_outputs(other).map(|outputs| BenchResult {
        outputs,
        ..other.clone()
    });
    let other = other_oracle.as_ref().unwrap_or(other);
    let hash_match = reference.outputs.logits_hash == other.outputs.logits_hash;
    let output_shape_match = reference.outputs.output_shape == other.outputs.output_shape;
    let output_sample_count_match =
        reference.outputs.logits_sample.len() == other.outputs.logits_sample.len();
    let loss_diff = (reference.outputs.loss - other.outputs.loss).abs();
    let loss_relative_error = relative_scalar_error(reference.outputs.loss, other.outputs.loss);
    let (max_error, mae, rmse, output_relative_l2_error) = if output_sample_count_match {
        compute_errors(
            &reference.outputs.logits_sample,
            &other.outputs.logits_sample,
        )
    } else {
        (f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::INFINITY)
    };
    let total_gradient_relative_error = match (reference.outputs.grad_norm, other.outputs.grad_norm)
    {
        (Some(reference_grad), Some(other_grad)) => {
            (reference_grad - other_grad).abs() / reference_grad.abs().max(1e-12)
        }
        _ => f64::NAN,
    };
    let parameter_gradient_relative_l2_error = compare_gradient_norms(
        &reference.outputs.gradient_norms,
        &other.outputs.gradient_norms,
    );
    let gradients_available = total_gradient_relative_error.is_finite()
        && parameter_gradient_relative_l2_error.is_finite();
    let gradients_pass = gradients_available
        && total_gradient_relative_error < 0.05
        && parameter_gradient_relative_l2_error < 0.05;
    let gradients_close = gradients_available
        && total_gradient_relative_error < 0.10
        && parameter_gradient_relative_l2_error < 0.10;
    let forward_valid = output_shape_match
        && output_sample_count_match
        && loss_relative_error < 0.01
        && output_relative_l2_error < 0.01;
    let forward_close = output_shape_match
        && output_sample_count_match
        && loss_relative_error < 0.05
        && output_relative_l2_error < 0.10;
    let training_valid = forward_valid && gradients_pass;
    let status = if hash_match && output_shape_match && loss_relative_error < 0.01 && gradients_pass
    {
        "EXACT MATCH"
    } else if training_valid {
        "PASS (<1% forward, <5% gradient)"
    } else if forward_valid
        && reference
            .extra
            .get("protocol")
            .and_then(|p| p.get("training_requested"))
            == Some(&serde_json::Value::Bool(false))
        && other
            .extra
            .get("protocol")
            .and_then(|p| p.get("training_requested"))
            == Some(&serde_json::Value::Bool(false))
    {
        "INFERENCE PASS; TRAINING NOT REQUESTED"
    } else if forward_valid && training_unsupported(other) {
        "INFERENCE PASS; NO TRAINING SUPPORT"
    } else if forward_valid {
        "INFERENCE PASS; TRAINING FAIL"
    } else if forward_close && gradients_close {
        "CLOSE"
    } else {
        "DIFFERENT MODEL"
    };

    ComparisonMetrics {
        hash_match,
        output_shape_match,
        output_sample_count_match,
        loss_diff,
        loss_relative_error,
        max_error,
        mae,
        rmse,
        output_relative_l2_error,
        total_gradient_relative_error,
        parameter_gradient_relative_l2_error,
        gradients_available,
        forward_valid,
        training_valid,
        status,
    }
}

fn compare_oracle(
    native: &BenchResult,
    oracle: &serde_json::Value,
) -> Result<serde_json::Value, String> {
    let snapshot = &oracle["correctness_reference"];
    if native.framework != "meganeura"
        || oracle["framework"] != "pytorch"
        || oracle["model"] != native.model
        || snapshot["precision"] != "strict-f32"
        || snapshot["prepared_before_candidate_compilation"] != true
        || snapshot["training_requested"] != native.extra["protocol"]["training_requested"]
    {
        return Err("oracle identity or arithmetic contract differs from native result".into());
    }
    // Reuse exactly the paired F32 comparison. The temporary reference is never
    // serialized: an oracle has no timing samples or benchmark eligibility.
    let mut reference = native.clone();
    reference.outputs = serde_json::from_value(snapshot["outputs"].clone())
        .map_err(|error| format!("invalid oracle outputs: {error}"))?;
    reference.extra.remove("correctness_reference");
    let comparison = compare_result(&reference, native);
    Ok(serde_json::json!({
        "comparison_performed": true,
        "reference_framework": "pytorch",
        "reference_precision": "untimed strict-f32 oracle",
        "forward_valid": comparison.forward_valid,
        "training_valid": comparison.training_valid,
        "gradients_available": comparison.gradients_available,
        "parameter_gradient_relative_l2_error": finite_json(comparison.parameter_gradient_relative_l2_error),
        "total_gradient_relative_error": finite_json(comparison.total_gradient_relative_error),
        "status": comparison.status,
    }))
}

fn compare_outputs(results: &[&BenchResult]) {
    if results.len() < 2 {
        return;
    }
    let Some(reference) = results.iter().copied().find(|r| r.framework == "pytorch") else {
        eprintln!("\n=== Output comparison skipped (no PyTorch reference) ===");
        return;
    };
    eprintln!();
    eprintln!(
        "=== Output comparison (reference: {}) ===",
        reference.framework
    );
    eprintln!(
        "  {:<12} {:>12} {:>12} {:>12} {:>12} {:>12} {:>12} {:>12}  {}",
        "Framework",
        "Loss Diff",
        "Max Error",
        "MAE",
        "RMSE",
        "Rel Error",
        "Grad Rel",
        "Param Grad",
        "Status"
    );
    eprintln!("  {}", "-".repeat(118));
    for other in results
        .iter()
        .copied()
        .filter(|r| r.framework != reference.framework)
    {
        let comparison = compare_result(reference, other);
        eprintln!(
            "  {:<12} {:>12.6e} {:>12.6e} {:>12.6e} {:>12.6e} {:>12.6e} {:>12.6e} {:>12.6e}  {}",
            other.framework,
            comparison.loss_diff,
            comparison.max_error,
            comparison.mae,
            comparison.rmse,
            comparison.output_relative_l2_error,
            comparison.total_gradient_relative_error,
            comparison.parameter_gradient_relative_l2_error,
            comparison.status
        );
    }
}

fn mib(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / (1024.0 * 1024.0))
}

/// Print GPU memory to stderr.
///
/// Deliberately not part of the markdown table: the per-phase figures come
/// from different accounting in each engine, so they are shown with their
/// `basis` label rather than as a comparable column. The JSON artifact
/// carries the full detail.
fn print_memory(results: &[&BenchResult]) {
    if !results.iter().any(|r| r.memory.is_some()) {
        return;
    }
    eprintln!();
    eprintln!("=== GPU memory (MiB) ===");
    eprintln!(
        "  {:<12} {:>12} {:>12} {:>12} {:>12}  {}",
        "Framework", "Inference", "Latency", "Training", "Process", "Accounting basis"
    );
    eprintln!("  {}", "-".repeat(94));
    for result in results {
        let Some(memory) = &result.memory else {
            continue;
        };
        let phase = |name: &str| {
            memory
                .phases
                .get(name)
                .map(|p| mib(p.allocated_bytes))
                .unwrap_or_else(|| "—".to_string())
        };
        let process = memory
            .device
            .as_ref()
            .and_then(|d| d.process_bytes)
            .map(mib)
            .unwrap_or_else(|| "—".to_string());
        // Every phase of one engine shares the same basis; show it once.
        let basis = memory
            .phases
            .values()
            .next()
            .map(|p| p.basis.as_str())
            .unwrap_or("—");
        eprintln!(
            "  {:<12} {:>12} {:>12} {:>12} {:>12}  {}",
            result.framework,
            phase("inference"),
            phase("latency"),
            phase("training"),
            process,
            basis
        );
    }
    let sources: std::collections::BTreeSet<&str> = results
        .iter()
        .filter_map(|r| r.memory.as_ref())
        .filter_map(|m| m.device.as_ref())
        .filter_map(|d| d.process_source.as_deref())
        .collect();
    if !sources.is_empty() {
        eprintln!(
            "  Process column is per-process driver accounting via {}.",
            sources.into_iter().collect::<Vec<_>>().join(", ")
        );
    }
}

/// Determine which frameworks "match" the reference (first successful result).
/// Returns a set of framework names that passed correctness checks.
/// Uses PyTorch as the reference (ground truth). If PyTorch isn't present,
/// all frameworks are considered matching (caller handles this case).
fn matching_frameworks(
    successes: &[&BenchResult],
    require_gradients: bool,
) -> std::collections::HashSet<String> {
    let mut matching = std::collections::HashSet::new();
    if successes.is_empty() {
        return matching;
    }
    // Find PyTorch as ground truth; fall back to first framework.
    let reference = *successes
        .iter()
        .find(|r| r.framework == "pytorch")
        .unwrap_or(&successes[0]);
    matching.insert(reference.framework.clone());
    for other in successes
        .iter()
        .copied()
        .filter(|r| r.framework != reference.framework)
    {
        let comparison = compare_result(reference, other);
        if comparison.forward_valid && (!require_gradients || comparison.training_valid) {
            matching.insert(other.framework.clone());
        }
    }
    matching
}

fn finite_json(value: f64) -> serde_json::Value {
    if value.is_finite() {
        serde_json::json!(value)
    } else {
        serde_json::Value::Null
    }
}

fn git_revision(path: &Path) -> String {
    let revision = Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .current_dir(path)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .filter(|revision| !revision.is_empty())
        .unwrap_or_else(|| "unknown".to_string());
    let dirty = Command::new("git")
        .args(["status", "--porcelain", "--untracked-files=normal"])
        .current_dir(path)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .is_some_and(|output| !output.stdout.is_empty());
    if dirty {
        format!("{revision}-dirty")
    } else {
        revision
    }
}

fn annotate_validation(outcomes: &mut [FrameworkOutcome], benchmark_revision: &str) {
    let reference = outcomes.iter().find_map(|outcome| match outcome {
        FrameworkOutcome::Ok(result) | FrameworkOutcome::Partial(result)
            if result.framework == "pytorch" =>
        {
            Some(result.clone())
        }
        _ => None,
    });

    for outcome in outcomes {
        let (FrameworkOutcome::Ok(result) | FrameworkOutcome::Partial(result)) = outcome else {
            continue;
        };
        if !benchmark_revision.is_empty() {
            result.extra.insert(
                "benchmark_rev".to_string(),
                serde_json::json!(benchmark_revision),
            );
        }
        let mut validation = match &reference {
            None => serde_json::json!({
                "comparison_performed": false,
                "reference_framework": null,
                "forward_valid": null,
                "training_valid": null,
                "status": "NO REFERENCE",
            }),
            Some(reference) if result.framework == reference.framework => serde_json::json!({
                "comparison_performed": true,
                "reference_framework": reference.framework,
                "forward_valid": true,
                "training_valid": result.timings.training_ms.map(|_| true),
                "status": "REFERENCE",
            }),
            Some(reference) => {
                let comparison = compare_result(reference, result);
                serde_json::json!({
                    "comparison_performed": true,
                    "reference_framework": reference.framework,
                    "forward_valid": comparison.forward_valid,
                    "training_valid": result.timings.training_ms.map(|_| comparison.training_valid),
                    "status": comparison.status,
                    "full_output_hash_match": comparison.hash_match,
                    "output_shape_match": comparison.output_shape_match,
                    "output_sample_count_match": comparison.output_sample_count_match,
                    "gradients_available": comparison.gradients_available,
                    "loss_absolute_error": finite_json(comparison.loss_diff),
                    "loss_relative_error": finite_json(comparison.loss_relative_error),
                    "output_max_absolute_error": finite_json(comparison.max_error),
                    "output_mae": finite_json(comparison.mae),
                    "output_rmse": finite_json(comparison.rmse),
                    "output_relative_l2_error": finite_json(
                        comparison.output_relative_l2_error
                    ),
                    "total_gradient_relative_error": finite_json(
                        comparison.total_gradient_relative_error
                    ),
                    "parameter_gradient_relative_l2_error": finite_json(
                        comparison.parameter_gradient_relative_l2_error
                    ),
                })
            }
        };
        if let Some(reference) = &reference {
            validation["reference_precision"] =
                serde_json::json!(if oracle_outputs(reference).is_some() {
                    "untimed strict-f32 oracle"
                } else {
                    "measured reference"
                });
            validation["candidate_precision"] =
                serde_json::json!(if oracle_outputs(result).is_some() {
                    "untimed strict-f32 oracle"
                } else {
                    "measured candidate"
                });
        }
        result.extra.insert("validation".to_string(), validation);
    }
}

/// Heuristic: does this backend string look like a CPU backend?
/// Matches "CPU", "CPUExecutionProvider", "faster-whisper (CTranslate2, CPU)".
fn is_cpu_backend(backend: &str) -> bool {
    backend.to_uppercase().contains("CPU")
}

/// Whether a result ran on a neural processing unit. Its times are not
/// comparable to a GPU's, and part of the work may run on the host CPU.
fn is_npu_result(r: &BenchResult) -> bool {
    r.device == "npu"
}

/// The platform cell that heads a result's group of rows. An NPU's label names
/// its kind and, when reported, the host CPU that runs what the NPU cannot.
fn platform_label(r: &BenchResult) -> String {
    let mut label = r.gpu_name.clone();
    if is_npu_result(r) {
        label = format!("NPU: {label}");
        if let Some(cpu) = r.extra.get("host_cpu").and_then(|v| v.as_str())
            && !cpu.is_empty()
        {
            label = format!("{label} + {cpu}");
        }
    }
    if cfg!(target_os = "windows") {
        label.push_str(" (Windows)");
    }
    label
}

fn result_backend(r: &BenchResult) -> &str {
    r.extra
        .get("backend")
        .and_then(|v| v.as_str())
        .unwrap_or("")
}

fn print_table(outcomes: &[FrameworkOutcome], successes: &[&BenchResult]) {
    print!("{}", results_table(outcomes, successes));
}

/// The markdown results table: a platform group of rows per kind of device,
/// each with its own best values, so an NPU's times are never set against a
/// GPU's. Rows that failed or were skipped join the first group.
fn results_table(outcomes: &[FrameworkOutcome], successes: &[&BenchResult]) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    // Check if PyTorch (ground truth) ran successfully.
    let has_pytorch = successes.iter().any(|r| r.framework == "pytorch");

    // If PyTorch ran on a non-CPU backend, skip CPU-only rows from other
    // frameworks — a CPU-vs-GPU comparison isn't meaningful. The reverse
    // (PyTorch on CPU, others on GPU) is fine and stays as-is.
    let pytorch_on_gpu = successes
        .iter()
        .find(|r| r.framework == "pytorch")
        .is_some_and(|r| !is_cpu_backend(result_backend(r)));
    if !has_pytorch && !successes.is_empty() {
        eprintln!();
        eprintln!("⚠ WARNING: PyTorch (ground truth) did not run successfully.");
        eprintln!("  Results are shown but NOT validated against a reference implementation.");
        eprintln!("  Loss-based correctness checks are disabled.");
        eprintln!();
    }

    // Forward results can remain valid even when a reduced-precision
    // backward pass fails the gradient gate. Track the two scopes
    // independently so a training failure does not erase valid inference.
    let matching_forward = if has_pytorch {
        matching_frameworks(successes, false)
    } else {
        successes.iter().map(|r| r.framework.clone()).collect()
    };
    let matching_training = if has_pytorch {
        matching_frameworks(successes, true)
    } else {
        successes.iter().map(|r| r.framework.clone()).collect()
    };

    let causal_lm = successes
        .iter()
        .any(|result| result.model.starts_with("SmolLM"));
    let (forward_heading, latency_heading) = if causal_lm {
        ("Prefill (ms)", "Stateless 1-token (ms)")
    } else {
        ("Inference (ms)", "Latency (ms)")
    };
    writeln!(
        out,
        "| Platform | Framework | Compile (s) | {forward_heading} | {latency_heading} | Training (ms) | Loss |"
    )
    .unwrap();
    writeln!(
        out,
        "|----------|-----------|:-----------:|:--------------:|:------------:|:-------------:|:----:|"
    )
    .unwrap();

    // Results on an NPU form their own group; everything else, including
    // CPU fallbacks labeled by their backend, shares the run's platform.
    let (npu, primary): (Vec<&FrameworkOutcome>, Vec<&FrameworkOutcome>) =
        outcomes.iter().partition(|outcome| {
            matches!(outcome, FrameworkOutcome::Ok(r) | FrameworkOutcome::Partial(r) if is_npu_result(r))
        });
    for group in [primary, npu] {
        // Find best values only among frameworks validated for each scope.
        let mut best_compile = f64::MAX;
        let mut best_inference = f64::MAX;
        let mut best_latency = f64::MAX;
        let mut best_training = f64::MAX;
        for &o in &group {
            if let FrameworkOutcome::Ok(r) | FrameworkOutcome::Partial(r) = o {
                let forward_valid = matching_forward.contains(&r.framework);
                let training_valid = matching_training.contains(&r.framework);
                if forward_valid && r.timings.compile_s < best_compile {
                    best_compile = r.timings.compile_s;
                }
                if forward_valid && r.timings.inference_ms < best_inference {
                    best_inference = r.timings.inference_ms;
                }
                if forward_valid
                    && let Some(ms) = r.timings.latency_ms
                    && ms > 0.0
                    && ms < best_latency
                {
                    best_latency = ms;
                }
                if training_valid
                    && r.timings
                        .training_ms
                        .is_some_and(|ms| ms > 0.0 && ms < best_training)
                {
                    best_training = r.timings.training_ms.unwrap();
                }
            }
        }

        let mut platform_shown = false;
        for outcome in group {
            // Skip CPU-only rows when PyTorch is on GPU.
            if pytorch_on_gpu
                && let FrameworkOutcome::Ok(r) | FrameworkOutcome::Partial(r) = outcome
                && is_cpu_backend(result_backend(r))
            {
                continue;
            }

            // Show platform (device name) only on the first row.
            let platform = if !platform_shown {
                if let FrameworkOutcome::Ok(r) | FrameworkOutcome::Partial(r) = outcome {
                    platform_shown = true;
                    platform_label(r)
                } else {
                    String::new()
                }
            } else {
                String::new()
            };

            match outcome {
                FrameworkOutcome::Ok(r) | FrameworkOutcome::Partial(r) => {
                    let link = framework_md_link(&r.framework, &r.extra);
                    let forward_valid = matching_forward.contains(&r.framework);
                    let training_valid = matching_training.contains(&r.framework);

                    let fmt_val = |val: f64, best: f64, is_time: bool, valid: bool| -> String {
                        let s = if is_time && val == 0.0 {
                            "—".to_string()
                        } else if is_time && val < 10.0 {
                            // Sub-10ms values need a decimal to distinguish e.g.
                            // 2.5ms inference from 3.4ms training — otherwise both
                            // round to "3" and the visual extension vanishes.
                            format!("{:.1}", val)
                        } else if is_time {
                            format!("{:.0}", val)
                        } else {
                            format!("{:.2}", val)
                        };
                        if !valid {
                            format!("~~{s}~~")
                        } else if val > 0.0 && (val - best).abs() < 0.01 {
                            format!("**{s}**")
                        } else {
                            s
                        }
                    };

                    let compile = fmt_val(r.timings.compile_s, best_compile, false, forward_valid);
                    let inference =
                        fmt_val(r.timings.inference_ms, best_inference, true, forward_valid);
                    let latency = r.timings.latency_ms.map_or_else(
                        || "unavailable".to_string(),
                        |ms| fmt_val(ms, best_latency, true, forward_valid),
                    );
                    let training = r.timings.training_ms.map_or_else(
                        || {
                            if training_unsupported(r) {
                                "—".to_string()
                            } else if r
                                .extra
                                .get("protocol")
                                .and_then(|p| p.get("training_requested"))
                                == Some(&serde_json::Value::Bool(true))
                            {
                                "failed / unavailable".to_string()
                            } else {
                                "not requested".to_string()
                            }
                        },
                        |ms| fmt_val(ms, best_training, true, training_valid),
                    );
                    let loss = if forward_valid {
                        format!("{:.2}", r.outputs.loss)
                    } else {
                        format!("~~{:.2}~~", r.outputs.loss)
                    };

                    writeln!(
                    out,
                    "| {platform} | {link} | {compile} | {inference} | {latency} | {training} | {loss} |"
                )
                .unwrap();
                }
                FrameworkOutcome::Error { framework, .. } => {
                    let (display, url) = framework_meta(framework);
                    let link = if url.is_empty() {
                        display.to_string()
                    } else {
                        format!("[{display}]({url})")
                    };
                    writeln!(out, "| {platform} | {link} | ✗ | ✗ | ✗ | ✗ | |").unwrap();
                }
                FrameworkOutcome::Skipped { framework, .. } => {
                    let (display, url) = framework_meta(framework);
                    let link = if url.is_empty() {
                        display.to_string()
                    } else {
                        format!("[{display}]({url})")
                    };
                    writeln!(out, "| {platform} | {link} | — | — | — | — | |").unwrap();
                }
            }
        }
    }
    out
}

fn main() {
    let cli = Cli::parse();
    if !cli.compare_oracle.is_empty() {
        let native = serde_json::from_slice(
            &std::fs::read(&cli.compare_oracle[0]).expect("read native result"),
        )
        .expect("parse native result");
        let oracle =
            serde_json::from_slice(&std::fs::read(&cli.compare_oracle[1]).expect("read oracle"))
                .expect("parse oracle");
        let validation =
            compare_oracle(&native, &oracle).expect("compare native with independent oracle");
        println!("{}", serde_json::to_string_pretty(&validation).unwrap());
        return;
    }
    if !cli.compare_results.is_empty() {
        let mut outcomes: Vec<FrameworkOutcome> = cli
            .compare_results
            .iter()
            .map(|path| {
                serde_json::from_slice(&std::fs::read(path).expect("read preserved result"))
                    .expect("parse preserved result")
            })
            .collect();
        // Preserve source identities; only replace the derived comparison.
        annotate_validation(&mut outcomes, "");
        println!("{}", serde_json::to_string_pretty(&outcomes).unwrap());
        return;
    }
    if cli.measurement_runs == 0 {
        eprintln!("--measurement-runs must be at least 1");
        std::process::exit(2);
    }
    if cli.profile && cli.profile_samples == 0 {
        eprintln!("--profile-samples must be at least 1");
        std::process::exit(2);
    }
    let root = project_root(cli.root.as_deref());
    let results_dir = cli
        .results_dir
        .clone()
        .unwrap_or_else(|| root.join("results"));
    let profile_dir = cli.profile.then(|| {
        let directory = results_dir.join("profiles");
        if directory.is_absolute() {
            directory
        } else {
            std::env::current_dir()
                .expect("resolve current directory for profile output")
                .join(directory)
        }
    });

    let frameworks: Vec<&str> = match &cli.frameworks {
        Some(list) => list.iter().map(String::as_str).collect(),
        None => all_frameworks(),
    };
    if cli.inference_only
        && (!cli.model.starts_with("SmolLM2-")
            || frameworks
                .iter()
                .any(|fw| !matches!(*fw, "pytorch" | "meganeura" | "max" | "npu")))
    {
        eprintln!(
            "--inference-only requires SmolLM2 and a subset of -f pytorch,meganeura,max,npu \
             (MAX and npu have no autograd, so they only join inference-only comparisons)"
        );
        std::process::exit(2);
    }

    let prefer_discrete_gpu = !cli.allow_integrated_gpu;
    let discrete_gpu_pci_id = if prefer_discrete_gpu && cfg!(target_os = "linux") {
        discover_discrete_gpu_pci_id()
    } else {
        None
    };
    if let Some(pci) = &discrete_gpu_pci_id {
        eprintln!("[inferena] pinning Vulkan to discrete GPU (MESA_VK_DEVICE_SELECT={pci})");
    }
    let mut outcomes = Vec::new();
    for fw in &frameworks {
        outcomes.push(run_framework(
            &root,
            fw,
            &cli.model,
            cli.dry_run,
            prefer_discrete_gpu,
            discrete_gpu_pci_id.as_deref(),
            cli.strict,
            cli.inference_only,
            cli.warmup_runs,
            cli.measurement_runs,
            profile_dir.as_deref(),
            cli.profile_samples,
        ));
        if !cli.dry_run {
            // Preserve completed engines before starting another one. A GPU
            // hang must not discard the successful half of a pair. Each new
            // checkpoint recomputes validation with the references available.
            annotate_validation(&mut outcomes, &git_revision(&root));
            if let Err(error) = save_results(&results_dir, &cli.model, &outcomes) {
                eprintln!(
                    "Failed to save results to {}: {error}",
                    results_dir.display()
                );
                std::process::exit(1);
            }
        }
    }

    // Collect successful results for comparison.
    let successes: Vec<&BenchResult> = outcomes
        .iter()
        .filter_map(|o| match o {
            FrameworkOutcome::Ok(r) | FrameworkOutcome::Partial(r) => Some(r),
            _ => None,
        })
        .collect();

    if cli.dry_run {
        // Dry-run: just show support matrix, no table/comparison/save.
        let model = &cli.model;
        eprintln!();
        eprintln!("=== Dry-run: {model} ===");
        for outcome in &outcomes {
            match outcome {
                FrameworkOutcome::Ok(r) | FrameworkOutcome::Partial(r) => {
                    eprintln!("  ✓ {}", r.framework);
                }
                FrameworkOutcome::Error {
                    framework, error, ..
                } => {
                    let short = error
                        .lines()
                        .next()
                        .unwrap_or(error)
                        .chars()
                        .take(70)
                        .collect::<String>();
                    eprintln!("  ✗ {framework}: {short}");
                }
                FrameworkOutcome::Skipped {
                    framework, reason, ..
                } => {
                    eprintln!("  — {framework}: {reason}");
                }
            }
        }
        return;
    }

    if cli.json {
        println!("{}", serde_json::to_string_pretty(&outcomes).unwrap());
    } else {
        print_table(&outcomes, &successes);
        // Dump each framework error to stderr so users can see what failed
        // instead of staring at a wall of ✗.
        let mut printed_header = false;
        for outcome in &outcomes {
            if let FrameworkOutcome::Error {
                framework, error, ..
            } = outcome
            {
                if !printed_header {
                    eprintln!();
                    eprintln!("=== Framework errors ===");
                    printed_header = true;
                }
                eprintln!("[{framework}] {error}");
            }
        }
    }

    eprintln!("Results saved to {}/", results_dir.display());

    if successes.is_empty() {
        eprintln!("No successful benchmark results.");
        std::process::exit(1);
    }

    compare_outputs(&successes);
    print_memory(&successes);
}

#[cfg(test)]
mod tests {
    use super::{
        BenchResult, FrameworkOutcome, MemoryReport, Outputs, Timings, annotate_validation,
        compare_gradient_norms, compare_oracle, compare_result, precision_contract_error,
        relative_scalar_error,
    };
    use std::collections::BTreeMap;

    #[test]
    fn checkpoint_survives_failed_replacement() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("record.json");
        super::atomic_write(&path, r#"{"status":"running"}"#).unwrap();
        super::atomic_write(&path, r#"{"status":"complete"}"#).unwrap();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            r#"{"status":"complete"}"#
        );
        // A failed rename must preserve the destination and clean the staged file.
        let blocked = directory.path().join("directory.json");
        std::fs::create_dir(&blocked).unwrap();
        assert!(super::atomic_write(&blocked, "{}").is_err());
        assert!(blocked.is_dir());
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 2);
    }

    #[test]
    fn incremental_results_gain_validation_when_reference_finishes() {
        let directory = tempfile::tempdir().unwrap();
        let mut native = result(vec![1, 256], true);
        native.framework = "meganeura".into();
        let mut outcomes = vec![FrameworkOutcome::Ok(native.clone())];
        annotate_validation(&mut outcomes, "test-revision");
        super::save_results(directory.path(), "model", &outcomes).unwrap();
        let read = || -> serde_json::Value {
            serde_json::from_slice(
                &std::fs::read(directory.path().join("model_summary.json")).unwrap(),
            )
            .unwrap()
        };
        assert_eq!(read()[0]["validation"]["status"], "NO REFERENCE");
        assert_eq!(read()[0]["benchmark_rev"], "test-revision");
        native.framework = "pytorch".into();
        outcomes.push(FrameworkOutcome::Ok(native));
        annotate_validation(&mut outcomes, "test-revision");
        super::save_results(directory.path(), "model", &outcomes).unwrap();
        assert_eq!(read().as_array().unwrap().len(), 2);
        assert_eq!(read()[0]["validation"]["comparison_performed"], true);
    }

    /// Archived results predate the memory report and must stay readable —
    /// the paper's analysis reads them alongside new runs.
    #[test]
    fn result_without_memory_still_parses() {
        let json = serde_json::json!({
            "framework": "meganeura",
            "model": "ResNet-50",
            "device": "Vulkan",
            "gpu_name": "gpu",
            "timings": {
                "compile_s": 0.671, "inference_ms": 5.271,
                "latency_ms": 3.657, "training_ms": 31.935,
            },
            "outputs": {
                "logits_hash": "sha256:0", "output_shape": [4, 1000],
                "logits_sample": [0.0], "loss": 6.9,
            },
        });
        let parsed: BenchResult = serde_json::from_value(json).unwrap();
        assert!(parsed.memory.is_none());
        // An absent report must not be serialized back as a null field.
        let reserialized = serde_json::to_value(&parsed).unwrap();
        assert!(!reserialized.as_object().unwrap().contains_key("memory"));
        let mut with_execution = reserialized;
        with_execution["execution"] = serde_json::json!({
            "compiled": true,
            "cuda_graphs": {"phases": {"training": {"status": "captured-and-validated"}}}
        });
        let parsed: BenchResult = serde_json::from_value(with_execution.clone()).unwrap();
        assert_eq!(
            serde_json::to_value(parsed).unwrap()["execution"],
            with_execution["execution"]
        );
    }

    #[test]
    fn memory_report_keeps_basis_and_engine_detail() {
        let json = serde_json::json!({
            "device": {
                "total_bytes": 17_170_956_288u64,
                "process_bytes": 1_234_567u64,
                "process_source": "vulkan-memory-budget",
                "sampled_at": "after-training",
            },
            "phases": {
                "training": {
                    "allocated_bytes": 900u64,
                    "basis": "execution-plan physical allocation after lifetime aliasing",
                    "plan_logical_bytes": 1500u64,
                },
            },
        });
        let report: MemoryReport = serde_json::from_value(json).unwrap();
        let training = &report.phases["training"];
        assert_eq!(training.allocated_bytes, 900);
        assert!(training.basis.contains("aliasing"));
        // Engine-specific keys survive the round trip through `detail`.
        assert_eq!(training.detail["plan_logical_bytes"], 1500);
        assert_eq!(
            report.device.unwrap().process_source.unwrap(),
            "vulkan-memory-budget"
        );
    }

    /// A phase figure is meaningless without knowing what it counted, so
    /// `basis` is required rather than defaulted.
    #[test]
    fn phase_memory_requires_a_basis() {
        let json = serde_json::json!({
            "phases": { "inference": { "allocated_bytes": 100u64 } },
        });
        assert!(serde_json::from_value::<MemoryReport>(json).is_err());
    }

    fn result(shape: Vec<usize>, gradients: bool) -> BenchResult {
        BenchResult {
            framework: "test".to_string(),
            model: "model".to_string(),
            device: "device".to_string(),
            gpu_name: "gpu".to_string(),
            timings: Timings {
                compile_s: 0.0,
                inference_ms: 0.0,
                latency_ms: Some(0.0),
                training_ms: Some(0.0),
            },
            outputs: Outputs {
                logits_hash: "hash".to_string(),
                output_shape: shape,
                logits_sample: vec![1.0; 256],
                loss: 1.0,
                grad_norm: gradients.then_some(1.0),
                gradient_norms: if gradients {
                    BTreeMap::from([("weight".to_string(), 1.0)])
                } else {
                    BTreeMap::new()
                },
            },
            memory: None,
            extra: serde_json::Map::new(),
        }
    }

    #[test]
    fn npu_results_form_their_own_platform_group() {
        let timed = |framework: &str, device: &str, name: &str, ms: f64| {
            let mut r = result(vec![256], false);
            r.framework = framework.into();
            r.device = device.into();
            r.gpu_name = name.into();
            r.timings.inference_ms = ms;
            r.timings.latency_ms = Some(ms / 10.0);
            r.timings.training_ms = None;
            r
        };
        let gpu = timed("meganeura", "Vulkan", "Radeon 780M", 20.0);
        let mut npu = timed("npu", "npu", "AMD NPU1", 10.0);
        npu.extra.insert("host_cpu".into(), "Ryzen 7 7840HS".into());
        let outcomes = [
            FrameworkOutcome::Ok(npu.clone()),
            FrameworkOutcome::Ok(gpu.clone()),
        ];
        let table = super::results_table(&outcomes, &[&npu, &gpu]);
        let rows: Vec<&str> = table.lines().skip(2).collect();
        assert_eq!(rows.len(), 2, "{table}");
        let windows = if cfg!(target_os = "windows") {
            " (Windows)"
        } else {
            ""
        };
        // The run's GPU leads, and an NPU is never the GPU's best, nor beaten by it.
        assert!(
            rows[0].starts_with(&format!("| Radeon 780M{windows} | ")),
            "{table}"
        );
        assert!(rows[0].contains("| **20** |"), "{table}");
        assert!(
            rows[1].starts_with(&format!("| NPU: AMD NPU1 + Ryzen 7 7840HS{windows} | ")),
            "{table}"
        );
        assert!(rows[1].contains("| **10** |"), "{table}");
    }

    #[test]
    fn independent_oracle_uses_the_same_gate_without_producing_timings() {
        let mut native = result(vec![256], true);
        native.framework = "meganeura".into();
        native.extra.insert(
            "protocol".into(),
            serde_json::json!({"training_requested": true}),
        );
        let mut oracle = serde_json::json!({
            "framework": "pytorch", "model": native.model,
            "correctness_reference": {"precision": "strict-f32", "training_requested": true,
                "prepared_before_candidate_compilation": true, "outputs": native.outputs},
        });
        let validation = compare_oracle(&native, &oracle).unwrap();
        assert_eq!(validation["forward_valid"], true);
        assert_eq!(validation["training_valid"], true);
        assert!(validation.get("timings").is_none());
        oracle["correctness_reference"]["outputs"]["loss"] = serde_json::json!(2.0);
        assert_eq!(
            compare_oracle(&native, &oracle).unwrap()["forward_valid"],
            false
        );
        oracle["model"] = serde_json::json!("different model");
        assert!(compare_oracle(&native, &oracle).is_err());
        oracle["model"] = serde_json::json!(native.model);
        oracle["correctness_reference"]["precision"] = serde_json::json!("bf16");
        assert!(compare_oracle(&native, &oracle).is_err());
    }

    #[test]
    fn relative_loss_error_is_not_diluted_for_small_losses() {
        assert!((relative_scalar_error(0.0003, 0.0006) - 0.5).abs() < 1e-12);
        assert_eq!(relative_scalar_error(0.0, 0.0), 0.0);
    }

    #[test]
    fn runner_accepts_current_pytorch_protocol_and_rejects_stale_records() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("frameworks/pytorch");
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(
            directory.join("run.sh"),
            "#!/usr/bin/env bash\ncat record.json\n",
        )
        .unwrap();
        let mut record = result(vec![1, 256], true);
        record.framework = "pytorch".into();
        record.extra.insert(
            "precision".into(),
            serde_json::json!({
                "comparison_class": "strict-f32", "tensor_storage": "f32",
                "accumulation": "f32", "output": "f32", "reduced_precision_allowed": false,
            }),
        );
        let current = include_str!("../../frameworks/pytorch/PROTOCOL").trim();
        for protocol in [current, "inferena-graph-replay-v11"] {
            record.extra.insert(
                "protocol".into(),
                serde_json::json!({
                    "name": protocol, "training_requested": true,
                }),
            );
            std::fs::write(
                directory.join("record.json"),
                serde_json::to_string(&record).unwrap(),
            )
            .unwrap();
            let outcome = super::run_framework(
                root.path(),
                "pytorch",
                "model",
                false,
                false,
                None,
                true,
                false,
                5,
                20,
                None,
                3,
            );
            if protocol == current {
                assert!(
                    matches!(outcome, FrameworkOutcome::Ok(_)),
                    "{}",
                    serde_json::to_string(&outcome).unwrap()
                );
            } else {
                assert!(
                    matches!(outcome, FrameworkOutcome::Error { ref error, .. } if error.contains("runner reported protocol"))
                );
            }
        }
    }

    #[test]
    fn forwarding_receipts_preserves_f64_values() {
        let receipt = serde_json::json!({
            "relative_l2": 0.003553088113636246_f64,
            "probe_loss_ratio": 0.9447575302675789_f64,
            "loss": 5.916818618774414_f64,
        });
        let forwarded: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&receipt).unwrap()).unwrap();
        assert_eq!(receipt, forwarded);
    }

    #[test]
    fn amp_comparison_uses_the_f32_oracle_and_rejects_missing_evidence() {
        let mut reference = result(vec![1, 256], true);
        reference.framework = "pytorch".into();
        let original = reference.outputs.clone();
        reference.outputs.grad_norm = Some(2.0);
        reference
            .outputs
            .gradient_norms
            .insert("weight".into(), 2.0);
        reference.outputs.logits_sample.fill(1.1);
        reference.extra.insert("precision".into(), serde_json::json!({
            "autocast": "fp16", "comparison_class": "accelerated", "loss": "f32",
            "tensor_storage": "f32 parameters; autocast activations", "accumulation": "backend autocast policy",
            "output": "operator-dependent", "reduced_precision_allowed": true,
        }));
        reference.extra.insert(
            "protocol".into(),
            serde_json::json!({"training_requested": true}),
        );
        reference.extra.insert("execution".into(), serde_json::json!({
            "gradient_scaler": {"enabled": true},
            "precision_qualification": {"status": "pass", "reference": "eager strict f32", "training": {"status": "pass"}},
        }));
        reference.extra.insert(
            "correctness_reference".into(),
            serde_json::json!({
                "precision": "strict-f32", "training_requested": true, "outputs": original,
                "prepared_before_candidate_compilation": true,
            }),
        );
        assert_eq!(precision_contract_error(&reference, "accelerated"), None);
        let native = result(vec![1, 256], true);
        let comparison = compare_result(&reference, &native);
        assert!(comparison.forward_valid && comparison.training_valid);
        let mut wrong_native = native.clone();
        wrong_native
            .outputs
            .gradient_norms
            .insert("weight".into(), 1.2);
        assert!(!compare_result(&reference, &wrong_native).training_valid);
        assert!(precision_contract_error(&reference, "strict-f32").is_some());
        // TF32/off has the same oracle and gate requirements as AMP.
        reference.extra.get_mut("precision").unwrap()["autocast"] = serde_json::Value::Null;
        assert_eq!(precision_contract_error(&reference, "accelerated"), None);
        assert!(compare_result(&reference, &native).training_valid);
        let mut missing_gate = reference.clone();
        missing_gate.extra["execution"]
            .as_object_mut()
            .unwrap()
            .remove("precision_qualification");
        assert!(precision_contract_error(&missing_gate, "accelerated").is_some());
        reference.extra.remove("correctness_reference");
        assert!(precision_contract_error(&reference, "accelerated").is_some());
        assert!(!compare_result(&reference, &native).training_valid);
    }

    #[test]
    fn gradient_comparison_rejects_different_parameter_sets() {
        let reference = BTreeMap::from([("weight".to_string(), 1.0)]);
        let other = BTreeMap::from([("bias".to_string(), 1.0)]);
        assert_eq!(compare_gradient_norms(&reference, &other), f64::INFINITY);
    }

    #[test]
    fn comparison_rejects_shape_mismatch() {
        let reference = result(vec![1, 256], true);
        let other = result(vec![2, 128], true);
        let comparison = compare_result(&reference, &other);
        assert!(!comparison.forward_valid);
        assert!(!comparison.training_valid);
    }

    #[test]
    fn comparison_requires_gradients_only_for_training() {
        let reference = result(vec![1, 256], true);
        let other = result(vec![1, 256], false);
        let comparison = compare_result(&reference, &other);
        assert!(comparison.forward_valid);
        assert!(!comparison.training_valid);
        let mut reference = result(vec![1, 256], false);
        reference.framework = "pytorch".to_string();
        reference.timings.training_ms = None;
        let mut other = reference.clone();
        other.framework = "meganeura".to_string();
        let mut outcomes = [FrameworkOutcome::Ok(other), FrameworkOutcome::Ok(reference)];
        annotate_validation(&mut outcomes, "test-revision");
        for outcome in outcomes {
            let FrameworkOutcome::Ok(result) = outcome else {
                unreachable!()
            };
            assert_eq!(result.extra["validation"]["forward_valid"], true);
            assert_eq!(result.extra["validation"]["reference_framework"], "pytorch");
            assert!(result.extra["validation"]["training_valid"].is_null());
            assert!(serde_json::to_value(result).unwrap()["timings"]["training_ms"].is_null());
        }
        let mut reference = result(vec![1, 256], false);
        reference.framework = "pytorch".to_string();
        reference.timings.training_ms = None;
        reference.timings.latency_ms = None;
        reference
            .extra
            .insert("benchmark_rev".into(), "original".into());
        let mut native = result(vec![1, 256], true);
        native.framework = "meganeura".into();
        let mut outcomes = [
            FrameworkOutcome::Ok(native),
            FrameworkOutcome::Partial(reference),
        ];
        annotate_validation(&mut outcomes, "");
        let serialized = serde_json::to_value(&outcomes).unwrap();
        assert_eq!(serialized[0]["validation"]["forward_valid"], true);
        assert_eq!(serialized[0]["validation"]["training_valid"], false);
        assert_eq!(serialized[1]["status"], "partial");
        assert_eq!(serialized[1]["benchmark_rev"], "original");
        assert!(serialized[1]["timings"]["latency_ms"].is_null());
        assert!(matches!(
            serde_json::from_value::<FrameworkOutcome>(serialized[1].clone()).unwrap(),
            FrameworkOutcome::Partial(_)
        ));
    }

    #[test]
    fn strict_cuda_contract_rejects_tf32_even_when_labeled_strict() {
        let mut candidate = result(vec![1, 256], true);
        candidate.framework = "pytorch".to_string();
        candidate
            .extra
            .insert("backend".to_string(), serde_json::json!("CUDA 13.0"));
        candidate.extra.insert(
            "precision".to_string(),
            serde_json::json!({
                "tensor_storage": "f32",
                "accumulation": "f32",
                "output": "f32",
                "reduced_precision_allowed": false,
                "cuda_matmul_allow_tf32": true,
                "cudnn_allow_tf32": false,
                "nvidia_tf32_override": "0",
            }),
        );
        assert!(precision_contract_error(&candidate, "strict-f32").is_some());
    }

    #[test]
    fn bf16_is_permitted_in_accelerated_but_never_strict() {
        let mut candidate = result(vec![1, 256], true);
        candidate.framework = "meganeura".into();
        candidate.extra.insert(
            "protocol".into(),
            serde_json::json!({"training_requested": true}),
        );
        candidate.extra.insert(
            "correctness_reference".into(),
            serde_json::json!({
                "precision": "strict-f32", "training_requested": true,
                "prepared_before_candidate_compilation": true, "outputs": candidate.outputs,
            }),
        );
        candidate.extra.insert(
            "precision".into(),
            serde_json::json!({
                "tensor_storage": "mixed", "storage_dtypes": ["f32", "bf16"],
                "comparison_class": "accelerated",
                "accumulation": "f32", "output": "f32",
                "reduced_precision_allowed": true, "bf16_permitted": true,
                "f16_cooperative_matrix_permitted": false,
                "persistent_f16_tensors": false,
            }),
        );
        assert_eq!(precision_contract_error(&candidate, "accelerated"), None);
        // Auto can narrow private Winograd storage while keeping F32 graph
        // interfaces. This is the same mixed-storage contract as explicit BF16.
        candidate.extra.get_mut("precision").unwrap()["storage_dtypes"] =
            serde_json::json!(["f32", "f16", "bf16"]);
        assert_eq!(precision_contract_error(&candidate, "accelerated"), None);
        let reference = candidate.clone();
        candidate.outputs.logits_sample.fill(100.0);
        // Cross-engine agreement checks the independent F32 references. The
        // engines' full-output quality gates validate the accelerated outputs.
        assert!(compare_result(&reference, &candidate).forward_valid);
        let mut missing = candidate.clone();
        missing.extra.remove("correctness_reference");
        assert!(precision_contract_error(&missing, "accelerated").is_some());
        assert!(precision_contract_error(&candidate, "strict-f32").is_some());
        for types in [
            serde_json::Value::Null,
            serde_json::json!([]),
            serde_json::json!(["f32", "unknown"]),
        ] {
            candidate.extra.get_mut("precision").unwrap()["storage_dtypes"] = types;
            assert!(precision_contract_error(&candidate, "accelerated").is_some());
        }
        // Even an F32-labelled result cannot silently permit BF16 in strict.
        let precision = candidate.extra.get_mut("precision").unwrap();
        precision.as_object_mut().unwrap().remove("storage_dtypes");
        precision["tensor_storage"] = "f32".into();
        precision["reduced_precision_allowed"] = false.into();
        assert!(precision_contract_error(&candidate, "strict-f32").is_some());
        candidate.extra.get_mut("precision").unwrap()["bf16_permitted"] = false.into();
        assert_eq!(precision_contract_error(&candidate, "strict-f32"), None);
        candidate.extra.get_mut("precision").unwrap()["storage_dtypes"] =
            serde_json::json!(["f32", "bf16"]);
        assert!(precision_contract_error(&candidate, "strict-f32").is_some());
    }

    #[test]
    fn strict_cuda_contract_accepts_explicit_f32_controls() {
        let mut candidate = result(vec![1, 256], true);
        candidate.framework = "pytorch".to_string();
        candidate
            .extra
            .insert("backend".to_string(), serde_json::json!("CUDA 13.0"));
        candidate.extra.insert(
            "precision".to_string(),
            serde_json::json!({
                "tensor_storage": "f32",
                "accumulation": "f32",
                "output": "f32",
                "reduced_precision_allowed": false,
                "cuda_matmul_allow_tf32": false,
                "cudnn_allow_tf32": false,
                "nvidia_tf32_override": "0",
            }),
        );
        assert_eq!(precision_contract_error(&candidate, "strict-f32"), None);
    }
}
