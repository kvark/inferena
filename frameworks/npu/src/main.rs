//! npu benchmark runner for inferena.
//!
//! [npu](https://github.com/kvark/npu) generates code for the neural
//! processing unit present at run time (AMD XDNA, Intel NPU 4, Apple Neural
//! Engine, Qualcomm Hexagon) from its own tensor IR, with no vendor runtime,
//! and places whatever the NPU does not take on the CPU.
//!
//! The SmolLM2 workloads mirror `frameworks/pytorch/bench.py`: the pinned
//! checkpoint, token ids `0..128`, a stateless forward that returns the
//! logits of every position, and the cross-entropy against ids `1..=128`.
//! Latency is the same forward of the single token 0. The model is written
//! in npu's IR here; both workloads are entries of one session that share
//! the weights, which stay in the checkpoint's bf16.
//!
//! npu has no backward pass, and its NPU backends multiply bf16 or fp16
//! inputs, so the runner is inference-only and refuses the strict-f32
//! profile. It also refuses to run without an NPU: the library's CPU
//! fallback is a reference, not the engine under test.

use npu::{DType, Graph, NodeId, Op, Session, SessionDesc, TensorType};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

mod smolvla;
mod synthetic;
mod whisper;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const PROTOCOL: &str = "inferena-npu-v1";
const PREFILL_TOKENS: usize = 128;

// ── Settings and measurement (as in the Candle runner) ────────────────────

struct Settings {
    warmup_runs: usize,
    measurement_runs: usize,
    warmup_seconds: f64,
    training_requested: bool,
    strict: bool,
    /// npu's placement policy: what a second of the CPU counts for against
    /// one of the NPU. `INFERENA_NPU_CPU_WEIGHT` overrides the library's
    /// default; `inf` puts on the NPU everything that it takes.
    session: SessionDesc,
}

impl Settings {
    fn from_env() -> Self {
        let num = |key: &str, default: usize| {
            std::env::var(key)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(default)
        };
        Settings {
            warmup_runs: num("INFERENA_WARMUP_RUNS", 5),
            measurement_runs: num("INFERENA_MEASUREMENT_RUNS", 20).max(1),
            warmup_seconds: std::env::var("INFERENA_WARMUP_SECONDS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(10.0),
            training_requested: std::env::var("INFERENA_INFERENCE_ONLY").as_deref() != Ok("1"),
            strict: std::env::var("INFERENA_STRICT").as_deref() == Ok("1"),
            session: SessionDesc {
                cpu_weight: std::env::var("INFERENA_NPU_CPU_WEIGHT")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(SessionDesc::default().cpu_weight),
                ..SessionDesc::default()
            },
        }
    }
}

struct Measured {
    samples: Vec<f64>,
    warmup: serde_json::Value,
}

/// `Session::run` returns once the NPU has finished, with the outputs in
/// the session's pool, so host wall time covers the device work.
fn measure(settings: &Settings, mut f: impl FnMut()) -> Measured {
    let start = Instant::now();
    let mut runs = 0;
    while runs < settings.warmup_runs || start.elapsed().as_secs_f64() < settings.warmup_seconds {
        f();
        runs += 1;
    }
    let warmup = serde_json::json!({"runs": runs, "seconds": start.elapsed().as_secs_f64()});
    let samples = (0..settings.measurement_runs)
        .map(|_| {
            let t0 = Instant::now();
            f();
            t0.elapsed().as_secs_f64() * 1000.0
        })
        .collect();
    Measured { samples, warmup }
}

fn quantile(samples: &[f64], q: f64) -> f64 {
    let mut s = samples.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if s.len() == 1 {
        return s[0];
    }
    let pos = (s.len() - 1) as f64 * q;
    let lo = pos as usize;
    let hi = (lo + 1).min(s.len() - 1);
    let frac = pos - lo as f64;
    s[lo] * (1.0 - frac) + s[hi] * frac
}

fn summary(samples: &[f64]) -> serde_json::Value {
    serde_json::json!({
        "median": quantile(samples, 0.5),
        "p25": quantile(samples, 0.25),
        "p75": quantile(samples, 0.75),
        "min": samples.iter().cloned().fold(f64::INFINITY, f64::min),
        "max": samples.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
    })
}

fn round(v: f64, digits: i32) -> f64 {
    let p = 10f64.powi(digits);
    (v * p).round() / p
}

/// Mean cross-entropy of rows of `logits`, in f64 on the host.
fn cross_entropy(logits: &[f32], classes: usize, labels: &[usize]) -> f64 {
    let rows = logits.len() / classes;
    assert_eq!(rows, labels.len());
    let mut total = 0.0;
    for (r, &label) in labels.iter().enumerate() {
        let row = &logits[r * classes..(r + 1) * classes];
        let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let lse = max
            + row
                .iter()
                .map(|&v| (v as f64 - max).exp())
                .sum::<f64>()
                .ln();
        total += lse - row[label] as f64;
    }
    total / rows as f64
}

// ── Device ────────────────────────────────────────────────────────────────

/// A short name for the NPU's backend, for the results table.
fn backend_label(device: &npu::Device) -> String {
    let driver = device.driver.as_str();
    if driver.starts_with("amdxdna") {
        "AMD XDNA".into()
    } else if driver.starts_with("intel_vpu") {
        "Intel NPU".into()
    } else if driver.starts_with("aned") {
        "ANE".into()
    } else if driver.starts_with("adsprpc") {
        "Hexagon".into()
    } else {
        device.name.clone()
    }
}

/// The host CPU's model: it runs what the NPU does not take, so the results
/// table names it beside the NPU. Graphics branding ("w/ Radeon 780M
/// Graphics") is dropped; empty when the system does not say.
fn host_cpu() -> String {
    let output = |program: &str, args: &[&str]| {
        let out = std::process::Command::new(program)
            .args(args)
            .output()
            .ok()?;
        String::from_utf8(out.stdout).ok()
    };
    let name = if cfg!(target_os = "macos") {
        output("sysctl", &["-n", "machdep.cpu.brand_string"])
    } else if cfg!(target_os = "windows") {
        let key = r"HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0";
        output("reg", &["query", key, "/v", "ProcessorNameString"]).and_then(|out| {
            let line = out.lines().find(|l| l.contains("ProcessorNameString"))?;
            Some(line.split_once("REG_SZ")?.1.to_string())
        })
    } else {
        let info = std::fs::read_to_string("/proc/cpuinfo").ok();
        info.and_then(|info| {
            info.lines().find_map(|line| {
                let (key, value) = line.split_once(':')?;
                (key.trim() == "model name").then(|| value.to_string())
            })
        })
    };
    let name = name.unwrap_or_default();
    let name = name.split(" w/ ").next().unwrap_or_default();
    name.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// What the NPU's products multiply and accumulate in, by backend (see
/// npu's `docs/backends.md`).
fn product_arithmetic(backend: &str) -> (&'static str, &'static str) {
    match backend {
        "AMD XDNA" | "Intel NPU" => ("bf16", "f32"),
        "ANE" => ("f16", "operator-dependent"),
        "Hexagon" => ("f16 on HMX (16+ rows), f32 on HVX", "operator-dependent"),
        _ => ("operator-dependent", "operator-dependent"),
    }
}

fn models_dir(model_name: &str) -> Option<PathBuf> {
    let exe = std::env::current_exe().unwrap_or_default();
    let mut root = exe
        .parent()
        .unwrap_or(std::path::Path::new("."))
        .to_path_buf();
    loop {
        let p = root.join("models").join(model_name);
        if p.join("config.json").exists() {
            return Some(p);
        }
        if !root.pop() {
            break;
        }
    }
    let p = PathBuf::from("../../models").join(model_name);
    p.join("config.json").exists().then_some(p)
}

// ── SmolLM2 (HF Llama) in npu's IR ────────────────────────────────────────

struct Config {
    hidden: usize,
    intermediate: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    vocab: usize,
    eps: f32,
    rope_theta: f32,
    tied_embeddings: bool,
}

impl Config {
    fn from_json(cfg: &serde_json::Value) -> Res<Self> {
        if !cfg["rope_scaling"].is_null() || cfg["rope_interleaved"].as_bool() == Some(true) {
            return Err("rope_scaling / interleaved RoPE not implemented".into());
        }
        let int = |k: &str| -> Res<usize> {
            Ok(cfg[k]
                .as_u64()
                .ok_or_else(|| format!("config.json lacks {k}"))? as usize)
        };
        let float = |k: &str| -> Res<f32> {
            Ok(cfg[k]
                .as_f64()
                .ok_or_else(|| format!("config.json lacks {k}"))? as f32)
        };
        Ok(Config {
            hidden: int("hidden_size")?,
            intermediate: int("intermediate_size")?,
            layers: int("num_hidden_layers")?,
            heads: int("num_attention_heads")?,
            kv_heads: int("num_key_value_heads")?,
            vocab: int("vocab_size")?,
            eps: float("rms_norm_eps")?,
            rope_theta: float("rope_theta")?,
            tied_embeddings: cfg["tie_word_embeddings"].as_bool().unwrap_or(false),
        })
    }
}

/// Stateless forward of `tokens` ids from position 0, with the logits of
/// every position, `[tokens, vocab]`, as its output. Every weight is a bf16
/// parameter, as stored in the checkpoint; activations are f32.
fn build_llama(c: &Config, tokens: usize) -> Graph {
    let mut g = Graph::new();
    let head_dim = c.hidden / c.heads;
    let kv_dim = c.kv_heads * head_dim;
    let weight = |g: &mut Graph, name: &str, shape: &[usize]| {
        g.parameter(name, TensorType::new(shape, DType::BF16))
    };
    let ids = g.input("tokens", TensorType::new(&[tokens], DType::U32));
    let pos = g.input("pos", TensorType::new(&[1], DType::U32));
    let embed = weight(&mut g, "model.embed_tokens.weight", &[c.vocab, c.hidden]);
    let mut x = g.gather(embed, ids);
    for layer in 0..c.layers {
        let p = format!("model.layers.{layer}.");
        let mut w =
            |name: &str, shape: &[usize]| weight(&mut g, &format!("{p}{name}.weight"), shape);
        let input_norm = w("input_layernorm", &[c.hidden]);
        let wq = w("self_attn.q_proj", &[c.hidden, c.hidden]);
        let wk = w("self_attn.k_proj", &[kv_dim, c.hidden]);
        let wv = w("self_attn.v_proj", &[kv_dim, c.hidden]);
        let wo = w("self_attn.o_proj", &[c.hidden, c.hidden]);
        let post_norm = w("post_attention_layernorm", &[c.hidden]);
        let gate = w("mlp.gate_proj", &[c.intermediate, c.hidden]);
        let up = w("mlp.up_proj", &[c.intermediate, c.hidden]);
        let down = w("mlp.down_proj", &[c.hidden, c.intermediate]);

        let h = g.rms_norm(x, input_norm, c.eps);
        let q = g.matmul_bt(h, wq);
        let k = g.matmul_bt(h, wk);
        let v = g.matmul_bt(h, wv);
        let q = g.reshape(q, &[tokens, c.heads, head_dim]);
        let k = g.reshape(k, &[tokens, c.kv_heads, head_dim]);
        let v = g.reshape(v, &[tokens, c.kv_heads, head_dim]);
        let q = g.rope(q, pos, c.rope_theta);
        let k = g.rope(k, pos, c.rope_theta);
        // Causal from `pos` = 0: query t sees keys 0..=t of this run alone.
        let a = g.attention(q, k, v, pos);
        let a = g.reshape(a, &[tokens, c.hidden]);
        let o = g.matmul_bt(a, wo);
        x = g.add(x, o);

        let h = g.rms_norm(x, post_norm, c.eps);
        let gate = g.matmul_bt(h, gate);
        let up = g.matmul_bt(h, up);
        let gate = g.silu(gate);
        let h = g.mul(gate, up);
        let down = g.matmul_bt(h, down);
        x = g.add(x, down);
    }
    let norm = weight(&mut g, "model.norm.weight", &[c.hidden]);
    let x = g.rms_norm(x, norm, c.eps);
    let head = if c.tied_embeddings {
        embed
    } else {
        weight(&mut g, "lm_head.weight", &[c.vocab, c.hidden])
    };
    let logits = g.matmul_bt(x, head);
    g.set_outputs(&[logits]);
    g
}

/// Binds every parameter of the session's graphs from a safetensors file of
/// bf16 tensors.
fn bind_parameters(session: &mut Session, data: &[u8]) -> Res<()> {
    let header_size = u64::from_le_bytes(data[..8].try_into()?) as usize;
    let header: serde_json::Value = serde_json::from_slice(&data[8..8 + header_size])?;
    let mut names = Vec::new();
    for index in 0..session.entry_count() {
        for node in session.graph_of(index).nodes() {
            if let Op::Parameter { ref name } = node.op
                && !names.contains(name)
            {
                names.push(name.clone());
            }
        }
    }
    for name in names {
        let info = &header[&name];
        if info["dtype"] != "BF16" {
            return Err(format!("{name}: expected a BF16 tensor, found {}", info["dtype"]).into());
        }
        let range = &info["data_offsets"];
        let start = 8 + header_size + range[0].as_u64().ok_or("bad offsets")? as usize;
        let end = 8 + header_size + range[1].as_u64().ok_or("bad offsets")? as usize;
        session.set_bytes(&name, &data[start..end]);
    }
    Ok(())
}

/// Where an entry's operations run: how many the CPU takes of those that
/// compute, and why, counted by kind.
#[derive(serde::Serialize)]
struct Placement {
    operations: usize,
    npu_operations: usize,
    cpu_operations: usize,
    matrix_products: usize,
    cpu_matrix_products: usize,
    cpu_operations_by_reason: BTreeMap<String, usize>,
}

impl Placement {
    fn of(session: &Session, entry: usize) -> Self {
        let graph = session.graph_of(entry);
        let is_product = |id: NodeId| matches!(graph.node(id).op, Op::MatMul { .. });
        let cpu = session.cpu_operations_of(entry);
        let mut cpu_operations_by_reason = BTreeMap::new();
        for (id, why) in &cpu {
            let node = graph.node(*id);
            let kind = format!("{:?}", node.op);
            let kind = kind.split([' ', '(', '{']).next().unwrap_or_default();
            let key = format!("{kind} {:?}: {why}", node.ty.shape);
            *cpu_operations_by_reason.entry(key).or_default() += 1;
        }
        let operations = graph.nodes().iter().filter(|n| n.op.computes()).count();
        Placement {
            operations,
            npu_operations: operations - cpu.len(),
            cpu_operations: cpu.len(),
            matrix_products: (0..graph.nodes().len() as NodeId)
                .filter(|&id| is_product(id))
                .count(),
            cpu_matrix_products: cpu.iter().filter(|&&(id, _)| is_product(id)).count(),
            cpu_operations_by_reason,
        }
    }

    /// Refuses a run whose NPU takes none of the matrix products: npu's CPU
    /// path is a reference, not the engine under test, and the harness skips
    /// what it reports as unsupported.
    fn require_npu(&self, session: &Session, device: &npu::Device, model: &str) -> Res<()> {
        if session.has_npu() && self.cpu_matrix_products < self.matrix_products {
            return Ok(());
        }
        Err(format!(
            "unsupported: {} takes none of {model}'s matrix products",
            device.name
        )
        .into())
    }
}

struct Run {
    model: String,
    backend: String,
    device: npu::Device,
    logits: Vec<f32>,
    shape: Vec<usize>,
    loss: f64,
    load_s: f64,
    compile_s: f64,
    session_s: f64,
    inference: Measured,
    latency: Measured,
    placement: serde_json::Value,
    /// What the workload is, for the protocol object.
    notes: &'static str,
    load_scope: &'static str,
    synthetic_parameter_init: Option<&'static str>,
}

fn bench_smollm2(settings: &Settings, model_name: &str, device: npu::Device) -> Res<Run> {
    let dir = models_dir(model_name).ok_or_else(|| {
        format!("prepare local weights first: python scripts/prepare_models.py {model_name}")
    })?;
    let cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
    let config = Config::from_json(&cfg)?;
    let weights_path = dir.join("model.safetensors");

    // Compile: plan both entries and generate their device code.
    let t0 = Instant::now();
    let graphs = vec![
        build_llama(&config, PREFILL_TOKENS),
        build_llama(&config, 1),
    ];
    let mut session = Session::try_with_graphs(graphs, &settings.session)?;
    let session_s = t0.elapsed().as_secs_f64();
    let prefill = Placement::of(&session, 0);
    prefill.require_npu(&session, &device, model_name)?;

    eprintln!("[npu] loading {}", weights_path.display());
    let t0 = Instant::now();
    let data = std::fs::read(&weights_path)?;
    bind_parameters(&mut session, &data)?;
    drop(data);
    let load_s = t0.elapsed().as_secs_f64();

    let ids: Vec<u32> = (0..PREFILL_TOKENS as u32).collect();
    {
        let mut prefill = session.entry(0);
        prefill.set("tokens", &ids);
        prefill.set("pos", &[0u32]);
    }
    {
        let mut one = session.entry(1);
        one.set("tokens", &[0u32]);
        one.set("pos", &[0u32]);
    }

    // The cold runs finish compilation: programs load onto the device.
    let t0 = Instant::now();
    session.run_entry(0);
    session.run_entry(1);
    let compile_s = session_s + t0.elapsed().as_secs_f64();

    let inference = measure(settings, || session.run_entry(0));
    let logits: Vec<f32> = session.output_of::<f32>(0, 0).to_vec();
    let latency = measure(settings, || session.run_entry(1));

    let labels: Vec<usize> = (1..=PREFILL_TOKENS).map(|i| i % config.vocab).collect();
    let loss = cross_entropy(&logits, config.vocab, &labels);
    let placement = serde_json::json!({
        "inference": prefill,
        "latency": Placement::of(&session, 1),
    });
    Ok(Run {
        model: model_name.to_string(),
        backend: backend_label(&device),
        device,
        logits,
        shape: vec![1, PREFILL_TOKENS, config.vocab],
        loss,
        load_s,
        compile_s,
        session_s,
        inference,
        latency,
        placement,
        notes: "HF Llama stateless forward, full-sequence logits; bf16 checkpoint \
            weights as stored; f32 activations; causal attention without a KV cache",
        load_scope: "checkpoint read and parameter binding",
        synthetic_parameter_init: None,
    })
}

fn bench_whisper(settings: &Settings, device: npu::Device) -> Res<Run> {
    let t0 = Instant::now();
    let (graph, parameters) = whisper::encoder();
    let mut session = Session::try_with_graphs(vec![graph], &settings.session)?;
    let session_s = t0.elapsed().as_secs_f64();
    let inference = Placement::of(&session, 0);
    inference.require_npu(&session, &device, "Whisper-tiny")?;

    let t0 = Instant::now();
    parameters.bind(&mut session);
    let load_s = t0.elapsed().as_secs_f64();
    session.set("mel", &whisper::spectrogram());

    let t0 = Instant::now();
    session.run_entry(0);
    let compile_s = session_s + t0.elapsed().as_secs_f64();

    let measured = measure(settings, || session.run_entry(0));
    let hidden: Vec<f32> = session.output_of::<f32>(0, 0).to_vec();
    // Latency is the same 30 s forward, as in the PyTorch and Candle runners.
    let latency = measure(settings, || session.run_entry(0));
    let loss = hidden.iter().map(|&h| (h as f64).powi(2)).sum::<f64>() / hidden.len() as f64;
    Ok(Run {
        model: "Whisper-tiny".to_string(),
        backend: backend_label(&device),
        device,
        logits: hidden,
        shape: vec![1, whisper::FRAMES, whisper::WIDTH],
        loss,
        load_s,
        compile_s,
        session_s,
        inference: measured,
        latency,
        placement: serde_json::json!({ "inference": inference }),
        notes: "HF WhisperEncoder, last_hidden_state of a 30 s spectrogram; loss = \
            mean(h^2); synthetic parameters with matrices rounded to bf16 and vectors \
            in f32; f32 activations; latency repeats the full forward",
        load_scope: "synthetic parameter generation and binding",
        synthetic_parameter_init: Some(synthetic::INIT),
    })
}

fn bench_smolvla(settings: &Settings, device: npu::Device) -> Res<Run> {
    // The chunk of actions, and one action for latency, as PyTorch's
    // `prepare_latency_inputs`: all 16 states of the VLM either way.
    let t0 = Instant::now();
    let (chunk, parameters) = smolvla::expert(smolvla::ACTIONS);
    let (one, _) = smolvla::expert(1);
    let mut session = Session::try_with_graphs(vec![chunk, one], &settings.session)?;
    let session_s = t0.elapsed().as_secs_f64();
    let inference = Placement::of(&session, 0);
    inference.require_npu(&session, &device, "SmolVLA")?;

    let t0 = Instant::now();
    parameters.bind(&mut session);
    let load_s = t0.elapsed().as_secs_f64();
    let [actions, timestep, vlm] = smolvla::inputs();
    for (index, actions) in [(0, &actions[..]), (1, &actions[..smolvla::ACTION])] {
        let mut entry = session.entry(index);
        entry.set("actions", actions);
        entry.set("timestep", &timestep);
        entry.set("vlm", &vlm);
        entry.set("pos", &[0u32]);
    }

    let t0 = Instant::now();
    session.run_entry(0);
    session.run_entry(1);
    let compile_s = session_s + t0.elapsed().as_secs_f64();

    let measured = measure(settings, || session.run_entry(0));
    let output: Vec<f32> = session.output_of::<f32>(0, 0).to_vec();
    let latency = measure(settings, || session.run_entry(1));
    let loss = output.iter().map(|&y| (y as f64).powi(2)).sum::<f64>() / output.len() as f64;
    Ok(Run {
        model: "SmolVLA".to_string(),
        backend: backend_label(&device),
        device,
        logits: output,
        shape: vec![1, smolvla::ACTIONS, smolvla::ACTION],
        loss,
        load_s,
        compile_s,
        session_s,
        inference: measured,
        latency,
        placement: serde_json::json!({
            "inference": inference,
            "latency": Placement::of(&session, 1),
        }),
        notes: "SmolVLA action expert: 50 actions, 16 layers of width 720, causal \
            self-attention and attention to 16 VLM states in turn; loss = mean(y^2); \
            synthetic parameters with matrices rounded to bf16 and vectors in f32; \
            f32 activations; latency takes one action",
        load_scope: "synthetic parameter generation and binding",
        synthetic_parameter_init: Some(synthetic::INIT),
    })
}

fn emit(settings: &Settings, run: Run) -> Res<()> {
    let flat = &run.logits;
    let mut hasher = Sha256::new();
    for &v in flat {
        hasher.update(v.to_le_bytes());
    }
    let n = flat.len();
    let count = n.min(256);
    let sample: Vec<f64> = if count == n {
        flat.iter().map(|&v| round(v as f64, 6)).collect()
    } else {
        (0..count)
            .map(|i| round(flat[i * (n - 1) / (count - 1)] as f64, 6))
            .collect()
    };
    let inf = summary(&run.inference.samples);
    let lat = summary(&run.latency.samples);
    let training_requested = settings.training_requested;
    let (matmul_inputs, accumulation) = product_arithmetic(&run.backend);
    let details: serde_json::Map<String, serde_json::Value> = run
        .device
        .details
        .iter()
        .map(|(k, v)| (k.clone(), serde_json::json!(v)))
        .collect();
    let mut result = serde_json::json!({
        "status": if training_requested { "partial" } else { "ok" },
        "framework": "npu",
        "framework_rev": std::env::var("FRAMEWORK_REV").unwrap_or_default(),
        "model": run.model,
        "device": "npu",
        "gpu_name": run.device.name,
        "host_cpu": host_cpu(),
        "backend": run.backend,
        "npu_device": {
            "name": run.device.name,
            "driver": run.device.driver,
            "details": details,
        },
        "training_unavailable": if training_requested {
            serde_json::json!("npu implements inference only (no backward pass)")
        } else {
            serde_json::Value::Null
        },
        "protocol": {
            "name": PROTOCOL,
            "training_requested": training_requested,
            "training_supported": false,
            "warmup_runs": settings.warmup_runs,
            "warmup_seconds": settings.warmup_seconds,
            "warmup": {"inference": run.inference.warmup, "latency": run.latency.warmup},
            "measurement_runs": settings.measurement_runs,
            "statistic": "median",
            "timing_scope": "host wall time of Session::run, which returns once the NPU \
                is done; resident inputs; outputs left in the session's shared pool",
            "compile_scope": "Session construction for both entries (placement and \
                NPU code generation, no vendor compiler), then the first run of each",
            "load_scope": run.load_scope,
            "session_construction_s": round(run.session_s, 3),
            "placement_policy": "npu's cost model: an operation that the NPU takes goes \
                there unless the CPU is estimated faster by more than cpu_weight; the rest \
                run on the CPU",
            "cpu_weight": match settings.session.cpu_weight {
                w if w.is_finite() => serde_json::json!(w),
                w => serde_json::json!(w.to_string()),
            },
            "notes": run.notes,
        },
        "placement": run.placement,
        "precision": {
            "comparison_class": "accelerated",
            "tensor_storage": "mixed",
            "storage_dtypes": ["f32", "bf16"],
            "accumulation": accumulation,
            "output": "f32",
            "matmul_inputs": matmul_inputs,
            "reduced_precision_allowed": true,
        },
        "timings": {
            "compile_s": round(run.compile_s, 3),
            "inference_ms": round(inf["median"].as_f64().unwrap(), 3),
            "latency_ms": round(lat["median"].as_f64().unwrap(), 3),
            "training_ms": null,
        },
        "timing_samples_ms": {
            "inference": run.inference.samples,
            "latency": run.latency.samples,
            "training": null,
        },
        "timing_summary_ms": {"inference": inf, "latency": lat, "training": null},
        "outputs": {
            "logits_hash": format!("sha256:{}", hex::encode(hasher.finalize())),
            "output_shape": run.shape,
            "logits_sample": sample,
            "loss": round(run.loss, 6),
            "grad_norm": null,
            "gradient_norms": {},
        },
        "load_s": round(run.load_s, 3),
    });
    if let Some(init) = run.synthetic_parameter_init {
        result["protocol"]["synthetic_parameter_init"] = serde_json::json!(init);
    }
    if run.model.starts_with("SmolLM2") {
        result["workload_metrics"] = serde_json::json!({
            "prefill_ms": result["timings"]["inference_ms"],
            "prefill_tokens": PREFILL_TOKENS,
            "stateless_one_token_ms": result["timings"]["latency_ms"],
            "has_kv_cache": false,
            "decode_ms": null,
        });
    }
    eprintln!(
        "[npu] {} on {}: inference {:.3} ms, latency {:.3} ms, loss {:.6}",
        run.model,
        run.backend,
        result["timings"]["inference_ms"].as_f64().unwrap(),
        result["timings"]["latency_ms"].as_f64().unwrap(),
        run.loss
    );
    println!("{}", serde_json::to_string(&result)?);
    Ok(())
}

fn main() -> Res<()> {
    let model_name = std::env::args().nth(1).unwrap_or("SmolLM2-135M".into());
    let supported = [
        "SmolLM2-135M",
        "SmolLM2-360M",
        "SmolLM2-1.7B",
        "SmolVLA",
        "Whisper-tiny",
    ];
    if !supported.contains(&model_name.as_str()) {
        eprintln!(
            "[npu] Unknown model: {model_name}. Supported: {}",
            supported.join(", ")
        );
        std::process::exit(1);
    }
    let settings = Settings::from_env();
    if settings.strict {
        eprintln!(
            "[npu] strict-f32 unsupported: npu's NPU backends multiply bf16 or fp16 \
             inputs, so an f32 control run would not execute on the NPU"
        );
        std::process::exit(1);
    }
    let device = match npu::device() {
        Ok(device) => device,
        Err(e) => {
            eprintln!("[npu] unsupported: no NPU available ({e})");
            std::process::exit(1);
        }
    };
    eprintln!("[npu] device: {} ({})", device.name, device.driver);
    if std::env::var("INFERENA_DRY_RUN").as_deref() == Ok("1") {
        eprintln!("[npu] dry-run OK: {model_name}");
        return Ok(());
    }
    let run = match model_name.as_str() {
        "Whisper-tiny" => bench_whisper(&settings, device)?,
        "SmolVLA" => bench_smolvla(&settings, device)?,
        _ => bench_smollm2(&settings, &model_name, device)?,
    };
    emit(&settings, run)
}
