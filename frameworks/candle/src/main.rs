//! Candle framework benchmark runner for inferena.
//!
//! Every workload mirrors `frameworks/pytorch/bench.py`: the same weights
//! (real SmolLM2 checkpoint; the shared `name-index-uniform-v1` synthetic init
//! for ResNet-50, Whisper-tiny and the conditioned SD U-Net), the same inputs,
//! the same output tensor and the same loss. Candle has no training path here,
//! so the runner is inference-only and says so in its `protocol` object.
//!
//! All arithmetic is f32 (Candle's CUDA f32 GEMMs do not use TF32 unless
//! `set_gemm_reduced_precision_f32(true)` is called, which this runner never
//! does). Supports CPU, CUDA (--features cuda) and Metal (--features metal).

use candle_core::{DType, Device, Module, Shape, Tensor};
use candle_nn::var_builder::SimpleBackend;
use candle_nn::{Conv1dConfig, Conv2dConfig, Init, Linear, VarBuilder};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::time::Instant;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const PROTOCOL: &str = "inferena-candle-v1";
const SYNTHETIC_PARAMETER_INIT: &str = "name-index-uniform-v1";
/// Uniform variance is amplitude²/3; matches `_INIT_AMPLITUDE` in the PyTorch runner.
const INIT_AMPLITUDE: f64 = 0.024494898;

// ── Synthetic parameters (bit-compatible with `_parameter_values`) ────────

fn parameter_values(name: &str, count: usize, amplitude: f64) -> Vec<f32> {
    let mut seed: u32 = 0;
    for b in name.bytes() {
        seed = seed.wrapping_mul(31).wrapping_add(b as u32);
    }
    let amp = amplitude as f32;
    (0..count)
        .map(|i| {
            let mut v = (i as u32) ^ seed;
            v = (v ^ (v >> 16)).wrapping_mul(0x7FEB352D);
            v = (v ^ (v >> 15)).wrapping_mul(0x846CA68B);
            v ^= v >> 16;
            ((v >> 8) as f32 * (1.0f32 / 8388608.0) - 1.0) * amp
        })
        .collect()
}

/// How one parameter is materialized, decided from its PyTorch module path.
enum ParamInit {
    /// `_name_seeded_init(canonical)` in the PyTorch layout.
    Seeded(String, f64),
    /// `_transposed_init(canonical)`: generated as [in, out], stored [out, in].
    Transposed(String, f64),
    Const(f32),
}

type InitRule = Box<dyn Fn(&str, &[usize]) -> ParamInit + Send + Sync>;

struct SyntheticBackend {
    rule: InitRule,
}

impl SimpleBackend for SyntheticBackend {
    fn get(
        &self,
        s: Shape,
        name: &str,
        _h: Init,
        dtype: DType,
        dev: &Device,
    ) -> candle_core::Result<Tensor> {
        let n = s.elem_count();
        let t = match (self.rule)(name, s.dims()) {
            ParamInit::Const(c) => Tensor::full(c, s, dev)?,
            ParamInit::Seeded(canonical, amp) => {
                Tensor::from_vec(parameter_values(&canonical, n, amp), s, dev)?
            }
            ParamInit::Transposed(canonical, amp) => {
                let (out_f, in_f) = s.dims2()?;
                let data = parameter_values(&canonical, n, amp);
                let mut t = vec![0f32; n];
                for i in 0..in_f {
                    for o in 0..out_f {
                        t[o * in_f + i] = data[i * out_f + o];
                    }
                }
                Tensor::from_vec(t, s, dev)?
            }
        };
        t.to_dtype(dtype)
    }

    fn get_unchecked(&self, _: &str, _: DType, _: &Device) -> candle_core::Result<Tensor> {
        candle_core::bail!("synthetic parameters need a shape")
    }

    fn contains_tensor(&self, _: &str) -> bool {
        true
    }
}

fn synthetic_vb(rule: InitRule, device: &Device) -> VarBuilder<'static> {
    VarBuilder::from_backend(
        Box::new(SyntheticBackend { rule }),
        DType::F32,
        device.clone(),
    )
}

// ── Device ────────────────────────────────────────────────────────────────

fn select_device() -> Device {
    #[cfg(feature = "cuda")]
    {
        if let Ok(dev) = Device::new_cuda(0) {
            eprintln!("[candle] using CUDA device");
            return dev;
        }
        eprintln!("[candle] CUDA requested but unavailable, falling back to CPU");
    }
    #[cfg(feature = "metal")]
    {
        if let Ok(dev) = Device::new_metal(0) {
            eprintln!("[candle] using Metal device");
            return dev;
        }
        eprintln!("[candle] Metal requested but unavailable, falling back to CPU");
    }
    Device::Cpu
}

fn device_label(device: &Device) -> (&'static str, &'static str) {
    match device {
        Device::Cpu => ("cpu", "CPU"),
        Device::Cuda(_) => ("cuda", "CUDA"),
        Device::Metal(_) => ("metal", "Metal"),
    }
}

fn gpu_name(device: &Device) -> String {
    if device.is_cuda() {
        if let Ok(out) = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=name", "--format=csv,noheader", "-i", "0"])
            .output()
        {
            let name = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if out.status.success() && !name.is_empty() {
                return name;
            }
        }
    }
    device_label(device).0.to_string()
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

// ── Measurement (mirrors the PyTorch runner's `_measure_call`) ────────────

struct Settings {
    warmup_runs: usize,
    measurement_runs: usize,
    warmup_seconds: f64,
    training_requested: bool,
    strict: bool,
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
        }
    }
}

struct Measured {
    samples: Vec<f64>,
    warmup: serde_json::Value,
}

fn measure<T>(
    settings: &Settings,
    device: &Device,
    mut f: impl FnMut() -> candle_core::Result<T>,
) -> Res<(T, Measured)> {
    let start = Instant::now();
    let mut runs = 0;
    let mut last = None;
    while runs < settings.warmup_runs || start.elapsed().as_secs_f64() < settings.warmup_seconds {
        last = Some(f()?);
        device.synchronize()?;
        runs += 1;
    }
    let warmup = serde_json::json!({"runs": runs, "seconds": start.elapsed().as_secs_f64()});
    let mut samples = Vec::with_capacity(settings.measurement_runs);
    for _ in 0..settings.measurement_runs {
        device.synchronize()?;
        let t0 = Instant::now();
        last = Some(f()?);
        device.synchronize()?;
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    Ok((last.unwrap(), Measured { samples, warmup }))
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

// ── Loss helpers (f64 on host, like the MAX runner) ───────────────────────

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

fn mean_square(values: &[f32], target: Option<&[f32]>) -> f64 {
    let sum: f64 = match target {
        Some(t) => values
            .iter()
            .zip(t)
            .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
            .sum(),
        None => values.iter().map(|&a| (a as f64).powi(2)).sum(),
    };
    sum / values.len() as f64
}

/// `torch.tensor([i * step for i in range(n)], dtype=float32).sin()/cos()`.
fn wave(n: usize, step: f64, cos: bool) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (i as f64 * step) as f32;
            if cos { x.cos() } else { x.sin() }
        })
        .collect()
}

// ── Result ────────────────────────────────────────────────────────────────

struct Run {
    model: &'static str,
    output: Tensor,
    loss: f64,
    load_s: f64,
    compile_s: f64,
    inference: Measured,
    latency: Measured,
    notes: serde_json::Value,
}

fn emit(device: &Device, settings: &Settings, run: Run) -> Res<()> {
    let shape: Vec<usize> = run.output.dims().to_vec();
    let flat: Vec<f32> = run.output.flatten_all()?.to_dtype(DType::F32)?.to_vec1()?;
    let mut hasher = Sha256::new();
    for &v in &flat {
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
    let (device_str, backend) = device_label(device);
    let inf = summary(&run.inference.samples);
    let lat = summary(&run.latency.samples);
    let training_requested = settings.training_requested;
    let mut result = serde_json::json!({
        "status": if training_requested { "partial" } else { "ok" },
        "framework": "candle",
        "framework_rev": std::env::var("FRAMEWORK_REV").unwrap_or_default(),
        "model": run.model,
        "device": device_str,
        "gpu_name": gpu_name(device),
        "backend": backend,
        "training_unavailable": if training_requested {
            serde_json::json!("the Candle runner implements inference only (no backward pass)")
        } else {
            serde_json::Value::Null
        },
        "protocol": {
            "name": PROTOCOL,
            "synthetic_parameter_init": SYNTHETIC_PARAMETER_INIT,
            "training_requested": training_requested,
            "training_supported": false,
            "warmup_runs": settings.warmup_runs,
            "warmup_seconds": settings.warmup_seconds,
            "warmup": {"inference": run.inference.warmup, "latency": run.latency.warmup},
            "measurement_runs": settings.measurement_runs,
            "statistic": "median",
            "timing_scope": "synchronized host wall time; resident inputs; no readback",
            "compile_scope": "first (cold) forward call: CUDA module loading and cuBLAS setup; Candle is eager",
            "notes": run.notes,
        },
        "precision": {
            "comparison_class": if settings.strict { "strict-f32" } else { "accelerated" },
            "tensor_storage": "f32",
            "accumulation": "f32",
            "output": "f32",
            "matmul_inputs": "f32",
            "reduced_precision_allowed": false,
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
            "output_shape": shape,
            "logits_sample": sample,
            "loss": round(run.loss, 6),
            "grad_norm": null,
            "gradient_norms": {},
        },
        "load_s": round(run.load_s, 3),
    });
    if run.model.starts_with("SmolLM2") {
        result["workload_metrics"] = serde_json::json!({
            "prefill_ms": result["timings"]["inference_ms"],
            "prefill_tokens": shape[1],
            "stateless_one_token_ms": result["timings"]["latency_ms"],
            "has_kv_cache": false,
            "decode_ms": null,
        });
    }
    eprintln!(
        "[candle] {}: inference {:.3} ms, latency {:.3} ms, loss {:.6}",
        run.model,
        result["timings"]["inference_ms"].as_f64().unwrap(),
        result["timings"]["latency_ms"].as_f64().unwrap(),
        run.loss
    );
    println!("{}", serde_json::to_string(&result)?);
    Ok(())
}

/// First call (kernel/module loading) as compile time, then warmup+measure.
fn time_phases(
    settings: &Settings,
    device: &Device,
    mut forward: impl FnMut() -> candle_core::Result<Tensor>,
    mut latency: impl FnMut() -> candle_core::Result<Tensor>,
) -> Res<(f64, Tensor, Measured, Measured)> {
    let t0 = Instant::now();
    forward()?;
    device.synchronize()?;
    let compile_s = t0.elapsed().as_secs_f64();
    let (output, inference) = measure(settings, device, &mut forward)?;
    let (_, latency) = measure(settings, device, &mut latency)?;
    Ok((compile_s, output, inference, latency))
}

// ── SmolLM2 (HF Llama, real checkpoint) ───────────────────────────────────

struct LlamaLayer {
    input_norm: Tensor,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    post_norm: Tensor,
    gate: Linear,
    up: Linear,
    down: Linear,
}

struct Llama {
    embed: Tensor,
    layers: Vec<LlamaLayer>,
    norm: Tensor,
    lm_head: Linear,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eps: f32,
    cos: Tensor,
    sin: Tensor,
}

impl Llama {
    fn load(vb: VarBuilder, cfg: &serde_json::Value, device: &Device) -> Res<Self> {
        let u = |k: &str| cfg[k].as_u64().unwrap() as usize;
        let (hidden, inter, vocab) = (u("hidden_size"), u("intermediate_size"), u("vocab_size"));
        let heads = u("num_attention_heads");
        let kv_heads = u("num_key_value_heads");
        let head_dim = hidden / heads;
        let theta = cfg["rope_theta"].as_f64().unwrap() as f32;
        if !cfg["rope_scaling"].is_null() || cfg["rope_interleaved"].as_bool() == Some(true) {
            return Err("rope_scaling / interleaved RoPE not implemented".into());
        }
        let lin = |vb: VarBuilder, i, o| candle_nn::linear_no_bias(i, o, vb);
        let m = vb.pp("model");
        let embed = m.get((vocab, hidden), "embed_tokens.weight")?;
        let mut layers = Vec::new();
        for i in 0..u("num_hidden_layers") {
            let l = m.pp(format!("layers.{i}"));
            let a = l.pp("self_attn");
            let mlp = l.pp("mlp");
            layers.push(LlamaLayer {
                input_norm: l.get(hidden, "input_layernorm.weight")?,
                q: lin(a.pp("q_proj"), hidden, heads * head_dim)?,
                k: lin(a.pp("k_proj"), hidden, kv_heads * head_dim)?,
                v: lin(a.pp("v_proj"), hidden, kv_heads * head_dim)?,
                o: lin(a.pp("o_proj"), heads * head_dim, hidden)?,
                post_norm: l.get(hidden, "post_attention_layernorm.weight")?,
                gate: lin(mlp.pp("gate_proj"), hidden, inter)?,
                up: lin(mlp.pp("up_proj"), hidden, inter)?,
                down: lin(mlp.pp("down_proj"), inter, hidden)?,
            });
        }
        let norm = m.get(hidden, "norm.weight")?;
        let lm_head = if cfg["tie_word_embeddings"].as_bool().unwrap_or(false) {
            Linear::new(embed.clone(), None)
        } else {
            lin(vb.pp("lm_head"), hidden, vocab)?
        };
        // HF default RoPE: inv_freq = 1 / theta^(2i/d), f32.
        let max_pos = 1024usize;
        let inv: Vec<f32> = (0..head_dim / 2)
            .map(|i| 1.0 / theta.powf((2 * i) as f32 / head_dim as f32))
            .collect();
        let inv = Tensor::from_vec(inv, (1, head_dim / 2), device)?;
        let pos = Tensor::arange(0u32, max_pos as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((max_pos, 1))?;
        let freqs = pos.broadcast_mul(&inv)?;
        Ok(Llama {
            embed,
            layers,
            norm,
            lm_head,
            heads,
            kv_heads,
            head_dim,
            eps: cfg["rms_norm_eps"].as_f64().unwrap() as f32,
            cos: freqs.cos()?,
            sin: freqs.sin()?,
        })
    }

    /// Stateless forward returning logits for every position: [B, T, V].
    fn forward(&self, ids: &Tensor) -> candle_core::Result<Tensor> {
        let (b, t) = ids.dims2()?;
        let (h, kvh, hd) = (self.heads, self.kv_heads, self.head_dim);
        let cos = self.cos.narrow(0, 0, t)?;
        let sin = self.sin.narrow(0, 0, t)?;
        let mask = if t > 1 {
            let m: Vec<f32> = (0..t)
                .flat_map(|i| (0..t).map(move |j| if j > i { f32::NEG_INFINITY } else { 0.0 }))
                .collect();
            Some(Tensor::from_vec(m, (t, t), ids.device())?)
        } else {
            None
        };
        let mut x = self
            .embed
            .index_select(&ids.flatten_all()?, 0)?
            .reshape((b, t, ()))?;
        let scale = 1.0 / (hd as f64).sqrt();
        for l in &self.layers {
            let r = candle_nn::ops::rms_norm(&x, &l.input_norm, self.eps)?;
            let split = |p: &Linear, n: usize| -> candle_core::Result<Tensor> {
                p.forward(&r)?
                    .reshape((b, t, n, hd))?
                    .transpose(1, 2)?
                    .contiguous()
            };
            let q = candle_nn::rotary_emb::rope(&split(&l.q, h)?, &cos, &sin)?;
            let k = candle_nn::rotary_emb::rope(&split(&l.k, kvh)?, &cos, &sin)?;
            let v = split(&l.v, kvh)?;
            // GQA: repeat each kv head h/kvh times (head j uses kv head j / rep).
            let rep = h / kvh;
            let expand = |x: Tensor| -> candle_core::Result<Tensor> {
                if rep == 1 {
                    return Ok(x);
                }
                x.unsqueeze(2)?
                    .expand((b, kvh, rep, t, hd))?
                    .reshape((b, h, t, hd))
            };
            let (k, v) = (expand(k)?, expand(v)?);
            let mut att = (q.matmul(&k.t()?)? * scale)?;
            if let Some(m) = &mask {
                att = att.broadcast_add(m)?;
            }
            let att = candle_nn::ops::softmax_last_dim(&att)?;
            let y = att.matmul(&v)?.transpose(1, 2)?.reshape((b, t, h * hd))?;
            x = (x + l.o.forward(&y)?)?;
            let r = candle_nn::ops::rms_norm(&x, &l.post_norm, self.eps)?;
            let g = l.gate.forward(&r)?.silu()?;
            let ff = l.down.forward(&(g * l.up.forward(&r)?)?)?;
            x = (x + ff)?;
        }
        let x = candle_nn::ops::rms_norm(&x, &self.norm, self.eps)?;
        self.lm_head.forward(&x)
    }
}

fn bench_smollm2(settings: &Settings, model_name: &'static str) -> Res<Run> {
    let device = select_device();
    let dir = models_dir(model_name).ok_or_else(|| {
        format!("prepare local weights first: python scripts/prepare_models.py {model_name}")
    })?;
    let cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
    let weights = dir.join("model.safetensors");
    eprintln!("[candle] loading {}", weights.display());
    let t0 = Instant::now();
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights], DType::F32, &device)? };
    let model = Llama::load(vb, &cfg, &device)?;
    device.synchronize()?;
    let load_s = t0.elapsed().as_secs_f64();

    let seq_len = 128usize;
    let vocab = cfg["vocab_size"].as_u64().unwrap() as usize;
    let ids = Tensor::arange(0u32, seq_len as u32, &device)?.unsqueeze(0)?;
    let lat_ids = Tensor::zeros((1, 1), DType::U32, &device)?;
    let (compile_s, output, inference, latency) = time_phases(
        settings,
        &device,
        || model.forward(&ids),
        || model.forward(&lat_ids),
    )?;
    let logits: Vec<f32> = output.flatten_all()?.to_vec1()?;
    let labels: Vec<usize> = (1..=seq_len).map(|i| i % vocab).collect();
    let loss = cross_entropy(&logits, vocab, &labels);
    Ok(Run {
        model: model_name,
        output,
        loss,
        load_s,
        compile_s,
        inference,
        latency,
        notes: serde_json::json!(
            "HF Llama stateless forward, full-sequence logits; f32 upcast of the bf16 checkpoint; matmul+softmax attention"
        ),
    })
}

// ── Conditioned SD U-Net (matches SDUNet / meganeura SDUNetConfig::small) ──

fn sd_canonical(name: &str) -> String {
    let split = |n: &str| -> (String, String) {
        let mut it = n.splitn(3, '.');
        it.next();
        (
            it.next().unwrap().to_string(),
            it.next().unwrap().to_string(),
        )
    };
    let pairs = [
        ("encoder_blocks.", "resblock"),
        ("encoder_attn.", "attn"),
        ("downsamples.", "downsample"),
    ];
    for (prefix, kind) in pairs {
        if name.starts_with(prefix) {
            let (level, suffix) = split(name);
            return format!("encoder.{level}.{kind}.{suffix}");
        }
    }
    if let Some(s) = name.strip_prefix("middle_resblock.") {
        return format!("middle.resblock.{s}");
    }
    if let Some(s) = name.strip_prefix("middle_attn.") {
        return format!("middle.attn.{s}");
    }
    for (prefix, kind) in [("decoder_blocks.", "resblock"), ("decoder_attn.", "attn")] {
        if name.starts_with(prefix) {
            let (index, suffix) = split(name);
            let level = 2 - index.parse::<i32>().unwrap();
            return format!("decoder.{level}.{kind}.{suffix}");
        }
    }
    if let Some(s) = name.strip_prefix("norm_out.") {
        return format!("conv_out.norm.{s}");
    }
    name.to_string()
}

fn sd_rule(name: &str, dims: &[usize]) -> ParamInit {
    let canonical = sd_canonical(name);
    if canonical.contains(".norm") && canonical.ends_with(".weight") {
        ParamInit::Const(1.0)
    } else if canonical.contains(".norm") && canonical.ends_with(".bias") {
        ParamInit::Const(0.0)
    } else if dims.len() == 2 && name.ends_with(".weight") {
        ParamInit::Transposed(canonical, INIT_AMPLITUDE)
    } else {
        ParamInit::Seeded(canonical, INIT_AMPLITUDE)
    }
}

const SD_GROUPS: usize = 16;
const SD_EPS: f64 = 1e-5;

fn conv3(
    vb: VarBuilder,
    i: usize,
    o: usize,
    stride: usize,
) -> candle_core::Result<candle_nn::Conv2d> {
    let cfg = Conv2dConfig {
        padding: 1,
        stride,
        ..Default::default()
    };
    candle_nn::conv2d_no_bias(i, o, 3, cfg, vb)
}

fn conv1x1(vb: VarBuilder, i: usize, o: usize) -> candle_core::Result<candle_nn::Conv2d> {
    candle_nn::conv2d_no_bias(i, o, 1, Default::default(), vb)
}

struct SdResBlock {
    norm1: candle_nn::GroupNorm,
    conv1: candle_nn::Conv2d,
    time_proj: Linear,
    norm2: candle_nn::GroupNorm,
    conv2: candle_nn::Conv2d,
    res_conv: Option<candle_nn::Conv2d>,
}

impl SdResBlock {
    fn new(vb: VarBuilder, i: usize, o: usize, time_dim: usize) -> candle_core::Result<Self> {
        Ok(Self {
            norm1: candle_nn::group_norm(SD_GROUPS, i, SD_EPS, vb.pp("norm1"))?,
            conv1: conv3(vb.pp("conv1"), i, o, 1)?,
            time_proj: candle_nn::linear(time_dim, o, vb.pp("time_proj"))?,
            norm2: candle_nn::group_norm(SD_GROUPS, o, SD_EPS, vb.pp("norm2"))?,
            conv2: conv3(vb.pp("conv2"), o, o, 1)?,
            res_conv: if i != o {
                Some(conv1x1(vb.pp("res_conv"), i, o)?)
            } else {
                None
            },
        })
    }

    fn forward(&self, x: &Tensor, t: &Tensor) -> candle_core::Result<Tensor> {
        let h = self.conv1.forward(&self.norm1.forward(x)?.silu()?)?;
        let h = h.broadcast_add(&self.time_proj.forward(t)?.unsqueeze(2)?.unsqueeze(3)?)?;
        let h = self.conv2.forward(&self.norm2.forward(&h)?.silu()?)?;
        let skip = match &self.res_conv {
            Some(c) => c.forward(x)?,
            None => x.clone(),
        };
        h + skip
    }
}

struct SdAttention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    heads: usize,
    head_dim: usize,
}

impl SdAttention {
    fn new(vb: VarBuilder, dim: usize, ctx: usize, head_dim: usize) -> candle_core::Result<Self> {
        Ok(Self {
            q: candle_nn::linear_no_bias(dim, dim, vb.pp("q_proj"))?,
            k: candle_nn::linear_no_bias(ctx, dim, vb.pp("k_proj"))?,
            v: candle_nn::linear_no_bias(ctx, dim, vb.pp("v_proj"))?,
            out: candle_nn::linear_no_bias(dim, dim, vb.pp("out_proj"))?,
            heads: dim / head_dim,
            head_dim,
        })
    }

    /// query [N, C], context [M, Cc] → [N, C].
    fn forward(&self, query: &Tensor, context: &Tensor) -> candle_core::Result<Tensor> {
        let heads = |x: Tensor| -> candle_core::Result<Tensor> {
            let n = x.dim(0)?;
            x.reshape((n, self.heads, self.head_dim))?
                .transpose(0, 1)?
                .contiguous()
        };
        let q = heads(self.q.forward(query)?)?;
        let k = heads(self.k.forward(context)?)?;
        let v = heads(self.v.forward(context)?)?;
        let att = (q.matmul(&k.t()?)? * (1.0 / (self.head_dim as f64).sqrt()))?;
        let att = candle_nn::ops::softmax_last_dim(&att)?;
        let n = query.dim(0)?;
        let y = att.matmul(&v)?.transpose(0, 1)?.reshape((n, ()))?;
        self.out.forward(&y)
    }
}

struct SdTransformer {
    norm: candle_nn::GroupNorm,
    proj_in: candle_nn::Conv2d,
    norm1: candle_nn::LayerNorm,
    self_attn: SdAttention,
    norm2: candle_nn::LayerNorm,
    cross_attn: SdAttention,
    norm3: candle_nn::LayerNorm,
    fc1: Linear,
    fc2: Linear,
    proj_out: candle_nn::Conv2d,
}

impl SdTransformer {
    fn new(vb: VarBuilder, c: usize, ctx: usize, head_dim: usize) -> candle_core::Result<Self> {
        let tb = vb.pp("transformer");
        Ok(Self {
            norm: candle_nn::group_norm(SD_GROUPS, c, SD_EPS, vb.pp("norm"))?,
            proj_in: conv1x1(vb.pp("proj_in"), c, c)?,
            norm1: candle_nn::layer_norm(c, SD_EPS, tb.pp("norm1"))?,
            self_attn: SdAttention::new(tb.pp("self_attn"), c, c, head_dim)?,
            norm2: candle_nn::layer_norm(c, SD_EPS, tb.pp("norm2"))?,
            cross_attn: SdAttention::new(tb.pp("cross_attn"), c, ctx, head_dim)?,
            norm3: candle_nn::layer_norm(c, SD_EPS, tb.pp("norm3"))?,
            fc1: candle_nn::linear(c, 4 * c, tb.pp("ff.fc1"))?,
            fc2: candle_nn::linear(4 * c, c, tb.pp("ff.fc2"))?,
            proj_out: conv1x1(vb.pp("proj_out"), c, c)?,
        })
    }

    fn forward(&self, x: &Tensor, context: &Tensor) -> candle_core::Result<Tensor> {
        let (b, c, hh, ww) = x.dims4()?;
        assert_eq!(b, 1);
        let h = self.proj_in.forward(&self.norm.forward(x)?)?;
        let tokens = h.reshape((c, hh * ww))?.t()?.contiguous()?;
        let n = self.norm1.forward(&tokens)?;
        let tokens = (&tokens + self.self_attn.forward(&n, &n)?)?;
        let tokens = (&tokens
            + self
                .cross_attn
                .forward(&self.norm2.forward(&tokens)?, context)?)?;
        let ff = self.fc2.forward(
            &self
                .fc1
                .forward(&self.norm3.forward(&tokens)?)?
                .gelu_erf()?,
        )?;
        let tokens = (tokens + ff)?;
        let h = tokens.t()?.contiguous()?.reshape((1, c, hh, ww))?;
        x + self.proj_out.forward(&h)?
    }
}

struct SdUNet {
    time_fc1: Linear,
    time_fc2: Linear,
    conv_in: candle_nn::Conv2d,
    enc: Vec<(SdResBlock, Option<SdTransformer>, Option<candle_nn::Conv2d>)>,
    mid: (SdResBlock, SdTransformer),
    dec: Vec<(SdResBlock, Option<SdTransformer>)>,
    norm_out: candle_nn::GroupNorm,
    conv_out: candle_nn::Conv2d,
}

impl SdUNet {
    fn new(vb: VarBuilder) -> candle_core::Result<Self> {
        let (in_c, base, levels, t_in, t_dim, ctx, hd) = (4, 64, 3usize, 64, 256, 768, 32);
        let mut enc = Vec::new();
        let mut prev = base;
        for level in 0..levels {
            let out = base << level;
            let rb = SdResBlock::new(vb.pp(format!("encoder_blocks.{level}")), prev, out, t_dim)?;
            let attn = if level > 0 {
                Some(SdTransformer::new(
                    vb.pp(format!("encoder_attn.{level}")),
                    out,
                    ctx,
                    hd,
                )?)
            } else {
                None
            };
            let down = if level < levels - 1 {
                Some(conv3(vb.pp(format!("downsamples.{level}")), out, out, 2)?)
            } else {
                None
            };
            enc.push((rb, attn, down));
            prev = out;
        }
        let mid = (
            SdResBlock::new(vb.pp("middle_resblock"), prev, prev, t_dim)?,
            SdTransformer::new(vb.pp("middle_attn"), prev, ctx, hd)?,
        );
        let mut dec = Vec::new();
        for (i, level) in (0..levels).rev().enumerate() {
            let out = base << level;
            let rb = SdResBlock::new(vb.pp(format!("decoder_blocks.{i}")), prev + out, out, t_dim)?;
            let attn = if level > 0 {
                Some(SdTransformer::new(
                    vb.pp(format!("decoder_attn.{i}")),
                    out,
                    ctx,
                    hd,
                )?)
            } else {
                None
            };
            dec.push((rb, attn));
            prev = out;
        }
        Ok(Self {
            time_fc1: candle_nn::linear(t_in, t_dim, vb.pp("time_mlp.fc1"))?,
            time_fc2: candle_nn::linear(t_dim, t_dim, vb.pp("time_mlp.fc2"))?,
            conv_in: conv3(vb.pp("conv_in"), in_c, base, 1)?,
            enc,
            mid,
            dec,
            norm_out: candle_nn::group_norm(SD_GROUPS, base, SD_EPS, vb.pp("norm_out"))?,
            conv_out: conv3(vb.pp("conv_out"), base, in_c, 1)?,
        })
    }

    fn forward(&self, x: &Tensor, t: &Tensor, ctx: &Tensor) -> candle_core::Result<Tensor> {
        let t = self.time_fc2.forward(&self.time_fc1.forward(t)?.silu()?)?;
        let mut x = self.conv_in.forward(x)?;
        let mut skips = Vec::new();
        for (rb, attn, down) in &self.enc {
            x = rb.forward(&x, &t)?;
            if let Some(a) = attn {
                x = a.forward(&x, ctx)?;
            }
            skips.push(x.clone());
            if let Some(d) = down {
                x = d.forward(&x)?;
            }
        }
        x = self.mid.0.forward(&x, &t)?;
        x = self.mid.1.forward(&x, ctx)?;
        for (i, (rb, attn)) in self.dec.iter().enumerate() {
            let skip = &skips[skips.len() - 1 - i];
            if i > 0 {
                let (_, _, h, w) = x.dims4()?;
                x = x.upsample_nearest2d(2 * h, 2 * w)?;
            }
            x = Tensor::cat(&[&x, skip], 1)?;
            x = rb.forward(&x, &t)?;
            if let Some(a) = attn {
                x = a.forward(&x, ctx)?;
            }
        }
        self.conv_out.forward(&self.norm_out.forward(&x)?.silu()?)
    }
}

fn bench_stable_diffusion(settings: &Settings) -> Res<Run> {
    let device = select_device();
    let t0 = Instant::now();
    let unet = SdUNet::new(synthetic_vb(Box::new(sd_rule), &device))?;
    device.synchronize()?;
    let load_s = t0.elapsed().as_secs_f64();

    let (c, res) = (4usize, 32usize);
    let n = c * res * res;
    let latent = Tensor::from_vec(wave(n, 0.01, false), (1, c, res, res), &device)?;
    let target = wave(n, 0.007, true);
    let temb = Tensor::from_vec(wave(64, 0.005, false), (1, 64), &device)?;
    let ctx = (Tensor::from_vec(wave(77 * 768, 0.003, true), (77, 768), &device)? * 0.1)?;
    let (compile_s, output, inference, latency) = time_phases(
        settings,
        &device,
        || unet.forward(&latent, &temb, &ctx),
        || unet.forward(&latent, &temb, &ctx),
    )?;
    let values: Vec<f32> = output.flatten_all()?.to_vec1()?;
    let loss = mean_square(&values, Some(&target));
    Ok(Run {
        model: "StableDiffusion",
        output,
        loss,
        load_s,
        compile_s,
        inference,
        latency,
        notes: serde_json::json!(
            "conditioned SD U-Net (SDUNetConfig::small), batch 1, 32x32 latent; MSE vs fixed noise target"
        ),
    })
}

// ── ResNet-50 (torchvision layout, folded identity BN) ────────────────────

fn resnet_rule(name: &str, _dims: &[usize]) -> ParamInit {
    let amp = INIT_AMPLITUDE * 0.5;
    let folded_bn =
        name.starts_with("bn") || name.contains(".bn") || name.contains(".downsample.1.");
    if folded_bn {
        // PyTorch replaces BN by an identity scale plus a zero bias. Candle's
        // eval BN computes (x - mean) / sqrt(var + eps) * w + b, so a running
        // variance of 1 - eps makes it the exact identity.
        return ParamInit::Const(if name.ends_with("running_var") {
            (1.0 - 1e-5) as f32
        } else if name.ends_with(".weight") {
            1.0
        } else {
            0.0
        });
    }
    if name == "fc.weight" {
        ParamInit::Transposed(name.to_string(), amp)
    } else {
        ParamInit::Seeded(name.to_string(), amp)
    }
}

fn bench_resnet(settings: &Settings) -> Res<Run> {
    use candle_transformers::models::resnet;
    let device = select_device();
    let batch = 4usize;
    let t0 = Instant::now();
    let model = resnet::resnet50(1000, synthetic_vb(Box::new(resnet_rule), &device))?;
    device.synchronize()?;
    let load_s = t0.elapsed().as_secs_f64();

    let images = Tensor::from_vec(
        wave(batch * 3 * 224 * 224, 0.001, false),
        (batch, 3, 224, 224),
        &device,
    )?;
    let lat_img = Tensor::zeros((1, 3, 224, 224), DType::F32, &device)?;
    let (compile_s, output, inference, latency) = time_phases(
        settings,
        &device,
        || model.forward(&images),
        || model.forward(&lat_img),
    )?;
    let logits: Vec<f32> = output.flatten_all()?.to_vec1()?;
    let labels: Vec<usize> = (0..batch).map(|b| b % 1000).collect();
    let loss = cross_entropy(&logits, 1000, &labels);
    Ok(Run {
        model: "ResNet-50",
        output,
        loss,
        load_s,
        compile_s,
        inference,
        latency,
        notes: serde_json::json!("candle-transformers resnet50; BN folded to identity (eval)"),
    })
}

// ── Whisper-tiny encoder (HF WhisperEncoder layout) ───────────────────────

const WHISPER_TRANSPOSED: [&str; 6] = [
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "out_proj.weight",
    "fc1.weight",
    "fc2.weight",
];

fn whisper_rule(name: &str, _dims: &[usize]) -> ParamInit {
    if WHISPER_TRANSPOSED.iter().any(|s| name.ends_with(s)) {
        ParamInit::Transposed(name.to_string(), INIT_AMPLITUDE)
    } else {
        ParamInit::Seeded(name.to_string(), INIT_AMPLITUDE)
    }
}

struct WhisperLayer {
    attn_norm: candle_nn::LayerNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    ffn_norm: candle_nn::LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

struct WhisperEncoder {
    conv1: candle_nn::Conv1d,
    conv2: candle_nn::Conv1d,
    positions: Tensor,
    layers: Vec<WhisperLayer>,
    norm: candle_nn::LayerNorm,
    heads: usize,
}

impl WhisperEncoder {
    fn new(vb: VarBuilder) -> candle_core::Result<Self> {
        let (mels, d, ffn, layers, heads, ctx) = (80, 384, 1536, 4, 6, 1500);
        let c1 = Conv1dConfig {
            padding: 1,
            ..Default::default()
        };
        let c2 = Conv1dConfig {
            padding: 1,
            stride: 2,
            ..Default::default()
        };
        let mut ls = Vec::new();
        for i in 0..layers {
            let l = vb.pp(format!("layers.{i}"));
            let a = l.pp("self_attn");
            ls.push(WhisperLayer {
                attn_norm: candle_nn::layer_norm(d, 1e-5, l.pp("self_attn_layer_norm"))?,
                q: candle_nn::linear(d, d, a.pp("q_proj"))?,
                k: candle_nn::linear_no_bias(d, d, a.pp("k_proj"))?,
                v: candle_nn::linear(d, d, a.pp("v_proj"))?,
                out: candle_nn::linear(d, d, a.pp("out_proj"))?,
                ffn_norm: candle_nn::layer_norm(d, 1e-5, l.pp("final_layer_norm"))?,
                fc1: candle_nn::linear(d, ffn, l.pp("fc1"))?,
                fc2: candle_nn::linear(ffn, d, l.pp("fc2"))?,
            });
        }
        Ok(Self {
            conv1: candle_nn::conv1d(mels, d, 3, c1, vb.pp("conv1"))?,
            conv2: candle_nn::conv1d(d, d, 3, c2, vb.pp("conv2"))?,
            positions: vb.get((ctx, d), "embed_positions.weight")?,
            layers: ls,
            norm: candle_nn::layer_norm(d, 1e-5, vb.pp("layer_norm"))?,
            heads,
        })
    }

    fn forward(&self, mel: &Tensor) -> candle_core::Result<Tensor> {
        let x = self.conv1.forward(mel)?.gelu_erf()?;
        let x = self.conv2.forward(&x)?.gelu_erf()?;
        let mut x = x.transpose(1, 2)?.broadcast_add(&self.positions)?;
        let (b, t, d) = x.dims3()?;
        let hd = d / self.heads;
        let scale = 1.0 / (hd as f64).sqrt();
        for l in &self.layers {
            let h = l.attn_norm.forward(&x)?;
            let split = |p: &Linear| -> candle_core::Result<Tensor> {
                p.forward(&h)?
                    .reshape((b, t, self.heads, hd))?
                    .transpose(1, 2)?
                    .contiguous()
            };
            let (q, k, v) = (split(&l.q)?, split(&l.k)?, split(&l.v)?);
            let att = candle_nn::ops::softmax_last_dim(&(q.matmul(&k.t()?)? * scale)?)?;
            let y = att.matmul(&v)?.transpose(1, 2)?.reshape((b, t, d))?;
            x = (x + l.out.forward(&y)?)?;
            let h = l.ffn_norm.forward(&x)?;
            x = (&x + l.fc2.forward(&l.fc1.forward(&h)?.gelu_erf()?)?)?;
        }
        self.norm.forward(&x)
    }
}

fn bench_whisper(settings: &Settings) -> Res<Run> {
    let device = select_device();
    let t0 = Instant::now();
    let encoder = WhisperEncoder::new(synthetic_vb(Box::new(whisper_rule), &device))?;
    device.synchronize()?;
    let load_s = t0.elapsed().as_secs_f64();

    let mel = Tensor::from_vec(wave(80 * 3000, 0.001, false), (1, 80, 3000), &device)?;
    let (compile_s, output, inference, latency) = time_phases(
        settings,
        &device,
        || encoder.forward(&mel),
        || encoder.forward(&mel),
    )?;
    let values: Vec<f32> = output.flatten_all()?.to_vec1()?;
    let loss = mean_square(&values, None);
    Ok(Run {
        model: "Whisper-tiny",
        output,
        loss,
        load_s,
        compile_s,
        inference,
        latency,
        notes: serde_json::json!("Whisper-tiny encoder only (last_hidden_state); loss = mean(h^2)"),
    })
}

fn main() -> Res<()> {
    let model_name = std::env::args().nth(1).unwrap_or("SmolLM2-135M".into());
    let all_models = [
        "SmolLM2-135M",
        "StableDiffusion",
        "ResNet-50",
        "Whisper-tiny",
    ];
    let Some(&model) = all_models.iter().find(|m| **m == model_name) else {
        eprintln!(
            "Unknown model: {model_name}. Available: {}",
            all_models.join(", ")
        );
        std::process::exit(1);
    };
    if std::env::var("INFERENA_DRY_RUN").as_deref() == Ok("1") {
        eprintln!("[candle] dry-run OK: {model}");
        return Ok(());
    }
    let settings = Settings::from_env();
    let run = match model {
        "SmolLM2-135M" => bench_smollm2(&settings, model)?,
        "StableDiffusion" => bench_stable_diffusion(&settings)?,
        "ResNet-50" => bench_resnet(&settings)?,
        "Whisper-tiny" => bench_whisper(&settings)?,
        _ => unreachable!(),
    };
    let device = run.output.device().clone();
    emit(&device, &settings, run)
}
