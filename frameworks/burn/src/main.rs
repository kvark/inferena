//! Burn framework benchmark runner for inferena.
//!
//! Runs the same SmolLM2 workload as `frameworks/pytorch/bench.py`: the HF
//! Llama architecture (RMSNorm, RoPE, grouped-query attention, SwiGLU, tied
//! embeddings) with the pinned checkpoint from `models/<name>/model.safetensors`
//! (bf16, upcast exactly to f32), batch 1, `input_ids = arange(128)`, labels
//! shifted by one, mean cross-entropy over all positions. Training is one
//! forward + loss + backward without an optimizer update, and the per-parameter
//! gradient norms are keyed by the HF parameter names.
//!
//! The model is written against Burn's tensor API (wgpu backend, f32).

use burn::prelude::*;
use burn::tensor::TensorData;
use burn::tensor::activation::{log_softmax, silu, softmax};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

const PROTOCOL: &str = "inferena-burn-v1";

// ── Weights ───────────────────────────────────────────────────────────────

/// Minimal safetensors reader: name -> (shape, f32 values).
fn read_safetensors(path: &std::path::Path) -> BTreeMap<String, (Vec<usize>, Vec<f32>)> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + header_len]).unwrap();
    let data = &bytes[8 + header_len..];
    let mut out = BTreeMap::new();
    for (name, meta) in header.as_object().unwrap() {
        if name == "__metadata__" {
            continue;
        }
        let shape: Vec<usize> = meta["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let off = &meta["data_offsets"];
        let raw = &data[off[0].as_u64().unwrap() as usize..off[1].as_u64().unwrap() as usize];
        let values: Vec<f32> = match meta["dtype"].as_str().unwrap() {
            "BF16" => raw
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect(),
            "F32" => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            other => panic!("{name}: unsupported safetensors dtype {other}"),
        };
        out.insert(name.clone(), (shape, values));
    }
    out
}

fn model_dir(model_name: &str) -> PathBuf {
    let exe = std::env::current_exe().unwrap_or_default();
    let mut root = exe
        .parent()
        .unwrap_or(std::path::Path::new("."))
        .to_path_buf();
    loop {
        let p = root.join("models").join(model_name);
        if p.join("config.json").exists() {
            return p;
        }
        if !root.pop() {
            break;
        }
    }
    let p = PathBuf::from("../../models").join(model_name);
    if !p.join("config.json").exists() {
        eprintln!(
            "[burn] prepare local weights first: python scripts/prepare_models.py {model_name}"
        );
        std::process::exit(1);
    }
    p
}

// ── Model ─────────────────────────────────────────────────────────────────

#[derive(Clone)]
struct Layer {
    input_norm: Tensor<1>,
    q: Tensor<2>,
    k: Tensor<2>,
    v: Tensor<2>,
    o: Tensor<2>,
    post_norm: Tensor<1>,
    gate: Tensor<2>,
    up: Tensor<2>,
    down: Tensor<2>,
}

#[derive(Clone)]
struct Llama {
    embed: Tensor<2>,
    layers: Vec<Layer>,
    norm: Tensor<1>,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eps: f64,
    theta: f64,
}

impl Llama {
    fn load(dir: &std::path::Path, cfg: &serde_json::Value, device: &Device) -> Self {
        if !cfg["rope_scaling"].is_null() || cfg["rope_interleaved"].as_bool() == Some(true) {
            panic!("rope_scaling / interleaved RoPE not implemented");
        }
        if cfg["tie_word_embeddings"].as_bool() != Some(true) {
            panic!("only tied-embedding SmolLM2 checkpoints are implemented");
        }
        let mut w = read_safetensors(&dir.join("model.safetensors"));
        let mut take = |name: String| -> (Vec<usize>, Vec<f32>) {
            w.remove(&name)
                .unwrap_or_else(|| panic!("missing tensor {name}"))
        };
        let mut mat = |name: String| -> Tensor<2> {
            let (s, v) = take(name);
            Tensor::from_data(TensorData::new(v, [s[0], s[1]]), device).require_grad()
        };
        let u = |k: &str| cfg[k].as_u64().unwrap() as usize;
        let embed = mat("model.embed_tokens.weight".into());
        let mut layers = Vec::new();
        let mut vecs = Vec::new();
        for i in 0..u("num_hidden_layers") {
            let p = format!("model.layers.{i}");
            layers.push(Layer {
                input_norm: Tensor::empty([0], device),
                q: mat(format!("{p}.self_attn.q_proj.weight")),
                k: mat(format!("{p}.self_attn.k_proj.weight")),
                v: mat(format!("{p}.self_attn.v_proj.weight")),
                o: mat(format!("{p}.self_attn.o_proj.weight")),
                post_norm: Tensor::empty([0], device),
                gate: mat(format!("{p}.mlp.gate_proj.weight")),
                up: mat(format!("{p}.mlp.up_proj.weight")),
                down: mat(format!("{p}.mlp.down_proj.weight")),
            });
            vecs.push((
                format!("{p}.input_layernorm.weight"),
                format!("{p}.post_attention_layernorm.weight"),
            ));
        }
        let mut vec1 = |name: String| -> Tensor<1> {
            let (s, v) = take(name);
            Tensor::from_data(TensorData::new(v, [s[0]]), device).require_grad()
        };
        for (layer, (a, b)) in layers.iter_mut().zip(vecs) {
            layer.input_norm = vec1(a);
            layer.post_norm = vec1(b);
        }
        let norm = vec1("model.norm.weight".into());
        Llama {
            embed,
            layers,
            norm,
            heads: u("num_attention_heads"),
            kv_heads: u("num_key_value_heads"),
            head_dim: u("hidden_size") / u("num_attention_heads"),
            eps: cfg["rms_norm_eps"].as_f64().unwrap(),
            theta: cfg["rope_theta"].as_f64().unwrap(),
        }
    }

    /// Canonical (HF) name and tensor of every trainable parameter.
    fn parameters(&self) -> Vec<(String, ParamRef<'_>)> {
        let mut out = vec![(
            "model.embed_tokens.weight".to_string(),
            ParamRef::M(&self.embed),
        )];
        for (i, l) in self.layers.iter().enumerate() {
            let p = format!("model.layers.{i}");
            out.push((
                format!("{p}.input_layernorm.weight"),
                ParamRef::V(&l.input_norm),
            ));
            out.push((format!("{p}.self_attn.q_proj.weight"), ParamRef::M(&l.q)));
            out.push((format!("{p}.self_attn.k_proj.weight"), ParamRef::M(&l.k)));
            out.push((format!("{p}.self_attn.v_proj.weight"), ParamRef::M(&l.v)));
            out.push((format!("{p}.self_attn.o_proj.weight"), ParamRef::M(&l.o)));
            out.push((
                format!("{p}.post_attention_layernorm.weight"),
                ParamRef::V(&l.post_norm),
            ));
            out.push((format!("{p}.mlp.gate_proj.weight"), ParamRef::M(&l.gate)));
            out.push((format!("{p}.mlp.up_proj.weight"), ParamRef::M(&l.up)));
            out.push((format!("{p}.mlp.down_proj.weight"), ParamRef::M(&l.down)));
        }
        out.push(("model.norm.weight".to_string(), ParamRef::V(&self.norm)));
        out
    }

    /// Same weights without autodiff tracking, for the inference phases.
    fn inner(&self) -> Self {
        let layers = self
            .layers
            .iter()
            .map(|l| Layer {
                input_norm: l.input_norm.clone().inner(),
                q: l.q.clone().inner(),
                k: l.k.clone().inner(),
                v: l.v.clone().inner(),
                o: l.o.clone().inner(),
                post_norm: l.post_norm.clone().inner(),
                gate: l.gate.clone().inner(),
                up: l.up.clone().inner(),
                down: l.down.clone().inner(),
            })
            .collect();
        Llama {
            embed: self.embed.clone().inner(),
            layers,
            norm: self.norm.clone().inner(),
            ..*self
        }
    }

    /// HF default RoPE tables, [t, head_dim] (frequencies duplicated across halves).
    fn rope_tables(&self, t: usize, device: &Device) -> (Tensor<2>, Tensor<2>) {
        let hd = self.head_dim;
        let theta = self.theta as f32;
        let inv: Vec<f32> = (0..hd / 2)
            .map(|i| 1.0 / theta.powf((2 * i) as f32 / hd as f32))
            .collect();
        let mut cos = Vec::with_capacity(t * hd);
        let mut sin = Vec::with_capacity(t * hd);
        for p in 0..t {
            for j in 0..hd {
                let f = p as f32 * inv[j % (hd / 2)];
                cos.push(f.cos());
                sin.push(f.sin());
            }
        }
        (
            Tensor::from_data(TensorData::new(cos, [t, hd]), device),
            Tensor::from_data(TensorData::new(sin, [t, hd]), device),
        )
    }

    /// Stateless forward, batch 1: ids [t] -> logits [t, vocab].
    fn forward(
        &self,
        ids: Tensor<1, Int>,
        rope: &(Tensor<2>, Tensor<2>),
        mask: Option<&Tensor<3>>,
    ) -> Tensor<2> {
        let t = ids.dims()[0];
        let (h, kvh, hd) = (self.heads, self.kv_heads, self.head_dim);
        let eps = self.eps;
        let rms = |x: Tensor<2>, w: &Tensor<1>| -> Tensor<2> {
            let inv = x
                .clone()
                .square()
                .mean_dim(1)
                .add_scalar(eps)
                .sqrt()
                .recip();
            x * inv * w.clone().unsqueeze::<2>()
        };
        let lin = |x: Tensor<2>, w: &Tensor<2>| x.matmul(w.clone().transpose());
        let cos = rope.0.clone().unsqueeze::<3>();
        let sin = rope.1.clone().unsqueeze::<3>();
        let rotate = |x: Tensor<3>| -> Tensor<3> {
            let x1 = x.clone().narrow(2, 0, hd / 2);
            let x2 = x.clone().narrow(2, hd / 2, hd / 2);
            let rotated = Tensor::cat(vec![x2.neg(), x1], 2);
            x * cos.clone() + rotated * sin.clone()
        };
        let heads = |x: Tensor<2>, n: usize| x.reshape([t, n, hd]).swap_dims(0, 1);
        let rep = h / kvh;
        let expand = |x: Tensor<3>| -> Tensor<3> {
            if rep == 1 {
                x
            } else {
                x.unsqueeze_dim::<4>(1)
                    .expand([kvh, rep, t, hd])
                    .reshape([h, t, hd])
            }
        };
        let scale = 1.0 / (hd as f64).sqrt();

        let mut x = burn::tensor::module::embedding(self.embed.clone(), ids.unsqueeze::<2>())
            .reshape([t, h * hd]);
        for l in &self.layers {
            let r = rms(x.clone(), &l.input_norm);
            let q = rotate(heads(lin(r.clone(), &l.q), h));
            let k = expand(rotate(heads(lin(r.clone(), &l.k), kvh)));
            let v = expand(heads(lin(r, &l.v), kvh));
            let mut scores = q.matmul(k.swap_dims(1, 2)).mul_scalar(scale);
            if let Some(m) = mask {
                scores = scores + m.clone();
            }
            let y = softmax(scores, 2)
                .matmul(v)
                .swap_dims(0, 1)
                .reshape([t, h * hd]);
            x = x + lin(y, &l.o);
            let r = rms(x.clone(), &l.post_norm);
            let ff = silu(lin(r.clone(), &l.gate)) * lin(r, &l.up);
            x = x + lin(ff, &l.down);
        }
        rms(x, &self.norm).matmul(self.embed.clone().transpose())
    }
}

enum ParamRef<'a> {
    M(&'a Tensor<2>),
    V(&'a Tensor<1>),
}

fn causal_mask(t: usize, device: &Device) -> Option<Tensor<3>> {
    (t > 1).then(|| {
        let m: Vec<f32> = (0..t)
            .flat_map(|i| (0..t).map(move |j| if j > i { -1e9f32 } else { 0.0 }))
            .collect();
        Tensor::from_data(TensorData::new(m, [1, t, t]), device)
    })
}

fn int_tensor(values: Vec<i64>, device: &Device) -> Tensor<1, Int> {
    let n = values.len();
    Tensor::from_data(TensorData::new(values, [n]), device)
}

// ── Measurement (mirrors the PyTorch runner's `_measure_call`) ────────────

struct Settings {
    warmup_runs: usize,
    measurement_runs: usize,
    warmup_seconds: f64,
    training_requested: bool,
    strict: bool,
}

struct Measured {
    compile_s: f64,
    samples: Vec<f64>,
    warmup: serde_json::Value,
}

fn measure<T>(settings: &Settings, device: &Device, mut f: impl FnMut() -> T) -> (T, Measured) {
    let sync = || device.sync().expect("device sync failed");
    let t0 = Instant::now();
    f();
    sync();
    let compile_s = t0.elapsed().as_secs_f64();
    let start = Instant::now();
    let mut runs = 0;
    while runs < settings.warmup_runs || start.elapsed().as_secs_f64() < settings.warmup_seconds {
        f();
        sync();
        runs += 1;
    }
    let warmup = serde_json::json!({"runs": runs, "seconds": start.elapsed().as_secs_f64()});
    let mut samples = Vec::new();
    let mut last = None;
    for _ in 0..settings.measurement_runs {
        sync();
        let t = Instant::now();
        last = Some(f());
        sync();
        samples.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    (
        last.unwrap(),
        Measured {
            compile_s,
            samples,
            warmup,
        },
    )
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
    s[lo] * (1.0 - (pos - lo as f64)) + s[hi] * (pos - lo as f64)
}

fn summary(m: Option<&Measured>) -> serde_json::Value {
    let Some(m) = m else {
        return serde_json::Value::Null;
    };
    let s = &m.samples;
    serde_json::json!({
        "median": quantile(s, 0.5),
        "p25": quantile(s, 0.25),
        "p75": quantile(s, 0.75),
        "min": s.iter().cloned().fold(f64::INFINITY, f64::min),
        "max": s.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
    })
}

fn round(v: f64, digits: i32) -> f64 {
    let p = 10f64.powi(digits);
    (v * p).round() / p
}

fn cross_entropy(logits: &[f32], classes: usize, labels: &[i64]) -> f64 {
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
        total += lse - row[label as usize] as f64;
    }
    total / labels.len() as f64
}

fn gpu_name() -> String {
    if let Ok(out) = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=name", "--format=csv,noheader", "-i", "0"])
        .output()
    {
        let name = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if out.status.success() && !name.is_empty() {
            return name;
        }
    }
    "wgpu".to_string()
}

fn main() {
    let model_name = std::env::args().nth(1).unwrap_or("SmolLM2-135M".into());
    if !model_name.starts_with("SmolLM2-") {
        eprintln!(
            "[burn] {model_name}: unsupported model (only the SmolLM2 family is implemented)"
        );
        std::process::exit(1);
    }
    if std::env::var("INFERENA_DRY_RUN").as_deref() == Ok("1") {
        eprintln!("[burn] dry-run OK: {model_name}");
        return;
    }
    let num = |key: &str, default: usize| {
        std::env::var(key)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let settings = Settings {
        warmup_runs: num("INFERENA_WARMUP_RUNS", 5),
        measurement_runs: num("INFERENA_MEASUREMENT_RUNS", 20).max(1),
        warmup_seconds: std::env::var("INFERENA_WARMUP_SECONDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10.0),
        training_requested: std::env::var("INFERENA_INFERENCE_ONLY").as_deref() != Ok("1"),
        strict: std::env::var("INFERENA_STRICT").as_deref() == Ok("1"),
    };

    let dir = model_dir(&model_name);
    let cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let vocab = cfg["vocab_size"].as_u64().unwrap() as usize;
    let seq_len = 128usize;

    let device = Device::wgpu(DeviceKind::DefaultDevice).autodiff();
    let plain = device.clone().inner();
    eprintln!("[burn] device: {device:?}");

    let t0 = Instant::now();
    let model = Llama::load(&dir, &cfg, &device);
    let infer_model = model.inner();
    device.sync().unwrap();
    let load_s = t0.elapsed().as_secs_f64();
    eprintln!("[burn] loaded weights in {load_s:.2}s");

    let ids: Vec<i64> = (0..seq_len as i64).collect();
    let labels: Vec<i64> = (1..=seq_len as i64).map(|i| i % vocab as i64).collect();

    // --- Inference: full-sequence logits, no autodiff ---
    let rope = infer_model.rope_tables(seq_len, &plain);
    let mask = causal_mask(seq_len, &plain);
    let ids_plain = int_tensor(ids.clone(), &plain);
    let (logits, inference) = measure(&settings, &plain, || {
        infer_model.forward(ids_plain.clone(), &rope, mask.as_ref())
    });
    let flat: Vec<f32> = logits.into_data().to_vec().unwrap();
    let loss = cross_entropy(&flat, vocab, &labels);
    eprintln!(
        "[burn] inference median {:.3} ms, loss {loss:.6}",
        quantile(&inference.samples, 0.5)
    );

    // --- Latency: one-token stateless forward ---
    let rope1 = infer_model.rope_tables(1, &plain);
    let lat_ids = int_tensor(vec![0], &plain);
    let (_, latency) = measure(&settings, &plain, || {
        infer_model.forward(lat_ids.clone(), &rope1, None)
    });
    eprintln!(
        "[burn] latency median {:.3} ms",
        quantile(&latency.samples, 0.5)
    );

    // --- Training: forward + f32 loss + backward, no optimizer update ---
    let mut training = None;
    let mut grad_norm = None;
    let mut gradient_norms = BTreeMap::new();
    let mut train_loss = None;
    if settings.training_requested {
        let rope_t = model.rope_tables(seq_len, &device);
        let mask_t = causal_mask(seq_len, &device);
        let ids_t = int_tensor(ids.clone(), &device);
        let labels_t = int_tensor(labels.clone(), &device);
        let step = || {
            let logits = model.forward(ids_t.clone(), &rope_t, mask_t.as_ref());
            let nll = log_softmax(logits, 1).gather(1, labels_t.clone().unsqueeze_dim::<2>(1));
            let loss = nll.neg().mean();
            let grads = loss.backward();
            (loss, grads)
        };
        let ((loss_t, grads), measured) = measure(&settings, &device, step);
        train_loss = Some(loss_t.inner().into_scalar::<f32>() as f64);
        let mut total = 0.0f64;
        for (name, p) in model.parameters() {
            let sq = match p {
                ParamRef::M(t) => t.grad(&grads).map(|g| g.square().sum()),
                ParamRef::V(t) => t.grad(&grads).map(|g| g.square().sum()),
            }
            .unwrap_or_else(|| panic!("no gradient for {name}"));
            let sq = sq.into_scalar::<f32>() as f64;
            total += sq;
            gradient_norms.insert(name, round(sq.sqrt(), 9));
        }
        grad_norm = Some(round(total.sqrt(), 6));
        eprintln!(
            "[burn] training median {:.3} ms, loss {:.6}, grad_norm {:.6}",
            quantile(&measured.samples, 0.5),
            train_loss.unwrap(),
            total.sqrt()
        );
        training = Some(measured);
    }

    let mut hasher = Sha256::new();
    for &v in &flat {
        hasher.update(v.to_le_bytes());
    }
    let n = flat.len();
    let sample: Vec<f64> = (0..256)
        .map(|i| round(flat[i * (n - 1) / 255] as f64, 6))
        .collect();
    let (inf, lat, tr) = (
        summary(Some(&inference)),
        summary(Some(&latency)),
        summary(training.as_ref()),
    );
    let ms = |s: &serde_json::Value| s["median"].as_f64().map(|v| round(v, 3));
    let compile_s =
        inference.compile_s + latency.compile_s + training.as_ref().map_or(0.0, |m| m.compile_s);
    let result = serde_json::json!({
        "framework": "burn",
        "framework_rev": std::env::var("FRAMEWORK_REV").unwrap_or_default(),
        "model": model_name,
        "device": "wgpu",
        "gpu_name": gpu_name(),
        "backend": format!("wgpu ({})", std::env::var("WGPU_BACKEND").unwrap_or_else(|_| "auto".into())),
        "protocol": {
            "name": PROTOCOL,
            "training_requested": settings.training_requested,
            "training_supported": true,
            "training_scope": if settings.training_requested {
                serde_json::json!("forward + f32 loss + backward; no optimizer update")
            } else {
                serde_json::Value::Null
            },
            "warmup_runs": settings.warmup_runs,
            "warmup_seconds": settings.warmup_seconds,
            "warmup": {
                "inference": inference.warmup,
                "latency": latency.warmup,
                "training": training.as_ref().map(|m| m.warmup.clone()),
            },
            "measurement_runs": settings.measurement_runs,
            "statistic": "median",
            "timing_scope": "synchronized host wall time; resident inputs; no readback",
            "compile_scope": "first (cold) call of each requested phase: shader compilation and autotuning",
            "attention": "matmul + softmax (explicit causal mask)",
            "graph": "HF Llama stateless forward; full-sequence logits",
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
            "compile_s": round(compile_s, 3),
            "inference_ms": ms(&inf),
            "latency_ms": ms(&lat),
            "training_ms": ms(&tr),
        },
        "timing_samples_ms": {
            "inference": inference.samples,
            "latency": latency.samples,
            "training": training.as_ref().map(|m| m.samples.clone()),
        },
        "timing_summary_ms": {"inference": inf, "latency": lat, "training": tr},
        "outputs": {
            "logits_hash": format!("sha256:{}", hex::encode(hasher.finalize())),
            "output_shape": [1, seq_len, vocab],
            "logits_sample": sample,
            "loss": round(loss, 6),
            "training_loss": train_loss.map(|l| round(l, 6)),
            "grad_norm": grad_norm,
            "gradient_norms": gradient_norms,
        },
        "load_s": round(load_s, 3),
        "workload_metrics": {
            "prefill_ms": ms(&inf),
            "prefill_tokens": seq_len,
            "stateless_one_token_ms": ms(&lat),
            "has_kv_cache": false,
            "decode_ms": null,
        },
    });
    println!("{}", serde_json::to_string(&result).unwrap());
}
