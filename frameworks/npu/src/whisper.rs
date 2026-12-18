//! Whisper-tiny's encoder (HF `WhisperEncoder`), the workload as the PyTorch
//! runner defines it: the shared `name-index-uniform-v1` synthetic
//! parameters, a 30 s spectrogram of `sin(0.001 i)`, `last_hidden_state` as
//! the output and `mean(h²)` as the loss. Matrices are rounded to bf16, the
//! only weights npu's NPU products take; vectors stay f32.

use npu::{Bf16, DType, Graph, NodeId, Session, TensorType};

pub const SYNTHETIC_PARAMETER_INIT: &str = "name-index-uniform-v1";
/// Uniform variance is amplitude²/3; `_INIT_AMPLITUDE` of the PyTorch runner.
const INIT_AMPLITUDE: f32 = 0.024494898;

const MELS: usize = 80;
const MEL_FRAMES: usize = 3000;
pub const FRAMES: usize = 1500;
pub const WIDTH: usize = 384;
const FFN: usize = 1536;
const LAYERS: usize = 4;
const HEADS: usize = 6;
const KERNEL: usize = 3;
const EPS: f32 = 1e-5;

/// The values of parameter `name`, bit for bit those of the PyTorch
/// runner's `_parameter_values`, in the order it generates them.
fn parameter_values(name: &str, count: usize) -> Vec<f32> {
    let mut seed: u32 = 0;
    for b in name.bytes() {
        seed = seed.wrapping_mul(31).wrapping_add(b as u32);
    }
    (0..count)
        .map(|i| {
            let mut v = (i as u32) ^ seed;
            v = (v ^ (v >> 16)).wrapping_mul(0x7FEB352D);
            v = (v ^ (v >> 15)).wrapping_mul(0x846CA68B);
            v ^= v >> 16;
            ((v >> 8) as f32 * (1.0f32 / 8388608.0) - 1.0) * INIT_AMPLITUDE
        })
        .collect()
}

/// How a parameter's stored values follow from the generated ones.
enum Layout {
    /// As generated: vectors and the position table.
    Generated,
    /// A linear layer's `[out, in]`, generated `[in, out]`
    /// (`_transposed_init`).
    Transposed { outputs: usize, inputs: usize },
    /// A convolution's `[out, kernel, in]` for `im2col` windows, generated
    /// in PyTorch's `[out, in, kernel]`.
    Windows { outputs: usize, channels: usize },
}

struct Parameter {
    name: String,
    count: usize,
    dtype: DType,
    layout: Layout,
}

/// How to fill the encoder's parameters, see [`encoder`].
pub struct Parameters(Vec<Parameter>);

/// The encoder's graph, from the spectrogram `[3000 frames, 80 bands]` to
/// `last_hidden_state [1500, 384]`, and its parameters.
pub fn encoder() -> (Graph, Parameters) {
    {
        let mut b = Builder {
            g: Graph::new(),
            parameters: Vec::new(),
        };
        let mel = b.g.input("mel", TensorType::f32(&[MEL_FRAMES, MELS]));
        let x = b.conv(mel, "conv1", 1);
        let x = b.g.gelu(x);
        let x = b.conv(x, "conv2", 2);
        let x = b.g.gelu(x);
        let positions = b.parameter(
            "embed_positions.weight",
            &[FRAMES, WIDTH],
            DType::F32,
            Layout::Generated,
        );
        let mut x = b.g.add(x, positions);
        for layer in 0..LAYERS {
            let p = format!("layers.{layer}.");
            let h = b.norm(x, &format!("{p}self_attn_layer_norm"));
            let q = b.linear(h, &format!("{p}self_attn.q_proj"), WIDTH, true);
            let k = b.linear(h, &format!("{p}self_attn.k_proj"), WIDTH, false);
            let v = b.linear(h, &format!("{p}self_attn.v_proj"), WIDTH, true);
            let [q, k, v] = [q, k, v].map(|t| b.g.reshape(t, &[FRAMES, HEADS, WIDTH / HEADS]));
            // Scores scaled by 1/sqrt(64), as HF's `scaling` of the queries.
            let a = b.g.full_attention(q, k, v);
            let a = b.g.reshape(a, &[FRAMES, WIDTH]);
            let o = b.linear(a, &format!("{p}self_attn.out_proj"), WIDTH, true);
            x = b.g.add(x, o);
            let h = b.norm(x, &format!("{p}final_layer_norm"));
            let h = b.linear(h, &format!("{p}fc1"), FFN, true);
            let h = b.g.gelu(h);
            let h = b.linear(h, &format!("{p}fc2"), WIDTH, true);
            x = b.g.add(x, h);
        }
        let x = b.norm(x, "layer_norm");
        b.g.set_outputs(&[x]);
        (b.g, Parameters(b.parameters))
    }
}

impl Parameters {
    /// Sets every parameter of the session, the encoder's graph as its
    /// first entry, and that entry's spectrogram.
    pub fn bind(&self, session: &mut Session) {
        for p in &self.0 {
            let generated = parameter_values(&p.name, p.count);
            let values = match p.layout {
                Layout::Generated => generated,
                Layout::Transposed { outputs, inputs } => {
                    let mut stored = vec![0.0; p.count];
                    for i in 0..inputs {
                        for o in 0..outputs {
                            stored[o * inputs + i] = generated[i * outputs + o];
                        }
                    }
                    stored
                }
                Layout::Windows { outputs, channels } => {
                    let mut stored = vec![0.0; p.count];
                    for o in 0..outputs {
                        for c in 0..channels {
                            for k in 0..KERNEL {
                                stored[(o * KERNEL + k) * channels + c] =
                                    generated[(o * channels + c) * KERNEL + k];
                            }
                        }
                    }
                    stored
                }
            };
            match p.dtype {
                DType::BF16 => {
                    let values: Vec<Bf16> = values.into_iter().map(Bf16::from_f32).collect();
                    session.set(&p.name, &values);
                }
                _ => session.set(&p.name, &values),
            }
        }
        session.set("mel", &spectrogram());
    }
}

/// `torch.tensor([i * 0.001 for i in range(80 * 3000)]).sin()` as PyTorch's
/// `(1, 80, 3000)` input features, transposed to frames by bands.
fn spectrogram() -> Vec<f32> {
    let mut mel = vec![0.0; MELS * MEL_FRAMES];
    for band in 0..MELS {
        for frame in 0..MEL_FRAMES {
            let i = band * MEL_FRAMES + frame;
            mel[frame * MELS + band] = ((i as f64 * 0.001) as f32).sin();
        }
    }
    mel
}

struct Builder {
    g: Graph,
    parameters: Vec<Parameter>,
}

impl Builder {
    fn parameter(&mut self, name: &str, shape: &[usize], dtype: DType, layout: Layout) -> NodeId {
        self.parameters.push(Parameter {
            name: name.to_string(),
            count: shape.iter().product(),
            dtype,
            layout,
        });
        self.g.parameter(name, TensorType::new(shape, dtype))
    }

    fn vector(&mut self, name: &str, len: usize) -> NodeId {
        self.parameter(name, &[len], DType::F32, Layout::Generated)
    }

    fn bias(&mut self, y: NodeId, name: &str, outputs: usize) -> NodeId {
        let b = self.vector(&format!("{name}.bias"), outputs);
        self.g.add_bias(y, b)
    }

    /// `x W^T + b` of a linear layer with `[out, in]` weights.
    fn linear(&mut self, x: NodeId, name: &str, outputs: usize, bias: bool) -> NodeId {
        let inputs = *self.g.node(x).ty.shape.last().unwrap();
        let layout = Layout::Transposed { outputs, inputs };
        let w = self.parameter(
            &format!("{name}.weight"),
            &[outputs, inputs],
            DType::BF16,
            layout,
        );
        let y = self.g.matmul_bt(x, w);
        if bias { self.bias(y, name, outputs) } else { y }
    }

    /// A convolution of kernel 3 and padding 1 along the frames of `x
    /// [L, C]`, as the product of its windows with the kernel.
    fn conv(&mut self, x: NodeId, name: &str, stride: usize) -> NodeId {
        let channels = *self.g.node(x).ty.shape.last().unwrap();
        let windows = self.g.im2col(x, KERNEL, stride);
        let layout = Layout::Windows {
            outputs: WIDTH,
            channels,
        };
        let w = self.parameter(
            &format!("{name}.weight"),
            &[WIDTH, KERNEL * channels],
            DType::BF16,
            layout,
        );
        let y = self.g.matmul_bt(windows, w);
        self.bias(y, name, WIDTH)
    }

    fn norm(&mut self, x: NodeId, name: &str) -> NodeId {
        let w = self.vector(&format!("{name}.weight"), WIDTH);
        let b = self.vector(&format!("{name}.bias"), WIDTH);
        self.g.layer_norm(x, w, b, EPS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The parameters carry the names of PyTorch's `WhisperEncoder`, which
    /// seed their values.
    #[test]
    fn parameters_have_pytorch_names() {
        let (_, Parameters(parameters)) = encoder();
        let conv = &parameters[0];
        assert_eq!(conv.name, "conv1.weight");
        assert_eq!(conv.count, WIDTH * MELS * KERNEL);
        let names: Vec<&str> = parameters.iter().map(|p| p.name.as_str()).collect();
        for name in [
            "embed_positions.weight",
            "layers.3.fc2.bias",
            "layer_norm.weight",
        ] {
            assert!(names.contains(&name), "{name}");
        }
        assert!(!names.contains(&"layers.0.self_attn.k_proj.bias"));
        // Every value lies in [-amplitude, amplitude).
        let values = parameter_values("conv1.weight", 1000);
        assert!(values.iter().all(|v| v.abs() <= INIT_AMPLITUDE));
    }
}
