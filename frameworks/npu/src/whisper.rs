//! Whisper-tiny's encoder (HF `WhisperEncoder`), the workload as the PyTorch
//! runner defines it: the shared synthetic parameters, a 30 s spectrogram of
//! `sin(0.001 i)`, `last_hidden_state` as the output and `mean(h²)` as the
//! loss.

use crate::synthetic::{Builder, Layout, Parameters};
use npu::{DType, Graph, NodeId, TensorType};

const MELS: usize = 80;
const MEL_FRAMES: usize = 3000;
pub const FRAMES: usize = 1500;
pub const WIDTH: usize = 384;
const FFN: usize = 1536;
const LAYERS: usize = 4;
const HEADS: usize = 6;
const KERNEL: usize = 3;
const EPS: f32 = 1e-5;

/// The encoder's graph, from the spectrogram `mel [3000 frames, 80 bands]`
/// to `last_hidden_state [1500, 384]`, and its parameters.
pub fn encoder() -> (Graph, Parameters) {
    let mut b = Builder::new();
    let mel = b.g.input("mel", TensorType::f32(&[MEL_FRAMES, MELS]));
    let x = conv(&mut b, mel, "conv1", 1);
    let x = b.g.gelu(x);
    let x = conv(&mut b, x, "conv2", 2);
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
        let h = norm(&mut b, x, &format!("{p}self_attn_layer_norm"));
        let q = b.linear(h, &format!("{p}self_attn.q_proj"), WIDTH, true);
        let k = b.linear(h, &format!("{p}self_attn.k_proj"), WIDTH, false);
        let v = b.linear(h, &format!("{p}self_attn.v_proj"), WIDTH, true);
        let [q, k, v] = [q, k, v].map(|t| b.g.reshape(t, &[FRAMES, HEADS, WIDTH / HEADS]));
        // Scores scaled by 1/sqrt(64), as HF's `scaling` of the queries.
        let a = b.g.full_attention(q, k, v);
        let a = b.g.reshape(a, &[FRAMES, WIDTH]);
        let o = b.linear(a, &format!("{p}self_attn.out_proj"), WIDTH, true);
        x = b.g.add(x, o);
        let h = norm(&mut b, x, &format!("{p}final_layer_norm"));
        let h = b.linear(h, &format!("{p}fc1"), FFN, true);
        let h = b.g.gelu(h);
        let h = b.linear(h, &format!("{p}fc2"), WIDTH, true);
        x = b.g.add(x, h);
    }
    let x = norm(&mut b, x, "layer_norm");
    b.finish(&[x])
}

/// `torch.tensor([i * 0.001 for i in range(80 * 3000)]).sin()` as PyTorch's
/// `(1, 80, 3000)` input features, transposed to frames by bands.
pub fn spectrogram() -> Vec<f32> {
    let mut mel = vec![0.0; MELS * MEL_FRAMES];
    for band in 0..MELS {
        for frame in 0..MEL_FRAMES {
            let i = band * MEL_FRAMES + frame;
            mel[frame * MELS + band] = ((i as f64 * 0.001) as f32).sin();
        }
    }
    mel
}

/// A convolution of kernel 3 and padding 1 along the frames of `x [L, C]`,
/// as the product of its windows with the kernel.
fn conv(b: &mut Builder, x: NodeId, name: &str, stride: usize) -> NodeId {
    let channels = *b.g.node(x).ty.shape.last().unwrap();
    let windows = b.g.im2col(x, KERNEL, stride);
    let layout = Layout::Windows {
        outputs: WIDTH,
        channels,
        kernel: KERNEL,
    };
    let w = b.parameter(
        &format!("{name}.weight"),
        &[WIDTH, KERNEL * channels],
        DType::BF16,
        layout,
    );
    let y = b.g.matmul_bt(windows, w);
    b.bias(y, name, WIDTH)
}

fn norm(b: &mut Builder, x: NodeId, name: &str) -> NodeId {
    let w = b.vector(&format!("{name}.weight"), WIDTH);
    let bias = b.vector(&format!("{name}.bias"), WIDTH);
    b.g.layer_norm(x, w, bias, EPS)
}

#[cfg(test)]
mod tests {
    /// The parameters carry the names of PyTorch's `WhisperEncoder`, which
    /// seed their values.
    #[test]
    fn parameters_have_pytorch_names() {
        let (_, parameters) = super::encoder();
        let names = parameters.names();
        assert_eq!(names[0], "conv1.weight");
        for name in [
            "embed_positions.weight",
            "layers.3.fc2.bias",
            "layer_norm.weight",
        ] {
            assert!(names.contains(&name), "{name}");
        }
        assert!(!names.contains(&"layers.0.self_attn.k_proj.bias"));
    }
}
