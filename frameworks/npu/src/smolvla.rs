//! SmolVLA's action expert, the workload as the PyTorch runner defines it
//! (after meganeura's): a chunk of 50 actions through 16 layers of width
//! 720, causal self-attention in even layers and attention to 16 states of
//! the VLM in odd ones, with the shared synthetic parameters. The output is
//! the actions `[1, 50, 32]`, the loss their mean square.

use crate::synthetic::{Builder, Parameters};
use npu::{DType, Graph, NodeId, TensorType};

pub const ACTIONS: usize = 50;
pub const ACTION: usize = 32;
const WIDTH: usize = 720;
const INTERMEDIATE: usize = 2048;
const LAYERS: usize = 16;
const HEADS: usize = 15;
const KV_HEADS: usize = 5;
const HEAD: usize = 64;
const VLM_ROWS: usize = 16;
const VLM_WIDTH: usize = 320;
const EPS: f32 = 1e-5;

/// The expert's graph for `actions` of the chunk: inputs `actions
/// [actions, 32]`, `timestep [1, 1440]`, `vlm [16, 320]` and the position
/// `pos` of the first action, 0; and its parameters, by PyTorch's canonical
/// names (`_smolvla_parameter_name`).
pub fn expert(actions: usize) -> (Graph, Parameters) {
    let mut b = Builder::new();
    let noisy = b.g.input("actions", TensorType::f32(&[actions, ACTION]));
    let timestep = b.g.input("timestep", TensorType::f32(&[1, 2 * WIDTH]));
    let vlm = b.g.input("vlm", TensorType::f32(&[VLM_ROWS, VLM_WIDTH]));
    let pos = b.g.input("pos", TensorType::new(&[1], DType::U32));
    let x = b.linear(noisy, "model.action_in_proj", WIDTH, true);
    let t = b.linear(timestep, "model.action_time_mlp_in", WIDTH, true);
    let t = b.g.silu(t);
    let t = b.linear(t, "model.action_time_mlp_out", WIDTH, true);
    // The time's embedding goes to every action, as a bias.
    let t = b.g.reshape(t, &[WIDTH]);
    let mut x = b.g.add_bias(x, t);
    for layer in 0..LAYERS {
        let p = format!("model.vlm_with_expert.lm_expert.layers.{layer}.");
        // Odd layers attend to the VLM's states as they are.
        let cross = layer % 2 == 1;
        let h = norm(&mut b, x, &format!("{p}input_layernorm"));
        let (kv, rows) = if cross { (vlm, VLM_ROWS) } else { (h, actions) };
        let q = b.linear(h, &format!("{p}self_attn.q_proj"), HEADS * HEAD, false);
        let k = b.linear(kv, &format!("{p}self_attn.k_proj"), KV_HEADS * HEAD, false);
        let v = b.linear(kv, &format!("{p}self_attn.v_proj"), KV_HEADS * HEAD, false);
        let q = b.g.reshape(q, &[actions, HEADS, HEAD]);
        let [k, v] = [k, v].map(|t| b.g.reshape(t, &[rows, KV_HEADS, HEAD]));
        // Query heads go in groups of 3 to a key's, as `repeat_interleave`.
        let a = match cross {
            true => b.g.full_attention(q, k, v),
            false => b.g.attention(q, k, v, pos),
        };
        let a = b.g.reshape(a, &[actions, HEADS * HEAD]);
        let o = b.linear(a, &format!("{p}self_attn.o_proj"), WIDTH, false);
        x = b.g.add(x, o);
        let h = norm(&mut b, x, &format!("{p}post_attention_layernorm"));
        let gate = b.linear(h, &format!("{p}mlp.gate_proj"), INTERMEDIATE, false);
        let up = b.linear(h, &format!("{p}mlp.up_proj"), INTERMEDIATE, false);
        let gate = b.g.silu(gate);
        let m = b.g.mul(gate, up);
        let d = b.linear(m, &format!("{p}mlp.down_proj"), WIDTH, false);
        x = b.g.add(x, d);
    }
    let y = b.linear(x, "model.action_out_proj", ACTION, true);
    b.finish(&[y])
}

/// The runner's inputs, `torch.sin(torch.arange(n) * step)` in `f32`: the
/// noisy actions of the chunk, the timestep and the VLM's states (cosines).
pub fn inputs() -> [Vec<f32>; 3] {
    let wave =
        |n: usize, step: f32, f: fn(f32) -> f32| (0..n).map(|i| f(i as f32 * step)).collect();
    [
        wave(ACTIONS * ACTION, 0.01, f32::sin),
        wave(2 * WIDTH, 0.005, f32::sin),
        wave(VLM_ROWS * VLM_WIDTH, 0.01, f32::cos),
    ]
}

fn norm(b: &mut Builder, x: NodeId, name: &str) -> NodeId {
    let w = b.vector(&format!("{name}.weight"), WIDTH);
    b.g.rms_norm(x, w, EPS)
}

#[cfg(test)]
mod tests {
    #[test]
    fn parameters_have_canonical_names() {
        let (_, parameters) = super::expert(super::ACTIONS);
        let names = parameters.names();
        for name in [
            "model.action_in_proj.weight",
            "model.action_time_mlp_out.bias",
            "model.vlm_with_expert.lm_expert.layers.15.mlp.down_proj.weight",
            "model.vlm_with_expert.lm_expert.layers.0.input_layernorm.weight",
            "model.action_out_proj.bias",
        ] {
            assert!(names.contains(&name), "{name}");
        }
    }
}
