//! The PyTorch runner's shared `name-index-uniform-v1` parameters, for
//! workloads without a checkpoint, and a builder of graphs that records how
//! to fill them. Matrices are rounded to bf16, the only weights npu's NPU
//! products take; vectors stay f32.

use npu::{Bf16, DType, Graph, NodeId, Session, TensorType};

pub const INIT: &str = "name-index-uniform-v1";
/// Uniform variance is amplitude²/3; `_INIT_AMPLITUDE` of the PyTorch runner.
const AMPLITUDE: f32 = 0.024494898;

/// The values of parameter `name`, bit for bit those of the PyTorch
/// runner's `_parameter_values`, in the order it generates them.
pub fn values(name: &str, count: usize) -> Vec<f32> {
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
            ((v >> 8) as f32 * (1.0f32 / 8388608.0) - 1.0) * AMPLITUDE
        })
        .collect()
}

/// How a parameter's stored values follow from the generated ones.
pub enum Layout {
    /// As generated: vectors and tables.
    Generated,
    /// A linear layer's `[out, in]`, generated `[in, out]`
    /// (`_transposed_init`).
    Transposed { outputs: usize, inputs: usize },
    /// A convolution's `[out, kernel, in]` for `im2col` windows, generated
    /// in PyTorch's `[out, in, kernel]`.
    Windows {
        outputs: usize,
        channels: usize,
        kernel: usize,
    },
}

struct Parameter {
    name: String,
    count: usize,
    dtype: DType,
    layout: Layout,
}

impl Parameter {
    fn stored(&self) -> Vec<f32> {
        let generated = values(&self.name, self.count);
        match self.layout {
            Layout::Generated => generated,
            Layout::Transposed { outputs, inputs } => {
                let mut stored = vec![0.0; self.count];
                for i in 0..inputs {
                    for o in 0..outputs {
                        stored[o * inputs + i] = generated[i * outputs + o];
                    }
                }
                stored
            }
            Layout::Windows {
                outputs,
                channels,
                kernel,
            } => {
                let mut stored = vec![0.0; self.count];
                for o in 0..outputs {
                    for c in 0..channels {
                        for k in 0..kernel {
                            stored[(o * kernel + k) * channels + c] =
                                generated[(o * channels + c) * kernel + k];
                        }
                    }
                }
                stored
            }
        }
    }
}

/// How to fill the parameters of a graph, see [`Builder::finish`].
pub struct Parameters(Vec<Parameter>);

impl Parameters {
    /// Sets every parameter of the session, which its entries share by name.
    pub fn bind(&self, session: &mut Session) {
        for p in &self.0 {
            let values = p.stored();
            match p.dtype {
                DType::BF16 => {
                    let values: Vec<Bf16> = values.into_iter().map(Bf16::from_f32).collect();
                    session.set(&p.name, &values);
                }
                _ => session.set(&p.name, &values),
            }
        }
    }

    #[cfg(test)]
    pub fn names(&self) -> Vec<&str> {
        self.0.iter().map(|p| p.name.as_str()).collect()
    }
}

/// A graph, with the synthetic parameters it takes.
pub struct Builder {
    pub g: Graph,
    parameters: Vec<Parameter>,
}

impl Builder {
    pub fn new() -> Self {
        Builder {
            g: Graph::new(),
            parameters: Vec::new(),
        }
    }

    pub fn parameter(
        &mut self,
        name: &str,
        shape: &[usize],
        dtype: DType,
        layout: Layout,
    ) -> NodeId {
        self.parameters.push(Parameter {
            name: name.to_string(),
            count: shape.iter().product(),
            dtype,
            layout,
        });
        self.g.parameter(name, TensorType::new(shape, dtype))
    }

    pub fn vector(&mut self, name: &str, len: usize) -> NodeId {
        self.parameter(name, &[len], DType::F32, Layout::Generated)
    }

    pub fn bias(&mut self, y: NodeId, name: &str, outputs: usize) -> NodeId {
        let b = self.vector(&format!("{name}.bias"), outputs);
        self.g.add_bias(y, b)
    }

    /// `x W^T (+ b)` of a linear layer `name` with `[out, in]` weights.
    pub fn linear(&mut self, x: NodeId, name: &str, outputs: usize, bias: bool) -> NodeId {
        let inputs = *self.g.node(x).ty.shape.last().unwrap();
        let w = self.parameter(
            &format!("{name}.weight"),
            &[outputs, inputs],
            DType::BF16,
            Layout::Transposed { outputs, inputs },
        );
        let y = self.g.matmul_bt(x, w);
        if bias { self.bias(y, name, outputs) } else { y }
    }

    pub fn finish(mut self, outputs: &[NodeId]) -> (Graph, Parameters) {
        self.g.set_outputs(outputs);
        (self.g, Parameters(self.parameters))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn values_lie_within_the_amplitude() {
        let values = super::values("conv1.weight", 1000);
        assert!(values.iter().all(|v| v.abs() <= super::AMPLITUDE));
    }
}
