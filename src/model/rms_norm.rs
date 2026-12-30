use candle_core::{DType, Result, Tensor, bail};

pub struct RmsNorm {
    weight: Tensor,
    epsilon: f64,
}

impl RmsNorm {
    /// Creates an RMSNorm layer with learned weights.
    ///
    /// The layer adds `epsilon` to each row's mean square before taking the square
    /// root to avoid dividing by zero for an all-zero row.
    pub fn new(weight: Tensor, hidden_size: usize, epsilon: f64) -> Result<Self> {
        if hidden_size == 0 {
            bail!("RMSNorm hidden_size must be positive");
        }
        if weight.dims() != [hidden_size] {
            bail!(
                "RMSNorm weight must have shape [{hidden_size}], got {:?}",
                weight.dims()
            );
        }
        if !matches!(weight.dtype(), DType::F32 | DType::BF16) {
            bail!(
                "RMSNorm weight must be F32 or BF16, got {:?}",
                weight.dtype()
            );
        }
        if !epsilon.is_finite() || epsilon <= 0.0 {
            bail!("RMSNorm epsilon must be finite and positive, got {epsilon}");
        }

        Ok(Self { weight, epsilon })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (seq_len, hidden_size) = x.dims2()?;
        if seq_len == 0 {
            bail!("RMSNorm input sequence must not be empty");
        }
        let expected_hidden_size = self.weight.dims()[0];
        if hidden_size != expected_hidden_size {
            bail!("RMSNorm expected input width {expected_hidden_size}, got {hidden_size}");
        }
        let dtype = x.dtype();
        if dtype != self.weight.dtype() {
            bail!(
                "RMSNorm input dtype {dtype:?} must match weight dtype {:?}",
                self.weight.dtype()
            );
        }

        let x_f32 = x.to_dtype(DType::F32)?;
        let denominator = x_f32
            .sqr()?
            .mean_keepdim(1)?
            .affine(1.0, self.epsilon)?
            .sqrt()?;
        let normalized = x_f32.broadcast_div(&denominator)?.to_dtype(dtype)?;
        normalized.broadcast_mul(&self.weight)
    }
}
