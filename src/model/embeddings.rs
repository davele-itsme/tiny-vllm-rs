use candle_core::{DType, Result, Tensor};

pub struct EmbeddingLayer {
    weight: Tensor,
}

impl EmbeddingLayer {
    pub fn new(weight: Tensor, vocab_size: usize, hidden_size: usize) -> Result<Self> {
        if vocab_size == 0 || hidden_size == 0 {
            candle_core::bail!("embedding vocab_size and hidden_size must be positive");
        }

        let expected_shape = [vocab_size, hidden_size];
        if weight.dims() != expected_shape {
            candle_core::bail!(
                "embedding weight must have shape {expected_shape:?}, got {:?}",
                weight.dims()
            );
        }
        if !matches!(weight.dtype(), DType::BF16 | DType::F32) {
            candle_core::bail!(
                "embedding weight must be BF16 or F32, got {:?}",
                weight.dtype()
            );
        }

        Ok(Self { weight })
    }

    pub fn forward(&self, token_ids: &Tensor) -> Result<Tensor> {
        if token_ids.rank() != 1 {
            candle_core::bail!(
                "embedding token IDs must be one-dimensional, got shape {:?}",
                token_ids.dims()
            );
        }
        if token_ids.dtype() != DType::U32 {
            candle_core::bail!(
                "embedding token IDs must be U32, got {:?}",
                token_ids.dtype()
            );
        }

        self.weight.index_select(token_ids, 0)
    }
}
