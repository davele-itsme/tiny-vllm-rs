use std::fs;
use std::path::Path;

use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct LlamaConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub rope_scaling: RopeScaling,
    pub tie_word_embeddings: bool,
    pub attention_bias: bool,
    pub mlp_bias: bool,
    pub hidden_act: String,
    pub torch_dtype: String,
    pub bos_token_id: u32,
    pub eos_token_id: Vec<u32>,
}

impl LlamaConfig {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let contents = fs::read_to_string(path)?;
        let config: Self = serde_json::from_str(&contents)?;
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.model_type != "llama" {
            return Err(ConfigError::Invalid(format!(
                "Unsupported model type: {}",
                self.model_type
            )));
        }

        for (field, value) in [
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("vocab_size", self.vocab_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("head_dim", self.head_dim),
            ("max_position_embeddings", self.max_position_embeddings),
            (
                "rope_scaling.original_max_position_embeddings",
                self.rope_scaling.original_max_position_embeddings,
            ),
        ] {
            if value == 0 {
                return Err(ConfigError::Invalid(format!("{field} must be positive")));
            }
        }

        if self.num_attention_heads.checked_mul(self.head_dim) != Some(self.hidden_size) {
            return Err(ConfigError::Invalid(
                "num_attention_heads * head_dim must fit in usize and equal hidden_size".into(),
            ));
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(ConfigError::Invalid(
                "num_attention_heads must be divisible by num_key_value_heads".into(),
            ));
        }
        if !self.head_dim.is_multiple_of(2) {
            return Err(ConfigError::Invalid("head_dim must be even".into()));
        }
        if self.hidden_act != "silu" {
            return Err(ConfigError::Invalid(format!(
                "Unsupported hidden_act: {}",
                self.hidden_act
            )));
        }
        if self.attention_bias {
            return Err(ConfigError::Invalid("attention_bias must be false".into()));
        }
        if self.mlp_bias {
            return Err(ConfigError::Invalid("mlp_bias must be false".into()));
        }
        if !self.tie_word_embeddings {
            return Err(ConfigError::Invalid(
                "tie_word_embeddings must be true".into(),
            ));
        }

        let rope = &self.rope_scaling;
        if rope.rope_type != "llama3" {
            return Err(ConfigError::Invalid(format!(
                "Unsupported rope_type: {}",
                rope.rope_type
            )));
        }
        for (field, value) in [
            ("rms_norm_eps", self.rms_norm_eps),
            ("rope_theta", self.rope_theta),
            ("rope_scaling.factor", rope.factor),
            ("rope_scaling.low_freq_factor", rope.low_freq_factor),
            ("rope_scaling.high_freq_factor", rope.high_freq_factor),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(ConfigError::Invalid(format!(
                    "{field} must be finite and positive"
                )));
            }
        }
        if rope.high_freq_factor <= rope.low_freq_factor {
            return Err(ConfigError::Invalid(
                "rope_scaling.high_freq_factor must be greater than low_freq_factor".into(),
            ));
        }

        if self.eos_token_id.is_empty() {
            return Err(ConfigError::Invalid(
                "eos_token_id must not be empty".into(),
            ));
        }
        let in_vocab = |id| usize::try_from(id).is_ok_and(|index| index < self.vocab_size);
        if !in_vocab(self.bos_token_id) {
            return Err(ConfigError::Invalid(format!(
                "bos_token_id {} is outside vocabulary size {}",
                self.bos_token_id, self.vocab_size
            )));
        }
        if let Some(id) = self.eos_token_id.iter().copied().find(|&id| !in_vocab(id)) {
            return Err(ConfigError::Invalid(format!(
                "eos_token_id {id} is outside vocabulary size {}",
                self.vocab_size
            )));
        }

        Ok(())
    }
}

#[derive(Debug, Deserialize)]
pub struct RopeScaling {
    pub factor: f64,
    pub high_freq_factor: f64,
    pub low_freq_factor: f64,
    pub original_max_position_embeddings: usize,
    pub rope_type: String,
}

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("Failed to read model configuration: {0}")]
    Io(#[from] std::io::Error),

    #[error("Failed to parse model configuration: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Invalid model configuration: {0}")]
    Invalid(String),
}
