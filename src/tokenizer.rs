use std::path::Path;

use tokenizers::Tokenizer;

#[derive(Debug, thiserror::Error)]
#[error(transparent)]
pub struct TokenizerError(#[from] tokenizers::Error);

pub struct LlamaTokenizer {
    inner: Tokenizer,
}

impl LlamaTokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let inner = Tokenizer::from_file(path)?;
        Ok(Self { inner })
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, TokenizerError> {
        let encoding = self.inner.encode(text, add_special_tokens)?;
        Ok(encoding.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, TokenizerError> {
        let text = self.inner.decode(ids, skip_special_tokens)?;
        Ok(text)
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }
}
