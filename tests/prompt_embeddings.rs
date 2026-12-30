use std::error::Error;
use std::path::Path;

use candle_core::{DType, Device, Tensor};
use tiny_vllm_rs::chat::{ChatMessage, ChatTemplate, Role};
use tiny_vllm_rs::model::config::LlamaConfig;
use tiny_vllm_rs::model::embeddings::EmbeddingLayer;
use tiny_vllm_rs::model::weights::WeightLoader;
use tiny_vllm_rs::tokenizer::LlamaTokenizer;

const MODEL_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/models/llama-3.2-1b-instruct");

fn lookup_embeddings(
    loader: &WeightLoader,
    config: &LlamaConfig,
    token_ids: &[u32],
    device: &Device,
) -> candle_core::Result<Vec<Vec<f32>>> {
    let input = Tensor::new(token_ids, device)?;
    let weight = loader.load("model.embed_tokens.weight", device)?;
    assert_eq!(weight.dtype(), DType::BF16);

    let embedding = EmbeddingLayer::new(weight, config.vocab_size, config.hidden_size)?;
    let hidden_states = embedding.forward(&input)?;

    assert_eq!(hidden_states.dims(), &[token_ids.len(), 2048]);
    assert_eq!(hidden_states.dtype(), DType::BF16);
    assert!(hidden_states.device().same_device(device));

    hidden_states.to_dtype(DType::F32)?.to_vec2::<f32>()
}

#[test]
fn pretrained_prompt_embeddings_match_on_cpu_and_metal() -> Result<(), Box<dyn Error>> {
    let model_dir = Path::new(MODEL_DIR);
    let config = LlamaConfig::from_file(model_dir.join("config.json"))?;
    let chat_template = ChatTemplate::from_file(model_dir.join("tokenizer_config.json"))?;
    let tokenizer = LlamaTokenizer::from_file(model_dir.join("tokenizer.json"))?;

    let messages = [ChatMessage {
        role: Role::User,
        content: "What is Rust?".into(),
    }];
    let prompt = chat_template.render(&messages, "29 Dec 2026", true)?;
    let token_ids = tokenizer.encode(&prompt, false)?;

    assert_eq!(tokenizer.vocab_size(), config.vocab_size);
    for &id in &token_ids {
        assert!(
            usize::try_from(id)? < config.vocab_size,
            "invalid token ID {id}"
        );
    }

    // SAFETY: The local pretrained weights file stays unchanged for the duration of this test.
    let loader = unsafe { WeightLoader::from_file(model_dir.join("model.safetensors"))? };
    let cpu_values = lookup_embeddings(&loader, &config, &token_ids, &Device::Cpu)?;
    let metal = Device::new_metal(0)?;
    let metal_values = lookup_embeddings(&loader, &config, &token_ids, &metal)?;

    assert_eq!(cpu_values, metal_values);
    Ok(())
}
