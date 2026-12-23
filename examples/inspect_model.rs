use tiny_vllm_rs::model::config::{ConfigError, LlamaConfig};

fn main() -> Result<(), ConfigError> {
    let config = LlamaConfig::from_file("models/llama-3.2-1b-instruct/config.json")?;

    println!("{config:#?}");

    Ok(())
}
