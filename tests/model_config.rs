use std::io::ErrorKind;

use tiny_vllm_rs::model::config::{ConfigError, LlamaConfig};

const CONFIG_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/llama_config.json"
);

#[test]
fn loads_valid_config() {
    let config = LlamaConfig::from_file(CONFIG_PATH).unwrap();

    assert_eq!(config.hidden_size, 2048);
    assert_eq!(config.num_hidden_layers, 16);
    assert_eq!(config.vocab_size, 128256);
    assert_eq!(config.num_attention_heads, 32);
}

#[test]
fn rejects_missing_file() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/missing_config.json"
    );
    let result = LlamaConfig::from_file(path);

    assert!(matches!(result, Err(ConfigError::Io(error)) if error.kind() == ErrorKind::NotFound));
}

#[test]
fn rejects_malformed_json() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/malformed_config.json"
    );
    let result = LlamaConfig::from_file(path);

    assert!(matches!(result, Err(ConfigError::Json(_))));
}

#[test]
fn rejects_invalid_architecture() {
    let mut config = LlamaConfig::from_file(CONFIG_PATH).unwrap();
    config.hidden_size = 123;

    assert!(matches!(config.validate(), Err(ConfigError::Invalid(_))));
}
