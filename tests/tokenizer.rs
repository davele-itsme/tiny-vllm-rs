use tiny_vllm_rs::tokenizer::{LlamaTokenizer, TokenizerError};

const TOKENIZER_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/models/llama-3.2-1b-instruct/tokenizer.json"
);

#[test]
fn loads_pretrained_tokenizer_with_expected_vocabulary() -> Result<(), TokenizerError> {
    let tokenizer = LlamaTokenizer::from_file(TOKENIZER_PATH)?;
    assert_eq!(tokenizer.vocab_size(), 128_256);
    Ok(())
}

#[test]
fn encodes_and_decodes_hello_world() -> Result<(), TokenizerError> {
    let tokenizer = LlamaTokenizer::from_file(TOKENIZER_PATH)?;
    let ids = tokenizer.encode("Hello world", false)?;
    assert_eq!(ids, [9906, 1917]);
    assert_eq!(tokenizer.decode(&ids, false)?, "Hello world");
    Ok(())
}

#[test]
fn round_trips_unicode() -> Result<(), TokenizerError> {
    let tokenizer = LlamaTokenizer::from_file(TOKENIZER_PATH)?;
    let text = "Příliš žluťoučký kůň 🦀";
    let ids = tokenizer.encode(text, false)?;
    assert_eq!(tokenizer.decode(&ids, false)?, text);
    Ok(())
}

#[test]
fn rejects_missing_file() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/nonexistent_tokenizer.json"
    );
    assert!(LlamaTokenizer::from_file(path).is_err());
}
