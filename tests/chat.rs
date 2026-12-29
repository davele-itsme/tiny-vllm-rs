use std::error::Error;

use tiny_vllm_rs::chat::{ChatMessage, ChatTemplate, ChatTemplateError, Role};
use tiny_vllm_rs::tokenizer::LlamaTokenizer;

const TOKENIZER_CONFIG_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/models/llama-3.2-1b-instruct/tokenizer_config.json"
);
const TOKENIZER_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/models/llama-3.2-1b-instruct/tokenizer.json"
);
const DATE: &str = "26 Jul 2024";
const EXPECTED_PROMPT: &str = concat!(
    "<|begin_of_text|>",
    "<|start_header_id|>system<|end_header_id|>\n\n",
    "Cutting Knowledge Date: December 2023\n",
    "Today Date: 26 Jul 2024\n\n",
    "<|eot_id|>",
    "<|start_header_id|>user<|end_header_id|>\n\n",
    "What is Rust?",
    "<|eot_id|>",
    "<|start_header_id|>assistant<|end_header_id|>\n\n",
);

fn user_message() -> ChatMessage {
    ChatMessage {
        role: Role::User,
        content: "What is Rust?".into(),
    }
}

#[test]
fn renders_exact_llama_prompt() -> Result<(), ChatTemplateError> {
    let template = ChatTemplate::from_file(TOKENIZER_CONFIG_PATH)?;
    let prompt = template.render(&[user_message()], DATE, true)?;

    assert_eq!(prompt, EXPECTED_PROMPT);
    Ok(())
}

#[test]
fn renders_explicit_system_message() -> Result<(), ChatTemplateError> {
    let template = ChatTemplate::from_file(TOKENIZER_CONFIG_PATH)?;
    let messages = [
        ChatMessage {
            role: Role::System,
            content: "  Be concise.\n".into(),
        },
        user_message(),
    ];
    let prompt = template.render(&messages, DATE, true)?;
    let expected = EXPECTED_PROMPT.replacen("<|eot_id|>", "Be concise.<|eot_id|>", 1);

    assert_eq!(prompt, expected);
    Ok(())
}

#[test]
fn can_disable_generation_prompt() -> Result<(), ChatTemplateError> {
    let template = ChatTemplate::from_file(TOKENIZER_CONFIG_PATH)?;
    let prompt = template.render(&[user_message()], DATE, false)?;
    let expected = EXPECTED_PROMPT
        .strip_suffix("<|start_header_id|>assistant<|end_header_id|>\n\n")
        .unwrap();

    assert_eq!(prompt, expected);
    Ok(())
}

#[test]
fn rejects_empty_conversation() -> Result<(), ChatTemplateError> {
    let template = ChatTemplate::from_file(TOKENIZER_CONFIG_PATH)?;

    assert!(template.render(&[], DATE, true).is_err());
    Ok(())
}

#[test]
fn encodes_rendered_prompt_with_exactly_one_bos() -> Result<(), Box<dyn Error>> {
    const BOS_TOKEN_ID: u32 = 128_000;

    let template = ChatTemplate::from_file(TOKENIZER_CONFIG_PATH)?;
    let tokenizer = LlamaTokenizer::from_file(TOKENIZER_PATH)?;
    let prompt = template.render(&[user_message()], DATE, true)?;
    let ids = tokenizer.encode(&prompt, false)?;

    assert_eq!(ids.first(), Some(&BOS_TOKEN_ID));
    assert_eq!(ids.iter().filter(|&&id| id == BOS_TOKEN_ID).count(), 1);
    Ok(())
}
