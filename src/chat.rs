use std::fs;
use std::path::Path;

use minijinja::{Environment, context};
use serde::{Deserialize, Serialize};

const CHAT_TEMPLATE_NAME: &str = "chat";

#[derive(Debug, Deserialize)]
struct TokenizerConfig {
    chat_template: String,
    bos_token: String,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
}

#[derive(Debug, thiserror::Error)]
pub enum ChatTemplateError {
    #[error("Failed to read tokenizer configuration: {0}")]
    Io(#[from] std::io::Error),

    #[error("Failed to parse tokenizer configuration: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Chat template error: {0}")]
    Template(#[from] minijinja::Error),
}

pub struct ChatTemplate {
    env: Environment<'static>,
    bos_token: String,
}

impl ChatTemplate {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, ChatTemplateError> {
        let contents = fs::read_to_string(path)?;
        let config: TokenizerConfig = serde_json::from_str(&contents)?;
        let mut env = Environment::new();
        env.add_template_owned(CHAT_TEMPLATE_NAME, config.chat_template)?;

        Ok(Self {
            env,
            bos_token: config.bos_token,
        })
    }

    pub fn render(
        &self,
        messages: &[ChatMessage],
        date_string: &str,
        add_generation_prompt: bool,
    ) -> Result<String, ChatTemplateError> {
        let template = self.env.get_template(CHAT_TEMPLATE_NAME)?;
        let prompt = template.render(context! {
            messages => messages,
            bos_token => self.bos_token.as_str(),
            date_string => date_string,
            add_generation_prompt => add_generation_prompt,
        })?;
        Ok(prompt)
    }
}
