//! The `eval.toml` format.
//!
//! ```toml
//! name = "capitals"
//! dataset = "cases.jsonl"          # relative to this file
//!
//! [provider]
//! kind = "openai"                  # openai | anthropic | echo
//! model = "gpt-4o-mini"
//! # base_url = "http://localhost:8000/v1"   # any OpenAI-compatible server
//! # api_key_env = "OPENAI_API_KEY"
//! temperature = 0.0
//! max_tokens = 256
//! # price_input_per_mtok = 0.15    # optional, for cost reporting
//! # price_output_per_mtok = 0.60
//!
//! [run]
//! concurrency = 16
//! retries = 4
//! timeout_secs = 60
//! system = "Answer with just the city name."
//! template = "What is the capital of {{input}}?"
//!
//! [[scorers]]
//! kind = "exact"
//!
//! [[scorers]]
//! kind = "contains"
//! ```

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::scorer::ScorerConfig;
use crate::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProviderKind {
    /// Any OpenAI-compatible `/chat/completions` endpoint (OpenAI, vLLM,
    /// Ollama, LM Studio, Together, Groq, OpenRouter, ...).
    OpenAi,
    /// Anthropic Messages API.
    Anthropic,
    /// Returns the rendered prompt. For trying configs offline.
    Echo,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderConfig {
    pub kind: ProviderKind,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub base_url: Option<String>,
    /// Environment variable holding the API key. Defaults to
    /// `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`.
    #[serde(default)]
    pub api_key_env: Option<String>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    #[serde(default)]
    pub price_input_per_mtok: Option<f64>,
    #[serde(default)]
    pub price_output_per_mtok: Option<f64>,
}

fn default_max_tokens() -> u32 {
    512
}

impl ProviderConfig {
    pub fn base_url(&self) -> String {
        let url = self.base_url.clone().unwrap_or_else(|| match self.kind {
            ProviderKind::OpenAi => "https://api.openai.com/v1".into(),
            ProviderKind::Anthropic => "https://api.anthropic.com".into(),
            ProviderKind::Echo => String::new(),
        });
        url.trim_end_matches('/').to_string()
    }

    pub fn api_key_env(&self) -> String {
        self.api_key_env.clone().unwrap_or_else(|| match self.kind {
            ProviderKind::Anthropic => "ANTHROPIC_API_KEY".into(),
            _ => "OPENAI_API_KEY".into(),
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunConfig {
    #[serde(default = "default_concurrency")]
    pub concurrency: usize,
    #[serde(default = "default_retries")]
    pub retries: u32,
    #[serde(default = "default_timeout")]
    pub timeout_secs: u64,
    /// System prompt.
    #[serde(default)]
    pub system: Option<String>,
    /// User message template; see [`crate::case::render`]. Defaults to
    /// `{{input}}`. Ignored for cases whose input is a message list.
    #[serde(default)]
    pub template: Option<String>,
}

fn default_concurrency() -> usize {
    16
}
fn default_retries() -> u32 {
    4
}
fn default_timeout() -> u64 {
    60
}

impl Default for RunConfig {
    fn default() -> Self {
        RunConfig {
            concurrency: default_concurrency(),
            retries: default_retries(),
            timeout_secs: default_timeout(),
            system: None,
            template: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalConfig {
    #[serde(default = "default_name")]
    pub name: String,
    /// Dataset path, resolved relative to the config file.
    #[serde(default)]
    pub dataset: Option<PathBuf>,
    pub provider: ProviderConfig,
    #[serde(default)]
    pub run: RunConfig,
    #[serde(default)]
    pub scorers: Vec<ScorerConfig>,
}

fn default_name() -> String {
    "eval".into()
}

impl EvalConfig {
    pub fn parse(text: &str) -> Result<EvalConfig> {
        let cfg: EvalConfig = toml::from_str(text).map_err(|e| Error::Config(e.to_string()))?;
        cfg.check()?;
        Ok(cfg)
    }

    /// Load a config file; a relative `dataset` is resolved against the
    /// file's directory.
    pub fn load(path: impl AsRef<Path>) -> Result<EvalConfig> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)?;
        let mut cfg = EvalConfig::parse(&text)?;
        if let Some(ds) = &cfg.dataset {
            if ds.is_relative() {
                let base = path.parent().unwrap_or(Path::new("."));
                cfg.dataset = Some(base.join(ds));
            }
        }
        Ok(cfg)
    }

    fn check(&self) -> Result<()> {
        if self.provider.kind != ProviderKind::Echo && self.provider.model.is_empty() {
            return Err(Error::Config("provider.model is required".into()));
        }
        if self.scorers.is_empty() {
            return Err(Error::Config("add at least one [[scorers]] entry".into()));
        }
        for s in &self.scorers {
            s.check()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_full_config() {
        let cfg = EvalConfig::parse(
            r#"
            name = "demo"
            dataset = "cases.jsonl"
            [provider]
            kind = "openai"
            model = "gpt-4o-mini"
            base_url = "http://localhost:8000/v1/"
            [run]
            concurrency = 4
            template = "Q: {{input}}"
            [[scorers]]
            kind = "exact"
            [[scorers]]
            kind = "regex"
            pattern = "^\\d+$"
            "#,
        )
        .unwrap();
        assert_eq!(cfg.name, "demo");
        assert_eq!(cfg.provider.base_url(), "http://localhost:8000/v1");
        assert_eq!(cfg.provider.api_key_env(), "OPENAI_API_KEY");
        assert_eq!(cfg.run.concurrency, 4);
        assert_eq!(cfg.run.retries, 4);
        assert_eq!(cfg.scorers.len(), 2);
    }

    #[test]
    fn rejects_missing_pieces() {
        assert!(
            EvalConfig::parse("[provider]\nkind = \"openai\"\n[[scorers]]\nkind = \"exact\"")
                .is_err()
        );
        assert!(EvalConfig::parse("[provider]\nkind = \"echo\"").is_err());
        assert!(
            EvalConfig::parse("[provider]\nkind = \"echo\"\n[[scorers]]\nkind = \"regex\"")
                .is_err()
        );
    }
}
