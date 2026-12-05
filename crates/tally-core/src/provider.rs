//! Model providers with retry and backoff.

use std::time::Duration;

use serde_json::{json, Value};

use crate::cache::Completion;
use crate::case::Message;
use crate::config::{ProviderConfig, ProviderKind};
use crate::{Error, Result};

/// A configured client for one provider.
#[derive(Clone)]
pub struct Provider {
    cfg: ProviderConfig,
    http: reqwest::Client,
    api_key: Option<String>,
    retries: u32,
}

/// Outcome of one HTTP attempt.
enum Attempt {
    Done(Completion),
    /// Worth retrying (429, 5xx, timeouts, connection errors).
    Retry {
        message: String,
        after: Option<Duration>,
    },
    Fatal(String),
}

impl Provider {
    pub fn new(cfg: &ProviderConfig, timeout: Duration, retries: u32) -> Result<Provider> {
        let api_key = match cfg.kind {
            ProviderKind::Echo => None,
            _ => std::env::var(cfg.api_key_env())
                .ok()
                .filter(|k| !k.is_empty()),
        };
        // Local OpenAI-compatible servers (vLLM, Ollama) often need no key.
        if cfg.kind == ProviderKind::Anthropic && api_key.is_none() {
            return Err(Error::Config(format!(
                "set {} to use the anthropic provider",
                cfg.api_key_env()
            )));
        }
        let http = reqwest::Client::builder()
            .timeout(timeout)
            .build()
            .map_err(|e| Error::Provider(e.to_string()))?;
        Ok(Provider {
            cfg: cfg.clone(),
            http,
            api_key,
            retries,
        })
    }

    pub fn config(&self) -> &ProviderConfig {
        &self.cfg
    }

    /// Get a completion, retrying transient failures with exponential
    /// backoff (honouring `Retry-After`).
    pub async fn complete(&self, messages: &[Message]) -> Result<Completion> {
        if self.cfg.kind == ProviderKind::Echo {
            let text = messages
                .iter()
                .rev()
                .find(|m| m.role == "user")
                .map(|m| m.content.clone())
                .unwrap_or_default();
            return Ok(Completion {
                text,
                input_tokens: 0,
                output_tokens: 0,
            });
        }
        let mut attempt = 0;
        loop {
            match self.attempt(messages).await {
                Attempt::Done(c) => return Ok(c),
                Attempt::Fatal(m) => return Err(Error::Provider(m)),
                Attempt::Retry { message, after } => {
                    if attempt >= self.retries {
                        return Err(Error::Provider(format!(
                            "{message} (after {} retries)",
                            self.retries
                        )));
                    }
                    let backoff = Duration::from_millis(250 * 2u64.pow(attempt.min(6)));
                    let jitter = Duration::from_millis(fastrand_ms(attempt, messages.len()));
                    tokio::time::sleep(after.unwrap_or(backoff) + jitter).await;
                    attempt += 1;
                }
            }
        }
    }

    async fn attempt(&self, messages: &[Message]) -> Attempt {
        let base = self.cfg.base_url();
        let request = match self.cfg.kind {
            ProviderKind::OpenAi => {
                let mut body = json!({
                    "model": self.cfg.model,
                    "messages": messages,
                    "max_tokens": self.cfg.max_tokens,
                });
                if let Some(t) = self.cfg.temperature {
                    body["temperature"] = json!(t);
                }
                let mut req = self
                    .http
                    .post(format!("{base}/chat/completions"))
                    .json(&body);
                if let Some(key) = &self.api_key {
                    req = req.bearer_auth(key);
                }
                req
            }
            ProviderKind::Anthropic => {
                let system: Vec<&str> = messages
                    .iter()
                    .filter(|m| m.role == "system")
                    .map(|m| m.content.as_str())
                    .collect();
                let rest: Vec<&Message> = messages.iter().filter(|m| m.role != "system").collect();
                let mut body = json!({
                    "model": self.cfg.model,
                    "messages": rest,
                    "max_tokens": self.cfg.max_tokens,
                });
                if !system.is_empty() {
                    body["system"] = json!(system.join("\n\n"));
                }
                if let Some(t) = self.cfg.temperature {
                    body["temperature"] = json!(t);
                }
                self.http
                    .post(format!("{base}/v1/messages"))
                    .header("x-api-key", self.api_key.clone().unwrap_or_default())
                    .header("anthropic-version", "2023-06-01")
                    .json(&body)
            }
            ProviderKind::Echo => unreachable!("handled in complete()"),
        };

        let response = match request.send().await {
            Ok(r) => r,
            Err(e) if e.is_timeout() || e.is_connect() || e.is_request() => {
                return Attempt::Retry {
                    message: e.to_string(),
                    after: None,
                }
            }
            Err(e) => return Attempt::Fatal(e.to_string()),
        };
        let status = response.status();
        let retry_after = response
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.trim().parse::<f64>().ok())
            .map(|s| Duration::from_secs_f64(s.clamp(0.0, 120.0)));
        let body: Value = match response.json().await {
            Ok(v) => v,
            Err(e) if status.is_success() => {
                return Attempt::Fatal(format!("invalid JSON response: {e}"))
            }
            Err(_) => Value::Null,
        };
        if status.as_u16() == 429 || status.is_server_error() {
            return Attempt::Retry {
                message: format!("HTTP {status}: {}", error_message(&body)),
                after: retry_after,
            };
        }
        if !status.is_success() {
            return Attempt::Fatal(format!("HTTP {status}: {}", error_message(&body)));
        }
        match self.cfg.kind {
            ProviderKind::OpenAi => parse_openai(&body),
            _ => parse_anthropic(&body),
        }
    }
}

fn error_message(body: &Value) -> String {
    body.pointer("/error/message")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| {
            if body.is_null() {
                "no body".into()
            } else {
                body.to_string()
            }
        })
}

fn parse_openai(body: &Value) -> Attempt {
    let Some(text) = body.pointer("/choices/0/message/content") else {
        return Attempt::Fatal(format!("unexpected response shape: {body}"));
    };
    Attempt::Done(Completion {
        text: text.as_str().unwrap_or_default().to_string(),
        input_tokens: body
            .pointer("/usage/prompt_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        output_tokens: body
            .pointer("/usage/completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
    })
}

fn parse_anthropic(body: &Value) -> Attempt {
    let Some(blocks) = body.get("content").and_then(Value::as_array) else {
        return Attempt::Fatal(format!("unexpected response shape: {body}"));
    };
    let text: Vec<&str> = blocks
        .iter()
        .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
        .filter_map(|b| b.get("text").and_then(Value::as_str))
        .collect();
    Attempt::Done(Completion {
        text: text.join(""),
        input_tokens: body
            .pointer("/usage/input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        output_tokens: body
            .pointer("/usage/output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
    })
}

/// Cheap jitter without an RNG dependency: spreads retries of concurrent
/// requests so they don't all hit the API at the same instant.
fn fastrand_ms(attempt: u32, salt: usize) -> u64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let x = (nanos as u64) ^ ((salt as u64) << 17) ^ (attempt as u64).wrapping_mul(0x9E37_79B9);
    x % 200
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_openai_and_anthropic_shapes() {
        let oa = json!({"choices":[{"message":{"content":"Paris"}}],"usage":{"prompt_tokens":10,"completion_tokens":1}});
        match parse_openai(&oa) {
            Attempt::Done(c) => assert_eq!(
                (c.text.as_str(), c.input_tokens, c.output_tokens),
                ("Paris", 10, 1)
            ),
            _ => panic!("expected completion"),
        }
        let an = json!({"content":[{"type":"text","text":"Pa"},{"type":"text","text":"ris"}],"usage":{"input_tokens":9,"output_tokens":2}});
        match parse_anthropic(&an) {
            Attempt::Done(c) => assert_eq!((c.text.as_str(), c.input_tokens), ("Paris", 9)),
            _ => panic!("expected completion"),
        }
        assert!(matches!(
            parse_openai(&json!({"oops":1})),
            Attempt::Fatal(_)
        ));
    }
}
