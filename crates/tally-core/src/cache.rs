//! Content-addressed completion cache.
//!
//! The key is a BLAKE3 hash of everything that affects the model's output:
//! provider kind, base URL, model, sampling parameters and the exact
//! messages. Change any of them and you get a fresh call; change only a
//! scorer and every completion comes from disk.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::case::Message;
use crate::config::ProviderConfig;

/// A model completion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Completion {
    pub text: String,
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
}

pub fn cache_key(provider: &ProviderConfig, messages: &[Message]) -> String {
    let material = json!({
        "v": 1,
        "kind": provider.kind,
        "base_url": provider.base_url(),
        "model": provider.model,
        "temperature": provider.temperature,
        "max_tokens": provider.max_tokens,
        "messages": messages,
    });
    blake3::hash(material.to_string().as_bytes())
        .to_hex()
        .to_string()
}

#[derive(Debug, Clone)]
pub struct Cache {
    dir: PathBuf,
}

impl Cache {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Cache { dir: dir.into() }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn path(&self, key: &str) -> PathBuf {
        self.dir.join(&key[..2]).join(format!("{key}.json"))
    }

    pub async fn get(&self, key: &str) -> Option<Completion> {
        let bytes = tokio::fs::read(self.path(key)).await.ok()?;
        serde_json::from_slice(&bytes).ok()
    }

    /// Write atomically (temp file + rename) so concurrent runs and crashes
    /// never leave a half-written entry.
    pub async fn put(&self, key: &str, completion: &Completion) -> std::io::Result<()> {
        let path = self.path(key);
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let tmp = path.with_extension(format!("tmp{}", std::process::id()));
        tokio::fs::write(&tmp, serde_json::to_vec(completion)?).await?;
        tokio::fs::rename(&tmp, &path).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ProviderKind;

    fn provider(model: &str) -> ProviderConfig {
        ProviderConfig {
            kind: ProviderKind::OpenAi,
            model: model.into(),
            base_url: None,
            api_key_env: None,
            temperature: Some(0.0),
            max_tokens: 100,
            price_input_per_mtok: None,
            price_output_per_mtok: None,
        }
    }

    #[test]
    fn key_depends_on_model_and_messages() {
        let m = vec![Message {
            role: "user".into(),
            content: "hi".into(),
        }];
        let m2 = vec![Message {
            role: "user".into(),
            content: "hi!".into(),
        }];
        assert_eq!(cache_key(&provider("a"), &m), cache_key(&provider("a"), &m));
        assert_ne!(cache_key(&provider("a"), &m), cache_key(&provider("b"), &m));
        assert_ne!(
            cache_key(&provider("a"), &m),
            cache_key(&provider("a"), &m2)
        );
    }

    #[tokio::test]
    async fn round_trip() {
        let dir = std::env::temp_dir().join(format!("tally-cache-test-{}", std::process::id()));
        let cache = Cache::new(&dir);
        let key = "ab".repeat(32);
        assert!(cache.get(&key).await.is_none());
        let c = Completion {
            text: "out".into(),
            input_tokens: 3,
            output_tokens: 1,
        };
        cache.put(&key, &c).await.unwrap();
        assert_eq!(cache.get(&key).await, Some(c));
        std::fs::remove_dir_all(dir).ok();
    }
}
