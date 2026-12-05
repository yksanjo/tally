//! # tally-core
//!
//! Fast LLM evals. Point it at a dataset of cases and a model; it runs every
//! case concurrently, caches every completion on disk (so re-runs after a
//! scorer change are instant), scores outputs with deterministic checks, and
//! diffs runs so you can see exactly which cases regressed.
//!
//! * [`config`]: the `eval.toml` format.
//! * [`case`]: dataset cases (JSONL) and prompt templating.
//! * [`provider`]: OpenAI-compatible and Anthropic APIs, plus an offline
//!   `echo` provider, with retries and backoff.
//! * [`cache`]: content-addressed completion cache.
//! * [`scorer`]: exact, contains, regex, JSON, numeric and similarity checks.
//! * [`runner`]: concurrent execution.
//! * [`report`]: summaries, saved runs and diffs.

pub mod cache;
pub mod case;
pub mod config;
pub mod provider;
pub mod report;
pub mod runner;
pub mod scorer;

/// Errors produced by tally.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid config: {0}")]
    Config(String),
    #[error("invalid dataset line {line}: {message}")]
    Dataset { line: usize, message: String },
    #[error("provider error: {0}")]
    Provider(String),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, Error>;
