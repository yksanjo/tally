//! Concurrent eval execution.

use std::time::{Duration, Instant};

use futures::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::cache::{cache_key, Cache};
use crate::case::{build_messages, Case, Input};
use crate::config::EvalConfig;
use crate::provider::Provider;
use crate::report::{Run, RunMeta, Summary};
use crate::scorer::{Score, Scorer};
use crate::Result;

/// Per-run overrides.
#[derive(Debug, Clone, Default)]
pub struct RunOptions {
    /// Completion cache; `None` disables caching.
    pub cache: Option<Cache>,
    /// Override `run.concurrency`.
    pub concurrency: Option<usize>,
    /// Only run the first N cases.
    pub limit: Option<usize>,
    /// Override the run name (defaults to the config `name`).
    pub name: Option<String>,
}

/// Everything recorded about one case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaseResult {
    pub id: String,
    pub input: Input,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub scores: Vec<Score>,
    /// True if the call succeeded and every scorer passed.
    pub pass: bool,
    /// Wall time of the API call (0 for cache hits).
    pub latency_ms: u64,
    pub cached: bool,
    pub input_tokens: u64,
    pub output_tokens: u64,
}

/// Run every case and score it. Results come back in dataset order;
/// `on_result` is called as each case finishes (for progress bars).
pub async fn run<F>(
    cfg: &EvalConfig,
    mut cases: Vec<Case>,
    opts: RunOptions,
    on_result: F,
) -> Result<Run>
where
    F: Fn(&CaseResult) + Send + Sync,
{
    if let Some(limit) = opts.limit {
        cases.truncate(limit);
    }
    let scorers: Vec<Scorer> = cfg.scorers.iter().map(Scorer::new).collect::<Result<_>>()?;
    let provider = Provider::new(
        &cfg.provider,
        Duration::from_secs(cfg.run.timeout_secs),
        cfg.run.retries,
    )?;
    let concurrency = opts.concurrency.unwrap_or(cfg.run.concurrency).max(1);
    let started = std::time::SystemTime::now();
    let wall = Instant::now();

    let on_result = &on_result;
    let provider = &provider;
    let scorers = &scorers;
    let cache = opts.cache.as_ref();
    let mut results: Vec<(usize, CaseResult)> = stream::iter(cases.into_iter().enumerate())
        .map(|(idx, case)| async move {
            let messages = build_messages(
                &case,
                cfg.run.system.as_deref(),
                cfg.run.template.as_deref(),
            );
            let key = cache_key(&cfg.provider, &messages);

            let mut cached = false;
            let mut latency_ms = 0;
            let outcome = match cache {
                Some(c) => match c.get(&key).await {
                    Some(hit) => {
                        cached = true;
                        Ok(hit)
                    }
                    None => {
                        let t = Instant::now();
                        let r = provider.complete(&messages).await;
                        latency_ms = t.elapsed().as_millis() as u64;
                        if let Ok(done) = &r {
                            // A failed cache write shouldn't fail the eval.
                            let _ = c.put(&key, done).await;
                        }
                        r
                    }
                },
                None => {
                    let t = Instant::now();
                    let r = provider.complete(&messages).await;
                    latency_ms = t.elapsed().as_millis() as u64;
                    r
                }
            };

            let result = match outcome {
                Ok(completion) => {
                    let scores: Vec<Score> = scorers
                        .iter()
                        .map(|s| s.score(&completion.text, &case))
                        .collect();
                    CaseResult {
                        pass: scores.iter().all(|s| s.pass),
                        id: case.id,
                        input: case.input,
                        expected: case.expected,
                        output: Some(completion.text),
                        error: None,
                        scores,
                        latency_ms,
                        cached,
                        input_tokens: completion.input_tokens,
                        output_tokens: completion.output_tokens,
                    }
                }
                Err(e) => CaseResult {
                    id: case.id,
                    input: case.input,
                    expected: case.expected,
                    output: None,
                    error: Some(e.to_string()),
                    scores: Vec::new(),
                    pass: false,
                    latency_ms,
                    cached: false,
                    input_tokens: 0,
                    output_tokens: 0,
                },
            };
            on_result(&result);
            (idx, result)
        })
        .buffer_unordered(concurrency)
        .collect()
        .await;

    results.sort_by_key(|(i, _)| *i);
    let results: Vec<CaseResult> = results.into_iter().map(|(_, r)| r).collect();
    let summary = Summary::compute(
        &results,
        &scorers
            .iter()
            .map(|s| s.name().to_string())
            .collect::<Vec<_>>(),
        &cfg.provider,
    );
    let meta = RunMeta::new(
        opts.name.unwrap_or_else(|| cfg.name.clone()),
        cfg,
        started,
        wall.elapsed().as_millis() as u64,
        concurrency,
    );
    Ok(Run {
        meta,
        summary,
        results,
    })
}
