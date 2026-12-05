//! Run summaries, saved runs and diffs.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::config::{EvalConfig, ProviderConfig};
use crate::runner::CaseResult;
use crate::Result;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunMeta {
    pub name: String,
    pub provider: String,
    pub model: String,
    /// UTC timestamp, e.g. `2026-12-05T03:14:15Z`.
    pub started_at: String,
    pub wall_ms: u64,
    pub concurrency: usize,
    pub system: Option<String>,
    pub template: Option<String>,
}

impl RunMeta {
    pub fn new(
        name: String,
        cfg: &EvalConfig,
        started: SystemTime,
        wall_ms: u64,
        concurrency: usize,
    ) -> RunMeta {
        RunMeta {
            name,
            provider: format!("{:?}", cfg.provider.kind).to_lowercase(),
            model: cfg.provider.model.clone(),
            started_at: iso8601(started),
            wall_ms,
            concurrency,
            system: cfg.run.system.clone(),
            template: cfg.run.template.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScorerSummary {
    pub name: String,
    pub pass_rate: f64,
    pub mean_score: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Summary {
    pub cases: usize,
    pub passed: usize,
    pub failed: usize,
    /// Cases where the API call itself failed.
    pub errors: usize,
    pub pass_rate: f64,
    pub scorers: Vec<ScorerSummary>,
    pub cached: usize,
    /// Latency percentiles over non-cached calls.
    pub latency_p50_ms: u64,
    pub latency_p95_ms: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
}

impl Summary {
    pub fn compute(
        results: &[CaseResult],
        scorer_names: &[String],
        provider: &ProviderConfig,
    ) -> Summary {
        let cases = results.len();
        let passed = results.iter().filter(|r| r.pass).count();
        let errors = results.iter().filter(|r| r.error.is_some()).count();
        let scored: Vec<&CaseResult> = results.iter().filter(|r| r.error.is_none()).collect();
        let scorers = scorer_names
            .iter()
            .enumerate()
            .map(|(i, name)| {
                let n = scored.len().max(1) as f64;
                let pass = scored
                    .iter()
                    .filter(|r| r.scores.get(i).map(|s| s.pass).unwrap_or(false))
                    .count();
                let total: f64 = scored
                    .iter()
                    .filter_map(|r| r.scores.get(i).map(|s| s.score))
                    .sum();
                ScorerSummary {
                    name: name.clone(),
                    pass_rate: pass as f64 / n,
                    mean_score: total / n,
                }
            })
            .collect();
        let mut latencies: Vec<u64> = results
            .iter()
            .filter(|r| !r.cached && r.error.is_none())
            .map(|r| r.latency_ms)
            .collect();
        latencies.sort_unstable();
        let pct = |p: f64| {
            if latencies.is_empty() {
                0
            } else {
                latencies[((latencies.len() - 1) as f64 * p).round() as usize]
            }
        };
        let input_tokens: u64 = results.iter().map(|r| r.input_tokens).sum();
        let output_tokens: u64 = results.iter().map(|r| r.output_tokens).sum();
        let cost_usd = match (
            provider.price_input_per_mtok,
            provider.price_output_per_mtok,
        ) {
            (None, None) => None,
            (i, o) => Some(
                input_tokens as f64 / 1e6 * i.unwrap_or(0.0)
                    + output_tokens as f64 / 1e6 * o.unwrap_or(0.0),
            ),
        };
        Summary {
            cases,
            passed,
            failed: cases - passed,
            errors,
            pass_rate: if cases == 0 {
                0.0
            } else {
                passed as f64 / cases as f64
            },
            scorers,
            cached: results.iter().filter(|r| r.cached).count(),
            latency_p50_ms: pct(0.5),
            latency_p95_ms: pct(0.95),
            input_tokens,
            output_tokens,
            cost_usd,
        }
    }
}

/// A complete eval run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Run {
    pub meta: RunMeta,
    pub summary: Summary,
    pub results: Vec<CaseResult>,
}

impl Run {
    /// Save as `<dir>/<name>-<timestamp>.json` and return the path.
    pub fn save(&self, dir: impl AsRef<Path>) -> Result<PathBuf> {
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir)?;
        let stamp: String = self
            .meta
            .started_at
            .chars()
            .filter(|c| c.is_ascii_digit())
            .collect();
        let safe: String = self
            .meta
            .name
            .chars()
            .map(|c| {
                if c.is_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '-'
                }
            })
            .collect();
        let mut path = dir.join(format!("{safe}-{stamp}.json"));
        let mut n = 1;
        while path.exists() {
            path = dir.join(format!("{safe}-{stamp}-{n}.json"));
            n += 1;
        }
        std::fs::write(&path, serde_json::to_vec_pretty(self)?)?;
        Ok(path)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Run> {
        Ok(serde_json::from_slice(&std::fs::read(path)?)?)
    }
}

/// One case that changed status between runs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaseChange {
    pub id: String,
    pub before: Option<String>,
    pub after: Option<String>,
    /// Scorers (or the error) that fail in the run where the case fails.
    pub failing: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Diff {
    pub before: String,
    pub after: String,
    pub pass_rate_before: f64,
    pub pass_rate_after: f64,
    /// Passed before, fail now.
    pub regressions: Vec<CaseChange>,
    /// Failed before, pass now.
    pub fixes: Vec<CaseChange>,
    pub still_failing: usize,
    pub unchanged_passing: usize,
    /// Cases whose output text changed, regardless of status.
    pub outputs_changed: usize,
    pub only_before: Vec<String>,
    pub only_after: Vec<String>,
}

fn failing(r: &CaseResult) -> Vec<String> {
    match &r.error {
        Some(e) => vec![format!("error: {e}")],
        None => r
            .scores
            .iter()
            .filter(|s| !s.pass)
            .map(|s| match &s.detail {
                Some(d) => format!("{}: {d}", s.scorer),
                None => s.scorer.clone(),
            })
            .collect(),
    }
}

/// Compare two runs case by case (matched on `id`).
pub fn diff(before: &Run, after: &Run) -> Diff {
    let b: HashMap<&str, &CaseResult> = before.results.iter().map(|r| (r.id.as_str(), r)).collect();
    let a: HashMap<&str, &CaseResult> = after.results.iter().map(|r| (r.id.as_str(), r)).collect();
    let mut d = Diff {
        before: before.meta.name.clone(),
        after: after.meta.name.clone(),
        pass_rate_before: before.summary.pass_rate,
        pass_rate_after: after.summary.pass_rate,
        regressions: Vec::new(),
        fixes: Vec::new(),
        still_failing: 0,
        unchanged_passing: 0,
        outputs_changed: 0,
        only_before: before
            .results
            .iter()
            .filter(|r| !a.contains_key(r.id.as_str()))
            .map(|r| r.id.clone())
            .collect(),
        only_after: after
            .results
            .iter()
            .filter(|r| !b.contains_key(r.id.as_str()))
            .map(|r| r.id.clone())
            .collect(),
    };
    for new in &after.results {
        let Some(old) = b.get(new.id.as_str()) else {
            continue;
        };
        if old.output != new.output {
            d.outputs_changed += 1;
        }
        let change = |failing_side: &CaseResult| CaseChange {
            id: new.id.clone(),
            before: old.output.clone(),
            after: new.output.clone(),
            failing: failing(failing_side),
        };
        match (old.pass, new.pass) {
            (true, false) => d.regressions.push(change(new)),
            (false, true) => d.fixes.push(change(old)),
            (false, false) => d.still_failing += 1,
            (true, true) => d.unchanged_passing += 1,
        }
    }
    d
}

/// Format a time as an RFC 3339 UTC timestamp without external crates.
pub fn iso8601(t: SystemTime) -> String {
    let secs = t
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0) as i64;
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // Civil-from-days (Howard Hinnant).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + if month <= 2 { 1 } else { 0 };
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::case::Input;
    use crate::scorer::Score;
    use std::time::Duration;

    #[test]
    fn iso_dates() {
        assert_eq!(iso8601(UNIX_EPOCH), "1970-01-01T00:00:00Z");
        assert_eq!(
            iso8601(UNIX_EPOCH + Duration::from_secs(1_796_440_455)),
            "2026-12-05T03:14:15Z"
        );
        assert_eq!(
            iso8601(UNIX_EPOCH + Duration::from_secs(951_782_400)),
            "2000-02-29T00:00:00Z"
        );
    }

    fn result(id: &str, output: &str, pass: bool) -> CaseResult {
        CaseResult {
            id: id.into(),
            input: Input::Text("q".into()),
            expected: None,
            output: Some(output.into()),
            error: None,
            scores: vec![Score {
                scorer: "exact".into(),
                pass,
                score: pass as u8 as f64,
                detail: None,
            }],
            pass,
            latency_ms: 10,
            cached: false,
            input_tokens: 5,
            output_tokens: 1,
        }
    }

    fn run(name: &str, results: Vec<CaseResult>) -> Run {
        let provider: ProviderConfig = toml::from_str("kind = 'echo'").unwrap();
        let summary = Summary::compute(&results, &["exact".into()], &provider);
        Run {
            meta: RunMeta {
                name: name.into(),
                provider: "echo".into(),
                model: String::new(),
                started_at: iso8601(UNIX_EPOCH),
                wall_ms: 0,
                concurrency: 1,
                system: None,
                template: None,
            },
            summary,
            results,
        }
    }

    #[test]
    fn diff_classifies_changes() {
        let a = run(
            "a",
            vec![
                result("1", "x", true),
                result("2", "y", false),
                result("3", "z", true),
                result("4", "w", false),
            ],
        );
        let b = run(
            "b",
            vec![
                result("1", "x", true),
                result("2", "y2", true),
                result("3", "z2", false),
                result("5", "v", true),
            ],
        );
        let d = diff(&a, &b);
        assert_eq!(
            d.regressions
                .iter()
                .map(|c| c.id.as_str())
                .collect::<Vec<_>>(),
            vec!["3"]
        );
        assert_eq!(
            d.fixes.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(),
            vec!["2"]
        );
        assert_eq!(d.regressions[0].failing, vec!["exact"]);
        assert_eq!(
            (d.unchanged_passing, d.still_failing, d.outputs_changed),
            (1, 0, 2)
        );
        assert_eq!(d.only_before, vec!["4"]);
        assert_eq!(d.only_after, vec!["5"]);
        assert_eq!(a.summary.pass_rate, 0.5);
    }

    #[test]
    fn save_and_load() {
        let dir = std::env::temp_dir().join(format!("tally-runs-{}", std::process::id()));
        let r = run("my run", vec![result("1", "x", true)]);
        let p1 = r.save(&dir).unwrap();
        let p2 = r.save(&dir).unwrap();
        assert_ne!(p1, p2, "second save must not overwrite");
        assert_eq!(Run::load(&p1).unwrap(), r);
        assert!(p1
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("my-run-"));
        std::fs::remove_dir_all(dir).ok();
    }
}
