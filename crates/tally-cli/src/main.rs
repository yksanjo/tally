use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use indicatif::{ProgressBar, ProgressStyle};
use tally_core::cache::Cache;
use tally_core::case::{load_cases, Input};
use tally_core::config::EvalConfig;
use tally_core::report::{diff, Diff, Run};
use tally_core::runner::{run, RunOptions};

const DEFAULT_HOME: &str = ".tally";

#[derive(Parser)]
#[command(
    name = "tally",
    version,
    about = "LLM evals with run diffs and a completion cache"
)]
struct Cli {
    /// Where runs and the cache live.
    #[arg(long, global = true, default_value = DEFAULT_HOME, env = "TALLY_HOME")]
    home: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Write an example eval.toml and cases.jsonl to get started.
    Init {
        #[arg(default_value = ".")]
        dir: PathBuf,
    },
    /// Run an eval.
    Run {
        config: PathBuf,
        /// Dataset (overrides `dataset` in the config).
        #[arg(short, long)]
        dataset: Option<PathBuf>,
        /// Only run the first N cases.
        #[arg(short = 'n', long)]
        limit: Option<usize>,
        /// Concurrent requests (overrides `run.concurrency`).
        #[arg(short = 'j', long)]
        concurrency: Option<usize>,
        /// Ignore and don't write the completion cache.
        #[arg(long)]
        no_cache: bool,
        /// Name for this run (defaults to the config name).
        #[arg(long)]
        name: Option<String>,
        /// Exit non-zero if the pass rate is below this (0-1). For CI.
        #[arg(long)]
        min_pass: Option<f64>,
        /// Print every failing case.
        #[arg(long)]
        show_failures: bool,
    },
    /// Compare two runs: regressions, fixes and pass-rate change.
    Diff {
        /// Earlier run (path or run name prefix in the runs directory).
        before: String,
        /// Later run (defaults to the most recent run).
        after: Option<String>,
        /// Exit non-zero if any case regressed. For CI.
        #[arg(long)]
        fail_on_regression: bool,
        #[arg(long)]
        json: bool,
    },
    /// Show a saved run.
    Show {
        /// Run path or name prefix (defaults to the most recent run).
        run: Option<String>,
        /// Only failing cases.
        #[arg(long)]
        failed: bool,
        #[arg(long)]
        json: bool,
    },
    /// List saved runs.
    Runs,
}

#[tokio::main]
async fn main() -> Result<()> {
    reset_sigpipe();
    let cli = Cli::parse();
    let runs_dir = cli.home.join("runs");
    match cli.command {
        Command::Init { dir } => init(&dir),
        Command::Run {
            config,
            dataset,
            limit,
            concurrency,
            no_cache,
            name,
            min_pass,
            show_failures,
        } => {
            let cfg = EvalConfig::load(&config)
                .with_context(|| format!("loading {}", config.display()))?;
            let dataset = dataset
                .or_else(|| cfg.dataset.clone())
                .context("no dataset: pass --dataset or set `dataset` in the config")?;
            let cases =
                load_cases(&dataset).with_context(|| format!("loading {}", dataset.display()))?;
            let total = limit.map(|l| l.min(cases.len())).unwrap_or(cases.len());

            let bar = ProgressBar::new(total as u64);
            bar.set_style(
                ProgressStyle::with_template("{spinner} [{bar:30}] {pos}/{len} {msg} · {elapsed}")
                    .expect("valid template")
                    .progress_chars("=> "),
            );
            let cache = (!no_cache).then(|| Cache::new(cli.home.join("cache")));
            let opts = RunOptions {
                cache,
                concurrency,
                limit,
                name,
            };
            let result = run(&cfg, cases, opts, |r| {
                bar.inc(1);
                if !r.pass {
                    bar.set_message(format!("last fail: {}", r.id));
                }
            })
            .await?;
            bar.finish_and_clear();

            let path = result.save(&runs_dir)?;
            if show_failures {
                print_cases(&result, true);
            }
            print_summary(&result);
            println!("saved {}", path.display());
            if let Some(min) = min_pass {
                if result.summary.pass_rate < min {
                    eprintln!(
                        "pass rate {:.1}% is below --min-pass {:.1}%",
                        result.summary.pass_rate * 100.0,
                        min * 100.0
                    );
                    std::process::exit(1);
                }
            }
            Ok(())
        }
        Command::Diff {
            before,
            after,
            fail_on_regression,
            json,
        } => {
            let before_path = resolve_run(&runs_dir, Some(&before))?;
            let after_path = resolve_run(&runs_dir, after.as_deref())?;
            if before_path == after_path {
                bail!(
                    "both sides resolve to the same run: {}",
                    before_path.display()
                );
            }
            let d = diff(&Run::load(&before_path)?, &Run::load(&after_path)?);
            if json {
                println!("{}", serde_json::to_string_pretty(&d)?);
            } else {
                print_diff(&d, &before_path, &after_path);
            }
            if fail_on_regression && !d.regressions.is_empty() {
                std::process::exit(1);
            }
            Ok(())
        }
        Command::Show { run, failed, json } => {
            let path = resolve_run(&runs_dir, run.as_deref())?;
            let r = Run::load(&path)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&r)?);
            } else {
                print_cases(&r, failed);
                print_summary(&r);
            }
            Ok(())
        }
        Command::Runs => {
            for path in list_runs(&runs_dir)? {
                if let Ok(r) = Run::load(&path) {
                    println!(
                        "{}  {:>6.1}%  {:>4} cases  {}  {}",
                        r.meta.started_at,
                        r.summary.pass_rate * 100.0,
                        r.summary.cases,
                        r.meta.model,
                        path.file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or_default()
                    );
                }
            }
            Ok(())
        }
    }
}

fn list_runs(dir: &Path) -> Result<Vec<PathBuf>> {
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut runs: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().map(|e| e == "json").unwrap_or(false))
        .collect();
    runs.sort_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok());
    Ok(runs)
}

/// Accept a file path, or the newest run whose file name starts with the
/// given prefix, or (for `None`) the newest run overall.
fn resolve_run(dir: &Path, spec: Option<&str>) -> Result<PathBuf> {
    if let Some(s) = spec {
        let p = PathBuf::from(s);
        if p.is_file() {
            return Ok(p);
        }
    }
    let runs = list_runs(dir)?;
    let found = match spec {
        None => runs.last().cloned(),
        Some(prefix) => runs
            .iter()
            .rev()
            .find(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n.starts_with(prefix))
                    .unwrap_or(false)
            })
            .cloned(),
    };
    found.with_context(|| match spec {
        Some(s) => format!("no run matching {s:?} in {}", dir.display()),
        None => format!("no runs in {} yet", dir.display()),
    })
}

fn input_preview(input: &Input) -> String {
    let text = match input {
        Input::Text(t) => t.clone(),
        Input::Messages(m) => m.last().map(|m| m.content.clone()).unwrap_or_default(),
    };
    truncate(&text, 80)
}

fn truncate(s: &str, n: usize) -> String {
    let flat: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= n {
        flat
    } else {
        format!("{}…", flat.chars().take(n).collect::<String>())
    }
}

fn print_cases(r: &Run, failed_only: bool) {
    for c in r.results.iter().filter(|c| !failed_only || !c.pass) {
        println!(
            "{} {}  {}",
            if c.pass { "PASS" } else { "FAIL" },
            c.id,
            input_preview(&c.input)
        );
        if let Some(e) = &c.error {
            println!("     error: {e}");
            continue;
        }
        println!(
            "     output: {}",
            truncate(c.output.as_deref().unwrap_or(""), 120)
        );
        for s in c.scores.iter().filter(|s| !s.pass) {
            println!(
                "     ✗ {}{}",
                s.scorer,
                s.detail
                    .as_ref()
                    .map(|d| format!(": {d}"))
                    .unwrap_or_default()
            );
        }
    }
}

fn print_summary(r: &Run) {
    let s = &r.summary;
    println!();
    println!(
        "{} · {} {} · {}",
        r.meta.name, r.meta.provider, r.meta.model, r.meta.started_at
    );
    println!(
        "  pass rate  {:.1}%  ({}/{} passed, {} errors)",
        s.pass_rate * 100.0,
        s.passed,
        s.cases,
        s.errors
    );
    for sc in &s.scorers {
        println!(
            "  {:<18} {:>6.1}% pass · mean {:.3}",
            sc.name,
            sc.pass_rate * 100.0,
            sc.mean_score
        );
    }
    println!(
        "  {} cached · latency p50 {}ms p95 {}ms · {} in / {} out tokens{} · {:.2}s wall @ {} concurrent",
        s.cached,
        s.latency_p50_ms,
        s.latency_p95_ms,
        s.input_tokens,
        s.output_tokens,
        s.cost_usd.map(|c| format!(" · ${c:.4}")).unwrap_or_default(),
        r.meta.wall_ms as f64 / 1000.0,
        r.meta.concurrency
    );
}

fn print_diff(d: &Diff, before: &Path, after: &Path) {
    let name = |p: &Path| {
        p.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_string()
    };
    println!("{} → {}", name(before), name(after));
    let delta = (d.pass_rate_after - d.pass_rate_before) * 100.0;
    println!(
        "pass rate {:.1}% → {:.1}% ({}{:.1} pts)",
        d.pass_rate_before * 100.0,
        d.pass_rate_after * 100.0,
        if delta >= 0.0 { "+" } else { "" },
        delta
    );
    println!(
        "{} regressions · {} fixes · {} still failing · {} unchanged passing · {} outputs changed",
        d.regressions.len(),
        d.fixes.len(),
        d.still_failing,
        d.unchanged_passing,
        d.outputs_changed
    );
    for (title, list) in [("REGRESSED", &d.regressions), ("FIXED", &d.fixes)] {
        for c in list.iter() {
            println!("\n{title} {}", c.id);
            println!(
                "  before: {}",
                truncate(c.before.as_deref().unwrap_or("(error)"), 100)
            );
            println!(
                "  after:  {}",
                truncate(c.after.as_deref().unwrap_or("(error)"), 100)
            );
            for f in &c.failing {
                println!("  ✗ {f}");
            }
        }
    }
    if !d.only_before.is_empty() || !d.only_after.is_empty() {
        println!(
            "\n{} cases only in before, {} only in after",
            d.only_before.len(),
            d.only_after.len()
        );
    }
}

const EXAMPLE_CONFIG: &str = r#"name = "capitals"
dataset = "cases.jsonl"

[provider]
# openai works with any OpenAI-compatible server: set base_url for vLLM,
# Ollama (http://localhost:11434/v1), Together, Groq, OpenRouter...
# Use kind = "anthropic" for Claude, or "echo" to try this offline.
kind = "echo"
model = "gpt-4o-mini"
temperature = 0.0
max_tokens = 64
# price_input_per_mtok = 0.15
# price_output_per_mtok = 0.60

[run]
concurrency = 16
system = "Answer with just the city name."
template = "What is the capital of {{input}}?"

[[scorers]]
kind = "exact"

[[scorers]]
kind = "length"
max_words = 3
"#;

const EXAMPLE_CASES: &str = r#"{"id": "france", "input": "France", "expected": "Paris"}
{"id": "japan", "input": "Japan", "expected": "Tokyo"}
{"id": "australia", "input": "Australia", "expected": "Canberra"}
{"id": "canada", "input": "Canada", "expected": "Ottawa"}
{"id": "brazil", "input": "Brazil", "expected": "Brasília"}
"#;

fn init(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    for (name, body) in [
        ("eval.toml", EXAMPLE_CONFIG),
        ("cases.jsonl", EXAMPLE_CASES),
    ] {
        let path = dir.join(name);
        if path.exists() {
            println!("exists, skipped: {}", path.display());
        } else {
            std::fs::write(&path, body)?;
            println!("wrote {}", path.display());
        }
    }
    println!(
        "\nnext: run `tally run eval.toml`. The echo provider returns your prompt, so cases fail"
    );
    println!("until you set provider.kind to openai or anthropic (with an API key).");
    Ok(())
}

/// Exit quietly when stdout is closed early (for example when piped into `head`) instead of
/// panicking with "broken pipe", like standard Unix tools.
fn reset_sigpipe() {
    #[cfg(unix)]
    // SAFETY: restoring the default SIGPIPE disposition at startup, before
    // any threads are spawned.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
}
