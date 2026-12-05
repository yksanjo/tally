//! Python bindings for tally.

use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use tally_core::cache::Cache;
use tally_core::case::{load_cases, parse_cases, Case, Input};
use tally_core::config::EvalConfig;
use tally_core::report::{diff, Run};
use tally_core::runner::{run, RunOptions};
use tally_core::scorer::{Scorer, ScorerConfig};

create_exception!(
    _tally,
    TallyError,
    PyException,
    "Raised for invalid configs, datasets or runs."
);

fn err(e: impl std::fmt::Display) -> PyErr {
    TallyError::new_err(e.to_string())
}

/// Run an eval. ``config`` is a path to eval.toml, or TOML text when
/// ``config_is_text`` is true. Returns ``(run_json, saved_path or None)``.
#[pyfunction]
#[pyo3(signature = (config, dataset=None, cases_jsonl=None, limit=None, concurrency=None, cache=true, name=None, home=".tally", save=true, config_is_text=false))]
#[allow(clippy::too_many_arguments)]
fn run_eval(
    py: Python<'_>,
    config: String,
    dataset: Option<std::path::PathBuf>,
    cases_jsonl: Option<String>,
    limit: Option<usize>,
    concurrency: Option<usize>,
    cache: bool,
    name: Option<String>,
    home: &str,
    save: bool,
    config_is_text: bool,
) -> PyResult<(String, Option<String>)> {
    let cfg = if config_is_text {
        EvalConfig::parse(&config)
    } else {
        EvalConfig::load(&config)
    }
    .map_err(err)?;
    let home = std::path::PathBuf::from(home);
    let cases: Vec<Case> = match (cases_jsonl, dataset.or_else(|| cfg.dataset.clone())) {
        (Some(text), _) => parse_cases(&text).map_err(err)?,
        (None, Some(path)) => load_cases(&path).map_err(err)?,
        (None, None) => {
            return Err(TallyError::new_err(
                "no dataset: pass dataset= or set it in the config",
            ))
        }
    };
    let opts = RunOptions {
        cache: cache.then(|| Cache::new(home.join("cache"))),
        concurrency,
        limit,
        name,
    };
    let result = py.detach(|| {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(err)?;
        rt.block_on(run(&cfg, cases, opts, |_| {})).map_err(err)
    })?;
    let saved = if save {
        Some(
            result
                .save(home.join("runs"))
                .map_err(err)?
                .display()
                .to_string(),
        )
    } else {
        None
    };
    Ok((serde_json::to_string(&result).map_err(err)?, saved))
}

/// Diff two saved run files. Returns JSON.
#[pyfunction]
fn diff_runs(before: std::path::PathBuf, after: std::path::PathBuf) -> PyResult<String> {
    let d = diff(
        &Run::load(before).map_err(err)?,
        &Run::load(after).map_err(err)?,
    );
    serde_json::to_string(&d).map_err(err)
}

/// Score one output with a scorer given as TOML (e.g. ``kind = "exact"``)
/// against an ``expected`` JSON value. Returns JSON.
#[pyfunction]
#[pyo3(signature = (output, scorer_toml, expected_json=None))]
fn score_one(output: &str, scorer_toml: &str, expected_json: Option<&str>) -> PyResult<String> {
    let cfg: ScorerConfig = toml::from_str(scorer_toml).map_err(err)?;
    let scorer = Scorer::new(&cfg).map_err(err)?;
    let expected = match expected_json {
        Some(s) => Some(serde_json::from_str(s).map_err(err)?),
        None => None,
    };
    let case = Case {
        id: "adhoc".into(),
        input: Input::Text(String::new()),
        expected,
        vars: Default::default(),
    };
    serde_json::to_string(&scorer.score(output, &case)).map_err(err)
}

#[pymodule]
fn _tally(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_eval, m)?)?;
    m.add_function(wrap_pyfunction!(diff_runs, m)?)?;
    m.add_function(wrap_pyfunction!(score_one, m)?)?;
    m.add("TallyError", m.py().get_type::<TallyError>())?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
