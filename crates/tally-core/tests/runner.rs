//! End-to-end runs against a mock HTTP server.

use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{json, Value};
use tally_core::cache::Cache;
use tally_core::case::parse_cases;
use tally_core::config::EvalConfig;
use tally_core::report::diff;
use tally_core::runner::{run, RunOptions};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

const CASES: &str = r#"{"id":"fr","input":"France","expected":"Paris"}
{"id":"de","input":"Germany","expected":"Berlin"}
{"id":"jp","input":"Japan","expected":"Tokyo"}
{"id":"au","input":"Australia","expected":"Canberra"}"#;

/// Answers capital questions; deliberately wrong about Australia.
struct Capitals;

fn answer(prompt: &str) -> &'static str {
    match prompt {
        p if p.contains("France") => "Paris",
        p if p.contains("Germany") => "Berlin.",
        p if p.contains("Japan") => "tokyo",
        _ => "Sydney",
    }
}

impl Respond for Capitals {
    fn respond(&self, req: &Request) -> ResponseTemplate {
        let body: Value = serde_json::from_slice(&req.body).unwrap();
        let prompt = body["messages"].as_array().unwrap().last().unwrap()["content"]
            .as_str()
            .unwrap()
            .to_string();
        ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{"message": {"role": "assistant", "content": answer(&prompt)}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 2}
        }))
    }
}

fn config(base_url: &str, extra: &str) -> EvalConfig {
    EvalConfig::parse(&format!(
        r#"
        name = "capitals"
        [provider]
        kind = "openai"
        model = "test-model"
        base_url = "{base_url}"
        price_input_per_mtok = 1.0
        price_output_per_mtok = 2.0
        [run]
        concurrency = 4
        retries = 3
        system = "Answer with the city only."
        template = "Capital of {{{{input}}}}?"
        [[scorers]]
        kind = "exact"
        {extra}
        "#
    ))
    .unwrap()
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("tally-it-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

#[tokio::test]
async fn runs_scores_and_caches() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(Capitals)
        .mount(&server)
        .await;

    let cfg = config(&server.uri(), "");
    let cases = parse_cases(CASES).unwrap();
    let cache_dir = temp_dir("cache");
    let opts = RunOptions {
        cache: Some(Cache::new(&cache_dir)),
        ..Default::default()
    };

    let progress = AtomicUsize::new(0);
    let first = run(&cfg, cases.clone(), opts.clone(), |_| {
        progress.fetch_add(1, Ordering::SeqCst);
    })
    .await
    .unwrap();
    assert_eq!(progress.load(Ordering::SeqCst), 4);
    assert_eq!(
        first
            .results
            .iter()
            .map(|r| r.id.as_str())
            .collect::<Vec<_>>(),
        vec!["fr", "de", "jp", "au"]
    );
    assert_eq!(first.summary.passed, 3);
    assert_eq!(first.summary.cached, 0);
    assert_eq!(first.summary.input_tokens, 48);
    let cost = first.summary.cost_usd.unwrap();
    assert!((cost - (48.0 + 2.0 * 8.0) / 1e6).abs() < 1e-12);
    let au = &first.results[3];
    assert!(!au.pass);
    assert_eq!(au.output.as_deref(), Some("Sydney"));
    assert_eq!(server.received_requests().await.unwrap().len(), 4);

    // The system prompt and template were applied.
    let sent: Value =
        serde_json::from_slice(&server.received_requests().await.unwrap()[0].body).unwrap();
    assert_eq!(sent["messages"][0]["content"], "Answer with the city only.");
    assert!(sent["messages"][1]["content"]
        .as_str()
        .unwrap()
        .starts_with("Capital of "));

    // Second run: every completion comes from the cache.
    let second = run(&cfg, cases, opts, |_| {}).await.unwrap();
    assert_eq!(second.summary.cached, 4);
    assert_eq!(
        server.received_requests().await.unwrap().len(),
        4,
        "no new requests"
    );
    assert_eq!(second.summary.passed, 3);
    std::fs::remove_dir_all(cache_dir).ok();
}

#[tokio::test]
async fn changing_a_scorer_reuses_cache_and_diff_shows_fixes() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(Capitals)
        .mount(&server)
        .await;
    let cache_dir = temp_dir("rescore");
    let opts = RunOptions {
        cache: Some(Cache::new(&cache_dir)),
        ..Default::default()
    };
    let cases = parse_cases(CASES).unwrap();

    let strict = run(
        &config(&server.uri(), "case_sensitive = true"),
        cases.clone(),
        opts.clone(),
        |_| {},
    )
    .await
    .unwrap();
    let lenient = run(&config(&server.uri(), ""), cases, opts, |_| {})
        .await
        .unwrap();
    assert_eq!(
        server.received_requests().await.unwrap().len(),
        4,
        "rescoring must not call the API"
    );
    assert_eq!(strict.summary.passed, 2); // "tokyo" fails case-sensitive
    let d = diff(&strict, &lenient);
    assert_eq!(
        d.fixes.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(),
        vec!["jp"]
    );
    assert!(d.regressions.is_empty());
    std::fs::remove_dir_all(cache_dir).ok();
}

/// Fails with 429 twice, then succeeds.
struct Flaky(AtomicUsize);

impl Respond for Flaky {
    fn respond(&self, _: &Request) -> ResponseTemplate {
        if self.0.fetch_add(1, Ordering::SeqCst) < 2 {
            ResponseTemplate::new(429)
                .insert_header("retry-after", "0")
                .set_body_json(json!({"error": {"message": "slow down"}}))
        } else {
            ResponseTemplate::new(200)
                .set_body_json(json!({"choices": [{"message": {"content": "Paris"}}]}))
        }
    }
}

#[tokio::test]
async fn retries_rate_limits_then_succeeds() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(Flaky(AtomicUsize::new(0)))
        .mount(&server)
        .await;
    let cases = parse_cases(r#"{"input":"France","expected":"Paris"}"#).unwrap();
    let r = run(
        &config(&server.uri(), ""),
        cases,
        RunOptions::default(),
        |_| {},
    )
    .await
    .unwrap();
    assert!(r.results[0].pass, "{:?}", r.results[0].error);
    assert_eq!(server.received_requests().await.unwrap().len(), 3);
}

#[tokio::test]
async fn client_errors_are_recorded_not_retried() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(400).set_body_json(json!({"error": {"message": "bad model"}})),
        )
        .mount(&server)
        .await;
    let cases = parse_cases(CASES).unwrap();
    let r = run(
        &config(&server.uri(), ""),
        cases,
        RunOptions::default(),
        |_| {},
    )
    .await
    .unwrap();
    assert_eq!(r.summary.errors, 4);
    assert!(r.results[0].error.as_deref().unwrap().contains("bad model"));
    assert_eq!(
        server.received_requests().await.unwrap().len(),
        4,
        "400s must not be retried"
    );
}

#[tokio::test]
async fn anthropic_provider() {
    std::env::set_var("TALLY_TEST_ANTHROPIC_KEY", "sk-test");
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(header("x-api-key", "sk-test"))
        .and(header("anthropic-version", "2023-06-01"))
        .respond_with(|req: &Request| {
            let body: Value = serde_json::from_slice(&req.body).unwrap();
            assert_eq!(body["system"], "Be brief.");
            assert_eq!(body["messages"][0]["role"], "user");
            ResponseTemplate::new(200).set_body_json(json!({
                "content": [{"type": "text", "text": "Paris"}],
                "usage": {"input_tokens": 7, "output_tokens": 1}
            }))
        })
        .mount(&server)
        .await;
    let cfg = EvalConfig::parse(&format!(
        r#"
        [provider]
        kind = "anthropic"
        model = "claude-test"
        base_url = "{}"
        api_key_env = "TALLY_TEST_ANTHROPIC_KEY"
        [run]
        system = "Be brief."
        [[scorers]]
        kind = "exact"
        "#,
        server.uri()
    ))
    .unwrap();
    let cases = parse_cases(r#"{"input":"Capital of France?","expected":"Paris"}"#).unwrap();
    let r = run(&cfg, cases, RunOptions::default(), |_| {})
        .await
        .unwrap();
    assert!(r.results[0].pass, "{:?}", r.results[0].error);
    assert_eq!(r.summary.input_tokens, 7);
}

#[tokio::test]
async fn echo_provider_works_offline_with_limit() {
    let cfg = EvalConfig::parse(
        "[provider]\nkind = \"echo\"\n[[scorers]]\nkind = \"contains\"\nvalues = [\"France\"]",
    )
    .unwrap();
    let cases = parse_cases(CASES).unwrap();
    let r = run(
        &cfg,
        cases,
        RunOptions {
            limit: Some(2),
            ..Default::default()
        },
        |_| {},
    )
    .await
    .unwrap();
    assert_eq!(r.results.len(), 2);
    assert_eq!(r.summary.passed, 1);
}

#[test]
fn example_configs_and_datasets_parse() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
    for name in ["capitals", "extraction"] {
        let cfg = EvalConfig::load(root.join(name).join("eval.toml")).unwrap();
        let cases = tally_core::case::load_cases(cfg.dataset.as_ref().unwrap()).unwrap();
        assert!(!cases.is_empty(), "{name}");
    }
}

/// Answers France and Germany right away; Japan and Australia hang, so the
/// run can be cut off partway.
struct HangsOnTwo;

impl Respond for HangsOnTwo {
    fn respond(&self, req: &Request) -> ResponseTemplate {
        let prompt = String::from_utf8_lossy(&req.body).to_string();
        let ok = ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{"message": {"role": "assistant", "content": answer(&prompt)}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 2}
        }));
        if prompt.contains("Japan") || prompt.contains("Australia") {
            ok.set_delay(std::time::Duration::from_secs(60))
        } else {
            ok
        }
    }
}

#[tokio::test]
async fn interrupted_run_resumes_from_cache() {
    let server = MockServer::start().await;
    // The cache key includes base_url, so both runs use the same server.
    let cfg = config(&server.uri(), "");
    let cases = parse_cases(CASES).unwrap();
    let cache_dir = temp_dir("resume");
    let opts = RunOptions {
        cache: Some(Cache::new(&cache_dir)),
        ..Default::default()
    };

    // First run: two cases finish, then the run is dropped mid-flight,
    // as if the process were killed.
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(HangsOnTwo)
        .mount(&server)
        .await;
    let interrupted = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        run(&cfg, cases.clone(), opts.clone(), |_| {}),
    )
    .await;
    assert!(interrupted.is_err(), "run should have been cut off");

    // Re-run with a healthy server: only the two unfinished cases are
    // sent; the finished ones come from the cache.
    server.reset().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(Capitals)
        .mount(&server)
        .await;
    let resumed = run(&cfg, cases, opts, |_| {}).await.unwrap();
    assert_eq!(resumed.summary.cached, 2);
    let sent: Vec<String> = server
        .received_requests()
        .await
        .unwrap()
        .iter()
        .map(|r| String::from_utf8_lossy(&r.body).to_string())
        .collect();
    assert_eq!(sent.len(), 2, "only unfinished cases re-sent");
    assert!(sent
        .iter()
        .all(|b| b.contains("Japan") || b.contains("Australia")));
    assert_eq!(resumed.summary.passed, 3);
    std::fs::remove_dir_all(cache_dir).ok();
}
