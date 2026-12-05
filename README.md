# tally

**Fast, cached, concurrent LLM evals.** Define cases in JSONL and a model in TOML. tally runs every case in parallel, caches every completion, scores outputs with deterministic checks, and diffs runs so you can see exactly what regressed.

```bash
tally init                      # writes eval.toml + cases.jsonl
tally run eval.toml             # run, score, save
# capitals · openai gpt-4o-mini · 2026-12-05T03:14:15Z
#   pass rate  87.5%  (7/8 passed, 0 errors)
#   exact                87.5% pass · mean 0.875
#   length              100.0% pass · mean 1.000
#   0 cached · latency p50 412ms p95 690ms · 312 in / 16 out tokens · $0.0001 · 0.81s wall @ 16 concurrent

# change the prompt, run again, see what moved
tally run eval.toml --name shorter-prompt
tally diff capitals             # compares against the latest run
# pass rate 87.5% → 75.0% (-12.5 pts)
# 1 regressions · 0 fixes · 1 still failing · 6 unchanged passing · 3 outputs changed
#
# REGRESSED brazil
#   before: Brasília
#   after:  The capital of Brazil is Brasília.
#   ✗ exact: expected Brasília | Brasilia
```

## Why

An eval suite only helps if people run it on every change. It stops getting run when it's slow, costs money every time, or gives you one number with no way to see what changed. tally's defaults deal with all three:

- **Concurrent by default.** 16 requests in flight, with retries and exponential backoff on 429s and 5xxs (`Retry-After` respected).
- **Cached by default.** Completions are stored by a hash of model, parameters and exact messages. If you change a scorer, a threshold or the dataset's expected values, the re-run is instant and free. If you change the prompt or model, only the affected cases are re-run.
- **Diffs, not just scores.** Every run is saved. `tally diff` lists each regressed and fixed case with before and after outputs and the failing check.
- **CI-friendly.** `--min-pass 0.9` and `diff --fail-on-regression` set the exit code.

## Benchmark

200 cases against a mock OpenAI-compatible server with 200 ms latency, on a 2-core VM (`python bench/bench.py`):

| harness | seconds | vs sequential |
|---|---:|---:|
| Python loop, sequential | 40.27 | 1.0x |
| Python ThreadPool, 16 workers | 2.83 | 14.2x |
| tally, first run (16 concurrent) | 3.03 | 13.3x |
| tally, re-run after a scorer change (cached) | 0.01 | ~7,700x |

On a first run, model latency dominates. tally matches a well-written thread pool there, and the win over the typical sequential script comes from concurrency. The real difference is the second row onward. Iterating on scorers, expected answers and thresholds costs nothing, and the retries, caching, run history and diffs come built in instead of being re-implemented in every eval script.

## Providers

| `kind` | for |
|---|---|
| `openai` | OpenAI and any OpenAI-compatible endpoint: set `base_url` for vLLM, Ollama (`http://localhost:11434/v1`), LM Studio, Together, Groq, OpenRouter... |
| `anthropic` | Claude via the Messages API |
| `echo` | returns the rendered prompt; for checking configs and templates offline |

API keys come from `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`, or the variable named in `api_key_env`. Add `price_input_per_mtok` / `price_output_per_mtok` to get cost in the summary.

## Config

```toml
name = "invoice-extraction"
dataset = "cases.jsonl"

[provider]
kind = "anthropic"
model = "claude-haiku-4-5"
max_tokens = 300
temperature = 0.0

[run]
concurrency = 8
retries = 4
timeout_secs = 60
system = "Extract vendor, total and currency as JSON. Reply with JSON only."
template = "{{input}}"            # also {{expected}}, {{id}}, {{vars.NAME}}

[[scorers]]
kind = "json_valid"

[[scorers]]
name = "fields"
kind = "json_match"              # expected must be a subset of the output JSON

[[scorers]]
kind = "not_contains"
values = ["sorry", "I cannot"]
```

Cases are JSONL. `input` is a string (rendered through `template`) or a full message list, and `expected` is any JSON value:

```json
{"id": "acme", "input": "INVOICE from ACME Corp. Amount due: $1,250.00 USD", "expected": {"vendor": "ACME Corp", "total": 1250.0, "currency": "USD"}}
{"id": "chat", "input": [{"role": "user", "content": "What's 17 * 3?"}], "expected": 51}
```

See `examples/` for complete suites.

## Scorers

| kind | passes when | options |
|---|---|---|
| `exact` | output equals `expected` (trimmed, trailing period ignored); an array means any of them | `case_sensitive` |
| `contains` | output contains every string in `values` or `expected`; partial credit in `score` | `values`, `case_sensitive` |
| `not_contains` | output contains none of `values` | `values`, `case_sensitive` |
| `regex` | output matches | `pattern` |
| `json_valid` | output parses as JSON (code fences and surrounding prose tolerated) | |
| `json_match` | value at `path` equals `expected`, or `expected` is a subset of the output | `path` |
| `numeric` | last number in the output is within tolerance of `expected` (handles `1,234.5`) | `tolerance` |
| `similarity` | normalized Levenshtein similarity >= threshold; `score` is the similarity | `threshold` |
| `length` | within word/char limits | `min_words`, `max_words`, `max_chars` |

A case passes when the call succeeds and every scorer passes.

## CLI

```bash
tally run eval.toml [-d cases.jsonl] [-n 50] [-j 32] [--no-cache] [--name NAME] [--min-pass 0.9] [--show-failures]
tally diff BEFORE [AFTER] [--fail-on-regression] [--json]   # paths or run-name prefixes; AFTER defaults to latest
tally show [RUN] [--failed] [--json]
tally runs
tally init [DIR]
```

Runs and the cache live in `.tally/` (change it with `--home` or `TALLY_HOME`).

## Python

```python
import tally

run = tally.run("eval.toml")                       # or a TOML string, plus cases=[{...}, ...]
run["summary"]["pass_rate"], run["path"]
tally.diff(before_path, run["path"])["regressions"]
tally.score("about 3.14", "numeric", expected=3.1, tolerance=0.1)   # use a scorer directly
```

## Install

```bash
pip install tally-evals        # Python package, imported as `tally`
cargo install tally-evals     # the `tally` CLI
```

Prebuilt `tally` binaries for Linux, macOS and Windows are attached to each [GitHub release](https://github.com/yksanjo/tally/releases). Wheels are abi3, so one wheel covers Python 3.9+.

From source (needs Rust 1.80+):

```bash
pip install maturin && maturin develop --release
cargo install --path crates/tally-cli
```

## Development

```bash
cargo test                                   # unit tests + end-to-end runs against a mock HTTP server
maturin develop && pytest tests/python       # Python tests (local mock server, no API keys)
python bench/bench.py                        # harness benchmark
```

## Roadmap

- LLM-as-judge scorer with rubrics, using a separate (cached) judge model
- Multiple samples per case with pass@k and variance
- Side-by-side model comparison in one run
- HTML report
- Streaming progress to JSONL for very large suites
- Tool-use and agent trajectory evals

## License

MIT OR Apache-2.0
