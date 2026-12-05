# tally

**LLM evals that show you what regressed, and re-runs that cost nothing.** Every completion is cached, every run is saved, and `tally diff` lists each case that broke or got fixed, with the before and after output and the check that failed. Change a scorer, a threshold or an expected answer and the re-run is instant and free. Change the prompt and only the affected cases hit the API.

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

An eval suite only helps if people run it on every change. It stops getting run when it costs money every time, or when it gives you one number with no way to see what changed. tally is built around those two problems:

- **Diffs, not just scores.** Every run is saved. `tally diff` lists each regressed and fixed case with before and after outputs and the failing check, so a drop from 87.5% to 75% comes with the case that caused it.
- **Cached by default.** Completions are stored by a hash of model, parameters and exact messages. Iterating on scorers, thresholds and expected values never calls the model again. Changing the prompt or model re-runs only the cases whose requests changed. Each completion is cached as soon as it arrives, so an interrupted or crashed run resumes where it stopped.
- **Built for CI.** `--min-pass 0.9` and `diff --fail-on-regression` set the exit code, and `--json` output feeds whatever reports you already have.
- **Concurrent, with retries.** 16 requests in flight, exponential backoff on 429s and 5xxs, `Retry-After` respected.

## Benchmark

200 cases against a mock OpenAI-compatible server with 200 ms latency, on a 2-core VM (`python bench/bench.py`):

| harness | seconds | vs sequential |
|---|---:|---:|
| tally, re-run after a scorer change (cached) | 0.01 | ~7,700x |
| tally, first run (16 concurrent) | 3.03 | 13.3x |
| Python ThreadPool, 16 workers | 2.83 | 14.2x |
| Python loop, sequential | 40.27 | 1.0x |

The cached re-run is the number that matters day to day: tuning scorers and expected answers is free. On a first run, model latency dominates and tally is on par with a well-written thread pool. It is not faster there. What you get over a hand-rolled script is the caching, retries, run history and diffs without re-implementing them.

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
