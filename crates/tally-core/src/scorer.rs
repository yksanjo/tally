//! Deterministic scorers.
//!
//! Each scorer turns `(output, case)` into a score in `[0, 1]` and a pass /
//! fail. They are cheap, reproducible and free, so they can run on every
//! change; reach for an LLM judge only for what these can't express.
//!
//! | kind | passes when |
//! |---|---|
//! | `exact` | output equals `expected` after trimming (case-insensitive by default); an array means any of them |
//! | `contains` | output contains every string in `values` (or in `expected`) |
//! | `not_contains` | output contains none of `values` |
//! | `regex` | output matches `pattern` |
//! | `json_valid` | output parses as JSON (code fences are stripped) |
//! | `json_match` | JSON output at `path` equals `expected`; without a path, `expected` must be a subset of the output |
//! | `numeric` | last number in the output is within `tolerance` of `expected` |
//! | `similarity` | normalized Levenshtein similarity to `expected` >= `threshold` (score is the similarity) |
//! | `length` | output is within `min_words` / `max_words` / `max_chars` |

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::case::Case;
use crate::{Error, Result};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScorerKind {
    Exact {
        #[serde(default)]
        case_sensitive: bool,
    },
    Contains {
        #[serde(default)]
        values: Option<Vec<String>>,
        #[serde(default)]
        case_sensitive: bool,
    },
    NotContains {
        values: Vec<String>,
        #[serde(default)]
        case_sensitive: bool,
    },
    Regex {
        #[serde(default)]
        pattern: Option<String>,
    },
    JsonValid,
    JsonMatch {
        #[serde(default)]
        path: Option<String>,
    },
    Numeric {
        #[serde(default = "default_tolerance")]
        tolerance: f64,
    },
    Similarity {
        #[serde(default = "default_similarity")]
        threshold: f64,
    },
    Length {
        #[serde(default)]
        min_words: Option<usize>,
        #[serde(default)]
        max_words: Option<usize>,
        #[serde(default)]
        max_chars: Option<usize>,
    },
}

fn default_tolerance() -> f64 {
    1e-6
}
fn default_similarity() -> f64 {
    0.8
}

/// A scorer as written in `eval.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScorerConfig {
    /// Display name; defaults to the kind.
    #[serde(default)]
    pub name: Option<String>,
    #[serde(flatten)]
    pub kind: ScorerKind,
}

impl ScorerConfig {
    pub fn display_name(&self) -> String {
        if let Some(n) = &self.name {
            return n.clone();
        }
        let tagged = serde_json::to_value(&self.kind).ok();
        tagged
            .and_then(|v| v.get("kind").and_then(Value::as_str).map(str::to_string))
            .unwrap_or_else(|| "scorer".into())
    }

    pub fn check(&self) -> Result<()> {
        Scorer::new(self).map(|_| ())
    }
}

/// The result of one scorer on one case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Score {
    pub scorer: String,
    pub pass: bool,
    pub score: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// A compiled scorer.
#[derive(Debug, Clone)]
pub struct Scorer {
    name: String,
    kind: ScorerKind,
    regex: Option<Regex>,
}

impl Scorer {
    pub fn new(cfg: &ScorerConfig) -> Result<Scorer> {
        let regex = match &cfg.kind {
            ScorerKind::Regex { pattern: Some(p) } => Some(
                Regex::new(p).map_err(|e| Error::Config(format!("invalid regex {p:?}: {e}")))?,
            ),
            ScorerKind::Regex { pattern: None } => {
                return Err(Error::Config("regex scorer needs a `pattern`".into()))
            }
            ScorerKind::Similarity { threshold }
            | ScorerKind::Numeric {
                tolerance: threshold,
            } if !threshold.is_finite() || *threshold < 0.0 => {
                return Err(Error::Config(
                    "thresholds and tolerances must be non-negative".into(),
                ))
            }
            _ => None,
        };
        Ok(Scorer {
            name: cfg.display_name(),
            kind: cfg.kind.clone(),
            regex,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn score(&self, output: &str, case: &Case) -> Score {
        let (pass, score, detail) = self.evaluate(output, case);
        Score {
            scorer: self.name.clone(),
            pass,
            score,
            detail,
        }
    }

    fn evaluate(&self, output: &str, case: &Case) -> (bool, f64, Option<String>) {
        let expected = case.expected.as_ref();
        let missing = || (false, 0.0, Some("case has no `expected` value".to_string()));
        let bool_score = |b: bool, detail: Option<String>| (b, if b { 1.0 } else { 0.0 }, detail);

        match &self.kind {
            ScorerKind::Exact { case_sensitive } => {
                let Some(exp) = expected else {
                    return missing();
                };
                let norm = |s: &str| {
                    let t = s.trim().trim_end_matches('.').trim();
                    if *case_sensitive {
                        t.to_string()
                    } else {
                        t.to_lowercase()
                    }
                };
                let options: Vec<String> = match exp {
                    Value::Array(items) => items.iter().map(text_of).collect(),
                    other => vec![text_of(other)],
                };
                let out = norm(output);
                let ok = options.iter().any(|o| norm(o) == out);
                bool_score(
                    ok,
                    (!ok).then(|| format!("expected {}", options.join(" | "))),
                )
            }
            ScorerKind::Contains {
                values,
                case_sensitive,
            } => {
                let needles: Vec<String> = match (values, expected) {
                    (Some(v), _) => v.clone(),
                    (None, Some(Value::Array(items))) => items.iter().map(text_of).collect(),
                    (None, Some(other)) => vec![text_of(other)],
                    (None, None) => return missing(),
                };
                let fold = |s: &str| {
                    if *case_sensitive {
                        s.to_string()
                    } else {
                        s.to_lowercase()
                    }
                };
                let hay = fold(output);
                let absent: Vec<&String> =
                    needles.iter().filter(|n| !hay.contains(&fold(n))).collect();
                let score = 1.0 - absent.len() as f64 / needles.len().max(1) as f64;
                let detail = (!absent.is_empty()).then(|| {
                    format!(
                        "missing {}",
                        absent
                            .iter()
                            .map(|s| format!("{s:?}"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                });
                (absent.is_empty(), score, detail)
            }
            ScorerKind::NotContains {
                values,
                case_sensitive,
            } => {
                let fold = |s: &str| {
                    if *case_sensitive {
                        s.to_string()
                    } else {
                        s.to_lowercase()
                    }
                };
                let hay = fold(output);
                let found: Vec<&String> =
                    values.iter().filter(|n| hay.contains(&fold(n))).collect();
                bool_score(
                    found.is_empty(),
                    (!found.is_empty()).then(|| format!("found {:?}", found)),
                )
            }
            ScorerKind::Regex { .. } => {
                let ok = self
                    .regex
                    .as_ref()
                    .map(|r| r.is_match(output))
                    .unwrap_or(false);
                bool_score(ok, None)
            }
            ScorerKind::JsonValid => match parse_json_output(output) {
                Ok(_) => bool_score(true, None),
                Err(e) => bool_score(false, Some(e)),
            },
            ScorerKind::JsonMatch { path } => {
                let Some(exp) = expected else {
                    return missing();
                };
                let parsed = match parse_json_output(output) {
                    Ok(v) => v,
                    Err(e) => return bool_score(false, Some(e)),
                };
                match path {
                    Some(p) => {
                        let got = lookup(&parsed, p);
                        let ok = got == Some(exp);
                        bool_score(
                            ok,
                            (!ok).then(|| {
                                format!(
                                    "{p} = {}",
                                    got.map(|v| v.to_string()).unwrap_or("missing".into())
                                )
                            }),
                        )
                    }
                    None => {
                        let mismatch = first_mismatch(exp, &parsed, "");
                        bool_score(mismatch.is_none(), mismatch)
                    }
                }
            }
            ScorerKind::Numeric { tolerance } => {
                let Some(exp) = expected else {
                    return missing();
                };
                let target = match exp {
                    Value::Number(n) => n.as_f64(),
                    Value::String(s) => last_number(s),
                    _ => None,
                };
                let Some(target) = target else {
                    return (false, 0.0, Some("expected is not a number".into()));
                };
                match last_number(output) {
                    Some(got) => {
                        let ok = (got - target).abs() <= *tolerance;
                        bool_score(ok, (!ok).then(|| format!("got {got}, expected {target}")))
                    }
                    None => bool_score(false, Some("no number in output".into())),
                }
            }
            ScorerKind::Similarity { threshold } => {
                let Some(exp) = expected else {
                    return missing();
                };
                let norm = |s: &str| {
                    s.split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" ")
                        .to_lowercase()
                };
                let sim = strsim::normalized_levenshtein(&norm(output), &norm(&text_of(exp)));
                (sim >= *threshold, sim, Some(format!("similarity {sim:.3}")))
            }
            ScorerKind::Length {
                min_words,
                max_words,
                max_chars,
            } => {
                let words = output.split_whitespace().count();
                let chars = output.chars().count();
                let mut problems = Vec::new();
                if min_words.map(|m| words < m).unwrap_or(false) {
                    problems.push(format!("{words} words < {}", min_words.unwrap_or(0)));
                }
                if max_words.map(|m| words > m).unwrap_or(false) {
                    problems.push(format!("{words} words > {}", max_words.unwrap_or(0)));
                }
                if max_chars.map(|m| chars > m).unwrap_or(false) {
                    problems.push(format!("{chars} chars > {}", max_chars.unwrap_or(0)));
                }
                bool_score(
                    problems.is_empty(),
                    (!problems.is_empty()).then(|| problems.join("; ")),
                )
            }
        }
    }
}

fn text_of(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Parse model output as JSON, tolerating ```json fences and surrounding prose.
pub fn parse_json_output(output: &str) -> std::result::Result<Value, String> {
    let trimmed = output.trim();
    let unfenced = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .map(|s| s.trim_end().trim_end_matches("```").trim())
        .unwrap_or(trimmed);
    if let Ok(v) = serde_json::from_str(unfenced) {
        return Ok(v);
    }
    // Fall back to the outermost {...} or [...] span.
    for (open, close) in [('{', '}'), ('[', ']')] {
        if let (Some(a), Some(b)) = (unfenced.find(open), unfenced.rfind(close)) {
            if a < b {
                if let Ok(v) = serde_json::from_str(&unfenced[a..=b]) {
                    return Ok(v);
                }
            }
        }
    }
    Err("output is not valid JSON".into())
}

fn lookup<'a>(v: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.')
        .filter(|p| !p.is_empty())
        .try_fold(v, |cur, key| match cur {
            Value::Object(m) => m.get(key),
            Value::Array(a) => key.parse::<usize>().ok().and_then(|i| a.get(i)),
            _ => None,
        })
}

/// Where `expected` stops being a subset of `actual`, as a readable
/// message naming the field: `args.start: expected "15:00", got "15:30"`.
fn first_mismatch(expected: &Value, actual: &Value, at: &str) -> Option<String> {
    let name = |at: &str| {
        if at.is_empty() {
            "output".to_string()
        } else {
            at.to_string()
        }
    };
    match (expected, actual) {
        (Value::Object(e), Value::Object(a)) => e.iter().find_map(|(k, ev)| {
            let path = if at.is_empty() {
                k.clone()
            } else {
                format!("{at}.{k}")
            };
            match a.get(k) {
                Some(av) => first_mismatch(ev, av, &path),
                None => Some(format!("{path}: missing (expected {ev})")),
            }
        }),
        _ if expected == actual => None,
        _ => Some(format!("{}: expected {expected}, got {actual}", name(at))),
    }
}

fn last_number(s: &str) -> Option<f64> {
    let mut best = None;
    let mut cur = String::new();
    let flush = |cur: &mut String, best: &mut Option<f64>| {
        let t = cur.trim_end_matches(['.', ',']).replace(',', "");
        if let Ok(v) = t.parse::<f64>() {
            *best = Some(v);
        }
        cur.clear();
    };
    for c in s.chars() {
        if c.is_ascii_digit()
            || (c == '.' && !cur.is_empty())
            || (c == ',' && !cur.is_empty())
            || (c == '-' && cur.is_empty())
        {
            cur.push(c);
        } else {
            flush(&mut cur, &mut best);
        }
    }
    flush(&mut cur, &mut best);
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::case::Input;
    use serde_json::json;

    fn case(expected: Value) -> Case {
        Case {
            id: "c".into(),
            input: Input::Text("q".into()),
            expected: Some(expected),
            vars: Default::default(),
        }
    }

    fn run(toml_kind: &str, output: &str, expected: Value) -> Score {
        let cfg: ScorerConfig = toml::from_str(toml_kind).unwrap();
        Scorer::new(&cfg).unwrap().score(output, &case(expected))
    }

    #[test]
    fn exact() {
        assert!(run("kind = 'exact'", " Paris. ", json!("paris")).pass);
        assert!(run("kind = 'exact'", "Lyon", json!(["Paris", "Lyon"])).pass);
        assert!(
            !run(
                "kind = 'exact'\ncase_sensitive = true",
                "paris",
                json!("Paris")
            )
            .pass
        );
        assert!(run("kind = 'exact'", "42", json!(42)).pass);
    }

    #[test]
    fn contains_partial_credit() {
        let s = run(
            "kind = 'contains'",
            "Paris is in France",
            json!(["paris", "europe"]),
        );
        assert!(!s.pass);
        assert_eq!(s.score, 0.5);
        assert!(s.detail.unwrap().contains("europe"));
        assert!(
            run(
                "kind = 'not_contains'\nvalues = ['as an ai']",
                "Sure!",
                json!(null)
            )
            .pass
        );
    }

    #[test]
    fn regex_and_length() {
        assert!(run("kind = 'regex'\npattern = '^\\d{4}$'", "2024", json!(null)).pass);
        assert!(
            !run(
                "kind = 'length'\nmax_words = 3",
                "one two three four",
                json!(null)
            )
            .pass
        );
    }

    #[test]
    fn json_scorers() {
        let out =
            "Here you go:\n```json\n{\"name\": \"Ada\", \"age\": 36, \"tags\": [\"math\"]}\n```";
        assert!(run("kind = 'json_valid'", out, json!(null)).pass);
        assert!(run("kind = 'json_match'\npath = 'age'", out, json!(36)).pass);
        assert!(run("kind = 'json_match'", out, json!({"name": "Ada"})).pass);
        assert!(!run("kind = 'json_match'", out, json!({"name": "Bob"})).pass);
        assert!(!run("kind = 'json_valid'", "not json", json!(null)).pass);
    }

    #[test]
    fn numeric() {
        assert!(run("kind = 'numeric'", "The answer is 1,234.5.", json!(1234.5)).pass);
        assert!(
            run(
                "kind = 'numeric'\ntolerance = 0.1",
                "about 3.14",
                json!("3.1")
            )
            .pass
        );
        assert!(!run("kind = 'numeric'", "-7", json!(7)).pass);
        assert!(!run("kind = 'numeric'", "no idea", json!(1)).pass);
    }

    #[test]
    fn similarity_scores_continuously() {
        let s = run(
            "kind = 'similarity'\nthreshold = 0.8",
            "The quick brown fox",
            json!("the quick brown fax"),
        );
        assert!(s.pass);
        assert!(s.score > 0.9 && s.score < 1.0);
    }

    #[test]
    fn missing_expected_fails_with_detail() {
        let cfg: ScorerConfig = toml::from_str("kind = 'exact'").unwrap();
        let c = Case {
            id: "c".into(),
            input: Input::Text("q".into()),
            expected: None,
            vars: Default::default(),
        };
        let s = Scorer::new(&cfg).unwrap().score("x", &c);
        assert!(!s.pass);
        assert!(s.detail.unwrap().contains("expected"));
    }

    #[test]
    fn names_and_validation() {
        let cfg: ScorerConfig = toml::from_str("kind = 'json_match'\nname = 'age ok'").unwrap();
        assert_eq!(cfg.display_name(), "age ok");
        let cfg: ScorerConfig = toml::from_str("kind = 'not_contains'\nvalues = []").unwrap();
        assert_eq!(cfg.display_name(), "not_contains");
        let bad: ScorerConfig = toml::from_str("kind = 'regex'\npattern = '('").unwrap();
        assert!(bad.check().is_err());
    }
}
