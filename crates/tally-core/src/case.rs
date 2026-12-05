//! Eval cases and prompt rendering.
//!
//! A dataset is JSONL, one case per line:
//!
//! ```json
//! {"id": "fr", "input": "France", "expected": "Paris"}
//! {"input": [{"role": "user", "content": "2+2?"}], "expected": 4}
//! {"input": "Summarise", "vars": {"doc": "..."}, "expected": {"contains": ["key point"]}}
//! ```
//!
//! `id` defaults to `line-N`. `input` is a string (rendered through the
//! template) or a full message list. `expected` can be any JSON value; how
//! it's interpreted is up to each scorer.

use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{Error, Result};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Input {
    Text(String),
    Messages(Vec<Message>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Case {
    pub id: String,
    pub input: Input,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected: Option<Value>,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub vars: Map<String, Value>,
}

#[derive(Deserialize)]
struct RawCase {
    id: Option<Value>,
    input: Input,
    #[serde(default)]
    expected: Option<Value>,
    #[serde(default)]
    vars: Map<String, Value>,
}

/// Parse JSONL cases. Every line must be valid; errors carry line numbers.
pub fn parse_cases(content: &str) -> Result<Vec<Case>> {
    let mut cases = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for (i, line) in content.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let line_no = i + 1;
        let raw: RawCase = serde_json::from_str(line).map_err(|e| Error::Dataset {
            line: line_no,
            message: e.to_string(),
        })?;
        let id = match raw.id {
            Some(Value::String(s)) => s,
            Some(other) => other.to_string(),
            None => format!("line-{line_no}"),
        };
        if !seen.insert(id.clone()) {
            return Err(Error::Dataset {
                line: line_no,
                message: format!("duplicate id {id:?}"),
            });
        }
        cases.push(Case {
            id,
            input: raw.input,
            expected: raw.expected,
            vars: raw.vars,
        });
    }
    Ok(cases)
}

pub fn load_cases(path: impl AsRef<Path>) -> Result<Vec<Case>> {
    parse_cases(&std::fs::read_to_string(path)?)
}

fn value_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Render a template. Supported placeholders: `{{input}}`, `{{expected}}`,
/// `{{id}}` and `{{vars.NAME}}`. Unknown placeholders are left as-is so
/// mistakes are visible in the prompt rather than silently empty.
pub fn render(template: &str, case: &Case) -> String {
    let mut out = String::with_capacity(template.len() + 64);
    let mut rest = template;
    while let Some(start) = rest.find("{{") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let Some(end) = after.find("}}") else {
            out.push_str(&rest[start..]);
            return out;
        };
        let key = after[..end].trim();
        let value = match key {
            "input" => match &case.input {
                Input::Text(t) => Some(t.clone()),
                Input::Messages(m) => m.last().map(|m| m.content.clone()),
            },
            "expected" => case.expected.as_ref().map(value_text),
            "id" => Some(case.id.clone()),
            k => k
                .strip_prefix("vars.")
                .and_then(|name| case.vars.get(name))
                .map(value_text),
        };
        match value {
            Some(v) => out.push_str(&v),
            None => out.push_str(&rest[start..start + 2 + end + 2]),
        }
        rest = &after[end + 2..];
    }
    out.push_str(rest);
    out
}

/// Build the message list sent to the model for a case.
pub fn build_messages(case: &Case, system: Option<&str>, template: Option<&str>) -> Vec<Message> {
    let mut messages = Vec::new();
    if let Some(sys) = system {
        messages.push(Message {
            role: "system".into(),
            content: render(sys, case),
        });
    }
    match &case.input {
        Input::Text(_) => {
            let content = render(template.unwrap_or("{{input}}"), case);
            messages.push(Message {
                role: "user".into(),
                content,
            });
        }
        Input::Messages(m) => messages.extend(m.iter().cloned()),
    }
    messages
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cases_with_default_ids() {
        let cases = parse_cases(
            "{\"id\":\"a\",\"input\":\"x\",\"expected\":\"y\"}\n\n{\"input\":[{\"role\":\"user\",\"content\":\"hi\"}],\"expected\":4}\n{\"id\":7,\"input\":\"z\"}",
        )
        .unwrap();
        assert_eq!(cases.len(), 3);
        assert_eq!(cases[1].id, "line-3");
        assert_eq!(cases[2].id, "7");
        assert!(matches!(cases[1].input, Input::Messages(_)));
    }

    #[test]
    fn dataset_errors_have_line_numbers() {
        let err = parse_cases("{\"input\":\"x\"}\nnope").unwrap_err();
        assert!(matches!(err, Error::Dataset { line: 2, .. }));
        let dup = parse_cases("{\"id\":\"a\",\"input\":\"x\"}\n{\"id\":\"a\",\"input\":\"y\"}")
            .unwrap_err();
        assert!(dup.to_string().contains("duplicate id"));
    }

    #[test]
    fn renders_templates() {
        let case = parse_cases(
            r#"{"id":"c1","input":"France","expected":"Paris","vars":{"lang":"French","n":3}}"#,
        )
        .unwrap()
        .remove(0);
        assert_eq!(
            render(
                "Capital of {{input}} in {{ vars.lang }} ({{vars.n}}) [{{id}}] {{missing}}",
                &case
            ),
            "Capital of France in French (3) [c1] {{missing}}"
        );
        let msgs = build_messages(&case, Some("Be brief."), Some("Q: {{input}}"));
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[1].content, "Q: France");
    }
}
