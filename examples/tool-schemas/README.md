# Eval pack: do typed tool schemas help agents call tools correctly?

18 requests ("Refund $12.50 on order 48213, the box arrived crushed") that a model must turn into one tool call: `schedule_meeting`, `refund_order` or `create_invoice`. Each case's expected call is exact: ISO start times, order IDs as `ORD-#####`, amounts as integers in minor units (yen have none), reasons and currencies from fixed lists.

Three configs differ only in how the tools are described:

| config | tool description |
|---|---|
| `vague.toml` | argument names only |
| `prose.toml` | formats and allowed values written as sentences |
| `schema.toml` | the same information as JSON Schema (types, enums, regex patterns) |

```bash
ollama pull qwen2.5:3b && export OLLAMA_API_KEY=local   # free, local
tally run vague.toml && tally run prose.toml && tally run schema.toml
tally diff tools-prose tools-schema
```

## First result: qwen2.5:3b, temperature 0

| config | correct calls |
|---|---:|
| vague | 0 / 18 |
| prose | 10 / 18 |
| schema | 6 / 18 |

All 54 outputs were valid JSON. The differences are in the values:

- **Vague fails on formats it was never told.** 10 of 18 failures are the amount (`12.5` or `1250.0` instead of `1250`), and 6 are the start time.
- **The schema lost to prose.** `tally diff tools-prose tools-schema` shows 6 regressions and 2 fixes. Given `"pattern": "^ORD-\\d{5}$"`, the model wrote `"48213"`. Given `"type": "integer"` plus a one-line description of minor units, it wrote `89` for $89. The same rules as sentences ("always ORD- followed by the five-digit number", "$12.50 is 1250") mostly worked.
- **Some errors survive any description.** Wrong weekday arithmetic ("Wednesday" → Dec 10) and wrong years ("January 15" → 2026) appear in both prose and schema runs.

So, for a small model, a schema alone carries the *shape* but not the *meaning*: it knows a field is an integer, not that the integer is in cents. Treat this as one data point: one 3B model, 18 cases, one run. The obvious next runs are a larger model (point `[provider]` at Claude or a bigger local model), and a fourth config that combines schema and prose.

## Scoring

`json_valid` checks the reply parses. `json_match` checks the expected call is a subset of the reply, and on failure names the first field that differs:

```
✗ call: args.order_id: expected "ORD-48213", got "48213"
✗ call: args.amount_minor: expected 8900, got 89
```

Every completion is cached, so after the first run you can change scorers or expected values and re-score all three configs in about 10 ms each.
