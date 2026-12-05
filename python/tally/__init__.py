"""LLM evals with run diffs and a completion cache.

>>> import tally
>>> run = tally.run("eval.toml")
>>> run["summary"]["pass_rate"]
0.92
>>> tally.score("Paris.", "exact", expected="paris")["pass"]
True
"""

import json
import os
from typing import Any, Dict, Iterable, Optional, Union

from ._tally import TallyError, __version__
from ._tally import diff_runs as _diff_runs
from ._tally import run_eval as _run_eval
from ._tally import score_one as _score_one

__all__ = ["TallyError", "__version__", "diff", "run", "score"]

StrPath = Union[str, "os.PathLike[str]"]


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TypeError(f"unsupported scorer option type: {type(v).__name__}")


def run(
    config: StrPath,
    dataset: Optional[StrPath] = None,
    cases: Optional[Iterable[Dict[str, Any]]] = None,
    limit: Optional[int] = None,
    concurrency: Optional[int] = None,
    cache: bool = True,
    name: Optional[str] = None,
    home: StrPath = ".tally",
    save: bool = True,
) -> Dict[str, Any]:
    """Run an eval and return the run dict (``meta``, ``summary``, ``results``).

    ``config`` is a path to an ``eval.toml`` or a TOML string. Cases come from
    ``cases`` (a list of dicts), ``dataset`` (a JSONL path) or the config's
    ``dataset``. The saved run path, if any, is in ``run["path"]``.
    """
    config_str = os.fspath(config)
    is_text = "\n" in config_str and not os.path.exists(config_str)
    cases_jsonl = None
    if cases is not None:
        cases_jsonl = "\n".join(json.dumps(c) for c in cases)
    run_json, path = _run_eval(
        config_str,
        os.fspath(dataset) if dataset is not None else None,
        cases_jsonl,
        limit,
        concurrency,
        cache,
        name,
        os.fspath(home),
        save,
        is_text,
    )
    result = json.loads(run_json)
    result["path"] = path
    return result


def diff(before: StrPath, after: StrPath) -> Dict[str, Any]:
    """Compare two saved run files: regressions, fixes and pass-rate change."""
    return json.loads(_diff_runs(os.fspath(before), os.fspath(after)))


def score(output: str, kind: str, expected: Any = None, **options: Any) -> Dict[str, Any]:
    """Score one output with a built-in scorer, e.g. ``score("42", "numeric", expected=42)``."""
    lines = [f"kind = {json.dumps(kind)}"] + [f"{k} = {_toml_value(v)}" for k, v in options.items()]
    expected_json = None if expected is None else json.dumps(expected)
    return json.loads(_score_one(output, "\n".join(lines), expected_json))
