import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import tally

ANSWERS = {"France": "Paris", "Japan": "Tokyo", "Peru": "Cusco"}  # Peru is wrong on purpose


class Handler(BaseHTTPRequestHandler):
    calls = 0

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][-1]["content"]
        answer = next((v for k, v in ANSWERS.items() if k in prompt), "?")
        Handler.calls += 1
        payload = json.dumps(
            {"choices": [{"message": {"content": answer}}], "usage": {"prompt_tokens": 5, "completion_tokens": 1}}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def config(url):
    return f"""
name = "py-test"
[provider]
kind = "openai"
model = "mock"
base_url = "{url}"
[run]
template = "Capital of {{{{input}}}}?"
[[scorers]]
kind = "exact"
"""


CASES = [
    {"id": "fr", "input": "France", "expected": "Paris"},
    {"id": "jp", "input": "Japan", "expected": "Tokyo"},
    {"id": "pe", "input": "Peru", "expected": "Lima"},
]


def test_run_cache_and_diff(server, tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    Handler.calls = 0
    first = tally.run(config(server), cases=CASES, home=tmp_path)
    assert first["summary"]["passed"] == 2
    assert [r["id"] for r in first["results"]] == ["fr", "jp", "pe"]
    assert Handler.calls == 3

    second = tally.run(config(server), cases=CASES, home=tmp_path, name="again")
    assert second["summary"]["cached"] == 3
    assert Handler.calls == 3

    d = tally.diff(first["path"], second["path"])
    assert d["regressions"] == [] and d["fixes"] == []
    assert d["still_failing"] == 1


def test_no_cache_and_limit(server, tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    Handler.calls = 0
    r = tally.run(config(server), cases=CASES, home=tmp_path, cache=False, limit=2, save=False)
    assert len(r["results"]) == 2 and r["path"] is None
    assert Handler.calls == 2


def test_score_helper():
    assert tally.score("Paris.", "exact", expected="paris")["pass"]
    s = tally.score("about 3.14", "numeric", expected=3.1, tolerance=0.1)
    assert s["pass"]
    s = tally.score("one two", "contains", values=["one", "three"])
    assert not s["pass"] and s["score"] == 0.5


def test_bad_config():
    with pytest.raises(tally.TallyError):
        tally.run("[provider]\nkind = 'openai'\n", cases=CASES, save=False)
