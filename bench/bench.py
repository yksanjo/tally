"""Benchmark tally against hand-written Python eval loops.

    pip install tally-evals
    python bench/bench.py --cases 200 --latency 0.2

A local mock OpenAI-compatible server answers every request after
``--latency`` seconds, standing in for a real model API. This measures the
harness, not the model: how long the loop takes, and how long a re-run takes
after you change only a scorer.
"""

import argparse
import json
import shutil
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LATENCY = 0.2


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        time.sleep(LATENCY)
        payload = json.dumps({"choices": [{"message": {"content": "Paris"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def call(url, prompt):
    req = urllib.request.Request(
        f"{url}/chat/completions",
        data=json.dumps({"model": "m", "messages": [{"role": "user", "content": prompt}]}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def python_loop(url, cases, workers=1):
    def one(c):
        return call(url, f"Capital of {c['input']}?").strip().lower() == c["expected"].lower()

    if workers == 1:
        return sum(one(c) for c in cases)
    with ThreadPoolExecutor(workers) as ex:
        return sum(ex.map(one, cases))


def timed(fn):
    t = time.perf_counter()
    r = fn()
    return r, time.perf_counter() - t


def main():
    global LATENCY
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=200)
    ap.add_argument("--latency", type=float, default=0.2)
    ap.add_argument("--concurrency", type=int, default=16)
    args = ap.parse_args()
    LATENCY = args.latency

    import tally

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    cases = [{"id": str(i), "input": f"Country {i}", "expected": "Paris"} for i in range(args.cases)]
    config = f"""
[provider]
kind = "openai"
model = "m"
base_url = "{url}"
[run]
concurrency = {args.concurrency}
template = "Capital of {{{{input}}}}?"
[[scorers]]
kind = "exact"
"""
    home = tempfile.mkdtemp(prefix="tally-bench-")
    try:
        rows = []
        _, t = timed(lambda: python_loop(url, cases))
        rows.append(("Python loop, sequential", t))
        _, t = timed(lambda: python_loop(url, cases, workers=args.concurrency))
        rows.append((f"Python ThreadPool ({args.concurrency} workers)", t))
        _, t = timed(lambda: tally.run(config, cases=cases, home=home, save=False))
        rows.append((f"tally, first run ({args.concurrency} concurrent)", t))
        r, t = timed(lambda: tally.run(config, cases=cases, home=home, save=False))
        assert r["summary"]["cached"] == args.cases
        rows.append(("tally, re-run (cached)", t))

        print(f"\n{args.cases} cases, {args.latency * 1000:.0f} ms simulated model latency\n")
        print(f"{'harness':38} {'seconds':>8} {'vs sequential':>14}")
        for name, t in rows:
            print(f"{name:38} {t:8.2f} {rows[0][1] / t:13.1f}x")
    finally:
        httpd.shutdown()
        shutil.rmtree(home, ignore_errors=True)


if __name__ == "__main__":
    main()
