"""Weight Edit Lab demo page.

Serves one local page showing the stock baseline, every attempted edit
with its score, and which edits were kept. Reads the loop's output files
on each request, so the page is live while a sweep is running.

Run:  ../lab-venv/bin/python web.py [port]     (default 8765)
"""
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Weight Edit Lab</title>
<style>
 body{font-family:system-ui,sans-serif;margin:2rem auto;max-width:56rem;padding:0 1rem}
 table{border-collapse:collapse;width:100%} td,th{border:1px solid #ccc;padding:.35rem .5rem;text-align:left}
 .kept{background:#e6f4ea}.reverted{opacity:.65} .big{font-size:1.25rem}
 code{font-size:.85em}
</style></head><body>
<h1>Weight Edit Lab</h1>
<p>An agent proposes small, reversible edits to a small open model's weights.
A frozen evaluator keeps only edits that beat the untouched model on held-out,
verifiable tasks &mdash; and shows its working, including every rejected edit.</p>
<p class="big" id="headline">Loading&hellip;</p>
<h2>Attempts</h2>
<table><thead><tr><th>#</th><th>Edit</th><th>Target</th><th>Score</th><th>Verdict</th></tr></thead>
<tbody id="rows"></tbody></table>
<p id="meta"></p>
<script>
async function refresh(){
  const r = await fetch('/data'); const d = await r.json();
  document.getElementById('headline').textContent =
    'Stock ' + d.stock + '  ->  best kept ' + d.best +
    '  (' + d.kept + ' of ' + d.attempts + ' edits kept)';
  document.getElementById('rows').innerHTML = d.rows.map(a =>
    '<tr class="' + (a.kept ? 'kept' : 'reverted') + '"><td>' + a.i + '</td><td><code>' +
    a.spec.kind + ' ' + (a.spec.factor ?? a.spec.alpha ?? '') + '</code></td><td><code>' +
    a.spec.param + '</code></td><td>' + a.score.toFixed(3) + '</td><td>' +
    (a.kept ? 'KEPT' : 'reverted') + '</td></tr>').join('');
  document.getElementById('meta').textContent = d.note;
}
refresh(); setInterval(refresh, 5000);
</script></body></html>"""


def _read(name):
    path = os.path.join(HERE, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return f.read()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/data":
            attempts = []
            raw = _read("attempts.jsonl")
            if raw:
                attempts = [json.loads(x) for x in raw.strip().splitlines() if x]
            results = _read("results.json")
            stock = None
            if results:
                stock = json.loads(results)["stock_score"]
            if stock is None:
                stock = 0.458  # recorded baseline until the sweep finishes
            best = max([stock] + [a["score"] for a in attempts if a["kept"]])
            body = json.dumps({
                "stock": stock, "best": best,
                "kept": sum(1 for a in attempts if a["kept"]),
                "attempts": len(attempts), "rows": attempts,
                "note": "Model: HuggingFaceTB/SmolLM2-135M, frozen 24-task evaluator, "
                        "greedy decoding, edits kept only above the best score so far.",
            }).encode()
            ctype = "application/json"
        else:
            body = PAGE.encode()
            ctype = "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print(f"Weight Edit Lab page on http://127.0.0.1:{port}/")
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
