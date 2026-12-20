"""Stand-in for `furiosa-llm serve` (OpenAI-compatible, streaming, /metrics) to rehearse NPU session scripts on the
CPU, so that limited NPU sessions are not spent on script bugs. Latency is a fake bucket staircase; answers follow
the request's JSON schema (booleans alternate, so verdicts are mixed).

Usage: python -m bench.mock_server --port 8000 [--model qwen3-vl-2b]
"""
from __future__ import annotations

import argparse
import itertools
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BUCKETS = [128, 256, 512, 1024, 2048, 4096, 8192]
_lock = threading.Lock()
_metrics = {"ttft_sum": 0.0, "ttft_count": 0, "itl_sum": 0.0, "itl_count": 0}
_flip = itertools.cycle([True, False, False])


def _fill(schema: dict):
    t = schema.get("type")
    if "enum" in schema:
        return schema["enum"][0] if next(_flip) else schema["enum"][-1]
    if t == "object":
        return {k: _fill(v) for k, v in schema.get("properties", {}).items()}
    if t == "boolean":
        return next(_flip)
    if t == "integer":
        return 42
    if t == "number":
        return 0.5
    return "none"


def _prompt_len(body: dict) -> int:
    n = 0
    for m in body["messages"]:
        for c in [m["content"]] if isinstance(m["content"], str) else m["content"]:
            if isinstance(c, str):
                n += len(c.split())
            elif c["type"] == "text":
                n += len(c["text"].split())
            else:
                n += 256
    return n


class Handler(BaseHTTPRequestHandler):
    model = "mock"

    def log_message(self, *a):
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/v1/models"):
            self._send(200, json.dumps({"object": "list", "data": [{"id": self.model, "object": "model"}]}).encode(),
                       "application/json")
        elif self.path.startswith("/metrics"):
            with _lock:
                m = dict(_metrics)
            text = (f"furiosa_llm_time_to_first_token_seconds_sum{{model=\"{self.model}\"}} {m['ttft_sum']}\n"
                    f"furiosa_llm_time_to_first_token_seconds_count{{model=\"{self.model}\"}} {m['ttft_count']}\n"
                    f"furiosa_llm_inter_token_latency_seconds_sum {m['itl_sum']}\n"
                    f"furiosa_llm_inter_token_latency_seconds_count {m['itl_count']}\n")
            self._send(200, text.encode(), "text/plain")
        else:
            self._send(404, b"{}", "application/json")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        n = _prompt_len(body)
        bucket = next((b for b in BUCKETS if b >= n), BUCKETS[-1])
        ttft, itl = 0.002 + bucket * 2e-6, 0.001
        rf = body.get("response_format") or {}
        if rf.get("type") == "json_schema":
            text = json.dumps(_fill(rf["json_schema"]["schema"]), separators=(",", ":"))
        else:
            text = ", ".join(str(i) for i in range(1, 61))
        pieces = [text[i:i + 3] for i in range(0, len(text), 3)][: body.get("max_tokens", 64)]
        time.sleep(ttft)
        with _lock:
            _metrics["ttft_sum"] += ttft
            _metrics["ttft_count"] += 1
            _metrics["itl_sum"] += itl * max(len(pieces) - 1, 0)
            _metrics["itl_count"] += max(len(pieces) - 1, 0)
        usage = {"prompt_tokens": n, "completion_tokens": len(pieces), "total_tokens": n + len(pieces)}
        if not body.get("stream"):
            time.sleep(itl * len(pieces))
            out = {"id": "mock", "object": "chat.completion", "created": int(time.time()), "model": self.model,
                   "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(pieces)},
                                "finish_reason": "stop"}], "usage": usage}
            self._send(200, json.dumps(out).encode(), "application/json")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def chunk(delta: dict, finish=None, use=None) -> None:
            c = {"id": "mock", "object": "chat.completion.chunk", "created": int(time.time()), "model": self.model,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}] if use is None else [], "usage": use}
            self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
            self.wfile.flush()

        for p in pieces:
            chunk({"content": p})
            time.sleep(itl)
        chunk({}, finish="stop")
        chunk({}, use=usage)
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default="mock")
    args = ap.parse_args()
    Handler.model = args.model
    print(f"mock server on :{args.port} (model {args.model})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
