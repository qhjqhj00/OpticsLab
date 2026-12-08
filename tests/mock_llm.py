"""Deterministic mock of an OpenAI-compatible `/v1/chat/completions` endpoint for testing `opticslab-env eval`.

The behaviour is selected by the request's `model` field:

  mock-submit       call submit with empty claims straight away
  mock-compute      call `compute` once, then submit
  mock-garbage      call the first lab tool with junk arguments, then submit junk-typed claims
  mock-strclaims    submit `claims` as a JSON-encoded string (a common LLM habit)
  mock-text         never call tools (plain text only)
  mock-401          always HTTP 401 (bad API key)
  mock-429          always HTTP 429 with `Retry-After: 0`
  mock-400-late     two normal tool turns, then HTTP 400 (e.g. context overflow)
  mock-maxtok       HTTP 400 like OpenAI reasoning models whenever `max_tokens` is sent, otherwise mock-submit
  mock-echo         returns Gemini/OpenRouter-style provider fields and fails unless they are echoed back
  mock-slow         like mock-compute but sleeps `MOCK_SLOW_SEC` (default 20) per request

Run standalone:  python tests/mock_llm.py [port]
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REQUESTS: list[dict] = []  # one entry per request (in-process use)
_REQ_LOCK = threading.Lock()


def _tool_names(body):
    return [t["function"]["name"] for t in body.get("tools") or []]


def _n_assistant(body):
    return sum(1 for m in body.get("messages", []) if m.get("role") == "assistant")


def _junk_for_schema(schema):
    return {k: "not-a-number" for k in (schema.get("properties") or {})}


class MockHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, obj, headers=None):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        model = body.get("model", "")
        with _REQ_LOCK:
            REQUESTS.append({"t": time.time(), "model": model, "keys": sorted(body), "headers": dict(self.headers),
                             "max_tokens": body.get("max_tokens"),
                             "max_completion_tokens": body.get("max_completion_tokens")})
        k = _n_assistant(body)
        names = _tool_names(body)
        tools = {t["function"]["name"]: t["function"] for t in body.get("tools") or []}

        def call(name, args, i=0, **extra):
            return {"id": f"call_{k}_{i}", "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)}, **extra}

        def reply(tcs=None, content=None, **extra):
            msg = {"role": "assistant", "content": content, **extra}
            if tcs:
                msg["tool_calls"] = tcs
            return self._send(200, {"id": "x", "object": "chat.completion", "model": model,
                                    "choices": [{"index": 0, "message": msg,
                                                 "finish_reason": "tool_calls" if tcs else "stop"}],
                                    "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}})

        if model == "mock-401":
            return self._send(401, {"error": {"message": "Incorrect API key provided (mock)"}})
        if model == "mock-429":
            return self._send(429, {"error": {"message": "rate limited (mock)"}}, {"Retry-After": "0"})
        if model == "mock-400-late" and k >= 2:
            return self._send(400, {"error": {"message": "context length exceeded (mock)"}})
        if model == "mock-maxtok" and "max_tokens" in body:
            return self._send(400, {"error": {
                "message": "Unsupported parameter: 'max_tokens' is not supported with this model. "
                           "Use 'max_completion_tokens' instead.",
                "type": "invalid_request_error", "param": "max_tokens", "code": "unsupported_parameter"}})
        if model == "mock-echo":
            if k == 0:
                return reply([call("compute", {"expression": "1+1"}, extra_content={"google": {"thought_signature": "sig-1"}})],
                             reasoning_details=[{"type": "reasoning.text", "text": "think"}])
            prev = next(m for m in body["messages"] if m.get("role") == "assistant")
            ok = (prev.get("reasoning_details") and (prev.get("tool_calls") or [{}])[0].get("extra_content"))
            if not ok:
                return self._send(400, {"error": {"message": "function call is missing a thought_signature (mock)"}})
            return reply([call("submit", {"claims": {}, "report": "mock run"})])
        if model == "mock-slow":
            time.sleep(float(os.environ.get("MOCK_SLOW_SEC", "20")))
        if model == "mock-text":
            return reply(content="I think we should measure things. (mock text, no tool call)")
        if model in ("mock-submit", "mock-maxtok") or (model in ("mock-compute", "mock-slow") and k >= 1):
            return reply([call("submit", {"claims": {}, "report": "mock run"})])
        if model == "mock-strclaims":
            sub = (tools.get("submit") or {}).get("parameters") or {}
            props = ((sub.get("properties") or {}).get("claims") or {}).get("properties") or {}
            claims = {p: 1.0 for p in props} or {"value": 1.0}
            return reply([call("submit", {"claims": json.dumps(claims), "report": "mock run"})])
        if model == "mock-garbage":
            if k >= 1:
                sub = (tools.get("submit") or {}).get("parameters") or {}
                return reply([call("submit", _junk_for_schema(sub))])
            lab = [t for t in names if t not in ("compute", "submit")]
            name = lab[0] if lab else "compute"
            return reply([call(name, _junk_for_schema((tools.get(name) or {}).get("parameters") or {}))])
        return reply([call("compute", {"expression": "1+1"})])


def start(port: int = 0) -> ThreadingHTTPServer:
    """Start the mock in a background thread; returns the server (its port is `server_address[1]`)."""
    srv = ThreadingHTTPServer(("127.0.0.1", port), MockHandler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    s = ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 18900), MockHandler)
    s.daemon_threads = True
    print(f"mock llm on {s.server_address[1]}", flush=True)
    s.serve_forever()
