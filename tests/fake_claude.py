#!/usr/bin/env python3
"""Stand-in for the `claude` CLI, used to test opticslab/harness/claude_code_worker.py's contract with the server.

--help / --version : mimic flag discovery.
FAKE_CLAUDE_FAIL=1 : fail like a CLI/API error (exit 1, is_error).
-p                 : read --mcp-config, talk JSON-RPC to the optics MCP URL (initialize, tools/list, compute, submit),
                     log the argv it was given, and print a Claude-Code-like JSON result.
"""
import json
import os
import sys
import urllib.request

LOG = os.environ["FAKE_CLAUDE_LOG"]
argv = sys.argv[1:]

if "--version" in argv:
    print("9.9.9 (Fake Claude Code)")
    sys.exit(0)
if "--help" in argv:
    print("Usage: claude [options]\n  --tools <tools>\n  --disallowedTools\n  --strict-mcp-config\n"
          "  --no-session-persistence\n  --max-turns\n  --system-prompt\n  --append-system-prompt\n  --effort")
    sys.exit(0)


def opt(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


stdin_prompt = sys.stdin.read()
with open(LOG, "a") as fh:
    fh.write(json.dumps({"model": opt("--model"), "max_turns": opt("--max-turns"), "tools": opt("--tools"),
                         "strict": "--strict-mcp-config" in argv, "system_prompt_chars": len(opt("--system-prompt", "") or ""),
                         "prompt_chars": len(stdin_prompt)}) + "\n")

if os.environ.get("FAKE_CLAUDE_FAIL"):
    print(json.dumps({"type": "result", "subtype": "error_during_execution", "is_error": True,
                      "result": "API Error: 500 (fake)"}))
    sys.exit(1)

cfg = json.load(open(opt("--mcp-config")))
url = cfg["mcpServers"]["optics"]["url"]


def rpc(i, method, params):
    req = urllib.request.Request(url, data=json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params}).encode(),
                                 headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"},
                                 method="POST")
    with urllib.request.urlopen(req, timeout=300) as r:
        body = r.read().decode()
        return json.loads(body) if body else {}


rpc(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "fake-claude", "version": "9.9.9"}})
tools = [t["name"] for t in rpc(2, "tools/list", {})["result"]["tools"]]
rpc(3, "tools/call", {"name": "compute", "arguments": {"expression": "2*3"}})
rpc(4, "tools/call", {"name": "submit", "arguments": {"claims": {}, "report": "fake run"}})
print(json.dumps({"type": "result", "subtype": "success", "is_error": False, "num_turns": 3, "result": "done",
                  "total_cost_usd": 0.0123, "duration_ms": 1000,
                  "usage": {"input_tokens": 1000, "output_tokens": 50, "cache_read_input_tokens": 0}}))
