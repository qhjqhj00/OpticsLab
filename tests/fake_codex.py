#!/usr/bin/env python3
"""Stand-in for the `codex` CLI, used to test opticslab/harness/codex_worker.py's contract with the server.

--version / exec --help / features list : mimic capability discovery.
exec ...                                : read $CODEX_HOME/config.toml, call compute + submit on the optics MCP server,
                                          log what it saw to $FAKE_CODEX_LOG and print `codex exec --json` events.
"""
import json
import os
import re
import sys
import urllib.request

argv = sys.argv[1:]
if argv[:1] == ["--version"]:
    print("codex-cli 9.9.9 (fake)")
    sys.exit(0)
if argv[:2] == ["exec", "--help"]:
    print("Usage: codex exec [OPTIONS] [PROMPT]\n  --json\n  --ephemeral\n  --skip-git-repo-check\n  --ignore-rules")
    sys.exit(0)
if argv[:2] == ["features", "list"]:
    print("shell_tool  stable  true\nunified_exec  stable  true\nview_image  stable  true\napps  beta  false")
    sys.exit(0)

prompt = sys.stdin.read()
cfg = open(os.path.join(os.environ["CODEX_HOME"], "config.toml"), encoding="utf-8").read()
url = json.loads(re.search(r'^url = (".*")$', cfg, re.M).group(1))
approved = re.findall(r"^\[mcp_servers\.optics\.tools\.([A-Za-z0-9_-]+)\]$", cfg, re.M)
with open(os.environ["FAKE_CODEX_LOG"], "a") as fh:
    fh.write(json.dumps({"approved_tools": approved, "turn_budget": re.findall(r"within (\d+) turns", prompt),
                         "disabled": re.findall(r"^(\w+) = false$", cfg, re.M)}) + "\n")


def rpc(i, method, params):
    req = urllib.request.Request(url, data=json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=300) as r:
        body = r.read().decode()
        return json.loads(body) if body else {}


rpc(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "fake-codex", "version": "9.9.9"}})
rpc(2, "tools/call", {"name": "compute", "arguments": {"expression": "2*3"}})
rpc(3, "tools/call", {"name": "submit", "arguments": {"claims": {}, "report": "fake run"}})
for ev in ({"type": "item.completed", "item": {"type": "mcp_tool_call"}},
           {"type": "item.completed", "item": {"type": "mcp_tool_call"}},
           {"type": "turn.completed", "usage": {"input_tokens": 1000, "cached_input_tokens": 0, "output_tokens": 50}}):
    print(json.dumps(ev))
