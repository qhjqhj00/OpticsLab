"""Malformed `submit` claims must never crash a lab's scoring (every lab treats them as "no claims")."""
from __future__ import annotations

import json

import pytest

from conftest import http, one_task_per_topic

BAD_CLAIMS = [
    pytest.param("not a json object", id="junk-string"),
    pytest.param(json.dumps({"value": 1.0, "sigma": 0.1}), id="json-encoded-string"),
    pytest.param([1, 2, 3], id="list"),
]


@pytest.mark.parametrize("claims", BAD_CLAIMS)
@pytest.mark.parametrize("task_id", one_task_per_topic())
def test_malformed_claims_are_scored_not_crashed(server, tmp_path, task_id, claims):
    code, s = http("POST", f"{server.base}/api/session/start", {"task_id": task_id, "run_tag": "claims"})
    assert code == 200, s
    code, r = http("POST", f"{server.base}/mcp/{s['session_id']}", {
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "submit", "arguments": {"claims": claims, "report": "r"}}})
    assert code == 200
    code, fin = http("POST", f"{server.base}/api/session/{s['session_id']}/finish", {"model": "t"})
    assert code == 200 and fin["ok"] is True, fin
    rec = json.loads((tmp_path / "runs" / "claims" / f"{task_id}.json").read_text())
    assert not rec.get("crash"), rec.get("crash")
    assert isinstance(rec.get("score"), dict) and "meets_spec" in rec["score"]
