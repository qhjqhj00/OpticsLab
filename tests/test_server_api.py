"""HTTP API and MCP protocol behaviour of `opticslab-env serve`."""
from __future__ import annotations

import json

from conftest import http


def start(server, task_id="T5_532", **body):
    return http("POST", f"{server.base}/api/session/start", {"task_id": task_id, "run_tag": "t", **body})


def rpc(server, sid, method, params=None, req_id=1):
    return http("POST", f"{server.base}/mcp/{sid}",
                {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}})


def test_health_and_public_manifests(server):
    code, h = http("GET", f"{server.base}/health")
    assert code == 200 and h["ok"] is True
    for split, total in (("eval200", 200), ("train800", 800), ("smoke3", 3)):
        code, m = http("GET", f"{server.base}/api/manifest/{split}")
        assert code == 200 and m["total"] == total
        assert all("anchor_summary" not in t for t in m["tasks"])


def test_manifest_endpoint_rejects_paths_and_unknown_splits(server):
    for split in ("nope", "..%2F..%2Fetc%2Fpasswd", "%2Fetc%2Fhostname"):
        code, _ = http("GET", f"{server.base}/api/manifest/{split}")
        assert code == 404
    code, _ = http("GET", f"{server.base}/api/manifest/eval200?run_tag=../x")
    assert code == 400


def test_run_tag_must_be_a_single_safe_path_component(server, tmp_path):
    for bad in ("../escaped", "/abs/path", "a/b", "..", ".hidden", "x" * 200):
        code, body = start(server, run_tag=bad)
        assert code == 400, bad
        assert "invalid run_tag" in body["error"]
    assert not (tmp_path / "escaped").exists()


def test_malformed_json_gets_400_not_a_dropped_connection(server):
    code, body = http("POST", f"{server.base}/api/session/start", raw=b"{not json")
    assert code == 400 and "not valid JSON" in body["error"]
    code, s = start(server)
    assert code == 200
    code, body = http("POST", f"{server.base}/mcp/{s['session_id']}", raw=b"{oops")
    assert code == 400 and body["error"]["code"] == -32700
    http("POST", f"{server.base}/api/session/{s['session_id']}/finish", {})


def test_protocol_version_negotiation(server):
    _, s = start(server)
    sid = s["session_id"]
    _, r = rpc(server, sid, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}})
    assert r["result"]["protocolVersion"] == "2025-06-18"
    _, r = rpc(server, sid, "initialize", {"protocolVersion": "1999-01-01", "capabilities": {}})
    assert r["result"]["protocolVersion"] == "2025-11-25"
    http("POST", f"{server.base}/api/session/{sid}/finish", {})


def test_non_object_tool_arguments_are_rejected_without_ending_the_session(server):
    _, s = start(server)
    sid = s["session_id"]
    _, r = rpc(server, sid, "tools/call", {"name": "submit", "arguments": "claims=1"})
    assert r["result"]["isError"] is True
    _, r = rpc(server, sid, "tools/call", {"name": "compute", "arguments": {"expression": "2*3"}})
    assert r["result"]["isError"] is False and "6" in r["result"]["content"][0]["text"]
    http("POST", f"{server.base}/api/session/{sid}/finish", {})


def test_discarded_finish_is_a_normal_response(server, tmp_path):
    _, s = start(server)
    code, fin = http("POST", f"{server.base}/api/session/{s['session_id']}/finish",
                     {"is_error": True, "claude_exit_code": 1, "final_text": "model API error: HTTP 401: bad key"})
    assert code == 200
    assert fin["ok"] is False and fin["discarded"] is True and "401" in fin["reason"]
    assert not (tmp_path / "runs" / "t" / "T5_532.json").exists()
    assert not list((tmp_path / "runs" / "t").glob(".*partial*"))


def test_finish_unknown_session_is_404(server):
    code, body = http("POST", f"{server.base}/api/session/deadbeef/finish", {})
    assert code == 404 and body["ok"] is False


def test_record_fields_and_older_client_aliases(server, tmp_path):
    code, s = start(server, task_id="T2_101", model_name="old-client-model")
    assert code == 200
    assert s["recommended_max_turns"] == s["max_turns"] == 120
    assert s["tool_names"] == [t["name"] for t in s["tools"]]
    rpc(server, s["session_id"], "tools/call", {"name": "submit", "arguments": {"claims": {}, "report": "r"}})
    code, fin = http("POST", f"{server.base}/api/session/{s['session_id']}/finish", {"total_cost_usd": 0.5})
    assert code == 200 and fin["ok"] is True and fin["submitted"] is True
    assert fin["summary"]["meets_spec"] == fin["meets_spec"]
    rec = json.loads((tmp_path / "runs" / "t" / "T2_101.json").read_text())
    assert rec["model"] == "old-client-model"
    assert rec["max_turns"] == 120 and rec["internal_max_turns"] == 400
    assert rec["cost_usd"] == 0.5
    assert not (tmp_path / "runs" / "t" / "T2_101.runner.log").exists()  # empty logs are removed


def test_abandoned_sessions_are_reaped(server, tmp_path):
    _, s = start(server)
    _, h = http("GET", f"{server.base}/health")
    assert h["active_sessions"] == 1
    reaped = server.reap_idle_sessions(now=10**12)
    assert reaped == [s["session_id"]]
    _, h = http("GET", f"{server.base}/health")
    assert h["active_sessions"] == 0
    assert not (tmp_path / "runs" / "t" / "T5_532.json").exists()  # unsubmitted: discarded, can be rerun
