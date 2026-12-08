"""The Claude Code harness script must speak the server's API (turn budgets, model attribution, finish)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from conftest import http
from opticslab.paths import load_manifest

REPO = Path(__file__).resolve().parents[1]
WORKER = REPO / "opticslab" / "harness" / "claude_code_worker.py"
FAKE_CLAUDE = Path(__file__).resolve().parent / "fake_claude.py"


def _run_worker(server, tmp_path, tasks, *extra, env_extra=None):
    log = tmp_path / "fake_claude.jsonl"
    env = dict(os.environ, FAKE_CLAUDE_LOG=str(log), **(env_extra or {}))
    p = subprocess.run(
        [sys.executable, str(WORKER), "--server", server.base, "--model", "fake-model", "--run-tag", "cc",
         "--claude-bin", str(FAKE_CLAUDE), "--tasks", ",".join(tasks), "--concurrency", "2", *extra],
        capture_output=True, text=True, timeout=600, env=env,
    )
    calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return p, calls


def test_claude_code_worker_contract(server, tmp_path):
    t1 = next(t["task_id"] for t in load_manifest("eval200")["tasks"] if t["prefix"] == "T1")
    p, calls = _run_worker(server, tmp_path, [t1, "T5_532"])
    assert p.returncode == 0, p.stdout + p.stderr
    assert sorted(c["max_turns"] for c in calls) == ["160", "80"]  # per-topic budgets, not always 80
    assert all(c["model"] == "fake-model" and c["tools"] == "" and c["strict"] for c in calls)
    rec = json.loads((tmp_path / "runs" / "cc" / "T5_532.json").read_text())
    assert rec["model"] == "fake-model" and rec["runner"] == "claude-code" and rec["track"] == "mcp-only"
    assert rec["cost_usd"] == 0.0123 and rec["max_turns"] == 80
    t5_line = next(line for line in p.stdout.splitlines() if "T5_532" in line and "norm=" in line)
    assert "norm=None" not in t5_line and "h=None" not in t5_line  # score fields are read from the reply
    _, h = http("GET", f"{server.base}/health")
    assert h["active_sessions"] == 0

    # Rerun: finished tasks are skipped, never overwritten.
    p, calls2 = _run_worker(server, tmp_path, [t1, "T5_532"])
    assert len(calls2) == len(calls) and "All tasks already completed" in p.stdout


def test_failed_cli_runs_do_not_leak_sessions(server, tmp_path):
    p, _ = _run_worker(server, tmp_path, ["T5_532"], "--max-retries", "0", "--cooldown-sec", "0",
                       env_extra={"FAKE_CLAUDE_FAIL": "1"})
    assert "RATE_LIMIT_SKIP" in p.stdout, p.stdout + p.stderr
    _, h = http("GET", f"{server.base}/health")
    assert h["active_sessions"] == 0
    assert not (tmp_path / "runs" / "cc" / "T5_532.json").exists()


CODEX_WORKER = REPO / "opticslab" / "harness" / "codex_worker.py"
FAKE_CODEX = Path(__file__).resolve().parent / "fake_codex.py"


def test_codex_worker_contract(server, tmp_path):
    log = tmp_path / "fake_codex.jsonl"
    home = tmp_path / "codex_home"
    home.mkdir()
    env = dict(os.environ, FAKE_CODEX_LOG=str(log))
    p = subprocess.run(
        [sys.executable, str(CODEX_WORKER), "--server", server.base, "--model", "fake-gpt", "--run-tag", "cx",
         "--codex-bin", str(FAKE_CODEX), "--codex-home", str(home), "--tasks", "T2_101", "--cooldown-sec", "0"],
        capture_output=True, text=True, timeout=600, env=env,
    )
    assert p.returncode == 0, p.stdout + p.stderr
    seen = json.loads(log.read_text().splitlines()[0])
    assert "submit" in seen["approved_tools"] and "compute" in seen["approved_tools"]  # MCP tools auto-approved
    assert seen["turn_budget"] == ["120"]  # T2 budget, not the 80 fallback
    rec = json.loads((tmp_path / "runs" / "cx" / "T2_101.json").read_text())
    assert rec["model"] == "fake-gpt" and rec["runner"] == "codex-cli" and rec["max_turns"] == 120
    _, h = http("GET", f"{server.base}/health")
    assert h["active_sessions"] == 0
