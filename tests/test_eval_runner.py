"""`opticslab-env eval` against a mock OpenAI-compatible endpoint: results, error reporting, locks, interrupts."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

import opticslab.openai_shim
from opticslab.eval_runner import EXIT_INCOMPLETE, EXIT_INTERRUPTED, EXIT_OK, run_eval
from opticslab.scoring import validate_run_dir

LINUX = sys.platform.startswith("linux")


def _eval(tmp_path, url, model, **kw):
    kw.setdefault("split", "smoke3")
    kw.setdefault("concurrency", 3)
    return run_eval(model=model, base_url=url, api_key="EMPTY", runs_dir=tmp_path / "runs",
                    run_tag=kw.pop("run_tag", "t"), progress_interval=0, **kw)


def test_smoke3_end_to_end_then_resume(tmp_path, mock_llm_url, capsys):
    assert _eval(tmp_path, mock_llm_url, "mock-compute") == EXIT_OK
    assert validate_run_dir(tmp_path / "runs" / "t", split="smoke3")["ok"]
    rec = json.loads((tmp_path / "runs" / "t" / "T2_101.json").read_text())
    assert rec["model"] == "mock-compute" and rec["max_turns"] == 120 and rec["runner"] == "opticslab-eval"
    capsys.readouterr()
    assert _eval(tmp_path, mock_llm_url, "mock-compute") == EXIT_OK  # resume: nothing left to do
    assert capsys.readouterr().out.count("SKIP (already complete)") == 3


def test_model_errors_are_reported_and_fail_the_run(tmp_path, mock_llm_url, capsys):
    assert _eval(tmp_path, mock_llm_url, "mock-401", tasks_filter=["T5_532"]) == EXIT_INCOMPLETE
    out = capsys.readouterr().out
    assert "HTTP 401" in out and "Incorrect API key provided (mock)" in out and "404" not in out
    assert not (tmp_path / "runs" / "t" / "T5_532.json").exists()

    assert _eval(tmp_path, mock_llm_url, "mock-400-late", tasks_filter=["T5_532"]) == EXIT_INCOMPLETE
    assert "context length exceeded (mock)" in capsys.readouterr().out
    assert not (tmp_path / "runs" / "t" / "T5_532.json").exists()


def test_rate_limited_runs_are_discarded(tmp_path, mock_llm_url, capsys, monkeypatch):
    monkeypatch.setattr(opticslab.openai_shim, "time", types.SimpleNamespace(sleep=lambda s: None, time=time.time))
    assert _eval(tmp_path, mock_llm_url, "mock-429", tasks_filter=["T5_532"]) == EXIT_INCOMPLETE
    assert "RATE_LIMITED" in capsys.readouterr().out
    assert not (tmp_path / "runs" / "t" / "T5_532.json").exists()


def test_max_completion_tokens_fallback(tmp_path, mock_llm_url, mock_requests):
    assert _eval(tmp_path, mock_llm_url, "mock-maxtok", tasks_filter=["T5_532"], max_tokens=256) == EXIT_OK
    assert mock_requests[0]["max_tokens"] == 256
    assert mock_requests[-1]["max_completion_tokens"] == 256 and mock_requests[-1]["max_tokens"] is None


def test_provider_fields_are_echoed_back(tmp_path, mock_llm_url):
    assert _eval(tmp_path, mock_llm_url, "mock-echo", tasks_filter=["T5_532"]) == EXIT_OK


def test_extra_headers_reach_the_model_api(tmp_path, mock_llm_url, mock_requests):
    assert _eval(tmp_path, mock_llm_url, "mock-submit", tasks_filter=["T5_532"],
                 extra_headers={"X-Test-Header": "yes"}) == EXIT_OK
    assert all(r["headers"].get("X-Test-Header") == "yes" for r in mock_requests)


def test_stale_lock_of_a_dead_process_is_recovered(tmp_path, mock_llm_url):
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    locks = tmp_path / "runs" / "t" / ".locks"
    locks.mkdir(parents=True)
    (locks / "T5_532.lock").write_text(f"{dead.pid}\n")  # v0.3.0 lock format
    assert _eval(tmp_path, mock_llm_url, "mock-submit", tasks_filter=["T5_532"]) == EXIT_OK
    assert (tmp_path / "runs" / "t" / "T5_532.json").exists()


def test_lock_of_a_live_process_is_respected(tmp_path, mock_llm_url, capsys):
    locks = tmp_path / "runs" / "t" / ".locks"
    locks.mkdir(parents=True)
    (locks / "T5_532.lock").write_text(json.dumps({"pid": os.getpid(), "host": os.uname().nodename}))
    assert _eval(tmp_path, mock_llm_url, "mock-submit", tasks_filter=["T5_532"]) == EXIT_INCOMPLETE
    out = capsys.readouterr().out
    assert f"locked by pid {os.getpid()}" in out and "already complete" not in out


# --- interrupts (real processes) --------------------------------------------------------------------------

def _start_eval_process(tmp_path, url, *extra):
    cmd = [sys.executable, "-m", "opticslab", "eval", "--model", "mock-slow", "--base-url", url,
           "--split", "eval200", "--limit", "6", "--concurrency", "2", "--progress-interval", "0",
           "--runs-dir", str(tmp_path / "runs"), "--run-tag", "int", *extra]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)


def _wait_for(pred, timeout=90.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.25)
    return False


def _worker_pids(tag: Path) -> list[int]:
    pids = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if "_worker" in cmd and str(tag) in cmd:
            pids.append(int(d.name))
    return pids


@pytest.mark.skipif(not LINUX, reason="process-group signals and /proc are Linux-specific")
@pytest.mark.parametrize("how", ["ctrl-c", "sigterm"])
def test_interrupt_stops_everything_and_keeps_no_partial_results(tmp_path, mock_llm_url, monkeypatch, how):
    monkeypatch.setenv("MOCK_SLOW_SEC", "30")
    runs = tmp_path / "runs" / "int"
    p = _start_eval_process(tmp_path, mock_llm_url)
    assert _wait_for(lambda: len(list((runs / ".locks").glob("*.lock"))) == 2 if (runs / ".locks").exists() else False)
    assert _wait_for(lambda: len(_worker_pids(runs)) == 2)
    t0 = time.time()
    if how == "ctrl-c":
        os.killpg(p.pid, signal.SIGINT)  # what a terminal does: the whole foreground process group
    else:
        p.send_signal(signal.SIGTERM)  # kill / docker stop / batch-scheduler preemption: main process only
    out, _ = p.communicate(timeout=90)
    assert p.returncode == EXIT_INTERRUPTED, out
    assert time.time() - t0 < 60, out
    assert "Interrupted" in out and "4 queued task(s) cancelled" in out
    assert not list((runs / ".locks").glob("*.lock"))
    assert not list(runs.glob("T*.json"))
    assert _wait_for(lambda: not _worker_pids(runs), timeout=15)


@pytest.mark.skipif(not LINUX, reason="/proc is Linux-specific")
def test_killed_runner_leaves_no_orphans_and_resumes(tmp_path, mock_llm_url, monkeypatch):
    monkeypatch.setenv("MOCK_SLOW_SEC", "30")
    runs = tmp_path / "runs" / "int"
    p = _start_eval_process(tmp_path, mock_llm_url)
    assert _wait_for(lambda: len(_worker_pids(runs)) == 2)
    p.kill()  # SIGKILL / OOM killer: no cleanup code runs
    p.communicate(timeout=30)
    assert _wait_for(lambda: not _worker_pids(runs), timeout=15), "orphaned workers kept running"
    time.sleep(3)
    assert not list(runs.glob("T*.json")), "an orphaned worker wrote a result"
    assert len(list((runs / ".locks").glob("*.lock"))) == 2  # stale locks remain ...
    tasks = [f.stem for f in (runs / ".locks").glob("*.lock")]
    rc = run_eval(model="mock-submit", base_url=mock_llm_url, api_key="EMPTY", split="eval200", tasks_filter=tasks,
                  runs_dir=tmp_path / "runs", run_tag="int", progress_interval=0)
    assert rc == EXIT_OK  # ... and are recovered on resume
    assert sorted(f.stem for f in runs.glob("T*.json")) == sorted(tasks)
