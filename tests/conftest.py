from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))

import mock_llm  # noqa: E402

from opticslab.mcp_server import EvalMCPServer  # noqa: E402
from opticslab.paths import load_manifest  # noqa: E402


def http(method: str, url: str, body=None, raw: bytes | None = None, headers=None, timeout: float = 300.0):
    """Return (status, parsed JSON body or None)."""
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            text = r.read().decode()
            return r.status, (json.loads(text) if text else None)
    except urllib.error.HTTPError as e:
        text = e.read().decode()
        return e.code, (json.loads(text) if text else None)


def one_task_per_topic() -> list[str]:
    seen, out = set(), []
    for t in load_manifest("eval200")["tasks"]:
        if t["prefix"] not in seen:
            seen.add(t["prefix"])
            out.append(t["task_id"])
    return out


@pytest.fixture
def server(tmp_path):
    srv = EvalMCPServer(host="127.0.0.1", port=0, runs_dir=tmp_path / "runs")
    srv.start_background()
    srv.base = f"http://127.0.0.1:{srv.bound_port}"
    yield srv
    srv.shutdown()


@pytest.fixture(scope="session")
def mock_llm_url():
    srv = mock_llm.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


@pytest.fixture
def mock_requests():
    mock_llm.REQUESTS.clear()
    return mock_llm.REQUESTS
