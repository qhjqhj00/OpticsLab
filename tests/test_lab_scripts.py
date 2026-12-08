"""Run each lab's own physics checks: `opticslab/assets/bench/t*/test_t*.py` and `verify_t*.py`.

The scripts are plain Python programs that expect to run from their own directory (some write result files next to
themselves), so each one runs as a subprocess inside a temporary copy of the assets, never in the installed package.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys

import pytest

from opticslab.paths import ASSETS_DIR

TEST_SCRIPTS = sorted(ASSETS_DIR.glob("bench/t*/test_t*.py"))
VERIFY_SCRIPTS = sorted(ASSETS_DIR.glob("bench/t*/verify_t*.py"))
SCRIPTS = TEST_SCRIPTS + VERIFY_SCRIPTS

# How the scripts report a failed check: "FAIL name", "  [FAIL] name" or a final "all_ok False".
_FAILED_CHECK = re.compile(r"^\s*\[?FAIL\b|^all_ok\s+False\b", re.MULTILINE)


@pytest.fixture(scope="module")
def assets_copy(tmp_path_factory):
    dst = tmp_path_factory.mktemp("assets") / "assets"
    shutil.copytree(ASSETS_DIR, dst, ignore=shutil.ignore_patterns("__pycache__", "runs"))
    return dst


def test_every_lab_script_is_collected():
    assert len(TEST_SCRIPTS) >= 18 and len(VERIFY_SCRIPTS) >= 17


@pytest.mark.parametrize("script", SCRIPTS, ids=[f"{s.parent.name}/{s.stem}" for s in SCRIPTS])
def test_lab_script(assets_copy, script):
    rel = script.relative_to(ASSETS_DIR)
    workdir = (assets_copy / rel).parent
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    p = subprocess.run([sys.executable, rel.name], cwd=workdir, capture_output=True, text=True, timeout=900, env=env)
    out = p.stdout + p.stderr
    assert p.returncode == 0, out[-3000:]
    assert "Traceback" not in out, out[-3000:]
    assert not _FAILED_CHECK.search(out), out[-3000:]
