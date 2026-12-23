"""scripts/review.sh (`make review`): every check runs, also after one that failed, and only a blocking one fails it. `docker`
and the secret scan are stand-ins that write down their call and fail when the test says so."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ["lint", "secrets", "report", "audit"]
STAND_IN = '#!/bin/sh\nfor last; do :; done\necho "$last" >> "$CALLS"\ncase " $FAIL " in *" $last "*) exit 3;; esac\n'


@pytest.fixture
def review(tmp_path):
    for folder in ("repo/scripts", "bin"):
        (tmp_path / folder).mkdir(parents=True)
    shutil.copy(ROOT / "scripts/review.sh", tmp_path / "repo/scripts")
    (tmp_path / "repo/scripts/secrets.sh").write_text(STAND_IN.replace("$last", "secrets"))
    (tmp_path / "bin/docker").write_text(STAND_IN)
    (tmp_path / "bin/docker").chmod(0o755)

    def run(*fail):
        calls = tmp_path / "calls"
        calls.write_text("")
        done = subprocess.run(["sh", "repo/scripts/review.sh"], check=False, cwd=tmp_path, capture_output=True, text=True,
                              timeout=20, env=os.environ | {"PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
                                                            "CALLS": str(calls), "FAIL": " ".join(fail)})
        return done, calls.read_text().split()
    return run


@pytest.mark.skipif(os.name == "nt", reason="needs a POSIX sh and executable stand-ins")
@pytest.mark.parametrize("fail, code", [
    ((), 0), (("lint",), 1), (("secrets",), 1), (("report",), 0), (("audit",), 0), (("lint", "audit"), 1), (tuple(CHECKS), 1)])
def test_every_check_runs_and_only_a_blocking_one_fails_the_review(review, fail, code):
    done, calls = review(*fail)
    assert calls == CHECKS and done.returncode == code
    summary = done.stdout.split("#### Summary\n")[1].splitlines()
    assert ["failed" in line for line in summary] == [name in fail for name in CHECKS]


@pytest.mark.skipif(not (ROOT / "Makefile").is_file(), reason="not in the image: checked in the repository's test runs")
def test_make_review_runs_the_script_and_waits_for_no_other_target():
    assert "\nreview:\n\tsh scripts/review.sh\n" in (ROOT / "Makefile").read_text(encoding="utf-8")
