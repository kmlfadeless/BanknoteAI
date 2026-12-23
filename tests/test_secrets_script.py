"""scripts/secrets.sh: which git index the Docker fallback scans, and that it stops where it cannot see the right one.
`docker` is a stand-in that prints its arguments; the real scanners are tried by hand (docs/code-quality.md)."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "secrets.sh"
pytestmark = pytest.mark.skipif(os.name == "nt", reason="needs a POSIX sh and executable stand-ins")


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    for folder in (root / ".git" / "objects" / "info", root / "scripts", tmp_path / "bin", tmp_path / "elsewhere"):
        folder.mkdir(parents=True)
    shutil.copy(SCRIPT, root / "scripts")
    for index in (root / ".git/index", root / ".git/index.lock", tmp_path / "elsewhere/index", root / "index"):
        index.write_text("x")
    for name, body in (("gitleaks", "exit 126"), ("docker", 'printf "%s\\n" "$@"')):
        (tmp_path / "bin" / name).write_text(f"#!/bin/sh\n{body}\n")
        (tmp_path / "bin" / name).chmod(0o755)
    return root


def scan(repo, *args, **env):
    path = f"{repo.parent / 'bin'}:{os.environ['PATH']}"
    clean = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(["sh", "scripts/secrets.sh", *args], check=False, cwd=repo, env=clean | {"PATH": path} | env,
                          capture_output=True, text=True, timeout=20)


def refused(run):
    return run.returncode == 1 and "needs a native gitleaks" in run.stderr and "GIT_INDEX_FILE" not in run.stdout


@pytest.mark.parametrize("given, scanned", [
    (None, "index"), (".git/index", "index"), (".git/index.lock", "index.lock"), ("{repo}/.git/index.lock", "index.lock"),
    ("{repo}/scripts/../.git/index.lock", "index.lock")])
def test_the_container_reads_the_index_of_this_commit(repo, given, scanned):
    run = scan(repo, **({"GIT_INDEX_FILE": given.format(repo=repo)} if given else {}))
    assert run.returncode == 0 and f"GIT_INDEX_FILE=/repo/.git/{scanned}" in run.stdout.splitlines()


@pytest.mark.parametrize("given", ["{repo}/../elsewhere/index", "index", "../elsewhere/index", ".git/missing", ".git", "",
                                   ".git/objects/index"])
def test_an_index_elsewhere_is_never_replaced_by_the_one_of_the_same_name(repo, given):
    (repo / ".git/objects/index").write_text("x")
    assert refused(scan(repo, GIT_INDEX_FILE=given.format(repo=repo)))


def test_a_link_to_an_index_elsewhere_is_refused(repo):
    (repo / ".git/linked").symlink_to(repo.parent / "elsewhere/index")
    assert refused(scan(repo, GIT_INDEX_FILE=".git/linked"))


def test_git_data_outside_the_folder_is_refused(repo):
    assert refused(scan(repo, GIT_DIR=str(repo.parent / "elsewhere")))
    assert refused(scan(repo, GIT_OBJECT_DIRECTORY=str(repo.parent / "elsewhere")))
    assert scan(repo, GIT_DIR=".git").returncode == 0
    (repo / ".git/objects/info/alternates").write_text("/elsewhere/objects\n")
    assert refused(scan(repo))
    shutil.rmtree(repo / ".git")
    (repo / ".git").write_text("gitdir: /elsewhere\n")  # a linked worktree
    assert refused(scan(repo))


@pytest.mark.parametrize("args, scopes", [
    ((), ["--pre-commit --staged"]), (("history",), [""]), (("all",), ["", "--pre-commit --staged", "--pre-commit"])])
def test_what_is_scanned(repo, args, scopes):
    run = scan(repo, *args)
    calls = " ".join(run.stdout.split("\ngit\n", 1)[1].splitlines()).split(" git ")
    assert run.returncode == 0 and [c.split("--redact")[0].strip() for c in calls] == scopes


def test_every_scan_runs_and_one_finding_is_enough_to_fail(repo):
    docker = repo.parent / "bin" / "docker"
    docker.write_text('#!/bin/sh\necho scan\ncase "$*" in *--staged*) exit 1;; esac\n')
    run = scan(repo, "all")
    assert run.returncode == 1 and run.stdout.count("scan\n") == 3


@pytest.mark.parametrize("args, code", [((), 0), (("history",), 1), (("all",), 1)])
def test_the_history_of_a_shallow_clone_is_refused(repo, args, code):
    """Gitleaks would read the few commits that are there and pass."""
    (repo / ".git/shallow").write_text("0" * 40 + "\n")
    run = scan(repo, *args)
    assert run.returncode == code and ("--redact" in run.stdout) is not bool(code)


def test_the_output_is_always_redacted(repo):
    for args in ((), ("history",), ("all",)):
        calls = scan(repo, *args).stdout.split("\ngit\n")[1:]
        assert calls and all("--redact" in call.splitlines() for call in calls)


def test_an_unknown_scope_is_refused(repo):
    assert scan(repo, "everything").returncode == 2
