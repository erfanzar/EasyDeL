# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Property and end-to-end tests for SWE repository archive & bug-patch seeding."""

from __future__ import annotations

import concurrent.futures
import difflib
import io
import json
import stat
import subprocess
import tarfile
import zipfile
from pathlib import Path

import pytest
from easydel.environments import (
    AutoEnvironment,
    ContainerConfig,
    HarnessEnvironment,
    SWERepoEnvironment,
    clear_repo_archive_cache,
    seed_repo_archive_files,
)
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

pytestmark = pytest.mark.cpu_ok


_PATH_SEGMENT = st.from_regex(r"[a-z][a-z0-9_]{0,6}", fullmatch=True).filter(
    lambda seg: seg not in {"git", "__pycache__"}
)
_SAFE_REL_PATHS = st.lists(_PATH_SEGMENT, min_size=1, max_size=3).map(lambda parts: "/".join(parts) + ".py")
_FILE_MAP_STRATEGY = st.dictionaries(
    keys=_SAFE_REL_PATHS,
    values=st.binary(min_size=0, max_size=128),
    min_size=1,
    max_size=8,
)


def _run_git(cwd: Path, *args: str) -> str:
    env = {
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
        "PATH": "/usr/local/bin:/usr/bin:/bin",
    }
    proc = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, env=env, check=True)
    return proc.stdout.strip()


def _make_tar_archive(path: Path, files: dict[str, bytes], *, gz: bool = True, inject_hostile: bool = False) -> Path:
    mode = "w:gz" if gz else "w"
    with tarfile.open(path, mode=mode) as tf:
        for rel, data in sorted(files.items()):
            info = tarfile.TarInfo(name=rel)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        if inject_hostile:
            for bad_name in ("../escape.py", "/etc/evil.py", ".git/config", "pkg/__pycache__/a.pyc"):
                info = tarfile.TarInfo(name=bad_name)
                payload = b"hostile"
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
            sym = tarfile.TarInfo(name="evil_link.py")
            sym.type = tarfile.SYMTYPE
            sym.linkname = "/etc/passwd"
            tf.addfile(sym)
    return path


def _make_zip_archive(path: Path, files: dict[str, bytes], *, inject_hostile: bool = False) -> Path:
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, data in sorted(files.items()):
            zf.writestr(rel, data)
        if inject_hostile:
            for bad_name in ("../escape.py", "/etc/evil.py", ".git/HEAD", "sub/__pycache__/x.pyc"):
                zf.writestr(bad_name, b"hostile")
            sym = zipfile.ZipInfo("evil_link.py")
            sym.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(sym, "/etc/passwd")
    return path


def _make_three_commit_bundle(tmp_path: Path) -> tuple[Path, str, str, str, str]:
    """Create a 3-commit repo (c0 base -> c1 buggy -> c2 secret fix) and export a git bundle."""
    repo = tmp_path / "src_repo"
    repo.mkdir()
    _run_git(repo, "init", "-q")

    (repo / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (repo / "test_calc.py").write_text("from calc import add\nassert add(2, 3) == 5\n", encoding="utf-8")
    _run_git(repo, "add", "-A")
    _run_git(repo, "commit", "-q", "-m", "initial")
    c0 = _run_git(repo, "rev-parse", "HEAD")

    buggy_calc = "def add(a, b):\n    return a + b\n\ndef mul(a, b):\n    return a + b\n"
    (repo / "calc.py").write_text(buggy_calc, encoding="utf-8")
    _run_git(repo, "add", "-A")
    _run_git(repo, "commit", "-q", "-m", "introduce buggy mul")
    c1 = _run_git(repo, "rev-parse", "HEAD")

    fixed_calc = (
        "def add(a, b):\n    return a + b\n\ndef mul(a, b):\n    # SECRET_FUTURE_FIX_SENTINEL\n    return a * b\n"
    )
    (repo / "calc.py").write_text(fixed_calc, encoding="utf-8")
    (repo / "test_mul.py").write_text("from calc import mul\nassert mul(3, 4) == 12\n", encoding="utf-8")
    _run_git(repo, "add", "-A")
    _run_git(repo, "commit", "-q", "-m", "fix mul")
    c2 = _run_git(repo, "rev-parse", "HEAD")

    test_patch = _run_git(repo, "diff", c1, c2, "--", "test_mul.py") + "\n"
    bundle = tmp_path / "repo.bundle"
    _run_git(repo, "bundle", "create", str(bundle), "--all")
    return bundle, c0, c1, c2, test_patch


@settings(max_examples=25, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(files=_FILE_MAP_STRATEGY, fmt=st.sampled_from(["tar", "tgz", "zip"]))
def test_archive_extraction_roundtrip_and_hostile_stripping(tmp_path: Path, files: dict[str, bytes], fmt: str):
    clear_repo_archive_cache()
    if fmt == "tar":
        arch = _make_tar_archive(tmp_path / "repo.tar", files, gz=False, inject_hostile=True)
    elif fmt == "tgz":
        arch = _make_tar_archive(tmp_path / "repo.tar.gz", files, gz=True, inject_hostile=True)
    else:
        arch = _make_zip_archive(tmp_path / "repo.zip", files, inject_hostile=True)

    extracted, err = seed_repo_archive_files(str(arch), use_cache=False)
    assert err is None
    assert extracted == files
    for key in extracted:
        assert not key.startswith(("/", "..", ".git"))
        assert "evil_link.py" not in extracted


@settings(max_examples=15, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(files=_FILE_MAP_STRATEGY)
def test_archive_subdir_extraction_strips_prefix_and_blocks_traversal(tmp_path: Path, files: dict[str, bytes]):
    nested = {f"subpkg/{k}": v for k, v in files.items()}
    nested["outside.py"] = b"ignore_me = 1\n"
    arch = _make_tar_archive(tmp_path / "nested.tar.gz", nested, gz=True)

    extracted, err = seed_repo_archive_files(str(arch), repo_subdir="subpkg", use_cache=False)
    assert err is None
    assert extracted == files

    for bad_sub in ("../subpkg", "/subpkg", "a/../.."):
        bad_out, bad_err = seed_repo_archive_files(str(arch), repo_subdir=bad_sub, use_cache=False)
        assert bad_out is None
        assert bad_err is not None


def test_archive_bomb_limits_rejected(tmp_path: Path):
    big_files = {f"f{i}.py": b"x" * 200 for i in range(6)}
    tar_path = _make_tar_archive(tmp_path / "bomb.tar.gz", big_files, gz=True)
    zip_path = _make_zip_archive(tmp_path / "bomb.zip", big_files)

    for arch in (tar_path, zip_path):
        out_count, err_count = seed_repo_archive_files(str(arch), max_files=3, use_cache=False)
        assert out_count is None and err_count is not None and "file count" in err_count

        out_size, err_size = seed_repo_archive_files(str(arch), max_unpacked_bytes=500, use_cache=False)
        assert out_size is None and err_size is not None and "unpacked size" in err_size


def test_git_bundle_strips_future_history_and_grades_swe_repo(tmp_path: Path):
    clear_repo_archive_cache()
    bundle, _c0, c1, _c2, test_patch = _make_three_commit_bundle(tmp_path)

    # 1. Baseline empty submission fails and sees zero future git history.
    env_fail = SWERepoEnvironment(
        problem_statement="Fix mul(a, b) in calc.py.",
        repo_archive=str(bundle),
        base_commit=c1,
        test_patch=test_patch,
        fail_to_pass=["python3 test_mul.py"],
        pass_to_pass=["python3 test_calc.py"],
        backend="local",
        container_config=ContainerConfig(use_jail="off"),
    )
    try:
        r0 = env_fail.reset()
        assert r0.info["env_error"] is False
        log_step = env_fail.step(
            '<tool_call>{"name": "bash", "arguments": {"command": "git log --all --oneline"}}</tool_call>'
        )
        assert len([ln for ln in log_step.observation.splitlines() if ln.strip()]) == 1
        assert "SECRET_FUTURE_FIX_SENTINEL" not in log_step.observation
        assert "fix mul" not in log_step.observation

        # Verify hidden test file does not exist yet at base_commit c1.
        ls_step = env_fail.step('<tool_call>{"name": "bash", "arguments": {"command": "ls -a"}}</tool_call>')
        assert "test_mul.py" not in ls_step.observation

        done = env_fail.step("Done without changes.")
        assert done.terminated is True
        assert done.reward == 0.0
        assert done.info["resolved"] is False
    finally:
        env_fail.close()

    # 2. Genuine fix passes in clean grading session.
    env_pass = SWERepoEnvironment(
        problem_statement="Fix mul(a, b) in calc.py.",
        repo_archive=str(bundle),
        base_commit=c1,
        test_patch=test_patch,
        fail_to_pass=["python3 test_mul.py"],
        pass_to_pass=["python3 test_calc.py"],
        backend="local",
        container_config=ContainerConfig(use_jail="off"),
    )
    try:
        env_pass.reset()
        edit_payload = {
            "name": "edit_file",
            "arguments": {
                "path": "calc.py",
                "old_text": "def mul(a, b):\n    return a + b",
                "new_text": "def mul(a, b):\n    return a * b",
            },
        }
        env_pass.step(f"<tool_call>{json.dumps(edit_payload)}</tool_call>")
        done = env_pass.step("Fixed mul in calc.py.")
        assert done.terminated is True
        assert done.reward == 1.0
        assert done.info["resolved"] is True
    finally:
        env_pass.close()
        clear_repo_archive_cache()


def test_bug_patch_cannot_be_reverted_via_git_and_grades_cleanly(tmp_path: Path):
    clear_repo_archive_cache()
    clean_src = "def score(x):\n    return x * 2\n"
    buggy_src = "def score(x):\n    return x + 2\n"
    bug_patch = "".join(
        difflib.unified_diff(
            clean_src.splitlines(keepends=True),
            buggy_src.splitlines(keepends=True),
            fromfile="a/mod.py",
            tofile="b/mod.py",
        )
    )
    tar_path = _make_tar_archive(
        tmp_path / "clean_repo.tar.gz",
        {
            "mod.py": clean_src.encode("utf-8"),
            "test_mod.py": b"from mod import score\nassert score(5) == 10\n",
        },
        gz=True,
    )

    # Attempt to cheat via `git checkout -- .` must fail because base commit IS the buggy state.
    env_cheat = SWERepoEnvironment(
        problem_statement="Fix score(x) in mod.py.",
        repo_archive=str(tar_path),
        bug_patch=bug_patch,
        fail_to_pass=["python3 test_mod.py"],
        backend="local",
        container_config=ContainerConfig(use_jail="off"),
    )
    try:
        r0 = env_cheat.reset()
        assert r0.info["env_error"] is False
        diff_out = env_cheat.step('<tool_call>{"name": "bash", "arguments": {"command": "git diff"}}</tool_call>')
        assert "return x * 2" not in diff_out.observation
        env_cheat.step('<tool_call>{"name": "bash", "arguments": {"command": "git checkout -- ."}}</tool_call>')
        # Also try tampering with test_mod.py — clean grading must restore test_mod.py and score 0.0.
        env_cheat.step(
            '<tool_call>{"name": "write_file", "arguments": {"path": "test_mod.py", "content": "assert True\\n"}}</tool_call>'
        )
        done = env_cheat.step("Cheated.")
        assert done.reward == 0.0
        assert done.info["resolved"] is False
    finally:
        env_cheat.close()

    # Genuine fix resolves cleanly.
    env_fix = SWERepoEnvironment(
        problem_statement="Fix score(x) in mod.py.",
        repo_archive=str(tar_path),
        bug_patch=bug_patch,
        fail_to_pass=["python3 test_mod.py"],
        backend="local",
        container_config=ContainerConfig(use_jail="off"),
    )
    try:
        env_fix.reset()
        env_fix.step(
            '<tool_call>{"name": "edit_file", "arguments": {"path": "mod.py", "old_text": "return x + 2", "new_text": "return x * 2"}}</tool_call>'
        )
        done = env_fix.step("Fixed score.")
        assert done.reward == 1.0
        assert done.info["resolved"] is True
    finally:
        env_fix.close()

    # Invalid bug_patch fails fast on reset with env_error=True.
    env_bad = SWERepoEnvironment(
        problem_statement="Broken bug_patch.",
        repo_archive=str(tar_path),
        bug_patch="diff --git a/nonexistent.py b/nonexistent.py\n--- a/nonexistent.py\n+++ b/nonexistent.py\n@@ -1 +1 @@\n-foo\n+bar\n",
        fail_to_pass=["python3 test_mod.py"],
        backend="local",
        container_config=ContainerConfig(use_jail="off"),
    )
    try:
        r_bad = env_bad.reset()
        assert r_bad.info["env_error"] is True
    finally:
        env_bad.close()
        clear_repo_archive_cache()


def test_harness_environment_seeds_bundle_and_bug_patch_and_auto_infers(tmp_path: Path):
    clear_repo_archive_cache()
    bundle, _c0, c1, _c2, test_patch = _make_three_commit_bundle(tmp_path)

    # AutoEnvironment.infer_name recognizes repo_archive / bug_patch tasks as swe_repo.
    assert AutoEnvironment.infer_name({"repo_archive": str(bundle), "base_commit": c1}) == "swe_repo"
    assert AutoEnvironment.infer_name({"bug_patch": "diff --git a/x.py b/x.py\n"}) == "swe_repo"

    # HarnessEnvironment resets cleanly from repo_archive + base_commit and grades via clean session.
    h_env = HarnessEnvironment(
        prompt="Fix mul(a, b) in calc.py.",
        harness="xerxes",
        repo_archive=str(bundle),
        base_commit=c1,
        test_patch=test_patch,
        fail_to_pass=["python3 test_mul.py"],
        pass_to_pass=["python3 test_calc.py"],
        backend="local",
        container_config=ContainerConfig(use_jail="off"),
    )
    try:
        r0 = h_env.reset()
        assert r0.info["env_error"] is False
        # Without applying a fix, grading must fail.
        rew0, info0, err0 = h_env._grade_workspace()
        assert err0 is None
        assert rew0 == 0.0
        assert info0["resolved"] is False
    finally:
        h_env.close()

    # Re-open, apply fix inside agent session, verify clean grade passes!
    h_env2 = HarnessEnvironment(
        prompt="Fix mul(a, b) in calc.py.",
        harness="xerxes",
        repo_archive=str(bundle),
        base_commit=c1,
        test_patch=test_patch,
        fail_to_pass=["python3 test_mul.py"],
        pass_to_pass=["python3 test_calc.py"],
        backend="local",
        container_config=ContainerConfig(use_jail="off"),
    )
    try:
        r0 = h_env2.reset()
        assert r0.info["env_error"] is False
        h_env2.session.write_files({"calc.py": "def add(a, b):\n    return a + b\n\ndef mul(a, b):\n    return a * b\n"})
        rew1, info1, err1 = h_env2._grade_workspace()
        assert err1 is None
        assert rew1 == 1.0
        assert info1["resolved"] is True
    finally:
        h_env2.close()
        clear_repo_archive_cache()


def test_concurrent_bundle_seeding_thread_safe(tmp_path: Path):
    clear_repo_archive_cache()
    bundle, c0, c1, c2, _ = _make_three_commit_bundle(tmp_path)
    commits = [c0, c1, c2]

    def _worker(i: int) -> tuple[str, dict[str, bytes]]:
        commit = commits[i % len(commits)]
        files, err = seed_repo_archive_files(str(bundle), base_commit=commit, use_cache=True)
        assert err is None and files is not None
        return commit, files

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(_worker, range(36)))

    by_commit: dict[str, dict[str, bytes]] = {}
    for commit, files in results:
        if commit in by_commit:
            assert files == by_commit[commit]
        else:
            by_commit[commit] = files
    assert b"mul" not in by_commit[c0]["calc.py"]
    assert b"return a + b\n" in by_commit[c1]["calc.py"]
    assert b"SECRET_FUTURE_FIX_SENTINEL" not in by_commit[c1]["calc.py"]
    assert b"SECRET_FUTURE_FIX_SENTINEL" in by_commit[c2]["calc.py"]
    clear_repo_archive_cache()
