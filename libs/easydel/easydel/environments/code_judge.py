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

"""Single-turn and multi-turn code execution RL environment with isolated unit-test grading."""

from __future__ import annotations

import collections.abc
import re
import secrets
import sys
import typing as tp

from ._base import ResetResult, SandboxEnvironment, StepResult, register_environment
from .runtime import ContainerConfig, ExecResult, KiriRuntime, LocalSandboxSession, SandboxInfraError, SandboxPool
from .swe_repo import parse_nonce_json_line, unscorable_step

# Closed exact-type codec (None/bool/int/float/str/bytes/list/tuple/set/frozenset/dict): prevents untrusted
# child solutions from returning objects with custom __eq__ or deeply nested bombs across the IPC boundary.
_VALUE_CODEC_SRC = r"""
_ED_MAX_DEPTH = 64

def _ed_enc(v, d=0):
    if d > _ED_MAX_DEPTH:
        raise TypeError("value nested too deeply")
    k = type(v)
    if v is None: return ["n"]
    if k is bool: return ["b", v]
    if k is int: return ["i", str(v)]
    if k is float: return ["f", repr(v)]
    if k is str: return ["s", v]
    if k is bytes: return ["y", v.hex()]
    if k is list: return ["l", [_ed_enc(x, d + 1) for x in v]]
    if k is tuple: return ["t", [_ed_enc(x, d + 1) for x in v]]
    if k is set: return ["S", [_ed_enc(x, d + 1) for x in v]]
    if k is frozenset: return ["F", [_ed_enc(x, d + 1) for x in v]]
    if k is dict: return ["d", [[_ed_enc(a, d + 1), _ed_enc(b, d + 1)] for a, b in v.items()]]
    raise TypeError("unsupported value of type " + k.__name__)

def _ed_dec(raw, d=0):
    if d > _ED_MAX_DEPTH or type(raw) is not list or not raw or type(raw[0]) is not str:
        raise ValueError("malformed value")
    tag = raw[0]
    if tag == "n" and len(raw) == 1: return None
    if len(raw) != 2: raise ValueError("malformed value")
    body = raw[1]
    if tag == "b" and type(body) is bool: return body
    if tag == "i" and type(body) is str: return int(body)
    if tag == "f" and type(body) is str: return float(body)
    if tag == "s" and type(body) is str: return body
    if tag == "y" and type(body) is str: return bytes.fromhex(body)
    if type(body) is not list: raise ValueError("malformed value")
    if tag == "l": return [_ed_dec(x, d + 1) for x in body]
    if tag == "t": return tuple(_ed_dec(x, d + 1) for x in body)
    if tag == "S": return {_ed_dec(x, d + 1) for x in body}
    if tag == "F": return frozenset(_ed_dec(x, d + 1) for x in body)
    if tag == "d":
        out = {}
        for pair in body:
            if type(pair) is not list or len(pair) != 2: raise ValueError("malformed value")
            out[_ed_dec(pair[0], d + 1)] = _ed_dec(pair[1], d + 1)
        return out
    raise ValueError("malformed value")
"""

_SOLUTION_SERVER_SRC = (
    "import json, os, sys, types\n"
    + _VALUE_CODEC_SRC
    + r"""
_ed_in = os.fdopen(os.dup(0), "r", encoding="utf-8", errors="replace")
_ed_out = os.fdopen(os.dup(1), "w", encoding="utf-8")
_ed_null = os.open(os.devnull, os.O_RDONLY)
os.dup2(_ed_null, 0); os.close(_ed_null); os.dup2(2, 1)

def _ed_send(obj):
    _ed_out.write(json.dumps(obj) + "\n"); _ed_out.flush()

_ed_path = os.path.abspath(sys.argv[1])
_ed_ns = {"__name__": "solution", "__file__": _ed_path}
with open(_ed_path, "r", encoding="utf-8") as _ed_f:
    exec(compile(_ed_f.read(), _ed_path, "exec"), _ed_ns)

_ed_names = {}
for _ed_k, _ed_v in list(_ed_ns.items()):
    if _ed_k.startswith("__") or isinstance(_ed_v, types.ModuleType):
        continue
    if callable(_ed_v):
        _ed_names[_ed_k] = ["call"]
    else:
        try:
            _ed_names[_ed_k] = ["val", _ed_enc(_ed_v)]
        except Exception:
            pass
_ed_send({"names": _ed_names})

for _ed_line in _ed_in:
    _ed_req = json.loads(_ed_line)
    _ed_rid = _ed_req.get("id")
    try:
        _ed_res = _ed_ns[_ed_req["name"]](*[_ed_dec(a) for a in _ed_req["args"]], **{k: _ed_dec(v) for k, v in _ed_req["kwargs"].items()})
    except BaseException as _ed_exc:
        _ed_send({"id": _ed_rid, "exc": [type(_ed_exc).__name__, str(_ed_exc)[:2000]]})
        continue
    try:
        _ed_send({"id": _ed_rid, "ok": _ed_enc(_ed_res)})
    except Exception as _ed_exc:
        _ed_send({"id": _ed_rid, "unsupported": str(_ed_exc)[:2000]})
"""
)

# Trusted parent runner: PR_SET_DUMPABLE=0, closed FDs, isolated child solution server, single nonce verdict.
_TEST_RUNNER_TEMPLATE = (
    "import builtins, json, os, select, subprocess, sys, threading, time, traceback\n"
    + _VALUE_CODEC_SRC
    + r"""
try:
    import ctypes as _ed_ctypes
    _ed_ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)
except Exception:
    pass
_ed_null = os.open(os.devnull, os.O_RDONLY)
os.dup2(_ed_null, 0); os.close(_ed_null); os.closerange(3, 4096)

_ED_NONCE, _ED_SOLUTION, _ED_TESTS = __ED_NONCE__, __ED_SOLUTION__, __ED_TESTS__
_ED_BUDGET, _ED_SERVER, _ED_MAX_LINE = __ED_BUDGET__, __ED_SERVER__, 8 * 1024 * 1024

class _EdFatal(BaseException):
    pass

class SolutionError(Exception):
    pass

_ed_state = {"fatal": None, "next_id": 0, "buf": b""}
_ed_deadline = time.monotonic() + _ED_BUDGET
_ed_child = subprocess.Popen(
    [sys.executable, "-I", "-c", _ED_SERVER, _ED_SOLUTION],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
)
_ed_err_chunks = []

def _ed_drain_stderr():
    kept = 0
    while chunk := _ed_child.stderr.read(4096):
        if kept < 8192:
            _ed_err_chunks.append(chunk[: 8192 - kept]); kept += len(chunk)

_ed_err_thread = threading.Thread(target=_ed_drain_stderr, daemon=True)
_ed_err_thread.start()

def _ed_fail(msg):
    if _ed_state["fatal"] is None:
        _ed_state["fatal"] = msg
    raise _EdFatal(msg)

def _ed_readline():
    fd = _ed_child.stdout.fileno()
    while b"\n" not in _ed_state["buf"]:
        rem = _ed_deadline - time.monotonic()
        if rem <= 0 or not select.select([fd], [], [], rem)[0]:
            _ed_fail("solution timed out before unit tests completed")
        if not (chunk := os.read(fd, 65536)):
            _ed_fail("solution process exited before unit tests completed")
        _ed_state["buf"] += chunk
        if len(_ed_state["buf"]) > _ED_MAX_LINE:
            _ed_fail("solution process violated the result protocol (oversized message)")
    line, _ed_state["buf"] = _ed_state["buf"].split(b"\n", 1)
    try:
        msg = json.loads(line.decode("utf-8"))
    except ValueError:
        _ed_fail("solution process violated the result protocol (invalid message)")
    if type(msg) is not dict:
        _ed_fail("solution process violated the result protocol (invalid message)")
    return msg

def _ed_raise_remote(spec):
    if type(spec) is not list or len(spec) != 2 or type(spec[0]) is not str or type(spec[1]) is not str:
        _ed_fail("solution process violated the result protocol (invalid exception)")
    name, text = spec
    cls = getattr(builtins, name, None)
    if isinstance(cls, type) and issubclass(cls, Exception):
        try:
            exc = cls(text)
        except Exception:
            exc = SolutionError(name + ": " + text)
    else:
        exc = SolutionError(name + ": " + text)
    raise exc

def _ed_make_proxy(name):
    def _proxy(*args, **kwargs):
        if _ed_state["fatal"] is not None:
            raise _EdFatal(_ed_state["fatal"])
        _ed_state["next_id"] += 1
        rid = _ed_state["next_id"]
        try:
            req = {"id": rid, "name": name, "args": [_ed_enc(a) for a in args], "kwargs": {str(k): _ed_enc(v) for k, v in kwargs.items()}}
        except TypeError as exc:
            raise TypeError("cannot pass argument to solution function " + repr(name) + ": " + str(exc)) from None
        try:
            _ed_child.stdin.write((json.dumps(req) + "\n").encode("utf-8")); _ed_child.stdin.flush()
        except OSError:
            _ed_fail("solution process exited before unit tests completed")
        msg = _ed_readline()
        if msg.get("id") != rid:
            _ed_fail("solution process violated the result protocol (unexpected response)")
        if "ok" in msg:
            try:
                return _ed_dec(msg["ok"])
            except (ValueError, TypeError, OverflowError):
                _ed_fail("solution process violated the result protocol (invalid value)")
        if "exc" in msg:
            _ed_raise_remote(msg["exc"])
        if "unsupported" in msg:
            _ed_fail("solution function " + repr(name) + " returned a value tests cannot receive: " + str(msg["unsupported"]))
        _ed_fail("solution process violated the result protocol (unexpected response)")
    _proxy.__name__ = _proxy.__qualname__ = name
    return _proxy

_ed_passed, _ed_error = False, ""
try:
    _ed_names = _ed_readline().get("names")
    if type(_ed_names) is not dict:
        _ed_fail("solution process violated the result protocol (missing names)")
    _ed_reserved = frozenset(dir(builtins)) | {"SolutionError"}
    _ed_test_ns = {"__name__": "__easydel_tests__", "__builtins__": builtins}
    for _ed_k, _ed_spec in _ed_names.items():
        if type(_ed_k) is not str or not _ed_k.isidentifier() or type(_ed_spec) is not list:
            continue
        if _ed_k in _ed_reserved or _ed_k.startswith(("_ed_", "__")):
            continue
        if _ed_spec == ["call"]:
            _ed_test_ns[_ed_k] = _ed_make_proxy(_ed_k)
        elif len(_ed_spec) == 2 and _ed_spec[0] == "val":
            try:
                _ed_test_ns[_ed_k] = _ed_dec(_ed_spec[1])
            except (ValueError, TypeError, OverflowError):
                _ed_fail("solution process violated the result protocol (invalid value)")
    _ed_test_ns["SolutionError"] = SolutionError
    _ed_test_ns["__builtins__"] = builtins
    _ed_real_stdout, sys.stdout = sys.stdout, sys.stderr
    try:
        exec(compile(_ED_TESTS, "<tests>", "exec"), _ed_test_ns)
    finally:
        sys.stdout = _ed_real_stdout
    _ed_passed, _ed_error = (_ed_state["fatal"] is None), (_ed_state["fatal"] or "")
except _EdFatal as _ed_exc:
    _ed_error = _ed_state["fatal"] or str(_ed_exc)
except BaseException:
    _ed_error = _ed_state["fatal"] or traceback.format_exc(limit=6)
finally:
    try:
        _ed_child.kill()
        _ed_child.wait(timeout=2.0)
    except Exception:
        pass
    _ed_err_thread.join(timeout=1.0)

if _ed_state["fatal"] is not None:
    _ed_passed, _ed_error = False, _ed_state["fatal"]
_ed_rec = {
    "passed": bool(_ed_passed),
    "error": _ed_error[-4000:],
    "solution_stderr": b"".join(_ed_err_chunks).decode("utf-8", "replace")[-2000:],
}
sys.stdout.write(_ED_NONCE + " " + json.dumps(_ed_rec) + "\n")
sys.stdout.flush()
"""
)


def _build_unit_test_runner(nonce: str, solution_path: str, test_code: str, budget: float) -> str:
    return (
        _TEST_RUNNER_TEMPLATE.replace("__ED_NONCE__", repr(nonce))
        .replace("__ED_SOLUTION__", repr(solution_path))
        .replace("__ED_TESTS__", repr(test_code))
        .replace("__ED_BUDGET__", repr(float(budget)))
        .replace("__ED_SERVER__", repr(_SOLUTION_SERVER_SRC))
    )


_parse_runner_record = parse_nonce_json_line

_FENCED_CODE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]+)?\s*\n(.*?)```", re.DOTALL)
_TAGGED_CODE_RE = re.compile(r"<code>\s*(.*?)\s*</code>", re.DOTALL)

_LANGUAGE_SPECS: dict[str, tuple[str, list[str] | None, list[str]]] = {
    "python": ("solution.py", None, ["python3", "-I", "solution.py"]),
    "bash": ("solution.sh", None, ["/bin/sh", "solution.sh"]),
    "javascript": ("solution.js", None, ["node", "solution.js"]),
    "cpp": ("solution.cpp", ["g++", "-O2", "-std=c++20", "solution.cpp", "-o", "solution.bin"], ["./solution.bin"]),
    "rust": ("solution.rs", ["rustc", "-O", "solution.rs", "-o", "solution.bin"], ["./solution.bin"]),
    "go": ("solution.go", ["go", "build", "-o", "solution.bin", "solution.go"], ["./solution.bin"]),
}


def extract_code_block(text: str) -> str | None:
    """Extract the last fenced or ``<code>`` block from ``text``."""
    for pat in (_FENCED_CODE_RE, _TAGGED_CODE_RE):
        if matches := pat.findall(text):
            return matches[-1].strip()
    return None


@register_environment(["code_judge", "code"])
class CodeJudgeEnvironment(SandboxEnvironment):
    """Competitive-coding and unit-test RL environment across Python, Bash, JS, C++, Rust, and Go."""

    def __init__(
        self,
        prompt: str = "",
        *,
        stdin_tests: collections.abc.Sequence[collections.abc.Mapping[str, str]] | None = None,
        test_code: str | None = None,
        language: str = "python",
        reward_mode: tp.Literal["binary", "pass_rate"] = "binary",
        compile_timeout: float = 20.0,
        test_timeout: float = 5.0,
        max_steps: int = 1,
        runtime: KiriRuntime | SandboxPool | None = None,
        backend: str = "kiri",
        endpoint: str | None = None,
        container_config: ContainerConfig | None = None,
        affinity_key: str | int | None = None,
    ):
        lang = language.lower()
        if lang not in _LANGUAGE_SPECS:
            raise ValueError(f"Unsupported language {language!r}; choose from {sorted(_LANGUAGE_SPECS)}.")
        if reward_mode not in {"binary", "pass_rate"}:
            raise ValueError(f"reward_mode must be 'binary' or 'pass_rate'; got {reward_mode!r}.")
        if test_code and lang != "python":
            raise ValueError(f"`test_code` is only supported for language='python'; got {language!r}.")
        super().__init__(
            runtime=runtime,
            backend=backend,
            endpoint=endpoint,
            container_config=container_config,
            max_steps=max_steps,
            affinity_key=affinity_key,
        )
        self._prompt = prompt
        self._stdin_tests = [dict(case) for case in (stdin_tests or ())]
        self._test_code = test_code
        self._language = lang
        self._reward_mode = reward_mode
        self._compile_timeout = float(compile_timeout)
        self._test_timeout = float(test_timeout)
        self._reset_seed: int | None = None
        self._session_evaluated = False

    _infra_failure_step = staticmethod(unscorable_step)

    def reset(self, seed: int | None = None) -> ResetResult:
        self._reset_seed = seed
        self._session_evaluated = False
        try:
            session = self._open_session(seed=seed)
        except SandboxInfraError as exc:
            return ResetResult(self._prompt, info={"env_error": True, "env_error_message": str(exc)})
        return ResetResult(
            self._prompt,
            info={
                "language": self._language,
                "unjailed": not session.jailed,
                "isolated_test_runner": bool(self._test_code and self._language == "python"),
            },
        )

    def _clean_workspace_for_case(self, session: tp.Any, *, src_name: str, code: str, keep_compiled: bool) -> str | None:
        if callable(killer := getattr(session, "kill_sandbox_processes", None)):
            try:
                killer()
            except Exception as exc:
                return f"failed to clean up solution processes between test cases: {exc}"
        keep_expr = "! -name 'solution.bin' ! -name \"$1\" " if keep_compiled else ""
        clean_cmd = (
            "chmod u+rwx . 2>/dev/null; "
            "find . -mindepth 1 ! -type l -exec chmod u+rwx -- {} + 2>/dev/null; "
            f"find . -mindepth 1 -maxdepth 1 {keep_expr}-exec rm -rf -- {{}} +"
        )
        argv = ["/bin/sh", "-c", clean_cmd, "sh", src_name] if keep_compiled else ["/bin/sh", "-c", clean_cmd]
        clean_res = session.exec(argv, timeout=10.0)
        if clean_res.infra_error:
            return clean_res.infra_error
        if not keep_compiled:
            session.write_files({src_name: code})
        return None

    def _evaluate_code(self, code: str) -> tuple[int, int, str, str | None]:
        src_name, compile_cmd, run_cmd = _LANGUAGE_SPECS[self._language]
        session = self.session
        if self._session_evaluated:
            step_count = self._step_count
            session = self._open_session(seed=self._reset_seed)
            self._step_count = step_count
        self._session_evaluated = True
        py_bin = sys.executable if isinstance(session, LocalSandboxSession) else "python3"

        if self._test_code and self._language == "python":
            nonce = f"__ED_RESULT_{secrets.token_hex(16)}__"
            session.write_files({src_name: code})
            runner_src = _build_unit_test_runner(nonce, src_name, self._test_code, self._test_timeout)
            res = session.exec([py_bin, "-I", "-"], stdin=runner_src, timeout=self._test_timeout + 5.0)
            if res.infra_error:
                return 0, 1, "", res.infra_error
            if (record := _parse_runner_record(res.stdout, nonce)) is None:
                detail = res.combined_output(max_chars=4096).replace(nonce, "").strip()
                prefix = "Unit tests timed out." if res.timed_out else "Unit-test runner produced no result."
                return 0, 1, f"{prefix}\n{detail}".strip(), None
            if record.get("passed") is True:
                return 1, 1, "All unit tests passed.", None
            feedback = str(record.get("error", "")).strip()
            if child_err := str(record.get("solution_stderr", "")).strip():
                feedback = f"{feedback}\n--- solution stderr ---\n{child_err}".strip()
            return 0, 1, feedback or "Unit tests failed.", None

        session.write_files({src_name: code})
        if compile_cmd is not None:
            comp: ExecResult = session.exec(compile_cmd, timeout=self._compile_timeout)
            if comp.infra_error:
                return 0, max(1, len(self._stdin_tests)), "", comp.infra_error
            if not comp.ok:
                return 0, max(1, len(self._stdin_tests)), f"Compilation failed:\n{comp.combined_output(4096)}", None

        exec_argv = [py_bin, "-I", src_name] if self._language == "python" else list(run_cmd)
        if not self._stdin_tests:
            run_res = session.exec(exec_argv, timeout=self._test_timeout)
            if run_res.infra_error:
                return 0, 1, "", run_res.infra_error
            return (
                (1, 1, run_res.stdout.strip() or "Execution succeeded.", None)
                if run_res.ok
                else (0, 1, run_res.combined_output(4096), None)
            )

        passed, first_failure = 0, ""
        for idx, case in enumerate(self._stdin_tests):
            if (
                idx > 0
                and (
                    clean_err := self._clean_workspace_for_case(
                        session, src_name=src_name, code=code, keep_compiled=compile_cmd is not None
                    )
                )
                is not None
            ):
                return passed, len(self._stdin_tests), "", clean_err
            expected = str(case.get("output", "")).strip()
            run_res = session.exec(exec_argv, stdin=str(case.get("input", "")), timeout=self._test_timeout)
            if run_res.infra_error:
                return passed, len(self._stdin_tests), "", run_res.infra_error
            actual = run_res.stdout.strip()
            if run_res.ok and self._outputs_match(actual, expected):
                passed += 1
            elif not first_failure:
                detail = run_res.combined_output(2048) if not run_res.ok else f"got {actual!r}, expected {expected!r}"
                first_failure = f"Test {idx + 1}/{len(self._stdin_tests)} failed: {detail}"
        return (
            passed,
            len(self._stdin_tests),
            ("All test cases passed." if passed == len(self._stdin_tests) else first_failure),
            None,
        )

    @staticmethod
    def _outputs_match(actual: str, expected: str) -> bool:
        return [ln.rstrip() for ln in actual.strip().splitlines()] == [
            ln.rstrip() for ln in expected.strip().splitlines()
        ]

    def step(self, action: str) -> StepResult:
        self._step_count += 1
        code = extract_code_block(action)
        if not code:
            at_limit = self._step_count >= self._max_steps
            return StepResult(
                observation="No fenced code block found. Wrap your solution in ```...```.",
                reward=0.0,
                terminated=at_limit,
                truncated=at_limit,
                info={"passed": 0, "total": max(1, len(self._stdin_tests)), "env_error": False},
            )
        try:
            passed, total, feedback, infra_err = self._evaluate_code(code)
        except SandboxInfraError as exc:
            return self._infra_failure_step(exc)
        if infra_err is not None:
            return self._infra_failure_step(infra_err)

        all_passed = passed == total and total > 0
        at_limit = self._step_count >= self._max_steps
        reward = (
            (1.0 if all_passed else 0.0)
            if self._reward_mode == "binary"
            else ((float(passed) / float(total)) if ((all_passed or at_limit) and total > 0) else 0.0)
        )
        return StepResult(
            observation=feedback,
            reward=reward,
            terminated=all_passed or (at_limit and self._max_steps == 1),
            truncated=at_limit and not all_passed and self._max_steps > 1,
            info={
                "passed": passed,
                "total": total,
                "all_passed": all_passed,
                "env_error": False,
                "isolated_test_runner": bool(self._test_code and self._language == "python"),
            },
        )


__all__ = ("CodeJudgeEnvironment", "extract_code_block")
