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
"""Hardened out-of-process sandbox for running untrusted model-generated code."""

from __future__ import annotations

import dataclasses
import hashlib
import hmac
import math
import os
import secrets
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import typing as tp
import warnings

try:
    import resource
except ImportError:  # pragma: no cover - non-POSIX
    resource = None  # type: ignore[assignment]

_CAPTURE_CHUNK_SIZE = 8192
_RUNTIME_PATH = "/usr/local/bin:/usr/bin:/bin"
_POSIX = os.name == "posix"
_CPU_BUDGET_RETURNCODE: int | None = -signal.SIGXCPU if _POSIX else None
_CPU_BUDGET_RETURNCODES: frozenset[int] = frozenset({-signal.SIGXCPU, 128 + signal.SIGXCPU}) if _POSIX else frozenset()
_VALID_JAIL_MODES = frozenset({"auto", "required", "off", "bwrap", "nsjail"})
_ENV_ALLOWLIST = ("LANG", "LC_ALL", "TZ")
_JAIL_PROBE_LOCK = threading.Lock()
_JAIL_PROBE_CACHE: dict[tuple[str, tuple[str, ...]], tuple[bool, str]] = {}

_SENTINEL_HARNESS_SOURCE = """\
def _easydel_run_verified():
    import _thread as _cthread, collections as _collections, functools as _functools
    import gc as _gc, hmac as _hmac_mod, operator as _operator, os as _os
    import re as _re, secrets as _secrets, sys as _sys
    try:
        import _hashlib as _chashlib
        _c_hmac_digest = _chashlib.hmac_digest
    except Exception:
        _c_hmac_digest = None
    if _c_hmac_digest is None:
        import hashlib as _hashlib
        _py_hmac_digest, _sha256_mod = _hmac_mod.digest, _hashlib.sha256
        _hmac_sha256 = lambda _k, _m: _py_hmac_digest(_k, _m, _sha256_mod)
    else:
        _hmac_sha256 = lambda _k, _m: _c_hmac_digest(_k, _m, "sha256")
    _compare_digest = _hmac_mod.compare_digest
    _raw_cmd_r, _raw_ack_w = int(_sys.argv[1]), int(_sys.argv[2])
    del _sys.argv[1:]
    _os_read, _os_write, _os_close, _os_dup2 = _os.read, _os.write, _os.close, _os.dup2
    _os_set_inheritable, _os_exit = _os.set_inheritable, _os._exit
    _exec, _compile, _getattr, _isinstance, _len = exec, compile, getattr, isinstance, len
    _bytes, _bytearray = bytes, bytearray
    _ba_extend, _ba_decode, _ba_clear = bytearray.extend, bytearray.decode, bytearray.clear
    _bytes_decode, _int_from_bytes, _int_to_bytes, _str = bytes.decode, int.from_bytes, int.to_bytes, str
    _BaseException, _PermissionError, _OSError = BaseException, PermissionError, OSError
    _deque, _map, _partial, _op_call = _collections.deque, map, _functools.partial, _operator.call
    _start_joinable_thread = _getattr(_cthread, "start_joinable_thread", None)
    _start_new_thread, _allocate_lock = _cthread.start_new_thread, _cthread.allocate_lock
    _stdout, _stderr, _harness_file = _sys.stdout, _sys.stderr, __file__
    _proc_secret_search = _re.compile(r"(?:^|/)proc(?:/|$)").search

    def _relocate_fd(_src_fd, _avoid):
        _upper = 1023
        try:
            import resource as _resource
            _soft, _ = _resource.getrlimit(_resource.RLIMIT_NOFILE)
            if _soft > 0:
                _upper = min(_upper, int(_soft) - 1)
        except Exception:
            pass
        _lo = max(_src_fd, *_avoid, 63) + 1
        if _lo < _upper:
            for _ in range(32):
                _cand = _lo + _secrets.randbelow(_upper - _lo + 1)
                if _cand in _avoid:
                    continue
                try:
                    _os.fstat(_cand)
                except OSError:
                    try:
                        _os_dup2(_src_fd, _cand, inheritable=False)
                        _os_close(_src_fd)
                        return _cand
                    except OSError:
                        pass
        _os_set_inheritable(_src_fd, False)
        return _src_fd

    _cmd_r = _relocate_fd(_raw_cmd_r, {_raw_cmd_r, _raw_ack_w})
    _ack_w = _relocate_fd(_raw_ack_w, {_cmd_r, _raw_ack_w})
    del _raw_cmd_r, _raw_ack_w

    def _read_exact(_n):
        _buf, _rem = _bytearray(), _n
        while _rem > 0:
            try:
                _chunk = _os_read(_cmd_r, _rem)
            except _OSError:
                return None
            if not _chunk:
                return None
            _ba_extend(_buf, _chunk)
            _rem -= _len(_chunk)
        return _buf

    def _write_all(_data):
        while _data:
            try:
                _written = _os_write(_ack_w, _data)
            except _OSError:
                return False
            if _written <= 0:
                return False
            _data = _data[_written:]
        return True

    def _xor_ctr(_key, _nonce, _data):
        _n, _out, _off, _blk = _len(_data), _bytearray(), 0, 0
        while _off < _n:
            _end = _off + 32 if _off + 32 <= _n else _n
            _sz = _end - _off
            _ks = _hmac_sha256(_key, b"k2:" + _nonce + _int_to_bytes(_blk, 4, "big"))
            _ba_extend(_out, _int_to_bytes(_int_from_bytes(_data[_off:_end], "big") ^ _int_from_bytes(_ks[:_sz], "big"), _sz, "big"))
            _off, _blk = _end, _blk + 1
        return _out

    def _wipe_and_close(_key_buf):
        _i, _klen = 0, _len(_key_buf)
        while _i < _klen:
            _key_buf[_i] = 0
            _i += 1
        _ba_clear(_key_buf)
        for _fd in (_cmd_r, _ack_w):
            try:
                _os_close(_fd)
            except _OSError:
                pass

    def _flush_and_fail(_key_buf):
        _wipe_and_close(_key_buf)
        for _s in (_stdout, _stderr):
            try:
                _s.flush()
            except _BaseException:
                pass
        _os_exit(1)

    _blocked_events = frozenset({
        "sys._current_frames", "sys.addaudithook", "sys.monitoring.register_callback",
        "gc.get_objects", "gc.get_referrers", "gc.get_referents",
        "ctypes.string_at", "ctypes.wstring_at", "ctypes.cdata", "ctypes.cdata/buffer",
        "ctypes.create_string_buffer", "ctypes.call_function", "ctypes.dlsym", "ctypes.dlopen",
    })
    _path_events = frozenset({"open", "os.listdir", "os.scandir", "os.chdir", "os.symlink", "os.link"})

    def _check_path_arg(_target):
        _text = _bytes_decode(_target, "utf-8", "replace") if _isinstance(_target, _bytes) else (_target if _isinstance(_target, _str) else None)
        if _text and _proc_secret_search(_text):
            raise _PermissionError("Access to /proc is denied inside sandboxed verification.")

    def _audit_hook(_event, _args):
        if _event == "sys._getframe":
            _f = _args[0] if _args else None
            while _f is not None:
                if _getattr(_getattr(_f, "f_code", None), "co_filename", None) == _harness_file:
                    raise _PermissionError("Access to sandbox harness frame is denied.")
                _f = _getattr(_f, "f_back", None)
        elif _event in _blocked_events:
            raise _PermissionError(f"Audit event {_event!r} is denied inside sandboxed verification.")
        elif _event in _path_events and _args:
            _check_path_arg(_args[0])
            if _len(_args) > 1 and _event in ("os.symlink", "os.link"):
                _check_path_arg(_args[1])

    _ns = {"__name__": "__main__"}
    _hmac_key = _read_exact(32)
    if _hmac_key is None:
        _wipe_and_close(_bytearray())
        _os_exit(1)
    _nonce1 = _read_exact(16)
    _code_len_raw = _read_exact(4) if _nonce1 is not None else None
    _code_bytes = _read_exact(_int_from_bytes(_code_len_raw, "big")) if _code_len_raw is not None else None
    if _code_bytes is None:
        _wipe_and_close(_hmac_key)
        _os_exit(1)
    _code_tag = _hmac_sha256(_hmac_key, b"c1:" + _code_bytes)
    _code_src = _ba_decode(_code_bytes, "utf-8")
    del _code_len_raw, _code_bytes

    def _mk_phase(_src, _fname):
        _box, _done, _go = [_src], _bytearray(1), _allocate_lock()
        _go.acquire()
        _run = _partial(_deque, _map(_exec, _map(_compile, _box, (_fname,), ("exec",)), (_ns,)), 0)
        _tgt = _partial(_deque, _map(_op_call, (_go.acquire, _run, _partial(_done.__setitem__, 0, 1))), 0)
        return _box, _done, _go, _tgt

    _p1_src_box, _p1_done, _p1_go, _p1_target = _mk_phase(_code_src, "<solution>")
    _p2_src_box, _p2_done, _p2_go, _p2_target = _mk_phase("", "<tests>")
    if _start_joinable_thread is not None:
        _join1, _join2 = _start_joinable_thread(_p1_target).join, _start_joinable_thread(_p2_target).join
    else:
        _p1_fin, _p2_fin = _allocate_lock(), _allocate_lock()
        _p1_fin.acquire(); _p2_fin.acquire()
        def _legacy_worker(_target, _fin):
            try: _target()
            finally: _fin.release()
        _start_new_thread(_legacy_worker, (_p1_target, _p1_fin))
        _start_new_thread(_legacy_worker, (_p2_target, _p2_fin))
        _join1, _join2 = _p1_fin.acquire, _p2_fin.acquire

    _gc.callbacks = []
    _gc.collect()
    _sys.addaudithook(_audit_hook)

    del _code_src
    _p1_go.release()
    _join1()
    if not _p1_done[0]:
        _flush_and_fail(_hmac_key)
    if not _write_all(_hmac_sha256(_hmac_key, b"p1:" + _nonce1 + _code_tag)):
        _wipe_and_close(_hmac_key); _os_exit(1)

    _nonce2 = _read_exact(16)
    _ct_len_raw = _read_exact(4) if _nonce2 is not None else None
    _ct = _read_exact(_int_from_bytes(_ct_len_raw, "big")) if _ct_len_raw is not None else None
    _tag2 = _read_exact(32) if _ct is not None else None
    if _tag2 is None or not _compare_digest(_tag2, _hmac_sha256(_hmac_key, b"t2:" + _nonce2 + _ct)):
        _wipe_and_close(_hmac_key); _os_exit(1)
    _p2_src_box[0] = _ba_decode(_xor_ctr(_hmac_key, _nonce2, _ct), "utf-8")
    _p2_go.release()
    _join2()
    if not _p2_done[0]:
        _flush_and_fail(_hmac_key)
    if not _write_all(_hmac_sha256(_hmac_key, b"p2:" + _nonce2 + _tag2)):
        _wipe_and_close(_hmac_key); _os_exit(1)

    _challenge = _read_exact(32)
    if _challenge is None or not _write_all(_hmac_sha256(_hmac_key, b"p3:" + _challenge)):
        _wipe_and_close(_hmac_key); _os_exit(1)
    _wipe_and_close(_hmac_key)

_easydel_run_verified()
"""


def validate_use_jail(use_jail: str) -> str:
    """Validate the ``use_jail`` policy string."""
    if not isinstance(use_jail, str) or use_jail not in _VALID_JAIL_MODES:
        raise ValueError(f"Invalid use_jail={use_jail!r}; expected one of: {', '.join(sorted(_VALID_JAIL_MODES))}.")
    return use_jail


def _build_jail_command(
    kind: str | None,
    jail_prefix: list[str] | None,
    argv: list[str],
    *,
    tmp: str,
    env: dict[str, str],
    ro_binds: tp.Sequence[str] = (),
    pass_fds: tp.Sequence[int] = (),
) -> list[str]:
    if not jail_prefix or kind is None:
        return list(argv)
    resolved_exe = os.path.realpath(argv[0])
    cmd = [*jail_prefix]
    if kind == "bwrap":
        for path in ro_binds:
            cmd += ["--ro-bind", path, path]
        return [*cmd, "--bind", tmp, tmp, "--chdir", tmp, "--", resolved_exe, *argv[1:]]
    if kind == "nsjail":
        for path in ro_binds:
            cmd += ["-R", path]
        cmd += ["-B", f"{tmp}:{tmp}", "--cwd", tmp]
        for fd in pass_fds:
            cmd += ["--pass_fd", str(int(fd))]
        for k, v in sorted(env.items()):
            cmd += ["-E", f"{k}={v}"]
        return [*cmd, "--", resolved_exe, *argv[1:]]
    return list(argv)


def _probe_jail(kind: str, prefix: list[str]) -> tuple[bool, str]:
    cache_key = (kind, tuple(prefix))
    with _JAIL_PROBE_LOCK:
        if (cached := _JAIL_PROBE_CACHE.get(cache_key)) is not None:
            return cached
    tmp = tempfile.mkdtemp(prefix="edsandbox-probe-")
    try:
        probe_env = {"PATH": _RUNTIME_PATH, "HOME": tmp, "TMPDIR": tmp}
        proc = subprocess.run(
            _build_jail_command(kind, prefix, [sys.executable, "-I", "-c", "pass"], tmp=tmp, env=probe_env),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            cwd=tmp,
            env=probe_env,
            text=True,
            errors="replace",
            timeout=5.0,
            check=False,
        )
        if proc.returncode == 0:
            result = (True, "")
        else:
            detail = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
            result = (False, detail.splitlines()[0][:200] if detail else f"exit code {proc.returncode}")
    except (OSError, subprocess.TimeoutExpired) as exc:
        result = (False, f"{type(exc).__name__}: {exc}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    with _JAIL_PROBE_LOCK:
        _JAIL_PROBE_CACHE[cache_key] = result
    return result


@dataclasses.dataclass(frozen=True)
class SandboxResult:
    """Outcome of one sandboxed execution."""

    ok: bool
    stdout: str
    stderr: str
    returncode: int | None
    timed_out: bool


class Sandbox:
    """Run untrusted Python / shell in a resource-limited child process."""

    def __init__(
        self,
        *,
        timeout: float = 10.0,
        cpu_seconds: int | None = None,
        memory_mb: int = 2048,
        file_size_mb: int = 64,
        max_procs: int | None = None,
        max_output: int = 8192,
        network: bool = False,
        use_jail: str = "auto",
    ):
        use_jail = validate_use_jail(use_jail)
        if max_procs is not None:
            max_procs = int(max_procs)
            if max_procs < 0:
                raise ValueError(f"max_procs must be >= 0, got {max_procs}.")
        self._timeout = float(timeout)
        self._cpu_seconds = int(cpu_seconds) if cpu_seconds is not None else math.ceil(self._timeout) + 1
        self._memory_mb = max(0, int(memory_mb))
        self._file_size_mb = max(0, int(file_size_mb))
        self._max_procs = max_procs
        self._max_output = max(0, int(max_output))
        self._network = bool(network)
        self._use_jail = use_jail
        self._jail_kind: str | None = None
        self._jail_owns_limits = False
        self._jail = self._resolve_jail(use_jail)

    def _runtime_ro_dirs(self) -> list[str]:
        runtime_dirs = ["/usr", "/bin", "/sbin", "/lib", "/lib64"]
        base_prefix = os.path.realpath(sys.base_prefix)
        if not any(base_prefix == p or base_prefix.startswith(p + "/") for p in runtime_dirs):
            if base_prefix == "/":
                raise RuntimeError("Cannot safely expose a Python runtime rooted at /.")
            runtime_dirs.append(base_prefix)
        mounts = [p for p in runtime_dirs if os.path.exists(p)]
        if self._network:
            mounts.extend(p for p in ("/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf") if os.path.exists(p))
        return mounts

    def _build_bwrap_prefix(self, bwrap: str) -> list[str]:
        argv = [
            bwrap,
            "--unshare-user",
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            "--cap-drop",
            "ALL",
            "--die-with-parent",
        ]
        for p in self._runtime_ro_dirs():
            argv += ["--ro-bind", p, p]
        argv += ["--dev", "/dev", "--proc", "/proc"]
        argv += (
            ["--size", str(self._file_size_mb * 1024 * 1024), "--tmpfs", "/tmp"]
            if self._file_size_mb > 0
            else ["--tmpfs", "/tmp"]
        )
        if not self._network:
            argv.append("--unshare-net")
        return argv

    def _build_nsjail_prefix(self, nsjail: str) -> list[str]:
        argv = [nsjail, "-Mo", "--really_quiet", *(["--disable_clone_newnet"] if self._network else [])]
        for p in [*self._runtime_ro_dirs(), *(d for d in ("/dev/null", "/dev/urandom") if os.path.exists(d))]:
            argv += ["-R", p]
        argv += (
            ["--mount", f"none:/tmp:tmpfs:size={self._file_size_mb * 1024 * 1024}"]
            if self._file_size_mb > 0
            else ["-T", "/tmp"]
        )
        nproc = "64" if self._max_procs is None else (str(self._max_procs) if self._max_procs > 0 else "inf")
        argv += [
            "--rlimit_cpu",
            str(self._cpu_seconds),
            "--rlimit_as",
            str(self._memory_mb) if self._memory_mb > 0 else "inf",
            "--rlimit_fsize",
            str(self._file_size_mb) if self._file_size_mb > 0 else "inf",
            "--rlimit_nproc",
            nproc,
        ]
        return argv

    def _resolve_jail(self, use_jail: str) -> list[str] | None:
        use_jail = validate_use_jail(use_jail)
        if use_jail == "off":
            return None
        if not _POSIX:
            if use_jail == "auto":
                warnings.warn(
                    "Sandbox jail unavailable on non-POSIX platform; falling back to unjailed subprocess execution. "
                    "Pass use_jail='off' to silence this warning.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                return None
            raise RuntimeError(f"Sandbox jail {use_jail!r} required but unavailable on this platform.")

        candidates = ("bwrap", "nsjail") if use_jail in ("auto", "required") else (use_jail,)
        reasons: list[str] = []
        for kind in candidates:
            if not (binary := shutil.which(kind)):
                reasons.append(f"{kind} not found on PATH")
                continue
            prefix = self._build_bwrap_prefix(binary) if kind == "bwrap" else self._build_nsjail_prefix(binary)
            usable, reason = _probe_jail(kind, prefix)
            if usable:
                self._jail_kind = kind
                self._jail_owns_limits = kind == "nsjail"
                return prefix
            reasons.append(f"{kind} probe failed: {reason}")
        detail = "; ".join(reasons) or "no jailer available"
        if use_jail == "auto":
            warnings.warn(
                f"Sandbox jail unavailable ({detail}); falling back to unjailed host subprocess execution. "
                "Pass use_jail='off' to silence this warning or use_jail='required' to fail closed.",
                RuntimeWarning,
                stacklevel=3,
            )
            return None
        raise RuntimeError(f"Sandbox jail {use_jail!r} required but unavailable ({detail}).")

    def _build_command(
        self,
        argv: list[str],
        *,
        tmp: str,
        env: dict[str, str],
        ro_binds: tp.Sequence[str] = (),
        pass_fds: tp.Sequence[int] = (),
    ) -> list[str]:
        return _build_jail_command(
            self._jail_kind, self._jail, argv, tmp=tmp, env=env, ro_binds=ro_binds, pass_fds=pass_fds
        )

    def _limits(self) -> tp.Callable[[], None] | None:
        if not _POSIX or resource is None:
            return None
        cpu = self._cpu_seconds
        mem_bytes = self._memory_mb * 1024 * 1024 if self._memory_mb > 0 else 0
        fsize_bytes = self._file_size_mb * 1024 * 1024 if self._file_size_mb > 0 else 0
        max_procs, res_mod = self._max_procs, resource

        def _apply() -> None:
            try:
                signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGXCPU})
                signal.signal(signal.SIGXCPU, signal.SIG_DFL)
            except (ValueError, OSError):
                pass
            res_mod.setrlimit(res_mod.RLIMIT_CPU, (cpu, cpu + 1))
            for attr, limit in (("RLIMIT_AS", mem_bytes), ("RLIMIT_FSIZE", fsize_bytes)):
                if limit and hasattr(res_mod, attr):
                    try:
                        res_mod.setrlimit(getattr(res_mod, attr), (limit, limit))
                    except (ValueError, OSError):
                        pass
            if max_procs is not None and max_procs > 0 and hasattr(res_mod, "RLIMIT_NPROC"):
                try:
                    _, hard = res_mod.getrlimit(res_mod.RLIMIT_NPROC)
                    cap = max_procs if hard == res_mod.RLIM_INFINITY else min(max_procs, hard)
                    res_mod.setrlimit(res_mod.RLIMIT_NPROC, (cap, cap))
                except (ValueError, OSError):
                    pass

        return _apply

    def _run(
        self,
        argv: list[str] | tp.Callable[[str, str | None], list[str]],
        *,
        stdin: str | None = None,
        extra_env: dict[str, str] | tp.Callable[[str, str | None], dict[str, str]] | None = None,
        ro_files: dict[str, str] | None = None,
        work_files: dict[str, str] | None = None,
        pass_fds: tuple[int, ...] = (),
        on_spawn: tp.Callable[[subprocess.Popen], None] | None = None,
        on_after_wait: tp.Callable[[str], None] | None = None,
    ) -> SandboxResult:
        tmp = tempfile.mkdtemp(prefix="edsandbox-")
        ro_dir: str | None = None
        env = {
            **{k: os.environ[k] for k in _ENV_ALLOWLIST if k in os.environ},
            "PATH": _RUNTIME_PATH,
            "HOME": tmp,
            "TMPDIR": tmp,
        }
        try:
            ro_binds: list[str] = []
            if ro_files:
                ro_dir = tempfile.mkdtemp(prefix="edsandbox-ro-")
                for name, content in ro_files.items():
                    with open(os.path.join(ro_dir, name), "w", encoding="utf-8") as h:
                        h.write(content)
                ro_binds.append(ro_dir)
            if work_files:
                for name, content in work_files.items():
                    with open(os.path.join(tmp, name), "w", encoding="utf-8") as h:
                        h.write(content)
            if extra_env is not None:
                env.update(extra_env(tmp, ro_dir) if callable(extra_env) else extra_env)

            full_argv = self._build_command(
                argv(tmp, ro_dir) if callable(argv) else list(argv),
                tmp=tmp,
                env=env,
                ro_binds=ro_binds,
                pass_fds=pass_fds,
            )
            popen_kwargs: dict[str, tp.Any] = {
                "stdin": subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "cwd": tmp,
                "env": env,
                "text": True,
                "errors": "replace",
                "preexec_fn": None if self._jail_owns_limits else self._limits(),
                "start_new_session": _POSIX,
                **({"pass_fds": pass_fds} if (_POSIX and pass_fds) else {}),
            }
            proc = subprocess.Popen(full_argv, **popen_kwargs)
            captured = False
            try:
                if on_spawn is not None:
                    on_spawn(proc)
                captured = True
                out, err, timed_out = self._capture(proc, stdin)
            except BaseException:
                if not captured:
                    self._cleanup_process(proc)
                raise
            timed_out |= proc.returncode in _CPU_BUDGET_RETURNCODES
            if on_after_wait is not None:
                on_after_wait(tmp)
            return SandboxResult(
                ok=proc.returncode == 0 and not timed_out,
                stdout=out,
                stderr=err,
                returncode=proc.returncode,
                timed_out=timed_out,
            )
        except Exception as exc:  # pragma: no cover
            return SandboxResult(
                ok=False, stdout="", stderr=f"{type(exc).__name__}: {exc}", returncode=None, timed_out=False
            )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            if ro_dir is not None:
                shutil.rmtree(ro_dir, ignore_errors=True)

    def _cleanup_process(self, proc: subprocess.Popen, started_workers: tp.Sequence[threading.Thread] = ()) -> None:
        self._kill_group(proc)
        if proc.poll() is None:
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait()
                except OSError:
                    pass
        for w in started_workers:
            if w.is_alive():
                w.join(timeout=0.1)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None and not stream.closed:
                try:
                    stream.close()
                except (OSError, ValueError, RuntimeError):
                    pass

    def _capture(self, proc: subprocess.Popen, stdin: str | None) -> tuple[str, str, bool]:
        buffers: list[list[str]] = [[], []]
        started: list[threading.Thread] = []
        timed_out = False

        def read_stream(stream: tp.TextIO, parts: list[str]) -> None:
            remaining = self._max_output
            try:
                with stream:
                    while chunk := stream.read(_CAPTURE_CHUNK_SIZE):
                        if remaining:
                            prefix = chunk[:remaining]
                            parts.append(prefix)
                            remaining -= len(prefix)
            except (OSError, ValueError):
                pass

        def write_stdin() -> None:
            try:
                with proc.stdin:
                    proc.stdin.write(stdin)
                    proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                pass

        try:
            workers = [
                threading.Thread(target=read_stream, args=(s, p), daemon=True)
                for s, p in zip((proc.stdout, proc.stderr), buffers, strict=True)
            ]
            if stdin is not None:
                workers.append(threading.Thread(target=write_stdin, daemon=True))
            deadline = time.monotonic() + self._timeout
            for w in workers:
                w.start()
                started.append(w)
            try:
                proc.wait(timeout=max(0.0, deadline - time.monotonic()))
                for w in started:
                    w.join(timeout=max(0.0, deadline - time.monotonic()))
                timed_out = any(w.is_alive() for w in started)
            except subprocess.TimeoutExpired:
                timed_out = True
        finally:
            self._cleanup_process(proc, started)
        return "".join(buffers[0]), "".join(buffers[1]), timed_out

    @staticmethod
    def _kill_group(proc: subprocess.Popen) -> None:
        if not _POSIX:
            if proc.poll() is None:
                proc.kill()
            return
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            if proc.poll() is None:
                proc.kill()

    def run_python(self, code: str, *, stdin: str | None = None) -> SandboxResult:
        """Run a Python snippet in the sandbox via a temp script file."""
        return self._run(
            lambda tmp, ro_dir: [sys.executable, "-I", os.path.join(ro_dir or tmp, "script.py")],
            stdin=stdin,
            ro_files={"script.py": code},
        )

    def run_python_with_sentinel(
        self, code: str, test_code: str, *, stdin: str | None = None
    ) -> tuple[SandboxResult, bool]:
        """Run untrusted ``code`` followed by ``test_code`` with 3-phase HMAC-authenticated verification."""
        if not _POSIX:  # pragma: no cover
            res = self.run_python(code + "\n\n" + test_code, stdin=stdin)
            return res, bool(res.ok)
        code_bytes, test_bytes = code.encode("utf-8"), test_code.encode("utf-8")
        cmd_r, cmd_w = os.pipe()
        try:
            ack_r, ack_w = os.pipe()
        except BaseException:
            for fd in (cmd_r, cmd_w):
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise
        open_fds: dict[str, int | None] = {"cmd_r": cmd_r, "cmd_w": cmd_w, "ack_r": ack_r, "ack_w": ack_w}
        fd_lock = threading.Lock()

        def _close_fd(key: str) -> None:
            with fd_lock:
                fd, open_fds[key] = open_fds[key], None
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass

        sentinel_matched = False
        protocol_thread: threading.Thread | None = None

        def _write_all(fd: int, data: bytes) -> None:
            view = memoryview(data)
            while view:
                written = os.write(fd, view)
                if written <= 0:
                    raise OSError("Short write on sandbox protocol pipe.")
                view = view[written:]

        def _read_exact(fd: int, n: int) -> bytes:
            chunks, rem = [], n
            while rem > 0:
                chunk = os.read(fd, rem)
                if not chunk:
                    raise EOFError("Sandbox protocol EOF.")
                chunks.append(chunk)
                rem -= len(chunk)
            return b"".join(chunks)

        def _xor_ctr(key: bytes, nonce: bytes, data: bytes) -> bytes:
            out, off, blk, total = bytearray(), 0, 0, len(data)
            while off < total:
                end = min(off + 32, total)
                sz = end - off
                ks = hmac.digest(key, b"k2:" + nonce + blk.to_bytes(4, "big"), hashlib.sha256)
                out.extend((int.from_bytes(data[off:end], "big") ^ int.from_bytes(ks[:sz], "big")).to_bytes(sz, "big"))
                off, blk = end, blk + 1
            return bytes(out)

        def _drive_protocol() -> None:
            nonlocal sentinel_matched
            try:
                hmac_key = secrets.token_bytes(32)
                _write_all(cmd_w, hmac_key)
                nonce1 = secrets.token_bytes(16)
                code_tag = hmac.digest(hmac_key, b"c1:" + code_bytes, hashlib.sha256)
                _write_all(cmd_w, nonce1 + struct.pack("!I", len(code_bytes)) + code_bytes)
                if not secrets.compare_digest(
                    _read_exact(ack_r, 32), hmac.digest(hmac_key, b"p1:" + nonce1 + code_tag, hashlib.sha256)
                ):
                    return
                nonce2 = secrets.token_bytes(16)
                ct = _xor_ctr(hmac_key, nonce2, test_bytes)
                tag2 = hmac.digest(hmac_key, b"t2:" + nonce2 + ct, hashlib.sha256)
                _write_all(cmd_w, nonce2 + struct.pack("!I", len(ct)) + ct + tag2)
                if not secrets.compare_digest(
                    _read_exact(ack_r, 32), hmac.digest(hmac_key, b"p2:" + nonce2 + tag2, hashlib.sha256)
                ):
                    return
                challenge = secrets.token_bytes(32)
                _write_all(cmd_w, challenge)
                _close_fd("cmd_w")
                reply = bytearray()
                while len(reply) < 33 and (chunk := os.read(ack_r, 33 - len(reply))):
                    reply.extend(chunk)
                sentinel_matched = len(reply) == 32 and secrets.compare_digest(
                    bytes(reply), hmac.digest(hmac_key, b"p3:" + challenge, hashlib.sha256)
                )
            except (OSError, EOFError, ValueError):
                sentinel_matched = False
            finally:
                _close_fd("cmd_w")
                _close_fd("ack_r")

        def _on_spawn(_proc: subprocess.Popen) -> None:
            nonlocal protocol_thread
            _close_fd("cmd_r")
            _close_fd("ack_w")
            protocol_thread = threading.Thread(target=_drive_protocol, daemon=True)
            protocol_thread.start()

        try:
            result = self._run(
                lambda tmp, ro_dir: [
                    sys.executable,
                    "-I",
                    os.path.join(ro_dir or tmp, "harness.py"),
                    str(cmd_r),
                    str(ack_w),
                ],
                stdin=stdin,
                ro_files={"harness.py": _SENTINEL_HARNESS_SOURCE},
                pass_fds=(cmd_r, ack_w),
                on_spawn=_on_spawn,
                on_after_wait=lambda _tmp: protocol_thread.join(timeout=2.0) if protocol_thread is not None else None,
            )
        finally:
            for k in ("cmd_r", "ack_w", "cmd_w"):
                _close_fd(k)
            if protocol_thread is not None and protocol_thread.is_alive():
                protocol_thread.join(timeout=0.5)
            _close_fd("ack_r")
        return result, bool(result.ok and sentinel_matched)

    def run_bash(self, command: str, *, shell: str = "/bin/bash") -> SandboxResult:
        """Run a shell command in the sandbox."""
        if len(command.encode("utf-8", errors="replace")) > 65536:
            return self._run(
                lambda tmp, ro_dir: [shell, os.path.join(ro_dir or tmp, "script.sh")], ro_files={"script.sh": command}
            )
        return self._run([shell, "-c", command])
