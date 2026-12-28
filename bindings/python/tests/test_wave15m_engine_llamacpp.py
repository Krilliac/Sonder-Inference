"""Wave-15M Rank #14 tests: Engine direct llama.cpp backend registration option."""
from __future__ import annotations

import ctypes

import pytest

import sonder_inference as si


class _FakeCdll:
    def __init__(self, *, register_rc: int = 0) -> None:
        self.register_rc = register_rc
        self.created = 0
        self.destroyed = 0
        self.register_calls = 0

    def sonder_engine_options_init(self, _opts_ptr: object) -> None:
        return None

    def sonder_engine_create(self, _opts_ptr: object, out_ptr: object) -> int:
        self.created += 1
        out_ptr._obj.value = 0x1234  # type: ignore[attr-defined]
        return 0

    def sonder_engine_destroy(self, _handle: object) -> None:
        self.destroyed += 1

    def sonder_engine_register_llamacpp_backend(self, _handle: object, _opts_ptr: object) -> int:
        self.register_calls += 1
        if self.register_calls > 1:
            return 1  # simulate duplicate registration
        return self.register_rc

    def sonder_last_error_message(self) -> bytes:
        return b"simulated native error"

    def sonder_status_name(self, code: int) -> bytes:
        return f"status_{code}".encode("ascii")


class _FakeLibrary:
    def __init__(self, *, has_llamacpp: bool = True, register_rc: int = 0) -> None:
        self.path = "<fake-lib>"
        self._has_llamacpp = has_llamacpp
        self.cdll = _FakeCdll(register_rc=register_rc)

    def has_symbol(self, name: str) -> bool:
        if name == "sonder_engine_register_llamacpp_backend":
            return self._has_llamacpp
        return True

    def init_llamacpp_options(self, opts: object) -> None:
        opts.struct_size = ctypes.sizeof(opts)  # type: ignore[attr-defined]

    def last_error(self) -> str:
        return "simulated native error"

    def status_string(self, code: int) -> str:
        return f"status_{code}"


def test_engine_register_llamacpp_rejects_unknown_option_before_create() -> None:
    lib = _FakeLibrary()
    with pytest.raises(si.InvalidArgumentError, match="unknown llamacpp_options"):
        si.Engine(library=lib, llamacpp_options={"bogus_option": 123})  # type: ignore[arg-type]
    assert lib.cdll.created == 0


def test_engine_register_llamacpp_rejects_bad_types() -> None:
    lib = _FakeLibrary()
    with pytest.raises(TypeError, match="register_llamacpp must be a bool"):
        si.Engine(library=lib, register_llamacpp="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="llamacpp_options must be a dict"):
        si.Engine(library=lib, llamacpp_options=["not-a-dict"])  # type: ignore[arg-type]
    assert lib.cdll.created == 0


def test_engine_register_llamacpp_success_and_shutdown() -> None:
    lib = _FakeLibrary(has_llamacpp=True, register_rc=0)
    eng = si.Engine(
        library=lib,  # type: ignore[arg-type]
        telemetry_level=si.TelemetryLevel.OFF,
        register_llamacpp=True,
        llamacpp_options={"context_length": 2048, "gpu_layers": 0},
    )
    assert lib.cdll.created == 1
    assert lib.cdll.register_calls == 1
    assert lib.cdll.destroyed == 0
    # Duplicate registration fails cleanly through SonderError.
    with pytest.raises(si.SonderError):
        eng.register_llamacpp_backend()
    eng.close()
    assert lib.cdll.destroyed == 1


def test_engine_register_llamacpp_absent_native_symbol_closes_engine() -> None:
    lib = _FakeLibrary(has_llamacpp=False)
    with pytest.raises(si.UnsupportedError, match="sonder_engine_register_llamacpp_backend"):
        si.Engine(library=lib, register_llamacpp=True)  # type: ignore[arg-type]
    assert lib.cdll.created == 1
    assert lib.cdll.destroyed == 1


def test_engine_register_llamacpp_config_error_closes_engine() -> None:
    lib = _FakeLibrary(has_llamacpp=True)
    with pytest.raises(si.InvalidArgumentError, match="context_length must be >= 0"):
        si.Engine(library=lib, llamacpp_options={"context_length": -1})  # type: ignore[arg-type]
    assert lib.cdll.created == 1
    assert lib.cdll.destroyed == 1


def test_engine_register_llamacpp_native_failure_closes_engine() -> None:
    lib = _FakeLibrary(has_llamacpp=True, register_rc=1)
    with pytest.raises(si.SonderError):
        si.Engine(library=lib, register_llamacpp=True)  # type: ignore[arg-type]
    assert lib.cdll.created == 1
    assert lib.cdll.register_calls == 1
    assert lib.cdll.destroyed == 1
