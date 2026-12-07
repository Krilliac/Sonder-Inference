"""C ABI v1.x bindings: extended stats, chunk callbacks, tools, embed, and dll_dir cleanup."""

from __future__ import annotations

import ctypes
import json
import struct
import sys
from pathlib import Path
from typing import Any

import pytest

import sonder_inference as si
from sonder_inference._lib import Library


def test_dll_dir_handle_closed_when_library_init_fails(monkeypatch, tmp_path):
    """If Library(...) raises after ctypes.CDLL succeeds (e.g. ABI mismatch),
    the Windows os.add_dll_directory handle must be closed and not leaked."""
    fake_lib = tmp_path / "sonder_inference.dll"
    fake_lib.write_bytes(b"placeholder")
    closed: list[bool] = []

    class FakeDllDir:
        def close(self) -> None:
            closed.append(True)

    class FakeAbiFn:
        restype: Any = None
        argtypes: Any = None

        def __call__(self) -> int:
            return 999

    class BadAbiCdll:
        sonder_abi_version = FakeAbiFn()

    monkeypatch.setattr(si._lib, "_library", None)
    before_handles = list(si._lib._dll_dir_handles)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(si._lib.os, "add_dll_directory", lambda _p: FakeDllDir(), raising=False)
    monkeypatch.setattr(si._lib.ctypes, "CDLL", lambda _p: BadAbiCdll())

    with pytest.raises(si.LibraryNotFoundError, match="ABI version 999"):
        si.load_library(fake_lib)

    assert closed == [True]
    assert si._lib._dll_dir_handles == before_handles


def test_generation_result_v1x_stats_and_stop_reason(engine, model):
    with engine.create_session(model, si.SamplingConfig.greedy(4)) as session:
        res = session.generate("hello v1x stats")
        assert res.completed
        assert res.completion_tokens == 4
        assert res.stop_reason == si.StopReason.MAX_TOKENS
        assert res.cached_tokens is None
        assert res.draft_tokens is None
        assert res.draft_accepted_tokens is None
        assert res.reasoning == ""
        assert res.tool_calls == ()

        early = session.generate("stop early", lambda _t: False)
        assert early.stop_reason == si.StopReason.CALLBACK


def test_generate_ex_with_v1x_controls_and_callbacks(engine, model):
    tokens: list[str] = []
    reasoning: list[str] = []
    deltas: list[si.ToolCallDelta] = []
    meta = si.RequestMetadata(
        parent_request_id="v1x-py:1",
        response_format_type="json_object",
        separate_reasoning=True,
        enable_thinking=True,
        reasoning_effort="low",
        reasoning_budget_tokens=128,
    )
    with engine.create_session(model, si.SamplingConfig.greedy(5)) as session:
        res = session.generate(
            "generate with controls",
            tokens.append,
            metadata=meta,
            on_reasoning=reasoning.append,
            on_tool_call_delta=deltas.append,
        )
        assert res.completed
        assert res.completion_tokens == 5
        assert "".join(tokens) == res.text
        assert res.stop_reason == si.StopReason.MAX_TOKENS
        assert deltas == []


def test_chat_ex_native_tool_calling_and_delta_reassembly(engine, model):
    tool = si.ToolDefinition(
        name="get_weather",
        description="Get weather for a city",
        parameters_json=json.dumps({
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        }),
    )
    meta = si.RequestMetadata(
        tools=[tool],
        tool_choice=si.ToolChoice(mode=si.ToolChoiceMode.FUNCTION, function_name="get_weather"),
    )
    deltas: list[si.ToolCallDelta] = []
    with engine.create_session(model, si.SamplingConfig.greedy(8)) as session:
        res = session.chat(
            [si.ChatMessage("user", "Check weather in Austin")],
            metadata=meta,
            on_tool_call_delta=deltas.append,
        )
        assert res.completed
        assert len(deltas) == 2
        assert deltas[0].name == "get_weather"
        assert deltas[0].id is not None and deltas[0].id.startswith("call_mock_")
        assert deltas[1].arguments_delta
        assert len(res.tool_calls) == 1
        call = res.tool_calls[0]
        assert call.name == "get_weather"
        assert call.id == deltas[0].id
        parsed = json.loads(call.arguments_json)
        assert "city" in parsed

        # Callback exception propagation through _request_ex
        def boom(_delta: si.ToolCallDelta) -> None:
            raise RuntimeError("delta-boom")

        with pytest.raises(RuntimeError, match="delta-boom"):
            session.chat(
                [si.ChatMessage("user", "Check weather")],
                metadata=meta,
                on_tool_call_delta=boom,
            )
        # Session remains reusable after callback exception
        after = session.generate("after exception")
        assert after.completed


def test_request_metadata_v1x_validation(engine, model):
    with engine.create_session(model, si.SamplingConfig.greedy(2)) as session:
        with pytest.raises(si.InvalidArgumentError, match="response_format_type"):
            session.generate("x", metadata=si.RequestMetadata(response_format_type="xml"))
        with pytest.raises(si.InvalidArgumentError, match="response_format_schema"):
            session.generate(
                "x",
                metadata=si.RequestMetadata(
                    response_format_type="json_object",
                    response_format_schema="{}",
                ),
            )
        with pytest.raises(si.InvalidArgumentError, match="reasoning_budget_tokens"):
            session.generate("x", metadata=si.RequestMetadata(reasoning_budget_tokens=-1))
        with pytest.raises(si.InvalidArgumentError, match="reasoning_budget_tokens"):
            session.generate("x", metadata=si.RequestMetadata(reasoning_budget_tokens=True))
        with pytest.raises(si.InvalidArgumentError, match="function_name"):
            session.chat(
                [si.ChatMessage("user", "hi")],
                metadata=si.RequestMetadata(tool_choice=si.ToolChoice(mode=si.ToolChoiceMode.FUNCTION)),
            )
        with pytest.raises(si.InvalidArgumentError, match="non-empty"):
            session.chat(
                [si.ChatMessage("user", "hi")],
                metadata=si.RequestMetadata(tools=[si.ToolDefinition(name="")]),
            )


def test_session_embed_and_validation(engine, model):
    with engine.create_session(model) as session:
        res = session.embed(["alpha beta", "gamma delta epsilon"])
        assert isinstance(res, si.EmbedResult)
        assert len(res.embeddings) == 2
        assert res.dimensions == 16
        assert len(res.embeddings[0]) == 16
        assert len(res.embeddings[1]) == 16
        assert res.embeddings[0] != res.embeddings[1]
        assert res.prompt_tokens >= 2

        # Deterministic across calls
        res2 = session.embed(["alpha beta"])
        assert res2.embeddings[0] == res.embeddings[0]

        with pytest.raises(TypeError, match="sequence of str"):
            session.embed("not a sequence")  # type: ignore[arg-type]
        with pytest.raises(si.InvalidArgumentError, match="at least one"):
            session.embed([])
        with pytest.raises(si.InvalidArgumentError, match="at most"):
            session.embed(["x"] * (si._structs.MAX_EMBED_INPUTS + 1))


def test_v1x_symbols_raise_unsupported_on_older_library(lib):
    class WithoutV1x:
        def __getattr__(self, name: str) -> Any:
            if name in ("sonder_session_generate_ex", "sonder_session_chat_ex", "sonder_session_embed"):
                raise AttributeError(name)
            return getattr(lib.cdll, name)

    legacy = Library(WithoutV1x(), lib.path)  # type: ignore[arg-type]
    with si.Engine(library=legacy, telemetry_level=si.TelemetryLevel.OFF) as engine:
        engine.register_mock_backend()
        with engine.load_model("mock", "mock:tiny") as model:
            with engine.create_session(model, si.SamplingConfig.greedy(2)) as session:
                # Plain v1 generate still works on an older library using 48-byte stats.
                plain = session.generate("legacy ok")
                assert plain.completed
                assert plain.stop_reason == si.StopReason.NONE

                with pytest.raises(si.UnsupportedError, match="sonder_session_generate_ex"):
                    session.generate("x", on_reasoning=lambda _r: None)
                with pytest.raises(si.UnsupportedError, match="sonder_session_chat_ex"):
                    session.chat(
                        [si.ChatMessage("user", "hi")],
                        metadata=si.RequestMetadata(tools=[si.ToolDefinition("f")]),
                    )
                with pytest.raises(si.UnsupportedError, match="sonder_session_embed"):
                    session.embed(["hello"])


def _write_tiny_llamacpp_tool_gguf(path: Path) -> Path:
    tokens = ["<|endoftext|>"] + [chr(c) for c in range(0x21, 0x7F)] + [
        "\u0120",  # GPT-2 ' '
        "\u010a",  # GPT-2 '\n'
        "\u0109",  # GPT-2 '\t'
        "ab",
        "<|im_start|>",
        "<|im_end|>",
    ]
    token_types = [3] + [1] * (len(tokens) - 3) + [3, 3]
    n_vocab = len(tokens)
    embd = 64
    ff = 64
    specs = [
        ("token_embd.weight", (embd, n_vocab)),
        ("output_norm.weight", (embd,)),
        ("output.weight", (embd, n_vocab)),
        ("blk.0.attn_norm.weight", (embd,)),
        ("blk.0.attn_q.weight", (embd, embd)),
        ("blk.0.attn_k.weight", (embd, embd)),
        ("blk.0.attn_v.weight", (embd, embd)),
        ("blk.0.attn_output.weight", (embd, embd)),
        ("blk.0.ffn_norm.weight", (embd,)),
        ("blk.0.ffn_gate.weight", (embd, ff)),
        ("blk.0.ffn_down.weight", (ff, embd)),
        ("blk.0.ffn_up.weight", (embd, ff)),
    ]

    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, len(specs), 17)

    def gstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def kv_str(k: str, v: str) -> None:
        buf.extend(gstr(k))
        buf.extend(struct.pack("<I", 8))
        buf.extend(gstr(v))

    def kv_u32(k: str, v: int) -> None:
        buf.extend(gstr(k))
        buf.extend(struct.pack("<II", 4, v))

    def kv_f32(k: str, v: float) -> None:
        buf.extend(gstr(k))
        buf.extend(struct.pack("<If", 6, v))

    kv_str("general.architecture", "llama")
    kv_str("general.name", "py-cabi-tiny-tools")
    kv_u32("llama.context_length", 1024)
    kv_u32("llama.embedding_length", embd)
    kv_u32("llama.block_count", 1)
    kv_u32("llama.feed_forward_length", ff)
    kv_u32("llama.attention.head_count", 1)
    kv_u32("llama.attention.head_count_kv", 1)
    kv_u32("llama.rope.dimension_count", embd)
    kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5)
    kv_str("tokenizer.ggml.model", "gpt2")
    kv_u32("tokenizer.ggml.eos_token_id", 0)
    kv_u32("tokenizer.ggml.eot_token_id", n_vocab - 1)
    kv_str(
        "tokenizer.chat_template",
        "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + "
        "'<|im_end|>' + '\\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}",
    )

    buf.extend(gstr("tokenizer.ggml.tokens"))
    buf.extend(struct.pack("<IIQ", 9, 8, n_vocab))
    for t in tokens:
        buf.extend(gstr(t))

    buf.extend(gstr("tokenizer.ggml.token_type"))
    buf.extend(struct.pack("<IIQ", 9, 5, len(token_types)))
    for ty in token_types:
        buf.extend(struct.pack("<i", ty))

    buf.extend(gstr("tokenizer.ggml.merges"))
    buf.extend(struct.pack("<IIQ", 9, 8, 1))
    buf.extend(gstr("a b"))

    offset = 0
    for name, dims in specs:
        buf.extend(gstr(name))
        buf.extend(struct.pack("<I", len(dims)))
        n_elems = 1
        for d in dims:
            buf.extend(struct.pack("<Q", d))
            n_elems *= d
        buf.extend(struct.pack("<IQ", 0, offset))
        n_bytes = n_elems * 4
        offset += (n_bytes + 31) & ~31

    while len(buf) % 32 != 0:
        buf.append(0)
    buf.extend(b"\x00" * offset)
    path.write_bytes(bytes(buf))
    return path


_LLAMACPP_ABSENT_MARKER = "built without the llamacpp module"


def _register_tool_llamacpp_or_skip(engine: Any) -> None:
    """Register llamacpp with native tools; skip only when the library has no llama.cpp module.

    Any other UnsupportedError (a stale library lacking the appended tool options, a missing
    register symbol) is a real failure and must propagate rather than turn the test into a skip.
    """
    try:
        engine.register_llamacpp_backend(
            context_length=1024,
            batch_size=256,
            gpu_layers=0,
            native_tools=True,
            chat_template_engine="auto",
            tool_call_format="hermes",
            tool_grammar="forced",
        )
    except si.UnsupportedError as err:
        if _LLAMACPP_ABSENT_MARKER not in str(err):
            raise
        pytest.skip("library was built without llama.cpp; tool_call_delta proof needs a llamacpp build")


@pytest.mark.parametrize(
    "message",
    [
        "/x/lib.dll predates sonder_llamacpp_options native_tools/template fields; rebuild",
        "this library does not export sonder_engine_register_llamacpp_backend",
    ],
)
def test_llamacpp_probe_does_not_skip_on_stale_library_errors(message):
    class StaleEngine:
        def register_llamacpp_backend(self, **_kwargs):
            raise si.UnsupportedError(message)

    with pytest.raises(si.UnsupportedError, match="llamacpp|llama"):
        _register_tool_llamacpp_or_skip(StaleEngine())


def test_llamacpp_probe_skips_when_library_has_no_llamacpp_module():
    class NoLlamaEngine:
        def register_llamacpp_backend(self, **_kwargs):
            raise si.UnsupportedError("built without the llamacpp module (src/backends/llamacpp)")

    with pytest.raises(pytest.skip.Exception):
        _register_tool_llamacpp_or_skip(NoLlamaEngine())


def test_llamacpp_tool_options_and_session_tool_call_delta(lib, tmp_path):
    S = si._structs
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert S.LLAMACPP_OPTIONS_V1_SIZE == 64
        assert S.LLAMACPP_OPTIONS_SIZE == 96
        assert S.CLlamaCppOptions.native_tools.offset == 64
        assert S.CLlamaCppOptions.chat_template_engine.offset == 72
        assert S.CLlamaCppOptions.tool_call_format.offset == 80
        assert S.CLlamaCppOptions.tool_grammar.offset == 88

    opts = S.CLlamaCppOptions()
    lib.init_llamacpp_options(opts)
    assert opts.struct_size == S.LLAMACPP_OPTIONS_SIZE
    assert opts.native_tools == 0
    assert opts.chat_template_engine is None
    assert opts.tool_call_format is None
    assert opts.tool_grammar is None

    with si.Engine(telemetry_level=si.TelemetryLevel.OFF) as e:
        with pytest.raises(TypeError, match="native_tools"):
            e.register_llamacpp_backend(native_tools="true")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="chat_template_engine"):
            e.register_llamacpp_backend(chat_template_engine=123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="embedded NUL"):
            e.register_llamacpp_backend(tool_call_format="auto\0bad")
        with pytest.raises(ValueError, match="embedded NUL"):
            e.register_llamacpp_backend(tool_grammar="lazy\0bad")

    # Older library without sonder_llamacpp_options_init_sized rejects appended tool options explicitly.
    class WithoutLlamaCppToolsInit:
        def __getattr__(self, name: str) -> Any:
            if name == "sonder_llamacpp_options_init_sized":
                raise AttributeError(name)
            return getattr(lib.cdll, name)

    legacy_lib = Library(WithoutLlamaCppToolsInit(), lib.path)  # type: ignore[arg-type]
    with si.Engine(library=legacy_lib, telemetry_level=si.TelemetryLevel.OFF) as legacy_engine:
        with pytest.raises(si.UnsupportedError, match="sonder_llamacpp_options"):
            legacy_engine.register_llamacpp_backend(native_tools=True)

    with si.Engine(telemetry_level=si.TelemetryLevel.OFF) as probe_engine:
        _register_tool_llamacpp_or_skip(probe_engine)

        gguf = _write_tiny_llamacpp_tool_gguf(tmp_path / "tiny-tools.gguf")
        tool = si.ToolDefinition(
            name="get_weather",
            description="Look up weather",
            parameters_json=json.dumps({
                "type": "object",
                "properties": {"city": {"type": "string", "const": "Austin"}},
                "required": ["city"],
                "additionalProperties": False,
            }),
        )
        meta = si.RequestMetadata(
            tools=[tool],
            tool_choice=si.ToolChoice(mode=si.ToolChoiceMode.FUNCTION, function_name="get_weather"),
        )
        deltas: list[si.ToolCallDelta] = []
        with probe_engine.load_model("llamacpp", str(gguf)) as m:
            with probe_engine.create_session(m, si.SamplingConfig.greedy(96)) as session:
                res = session.chat(
                    [si.ChatMessage("user", "Weather in Austin?")],
                    metadata=meta,
                    on_tool_call_delta=deltas.append,
                )
        assert res.completed
        assert res.stop_reason == si.StopReason.TOOL_CALLS
        assert len(deltas) >= 1
        assert any(d.name == "get_weather" for d in deltas)
        assert len(res.tool_calls) == 1
        assert res.tool_calls[0].name == "get_weather"
        assert json.loads(res.tool_calls[0].arguments_json) == {"city": "Austin"}
