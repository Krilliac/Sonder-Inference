"""Stop sequences, logprobs, llamacpp registration, model load options and
request priority classes through the C ABI (mock backend)."""

from __future__ import annotations

import ctypes
import json

import pytest

import sonder_inference as si
from sonder_inference import _structs as S


def _greedy(**changes):
    return si.SamplingConfig.greedy(12, 7).replace(**changes)


def test_struct_layouts_match_the_header():
    assert S.SAMPLING_CONFIG_EXTENDED_SIZE == 80
    assert S.SAMPLING_CONFIG_SIZE == 104
    assert S.CSamplingConfig.stop.offset == 80
    assert S.CSamplingConfig.logprobs.offset == 96
    assert S.CChunkEvent.has_logprob.offset == 48 == S.CHUNK_EVENT_BASE_SIZE
    assert S.CHUNK_EVENT_SIZE == 72
    assert ctypes.sizeof(S.CTopLogprob) == 16
    assert S.LLAMACPP_OPTIONS_V1_SIZE == 64
    assert S.LLAMACPP_OPTIONS_SIZE == 96
    assert S.CLlamaCppOptions.model_dirs.offset == 24
    assert S.CLlamaCppOptions.split_mode.offset == 56
    assert S.CLlamaCppOptions.native_tools.offset == 64
    assert S.CLlamaCppOptions.chat_template_engine.offset == 72
    assert S.CLlamaCppOptions.tool_call_format.offset == 80
    assert S.CLlamaCppOptions.tool_grammar.offset == 88
    assert S.MODEL_LOAD_OPTIONS_SIZE == 32


def test_stop_sequence_ends_generation(engine, model):
    with engine.create_session(model, _greedy()) as session:
        pieces: list[str] = []
        full = session.generate("stop probe", pieces.append)
        assert full.stop_reason == si.StopReason.MAX_TOKENS
        assert len(pieces) >= 5
    stop_word = pieces[3].strip()
    assert stop_word
    with engine.create_session(model, _greedy(stop=[stop_word])) as session:
        stopped = session.generate("stop probe")
    assert stopped.stop_reason == si.StopReason.STOP_SEQUENCE
    assert len(stopped.text) < len(full.text)
    assert stop_word not in stopped.text
    assert full.text.startswith(stopped.text)


def test_logprobs_are_returned_per_chunk(engine, model):
    cfg = _greedy(logprobs=True, top_logprobs=3)
    cfg.validate()
    with engine.create_session(model, cfg) as session:
        res = session.generate("logprob probe")
    assert res.chunks == len(res.logprobs) > 0
    assert "".join(e.token for e in res.logprobs) == res.text
    for entry in res.logprobs:
        assert entry.logprob <= 0.0
        assert len(entry.top_logprobs) == 3
        assert entry.top_logprobs[0].token == entry.token
    # Chat takes the same structured path.
    with engine.create_session(model, cfg) as session:
        chat = session.chat([si.ChatMessage("user", "logprob chat")])
    assert len(chat.logprobs) == chat.chunks > 0
    # Not requested: nothing reported.
    with engine.create_session(model, _greedy()) as session:
        assert session.generate("logprob probe").logprobs == ()


def test_stop_and_logprob_validation(lib):
    with pytest.raises(si.InvalidArgumentError):
        si.SamplingConfig(top_logprobs=2).validate()  # needs logprobs
    with pytest.raises(si.InvalidArgumentError):
        si.SamplingConfig(logprobs=True, top_logprobs=21).validate()
    with pytest.raises(si.InvalidArgumentError):
        si.SamplingConfig(stop=[""]).validate()
    with pytest.raises(si.InvalidArgumentError):
        si.SamplingConfig(stop=["x"] * 17).validate()
    with pytest.raises(TypeError):
        si.SamplingConfig(stop="abc").validate()
    with pytest.raises(ValueError):
        si.SamplingConfig(stop=["a\0b"]).validate()
    si.SamplingConfig(stop=["a", "b"], logprobs=True, top_logprobs=20).validate()
    d = si.SamplingConfig.defaults()
    assert d.stop is None and d.logprobs is False and d.top_logprobs == 0
    assert si.SamplingConfig(stop=["a"]).to_dict()["stop"] == ["a"]


def test_previous_layout_caller_ignores_appended_fields(lib, engine, model):
    m = si.SamplingConfig(temperature=0.0, max_tokens=4)._to_c(lib, struct_size=S.SAMPLING_CONFIG_EXTENDED_SIZE)
    m.struct.stop_count = 5  # garbage in the tail, not read at the previous size
    m.struct.top_logprobs = 99
    assert lib.cdll.sonder_sampling_config_validate(ctypes.byref(m.struct)) == 0
    assert lib.supports_stop_logprobs is True


def test_llamacpp_registration(lib):
    with si.Engine(telemetry_level=si.TelemetryLevel.OFF) as e:
        try:
            e.register_llamacpp_backend()
        except si.UnsupportedError as err:
            # Built without llama.cpp: a clear error, nothing registered.
            assert "llamacpp" in str(err)
            with pytest.raises(si.UnsupportedError):
                e.register_llamacpp_backend(["."], gpu_layers=0, devices=["Vulkan0"], split_mode="none")
            with pytest.raises(si.NotFoundError):
                e.load_model("llamacpp", "x.gguf")
            return
        # Built with llama.cpp: the name is taken and bad options are rejected.
        with pytest.raises(si.SonderError):
            e.register_llamacpp_backend()
    with si.Engine(telemetry_level=si.TelemetryLevel.OFF) as e:
        with pytest.raises(si.InvalidArgumentError):
            e.register_llamacpp_backend(split_mode="bogus")
        e.register_llamacpp_backend(["."], context_length=2048, gpu_layers=0, devices=["Vulkan0"],
                                    split_mode="none")


def test_llamacpp_registration_argument_types(lib):
    with si.Engine(telemetry_level=si.TelemetryLevel.OFF) as e:
        with pytest.raises(TypeError):
            e.register_llamacpp_backend("models")
        with pytest.raises(TypeError):
            e.register_llamacpp_backend(devices="CUDA0")
        with pytest.raises(si.InvalidArgumentError):
            e.register_llamacpp_backend(context_length=-1)


def test_load_model_device_options(engine):
    with engine.load_model("mock", "mock:tiny", device_id="cpu:0", devices=["CUDA0", "Vulkan0"]) as m:
        assert isinstance(m, si.Model)
    with engine.load_model("mock", "mock:tiny", devices=["Vulkan0"]):
        pass
    with pytest.raises(si.NotFoundError):
        engine.load_model("nope", "mock:tiny", device_id="gpu:0")
    with pytest.raises(TypeError):
        engine.load_model("mock", "mock:tiny", devices="CUDA0")
    with pytest.raises(si.InvalidArgumentError):
        engine.load_model("mock", "mock:tiny", devices=[""])


def test_workload_class_reaches_the_request_as_priority_class(lib):
    lines: list[str] = []
    with si.Engine(telemetry_level=si.TelemetryLevel.STANDARD, telemetry_callback=lines.append) as e:
        e.register_mock_backend()
        with e.load_model("mock", "mock:tiny") as m, e.create_session(m, si.SamplingConfig.greedy(3)) as s:
            s.generate("prio", metadata=si.RequestMetadata(workload_class=si.WorkloadClass.BACKGROUND_INDEXING))
            s.chat([si.ChatMessage("user", "prio")],
                   metadata=si.RequestMetadata(workload_class=si.WorkloadClass.INTERACTIVE_USER))
            s.generate("prio")
        e.set_telemetry_callback(None)  # flushes queued events
    classes = []
    for line in lines:
        event = json.loads(line)
        if event["event_type"] == "request.queued":
            classes.append(event["attributes"].get("priority_class"))
    assert classes == ["background", "interactive", None]
