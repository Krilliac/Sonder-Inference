"""CPU-only, stdlib GGUF/CPLM byte-fixture generator and pytest contract suite.

This builds tiny metadata/envelope fixtures, never model weights. Positive cases
are structurally valid envelopes; they are not promised to load as full models.
The local oracles check fixture construction, not the C++ implementation.

Run: python -m pytest -q -p no:cacheprovider test_si_gguf_cplm_fuzz_fixtures.py
Emit: python test_si_gguf_cplm_fuzz_fixtures.py --emit codex_out/fixtures
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import struct

import pytest


U64_MAX = (1 << 64) - 1
I32_MAX = (1 << 31) - 1
MAX_HEADER = 16 * 1024 * 1024
GGUF_STRING = 8
GGUF_ARRAY = 9
GGUF_U16 = 2
GGUF_I32 = 5
GGUF_U32 = 4
GGUF_ALIGNMENT = 32
SCRIPT_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Fixture:
    name: str
    family: str
    data: bytes
    envelope_ok: bool | None
    purpose: str
    shim_state: str | None = None  # GGUF: yes, no, or reject_overlay


def u16(value: int) -> bytes:
    return struct.pack("<H", value)


def u32(value: int) -> bytes:
    return struct.pack("<I", value)


def u64(value: int) -> bytes:
    return struct.pack("<Q", value)


def gguf_string(value: str) -> bytes:
    raw = value.encode("ascii")
    return u64(len(raw)) + raw


def gguf_kv(key: str, value_type: int, value: bytes) -> bytes:
    return gguf_string(key) + u32(value_type) + value


def gguf_rope(arch: str = "qwen35", *, section_type: int = GGUF_I32,
              sections: tuple[int, ...] = (4, 8, 12), split_count: int | None = None,
              rope_as_string: bool = False, tokenizer_value: str | None = None) -> bytes:
    kvs = [gguf_kv("general.architecture", GGUF_STRING, gguf_string(arch))]
    key = f"{arch}.rope.dimension_sections"
    if rope_as_string:
        kvs.append(gguf_kv(key, GGUF_STRING, gguf_string("4,8,12")))
    else:
        fmt = "i" if section_type == GGUF_I32 else "I"
        values = struct.pack("<" + fmt * len(sections), *sections)
        kvs.append(gguf_kv(key, GGUF_ARRAY, u32(section_type) + u64(len(sections)) + values))
    if split_count is not None:
        kvs.append(gguf_kv("split.count", GGUF_U16, u16(split_count)))
        kvs.append(gguf_kv("split.no", GGUF_U16, u16(0)))
    if tokenizer_value is not None:
        kvs.append(gguf_kv("tokenizer.ggml.model", GGUF_STRING,
                           gguf_string(tokenizer_value)))
    header = b"GGUF" + u32(3) + u64(0) + u64(len(kvs)) + b"".join(kvs)
    return header + bytes((-len(header)) % GGUF_ALIGNMENT)


def cplm_envelope(header: object | bytes, payload: bytes = b"") -> bytes:
    raw = (header if isinstance(header, bytes) else
           json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return u64(len(raw)) + raw + payload


def tensor(dtype: str = "F32", shape: list[int] | None = None,
           offsets: list[int] | None = None) -> dict[str, object]:
    return {"dtype": dtype, "shape": [2] if shape is None else shape,
            "data_offsets": [0, 8] if offsets is None else offsets}


def curated_fixtures() -> list[Fixture]:
    base_gguf = gguf_rope()
    base_cplm = {"__metadata__": {"orrery_cplm_dim": "2"},
                 "cplm_head.q_sym_proj.weight": tensor()}
    payload = bytes(8)
    cases = [
        Fixture("gguf_qwen35_i32_3", "gguf", base_gguf, True,
                "metadata-only Qwen3.5, three nonnegative I32 rope sections", "yes"),
        Fixture("gguf_qwen35moe_u32_3", "gguf",
                gguf_rope("qwen35moe", section_type=GGUF_U32), True,
                "metadata-only Qwen3.5 MoE U32 rope array", "yes"),
        Fixture("gguf_wrong_magic", "gguf", b"NOPE" + base_gguf[4:], False,
                "GGUF magic rejection"),
        Fixture("gguf_zero_version", "gguf", base_gguf[:4] + u32(0) + base_gguf[8:], False,
                "unsupported GGUF version"),
        Fixture("gguf_truncated_kv", "gguf", base_gguf[:28], False,
                "truncated first metadata key length"),
        Fixture("gguf_excess_kv_count", "gguf", base_gguf[:16] + u64(U64_MAX) + base_gguf[24:], False,
                "untrusted metadata count must not allocate or loop unboundedly"),
        Fixture("gguf_excess_key_length", "gguf", base_gguf[:24] + u64(U64_MAX) + base_gguf[32:], False,
                "untrusted key length must be checked against remaining input"),
        Fixture("gguf_four_rope_sections", "gguf", gguf_rope(sections=(4, 8, 12, 0)), True,
                "already normalized four-element array does not need shim", "no"),
        Fixture("gguf_string_rope", "gguf", gguf_rope(rope_as_string=True), True,
                "wrong rope value type does not reach array accessor", "no"),
        Fixture("gguf_rope_u32_above_i32", "gguf",
                gguf_rope(section_type=GGUF_U32, sections=(4, 8, I32_MAX + 1)), True,
                "unsigned rope element outside signed range is left alone", "no"),
        Fixture("gguf_split_count_max", "gguf", gguf_rope(split_count=65535), True,
                "overlay path count cannot fit the upstream U16 split limit", "reject_overlay"),
        Fixture("gguf_nul_in_string_value", "gguf",
                gguf_rope(tokenizer_value="gpt2\x00other"), True,
                "length-prefixed string value contains NUL; overlay copy may truncate it", "yes"),
        Fixture("cplm_one_tensor_envelope", "cplm", cplm_envelope(base_cplm, payload), True,
                "structural safetensors envelope; full CPLM loader still needs other tensors"),
        Fixture("cplm_tiny_rope_theta", "cplm",
                cplm_envelope({**base_cplm,
                               "__metadata__": {"orrery_cplm_dim": "64",
                                                "orrery_rope_theta": "1e-300"}}, payload), True,
                "finite positive theta passes envelope checks; downstream FP32 frequency may overflow"),
        Fixture("cplm_rans_missing_separator", "cplm",
                cplm_envelope({**base_cplm,
                               "__metadata__": {"orrery_cplm_dim": "2",
                                                "orrery_cplm_lex_score_encoding": "rans_v1"}}, payload), True,
                "OCSR14 metadata omits document separator; full loader needs other tensors"),
        Fixture("cplm_header_only", "cplm", cplm_envelope({}), True,
                "structurally valid empty envelope; semantic load must reject missing tensors"),
        Fixture("cplm_short_prefix", "cplm", b"\x01\x00", False,
                "fewer than eight header-length bytes"),
        Fixture("cplm_zero_header", "cplm", u64(0) + b"{}", False,
                "zero header length"),
        Fixture("cplm_header_over_limit", "cplm", u64(MAX_HEADER + 1) + b"{}", False,
                "forged header length exceeds 16 MiB without allocating it"),
        Fixture("cplm_header_past_eof", "cplm", u64(1000) + b"{}", False,
                "forged header length exceeds buffer"),
        Fixture("cplm_invalid_json", "cplm", cplm_envelope(b"{"), False,
                "unterminated JSON object"),
        Fixture("cplm_nonobject_root", "cplm", cplm_envelope([]), False,
                "header root must be an object"),
        Fixture("cplm_invalid_utf8", "cplm", cplm_envelope(b'{"x":"\xff"}'), False,
                "invalid UTF-8 in JSON header"),
        Fixture("cplm_negative_shape", "cplm",
                cplm_envelope({"x": tensor(shape=[-1])}, payload), False,
                "shape dimensions must be unsigned integers"),
        Fixture("cplm_u64_shape_overflow", "cplm",
                cplm_envelope({"x": tensor(shape=[U64_MAX, 2])}, payload), False,
                "product of shape dimensions overflows U64"),
        Fixture("cplm_u64_literal_overflow", "cplm",
                cplm_envelope({"x": tensor(shape=[U64_MAX + 1])}, payload), False,
                "JSON integer exceeds U64"),
        Fixture("cplm_offset_past_payload", "cplm",
                cplm_envelope({"x": tensor(offsets=[0, 9])}, payload), False,
                "tensor byte range extends beyond payload"),
        Fixture("cplm_overlapping_ranges", "cplm",
                cplm_envelope({"a": tensor(shape=[1], offsets=[0, 4]),
                               "b": tensor(shape=[1], offsets=[0, 4])}, payload), False,
                "overlapping tensor slices"),
        Fixture("cplm_interior_gap", "cplm",
                cplm_envelope({"a": tensor(shape=[1], offsets=[0, 4]),
                               "b": tensor(shape=[1], offsets=[5, 9])}, bytes(9)), False,
                "unreferenced byte between slices"),
        Fixture("cplm_trailing_gap", "cplm", cplm_envelope(base_cplm, bytes(9)), False,
                "unreferenced trailing payload byte"),
        Fixture("cplm_unknown_dtype", "cplm",
                cplm_envelope({"x": tensor(dtype="F128")}, payload), False,
                "unsupported dtype"),
    ]
    return cases


def fuzz_mutations(seed: int, count: int) -> list[Fixture]:
    """Generate bounded, deterministic mutations with unknown parser outcomes."""
    if not 0 <= count <= 1024:
        raise ValueError("mutations must be in [0, 1024]")
    rng = random.Random(seed)
    sources = {"gguf": gguf_rope(),
               "cplm": cplm_envelope({"x": tensor()}, bytes(8))}
    cases = []
    for index in range(count):
        family = "gguf" if index % 2 == 0 else "cplm"
        raw = bytearray(sources[family])
        action = rng.randrange(4)
        if action == 0:
            raw[rng.randrange(len(raw))] ^= 1 << rng.randrange(8)
        elif action == 1:
            raw = raw[:rng.randrange(len(raw))]
        elif action == 2:
            at = rng.randrange(len(raw) + 1)
            raw[at:at] = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 9)))
        else:
            at = rng.randrange(len(raw))
            raw[at:at + 1] = bytes([rng.choice((0, 0x7f, 0x80, 0xff))])
        cases.append(Fixture(f"mut_{index:04d}_{family}", family, bytes(raw), None,
                             "unclassified deterministic byte mutation"))
    return cases


class Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def take(self, size: int) -> bytes:
        if size < 0 or size > len(self.data) - self.pos:
            raise ValueError("truncated input")
        out = self.data[self.pos:self.pos + size]
        self.pos += size
        return out

    def number(self, fmt: str) -> int:
        return struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))[0]

    def string(self) -> str:
        size = self.number("Q")
        if size > 4096:
            raise ValueError("string too long for fixture")
        return self.take(size).decode("ascii")


def inspect_gguf_fixture(data: bytes) -> tuple[bool, str | None]:
    """Independent minimal-header oracle; only the emitted GGUF types are supported."""
    try:
        r = Reader(data)
        if r.take(4) != b"GGUF" or r.number("I") != 3 or r.number("Q") != 0:
            return False, None
        kv_count = r.number("Q")
        if kv_count > 32:
            return False, None
        meta: dict[str, tuple[int, object]] = {}
        for _ in range(kv_count):
            key, kind = r.string(), r.number("I")
            if key in meta:
                return False, None
            if kind == GGUF_STRING:
                val: object = r.string()
            elif kind == GGUF_U16:
                val = r.number("H")
            elif kind == GGUF_ARRAY:
                element_type, count = r.number("I"), r.number("Q")
                if element_type not in (GGUF_I32, GGUF_U32) or count > 32:
                    return False, None
                fmt = "i" if element_type == GGUF_I32 else "I"
                val = (element_type, tuple(r.number(fmt) for _ in range(count)))
            else:
                return False, None
            meta[key] = (kind, val)
        if len(data) % GGUF_ALIGNMENT or any(r.take(len(data) - r.pos)):
            return False, None
        arch_item = meta.get("general.architecture")
        arch = arch_item[1] if arch_item and arch_item[0] == GGUF_STRING else None
        rope = meta.get(f"{arch}.rope.dimension_sections")
        shim = "no"
        if arch in ("qwen35", "qwen35moe") and rope and rope[0] == GGUF_ARRAY:
            element_type, values = rope[1]
            if element_type in (GGUF_I32, GGUF_U32) and len(values) == 3 and all(
                    0 <= v <= I32_MAX for v in values):
                shim = "yes"
                if meta.get("split.count") == (GGUF_U16, 65535):
                    shim = "reject_overlay"
        return True, shim
    except (UnicodeDecodeError, ValueError, struct.error):
        return False, None


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _json_u64(text: str) -> int:
    number = int(text)
    if number < 0 or number > U64_MAX:
        raise ValueError("integer outside U64")
    return number


def _reject_constant(_: str) -> None:
    raise ValueError("nonstandard JSON constant")


def inspect_cplm_envelope(data: bytes) -> bool:
    """Check the sidecar's bounded JSON/tensor-directory envelope, not model semantics."""
    if len(data) < 8:
        return False
    header_len = struct.unpack_from("<Q", data)[0]
    if not 0 < header_len <= MAX_HEADER or header_len > len(data) - 8:
        return False
    try:
        root = json.loads(data[8:8 + header_len].decode("utf-8"),
                          parse_int=_json_u64, parse_constant=_reject_constant,
                          object_pairs_hook=_unique_pairs)
    except (UnicodeDecodeError, ValueError, json.JSONDecodeError):
        return False
    if not isinstance(root, dict):
        return False
    payload_size = len(data) - 8 - header_len
    sizes = {"F32": 4, "I32": 4, "U32": 4, "I64": 8, "U64": 8,
             "BF16": 2, "F16": 2, "U16": 2, "I16": 2, "U8": 1}
    ranges: list[tuple[int, int]] = []
    for name, entry in root.items():
        if name == "__metadata__":
            if not isinstance(entry, dict) or not all(isinstance(v, str) for v in entry.values()):
                return False
            continue
        if not isinstance(entry, dict) or entry.get("dtype") not in sizes:
            return False
        shape, offsets = entry.get("shape"), entry.get("data_offsets")
        if not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2:
            return False
        count = 1
        for dim in shape:
            if type(dim) is not int or not 0 <= dim <= U64_MAX or (dim and count > U64_MAX // dim):
                return False
            count *= dim
        width = sizes[entry["dtype"]]
        if count > U64_MAX // width:
            return False
        begin, end = offsets
        if (type(begin) is not int or type(end) is not int or
                not 0 <= begin <= end <= payload_size or end - begin != count * width):
            return False
        if end > begin:
            ranges.append((begin, end))
    ranges.sort()
    cursor = 0
    for begin, end in ranges:
        if begin != cursor:
            return False
        cursor = end
    return cursor == payload_size


def emit_fixtures(directory: Path, seed: int = 0, mutations: int = 64) -> Path:
    """Write only beneath this lane; raw .bin files can seed byte-oriented fuzzers."""
    target = directory.resolve()
    if not target.is_relative_to(SCRIPT_DIR):
        raise ValueError("output must stay inside the lane directory")
    target.mkdir(parents=True, exist_ok=True)
    cases = curated_fixtures() + fuzz_mutations(seed, mutations)
    manifest = []
    for case in cases:
        filename = case.name + ".bin"
        (target / filename).write_bytes(case.data)
        manifest.append({"name": case.name, "file": filename, "family": case.family,
                         "envelope_ok": case.envelope_ok, "shim_state": case.shim_state,
                         "purpose": case.purpose, "size": len(case.data),
                         "sha256": hashlib.sha256(case.data).hexdigest()})
    output = target / "manifest.json"
    output.write_text(json.dumps({"seed": seed, "mutations": mutations,
                                  "note": "positive means envelope only, not full model load",
                                  "fixtures": manifest}, indent=2) + "\n", encoding="utf-8")
    return output


@pytest.mark.parametrize("case", curated_fixtures(), ids=lambda case: case.name)
def test_curated_fixture_contract(case: Fixture) -> None:
    actual = (inspect_gguf_fixture(case.data)[0] if case.family == "gguf" else
              inspect_cplm_envelope(case.data))
    assert actual == case.envelope_ok
    if case.shim_state is not None:
        assert inspect_gguf_fixture(case.data)[1] == case.shim_state


def test_corpus_is_small_and_has_distinct_names() -> None:
    cases = curated_fixtures()
    assert len({case.name for case in cases}) == len(cases)
    assert all(case.family in ("gguf", "cplm") and len(case.data) <= 4096 for case in cases)
    assert {case.family for case in cases if case.envelope_ok} == {"gguf", "cplm"}
    assert {case.family for case in cases if not case.envelope_ok} == {"gguf", "cplm"}


def test_mutations_are_bounded_deterministic_and_unclassified() -> None:
    first = fuzz_mutations(seed=244246, count=40)
    second = fuzz_mutations(seed=244246, count=40)
    assert first == second
    assert first != fuzz_mutations(seed=244247, count=40)
    assert all(case.envelope_ok is None and len(case.data) <= 4096 for case in first)
    assert len({case.name for case in first}) == len(first)


def test_mutation_count_cap() -> None:
    with pytest.raises(ValueError, match="mutations"):
        fuzz_mutations(seed=0, count=1025)


def test_targeted_semantic_values_are_preserved_in_fixture_bytes() -> None:
    cases = {case.name: case for case in curated_fixtures()}
    assert gguf_string("gpt2\x00other") in cases["gguf_nul_in_string_value"].data
    assert b'"orrery_rope_theta":"1e-300"' in cases["cplm_tiny_rope_theta"].data
    assert b'"orrery_cplm_lex_score_encoding":"rans_v1"' in cases["cplm_rans_missing_separator"].data
    assert b'"orrery_bos_token_id"' not in cases["cplm_rans_missing_separator"].data


def test_tiny_theta_exceeds_float32_frequency_range() -> None:
    # Source uses exponent = 2*i/dim. At dim=64, i=31 is the largest term.
    frequency = 1.0 / math.pow(1e-300, 62.0 / 64.0)
    assert math.isfinite(frequency)
    assert frequency > 3.402823466e38  # IEEE-754 binary32 maximum finite value


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--emit", type=Path, required=True,
                     help="output directory beneath this lane")
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--mutations", type=int, default=64)
    args = cli.parse_args()
    print(emit_fixtures(args.emit, seed=args.seed, mutations=args.mutations))
