"""CPU-only tests of telemetry and the explicit planning contract.

Telemetry field names follow Sonder-Inference's moe_placement.cpp serializer
(moe_routing_telemetry_to_json) and server_endpoints.cpp /v1/models envelope.
Counts and byte sizes below are synthetic planning inputs, not model measures.
"""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import hybrid_expert_quant_profiler as p

GB = 10**9
SCHEMA = "sonder.inference.moe_routing_telemetry/1"


def telemetry(counts=(50, 40, 10), *, layer=0, errors=None, total=None):
    entries = [{"expert_id": i, "activations": n} for i, n in enumerate(counts)]
    if errors is not None:
        for entry, error in zip(entries, errors):
            entry["overestimate_error"] = error
    routes = sum(counts) if total is None else total
    return {
        "schema": SCHEMA,
        "offload_active": True,
        "total_routes": routes,
        "layers": [
            {
                "layer_id": layer,
                "total_routes": routes,
                "tracked_experts": len(entries),
                "top_experts": entries,
            }
        ],
    }


def inventory(count=3, sizes=(100, 50, 25)):
    return p.uniform_inventory(1, count, sizes)


def models(*names):
    return {
        "object": "list",
        "data": [
            {
                "id": name,
                "sonder": {"runtime": {"diagnostics": {"moe_routing_telemetry": telemetry()}}},
            }
            for name in names
        ],
    }


def rows(report, plan=0):
    return report["plans"][plan]["assignments"]


def test_uniform_inventory_preserves_explicit_bytes_and_full_identity():
    result = p.uniform_inventory(2, 2, (100, 50, 25))
    assert {(e["layer_id"], e["expert_id"]) for e in result} == {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert all((e["Q8_0"], e["Q4_K_M"], e["PQ2"]) == (100, 50, 25) for e in result)


@pytest.mark.parametrize(
    "wrapper", [lambda x: x, lambda x: {"moe_routing_telemetry": x}, lambda x: models("model-a")]
)
def test_supported_telemetry_envelopes_and_threshold_boundaries(wrapper):
    report = p.profile(wrapper(telemetry()), inventory())
    assert [plan["vram_gb"] for plan in report["plans"]] == [16, 32]
    assert [(e["requested_tier"], e["quant"], e["placement"]) for e in rows(report)] == [
        ("hot", "Q8_0", "VRAM"),
        ("warm", "Q4_K_M", "VRAM"),
        ("cold", "PQ2", "DDR5"),
    ]


def test_unseen_inventory_experts_are_accounted_as_unknown_cold():
    report = p.profile(telemetry(), inventory(5))
    assert len(rows(report)) == 5
    assert [
        (e["observed"], e["activations_lower_bound"], e["quant"]) for e in rows(report)[3:]
    ] == [(False, 0, "PQ2"), (False, 0, "PQ2")]
    assert [e["share_of_ranked_mass"] for e in rows(report)] == [0.5, 0.4, 0.1, None, None]
    assert report["warnings"]


def test_space_saving_error_changes_rank_by_lower_bound():
    report = p.profile(telemetry((100, 50), errors=(99, 0)), inventory(2))
    assert [(e["expert_id"], e["activations_lower_bound"]) for e in rows(report)] == [
        (1, 50),
        (0, 1),
    ]
    assert report["warnings"]


@pytest.mark.parametrize("mode, expected", [("cumulative", [90, 30]), ("interval", [170, 50])])
def test_poll_aggregation_avoids_cumulative_double_count(mode, expected):
    report = p.profile([telemetry((80, 20)), telemetry((90, 30))], inventory(2), mode=mode)
    assert [e["activations_lower_bound"] for e in rows(report)] == expected


def test_cumulative_poll_retains_experts_missing_from_later_top_k():
    later = telemetry((90,), total=120)
    report = p.profile([telemetry((80, 20)), later], inventory(2))
    assert [e["activations_lower_bound"] for e in rows(report)] == [90, 20]


def test_cumulative_poll_keeps_stronger_bound_after_slot_replacement():
    first = telemetry((80,))
    later = telemetry((95,), errors=(94,), total=160)
    later["layers"][0]["table_evictions"] = 2
    result = p.profile([first, later], inventory(2))
    assert result["activations_lower_bound"] == 80
    assert result["reported_total_routes"] == 160
    assert result["warnings"]


def test_impossible_cumulative_top_k_churn_is_rejected_even_with_other_layer_traffic():
    first, later = telemetry((80,)), telemetry((90,), total=110)
    later["layers"][0]["top_experts"][0]["expert_id"] = 1
    later["total_routes"] = 200
    with pytest.raises(ValueError, match="layer total_routes"):
        p.profile([first, later], inventory(2))


def test_omitted_layers_and_top_k_are_budgeted_and_flagged():
    source = telemetry((8,), total=10)
    source.update(
        tracked_layers=2,
        truncated=True,
        omitted_layers=1,
        omitted_experts=1,
        total_routes=21,
        dropped_layer_observations=1,
    )
    source["layers"][0]["tracked_experts"] = 2
    result = p.profile(source, p.uniform_inventory(2, 2, (100, 50, 25)))
    assert result["observed_experts"] == 1
    assert result["inventory_experts"] == 4
    assert result["reported_total_routes"] == 21
    assert result["activations_lower_bound"] == 8
    assert result["route_coverage_lower_bound"] == pytest.approx(8 / 21)
    assert any("truncated" in message for message in result["warnings"])
    assert result["plans"][0]["used_bytes"] == {"VRAM": 100, "DDR5": 75, "NVMe": 0}
    with pytest.raises(ValueError, match="layer count"):
        p.profile(source, inventory(4))


def test_sparse_inventory_minimal_telemetry_and_unknown_coverage():
    source = {"layers": [{"layer_id": 11, "top_experts": [{"expert_id": 47, "activations": 20}]}]}
    inv = [{"layer_id": 11, "expert_id": 47, "Q8_0": 800, "Q4_K_M": 450, "PQ2": 210}]
    result = p.profile(source, inv)
    assert result["reported_total_routes"] is None
    assert result["route_coverage_lower_bound"] is None
    assert rows(result)[0]["share_of_ranked_mass"] == 1
    assert rows(result)[0]["expert_id"] == 47


def test_frequency_share_uses_aggregate_counts_across_unequal_intervals():
    report = p.profile([telemetry((4, 0)), telemetry((0, 96))], inventory(2), mode="interval")
    assert report["reported_total_routes"] == 100
    assert report["route_coverage_lower_bound"] == 1
    assert [(e["expert_id"], e["share_of_ranked_mass"]) for e in rows(report)] == [
        (1, 0.96),
        (0, 0.04),
    ]


def test_cumulative_reset_requires_separate_session():
    with pytest.raises(ValueError):
        p.profile([telemetry((80, 20)), telemetry((20, 10))], inventory(2))


def test_ties_are_stable_by_layer_then_expert_id_without_mutation():
    source = telemetry((10, 10))
    source["layers"].append(
        {"layer_id": 1, "total_routes": 10, "top_experts": [{"expert_id": 0, "activations": 10}]}
    )
    source["total_routes"] = 30
    source["layers"].reverse()
    original = copy.deepcopy(source)
    result = p.profile(source, p.uniform_inventory(2, 2, (100, 50, 25)))
    assert [(e["layer_id"], e["expert_id"]) for e in rows(result)][:3] == [(0, 0), (0, 1), (1, 0)]
    assert source == original


def test_models_need_selection_and_return_selected_identity():
    with pytest.raises(ValueError):
        p.profile(models("a", "b"), inventory())
    report = p.profile(models("a", "b"), inventory(), model_id="b")
    assert report["model_id"] == "b"
    with pytest.raises(ValueError):
        p.profile(models("a", "b"), inventory(), model_id="missing")
    with pytest.raises(ValueError, match="identities"):
        p.profile([models("a"), models("b")], inventory())


def test_custom_thresholds_keep_the_crossing_expert_and_exclude_zero():
    result = p.profile(telemetry((5, 3, 2, 0)), inventory(4), hot_pct=60, warm_pct=100)
    assert [e["tier"] for e in rows(result)] == ["hot", "hot", "warm", "cold"]
    assert rows(result)[-1]["observed"]


def test_large_counters_do_not_round_up_to_the_hot_cutoff():
    n = 2**54
    result = p.profile(telemetry((n, n, 1)), inventory())
    assert [e["requested_tier"] for e in rows(result)] == ["hot", "hot", "cold"]


def test_exact_vram_boundary_and_one_byte_spill():
    exact = p.profile(telemetry((1,)), inventory(1, (16 * GB, 8 * GB, 4 * GB)))
    spilled = p.profile(telemetry((1,)), inventory(1, (16 * GB + 1, 8 * GB, 4 * GB)))
    assert rows(exact)[0]["quant"] == "Q8_0"
    assert rows(spilled)[0]["quant"] == "Q4_K_M"
    assert rows(spilled)[0]["requested_tier"] == "hot"
    assert rows(spilled)[0]["tier"] == "warm"


def test_32_gb_plan_promotes_hot_expert_that_spills_at_16_gb():
    result = p.profile(telemetry((1,)), inventory(1, (20 * GB, 10 * GB, 5 * GB)))
    assert [rows(result, i)[0]["quant"] for i in (0, 1)] == ["Q4_K_M", "Q8_0"]


def test_ram_boundary_and_nvme_spill_with_fully_reserved_vram():
    result = p.profile(
        telemetry(),
        inventory(3, (60 * GB, 54 * GB, 27 * GB)),
        vram_gb=(16,),
        reserve_vram_bytes=16 * GB,
    )
    plan = result["plans"][0]
    assert [(e["quant"], e["placement"]) for e in rows(result)] == [
        ("Q4_K_M", "DDR5"),
        ("PQ2", "NVMe"),
        ("PQ2", "NVMe"),
    ]
    assert plan["used_bytes"] == {"VRAM": 0, "DDR5": 54 * GB, "NVMe": 54 * GB}


@pytest.mark.parametrize("extra, placement", [(0, "DDR5"), (1, "NVMe")])
def test_last_cold_expert_fits_exact_ram_or_spills_by_one_byte(extra, placement):
    report = p.profile(telemetry(), inventory(), vram_gb=32, reserve_ram_bytes=54 * GB - 25 + extra)
    assert rows(report)[-1]["placement"] == placement
    assert report["plans"][0]["free_bytes"]["DDR5"] == (0 if not extra else 24)


def test_both_memory_reservations_force_nvme_without_overcommit():
    result = p.profile(
        telemetry(),
        inventory(),
        vram_gb=(16,),
        reserve_vram_bytes=16 * GB,
        reserve_ram_bytes=54 * GB,
    )
    assert all(e["quant"] == "PQ2" and e["placement"] == "NVMe" for e in rows(result))


def test_heterogeneous_sizes_are_accounted_once_and_budgets_are_strict():
    inv = inventory(4)
    inv[0].update(Q8_0=17 * GB, Q4_K_M=9 * GB, PQ2=3 * GB)
    inv[1].update(Q8_0=15 * GB, Q4_K_M=7 * GB, PQ2=2 * GB)
    inv[2].update(Q8_0=8 * GB, Q4_K_M=4 * GB, PQ2=GB)
    for plan in p.profile(telemetry(), inv, reserve_ram_bytes=GB)["plans"]:
        assigned = plan["assignments"]
        assert len({(e["layer_id"], e["expert_id"]) for e in assigned}) == 4
        for place in ("VRAM", "DDR5", "NVMe"):
            assert plan["used_bytes"][place] == sum(
                e["bytes"] for e in assigned if e["placement"] == place
            )
        for place in ("VRAM", "DDR5"):
            assert (
                plan["used_bytes"][place] + plan["reserved_bytes"][place]
                <= plan["budget_bytes"][place]
            )
        assert plan["budget_bytes"] == {"VRAM": plan["vram_gb"] * GB, "DDR5": 54 * GB}
        for e in assigned:
            assert e["bytes"] == inv[e["expert_id"]][e["quant"]]


def test_full_inventory_conservation_under_both_profiles():
    # 32 reported layers, only eight of 64 experts visible in each.
    layers = [
        telemetry((40, 20, 12, 9, 7, 5, 4, 3), layer=i, total=120)["layers"][0] for i in range(32)
    ]
    for layer in layers:
        layer["tracked_experts"] = 28
    source = {"schema": SCHEMA, "total_routes": 3840, "layers": layers}
    inv = p.uniform_inventory(32, 64, (320_000_000, 180_000_000, 80_000_000))
    report = p.profile(source, inv, reserve_vram_bytes=2 * GB, reserve_ram_bytes=4 * GB)
    assert report["observed_experts"] == 256
    assert [plan["tier_counts"]["hot"] for plan in report["plans"]] == [43, 48]
    allowed = {"Q8_0": {"VRAM"}, "Q4_K_M": {"VRAM", "DDR5"}, "PQ2": {"DDR5", "NVMe"}}
    for plan in report["plans"]:
        assignments = plan["assignments"]
        assert (
            len(assignments) == len({(r["layer_id"], r["expert_id"]) for r in assignments}) == 2048
        )
        assert all(r["placement"] in allowed[r["quant"]] for r in assignments)
        for location, size in plan["used_bytes"].items():
            placed = [r for r in assignments if r["placement"] == location]
            assert size == sum(r["bytes"] for r in placed)
            assert plan["activations_lower_bound_by_placement"][location] == sum(
                r["activations_lower_bound"] for r in placed
            )
            if location != "NVMe":
                remaining = plan["budget_bytes"][location] - plan["reserved_bytes"][location] - size
                assert remaining == plan["free_bytes"][location] >= 0
        assert plan["used_bytes"]["NVMe"] > 0


def test_duplicate_layers_or_experts_cannot_multiply_scores():
    source = telemetry()
    source["layers"].append(copy.deepcopy(source["layers"][0]))
    with pytest.raises(ValueError, match="duplicate layer"):
        p.profile(source, p.uniform_inventory(2, 3, (100, 50, 25)))
    source["layers"].pop()
    source["layers"][0]["top_experts"][1]["expert_id"] = 0
    with pytest.raises(ValueError, match="duplicate expert"):
        p.profile(source, inventory())


def test_unsupported_wire_schema_is_not_silently_reinterpreted():
    with pytest.raises(ValueError, match="schema"):
        p.profile({**telemetry(), "schema": "other/2"}, inventory())


@pytest.mark.parametrize(
    "source", [{}, None, [], telemetry(()), telemetry((0,)), telemetry((5,), errors=(5,))]
)
def test_missing_or_nonpositive_evidence_is_rejected(source):
    with pytest.raises(ValueError):
        p.profile(source, inventory())


@pytest.mark.parametrize(
    "field, value",
    [
        ("expert_id", -1),
        ("expert_id", True),
        ("activations", -1),
        ("activations", 1.5),
        ("activations", True),
        ("overestimate_error", 51),
    ],
)
def test_malformed_expert_counters_are_rejected(field, value):
    source = telemetry()
    source["layers"][0]["top_experts"][0][field] = value
    with pytest.raises(ValueError):
        p.profile(source, inventory())


@pytest.mark.parametrize(
    "change", [{"Q8_0": 0}, {"PQ2": -1}, {"Q4_K_M": True}, {"Q8_0": 49}, {"expert_id": -1}]
)
def test_inventory_rejects_invalid_sizes_and_identity(change):
    inv = inventory()
    inv[0].update(change)
    with pytest.raises(ValueError):
        p.profile(telemetry(), inv)


def test_duplicate_inventory_and_out_of_inventory_telemetry_are_rejected():
    inv = inventory()
    with pytest.raises(ValueError):
        p.profile(telemetry(), inv + [inv[0]])
    with pytest.raises(ValueError):
        p.profile(telemetry(), inventory(2))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vram_gb": (24,)},
        {"mode": "bad"},
        {"reserve_vram_bytes": -1},
        {"reserve_ram_bytes": 54 * GB + 1},
        {"reserve_vram_bytes": 16 * GB + 1},
        {"hot_pct": 95, "warm_pct": 90},
    ],
)
def test_invalid_planning_options_are_rejected(kwargs):
    with pytest.raises(ValueError):
        p.profile(telemetry(), inventory(), **kwargs)


@pytest.fixture
def json_file(tmp_path):
    """Write temporary JSON CLI inputs under pytest's temporary directory."""
    counter = 0

    def write(content):
        nonlocal counter
        counter += 1
        path = tmp_path / f"fixture_{counter}.json"
        path.write_text(content, encoding="utf-8")
        return path

    return write


def cli(source, *args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run(
        [sys.executable, "-B", str(Path(p.__file__).resolve()), str(source), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=20,
        check=False,
    )


UNIFORM = ("--layers", "1", "--experts-per-layer", "3", "--sizes-bytes", "100", "50", "25")


@pytest.mark.parametrize("format_name", ["json", "array", "jsonl"])
def test_cli_reads_json_and_jsonl_and_emits_json(json_file, format_name):
    value = models("model-a")
    content = json.dumps([value]) if format_name == "array" else json.dumps(value)
    if format_name == "jsonl":
        content += "\n" + json.dumps(value) + "\n"
    run = cli(json_file(content), *UNIFORM, "--vram-gb", "16")
    assert run.returncode == 0, run.stderr
    report = json.loads(run.stdout)
    assert report["model_id"] == "model-a"
    assert len(report["plans"]) == 1
    assert [e["activations_lower_bound"] for e in rows(report)] == [50, 40, 10]


@pytest.mark.parametrize("content", ["{bad json", "", '{"layers":[],"layers":[]}'])
def test_cli_invalid_input_returns_error_without_traceback(json_file, content):
    run = cli(json_file(content), *UNIFORM)
    assert run.returncode == 2
    assert not run.stdout
    assert run.stderr and "Traceback" not in run.stderr


def test_cli_explicit_inventory_and_model_selection(json_file):
    source = models("a", "b")
    source["data"][0]["sonder"].clear()
    inv = inventory()
    inv[0]["Q8_0"] = 301
    run = cli(
        json_file(json.dumps(source, indent=2)),
        "--model",
        "b",
        "--inventory",
        str(json_file(json.dumps(inv))),
        "--reserve-vram-bytes",
        "8",
    )
    assert run.returncode == 0, run.stderr
    report = json.loads(run.stdout)
    assert report["model_id"] == "b"
    assert rows(report)[0]["bytes"] == 301
    assert report["plans"][0]["free_bytes"]["VRAM"] == 16 * GB - 8 - 301 - 50
