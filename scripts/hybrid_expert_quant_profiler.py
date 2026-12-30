"""Offline expert placement from saved sonder-infer /v1/models responses.

Inputs are JSON metadata only. Sizes are padded, resident bytes supplied by
the caller. No model, inference framework or device access is needed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

GB = 1_000_000_000
FORMATS = ("Q8_0", "Q4_K_M", "PQ2")
TIERS = ("hot", "warm", "cold")
LOCATIONS = (("VRAM",), ("VRAM", "DDR5"), ("DDR5", "NVMe"))
SCHEMA = "sonder.inference.moe_routing_telemetry/1"
Key = tuple[int, int]


class ProfileError(ValueError):
    """The supplied metadata or options cannot support a placement plan."""


def _uint(value, name: str, maximum: int = 2**64 - 1) -> int:
    if type(value) is not int or not 0 <= value <= maximum:
        raise ProfileError(f"{name} must be an integer in [0, {maximum}]")
    return value


def _object(value, name: str) -> dict:
    if not isinstance(value, dict):
        raise ProfileError(f"{name} must be an object")
    return value


def _array(value, name: str) -> list:
    if not isinstance(value, list):
        raise ProfileError(f"{name} must be an array")
    return value


def _sizes(values) -> tuple[int, int, int]:
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise ProfileError("supply Q8_0, Q4_K_M and PQ2 sizes in bytes")
    q8, q4, pq = (_uint(n, fmt) for n, fmt in zip(values, FORMATS))
    if not q8 >= q4 >= pq > 0:
        raise ProfileError("expert sizes must satisfy Q8_0 >= Q4_K_M >= PQ2 > 0")
    return q8, q4, pq


def uniform_inventory(layers: int, experts_per_layer: int, sizes_bytes) -> list[dict]:
    """Build a zero-based rectangular inventory. Use explicit rows for sparse IDs."""
    count = _uint(layers, "layers") * _uint(experts_per_layer, "experts_per_layer")
    if not 1 <= count <= 1_000_000:
        raise ProfileError("uniform inventory must contain 1 to 1,000,000 experts")
    costs = dict(zip(FORMATS, _sizes(sizes_bytes)))
    return [
        dict(layer_id=layer, expert_id=expert, **costs)
        for layer in range(layers)
        for expert in range(experts_per_layer)
    ]


def _inventory(rows: list[dict]) -> dict[Key, tuple[int, int, int]]:
    costs = {}
    for row in _array(rows, "inventory"):
        _object(row, "inventory row")
        key = (
            _uint(row.get("layer_id"), "layer_id", 2**32 - 1),
            _uint(row.get("expert_id"), "expert_id", 2**32 - 1),
        )
        if key in costs:
            raise ProfileError(f"duplicate inventory expert {key}")
        costs[key] = _sizes([row.get(fmt) for fmt in FORMATS])
    if not costs:
        raise ProfileError("inventory cannot be empty")
    return costs


def _select(record: dict, model_id: str | None, warnings: set[str]):
    """Select exactly one model. Shared backend diagnostics must never be summed."""
    _object(record, "snapshot")
    if "data" in record:
        entries = _array(record["data"], "data")
        if len(entries) > 1:
            warnings.add("Backend telemetry may be shared across the listed models.")
        matches = [
            m for m in entries if model_id is None or _object(m, "model").get("id") == model_id
        ]
        if len(matches) != 1:
            raise ProfileError("expected exactly one model match in data, use --model ID")
        record = _object(matches[0], "model")
        if "id" not in record:
            raise ProfileError("missing model id in data")
    identity = record.get("id")
    if "id" in record and (not isinstance(identity, str) or not identity.strip()):
        raise ProfileError("invalid model id")
    if model_id is not None and identity != model_id:
        raise ProfileError("snapshot does not identify the requested model")

    # The first path is the SI /v1/models wire shape. Also accept extracted logs.
    paths = (
        ("sonder", "runtime", "diagnostics"),
        ("runtime", "diagnostics"),
        ("sonder",),
        ("diagnostics",),
        (),
    )
    candidates = []
    for path in paths:
        node = record
        for field in path:
            node = node.get(field) if isinstance(node, dict) else None
        if isinstance(node, dict) and "moe_routing_telemetry" in node:
            candidates.append(node["moe_routing_telemetry"])
    if "layers" in record:
        candidates.append(record)
    if len(candidates) != 1:
        raise ProfileError("expected one moe_routing_telemetry object")
    telemetry = _object(candidates[0], "moe_routing_telemetry")
    if telemetry.get("schema", SCHEMA) != SCHEMA:
        raise ProfileError("unsupported moe_routing_telemetry schema")
    return identity, telemetry


@dataclass
class _Sample:
    # SI estimates include inherited counts from evicted Space-Saving slots.
    estimates: dict[Key, int]
    lower: dict[Key, int]
    layer_totals: dict[int, int]
    total: int | None


def _sample(tel: dict, costs: dict, widths: Counter, warnings: set[str]) -> _Sample:
    layers = _array(tel.get("layers"), "layers")
    for field in ("offload_active", "truncated"):
        if field in tel and type(tel[field]) is not bool:
            raise ProfileError(f"{field} must be a boolean")
    if tel.get("offload_active") is False:
        warnings.add("Offload recording was inactive in at least one snapshot.")
    omitted_layers = _uint(tel.get("omitted_layers", 0), "omitted_layers")
    omitted_experts = _uint(tel.get("omitted_experts", 0), "omitted_experts")
    dropped = _uint(tel.get("dropped_layer_observations", 0), "dropped_layer_observations")
    if tel.get("truncated") or omitted_layers or omitted_experts or dropped:
        warnings.add("Telemetry was truncated or dropped observations.")
    tracked = _uint(tel.get("tracked_layers", len(layers)), "tracked_layers")
    if tracked < len(layers):
        raise ProfileError("tracked_layers is smaller than the supplied layer list")
    if tracked > len(layers):
        warnings.add("Some tracked layers are absent from this log.")
    if max(tracked, len(layers) + omitted_layers) > len(widths):
        raise ProfileError("inventory cannot cover the reported layer count")

    estimates, lower, layer_totals = {}, {}, {}
    seen_layers = set()
    subtotal = 0
    for layer in layers:
        _object(layer, "layer")
        lid = _uint(layer.get("layer_id"), "layer_id", 2**32 - 1)
        if lid in seen_layers:
            raise ProfileError(f"duplicate layer_id {lid}")
        if lid not in widths:
            raise ProfileError(f"layer {lid} missing from inventory")
        seen_layers.add(lid)
        experts = _array(layer.get("top_experts"), "top_experts")
        slots = _uint(layer.get("tracked_experts", len(experts)), "tracked_experts")
        if slots < len(experts):
            raise ProfileError("tracked_experts is smaller than the supplied expert list")
        if slots > widths[lid]:
            raise ProfileError(f"inventory too small for layer {lid}")
        if slots > len(experts):
            warnings.add("Top-K reporting excluded tracked experts.")
        if _uint(layer.get("table_evictions", 0), "table_evictions"):
            warnings.add("Routing counters had table evictions.")
        reported = 0
        for expert in experts:
            _object(expert, "expert")
            key = (lid, _uint(expert.get("expert_id"), "expert_id", 2**32 - 1))
            if key not in costs:
                raise ProfileError(f"expert {key} missing from inventory")
            if key in estimates:
                raise ProfileError(f"duplicate expert {key}")
            count = _uint(expert.get("activations"), "activations")
            error = _uint(expert.get("overestimate_error", 0), "overestimate_error", count)
            if error:
                warnings.add("Ranking uses lower bounds after subtracting overestimate_error.")
            estimates[key] = count
            lower[key] = count - error
            reported += count
        if "total_routes" in layer:
            total = _uint(layer["total_routes"], "layer total_routes")
            if total < reported:
                raise ProfileError(f"activations exceed total_routes for layer {lid}")
            layer_totals[lid] = total
            if reported < total:
                warnings.add("Top-K counts do not cover all layer routes.")
            reported = total
        subtotal += reported
    if len(estimates) + omitted_experts > len(costs):
        raise ProfileError("inventory cannot cover the reported expert count")
    total = _uint(tel["total_routes"], "total_routes") if "total_routes" in tel else None
    if total is not None and total < subtotal:
        raise ProfileError("layer routes exceed snapshot total_routes")
    return _Sample(estimates, lower, layer_totals, total)


def _aggregate(snapshots, costs, model_id, mode):
    if mode not in ("cumulative", "interval"):
        raise ProfileError("mode must be cumulative or interval")
    if model_id is not None and (not isinstance(model_id, str) or not model_id.strip()):
        raise ProfileError("model_id must be a nonempty string")
    if isinstance(snapshots, dict):
        snapshots = [snapshots]
    if not isinstance(snapshots, Iterable):
        raise ProfileError("expected a snapshot or an iterable of snapshots")
    widths = Counter(layer for layer, _ in costs)
    warnings = set()
    counts, estimates, layer_totals = {}, {}, {}
    layer_mass = Counter()
    identity = None
    reported = 0
    last_total = 0
    n = 0
    for n, record in enumerate(snapshots, 1):
        current, tel = _select(record, model_id, warnings)
        if n > 1 and current != identity:
            raise ProfileError("cannot mix different model identities")
        identity = current
        sample = _sample(tel, costs, widths, warnings)
        if mode == "interval":
            for key, value in sample.lower.items():
                counts[key] = counts.get(key, 0) + value
            reported = (
                reported + sample.total
                if reported is not None and sample.total is not None
                else None
            )
            continue

        # A missing top-K slot says nothing about its earlier count. Retain
        # the strongest lower bound even if an eviction increases its error.
        if (
            (sample.total is not None and sample.total < last_total)
            or any(v < layer_totals.get(k, 0) for k, v in sample.layer_totals.items())
            or any(v < estimates.get(k, 0) for k, v in sample.estimates.items())
        ):
            raise ProfileError("cumulative counters decreased, split resets or check log order")
        estimates.update(sample.estimates)
        layer_totals.update(sample.layer_totals)
        for key, value in sample.lower.items():
            old = counts.get(key, 0)
            counts[key] = max(old, value)
            layer_mass[key[0]] += counts[key] - old
        if any(layer_mass[lid] > total for lid, total in sample.layer_totals.items()):
            raise ProfileError("combined lower bounds exceed layer total_routes")
        reported = sample.total
        if reported is not None:
            if sum(layer_mass.values()) > reported:
                raise ProfileError("combined lower bounds exceed total_routes")
            last_total = reported
    mass = sum(counts.values())
    if not mass:
        raise ProfileError("no positive activation evidence in telemetry")
    if reported is not None and mass < reported:
        warnings.add("Some routes cannot be attributed to a reported expert.")
    if len(counts) < len(costs):
        warnings.add("Unobserved experts are provisionally cold. Their frequency is unknown.")
    metadata = {
        "model_id": identity,
        "mode": mode,
        "snapshots": n,
        "warnings": sorted(warnings),
        "inventory_experts": len(costs),
        "observed_experts": len(counts),
        "activations_lower_bound": mass,
        "reported_total_routes": reported,
        "route_coverage_lower_bound": mass / reported if reported else None,
    }
    return counts, metadata


def _rank(costs, counts, hot_pct, warm_pct):
    """Include the expert crossing a target in the prefix it completes."""
    mass = sum(counts.values())
    prefix = 0
    for key in sorted(costs, key=lambda k: (-counts.get(k, 0), k)):
        if prefix * 100 < mass * hot_pct:
            tier = 0
        elif prefix * 100 < mass * warm_pct:
            tier = 1
        else:
            tier = 2
        frequency = counts.get(key, 0)
        yield key, frequency, tier
        prefix += frequency


def _fit(sizes, requested, free):
    # Try placements at the requested precision before reducing precision.
    # NVMe is backing storage with no specified capacity limit.
    for index in range(requested, len(TIERS)):
        for place in LOCATIONS[index]:
            if place == "NVMe" or sizes[index] <= free[place]:
                return index, place, sizes[index]
    raise RuntimeError("missing PQ2 backing placement")


def _plan(ranking, costs, counts, vram_gb, reserved):
    budget = {"VRAM": vram_gb * GB, "DDR5": 54 * GB}
    free = {place: limit - reserved[place] for place, limit in budget.items()}
    used = dict.fromkeys(("VRAM", "DDR5", "NVMe"), 0)
    tier_counts = dict.fromkeys(TIERS, 0)
    routes = dict.fromkeys(used, 0)
    ranked_mass = sum(counts.values())
    assignments = []
    demotions = 0
    for key, frequency, requested in ranking:
        chosen, place, size = _fit(costs[key], requested, free)
        if place in free:
            free[place] -= size
        used[place] += size
        routes[place] += frequency
        tier_counts[TIERS[chosen]] += 1
        demotions += chosen != requested
        assignments.append(
            {
                "layer_id": key[0],
                "expert_id": key[1],
                "observed": key in counts,
                "activations_lower_bound": frequency,
                "share_of_ranked_mass": frequency / ranked_mass if key in counts else None,
                "requested_tier": TIERS[requested],
                "tier": TIERS[chosen],
                "quant": FORMATS[chosen],
                "placement": place,
                "bytes": size,
            }
        )
    return {
        "vram_gb": vram_gb,
        "budget_bytes": budget,
        "reserved_bytes": reserved.copy(),
        "used_bytes": used,
        "free_bytes": free,
        "tier_counts": tier_counts,
        "demoted_experts": demotions,
        "activations_lower_bound_by_placement": routes,
        "assignments": assignments,
    }


def profile(
    snapshots,
    inventory,
    *,
    model_id=None,
    mode="cumulative",
    vram_gb=(16, 32),
    reserve_vram_bytes=0,
    reserve_ram_bytes=0,
    hot_pct=50,
    warm_pct=90,
) -> dict:
    """Plan both capacities independently from one snapshot or an ordered iterable.

    inventory is a complete list of rows keyed by layer_id and expert_id with
    Q8_0, Q4_K_M and PQ2 byte counts. All sizes and reserves use integer bytes.
    Percentages target cumulative mass of observed activation lower bounds.
    """
    if type(vram_gb) is int:
        vram_gb = (vram_gb,)
    if (
        not isinstance(vram_gb, (list, tuple))
        or not vram_gb
        or any(type(g) is not int or g not in (16, 32) for g in vram_gb)
        or len(set(vram_gb)) != len(vram_gb)
    ):
        raise ProfileError("vram_gb must select 16, 32 or both exactly once")
    reserved = {
        "VRAM": _uint(reserve_vram_bytes, "reserve_vram_bytes", min(vram_gb) * GB),
        "DDR5": _uint(reserve_ram_bytes, "reserve_ram_bytes", 54 * GB),
    }
    if not 0 < _uint(hot_pct, "hot_pct", 100) < _uint(warm_pct, "warm_pct", 100):
        raise ProfileError("require 0 < hot_pct < warm_pct <= 100")

    costs = _inventory(inventory)
    counts, report = _aggregate(snapshots, costs, model_id, mode)
    ranking = list(_rank(costs, counts, hot_pct, warm_pct))
    report["hot_pct"] = hot_pct
    report["warm_pct"] = warm_pct
    report["plans"] = [_plan(ranking, costs, counts, gb, reserved) for gb in vram_gb]
    return report


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ProfileError(f"duplicate JSON field {key!r}")
        obj[key] = value
    return obj


def _open_text(path: Path):
    if path.suffix.lower() in (".pt", ".gguf", ".safetensors"):
        raise ProfileError("expected a JSON metadata file")
    return path.open(encoding="utf-8-sig")


def _snapshots(path: Path):
    """Stream JSONL polls, with support for a pretty JSON object or array."""
    with _open_text(path) as stream:
        first = next((line for line in stream if line.strip()), "")
        if not first:
            raise ProfileError("empty telemetry log")
        try:
            value = json.loads(first, object_pairs_hook=_unique_object)
        except json.JSONDecodeError:
            value = json.loads(first + stream.read(), object_pairs_hook=_unique_object)
        if isinstance(value, list):
            yield from value
        else:
            yield value
        for line in stream:
            if line.strip():
                yield json.loads(line, object_pairs_hook=_unique_object)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("log", type=Path, help="JSON snapshot, array or chronological JSONL")
    parser.add_argument("--model", help="exact data[].id, required for multi-model logs")
    parser.add_argument(
        "--mode",
        choices=("cumulative", "interval"),
        default="cumulative",
        help="use interval only for independent windows",
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--inventory", type=Path, help="complete JSON array of expert size rows")
    inputs.add_argument(
        "--sizes-bytes",
        nargs=3,
        type=int,
        metavar=FORMATS,
        help="padded bytes per expert for a uniform inventory",
    )
    parser.add_argument("--layers", type=int, help="zero-based layer count for --sizes-bytes")
    parser.add_argument("--experts-per-layer", type=int, help="zero-based experts per layer")
    parser.add_argument(
        "--vram-gb",
        choices=("16", "32", "both"),
        default="both",
        help="decimal GB, with 54 GB DDR5 in each plan",
    )
    parser.add_argument("--reserve-vram-bytes", type=int, default=0)
    parser.add_argument("--reserve-ram-bytes", type=int, default=0)
    parser.add_argument("--hot-pct", type=int, default=50, help="hot mass target (default 50)")
    parser.add_argument("--warm-pct", type=int, default=90, help="hot + warm target (default 90)")
    args = parser.parse_args(argv)
    try:
        if args.inventory is not None:
            if args.layers is not None or args.experts_per_layer is not None:
                parser.error("use --layers and --experts-per-layer only with --sizes-bytes")
            with _open_text(args.inventory) as stream:
                inventory = json.load(stream, object_pairs_hook=_unique_object)
        else:
            if args.layers is None or args.experts_per_layer is None:
                parser.error("--sizes-bytes requires --layers and --experts-per-layer")
            inventory = uniform_inventory(args.layers, args.experts_per_layer, args.sizes_bytes)
        report = profile(
            _snapshots(args.log),
            inventory,
            model_id=args.model,
            mode=args.mode,
            vram_gb=(16, 32) if args.vram_gb == "both" else (int(args.vram_gb),),
            reserve_vram_bytes=args.reserve_vram_bytes,
            reserve_ram_bytes=args.reserve_ram_bytes,
            hot_pct=args.hot_pct,
            warm_pct=args.warm_pct,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    json.dump(report, sys.stdout, indent=2, allow_nan=False)
    print()


if __name__ == "__main__":
    main()
