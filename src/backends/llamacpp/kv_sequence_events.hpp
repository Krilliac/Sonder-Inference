// JSON form and bus emission of the kv.sequence.usage event (docs/TELEMETRY.md,
// "Native KV cache events"). Adapter side: kv_telemetry.hpp stays JSON-free.
//
// Attribute allowlist (nothing else is ever emitted; no session key, no tokens):
//   top level: scope, backend, model_id, model, observed_ms, n_ctx, n_ctx_seq, n_seq,
//              kv_unified, shared_possible, delivery, sequences, sequences_truncated
//   per entry: seq_id, state, cells, pos_min, pos_max, request_id, last_request_id, idle_ms
#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

#include "kv_telemetry.hpp"
#include "sonder/inference/json.hpp"
#include "sonder/inference/telemetry.hpp"

namespace sonder::backends::llamacpp {

inline std::int64_t KvSeqToI64(std::uint64_t v) noexcept {
    constexpr auto kMax = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    return static_cast<std::int64_t>(v < kMax ? v : kMax);
}

inline const char* KvSeqStateName(KvSeqState s) noexcept {
    switch (s) {
        case KvSeqState::kActive: return "active";
        case KvSeqState::kIdle: return "idle";
        case KvSeqState::kEmpty: return "empty";
    }
    return "empty";
}

// `backend` is left out when empty (the engine sampler adds it on the batched path).
inline sonder::inference::json::Object BuildKvSequenceUsageAttributes(const KvSequenceSnapshot& snap,
                                                                      std::uint64_t model_id,
                                                                      std::string_view model,
                                                                      std::string_view backend) {
    namespace json = sonder::inference::json;
    json::Array seqs;
    seqs.reserve(snap.sequences.size());
    for (const auto& e : snap.sequences) {
        json::Object o{{"seq_id", e.seq_id}, {"state", std::string(KvSeqStateName(e.state))},
                       {"cells", KvSeqToI64(e.cells)}};
        if (e.pos_min) o.set("pos_min", *e.pos_min);
        if (e.pos_max) o.set("pos_max", *e.pos_max);
        if (!e.request_id.empty()) o.set("request_id", e.request_id);
        if (!e.last_request_id.empty()) o.set("last_request_id", e.last_request_id);
        if (e.idle_ms) o.set("idle_ms", KvSeqToI64(*e.idle_ms));
        seqs.emplace_back(std::move(o));
    }
    json::Object attrs{{"scope", std::string("physical")},
                       {"model_id", KvSeqToI64(model_id)},
                       {"observed_ms", KvSeqToI64(snap.observed_ms)},
                       {"n_ctx", KvSeqToI64(snap.n_ctx)},
                       {"n_ctx_seq", KvSeqToI64(snap.n_ctx_seq)},
                       {"n_seq", static_cast<std::int64_t>(snap.n_seq)},
                       {"kv_unified", snap.kv_unified},
                       {"shared_possible", snap.shared_possible},
                       {"delivery", snap.delivery},
                       {"sequences", std::move(seqs)}};
    if (snap.sequences_truncated) attrs.set("sequences_truncated", true);
    if (!backend.empty()) attrs.set("backend", std::string(backend));
    if (!model.empty()) attrs.set("model", std::string(model));
    return attrs;
}

// Non-blocking enqueue onto `bus` at standard level. False when the bus filtered
// the event (level below standard, no sink) or its bounded queue dropped it.
inline bool EmitKvSequenceUsage(sonder::inference::TelemetryBus& bus,
                                const sonder::inference::TelemetryContext& context,
                                const KvSequenceSnapshot& snap, std::uint64_t model_id,
                                std::string_view model, std::string_view backend) {
    using sonder::inference::TelemetryLevel;
    if (!bus.enabled(TelemetryLevel::standard)) return false;
    return bus.emit("kv.sequence.usage", context, BuildKvSequenceUsageAttributes(snap, model_id, model, backend),
                    TelemetryLevel::standard);
}

}  // namespace sonder::backends::llamacpp
