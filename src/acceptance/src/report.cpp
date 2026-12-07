#include "sonder/inference/acceptance.hpp"

#include <cmath>

namespace sonder::inference::acceptance {

namespace {

json::Value text(std::string_view value) { return json::Value(std::string(value)); }

// JSON has no NaN or infinity: a non-finite or absent number is written as null.
json::Value number_or_null(const std::optional<double>& value) {
    if (!value || !std::isfinite(*value)) return json::Value(nullptr);
    return json::Value(*value);
}

json::Value int_or_null(const std::optional<std::int64_t>& value) {
    if (!value) return json::Value(nullptr);
    return json::Value(static_cast<long long>(*value));
}

json::Value integer(std::int64_t value) { return json::Value(static_cast<long long>(value)); }

json::Value string_list(const std::vector<std::string>& items) {
    json::Array out;
    for (const std::string& item : items) out.emplace_back(item);
    return json::Value(std::move(out));
}

json::Value reason_list(const std::vector<Reason>& reasons) {
    json::Array out;
    for (const Reason& r : reasons) out.emplace_back(r.str());
    return json::Value(std::move(out));
}

json::Value failed_list(const std::vector<FailedItem>& items) {
    json::Array out;
    for (const FailedItem& item : items) {
        json::Object o;
        o.set("id", item.id);
        o.set("item", item.item);
        o.set("expected", item.expected);
        o.set("got", item.got);
        out.emplace_back(std::move(o));
    }
    return json::Value(std::move(out));
}

template <class T>
json::Value optional_block(const std::optional<T>& value) {
    if (!value) return json::Value(nullptr);
    return to_json(*value);
}

}  // namespace

json::Value to_json(const SelfTestResult& result) {
    json::Object o;
    o.set("known_bad_rejected", integer(result.known_bad_rejected));
    o.set("known_bad_total", integer(result.known_bad_total));
    o.set("known_good_accepted", integer(result.known_good_accepted));
    o.set("known_good_total", integer(result.known_good_total));
    return json::Value(std::move(o));
}

json::Value to_json(const Tolerances& tolerances) {
    json::Object o;
    o.set("tau_tie", number_or_null(tolerances.tau_tie));
    o.set("top1_min", integer(tolerances.top1_min));
    o.set("top1_of", integer(tolerances.top1_of));
    o.set("kl_max", number_or_null(tolerances.kl_max));
    return json::Value(std::move(o));
}

json::Value to_json(const NeedleResult& result) {
    json::Object o;
    o.set("status", text(to_string(result.status)));
    o.set("ctx_tokens", integer(result.ctx_tokens));
    o.set("found", integer(result.found));
    o.set("finish", result.finish);
    return json::Value(std::move(o));
}

json::Value to_json(const Tier1aResult& result) {
    json::Object o;
    o.set("status", text(to_string(result.status)));
    o.set("armed_passed", integer(result.armed_passed));
    o.set("armed_total", integer(result.armed_total));
    o.set("failed", failed_list(result.failed));
    // Always-recorded items (fib_list F30 to F35): expected beside got, pass or fail.
    o.set("reported", failed_list(result.reported));
    o.set("unarmed_failed", string_list(result.unarmed_failed));
    return json::Value(std::move(o));
}

json::Value to_json(const Tier2Result& result) {
    json::Object o;
    o.set("status", text(to_string(result.status)));
    o.set("reference", result.reference);
    o.set("prompts", integer(result.prompts));
    o.set("top1", integer(result.top1));
    o.set("top1_exempt", integer(result.top1_exempt));
    o.set("kl_mean_lower_bound", number_or_null(result.kl_mean_lower_bound));
    o.set("clipped", integer(result.clipped));
    // Answers that changed against the anchor, next to KL and top-1 (recorded, not gating).
    o.set("flip_rate", number_or_null(result.flips.rate()));
    o.set("flips", integer(result.flips.flips));
    o.set("flip_total", integer(result.flips.total));
    return json::Value(std::move(o));
}

json::Value to_json(const Tier3Result& result) {
    json::Object o;
    o.set("status", text(to_string(result.status)));
    o.set("sibling_index", int_or_null(result.sibling_index));
    o.set("identical_prompts", integer(result.identical_prompts));
    o.set("near_tie_divergences", integer(result.near_tie_divergences));
    o.set("draft_accepted", integer(result.draft_accepted));
    return json::Value(std::move(o));
}

json::Value to_json(const AntiCacheResult& result) {
    json::Object o;
    o.set("status", text(to_string(result.status)));
    o.set("cached_tokens_max", integer(result.cached_tokens_max));
    o.set("prompt_count_mismatches", integer(result.prompt_count_mismatches));
    o.set("unverified", integer(result.unverified));
    return json::Value(std::move(o));
}

json::Value to_json(const DeterminismResult& result) {
    json::Object o;
    o.set("status", text(to_string(result.status)));
    o.set("class", text(to_string(result.cls)));
    o.set("aa_differing", int_or_null(result.aa_differing));
    o.set("near_tie_differences", integer(result.near_tie_differences));
    o.set("unverified", integer(result.unverified));
    o.set("declared_sources", string_list(result.declared_sources));
    return json::Value(std::move(o));
}

json::Value to_json(const RunReport& report) {
    json::Object o;
    o.set("schema", text(kReportSchema));
    o.set("mode", text(to_string(report.mode)));
    json::Object suite;
    suite.set("name", report.suite_name);
    suite.set("version", report.suite_version);
    suite.set("sha256", report.suite_sha256);
    o.set("suite", json::Value(std::move(suite)));
    o.set("grader_selftest", to_json(report.selftest));
    if (report.anchor) {
        const AnchorReport& anchor = *report.anchor;
        json::Object a;
        a.set("k", anchor.k);
        a.set("v", anchor.v);
        a.set("ctx", integer(anchor.ctx));
        a.set("armed", string_list(anchor.mask.armed));
        a.set("unarmed", string_list(anchor.mask.unarmed));
        a.set("low_power", anchor.mask.low_power);
        a.set("anchor_failed", anchor.mask.anchor_failed);
        a.set("aa_differing", int_or_null(anchor.aa_differing));
        a.set("needle", optional_block(anchor.needle));
        o.set("anchor", json::Value(std::move(a)));
    } else {
        o.set("anchor", json::Value(nullptr));
    }
    o.set("tolerances", to_json(report.tolerances));
    o.set("weight_reference", report.weight_reference ? json::Value(*report.weight_reference) : json::Value(nullptr));
    return json::Value(std::move(o));
}

json::Value to_json(const CandidateResult& candidate) {
    json::Object o;
    o.set("status", text(to_string(candidate.status)));
    o.set("reasons", reason_list(candidate.reasons));
    o.set("tier0", text(to_string(candidate.tier0)));
    o.set("tier1a", optional_block(candidate.tier1a));
    o.set("tier1b", optional_block(candidate.tier1b));
    o.set("tier2", optional_block(candidate.tier2));
    o.set("tier3", optional_block(candidate.tier3));
    o.set("anti_cache", to_json(candidate.anti_cache));
    o.set("determinism", to_json(candidate.determinism));
    if (!candidate.fingerprint.empty()) o.set("fingerprint", candidate.fingerprint);
    return json::Value(std::move(o));
}

json::Value standalone_report(const RunReport& report, const std::vector<CandidateResult>& candidates) {
    json::Value doc = to_json(report);
    json::Array rows;
    for (const CandidateResult& candidate : candidates) rows.push_back(to_json(candidate));
    doc.object().set("candidates", json::Value(std::move(rows)));
    return doc;
}

}  // namespace sonder::inference::acceptance
