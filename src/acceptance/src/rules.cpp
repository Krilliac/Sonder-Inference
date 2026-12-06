#include "sonder/inference/acceptance.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>

#include "internal.hpp"

namespace sonder::inference::acceptance {

namespace {

using detail::make_reason;

const ProbeGrade* find_grade(const std::vector<ProbeGrade>& grades, std::string_view id) {
    for (const ProbeGrade& grade : grades) {
        if (grade.id == id) return &grade;
    }
    return nullptr;
}

bool usable_margin(const std::optional<double>& margin, double tau_tie) {
    return margin.has_value() && std::isfinite(*margin) && *margin >= 0.0 && *margin < tau_tie;
}

bool finite_topk(const TopK& topk) {
    return !topk.empty() &&
           std::all_of(topk.begin(), topk.end(), [](const TokenProb& t) { return std::isfinite(t.logprob); });
}

const TokenProb* find_token(const TopK& topk, std::int32_t id) {
    for (const TokenProb& t : topk) {
        if (t.id == id) return &t;
    }
    return nullptr;
}

}  // namespace

// ---------------------------------------------------------------------------
// Anti-cache
// ---------------------------------------------------------------------------

AntiCacheResult judge_anti_cache(const std::vector<AntiCacheSample>& samples, std::int64_t tolerance) {
    AntiCacheResult result;
    for (const AntiCacheSample& sample : samples) {
        if (sample.cached_tokens) {
            result.cached_tokens_max = std::max(result.cached_tokens_max, *sample.cached_tokens);
            if (*sample.cached_tokens != 0) result.reasons.push_back(make_reason(reason::cached_tokens, sample.probe));
        }
        bool compared = false;
        bool mismatch = false;
        if (sample.prompt_tokens) {
            const std::int64_t reported = *sample.prompt_tokens;
            if (sample.expected_prompt_tokens) {
                compared = true;
                mismatch = mismatch || reported < *sample.expected_prompt_tokens ||
                           reported > *sample.expected_prompt_tokens + tolerance;
            }
            if (sample.prompt_tokens_lower_bound) {
                compared = true;
                mismatch = mismatch || reported < *sample.prompt_tokens_lower_bound;
            }
            if (sample.first_pass_prompt_tokens) {
                compared = true;
                mismatch = mismatch || reported != *sample.first_pass_prompt_tokens;
            }
        }
        if (mismatch) {
            ++result.prompt_count_mismatches;
            result.reasons.push_back(make_reason(reason::prompt_count_mismatch, sample.probe));
        }
        if (!sample.cached_tokens || !sample.prompt_tokens || !compared) ++result.unverified;
    }
    if (!result.reasons.empty()) {
        result.status = TierStatus::fail;
    } else if (samples.empty() || result.unverified > 0) {
        result.status = TierStatus::unchecked;
    } else {
        result.status = TierStatus::pass;
    }
    return result;
}

// ---------------------------------------------------------------------------
// Anchor mask and tier 1a
// ---------------------------------------------------------------------------

bool AnchorMask::is_armed(std::string_view id) const noexcept {
    return std::find(armed.begin(), armed.end(), id) != armed.end();
}

AnchorMask build_mask(const Suite& suite, const std::vector<ProbeGrade>& pass1, const std::vector<ProbeGrade>& pass2) {
    AnchorMask mask;
    std::size_t gradable = 0;
    for (const Probe& probe : suite.probes) {
        if (probe.grader.kind == GraderKind::python_code) continue;
        ++gradable;
        const ProbeGrade* first = find_grade(pass1, probe.id);
        const ProbeGrade* second = find_grade(pass2, probe.id);
        if (first == nullptr || second == nullptr) {
            mask.anchor_failed = true;
            mask.reasons.push_back(make_reason(reason::anchor_failed, probe.id, "missing"));
            mask.unarmed.push_back(probe.id);
            continue;
        }
        for (const ProbeGrade* grade : {first, second}) {
            if (grade->protocol_ok) continue;
            mask.anchor_failed = true;
            const std::string_view why = grade->reasons.empty() ? std::string_view("protocol") : grade->reasons.front().code;
            mask.reasons.push_back(make_reason(reason::anchor_failed, probe.id, why));
            break;
        }
        if (first->status == TierStatus::unsupported || second->status == TierStatus::unsupported) continue;
        if (is_pass(first->status) && is_pass(second->status)) {
            mask.armed.push_back(probe.id);
        } else {
            mask.unarmed.push_back(probe.id);
        }
    }
    if (gradable == 0) {
        mask.anchor_failed = true;
        mask.reasons.push_back(make_reason(reason::anchor_failed, {}, "no_probes"));
    }
    const bool core_armed = suite.power.core.empty() ||
                            std::any_of(suite.power.core.begin(), suite.power.core.end(),
                                        [&](const std::string& id) { return mask.is_armed(id); });
    mask.low_power = mask.armed.empty() || static_cast<std::int64_t>(mask.armed.size()) < suite.power.min_armed ||
                     !core_armed;
    if (mask.low_power) mask.reasons.push_back(make_reason(reason::low_power));
    return mask;
}

Tier1aResult judge_tier1a(const AnchorMask& mask, const std::vector<ProbeGrade>& candidate) {
    Tier1aResult result;
    result.armed_total = static_cast<std::int64_t>(mask.armed.size());
    for (const ProbeGrade& grade : candidate) {
        // Always-recorded items (fib_list F30 to F35) go to the report whatever the mask and the outcome.
        result.reported.insert(result.reported.end(), grade.reported.begin(), grade.reported.end());
        if (!grade.protocol_ok) {
            // Truncated, malformed or tier-0 responses fail whatever the mask says.
            result.reasons.insert(result.reasons.end(), grade.reasons.begin(), grade.reasons.end());
            continue;
        }
        if (mask.is_armed(grade.id)) {
            if (is_pass(grade.status)) {
                ++result.armed_passed;
            } else {
                result.reasons.insert(result.reasons.end(), grade.reasons.begin(), grade.reasons.end());
                result.failed.insert(result.failed.end(), grade.failed.begin(), grade.failed.end());
            }
        } else if (is_fail(grade.status)) {
            result.unarmed_failed.push_back(grade.id);
        }
    }
    const bool missing = std::any_of(mask.armed.begin(), mask.armed.end(),
                                     [&](const std::string& id) { return find_grade(candidate, id) == nullptr; });
    if (!result.reasons.empty()) {
        result.status = TierStatus::fail;
    } else if (candidate.empty() || missing) {
        result.status = TierStatus::invalid;
    } else {
        // With nothing armed this is a pass with no power; build_mask sets
        // low_power in that case, and decide() then requires tier 2.
        result.status = TierStatus::pass;
    }
    return result;
}

// ---------------------------------------------------------------------------
// Tolerances and tier 2
// ---------------------------------------------------------------------------

Tolerances default_tolerances(ReferenceKind kind) noexcept {
    Tolerances t;
    if (kind == ReferenceKind::r_w) {
        t.top1_min = 27;
        t.kl_max = 0.05;
    }
    return t;
}

KlResult bucketed_kl(const TopK& reference, const TopK& candidate) {
    KlResult result;
    if (!finite_topk(reference) || !finite_topk(candidate)) {
        result.finite = false;
        return result;
    }
    double candidate_floor = candidate.front().logprob;  // smallest listed log-probability
    for (const TokenProb& t : candidate) candidate_floor = std::min(candidate_floor, t.logprob);

    double kl = 0.0;
    double reference_mass = 0.0;
    double candidate_found_mass = 0.0;
    std::set<std::int32_t> seen;
    for (const TokenProb& ref : reference) {
        if (!seen.insert(ref.id).second) continue;  // a repeated id carries no second outcome
        const double p = std::exp(ref.logprob);
        reference_mass += p;
        double log_q = candidate_floor;
        if (const TokenProb* match = find_token(candidate, ref.id)) {
            log_q = match->logprob;
            candidate_found_mass += std::exp(log_q);
        } else {
            result.clipped = true;
        }
        if (p > 0.0) kl += p * (ref.logprob - log_q);
    }
    const double p_tail = 1.0 - reference_mass;
    if (p_tail > 0.0) {
        // Upper bound on the candidate's tail: everything not found. Floored so
        // rounding in a saturated candidate cannot produce an infinite term.
        const double q_tail = std::max(1.0 - candidate_found_mass, 1e-9);
        kl += p_tail * (std::log(p_tail) - std::log(q_tail));
    }
    if (!std::isfinite(kl)) {
        result.finite = false;
        return result;
    }
    result.kl = std::max(kl, 0.0);
    return result;
}

Top1Result compare_top1(const TopK& reference, const TopK& candidate, double tau_tie) {
    Top1Result result;
    if (!finite_topk(reference) || !finite_topk(candidate)) return result;
    const auto by_logprob = [](const TokenProb& a, const TokenProb& b) { return a.logprob < b.logprob; };
    const auto ref_top = std::max_element(reference.begin(), reference.end(), by_logprob);
    const auto cand_top = std::max_element(candidate.begin(), candidate.end(), by_logprob);
    result.agree = ref_top->id == cand_top->id;
    if (!result.agree && reference.size() >= 2) {
        double second = -HUGE_VAL;
        for (auto it = reference.begin(); it != reference.end(); ++it) {
            if (it != ref_top) second = std::max(second, it->logprob);
        }
        result.exempt = usable_margin(ref_top->logprob - second, tau_tie);
    }
    return result;
}

std::optional<double> FlipCount::rate() const {
    if (total <= 0) return std::nullopt;
    return static_cast<double>(flips) / static_cast<double>(total);
}

FlipCount count_flips(const std::vector<ProbeGrade>& anchor, const std::vector<ProbeGrade>& candidate) {
    FlipCount count;
    const auto judged = [](const ProbeGrade& g) { return is_pass(g.status) || is_fail(g.status); };
    for (const ProbeGrade& a : anchor) {
        const ProbeGrade* c = find_grade(candidate, a.id);
        if (c == nullptr || !judged(a) || !judged(*c)) continue;
        ++count.total;
        if (a.status != c->status || a.answer != c->answer) ++count.flips;
    }
    return count;
}

Tier2Result judge_tier2(ReferenceKind kind, const std::vector<Tier2Sample>& samples, const Tolerances& tolerances,
                        FlipCount flips) {
    Tier2Result result;
    result.reference = std::string(to_string(kind));
    result.flips = flips;
    result.prompts = static_cast<std::int64_t>(samples.size());
    if (samples.empty()) {
        result.status = TierStatus::no_reference;
        return result;
    }
    if (result.prompts != tolerances.top1_of) {
        result.status = TierStatus::invalid;
        result.reasons.push_back(make_reason(reason::tier2_invalid, {}, "prompt_count"));
        return result;
    }
    double kl_sum = 0.0;
    bool finite = true;
    for (const Tier2Sample& sample : samples) {
        const KlResult kl = bucketed_kl(sample.reference, sample.candidate);
        if (!kl.finite) {
            finite = false;
            continue;
        }
        kl_sum += kl.kl;
        if (kl.clipped) ++result.clipped;
        const Top1Result top1 = compare_top1(sample.reference, sample.candidate, tolerances.tau_tie);
        if (top1.agree) {
            ++result.top1;
        } else if (top1.exempt) {
            ++result.top1_exempt;
        }
    }
    if (!finite) {
        result.status = TierStatus::fail;
        result.reasons.push_back(make_reason(reason::non_finite));
        return result;
    }
    result.kl_mean_lower_bound = kl_sum / static_cast<double>(samples.size());
    if (*result.kl_mean_lower_bound > tolerances.kl_max) result.reasons.push_back(make_reason(reason::kl_exceeded));
    if (result.top1 + result.top1_exempt < tolerances.top1_min) result.reasons.push_back(make_reason(reason::top1_below));
    result.status = result.reasons.empty() ? TierStatus::pass : TierStatus::fail;
    return result;
}

// ---------------------------------------------------------------------------
// Tier 3
// ---------------------------------------------------------------------------

Divergence compare_tokens(const std::vector<std::int32_t>& baseline,
                          const std::vector<std::optional<double>>& baseline_margins,
                          const std::vector<std::int32_t>& other, double tau_tie) {
    Divergence result;
    const std::size_t common = std::min(baseline.size(), other.size());
    std::size_t at = 0;
    while (at < common && baseline[at] == other[at]) ++at;
    if (at == baseline.size() && at == other.size()) return result;  // identical
    result.position = at;
    // Past the baseline's last token the only margin that can exist is the
    // optional stop-decision entry; without it the margin is unknown.
    if (at < baseline_margins.size()) result.margin = baseline_margins[at];
    const bool near_tie = usable_margin(result.margin, tau_tie);
    result.kind = near_tie ? DivergenceKind::near_tie : DivergenceKind::divergent;
    return result;
}

Tier3Result judge_tier3(const Tier3Input& input, double tau_tie) {
    Tier3Result result;
    result.sibling_index = input.sibling_index;
    result.draft_accepted = input.draft_accepted;

    bool incomplete = input.prompts.empty() || input.baseline_1a.empty() ||
                      input.baseline_1a.size() != input.speculative_1a.size();
    for (const ProbeGrade& base : input.baseline_1a) {
        const ProbeGrade* spec = find_grade(input.speculative_1a, base.id);
        if (spec == nullptr) {
            incomplete = true;
            continue;
        }
        // The graded result must be the same in both arms. No tolerance.
        if (base.status != spec->status) result.reasons.push_back(make_reason(reason::spec_changes_answer, base.id));
    }
    for (std::size_t i = 0; i < input.prompts.size(); ++i) {
        const SpecPromptPair& pair = input.prompts[i];
        const Divergence d = compare_tokens(pair.baseline_tokens, pair.baseline_margins, pair.speculative_tokens, tau_tie);
        switch (d.kind) {
            case DivergenceKind::identical: ++result.identical_prompts; break;
            case DivergenceKind::near_tie: ++result.near_tie_divergences; break;
            case DivergenceKind::divergent:
                result.reasons.push_back(make_reason(reason::spec_divergence, {}, "prompt" + std::to_string(i)));
                break;
        }
    }
    if (!result.reasons.empty()) {
        result.status = TierStatus::fail;
    } else if (incomplete) {
        result.status = TierStatus::invalid;
        result.reasons.push_back(make_reason(reason::tier3_invalid));
    } else if (input.draft_accepted <= 0) {
        // Speculation was never exercised: identical output proves nothing.
        result.status = TierStatus::not_exercised;
        result.reasons.push_back(make_reason(reason::not_exercised));
    } else {
        result.status = TierStatus::pass;
    }
    return result;
}

// ---------------------------------------------------------------------------
// Determinism
// ---------------------------------------------------------------------------

DeterminismResult judge_determinism(const TwoPass& passes, const AnchorMask& mask,
                                    const std::vector<std::string>& declared_sources, double tau_tie) {
    DeterminismResult result;
    result.declared_sources = declared_sources;
    result.cls = declared_sources.empty() ? DeterminismClass::strict : DeterminismClass::tolerant;
    const std::size_t n = passes.ids.size();
    const auto absent_or_full = [n](std::size_t size) { return size == 0 || size == n; };
    if (n == 0 || passes.text1.size() != n || passes.text2.size() != n || passes.grades1.size() != n ||
        passes.grades2.size() != n || !absent_or_full(passes.tokens1.size()) || !absent_or_full(passes.tokens2.size()) ||
        !absent_or_full(passes.margins1.size())) {
        result.status = TierStatus::invalid;
        return result;
    }
    const bool tolerant = result.cls == DeterminismClass::tolerant;
    if (tolerant) {
        const bool missing = std::any_of(mask.armed.begin(), mask.armed.end(), [&](const std::string& id) {
            return std::find(passes.ids.begin(), passes.ids.end(), id) == passes.ids.end();
        });
        if (missing) {
            result.status = TierStatus::invalid;
            return result;
        }
    }
    const std::vector<std::int32_t> no_tokens;
    const std::vector<std::optional<double>> no_margins;
    std::int64_t differing = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const std::string& id = passes.ids[i];
        const bool text_differs = passes.text1[i] != passes.text2[i];
        if (text_differs) ++differing;
        if (!tolerant) {
            // No declared source of nondeterminism: two identical requests must agree byte for byte.
            if (text_differs) result.reasons.push_back(make_reason(reason::nondeterministic_output, id));
            continue;
        }
        // Declared source: judged by answers. Unarmed probes never count for or against.
        if (!mask.is_armed(id)) continue;
        const ProbeGrade& first = passes.grades1[i];
        const ProbeGrade& second = passes.grades2[i];
        if (first.status != second.status || first.answer != second.answer) {
            result.reasons.push_back(make_reason(reason::unstable_answer, id));
            continue;
        }
        if (!is_pass(first.status)) {
            // The same non-pass in both passes: stable, but an armed probe must pass both.
            if (first.reasons.empty()) {
                result.reasons.push_back(make_reason(reason::unstable_answer, id, to_string(first.status)));
            } else {
                result.reasons.insert(result.reasons.end(), first.reasons.begin(), first.reasons.end());
            }
            continue;
        }
        if (!text_differs) continue;
        // Stable passing answer, different text: tolerated only at a near-tie.
        const std::vector<std::int32_t>& tokens1 = passes.tokens1.empty() ? no_tokens : passes.tokens1[i];
        const std::vector<std::int32_t>& tokens2 = passes.tokens2.empty() ? no_tokens : passes.tokens2[i];
        const std::vector<std::optional<double>>& margins = passes.margins1.empty() ? no_margins : passes.margins1[i];
        if (tokens1.empty() || tokens2.empty()) {
            ++result.unverified;
            continue;
        }
        switch (compare_tokens(tokens1, margins, tokens2, tau_tie).kind) {
            case DivergenceKind::near_tie: ++result.near_tie_differences; break;
            case DivergenceKind::divergent:
                result.reasons.push_back(make_reason(reason::nondeterministic_output, id));
                break;
            // The same tokens cannot explain different text: the evidence is not usable.
            case DivergenceKind::identical: ++result.unverified; break;
        }
    }
    result.aa_differing = differing;
    if (!result.reasons.empty()) {
        result.status = TierStatus::fail;
    } else if (result.unverified > 0) {
        result.status = TierStatus::unchecked;
    } else {
        // Tolerant with nothing armed is a pass with no power, as in judge_tier1a:
        // build_mask sets low_power then, and decide() requires tier 2.
        result.status = TierStatus::pass;
    }
    return result;
}

// ---------------------------------------------------------------------------
// Needle
// ---------------------------------------------------------------------------

Result<NeedlePlan> build_needle(const NeedleSpec& spec, std::size_t filler_records) {
    using sonder::inference::ErrorCode;
    if (spec.depths.empty() || spec.colours.empty() || spec.animals.empty() || spec.subjects.empty() ||
        spec.verbs.empty() || spec.objects.empty()) {
        return sonder::inference::Status{ErrorCode::invalid_argument, "acceptance needle: depths and word lists must not be empty"};
    }
    if (spec.depths.size() > 64) {
        return sonder::inference::Status{ErrorCode::invalid_argument, "acceptance needle: too many depths"};
    }
    detail::SplitMix64 rng(spec.seed);
    NeedlePlan plan;

    // Distinct three-digit vault numbers, planted in ascending order.
    std::set<std::int64_t> vaults;
    while (vaults.size() < spec.depths.size()) vaults.insert(100 + static_cast<std::int64_t>(rng.below(900)));
    plan.vaults.assign(vaults.begin(), vaults.end());
    std::set<std::string> used;
    while (plan.phrases.size() < spec.depths.size()) {
        char digits[16];
        std::snprintf(digits, sizeof(digits), "%04u", static_cast<unsigned>(rng.below(10000)));
        std::string phrase = spec.colours[rng.below(spec.colours.size())] + "-" +
                             spec.animals[rng.below(spec.animals.size())] + "-" + digits;
        if (used.insert(phrase).second) plan.phrases.push_back(std::move(phrase));
    }

    std::vector<std::size_t> plant_at;  // record index before which each fact is written
    for (const double depth : spec.depths) {
        const double clamped = std::min(std::max(depth, 0.0), 1.0);
        plant_at.push_back(static_cast<std::size_t>(clamped * static_cast<double>(filler_records)));
    }
    const auto plant = [&](std::size_t index) {
        for (std::size_t f = 0; f < plant_at.size(); ++f) {
            if (plant_at[f] == index) {
                plan.prompt += "vault " + std::to_string(plan.vaults[f]) + ": " + plan.phrases[f] + "\n";
            }
        }
    };
    plan.prompt = "The text below is an archive of numbered records. A few lines state the code of a vault. "
                  "Read all of it, then answer the question at the end.\n\n";
    for (std::size_t i = 0; i < filler_records; ++i) {
        plant(i);
        plan.prompt += "record " + std::to_string(i + 1) + ": " + spec.subjects[rng.below(spec.subjects.size())] + " " +
                       spec.verbs[rng.below(spec.verbs.size())] + " " + spec.objects[rng.below(spec.objects.size())] + ".\n";
    }
    plant(filler_records);
    plan.prompt += "\nQuestion: what are the codes of ";
    for (std::size_t f = 0; f < plan.vaults.size(); ++f) {
        if (f != 0) plan.prompt += f + 1 == plan.vaults.size() ? " and " : ", ";
        plan.prompt += "vault " + std::to_string(plan.vaults[f]);
    }
    plan.prompt += "? Answer with the codes only, one per line, in that order.";
    return plan;
}

NeedleResult grade_needle(const NeedleSpec& spec, const NeedlePlan& plan, const Transcript& transcript, std::int64_t ctx) {
    NeedleResult result;
    result.finish = transcript.finish_reason;
    result.ctx_tokens = transcript.prompt_tokens.value_or(0);
    for (const std::string& phrase : plan.phrases) {
        if (transcript.content.find(phrase) != std::string::npos) ++result.found;
    }
    result.reasons = check_tier0(transcript);
    if (!result.reasons.empty()) {
        result.status = TierStatus::fail;
        return result;
    }
    // A haystack that did not fill the context did not test it.
    const double target = static_cast<double>(ctx - spec.reserve_tokens);
    const double reported = static_cast<double>(result.ctx_tokens);
    if (!transcript.prompt_tokens || target <= 0.0 || reported < spec.fill_min * target || reported > spec.fill_max * target) {
        result.status = TierStatus::invalid;
        result.reasons.push_back(make_reason(reason::needle_invalid));
        return result;
    }
    if (transcript.finish_reason == "length" ||
        (transcript.completion_tokens && *transcript.completion_tokens > spec.max_output_tokens)) {
        result.reasons.push_back(make_reason(reason::truncated));
    } else if (transcript.finish_reason != "stop") {
        result.reasons.push_back(make_reason(reason::bad_finish));
    }
    if (plan.phrases.empty() || result.found < static_cast<std::int64_t>(plan.phrases.size())) {
        result.reasons.push_back(make_reason(reason::needle_miss));
    }
    result.status = result.reasons.empty() ? TierStatus::pass : TierStatus::fail;
    return result;
}

}  // namespace sonder::inference::acceptance
