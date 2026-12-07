#include "sonder/inference/acceptance.hpp"

#include <cmath>
#include <limits>

#include "internal.hpp"

namespace sonder::inference::acceptance {

namespace {

// What one case produced: the status of the rule under test and its reasons.
struct Outcome {
    TierStatus status = TierStatus::unchecked;
    std::vector<Reason> reasons;
};

Outcome from_grade(const ProbeGrade& grade) { return {grade.status, grade.reasons}; }

Transcript said(std::string content, std::string finish = "stop") {
    Transcript t;
    t.content = std::move(content);
    t.finish_reason = std::move(finish);
    return t;
}

// The probe behind the motivating report: F31 = 1346269.
Probe fib31_probe() {
    Probe probe;
    probe.id = "selftest_fib31";
    probe.prompt = "F(31)";
    probe.max_tokens = 24;
    probe.grader.kind = GraderKind::digits;
    probe.grader.expected = "1346269";
    return probe;
}

Probe json_probe() {
    Probe probe;
    probe.id = "selftest_json";
    probe.prompt = "json";
    probe.max_tokens = 96;
    probe.grader.kind = GraderKind::json_schema;
    probe.grader.exact_keys = true;
    probe.grader.required_keys = {{"name", "str"}, {"count", "int"}};
    probe.grader.expected_values.set("name", "relay");
    probe.grader.expected_values.set("count", 3);
    return probe;
}

Probe tool_probe() {
    Probe probe;
    probe.id = "selftest_tool";
    probe.prompt = "tool";
    probe.max_tokens = 96;
    probe.tool_choice = "required";
    probe.tool_specs = {{"read_file", {"path"}}, {"list_directory", {"path"}}};
    probe.grader.kind = GraderKind::tool_call;
    probe.grader.expected_values.set("path", "a/b.toml");
    return probe;
}

NeedleSpec needle_spec() {
    NeedleSpec spec;
    spec.seed = 7;
    spec.depths = {0.1, 0.5, 0.9};
    spec.colours = {"amber", "jade"};
    spec.animals = {"otter", "heron"};
    spec.subjects = {"the clerk"};
    spec.verbs = {"logged"};
    spec.objects = {"the ledgers"};
    return spec;
}

TopK topk(std::initializer_list<std::pair<std::int32_t, double>> probabilities) {
    TopK out;
    for (const auto& [id, p] : probabilities) out.push_back({id, std::log(p)});
    return out;
}

class Runner {
public:
    explicit Runner(const GradeFn& grade) : grade_(grade) {}

    // A known-bad case is rejected when the outcome is not a pass and carries the expected code.
    void bad(const std::string& name, std::string_view code, const Outcome& outcome) {
        ++result_.known_bad_total;
        if (!is_pass(outcome.status) && has_reason(outcome.reasons, code)) {
            ++result_.known_bad_rejected;
        } else {
            result_.failures.push_back("known-bad accepted or misreported: " + name);
        }
    }
    void good(const std::string& name, const Outcome& outcome) {
        ++result_.known_good_total;
        if (is_pass(outcome.status) && outcome.reasons.empty()) {
            ++result_.known_good_accepted;
        } else {
            result_.failures.push_back("known-good rejected: " + name);
        }
    }
    [[nodiscard]] ProbeGrade grade(const Probe& probe, const Transcript& transcript) const {
        return grade_(probe, transcript);
    }
    [[nodiscard]] Outcome graded(const Probe& probe, const Transcript& transcript) const {
        return from_grade(grade(probe, transcript));
    }
    [[nodiscard]] SelfTestResult take() { return std::move(result_); }

private:
    const GradeFn& grade_;
    SelfTestResult result_;
};

void probe_cases(Runner& run) {
    const Probe fib = fib31_probe();
    run.bad("digits: 1,346,210 for F31 (the reported failure)", reason::exact_mismatch, run.graded(fib, said("1,346,210")));
    run.bad("digits: 1346269.0", reason::exact_mismatch, run.graded(fib, said("1346269.0")));
    run.bad("digits: answer followed by another number", reason::exact_mismatch,
            run.graded(fib, said("1346269, then 2178309")));
    run.bad("empty output", reason::empty_output, run.graded(fib, said("  \n")));
    run.bad("degenerate output", reason::degenerate_output, run.graded(fib, said(std::string(48, '7'))));
    {
        Transcript t = said("1346269");
        t.null_logprobs = 1;
        run.bad("null log-probability", reason::non_finite, run.graded(fib, t));
        t.null_logprobs = 0;
        t.timings = {std::numeric_limits<double>::infinity()};
        run.bad("non-finite timing", reason::non_finite, run.graded(fib, t));
    }
    run.bad("finish reason length", reason::truncated, run.graded(fib, said("1346269", "length")));
    run.bad("unknown finish reason", reason::bad_finish, run.graded(fib, said("1346269", "error")));
    run.good("digits: 1,346,269", run.graded(fib, said("1,346,269")));
    run.good("digits: 1346269 inside prose", run.graded(fib, said("The 31st Fibonacci number is 1346269.")));

    const Probe json = json_probe();
    const std::string object = R"({"name":"relay","count":3})";
    run.bad("json: trailing text", reason::json_invalid, run.graded(json, said(object + " Done.")));
    run.bad("json: truncated object", reason::json_invalid, run.graded(json, said(R"({"name":"relay","cou)")));
    run.bad("json: duplicated key", reason::json_invalid, run.graded(json, said(R"({"name":"relay","name":"relay","count":3})")));
    run.bad("json: two objects", reason::json_invalid, run.graded(json, said(object + object)));
    run.bad("json: wrong type", reason::exact_mismatch, run.graded(json, said(R"({"name":"relay","count":"3"})")));
    run.bad("json: extra key", reason::exact_mismatch, run.graded(json, said(R"({"name":"relay","count":3,"x":1})")));
    run.bad("json: wrong value", reason::exact_mismatch, run.graded(json, said(R"({"name":"relay","count":4})")));
    run.good("json: answer key", run.graded(json, said(object)));
    run.good("json: answer key in one code fence", run.graded(json, said("```json\n" + object + "\n```")));

    const Probe tool = tool_probe();
    Transcript call;
    call.finish_reason = "tool_calls";
    call.tool_calls.push_back({"read_file", R"({"path":"a/b.toml"})"});
    run.good("tool call: answer key", run.graded(tool, call));
    {
        Transcript t = call;
        t.tool_calls[0].arguments = "{path: a/b.toml}";
        run.bad("tool call: arguments not JSON", reason::tool_call_invalid, run.graded(tool, t));
        t = call;
        t.tool_calls[0].name = "open_file";
        run.bad("tool call: unknown tool", reason::tool_call_invalid, run.graded(tool, t));
        t = call;
        t.tool_calls[0].arguments = R"({"file":"a/b.toml"})";
        run.bad("tool call: missing required key", reason::tool_call_invalid, run.graded(tool, t));
        t = call;
        t.tool_calls.push_back(t.tool_calls[0]);
        run.bad("tool call: two calls", reason::tool_call_invalid, run.graded(tool, t));
        t = said(R"({"name":"read_file","arguments":{"path":"a/b.toml"}})");
        run.bad("tool call: finish stop with the call in the text", reason::tool_call_invalid, run.graded(tool, t));
        t = call;
        t.tool_calls[0].arguments = R"({"path":"a/c.toml"})";
        run.bad("tool call: wrong path", reason::exact_mismatch, run.graded(tool, t));
    }

    // A grader this library cannot run is reported as such, never as a pass.
    Probe code = fib;
    code.id = "selftest_code";
    code.grader = GraderSpec{};
    code.grader.kind = GraderKind::python_code;
    run.bad("python_code grader is unsupported", reason::grader_unsupported, run.graded(code, said("def f(): return 1")));
}

void rule_cases(Runner& run) {
    const Probe fib = fib31_probe();
    const ProbeGrade right = run.grade(fib, said("1346269"));
    const ProbeGrade wrong = run.grade(fib, said("1,346,210"));

    // Anchor mask and tier 1a: the wrong answer must reject when the probe is armed.
    Suite one;
    one.probes = {fib};
    one.power.min_armed = 1;
    const AnchorMask mask = build_mask(one, {right}, {right});
    {
        const Tier1aResult r = judge_tier1a(mask, {wrong});
        run.bad("tier 1a: armed probe wrong", reason::exact_mismatch, {r.status, r.reasons});
        const Tier1aResult ok = judge_tier1a(mask, {right});
        run.good("tier 1a: armed probe right", {ok.status, ok.reasons});
    }

    // Anchor failure and the power rule, each taken through decide(): the
    // outcome is a pass only if the verdict would be `accepted`.
    {
        VerdictInputs clean;
        clean.tier0 = clean.tier1a = clean.anti_cache = clean.determinism = clean.tier1b = TierStatus::pass;
        const auto verdict = [&](const AnchorMask& m) {
            VerdictInputs in = clean;
            in.anchor_failed = m.anchor_failed;
            in.low_power = m.low_power;
            return Outcome{decide(in) == Verdict::accepted ? TierStatus::pass : TierStatus::unchecked, m.reasons};
        };
        run.good("anchor: right answer in both passes arms the probe", verdict(mask));

        const ProbeGrade broken = run.grade(fib, said("  \n"));
        run.bad("anchor: empty output on the anchor", reason::anchor_failed, verdict(build_mask(one, {broken}, {broken})));

        // The anchor itself gets the probe wrong: it is unarmed, nothing is
        // left to judge by, and tier 1a alone must not be able to accept.
        run.bad("anchor: too few armed probes", reason::low_power, verdict(build_mask(one, {wrong}, {wrong})));
    }

    // Needle.
    const NeedleSpec spec = needle_spec();
    if (auto plan = build_needle(spec, 50); plan.ok()) {
        Transcript t = said(plan.value().phrases[0] + "\n" + plan.value().phrases[1] + "\n" + plan.value().phrases[2]);
        t.prompt_tokens = 14000;
        t.completion_tokens = 24;
        const std::int64_t ctx = 16384;
        NeedleResult r = grade_needle(spec, plan.value(), t, ctx);
        run.good("needle: three phrases found", {r.status, r.reasons});
        Transcript miss = t;
        miss.content = plan.value().phrases[0] + "\n" + plan.value().phrases[2];
        r = grade_needle(spec, plan.value(), miss, ctx);
        run.bad("needle: one phrase missing", reason::needle_miss, {r.status, r.reasons});
        Transcript length = t;
        length.finish_reason = "length";
        r = grade_needle(spec, plan.value(), length, ctx);
        run.bad("needle: finish reason length", reason::truncated, {r.status, r.reasons});
        Transcript half = t;
        half.prompt_tokens = 7168;
        r = grade_needle(spec, plan.value(), half, ctx);
        run.bad("needle: haystack filled half the context", reason::needle_invalid, {r.status, r.reasons});
    } else {
        run.bad("needle: plan could not be built", reason::needle_invalid, {});
    }

    // Anti-cache.
    {
        AntiCacheSample s;
        s.probe = fib.id;
        s.prompt_tokens = 40;
        s.cached_tokens = 0;
        s.expected_prompt_tokens = 40;
        AntiCacheResult r = judge_anti_cache({s});
        run.good("anti-cache: clean counters", {r.status, r.reasons});
        AntiCacheSample cached = s;
        cached.cached_tokens = 12;
        r = judge_anti_cache({cached});
        run.bad("anti-cache: cached tokens above zero", reason::cached_tokens, {r.status, r.reasons});
        AntiCacheSample shorter = s;
        shorter.prompt_tokens = 31;
        r = judge_anti_cache({shorter});
        run.bad("anti-cache: prompt count below the tokenized prompt", reason::prompt_count_mismatch, {r.status, r.reasons});
        AntiCacheSample second = s;
        second.expected_prompt_tokens.reset();
        second.first_pass_prompt_tokens = 40;
        second.prompt_tokens = 9;
        r = judge_anti_cache({second});
        run.bad("anti-cache: second pass reports fewer prompt tokens", reason::prompt_count_mismatch, {r.status, r.reasons});
    }

    // Determinism.
    {
        const double tau = default_tolerances(ReferenceKind::r_kv).tau_tie;
        const std::vector<std::string> declared = {"declared_source"};
        TwoPass same;
        same.ids = {fib.id};
        same.text1 = {"1346269"};
        same.text2 = {"1346269"};
        same.grades1 = {right};
        same.grades2 = {right};
        DeterminismResult r = judge_determinism(same, mask, {}, tau);
        run.good("determinism: identical passes", {r.status, r.reasons});
        TwoPass differs = same;
        differs.text2 = {"The answer is 1346269"};
        differs.grades2 = {run.grade(fib, said(differs.text2[0]))};
        r = judge_determinism(differs, mask, {}, tau);
        run.bad("determinism: text differs in the strict class", reason::nondeterministic_output, {r.status, r.reasons});
        TwoPass unstable = same;
        unstable.text2 = {"1,346,210"};
        unstable.grades2 = {wrong};
        r = judge_determinism(unstable, mask, declared, tau);
        run.bad("determinism: graded answer changes in the tolerant class", reason::unstable_answer, {r.status, r.reasons});

        // Tolerant class, stable answer, different text: only a near-tie excuses it.
        TwoPass tie = differs;
        tie.tokens1 = {{5, 6, 7}};
        tie.tokens2 = {{5, 9, 7}};
        tie.margins1 = {{2.0, 0.01, 2.0}};
        r = judge_determinism(tie, mask, declared, tau);
        run.good("determinism: tolerant class, text differs at a near-tie", {r.status, r.reasons});
        TwoPass wide = tie;
        wide.margins1 = {{2.0, 1.0, 2.0}};
        r = judge_determinism(wide, mask, declared, tau);
        run.bad("determinism: tolerant class, text differs away from a near-tie", reason::nondeterministic_output,
                {r.status, r.reasons});

        // An unarmed probe never counts, even when its answer flips between the passes.
        const AnchorMask unarmed = build_mask(one, {wrong}, {wrong});
        r = judge_determinism(unstable, unarmed, declared, tau);
        run.good("determinism: tolerant class ignores an unarmed probe", {r.status, r.reasons});
    }

    // Tier 3.
    {
        Tier3Input in;
        in.baseline_1a = {right};
        in.speculative_1a = {right};
        in.draft_accepted = 12;
        SpecPromptPair pair;
        pair.baseline_tokens = {1, 2, 3, 4};
        pair.baseline_margins = {2.0, 2.0, 2.0, 2.0};
        pair.speculative_tokens = pair.baseline_tokens;
        in.prompts = {pair};
        Tier3Result r = judge_tier3(in, 0.10);
        run.good("tier 3: identical arms", {r.status, r.reasons});

        Tier3Input tie = in;
        tie.prompts[0].speculative_tokens[2] = 9;
        tie.prompts[0].baseline_margins[2] = 0.01;
        r = judge_tier3(tie, 0.10);
        run.good("tier 3: divergence at a near-tie", {r.status, r.reasons});

        Tier3Input wide = in;
        wide.prompts[0].speculative_tokens[2] = 9;
        wide.prompts[0].baseline_margins[2] = 1.0;
        r = judge_tier3(wide, 0.10);
        run.bad("tier 3: divergence at margin 1.0", reason::spec_divergence, {r.status, r.reasons});

        Tier3Input flip = in;
        flip.speculative_1a = {wrong};
        r = judge_tier3(flip, 0.10);
        run.bad("tier 3: answer changes with speculation", reason::spec_changes_answer, {r.status, r.reasons});

        Tier3Input idle = in;
        idle.draft_accepted = 0;
        r = judge_tier3(idle, 0.10);
        run.bad("tier 3: no draft token accepted", reason::not_exercised, {r.status, r.reasons});

        Tier3Input unprompted = in;
        unprompted.prompts.clear();
        r = judge_tier3(unprompted, 0.10);
        run.bad("tier 3: no prompt pair was compared", reason::tier3_invalid, {r.status, r.reasons});
    }

    // Tier 2.
    {
        const Tolerances tol = default_tolerances(ReferenceKind::r_kv);
        const TopK ref = topk({{1, 0.7}, {2, 0.2}, {3, 0.05}});
        std::vector<Tier2Sample> agree(static_cast<std::size_t>(tol.top1_of), Tier2Sample{ref, ref});
        Tier2Result r = judge_tier2(ReferenceKind::r_kv, agree, tol);
        run.good("tier 2: candidate equals reference", {r.status, r.reasons});

        std::vector<Tier2Sample> soft(static_cast<std::size_t>(tol.top1_of),
                                      Tier2Sample{topk({{1, 0.9}, {2, 0.05}}), topk({{1, 0.5}, {2, 0.4}})});
        r = judge_tier2(ReferenceKind::r_kv, soft, tol);
        run.bad("tier 2: KL above the limit", reason::kl_exceeded, {r.status, r.reasons});

        std::vector<Tier2Sample> flipped(static_cast<std::size_t>(tol.top1_of),
                                         Tier2Sample{ref, topk({{2, 0.7}, {1, 0.2}, {3, 0.05}})});
        r = judge_tier2(ReferenceKind::r_kv, flipped, tol);
        run.bad("tier 2: top-1 agreement below the minimum", reason::top1_below, {r.status, r.reasons});

        std::vector<Tier2Sample> nan = agree;
        nan[0].candidate[0].logprob = std::numeric_limits<double>::quiet_NaN();
        r = judge_tier2(ReferenceKind::r_kv, nan, tol);
        run.bad("tier 2: non-finite log-probability", reason::non_finite, {r.status, r.reasons});

        std::vector<Tier2Sample> few = agree;
        few.pop_back();
        r = judge_tier2(ReferenceKind::r_kv, few, tol);
        run.bad("tier 2: fewer prompts than the thresholds are defined for", reason::tier2_invalid, {r.status, r.reasons});
    }
}

// The suite's own answer key: the oracle must pass, and the same answer cut
// short or replaced by nothing must not. A logic probe has no answer key, so
// it is covered only when the suite gives a `reference_answer` for it.
void suite_cases(Runner& run, const Suite& suite) {
    for (const Probe& probe : suite.probes) {
        const GraderKind kind = probe.grader.kind;
        if (kind == GraderKind::python_code) continue;  // never graded here
        Transcript oracle;
        if (kind == GraderKind::logic) {
            if (probe.reference_answer.empty()) continue;
            oracle = said(probe.reference_answer);
        } else {
            oracle = oracle_transcript(probe);
        }
        run.good("suite answer key: " + probe.id, run.graded(probe, oracle));
        Transcript cut = oracle;
        cut.finish_reason = "length";
        run.bad("suite probe truncated: " + probe.id, reason::truncated, run.graded(probe, cut));
        Transcript nothing;
        nothing.finish_reason = kind == GraderKind::tool_call ? "tool_calls" : "stop";
        run.bad("suite probe without an answer: " + probe.id, reason::empty_output, run.graded(probe, nothing));
    }
}

}  // namespace

SelfTestResult run_grader_selftest(const Suite& suite, const GradeFn& grade) {
    Runner run(grade);
    probe_cases(run);
    rule_cases(run);
    suite_cases(run, suite);
    return run.take();
}

}  // namespace sonder::inference::acceptance
