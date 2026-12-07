// Sonder Inference: quant/config correctness acceptance library.
//
// Pure and backend-neutral: probe definitions, graders, differential (anchor)
// judgement, tolerance rules and the JSON report. No HTTP, no process, no
// clock, no file access. Callers hand in transcripts and get verdicts back.
//
// Ownership and threading: every type here is a plain value type (copyable and
// movable, no shared state). Every function is a free function without global
// mutable state, so all of them may be called concurrently from any thread.
// Nothing here is on a decode hot path; the functions allocate freely.
//
// The rule that shapes the API: a state that is not a measured pass must never
// read as one. Statuses other than `pass` (skipped, timed_out, no_reference,
// not_exercised, invalid, unchecked, unsupported) each have their own value and
// `is_pass` is true for `pass` alone.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sonder/inference/error.hpp"
#include "sonder/inference/json.hpp"

namespace sonder::inference::acceptance {

inline constexpr std::string_view kSuiteSchema = "sonder.inference.acceptance-suite/1";
inline constexpr std::string_view kReportSchema = "sonder.inference.acceptance/1";

// ---------------------------------------------------------------------------
// Status algebra
// ---------------------------------------------------------------------------

// Result of one tier or one probe. Only `pass` is a pass and only `fail` is a
// measured failure; every other value means "not established".
enum class TierStatus : std::uint8_t {
    pass,
    fail,
    skipped,        // deliberately not run (for example a pruned class)
    timed_out,      // hit its cap
    no_reference,   // tier 2 without a reference
    not_exercised,  // tier 3 where no draft token was ever accepted
    invalid,        // ran, but did not test what it claims (for example a short haystack)
    unchecked,      // acceptance off, or the evidence needed for the check was absent
    unsupported,    // the grader cannot run in this library (for example python_code)
};

// Stable text of a status. Returns an empty view for a value outside the enum.
[[nodiscard]] std::string_view to_string(TierStatus status) noexcept;
[[nodiscard]] bool is_pass(TierStatus status) noexcept;
[[nodiscard]] bool is_fail(TierStatus status) noexcept;

// Outcome recorded for a candidate, a tune recommendation or a launch profile.
enum class Verdict : std::uint8_t { accepted, rejected, unqualified, unchecked };
[[nodiscard]] std::string_view to_string(Verdict verdict) noexcept;

enum class Mode : std::uint8_t { off, record, enforce };
[[nodiscard]] std::string_view to_string(Mode mode) noexcept;
[[nodiscard]] std::optional<Mode> parse_mode(std::string_view text) noexcept;

// Reason codes. A reason is `code`, optionally narrowed by a probe id and an
// item inside the probe ("exact_mismatch:fib_list:F31").
namespace reason {
inline constexpr std::string_view empty_output = "empty_output";
inline constexpr std::string_view degenerate_output = "degenerate_output";
inline constexpr std::string_view non_finite = "non_finite";
inline constexpr std::string_view truncated = "truncated";
inline constexpr std::string_view bad_finish = "bad_finish";
inline constexpr std::string_view exact_mismatch = "exact_mismatch";
inline constexpr std::string_view json_invalid = "json_invalid";
inline constexpr std::string_view tool_call_invalid = "tool_call_invalid";
inline constexpr std::string_view grader_unsupported = "grader_unsupported";
inline constexpr std::string_view needle_miss = "needle_miss";
inline constexpr std::string_view needle_invalid = "needle_invalid";
inline constexpr std::string_view cached_tokens = "cached_tokens";
inline constexpr std::string_view prompt_count_mismatch = "prompt_count_mismatch";
inline constexpr std::string_view nondeterministic_output = "nondeterministic_output";
inline constexpr std::string_view unstable_answer = "unstable_answer";
inline constexpr std::string_view spec_changes_answer = "spec_changes_answer";
inline constexpr std::string_view spec_divergence = "spec_divergence";
inline constexpr std::string_view not_exercised = "not_exercised";
inline constexpr std::string_view kl_exceeded = "kl_exceeded";
inline constexpr std::string_view top1_below = "top1_below";
inline constexpr std::string_view tier2_invalid = "tier2_invalid";
inline constexpr std::string_view tier3_invalid = "tier3_invalid";
inline constexpr std::string_view anchor_failed = "anchor_failed";
inline constexpr std::string_view low_power = "low_power";
}  // namespace reason

struct Reason {
    std::string code;
    std::string probe;  // empty when the reason is not about one probe
    std::string item;   // empty when the reason is about the whole probe

    // "code", "code:probe" or "code:probe:item".
    [[nodiscard]] std::string str() const;
    friend bool operator==(const Reason& a, const Reason& b) {
        return a.code == b.code && a.probe == b.probe && a.item == b.item;
    }
};

[[nodiscard]] bool has_reason(const std::vector<Reason>& reasons, std::string_view code) noexcept;

// ---------------------------------------------------------------------------
// Suite schema
// ---------------------------------------------------------------------------

enum class GraderKind : std::uint8_t {
    digits,       // last maximal digit run equals `expected`
    digit_lines,  // one digit run per line, compared item by item
    json_schema,  // one JSON object: key set, types, values
    tool_call,    // one well-formed tool call with the expected arguments
    math,         // quality_probes: number after the last "FINAL_ANSWER:" line
    logic,        // quality_probes: regex and line-shape rules
    python_code,  // quality_probes: needs code execution; loadable, never graded here
};
[[nodiscard]] std::string_view to_string(GraderKind kind) noexcept;

struct GraderSpec {
    GraderKind kind = GraderKind::digits;

    // digits
    std::string expected;
    bool thousands_separators = true;  // "1,346,269" reads as 1346269 when true

    // digit_lines: item i (0-based) is named item_prefix + (first_index + i).
    std::vector<std::string> expected_lines;
    std::string item_prefix;
    std::int64_t first_index = 1;
    std::vector<std::int64_t> report_items;  // item numbers whose graded value is always recorded

    // math
    double expected_number = 0.0;
    double tolerance = 0.0;

    // json_schema, and the argument values of tool_call. Key order is the suite's.
    bool exact_keys = false;
    std::vector<std::pair<std::string, std::string>> required_keys;  // key -> type name
    json::Object expected_values;

    // logic
    std::vector<std::string> regex_all;
    std::vector<std::string> regex_none;
    std::string line_regex;
    std::optional<std::int64_t> non_empty_line_count;
    bool no_blank_lines = false;
};

// One offered tool of a tool_call probe, read from the probe's `tools` array.
struct ToolSpec {
    std::string name;
    std::vector<std::string> required;
};

struct Probe {
    std::string id;
    std::string category;
    std::string tier;  // "1a" for the exact set; empty for quality_probes items
    std::string prompt;
    std::int64_t max_tokens = 0;
    double temperature = 0.0;
    std::int64_t seed = 42;
    json::Value response_format;  // null when the probe sets none
    json::Value tools;            // null, or the OpenAI `tools` array sent verbatim
    std::string tool_choice;      // empty, or the `tool_choice` value
    std::vector<ToolSpec> tool_specs;
    GraderSpec grader;
    // A response known to satisfy the grader (quality_probes `reference_answer`);
    // empty when the suite gives none. Used by the grader self-test only.
    std::string reference_answer;
};

// Tier 1b parameters. The haystack and the planted facts are a pure function
// of this struct and a record count (build_needle).
struct NeedleSpec {
    std::uint64_t seed = 0;
    std::int64_t reserve_tokens = 2048;   // haystack target is ctx - reserve_tokens
    std::int64_t max_output_tokens = 64;
    double fill_min = 0.90;
    double fill_max = 1.00;
    std::vector<double> depths;           // fraction of the haystack before each fact
    std::vector<std::string> colours;
    std::vector<std::string> animals;
    std::vector<std::string> subjects;    // filler vocabulary
    std::vector<std::string> verbs;
    std::vector<std::string> objects;
};

// Power rule (design 5.3 step 5): the suite has low power for a model when
// fewer than `min_armed` exact probes are armed, or when `core` is non-empty
// and none of its probes is armed.
struct PowerRule {
    std::int64_t min_armed = 0;
    std::vector<std::string> core;
};

struct Suite {
    std::string schema;
    std::string name;
    std::string version;
    std::string sha256;  // lowercase hex over the exact bytes that were loaded
    std::vector<Probe> probes;
    PowerRule power;
    std::optional<NeedleSpec> needle;

    [[nodiscard]] const Probe* find(std::string_view id) const noexcept;
    // "name/version@<first 12 hex digits of sha256>".
    [[nodiscard]] std::string ref() const;
};

// Loads a suite from JSON text. Two shapes are accepted:
//  - the acceptance suite (`schema` == kSuiteSchema, array `probes`);
//  - any document with a `quality_probes` array of {id, category, prompt,
//    max_tokens, grader} items (bench/corpus/bonsai_head2head.json). `name` and
//    `version` come from the document when present; the power rule defaults to
//    a majority of the gradable probes.
// Unknown grader types, duplicate probe ids, a missing answer key and malformed
// tool definitions are errors (invalid_argument): a suite that cannot grade is
// never loaded as one that can. In the acceptance-suite shape an unknown key
// (document, `defaults`, `power`, `needle`, probe or grader level) is an error
// too, so a misspelt setting is never dropped silently; `defaults` may state
// `cache_prompt` and `thinking` only as false, the one request shape the
// probes are defined for. The quality_probes shape is a benchmark corpus with
// sections of its own, so only the fields listed above are read from it.
[[nodiscard]] Result<Suite> load_suite(std::string_view json_text);

// The suite compiled into the binary (bench/corpus/acceptance.json), byte for byte.
[[nodiscard]] std::string_view embedded_suite_text() noexcept;
[[nodiscard]] Result<Suite> load_embedded_suite();

// ---------------------------------------------------------------------------
// Transcripts and graders
// ---------------------------------------------------------------------------

struct ToolCall {
    std::string name;
    std::string arguments;  // the raw JSON text the server returned
};

// What the runner observed for one request. Text stays in memory only; reports
// never carry it.
struct Transcript {
    std::string content;
    std::string finish_reason;
    std::vector<ToolCall> tool_calls;
    std::optional<std::int64_t> prompt_tokens;
    std::optional<std::int64_t> completion_tokens;
    std::optional<std::int64_t> cached_tokens;
    std::vector<std::int32_t> token_ids;  // empty when the server returned none
    std::vector<double> logprobs;         // every log-probability the server returned
    std::size_t null_logprobs = 0;        // log-probabilities returned as JSON null
    std::vector<double> timings;          // every timing value the server returned
};

// Removes thousands separators and returns the last maximal run of digits in
// `text` (empty when there is none). With `thousands_separators` a comma that
// has a digit before it and exactly three digits after it joins the groups.
[[nodiscard]] std::string extract_last_digit_run(std::string_view text, bool thousands_separators = true);

// Tier 0 on one response: empty_output, degenerate_output, non_finite.
// `allow_empty_content` is for tool-call responses, whose content may be empty.
[[nodiscard]] std::vector<Reason> check_tier0(const Transcript& transcript, bool allow_empty_content = false);

struct FailedItem {
    std::string id;
    std::string item;
    std::string expected;
    std::string got;  // digits verbatim; anything else as "sha256:<12 hex>" (no response text in reports)
};

struct ProbeGrade {
    std::string id;
    TierStatus status = TierStatus::unchecked;
    // False when the response itself is unusable (tier 0 hit, truncated, wrong
    // finish reason, malformed JSON or tool call). Protocol faults are judged
    // absolutely; answer faults are judged against the anchor mask.
    bool protocol_ok = false;
    std::vector<Reason> reasons;
    std::vector<FailedItem> failed;
    std::vector<FailedItem> reported;  // digit_lines report_items, always recorded
    std::string answer;                // canonical graded answer; used for stability and flips
};

[[nodiscard]] ProbeGrade grade_probe(const Probe& probe, const Transcript& transcript);
using GradeFn = std::function<ProbeGrade(const Probe&, const Transcript&)>;

// The response a correct model would give, built from the suite's answer key.
// Used by the grader self-test and by fake servers in tests. python_code and
// logic probes have no answer key: the content is empty for those.
[[nodiscard]] Transcript oracle_transcript(const Probe& probe);

// ---------------------------------------------------------------------------
// Anti-cache (tier 1c)
// ---------------------------------------------------------------------------

struct AntiCacheSample {
    std::string probe;
    std::optional<std::int64_t> prompt_tokens;             // reported by the server
    std::optional<std::int64_t> cached_tokens;             // reported by the server
    std::optional<std::int64_t> expected_prompt_tokens;    // independent count (template + tokenize)
    std::optional<std::int64_t> prompt_tokens_lower_bound; // fallback when no independent count exists
    std::optional<std::int64_t> first_pass_prompt_tokens;  // second pass only
};

struct AntiCacheResult {
    TierStatus status = TierStatus::unchecked;
    std::int64_t cached_tokens_max = 0;
    std::int64_t prompt_count_mismatches = 0;
    std::int64_t unverified = 0;  // samples whose counters or comparison count were absent
    std::vector<Reason> reasons;
};

// cached tokens must be exactly 0; the prompt count must lie in
// [expected, expected + tolerance], be at least the lower bound, and equal the
// first pass. A sample that reports no counters, or has nothing to compare
// against, makes the result `unchecked`, never `pass`.
[[nodiscard]] AntiCacheResult judge_anti_cache(const std::vector<AntiCacheSample>& samples,
                                               std::int64_t tolerance = 4);

// ---------------------------------------------------------------------------
// Anchor mask and power rule
// ---------------------------------------------------------------------------

struct AnchorMask {
    std::vector<std::string> armed;    // anchor passed in both passes
    std::vector<std::string> unarmed;
    bool low_power = false;
    // True when any anchor response had a protocol fault: acceptance stops for the run.
    bool anchor_failed = false;
    std::vector<Reason> reasons;

    [[nodiscard]] bool is_armed(std::string_view id) const noexcept;
};

// Both vectors hold one grade per suite probe that the anchor ran. A probe is
// armed when it passed in both passes; `unsupported` probes are neither.
[[nodiscard]] AnchorMask build_mask(const Suite& suite, const std::vector<ProbeGrade>& pass1,
                                    const std::vector<ProbeGrade>& pass2);

struct Tier1aResult {
    TierStatus status = TierStatus::unchecked;
    std::int64_t armed_passed = 0;
    std::int64_t armed_total = 0;
    std::vector<FailedItem> failed;
    // The graders' always-recorded items (fib_list F30 to F35), armed or not,
    // right or wrong: `got` beside `expected`. Never counted.
    std::vector<FailedItem> reported;
    std::vector<std::string> unarmed_failed;  // recorded, never counted
    std::vector<Reason> reasons;
};

// A candidate fails when any response has a protocol fault or any armed probe
// is wrong. A wrong answer on an unarmed probe is recorded and never counts.
// An armed probe with no candidate grade makes the result `invalid`. Every
// grade's `reported` items are carried into the result whatever the mask says.
[[nodiscard]] Tier1aResult judge_tier1a(const AnchorMask& mask, const std::vector<ProbeGrade>& candidate);

// ---------------------------------------------------------------------------
// Tolerances, tier 2 and tier 3
// ---------------------------------------------------------------------------

enum class ReferenceKind : std::uint8_t { r_kv, r_w };
[[nodiscard]] std::string_view to_string(ReferenceKind kind) noexcept;  // "R-kv", "R-w"

// Starting values from the design (uncalibrated until measurement M1).
struct Tolerances {
    double tau_tie = 0.10;        // nats
    std::int64_t top1_min = 28;   // agreements required ...
    std::int64_t top1_of = 30;    // ... out of this many prompts
    double kl_max = 0.02;         // nats, mean bucketed KL
    std::int64_t prompt_token_tolerance = 4;
};
[[nodiscard]] Tolerances default_tolerances(ReferenceKind kind) noexcept;

struct TokenProb {
    std::int32_t id = 0;
    double logprob = 0.0;
};
// Top-K alternatives of one position, most probable first.
using TopK = std::vector<TokenProb>;

struct KlResult {
    double kl = 0.0;       // nats; a lower bound on the full-vocabulary KL
    bool clipped = false;  // a reference top-K token was missing from the candidate's top-K
    bool finite = true;    // false when an input log-probability was not finite
};

// Bucketed KL(reference || candidate). Outcomes are the reference's top-K
// tokens plus one tail bucket. A reference token missing from the candidate's
// top-K takes the candidate's smallest listed probability (an upper bound on
// its true value) and sets `clipped`; the candidate's tail is bounded above by
// one minus the probabilities that were found. Every term therefore uses an
// upper bound on q, the sum is a lower bound on the true KL, and it is floored
// at zero.
[[nodiscard]] KlResult bucketed_kl(const TopK& reference, const TopK& candidate);

struct Top1Result {
    bool agree = false;
    bool exempt = false;  // disagreement at a near-tie (reference margin below tau_tie)
};
[[nodiscard]] Top1Result compare_top1(const TopK& reference, const TopK& candidate, double tau_tie);

struct FlipCount {
    std::int64_t flips = 0;
    std::int64_t total = 0;
    // Share of probe answers that changed against the anchor; absent when total is 0.
    [[nodiscard]] std::optional<double> rate() const;
};
// A probe flips when its pass/fail outcome or its graded answer differs between
// the anchor and the candidate. Probes missing from either side, and probes
// that are not pass/fail on both sides, are not counted.
[[nodiscard]] FlipCount count_flips(const std::vector<ProbeGrade>& anchor, const std::vector<ProbeGrade>& candidate);

struct Tier2Sample {
    TopK reference;
    TopK candidate;
};

struct Tier2Result {
    TierStatus status = TierStatus::no_reference;
    std::string reference;  // "R-kv" or "R-w"
    std::int64_t prompts = 0;
    std::int64_t top1 = 0;         // exact top-1 agreements
    std::int64_t top1_exempt = 0;  // disagreements excused as near-ties
    std::optional<double> kl_mean_lower_bound;
    std::int64_t clipped = 0;
    FlipCount flips;               // recorded next to KL and top-1; not gating
    std::vector<Reason> reasons;
};

// No samples -> no_reference. A sample count other than tolerances.top1_of ->
// invalid. A non-finite log-probability -> fail (non_finite). Otherwise fail
// with kl_exceeded and/or top1_below, or pass.
[[nodiscard]] Tier2Result judge_tier2(ReferenceKind kind, const std::vector<Tier2Sample>& samples,
                                      const Tolerances& tolerances, FlipCount flips = {});

enum class DivergenceKind : std::uint8_t { identical, near_tie, divergent };

struct Divergence {
    DivergenceKind kind = DivergenceKind::identical;
    std::size_t position = 0;       // first differing position
    std::optional<double> margin;   // baseline top-1/top-2 margin there, when known
};

// Compares two token sequences position by position. A first divergence is a
// near-tie only when the baseline margin at that position is known, finite and
// strictly below tau_tie; an unknown margin is treated as divergent.
// A length difference is a divergence at the end of the shorter sequence and
// is judged by the same rule in both directions. `baseline_margins` may hold
// one entry more than `baseline`: the margin of the baseline's decision to
// stop. Only with that entry can an `other` that runs past the baseline's end
// be a near-tie; without it the margin there is unknown, hence divergent.
[[nodiscard]] Divergence compare_tokens(const std::vector<std::int32_t>& baseline,
                                        const std::vector<std::optional<double>>& baseline_margins,
                                        const std::vector<std::int32_t>& other, double tau_tie);

struct SpecPromptPair {
    std::vector<std::int32_t> baseline_tokens;
    // Top-1 minus top-2 log-probability per position, optionally followed by
    // the margin of the stop decision (see compare_tokens).
    std::vector<std::optional<double>> baseline_margins;
    std::vector<std::int32_t> speculative_tokens;
};

struct Tier3Input {
    std::vector<SpecPromptPair> prompts;
    std::int64_t draft_accepted = 0;       // accepted draft tokens over the tier-3 prompts
    std::vector<ProbeGrade> baseline_1a;   // the no-speculation sibling's grades
    std::vector<ProbeGrade> speculative_1a;
    std::optional<std::int64_t> sibling_index;
};

struct Tier3Result {
    TierStatus status = TierStatus::unchecked;
    std::optional<std::int64_t> sibling_index;
    std::int64_t identical_prompts = 0;
    std::int64_t near_tie_divergences = 0;
    std::int64_t draft_accepted = 0;
    std::vector<Reason> reasons;
};

// spec_changes_answer when any 1a probe grades differently in the two arms (no
// tolerance); spec_divergence for a divergence that is not a near-tie; then
// not_exercised when no draft token was accepted; invalid without prompts.
[[nodiscard]] Tier3Result judge_tier3(const Tier3Input& input, double tau_tie);

// ---------------------------------------------------------------------------
// Determinism (two-pass)
// ---------------------------------------------------------------------------

enum class DeterminismClass : std::uint8_t { strict, tolerant };
[[nodiscard]] std::string_view to_string(DeterminismClass cls) noexcept;

struct DeterminismResult {
    TierStatus status = TierStatus::unchecked;
    DeterminismClass cls = DeterminismClass::strict;
    std::optional<std::int64_t> aa_differing;  // probes whose text differs between the passes
    // Tolerant class: armed probes whose text differs at a near-tie (tolerated),
    // and armed probes whose text differs without the token evidence needed to
    // tell (never read as a pass).
    std::int64_t near_tie_differences = 0;
    std::int64_t unverified = 0;
    std::vector<std::string> declared_sources;
    std::vector<Reason> reasons;
};

struct TwoPass {
    std::vector<std::string> ids;       // probe ids, same order in all vectors
    std::vector<std::string> text1;     // response text, pass 1
    std::vector<std::string> text2;     // response text, pass 2
    std::vector<ProbeGrade> grades1;
    std::vector<ProbeGrade> grades2;
    // Token evidence for the tolerant class's near-tie rule. Each vector is
    // either empty (the runner collected none) or holds one entry per probe;
    // an entry may itself be empty when the server returned nothing for it.
    std::vector<std::vector<std::int32_t>> tokens1;
    std::vector<std::vector<std::int32_t>> tokens2;
    // Pass 1 top-1 minus top-2 log-probability per position, with the optional
    // stop-decision entry compare_tokens describes.
    std::vector<std::vector<std::optional<double>>> margins1;
};

// The class is tolerant when `declared_sources` is non-empty.
//
// Strict (no declared source): the two passes must agree byte for byte on every
// probe, armed or not; any text difference is nondeterministic_output.
//
// Tolerant (design 5.3 step 4 and 5.4): judged by answers, on armed probes
// only. Unarmed probes never count for or against; they only show in
// `aa_differing`. Every armed probe must pass in both passes with the same
// graded answer (ProbeGrade::answer):
//  - pass/fail or the graded answer differs between the passes: unstable_answer;
//  - it fails the same way in both passes: fail, with the grader's own reasons;
//  - it passes both, the answer is stable and the text differs: the difference
//    is tolerated only at a near-tie. compare_tokens on the two passes' tokens
//    with pass 1's margins decides: near-tie is counted in
//    `near_tie_differences`; a divergence elsewhere is nondeterministic_output;
//    without token evidence (or with identical tokens, which do not explain
//    the difference) the probe is counted in `unverified` and the result is
//    `unchecked`, never `pass`.
// The answer of a `logic` probe is a hash of the whole response, so for those
// probes any text difference is an answer difference.
//
// With nothing armed the tolerant class passes with no power, as tier 1a does;
// build_mask sets low_power in that case and decide() then requires tier 2.
// Mismatched vector sizes, no probes, or (tolerant) an armed probe that is
// missing from `passes` give `invalid`.
[[nodiscard]] DeterminismResult judge_determinism(const TwoPass& passes, const AnchorMask& mask,
                                                  const std::vector<std::string>& declared_sources, double tau_tie);

// ---------------------------------------------------------------------------
// Needle (tier 1b)
// ---------------------------------------------------------------------------

struct NeedlePlan {
    std::string prompt;                // haystack with the planted facts, then the question
    std::vector<std::string> phrases;  // "<colour>-<animal>-<4 digits>" in vault order
    std::vector<std::int64_t> vaults;  // vault numbers, ascending
};

// Deterministic on every platform (own generator, no <random> distributions).
// Returns an error when the spec has no depths or an empty word list.
[[nodiscard]] Result<NeedlePlan> build_needle(const NeedleSpec& spec, std::size_t filler_records);

struct NeedleResult {
    TierStatus status = TierStatus::unchecked;
    std::int64_t ctx_tokens = 0;  // prompt tokens the server reported
    std::int64_t found = 0;
    std::string finish;
    std::vector<Reason> reasons;
};

// `ctx` is the context actually served. The reported prompt token count must
// lie in [fill_min, fill_max] x (ctx - reserve_tokens), else needle_invalid.
[[nodiscard]] NeedleResult grade_needle(const NeedleSpec& spec, const NeedlePlan& plan,
                                        const Transcript& transcript, std::int64_t ctx);

// ---------------------------------------------------------------------------
// Verdict
// ---------------------------------------------------------------------------

struct VerdictInputs {
    Mode mode = Mode::enforce;
    bool anchor_failed = false;
    bool low_power = false;
    bool speculative = false;     // tier 3 is required
    bool tier2_enforced = false;  // false until thresholds are calibrated (record only)
    TierStatus tier0 = TierStatus::unchecked;
    TierStatus tier1a = TierStatus::unchecked;
    TierStatus anti_cache = TierStatus::unchecked;
    TierStatus determinism = TierStatus::unchecked;
    TierStatus tier1b = TierStatus::unchecked;
    TierStatus tier2 = TierStatus::unchecked;
    TierStatus tier3 = TierStatus::unchecked;
};

// off -> unchecked. A failed tier -> rejected (tier 2 only when enforced or
// needed for low power). anchor_failed, or any required tier that is not a
// pass -> unqualified. Tier 2 is required when it is enforced or the suite has
// low power; tier 3 when the candidate is speculative. `record` returns the
// verdict `enforce` would give; acting on it is the caller's decision.
[[nodiscard]] Verdict decide(const VerdictInputs& inputs) noexcept;

// ---------------------------------------------------------------------------
// Grader self-test and report
// ---------------------------------------------------------------------------

struct SelfTestResult {
    std::int64_t known_bad_rejected = 0;
    std::int64_t known_bad_total = 0;
    std::int64_t known_good_accepted = 0;
    std::int64_t known_good_total = 0;
    std::vector<std::string> failures;  // names of the cases that went the wrong way

    [[nodiscard]] bool ok() const noexcept {
        return known_bad_total > 0 && known_good_total > 0 && known_bad_rejected == known_bad_total &&
               known_good_accepted == known_good_total;
    }
};

// Grades built-in known-bad transcripts (one per reason code, including the
// 1,346,210 case) and known-good ones, plus the suite's own answer key (and a
// logic probe's `reference_answer` where the suite has one). A run
// must stop when ok() is false. `grade` exists so tests can prove the self-test
// fails with a broken grader; production callers use the default.
[[nodiscard]] SelfTestResult run_grader_selftest(const Suite& suite, const GradeFn& grade = grade_probe);

struct AnchorReport {
    std::string k = "f16";
    std::string v = "f16";
    std::int64_t ctx = 16384;
    AnchorMask mask;
    std::optional<std::int64_t> aa_differing;
    std::optional<NeedleResult> needle;
};

// The run-level block (`results.acceptance` in tuned.json).
struct RunReport {
    Mode mode = Mode::off;
    std::string suite_name;
    std::string suite_version;
    std::string suite_sha256;
    SelfTestResult selftest;
    std::optional<AnchorReport> anchor;
    Tolerances tolerances;
    std::optional<std::string> weight_reference;
};

// The per-candidate block.
struct CandidateResult {
    Verdict status = Verdict::unchecked;
    std::vector<Reason> reasons;
    TierStatus tier0 = TierStatus::unchecked;
    std::optional<Tier1aResult> tier1a;
    std::optional<NeedleResult> tier1b;
    std::optional<Tier2Result> tier2;
    std::optional<Tier3Result> tier3;
    AntiCacheResult anti_cache;
    DeterminismResult determinism;
    std::string fingerprint;  // empty until a profile fingerprint exists
};

[[nodiscard]] json::Value to_json(const SelfTestResult& result);
[[nodiscard]] json::Value to_json(const Tolerances& tolerances);
[[nodiscard]] json::Value to_json(const NeedleResult& result);
[[nodiscard]] json::Value to_json(const Tier1aResult& result);
[[nodiscard]] json::Value to_json(const Tier2Result& result);
[[nodiscard]] json::Value to_json(const Tier3Result& result);
[[nodiscard]] json::Value to_json(const AntiCacheResult& result);
[[nodiscard]] json::Value to_json(const DeterminismResult& result);
[[nodiscard]] json::Value to_json(const RunReport& report);
[[nodiscard]] json::Value to_json(const CandidateResult& candidate);

// Standalone report (schema kReportSchema): the run block plus `candidates`.
// It has no `schema` a config loader accepts, so it can never load as a config.
[[nodiscard]] json::Value standalone_report(const RunReport& report, const std::vector<CandidateResult>& candidates);

}  // namespace sonder::inference::acceptance
