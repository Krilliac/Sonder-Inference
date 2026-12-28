// Pure helper tests (no model weights); the lazy-grammar cases at the end use a vocab-only GGUF fixture.
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "ggml.h"
#include "gguf.h"
#include "device_health.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include <doctest/doctest.h>

using namespace sonder::backends::llamacpp;

TEST_CASE("llamacpp wrapper: prompt-only tokens are penalized on the first sample") {
    // Logits favour token 2 slightly over token 1; token 2 appears only in the prompt.
    const std::vector<float> logits{0.0F, 1.0F, 1.2F, 0.5F};
    const std::vector<std::int32_t> prompt{3, 2};
    SamplingParams p;
    p.temperature = 0.0F;
    p.repeat_penalty = 2.0F;
    p.repeat_last_n = 64;
    std::int32_t picked = -1;
    REQUIRE(SelectGreedyWithPromptSeedForTest(p, prompt, logits, 4096, picked).ok());
    CHECK(picked == 1);

    // Without the penalty the prompt token wins, so the seeding is what changed the choice.
    SamplingParams plain = p;
    plain.repeat_penalty = 1.0F;
    REQUIRE(SelectGreedyWithPromptSeedForTest(plain, prompt, logits, 4096, picked).ok());
    CHECK(picked == 2);

    // A prompt token outside the repeat_last_n window is not penalized.
    SamplingParams narrow = p;
    narrow.repeat_last_n = 1;
    const std::vector<std::int32_t> older{2, 3};
    REQUIRE(SelectGreedyWithPromptSeedForTest(narrow, older, logits, 4096, picked).ok());
    CHECK(picked == 2);
}

TEST_CASE("llamacpp wrapper: CompleteUtf8Prefix finds the last complete code point") {
    CHECK(CompleteUtf8Prefix("") == 0u);
    CHECK(CompleteUtf8Prefix("abc") == 3u);
    const std::string euro = "\xE2\x82\xAC";  // U+20AC, 3 bytes
    CHECK(CompleteUtf8Prefix(euro) == 3u);
    CHECK(CompleteUtf8Prefix("a" + euro.substr(0, 1)) == 1u);
    CHECK(CompleteUtf8Prefix("a" + euro.substr(0, 2)) == 1u);
    const std::string emoji = "\xF0\x9F\x98\x80";  // U+1F600, 4 bytes
    CHECK(CompleteUtf8Prefix(emoji) == 4u);
    CHECK(CompleteUtf8Prefix("xy" + emoji.substr(0, 3)) == 2u);
    // Invalid bytes pass through untouched rather than stalling the stream.
    CHECK(CompleteUtf8Prefix("\xFF") == 1u);
    CHECK(CompleteUtf8Prefix("\x80\x80") == 2u);
}

TEST_CASE("llamacpp wrapper: Utf8StreamBuffer holds split multi-byte sequences") {
    Utf8StreamBuffer buf;
    const std::string emoji = "\xF0\x9F\x98\x80";
    std::string out;
    out += buf.Push("hi ");
    CHECK(out == "hi ");
    out += buf.Push(emoji.substr(0, 1));
    CHECK(out == "hi ");
    CHECK(buf.pending() == 1u);
    out += buf.Push(emoji.substr(1, 2));
    CHECK(buf.pending() == 3u);
    out += buf.Push(emoji.substr(3) + "!");
    CHECK(out == "hi " + emoji + "!");
    CHECK(buf.pending() == 0u);
    buf.Push("\xE2\x82");
    CHECK(buf.Flush() == "\xE2\x82");
    CHECK(buf.pending() == 0u);
}

TEST_CASE("llamacpp wrapper: SamplingParams validation and enum strings") {
    CHECK(Validate(SamplingParams{}).ok());
    SamplingParams p;
    p.top_p = 0.0F;
    CHECK(Validate(p).code == ErrorCode::kInvalidArgument);
    p = {};
    p.temperature = std::numeric_limits<float>::infinity();
    CHECK(!Validate(p).ok());
    CHECK(ToString(StopReason::kCancelled) == "cancelled");
    CHECK(ToString(StopReason::kEndOfGeneration) == "end_of_generation");
    CHECK(ToString(ErrorCode::kFileNotFound) == "file_not_found");
    CHECK(ToString(DeviceKind::kCpu) == "cpu");
}

TEST_CASE("llamacpp wrapper: GenerateResult throughput math") {
    GenerateResult r;
    CHECK(r.decode_tokens_per_second() == 0.0);
    r.generated_tokens = 50;
    r.decode_ms = 500.0;
    r.prompt_tokens = 10;
    r.prefill_ms = 2.0;
    CHECK(r.decode_tokens_per_second() == 100.0);
    CHECK(r.prefill_tokens_per_second() == 5000.0);
}

TEST_CASE("llamacpp wrapper: wrapper advertises its capabilities") {
    const Capabilities caps = LlamaCppBackend::GetCapabilities();
    CHECK(caps.tokenization);
    CHECK(caps.streaming_decode);
    CHECK(caps.cancellation);
    CHECK(caps.prefix_reuse);
    CHECK(caps.speculative_decode);
    CHECK(caps.structured_output);
    CHECK(caps.embeddings);
    CHECK_FALSE(caps.kv_export);
    CHECK(LlamaCppBackend::Name() == "llama.cpp");
}

TEST_CASE("llamacpp wrapper: KV cache type and flash attention names round-trip") {
    const KvCacheType all[] = {KvCacheType::kF16,  KvCacheType::kF32,  KvCacheType::kBF16,
                               KvCacheType::kQ8_0, KvCacheType::kQ5_1, KvCacheType::kQ5_0,
                               KvCacheType::kQ4_1, KvCacheType::kQ4_0, KvCacheType::kIQ4_NL};
    for (const KvCacheType t : all) {
        KvCacheType parsed = t == KvCacheType::kF16 ? KvCacheType::kF32 : KvCacheType::kF16;
        CHECK(ParseKvCacheType(ToString(t), parsed));
        CHECK(parsed == t);
    }
    KvCacheType t = KvCacheType::kF16;
    CHECK(ParseKvCacheType("Q8_0", t));
    CHECK(t == KvCacheType::kQ8_0);
    CHECK(ParseKvCacheType("IQ4_NL", t));
    CHECK(t == KvCacheType::kIQ4_NL);
    for (const char* bad : {"", "q8", "q4_k", "fp16", "q8_0 ", "f16x"}) {
        CAPTURE(bad);
        KvCacheType untouched = KvCacheType::kQ4_1;
        CHECK_FALSE(ParseKvCacheType(bad, untouched));
        CHECK(untouched == KvCacheType::kQ4_1);
    }
    CHECK_FALSE(IsQuantized(KvCacheType::kF16));
    CHECK_FALSE(IsQuantized(KvCacheType::kF32));
    CHECK_FALSE(IsQuantized(KvCacheType::kBF16));
    CHECK(IsQuantized(KvCacheType::kQ8_0));
    CHECK(IsQuantized(KvCacheType::kQ4_0));
    CHECK(IsQuantized(KvCacheType::kIQ4_NL));

    FlashAttention fa = FlashAttention::kAuto;
    CHECK(ParseFlashAttention("on", fa));
    CHECK(fa == FlashAttention::kEnabled);
    CHECK(ParseFlashAttention("OFF", fa));
    CHECK(fa == FlashAttention::kDisabled);
    CHECK(ParseFlashAttention("enabled", fa));
    CHECK(fa == FlashAttention::kEnabled);
    CHECK(ParseFlashAttention("disabled", fa));
    CHECK(fa == FlashAttention::kDisabled);
    CHECK(ParseFlashAttention("Auto", fa));
    CHECK(fa == FlashAttention::kAuto);
    CHECK_FALSE(ParseFlashAttention("1", fa));
    CHECK_FALSE(ParseFlashAttention("", fa));
    CHECK(ToString(FlashAttention::kAuto) == "auto");
    CHECK(ToString(FlashAttention::kEnabled) == "on");
    CHECK(ToString(FlashAttention::kDisabled) == "off");
}

TEST_CASE("llamacpp wrapper: context option defaults match llama.cpp and validate") {
    const LoadOptions d;
    CHECK(d.type_k == KvCacheType::kF16);
    CHECK(d.type_v == KvCacheType::kF16);
    CHECK(d.flash_attn == FlashAttention::kAuto);
    CHECK(d.n_ubatch == 0u);
    CHECK(d.n_batch == 512u);
    CHECK(ValidateContextOptions(d).ok());

    LoadOptions o;
    o.n_batch = 256;
    o.n_ubatch = 256;
    CHECK(ValidateContextOptions(o).ok());
    o.n_ubatch = 257;
    CHECK(ValidateContextOptions(o).code == ErrorCode::kInvalidArgument);
    // n_batch == 0 is left to Load()'s own "n_batch must be > 0" error.
    o.n_batch = 0;
    CHECK(ValidateContextOptions(o).ok());

    // Quantized K works without flash attention; a quantized V cache does not.
    o = {};
    o.type_k = KvCacheType::kQ8_0;
    o.flash_attn = FlashAttention::kDisabled;
    CHECK(ValidateContextOptions(o).ok());
    for (const KvCacheType v : {KvCacheType::kQ8_0, KvCacheType::kQ5_1, KvCacheType::kQ5_0, KvCacheType::kQ4_1,
                                KvCacheType::kQ4_0, KvCacheType::kIQ4_NL}) {
        CAPTURE(ToString(v));
        o.type_v = v;
        o.flash_attn = FlashAttention::kDisabled;
        const Status s = ValidateContextOptions(o);
        CHECK(s.code == ErrorCode::kInvalidArgument);
        CHECK(s.message.find("flash attention") != std::string::npos);
        o.flash_attn = FlashAttention::kEnabled;
        CHECK(ValidateContextOptions(o).ok());
        o.flash_attn = FlashAttention::kAuto;  // llama.cpp enables it itself
        CHECK(ValidateContextOptions(o).ok());
    }
    for (const KvCacheType v : {KvCacheType::kF16, KvCacheType::kF32, KvCacheType::kBF16}) {
        o.type_v = v;
        o.flash_attn = FlashAttention::kDisabled;
        CHECK(ValidateContextOptions(o).ok());
    }

    // Out-of-range enum values (e.g. from a cast) are rejected, not mapped.
    o = {};
    o.type_v = static_cast<KvCacheType>(99);
    CHECK(ValidateContextOptions(o).code == ErrorCode::kInvalidArgument);
    o = {};
    o.flash_attn = static_cast<FlashAttention>(-7);
    CHECK(ValidateContextOptions(o).code == ErrorCode::kInvalidArgument);

    // vocab-only loads create no context, so nothing is checked.
    o = {};
    o.vocab_only = true;
    o.type_v = KvCacheType::kQ4_0;
    o.flash_attn = FlashAttention::kDisabled;
    o.n_ubatch = 100000;
    CHECK(ValidateContextOptions(o).ok());
}

TEST_CASE("llamacpp wrapper: SplitMode names round-trip and reject invalid input") {
    const SplitMode all[] = {SplitMode::kNone, SplitMode::kLayer, SplitMode::kRow};
    for (const SplitMode m : all) {
        SplitMode parsed = m == SplitMode::kLayer ? SplitMode::kNone : SplitMode::kLayer;
        CHECK(ParseSplitMode(ToString(m), parsed));
        CHECK(parsed == m);
    }
    CHECK(ToString(SplitMode::kNone) == "none");
    CHECK(ToString(SplitMode::kLayer) == "layer");
    CHECK(ToString(SplitMode::kRow) == "row");
    CHECK(ToString(static_cast<SplitMode>(99)) == "unknown");

    SplitMode parsed = SplitMode::kLayer;
    CHECK(ParseSplitMode("NONE", parsed));
    CHECK(parsed == SplitMode::kNone);
    CHECK(ParseSplitMode("Layer", parsed));
    CHECK(parsed == SplitMode::kLayer);
    CHECK(ParseSplitMode("rOw", parsed));
    CHECK(parsed == SplitMode::kRow);

    for (const char* bad : {"", "tensor", "layers", "layer ", "gpu", "0"}) {
        CAPTURE(bad);
        SplitMode untouched = SplitMode::kRow;
        CHECK_FALSE(ParseSplitMode(bad, untouched));
        CHECK(untouched == SplitMode::kRow);
    }
}

TEST_CASE("llamacpp wrapper: placement option defaults and pure validation") {
    const LoadOptions d;
    CHECK(d.devices.empty());
    CHECK(d.main_gpu == 0);
    CHECK(d.split_mode == SplitMode::kLayer);
    CHECK(d.tensor_split.empty());
    CHECK_FALSE(d.use_mlock);
    CHECK(ValidatePlacementOptions(d).ok());

    // main_gpu must be >= 0.
    LoadOptions o;
    o.main_gpu = 2;
    CHECK(ValidatePlacementOptions(o).ok());
    o.main_gpu = -1;
    Status s = ValidatePlacementOptions(o);
    CHECK(s.code == ErrorCode::kInvalidArgument);
    CHECK(s.message.find("main_gpu") != std::string::npos);

    // Out-of-range split_mode enum is rejected.
    o = {};
    o.split_mode = static_cast<SplitMode>(42);
    CHECK(ValidatePlacementOptions(o).code == ErrorCode::kInvalidArgument);

    // Valid tensor_split ratios (including zero on one GPU + positive on another, and up to 16).
    o = {};
    o.tensor_split = {1.0F};
    CHECK(ValidatePlacementOptions(o).ok());
    o.tensor_split = {0.0F, 1.0F};
    CHECK(ValidatePlacementOptions(o).ok());
    o.tensor_split = {0.65F, 0.35F};
    CHECK(ValidatePlacementOptions(o).ok());
    o.tensor_split.assign(kMaxTensorSplitDevices, 1.0F);
    CHECK(ValidatePlacementOptions(o).ok());

    // Invalid tensor_split: NaN, +Inf, -Inf, negative, all-zero, > 16.
    o = {};
    o.tensor_split = {std::numeric_limits<float>::quiet_NaN(), 1.0F};
    CHECK(ValidatePlacementOptions(o).code == ErrorCode::kInvalidArgument);
    o.tensor_split = {std::numeric_limits<float>::infinity(), 1.0F};
    CHECK(ValidatePlacementOptions(o).code == ErrorCode::kInvalidArgument);
    o.tensor_split = {-std::numeric_limits<float>::infinity(), 1.0F};
    CHECK(ValidatePlacementOptions(o).code == ErrorCode::kInvalidArgument);
    o.tensor_split = {-0.1F, 1.0F};
    CHECK(ValidatePlacementOptions(o).code == ErrorCode::kInvalidArgument);
    o.tensor_split = {0.0F};
    CHECK(ValidatePlacementOptions(o).code == ErrorCode::kInvalidArgument);
    o.tensor_split = {0.0F, 0.0F};
    CHECK(ValidatePlacementOptions(o).code == ErrorCode::kInvalidArgument);
    o.tensor_split.assign(kMaxTensorSplitDevices + 1, 1.0F);
    CHECK(ValidatePlacementOptions(o).code == ErrorCode::kInvalidArgument);

    // Device list pure checks: non-empty strings, no NUL, max 16.
    o = {};
    o.devices = {"CUDA0", "CUDA1"};
    CHECK(ValidatePlacementOptions(o).ok());
    o.devices = {""};
    CHECK(ValidatePlacementOptions(o).code == ErrorCode::kInvalidArgument);
    o.devices = {"CUDA0", ""};
    CHECK(ValidatePlacementOptions(o).code == ErrorCode::kInvalidArgument);
    std::string with_nul = "CUDA0";
    with_nul[4] = '\0';
    o.devices = {with_nul};
    CHECK(ValidatePlacementOptions(o).code == ErrorCode::kInvalidArgument);
    o.devices.assign(kMaxTensorSplitDevices + 1, "CUDA0");
    CHECK(ValidatePlacementOptions(o).code == ErrorCode::kInvalidArgument);

    // use_mlock is always accepted by pure validation.
    o = {};
    o.use_mlock = true;
    CHECK(ValidatePlacementOptions(o).ok());
}

TEST_CASE("llamacpp wrapper: SpeculativeType names round-trip and new context options validate") {
    const SpeculativeType all[] = {SpeculativeType::kNone, SpeculativeType::kAuto, SpeculativeType::kNgram,
                                   SpeculativeType::kNgramMod, SpeculativeType::kDraftMtp};
    for (const SpeculativeType s : all) {
        SpeculativeType parsed = s == SpeculativeType::kNone ? SpeculativeType::kAuto : SpeculativeType::kNone;
        CHECK(ParseSpeculativeType(ToString(s), parsed));
        CHECK(parsed == s);
    }
    SpeculativeType sp = SpeculativeType::kNone;
    CHECK(ParseSpeculativeType("NGRAM-MOD", sp));
    CHECK(sp == SpeculativeType::kNgramMod);
    CHECK(ParseSpeculativeType("Draft-MTP", sp));
    CHECK(sp == SpeculativeType::kDraftMtp);
    for (const char* bad : {"", "mtp", "ngram_mod", "eagle", "none "}) {
        SpeculativeType untouched = SpeculativeType::kAuto;
        CHECK_FALSE(ParseSpeculativeType(bad, untouched));
        CHECK(untouched == SpeculativeType::kAuto);
    }

    // Extended KV cache type names parse cleanly; support matches compile-time ggml flags.
    KvCacheType ext = KvCacheType::kF16;
    CHECK(ParseKvCacheType("f8_e4m3", ext));
    CHECK(ext == KvCacheType::kF8_E4M3);
    CHECK(ParseKvCacheType("q2_0", ext));
    CHECK(ext == KvCacheType::kQ2_0);
    CHECK(ParseKvCacheType("PQ2_0", ext));
    CHECK(ext == KvCacheType::kPQ2_0);
    CHECK(ParseKvCacheType("pq2_0m", ext));
    CHECK(ext == KvCacheType::kPQ2_0);
    CHECK(IsQuantized(KvCacheType::kQ2_0));
    CHECK(IsQuantized(KvCacheType::kPQ2_0));

    LoadOptions o;
    CHECK(o.use_mmap);
    CHECK(o.kv_unified);
    CHECK(o.prefix_cache);
    CHECK(o.n_slots == 1u);
    CHECK(o.spec_type == "none");
    CHECK(o.spec_draft_max == 0);
    CHECK(ValidateContextOptions(o).ok());

    o.n_slots = 0;
    CHECK(ValidateContextOptions(o).code == ErrorCode::kInvalidArgument);
    o.n_slots = kMaxSlots;
    CHECK(ValidateContextOptions(o).ok());
    o.n_slots = kMaxSlots + 1;
    CHECK(ValidateContextOptions(o).code == ErrorCode::kInvalidArgument);

    o = {};
    o.spec_type = "ngram-mod";
    o.spec_draft_max = 8;
    CHECK(ValidateContextOptions(o).ok());
    o.spec_type = "bogus";
    CHECK(ValidateContextOptions(o).code == ErrorCode::kInvalidArgument);
    o.spec_type = "auto";
    o.spec_draft_max = -1;
    CHECK(ValidateContextOptions(o).code == ErrorCode::kInvalidArgument);
    o.spec_draft_max = kMaxSpecDraftTokens;
    CHECK(ValidateContextOptions(o).ok());
    o.spec_draft_max = kMaxSpecDraftTokens + 1;
    CHECK(ValidateContextOptions(o).code == ErrorCode::kInvalidArgument);
}

TEST_CASE("llamacpp wrapper: prefix cache LCP and multi-slot selection") {
    const std::vector<Token> a{1, 2, 3, 4, 5};
    const std::vector<Token> b{1, 2, 3, 9, 10};
    CHECK(LongestCommonPrefix(a, b) == 3u);
    CHECK(LongestCommonPrefix(a, a) == 5u);
    CHECK(LongestCommonPrefix({}, a) == 0u);
    const std::vector<Token> disjoint{9, 2};
    CHECK(LongestCommonPrefix(disjoint, a) == 0u);

    std::vector<PrefixSlotMeta> slots(3);
    slots[0] = {0, {10, 20, 30, 40, 50}, "sess-a", "", 10, {}, false, 0};
    slots[1] = {1, {10, 20, 30, 99}, "sess-b", "", 20, {}, false, 0};
    slots[2] = {2, {7, 8, 9}, "", "", 5, {}, false, 0};

    // Exact session_key match takes precedence even when another slot has a longer prefix.
    {
        const std::vector<Token> prompt{10, 20, 30, 40, 50, 60};
        const SlotSelection sel = SelectPrefixSlot(slots, prompt, "sess-b");
        CHECK(sel.slot_index == 1u);
        CHECK(sel.matched_prefix == 3u);
    }

    // Identical prompt clamps matched_prefix to prompt.size() - 1 so >= 1 token is decoded.
    {
        const std::vector<Token> prompt{10, 20, 30, 40, 50};
        const SlotSelection sel = SelectPrefixSlot(slots, prompt, "sess-a");
        CHECK(sel.slot_index == 0u);
        CHECK(sel.matched_prefix == 4u);
    }

    // Single-token prompt always clamps matched_prefix to 0.
    {
        const std::vector<Token> prompt{10};
        const SlotSelection sel = SelectPrefixSlot(slots, prompt, "sess-a");
        CHECK(sel.slot_index == 0u);
        CHECK(sel.matched_prefix == 0u);
    }

    // Without session_key, picks longest common prefix.
    {
        const std::vector<Token> prompt{10, 20, 30, 40, 77};
        const SlotSelection sel = SelectPrefixSlot(slots, prompt, "");
        CHECK(sel.slot_index == 0u);
        CHECK(sel.matched_prefix == 4u);
    }

    // With no session_key and no prefix overlap, evicts LRU slot (slot 2, last_used=5).
    {
        const std::vector<Token> prompt{99, 98, 97};
        const SlotSelection sel = SelectPrefixSlot(slots, prompt, "");
        CHECK(sel.slot_index == 2u);
        CHECK(sel.matched_prefix == 0u);
    }
}

TEST_CASE("llamacpp wrapper: NgramMatcher drafts 4-gram and 3-gram continuations") {
    NgramMatcher matcher(/*exact_scan_fallback=*/false);
    // History repeats [10, 20, 30, 40] -> [50, 60, 70] and [20, 30, 40] -> [99] earlier.
    const std::vector<Token> history{
        1, 20, 30, 40, 99, 2, 10, 20, 30, 40, 50, 60, 70, 3, 10, 20, 30, 40,
    };
    // Index everything strictly before the current tail position (history.size() - 1).
    matcher.IndexRange(history, 0, history.size() - 1);

    std::vector<Token> draft;
    matcher.Draft(history, 4, draft);
    REQUIRE(draft.size() == 4u);
    const std::vector<Token> expected4{50, 60, 70, 3};
    CHECK(draft == expected4);

    // Respects max_draft limit.
    matcher.Draft(history, 2, draft);
    const std::vector<Token> expected2{50, 60};
    CHECK(draft == expected2);

    // 3-gram fallback when 4-gram differs.
    const std::vector<Token> history3{
        5, 11, 12, 13, 41, 42, 43, 9, 11, 12, 13,
    };
    matcher.Reset();
    matcher.IndexRange(history3, 0, history3.size() - 1);
    matcher.Draft(history3, 3, draft);
    const std::vector<Token> expected3{41, 42, 43};
    CHECK(draft == expected3);

    // Short history (< 3 tokens) produces empty draft cleanly.
    matcher.Draft(std::vector<Token>{1, 2}, 4, draft);
    CHECK(draft.empty());
}

TEST_CASE("llamacpp wrapper: AdaptiveDraftController throttles on low acceptance and recovers") {
    AdaptiveDraftController ctrl(8);
    CHECK(ctrl.NextDraftLength() == 8);
    CHECK_FALSE(ctrl.paused());

    // Repeated zero acceptance triggers brief pause after warmup (>= 3 steps, >= 8 drafted).
    ctrl.Observe(4, 0);
    ctrl.Observe(4, 0);
    ctrl.Observe(4, 0);
    CHECK(ctrl.paused());
    CHECK(ctrl.NextDraftLength() == 0);

    // Stepping through cooldown resumes with a small probe.
    for (int i = 0; i < 8; ++i) ctrl.NoteSkippedStep();
    CHECK_FALSE(ctrl.paused());
    CHECK(ctrl.NextDraftLength() == 2);

    // Full acceptance on probe recovers and ramps back up toward max_draft.
    ctrl.Observe(2, 2);
    CHECK(ctrl.NextDraftLength() > 2);
    for (int i = 0; i < 4; ++i) ctrl.Observe(ctrl.NextDraftLength(), ctrl.NextDraftLength());
    CHECK(ctrl.NextDraftLength() == 8);
}

TEST_CASE("llamacpp wrapper: NgramModTable chains across turns, enforces n_min, and resets on low streak") {
    // Small table & match length for deterministic unit testing.
    NgramModTable table(/*n_match=*/4, /*table_size=*/4096, /*n_min=*/6, /*n_max=*/12);
    CHECK(table.n_match() == 4u);
    CHECK(table.n_min() == 6u);
    CHECK(table.n_max() == 12u);

    // Turn 1 indexes a sequence of 20 tokens [100..119].
    std::vector<Token> turn1;
    for (Token t = 100; t < 120; ++t) turn1.push_back(t);
    table.BeginRequest(turn1);
    CHECK(table.used() == 16u);

    // Turn 2 starts with the same 4-token seed [100, 101, 102] + id_last=103:
    // persistent table chains 12 tokens [104..115] across requests.
    const std::vector<Token> turn2_prompt{100, 101, 102};
    table.BeginRequest(turn2_prompt);
    std::vector<Token> draft;
    table.Draft(turn2_prompt, /*id_last=*/103, /*max_draft=*/12, draft);
    REQUIRE(draft.size() == 12u);
    for (std::size_t i = 0; i < draft.size(); ++i) {
        CHECK(draft[i] == static_cast<Token>(104 + i));
    }

    // Chain shorter than n_min (only 3 tokens available from seed [113,114,115]+116 -> 117,118,119) is rejected.
    const std::vector<Token> tail_hist{113, 114, 115};
    table.Draft(tail_hist, /*id_last=*/116, /*max_draft=*/12, draft);
    CHECK(draft.empty());

    // Five consecutive low-acceptance rounds (<25%) reset the table cleanly.
    for (int i = 0; i < 4; ++i) {
        CHECK_FALSE(table.Observe(12, 0));
        CHECK(table.used() > 0u);
    }
    CHECK(table.Observe(12, 0));
    CHECK(table.used() == 0u);
    table.Draft(turn2_prompt, /*id_last=*/103, /*max_draft=*/12, draft);
    CHECK(draft.empty());
}

#ifdef SONDER_LLAMACPP_VOCAB_DIR
namespace {

std::size_t CountAllowed(const std::vector<std::uint8_t>& allowed) {
    std::size_t n = 0;
    for (const std::uint8_t a : allowed) n += a != 0 ? 1U : 0U;
    return n;
}

SamplingParams LazyToolCallParams() {
    SamplingParams p;
    p.grammar = "root ::= \"<tool_call>\" [a-z]+";
    p.grammar_lazy = true;
    p.trigger_patterns = {"[\\s\\S]*?(<tool_call>[\\s\\S]*)"};
    return p;
}

}  // namespace

TEST_CASE("llamacpp lazy grammar: masks logits only after the trigger (vocab-only)") {
    LlamaCppBackend be;
    LoadOptions opts;
    opts.model_path = std::string(SONDER_LLAMACPP_VOCAB_DIR) + "/ggml-vocab-llama-bpe.gguf";
    opts.vocab_only = true;
    REQUIRE(be.Load(opts).ok());

    const SamplingParams lazy = LazyToolCallParams();
    std::vector<std::uint8_t> before;
    REQUIRE(be.ProbeGrammarMask(lazy, {}, before).ok());
    REQUIRE_FALSE(before.empty());
    CHECK(CountAllowed(before) == before.size());  // dormant: nothing masked

    std::vector<Token> chatter;
    REQUIRE(be.Tokenize("hello there", false, chatter).ok());
    std::vector<std::uint8_t> still;
    REQUIRE(be.ProbeGrammarMask(lazy, chatter, still).ok());
    CHECK(CountAllowed(still) == still.size());  // non-trigger text leaves it dormant

    std::vector<Token> trigger;
    REQUIRE(be.Tokenize("<tool_call>", false, trigger).ok());
    std::vector<std::uint8_t> after;
    REQUIRE(be.ProbeGrammarMask(lazy, trigger, after).ok());
    CHECK(CountAllowed(after) > 0);
    CHECK(CountAllowed(after) < after.size() / 2);  // grammar now active: only [a-z]+ continuations remain

    // The same grammar without laziness masks from the first token.
    SamplingParams eager = lazy;
    eager.grammar_lazy = false;
    std::vector<std::uint8_t> eager_mask;
    REQUIRE(be.ProbeGrammarMask(eager, {}, eager_mask).ok());
    CHECK(CountAllowed(eager_mask) < eager_mask.size());
    be.Unload();
}

TEST_CASE("llamacpp lazy grammar: invalid inputs return kInvalidArgument (vocab-only)") {
    LlamaCppBackend be;
    LoadOptions opts;
    opts.model_path = std::string(SONDER_LLAMACPP_VOCAB_DIR) + "/ggml-vocab-llama-bpe.gguf";
    opts.vocab_only = true;
    REQUIRE(be.Load(opts).ok());
    std::vector<std::uint8_t> mask;

    SamplingParams bad_grammar = LazyToolCallParams();
    bad_grammar.grammar = "root ::= (";
    CHECK(be.ProbeGrammarMask(bad_grammar, {}, mask).code == ErrorCode::kInvalidArgument);

    SamplingParams no_trigger = LazyToolCallParams();
    no_trigger.trigger_patterns.clear();
    CHECK(be.ProbeGrammarMask(no_trigger, {}, mask).code == ErrorCode::kInvalidArgument);

    SamplingParams bad_regex = LazyToolCallParams();
    bad_regex.trigger_patterns = {"([unclosed"};
    CHECK(be.ProbeGrammarMask(bad_regex, {}, mask).code == ErrorCode::kInvalidArgument);

    // "<tool_call>" is plain text in this vocab, so it tokenizes to several ids.
    SamplingParams multi = LazyToolCallParams();
    multi.preserved_tokens = {"<tool_call>"};
    CHECK(be.ProbeGrammarMask(multi, {}, mask).code == ErrorCode::kInvalidArgument);

    SamplingParams single = LazyToolCallParams();
    single.preserved_tokens = {"a"};
    CHECK(be.ProbeGrammarMask(single, {}, mask).ok());
    be.Unload();
}
TEST_CASE("llamacpp lazy grammar: captured text violating the grammar returns an error, not an exception (vocab-only)") {
    LlamaCppBackend be;
    LoadOptions opts;
    opts.model_path = std::string(SONDER_LLAMACPP_VOCAB_DIR) + "/ggml-vocab-llama-bpe.gguf";
    opts.vocab_only = true;
    REQUIRE(be.Load(opts).ok());

    // The trigger fires inside this text and the captured text ("<tool_call>1...") is replayed into
    // the grammar, which only allows [a-z]+ after the tag: llama.cpp throws std::runtime_error.
    std::vector<Token> violating;
    REQUIRE(be.Tokenize("<tool_call>1", false, violating).ok());
    std::vector<std::uint8_t> mask(3, 1);
    Status st = Status::Ok();
    CHECK_NOTHROW(st = be.ProbeGrammarMask(LazyToolCallParams(), violating, mask));
    CHECK(st.code == ErrorCode::kDecodeFailed);
    CHECK(mask.empty());

    // A conforming continuation still succeeds.
    std::vector<Token> fine;
    REQUIRE(be.Tokenize("<tool_call>abc", false, fine).ok());
    CHECK_NOTHROW(st = be.ProbeGrammarMask(LazyToolCallParams(), fine, mask));
    CHECK(st.ok());
    be.Unload();
}
namespace {

LlamaCppBackend& LoadedBpeBackend(LlamaCppBackend& be) {
    LoadOptions opts;
    opts.model_path = std::string(SONDER_LLAMACPP_VOCAB_DIR) + "/ggml-vocab-llama-bpe.gguf";
    opts.vocab_only = true;
    REQUIRE(be.Load(opts).ok());
    return be;
}

SamplingParams HelloParams() {
    SamplingParams p;
    p.grammar = "root ::= \"hello\" [a-z]+";
    return p;
}

}  // namespace

TEST_CASE("llamacpp grammar prefill: accepted prefill advances the grammar (vocab-only)") {
    LlamaCppBackend be;
    LoadedBpeBackend(be);
    std::vector<Token> hello;
    REQUIRE(be.Tokenize("hello", false, hello).ok());
    REQUIRE_FALSE(hello.empty());

    SamplingParams prefilled = HelloParams();
    prefilled.grammar_prefill = hello;
    std::vector<std::uint8_t> via_prefill;
    REQUIRE(be.ProbeGrammarMask(prefilled, {}, via_prefill).ok());

    std::vector<std::uint8_t> via_accept;
    REQUIRE(be.ProbeGrammarMask(HelloParams(), hello, via_accept).ok());
    CHECK(via_prefill == via_accept);  // identical to accepting the tokens by hand

    std::vector<std::uint8_t> fresh;
    REQUIRE(be.ProbeGrammarMask(HelloParams(), {}, fresh).ok());
    CHECK(via_prefill != fresh);  // and not the rebuilt, un-prefilled grammar
    be.Unload();
}

TEST_CASE("llamacpp grammar prefill: rejected, out-of-range and EOG tokens rebuild without prefill (vocab-only)") {
    LlamaCppBackend be;
    LoadedBpeBackend(be);
    std::vector<std::uint8_t> fresh;
    REQUIRE(be.ProbeGrammarMask(HelloParams(), {}, fresh).ok());

    std::vector<Token> wrong;
    REQUIRE(be.Tokenize("xyz", false, wrong).ok());
    REQUIRE_FALSE(wrong.empty());
    std::vector<Token> eog;
    REQUIRE(be.Tokenize("<|eot_id|>", false, eog, /*parse_special=*/true).ok());
    REQUIRE(eog.size() == 1u);
    std::vector<Token> hello;
    REQUIRE(be.Tokenize("hello", false, hello).ok());
    std::vector<Token> hello_then_eog = hello;
    hello_then_eog.push_back(eog[0]);  // grammar stack is non-empty here; accepting EOG would GGML_ABORT

    const std::vector<std::vector<Token>> cases{wrong, eog, hello_then_eog, {-1}, {0x7fffffff}};
    for (const std::vector<Token>& prefill : cases) {
        SamplingParams p = HelloParams();
        p.grammar_prefill = prefill;
        std::vector<std::uint8_t> mask;
        REQUIRE(be.ProbeGrammarMask(p, {}, mask).ok());
        CHECK(mask == fresh);
    }
    be.Unload();
}

TEST_CASE("llamacpp grammar prefill: requires a non-lazy grammar (vocab-only)") {
    LlamaCppBackend be;
    LoadedBpeBackend(be);
    std::vector<Token> hello;
    REQUIRE(be.Tokenize("hello", false, hello).ok());
    std::vector<std::uint8_t> mask;

    SamplingParams no_grammar;
    no_grammar.grammar_prefill = hello;
    CHECK(be.ProbeGrammarMask(no_grammar, {}, mask).code == ErrorCode::kInvalidArgument);

    SamplingParams lazy = LazyToolCallParams();
    lazy.grammar_prefill = hello;
    CHECK(be.ProbeGrammarMask(lazy, {}, mask).code == ErrorCode::kInvalidArgument);
    be.Unload();
}

TEST_CASE("llamacpp ProbeGrammarAccepts: agrees with ProbeGrammarMask without computing a mask (vocab-only)") {
    {
        LlamaCppBackend unloaded;
        const std::vector<Token> none;
        CHECK(unloaded.ProbeGrammarAccepts(HelloParams(), none).code == ErrorCode::kNotLoaded);
    }
    LlamaCppBackend be;
    LoadedBpeBackend(be);
    std::vector<Token> hello;
    REQUIRE(be.Tokenize("hello", false, hello).ok());
    std::vector<Token> hello_abc;
    REQUIRE(be.Tokenize("helloabc", false, hello_abc).ok());
    std::vector<Token> wrong;
    REQUIRE(be.Tokenize("xyz", false, wrong).ok());
    std::vector<Token> lazy_ok;
    REQUIRE(be.Tokenize("<tool_call>abc", false, lazy_ok).ok());
    std::vector<Token> lazy_bad;
    REQUIRE(be.Tokenize("<tool_call>1", false, lazy_bad).ok());

    struct Case {
        SamplingParams params;
        std::vector<Token> tokens;
        bool accepted;
    };
    const std::vector<Case> cases{
        {HelloParams(), {}, true},          {HelloParams(), hello, true},          {HelloParams(), hello_abc, true},
        {HelloParams(), wrong, false},      {LazyToolCallParams(), lazy_ok, true}, {LazyToolCallParams(), lazy_bad, false},
        {SamplingParams{}, wrong, true},  // no grammar: every sequence is accepted
    };
    for (std::size_t i = 0; i < cases.size(); ++i) {
        CAPTURE(i);
        const Case& c = cases[i];
        std::vector<std::uint8_t> mask;
        const Status via_mask = be.ProbeGrammarMask(c.params, c.tokens, mask);
        const Status via_accept = be.ProbeGrammarAccepts(c.params, c.tokens);
        CHECK(via_accept.ok() == c.accepted);
        CHECK(via_accept.ok() == via_mask.ok());
        CHECK(via_accept.code == via_mask.code);
        if (!c.accepted) CHECK(via_accept.code == ErrorCode::kDecodeFailed);
    }
    // Invalid inputs fail the same way as the mask probe.
    CHECK(be.ProbeGrammarAccepts(HelloParams(), std::vector<Token>{-1}).code == ErrorCode::kInvalidArgument);
    SamplingParams bad = HelloParams();
    bad.grammar = "root ::= (";
    CHECK(be.ProbeGrammarAccepts(bad, hello).code == ErrorCode::kInvalidArgument);
    be.Unload();
}

TEST_CASE("llamacpp lazy grammar: a replay failure is deterministic, so a restored retry cannot recover (vocab-only)") {
    LlamaCppBackend be;
    LoadedBpeBackend(be);
    std::vector<Token> violating;
    REQUIRE(be.Tokenize("<tool_call>1", false, violating).ok());
    // Rebuilding the sampler and replaying the same tokens (what a snapshot restore amounts to)
    // fails identically every time; this is why the speculative step does not retry.
    for (int attempt = 0; attempt < 3; ++attempt) {
        std::vector<std::uint8_t> mask;
        CHECK(be.ProbeGrammarMask(LazyToolCallParams(), violating, mask).code == ErrorCode::kDecodeFailed);
    }
    be.Unload();
}
#endif

namespace {

DeviceInfo MockDev(const char* name, const char* desc, DeviceKind kind, std::uint64_t total, const char* id = "") {
    DeviceInfo d;
    d.name = name;
    d.description = desc;
    d.kind = kind;
    d.memory_total_bytes = total;
    d.device_id = id;
    return d;
}

constexpr std::uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

std::vector<DeviceInfo> MockMainPc() {
    return {
        MockDev("CUDA0", "RTX 5070 Ti", DeviceKind::kGpu, 16 * kGiB, "00000000:01:00.0"),
        MockDev("Vulkan0", "RTX 5070 Ti", DeviceKind::kGpu, 16 * kGiB, "0000:01:00.0"),
        MockDev("Vulkan1", "Radeon 780M", DeviceKind::kIntegratedGpu, 8 * kGiB, "0000:c5:00.0"),
        MockDev("CPU", "Ryzen", DeviceKind::kCpu, 31 * kGiB),
    };
}

std::string MakeUniqueTempGgufPath(const std::string& name) {
    static std::atomic<unsigned> counter{0};
    const std::string unique = std::to_string(static_cast<unsigned long long>(
                                   std::chrono::steady_clock::now().time_since_epoch().count())) +
                               "_" + std::to_string(counter.fetch_add(1)) + "_" + name;
    const std::u8string u = (std::filesystem::temp_directory_path() / unique).u8string();
    return std::string(u.begin(), u.end());
}

// Writes a metadata-only GGUF (no tensors) carrying the given u32 keys.
std::string WriteTinyMetadataGguf(const std::string& name, const std::vector<std::string>& u32_keys) {
    const std::string path = MakeUniqueTempGgufPath(name);
    gguf_context* g = gguf_init_empty();
    REQUIRE(g != nullptr);
    gguf_set_val_str(g, "general.architecture", "llama");
    for (const std::string& k : u32_keys) gguf_set_val_u32(g, k.c_str(), 1U);
    const bool written = gguf_write_to_file(g, path.c_str(), /*only_meta=*/true);
    gguf_free(g);
    REQUIRE(written);
    return path;
}

enum class SyntheticSmokeWeights {
    kZero,
    kNaN,
    kRepeatToken,
    kImmediateEog,
    kVariedCycle,
};

// Writes a tiny 1-layer F32 Llama GGUF (~30 KiB) whose GPT-2 vocab covers every
// character of the startup smoke prompt ("The capital of France is").
std::string WriteSyntheticSmokeLlamaGguf(const std::string& name, SyntheticSmokeWeights mode,
                                         std::uint32_t pooling_type = 0u) {
    struct GgufDeleter {
        void operator()(gguf_context* ctx) const noexcept {
            if (ctx != nullptr) gguf_free(ctx);
        }
    };
    struct GgmlDeleter {
        void operator()(ggml_context* ctx) const noexcept {
            if (ctx != nullptr) ggml_free(ctx);
        }
    };

    constexpr std::int64_t kEmbd = 32;
    constexpr std::int64_t kHead = 1;
    constexpr std::int64_t kHeadKv = 1;
    constexpr std::int64_t kFf = 32;
    constexpr std::int64_t kVocab = 18;

    std::unique_ptr<gguf_context, GgufDeleter> ctx(gguf_init_empty());
    REQUIRE(ctx != nullptr);
    gguf_set_val_str(ctx.get(), "general.architecture", "llama");
    gguf_set_val_str(ctx.get(), "general.name", "smoke-test-tiny-llama");
    gguf_set_val_u32(ctx.get(), "llama.context_length", 128u);
    gguf_set_val_u32(ctx.get(), "llama.embedding_length", static_cast<std::uint32_t>(kEmbd));
    gguf_set_val_u32(ctx.get(), "llama.block_count", 1u);
    gguf_set_val_u32(ctx.get(), "llama.feed_forward_length", static_cast<std::uint32_t>(kFf));
    gguf_set_val_u32(ctx.get(), "llama.attention.head_count", static_cast<std::uint32_t>(kHead));
    gguf_set_val_u32(ctx.get(), "llama.attention.head_count_kv", static_cast<std::uint32_t>(kHeadKv));
    gguf_set_val_f32(ctx.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    if (pooling_type != 0u) {
        gguf_set_val_u32(ctx.get(), "llama.pooling_type", pooling_type);
    }

    gguf_set_val_str(ctx.get(), "tokenizer.ggml.model", "gpt2");
    const char* tokens[kVocab] = {
        "<|endoftext|>", "T", "h", "e", "\xC4\xA0", "c", "a", "p", "i",
        "t",             "l", "o", "f", "F",        "r", "n", "s", "Th",
    };
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.tokens", tokens, kVocab);
    std::int32_t token_types[kVocab];
    token_types[0] = 3;  // control / EOG
    for (std::int64_t i = 1; i < kVocab; ++i) token_types[i] = 1;
    gguf_set_arr_data(ctx.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types, kVocab);
    const char* merges[1] = {"T h"};
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(ctx.get(), "tokenizer.ggml.eos_token_id", 0u);

    ggml_init_params gparams{std::size_t{4} << 20, nullptr, /*no_alloc=*/false};
    std::unique_ptr<ggml_context, GgmlDeleter> gctx(ggml_init(gparams));
    REQUIRE(gctx != nullptr);

    auto add_1d = [&](const char* tname, std::int64_t n0) -> ggml_tensor* {
        ggml_tensor* t = ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, n0);
        REQUIRE(t != nullptr);
        ggml_set_name(t, tname);
        ggml_set_zero(t);
        gguf_add_tensor(ctx.get(), t);
        return t;
    };
    auto add_2d = [&](const char* tname, std::int64_t n0, std::int64_t n1) -> ggml_tensor* {
        ggml_tensor* t = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, n0, n1);
        REQUIRE(t != nullptr);
        ggml_set_name(t, tname);
        ggml_set_zero(t);
        gguf_add_tensor(ctx.get(), t);
        return t;
    };

    ggml_tensor* tok_embd = add_2d("token_embd.weight", kEmbd, kVocab);
    ggml_tensor* out_norm = add_1d("output_norm.weight", kEmbd);
    ggml_tensor* out_w = add_2d("output.weight", kEmbd, kVocab);

    add_1d("blk.0.attn_norm.weight", kEmbd);
    add_2d("blk.0.attn_q.weight", kEmbd, kEmbd);
    add_2d("blk.0.attn_k.weight", kEmbd, kEmbd);
    add_2d("blk.0.attn_v.weight", kEmbd, kEmbd);
    add_2d("blk.0.attn_output.weight", kEmbd, kEmbd);
    add_1d("blk.0.ffn_norm.weight", kEmbd);
    add_2d("blk.0.ffn_gate.weight", kEmbd, kFf);
    add_2d("blk.0.ffn_down.weight", kFf, kEmbd);
    add_2d("blk.0.ffn_up.weight", kEmbd, kFf);

    auto* emb_f = static_cast<float*>(tok_embd->data);
    auto* norm_f = static_cast<float*>(out_norm->data);
    auto* out_f = static_cast<float*>(out_w->data);

    switch (mode) {
        case SyntheticSmokeWeights::kZero: break;
        case SyntheticSmokeWeights::kNaN:
            for (std::int64_t i = 0; i < kEmbd; ++i) norm_f[i] = std::numeric_limits<float>::quiet_NaN();
            for (std::int64_t i = 0; i < kEmbd * kVocab; ++i) emb_f[i] = 1.0f;
            for (std::int64_t i = 0; i < kEmbd * kVocab; ++i) out_f[i] = 1.0f;
            break;
        case SyntheticSmokeWeights::kRepeatToken:
            // All layer deltas are 0; residual carries positive embedding to output_norm (=1) -> output.weight.
            // Row 1 ("T", non-EOS) has +1 weights while all other rows are 0 -> token 1 repeats every step.
            for (std::int64_t i = 0; i < kEmbd; ++i) norm_f[i] = 1.0f;
            for (std::int64_t i = 0; i < kEmbd * kVocab; ++i) emb_f[i] = 1.0f;
            for (std::int64_t i = 0; i < kEmbd; ++i) out_f[1 * kEmbd + i] = 1.0f;
            break;
        case SyntheticSmokeWeights::kImmediateEog:
            // Row 0 ("<|endoftext|>", EOS/EOG) is the only nonzero row -> step 0 emits EOG immediately.
            for (std::int64_t i = 0; i < kEmbd; ++i) norm_f[i] = 1.0f;
            for (std::int64_t i = 0; i < kEmbd * kVocab; ++i) emb_f[i] = 1.0f;
            for (std::int64_t i = 0; i < kEmbd; ++i) out_f[0 * kEmbd + i] = 1.0f;
            break;
        case SyntheticSmokeWeights::kVariedCycle:
            // Row t of token_embd is unit vector e_t; row next(t) (cyclic over 1..kVocab-1) of output.weight
            // is e_t -> each greedy step produces a sharp finite logit peak at a distinct next non-EOS token.
            for (std::int64_t i = 0; i < kEmbd; ++i) norm_f[i] = 1.0f;
            for (std::int64_t t = 0; t < kVocab; ++t) {
                emb_f[t * kEmbd + t] = 1.0f;
                const std::int64_t next_tok = (t % (kVocab - 1)) + 1;
                out_f[next_tok * kEmbd + t] = 1.0f;
            }
            break;
    }

    const std::string path = MakeUniqueTempGgufPath(name);
    REQUIRE(gguf_write_to_file(ctx.get(), path.c_str(), /*only_meta=*/false));
    return path;
}

}  // namespace

TEST_CASE("NAT-07 NormalizePciBusId canonicalizes 8-digit CUDA and 4-digit Vulkan PCI BDF strings") {
    CHECK(NormalizePciBusId("") == "");
    CHECK(NormalizePciBusId("   ") == "");
    CHECK(NormalizePciBusId("00000000:01:00.0") == "0000:01:00.0");
    CHECK(NormalizePciBusId("0000:01:00.0") == "0000:01:00.0");
    CHECK(NormalizePciBusId("0000:C5:00.0") == "0000:c5:00.0");
    CHECK(NormalizePciBusId("00010000:0A:1F.3") == "10000:0a:1f.3");
    CHECK(NormalizePciBusId("00000000:01:00.0-v0") == "0000:01:00.0-v0");
    CHECK(NormalizePciBusId("00000000:01:00.0-V1") == "0000:01:00.0-v1");
    CHECK(NormalizePciBusId("Apple-M4-Max") == "apple-m4-max");
}

TEST_CASE("NAT-07 SelectDevices: auto mode skips iGPU and deduplicates CUDA0 and Vulkan0") {
    DeviceSelection sel;
    REQUIRE(SelectDevices(MockMainPc(), {}, &sel).ok());
    CHECK(sel.names == std::vector<std::string>{"CUDA0"});
    CHECK(sel.main_gpu == 0);
    CHECK(sel.tensor_split.empty());
    CHECK(sel.notes.size() == 2u);  // Vulkan0 duplicate, Vulkan1 iGPU

    // Non-Vulkan native backend wins regardless of enumeration order.
    std::vector<DeviceInfo> rev = MockMainPc();
    std::swap(rev[0], rev[1]);
    REQUIRE(SelectDevices(rev, {}, &sel).ok());
    CHECK(sel.names == std::vector<std::string>{"CUDA0"});

    // ROCm also beats Vulkan on AMD discrete GPUs.
    const std::vector<DeviceInfo> node1{
        MockDev("Vulkan0", "AMD Radeon RX 9060 XT", DeviceKind::kGpu, 16 * kGiB, "0000:03:00.0"),
        MockDev("ROCm0", "AMD Radeon RX 9060 XT", DeviceKind::kGpu, 16 * kGiB, "00000000:03:00.0"),
        MockDev("Vulkan1", "AMD Radeon 780M", DeviceKind::kIntegratedGpu, 8 * kGiB, "0000:c5:00.0"),
    };
    REQUIRE(SelectDevices(node1, {}, &sel).ok());
    CHECK(sel.names == std::vector<std::string>{"ROCm0"});
}

TEST_CASE("NAT-07 SelectDevices: auto mode without discrete GPU is CPU-only and rejects tensor_split or main_gpu") {
    const std::vector<DeviceInfo> igpu_only{
        MockDev("Vulkan0", "Radeon 780M", DeviceKind::kIntegratedGpu, 8 * kGiB, "0000:c5:00.0"),
        MockDev("CPU", "Ryzen", DeviceKind::kCpu, 31 * kGiB),
    };
    DeviceSelection sel;
    REQUIRE(SelectDevices(igpu_only, {}, &sel).ok());
    CHECK(sel.names.empty());

    // Without a discrete GPU, tensor_split and non-zero main_gpu fail closed.
    CHECK(SelectDevices(igpu_only, {}, {0.6F, 0.4F}, 0, &sel).code == ErrorCode::kInvalidArgument);
    CHECK(SelectDevices(igpu_only, {}, {1.0F}, 0, &sel).code == ErrorCode::kInvalidArgument);
    CHECK(SelectDevices(igpu_only, {}, {}, 1, &sel).code == ErrorCode::kInvalidArgument);
    CHECK(SelectDevices({MockDev("CPU", "Ryzen", DeviceKind::kCpu, 31 * kGiB)}, {}, {1.0F}, 0, &sel).code ==
          ErrorCode::kInvalidArgument);
}

TEST_CASE("NAT-07 SelectDevices: distinct cards on one backend stay and fallback dedup matches description and memory") {
    DeviceSelection sel;
    // Identical description and memory on the same backend are two physical cards.
    REQUIRE(SelectDevices({MockDev("CUDA0", "RTX 3090", DeviceKind::kGpu, 24 * kGiB),
                           MockDev("CUDA1", "RTX 3090", DeviceKind::kGpu, 24 * kGiB)},
                          {}, &sel)
                .ok());
    CHECK(sel.names == std::vector<std::string>{"CUDA0", "CUDA1"});

    // Differing PCI bus IDs are always distinct even across backends.
    REQUIRE(SelectDevices({MockDev("CUDA0", "RTX 3090", DeviceKind::kGpu, 24 * kGiB, "0000:01:00.0"),
                           MockDev("Vulkan1", "RTX 3090", DeviceKind::kGpu, 24 * kGiB, "0000:02:00.0")},
                          {}, &sel)
                .ok());
    CHECK(sel.names.size() == 2u);

    // Missing device_id on one or both sides falls back to cross-backend description + memory.
    REQUIRE(SelectDevices({MockDev("Vulkan0", "RTX 5070 Ti", DeviceKind::kGpu, 16 * kGiB),
                           MockDev("CUDA0", "RTX 5070 Ti", DeviceKind::kGpu, 16 * kGiB, "0000:01:00.0")},
                          {}, &sel)
                .ok());
    CHECK(sel.names == std::vector<std::string>{"CUDA0"});

    // Different total memory stays distinct when one id is missing.
    REQUIRE(SelectDevices({MockDev("CUDA0", "RTX 5070 Ti", DeviceKind::kGpu, 16 * kGiB, "0000:01:00.0"),
                           MockDev("Vulkan0", "RTX 5070 Ti", DeviceKind::kGpu, 12 * kGiB)},
                          {"CUDA0", "Vulkan0"}, &sel)
                .ok());
    CHECK(sel.names == std::vector<std::string>{"CUDA0", "Vulkan0"});
}

TEST_CASE("NAT-07 SelectDevices: allowlist is case-insensitive, honours named iGPU, and collapses duplicates") {
    DeviceSelection sel;
    REQUIRE(SelectDevices(MockMainPc(), {"Vulkan1"}, &sel).ok());
    CHECK(sel.names == std::vector<std::string>{"Vulkan1"});

    REQUIRE(SelectDevices(MockMainPc(), {"cuda0", "VULKAN1"}, &sel).ok());
    CHECK(sel.names == std::vector<std::string>{"CUDA0", "Vulkan1"});

    // Order of the allowlist is preserved.
    REQUIRE(SelectDevices(MockMainPc(), {"Vulkan1", "CUDA0"}, &sel).ok());
    CHECK(sel.names == std::vector<std::string>{"Vulkan1", "CUDA0"});

    // Naming both views of one card keeps the first named.
    REQUIRE(SelectDevices(MockMainPc(), {"Vulkan0", "CUDA0"}, &sel).ok());
    CHECK(sel.names == std::vector<std::string>{"Vulkan0"});
    CHECK(sel.notes.size() == 1u);

    // Repeating a name with different case is also collapsed.
    REQUIRE(SelectDevices(MockMainPc(), {"CUDA0", "cuda0"}, &sel).ok());
    CHECK(sel.names == std::vector<std::string>{"CUDA0"});

    // Unknown or invalid names fail closed.
    CHECK(SelectDevices(MockMainPc(), {"CUDA0", "CUDA7"}, &sel).code == ErrorCode::kInvalidArgument);
    CHECK(SelectDevices(MockMainPc(), {"vulkan9"}, &sel).code == ErrorCode::kInvalidArgument);
    CHECK(SelectDevices({}, {"CUDA0"}, &sel).code == ErrorCode::kInvalidArgument);
    CHECK(SelectDevices(MockMainPc(), {""}, &sel).code == ErrorCode::kInvalidArgument);
}

TEST_CASE("NAT-07 SelectDevices: re-indexes tensor_split and main_gpu when duplicates or iGPUs are removed") {
    const std::vector<DeviceInfo> multi{
        MockDev("Vulkan0", "Radeon 780M", DeviceKind::kIntegratedGpu, 8 * kGiB, "0000:c5:00.0"),
        MockDev("CUDA0", "RTX 5070 Ti", DeviceKind::kGpu, 16 * kGiB, "00000000:01:00.0"),
        MockDev("Vulkan1", "RTX 5070 Ti", DeviceKind::kGpu, 16 * kGiB, "0000:01:00.0"),
        MockDev("CUDA1", "RTX 3090", DeviceKind::kGpu, 24 * kGiB, "00000000:02:00.0"),
        MockDev("CPU", "Ryzen", DeviceKind::kCpu, 64 * kGiB),
    };

    // 1. Allowlist with collapsed duplicate view re-indexes both tensor_split and main_gpu.
    DeviceSelection sel;
    REQUIRE(SelectDevices(multi, {"CUDA0", "Vulkan1", "CUDA1"}, {16.0F, 16.0F, 24.0F}, 2, &sel).ok());
    CHECK(sel.names == std::vector<std::string>{"CUDA0", "CUDA1"});
    CHECK(sel.tensor_split == std::vector<float>{16.0F, 24.0F});  // re-indexed, not doubled
    CHECK(sel.main_gpu == 1);                                     // CUDA1 moved from index 2 to 1

    // main_gpu pointing at the collapsed duplicate view maps to its surviving card.
    REQUIRE(SelectDevices(multi, {"CUDA0", "Vulkan1", "CUDA1"}, {0.0F, 0.7F, 0.3F}, 1, &sel).ok());
    CHECK(sel.names == std::vector<std::string>{"CUDA0", "CUDA1"});
    CHECK(sel.tensor_split == std::vector<float>{0.7F, 0.3F});
    CHECK(sel.main_gpu == 0);

    // Out-of-range main_gpu in allowlist mode is rejected.
    CHECK(SelectDevices(multi, {"CUDA0", "CUDA1"}, {0.5F, 0.5F}, 2, &sel).code == ErrorCode::kInvalidArgument);

    // 2. Auto mode: caller already sized tensor_split and main_gpu for the 2 selected discrete GPUs.
    REQUIRE(SelectDevices(multi, {}, {0.4F, 0.6F}, 1, &sel).ok());
    CHECK(sel.names == std::vector<std::string>{"CUDA0", "CUDA1"});
    CHECK(sel.tensor_split == std::vector<float>{0.4F, 0.6F});
    CHECK(sel.main_gpu == 1);

    // 3. Auto mode: caller supplied raw-GPU-indexed tensor_split (4 entries) and main_gpu (3 -> CUDA1).
    REQUIRE(SelectDevices(multi, {}, {0.2F, 0.5F, 0.0F, 0.3F}, 3, &sel).ok());
    CHECK(sel.names == std::vector<std::string>{"CUDA0", "CUDA1"});
    CHECK(sel.tensor_split == std::vector<float>{0.5F, 0.3F});
    CHECK(sel.main_gpu == 1);

    // 4. Auto mode: raw tensor_split that placed 100% weight on the skipped iGPU fails closed.
    CHECK(SelectDevices(multi, {}, {1.0F, 0.0F, 0.0F, 0.0F}, 0, &sel).code == ErrorCode::kInvalidArgument);

    // 5. Auto mode: main_gpu targeting the skipped iGPU (raw index 0 when raw split given, or raw iGPU index >= S) fails.
    const std::vector<DeviceInfo> main_pc = MockMainPc();  // [0: CUDA0, 1: Vulkan0(dup), 2: Vulkan1(iGPU)]
    REQUIRE(SelectDevices(main_pc, {}, {}, 1, &sel).ok());
    CHECK(sel.main_gpu == 0);  // Vulkan0 dup maps to CUDA0 at 0
    CHECK(SelectDevices(main_pc, {}, {}, 2, &sel).code == ErrorCode::kInvalidArgument);  // Vulkan1 iGPU refused
    CHECK(SelectDevices(main_pc, {}, {0.5F, 0.5F}, 0, &sel).code == ErrorCode::kInvalidArgument);  // 2 > 1 selected dGPU
}

TEST_CASE("llamacpp wrapper: IsPrismHadamardKey matches only the prism.hadamard namespace") {
    CHECK(IsPrismHadamardKey("prism.hadamard.version"));
    CHECK(IsPrismHadamardKey("prism.hadamard.sign_values"));
    CHECK(IsPrismHadamardKey("prism.hadamard.block_size"));
    CHECK_FALSE(IsPrismHadamardKey("prism.hadamard"));
    CHECK_FALSE(IsPrismHadamardKey("general.architecture"));
    CHECK_FALSE(IsPrismHadamardKey("qwen35.prism.hadamard.x"));
    CHECK_FALSE(IsPrismHadamardKey(""));
}

TEST_CASE("llamacpp wrapper: EvaluateHadamardGuard refuses folded models without runtime support") {
    const std::vector<std::string> folded = {"general.architecture", "prism.hadamard.version",
                                             "prism.hadamard.block_size"};
    const std::vector<std::string> plain = {"general.architecture", "general.name"};

    const Status refused = EvaluateHadamardGuard(folded, false, "bonsai.gguf");
    CHECK_FALSE(refused.ok());
    CHECK(refused.code == ErrorCode::kUnsupported);
    CHECK(refused.message.find("prism.hadamard.version") != std::string::npos);
    CHECK(refused.message.find("bonsai.gguf") != std::string::npos);

    CHECK(EvaluateHadamardGuard(folded, true).ok());
    CHECK(EvaluateHadamardGuard(plain, false).ok());
    CHECK(EvaluateHadamardGuard({}, false).ok());
}

TEST_CASE("llamacpp wrapper: v1.0.0 build auto-detects prism.hadamard runtime support") {
    // Pinned mainline v1.0.0 carries PR #29600 (prism.hadamard.* in src/llama-arch.cpp).
    if (std::string_view(LlamaCppBackend::UpstreamVersion()) == "v1.0.0") {
        CHECK(LinkedLlamaSupportsPrismHadamard());
    }
}

TEST_CASE("llamacpp wrapper: ReadGgufKeys handles readable, missing, empty and corrupt files") {
    {
        std::vector<std::string> keys{"stale"};
        const Status s = ReadGgufKeys("", keys);
        CHECK_FALSE(s.ok());
        CHECK(s.code == ErrorCode::kLoadFailed);
        CHECK(keys.empty());
    }
    {
        std::vector<std::string> keys{"stale"};
        const Status s = ReadGgufKeys("definitely/not/a/file.gguf", keys);
        CHECK_FALSE(s.ok());
        CHECK(s.code == ErrorCode::kLoadFailed);
        CHECK(keys.empty());
    }
    {
        const std::string bad_path = MakeUniqueTempGgufPath("sonder_corrupt.gguf");
        {
            std::ofstream out(bad_path, std::ios::binary);
            out << "GGUF\x03\x00";  // truncated header
        }
        std::vector<std::string> keys{"stale"};
        const Status s = ReadGgufKeys(bad_path, keys);
        std::error_code ec;
        std::filesystem::remove(bad_path, ec);
        CHECK_FALSE(s.ok());
        CHECK(s.code == ErrorCode::kLoadFailed);
        CHECK(keys.empty());
    }
    {
        const std::string path = WriteTinyMetadataGguf("sonder_hadamard_keys.gguf", {"prism.hadamard.version"});
        std::vector<std::string> keys;
        const Status s = ReadGgufKeys(path, keys);
        std::error_code ec;
        std::filesystem::remove(path, ec);
        REQUIRE(s.ok());
        bool saw_arch = false;
        bool saw_hadamard = false;
        for (const std::string& k : keys) {
            saw_arch = saw_arch || k == "general.architecture";
            saw_hadamard = saw_hadamard || k == "prism.hadamard.version";
        }
        CHECK(saw_arch);
        CHECK(saw_hadamard);
    }
}

TEST_CASE("llamacpp wrapper: Load enforces Hadamard guard before Unload and skips plain/vocab_only/supported") {
    const std::string folded_path = WriteTinyMetadataGguf("sonder_hadamard_refuse.gguf", {"prism.hadamard.version"});
    const std::string plain_path = WriteTinyMetadataGguf("sonder_hadamard_plain.gguf", {});
    const auto cleanup = [&] {
        std::error_code ec;
        std::filesystem::remove(folded_path, ec);
        std::filesystem::remove(plain_path, ec);
    };

    // 1. Without FWHT runtime support: Hadamard-folded GGUF is refused with kUnsupported.
    {
        detail::ScopedPrismHadamardSupportOverrideForTest no_fwht(false);
        LlamaCppBackend be;
        LoadOptions opts;
        opts.model_path = folded_path;
        const Status s = be.Load(opts);
        CHECK_FALSE(s.ok());
        CHECK(s.code == ErrorCode::kUnsupported);
        CHECK(s.message.find("prism.hadamard.version") != std::string::npos);

        // Plain GGUF passes the guard (fails later in llama.cpp for lacking tensors, not kUnsupported).
        opts.model_path = plain_path;
        const Status plain_s = be.Load(opts);
        CHECK_FALSE(plain_s.ok());
        CHECK(plain_s.code != ErrorCode::kUnsupported);

        // vocab_only bypasses the guard (no weight execution).
        opts.model_path = folded_path;
        opts.vocab_only = true;
        const Status vo_s = be.Load(opts);
        CHECK(vo_s.code != ErrorCode::kUnsupported);
    }

    // 2. Guard runs BEFORE Unload(): a previously loaded model remains loaded after refusal.
#ifdef SONDER_LLAMACPP_VOCAB_DIR
    {
        LlamaCppBackend be;
        LoadOptions good;
        good.model_path = std::string(SONDER_LLAMACPP_VOCAB_DIR) + "/ggml-vocab-llama-bpe.gguf";
        good.vocab_only = true;
        REQUIRE(be.Load(good).ok());
        REQUIRE(be.IsLoaded());

        detail::ScopedPrismHadamardSupportOverrideForTest no_fwht(false);
        LoadOptions refused;
        refused.model_path = folded_path;
        const Status s = be.Load(refused);
        CHECK(s.code == ErrorCode::kUnsupported);
        CHECK(be.IsLoaded());  // prior model kept intact
        be.Unload();
    }
#endif

    // 3. With FWHT runtime support enabled: Hadamard-folded GGUF passes the guard.
    {
        detail::ScopedPrismHadamardSupportOverrideForTest has_fwht(true);
        LlamaCppBackend be;
        LoadOptions opts;
        opts.model_path = folded_path;
        const Status s = be.Load(opts);
        CHECK_FALSE(s.ok());
        CHECK(s.code != ErrorCode::kUnsupported);
    }

    cleanup();
}

TEST_CASE("llamacpp wrapper: EvaluateSmokeLogits and EvaluateSmokeTokens sanity heuristics") {
    std::int32_t argmax = -1;
    CHECK_FALSE(EvaluateSmokeLogits({}, argmax).ok());

    const std::vector<float> nan_logits = {1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f};
    const Status s_nan = EvaluateSmokeLogits(nan_logits, argmax);
    CHECK(s_nan.code == ErrorCode::kLoadFailed);
    CHECK(s_nan.message.find("non-finite") != std::string::npos);

    const std::vector<float> inf_logits = {1.0f, std::numeric_limits<float>::infinity()};
    CHECK(EvaluateSmokeLogits(inf_logits, argmax).code == ErrorCode::kLoadFailed);
    const std::vector<float> ninf_logits = {-std::numeric_limits<float>::infinity(), 1.0f};
    CHECK(EvaluateSmokeLogits(ninf_logits, argmax).code == ErrorCode::kLoadFailed);

    const std::vector<float> zero_logits(8, 0.0f);
    const Status s_zero = EvaluateSmokeLogits(zero_logits, argmax);
    CHECK(s_zero.code == ErrorCode::kLoadFailed);
    CHECK(s_zero.message.find("uniform") != std::string::npos);

    const std::vector<float> flat_logits(4, -3.5f);
    CHECK(EvaluateSmokeLogits(flat_logits, argmax).code == ErrorCode::kLoadFailed);

    const std::vector<float> peaked = {-1.0f, 3.25f, 3.25f, 0.5f};
    REQUIRE(EvaluateSmokeLogits(peaked, argmax).ok());
    CHECK(argmax == 1);  // first argmax on tie

    CHECK(EvaluateSmokeTokens({11, 42, 7, 7, 99}, true).ok());
    CHECK(EvaluateSmokeTokens({5, 5}, true).ok());  // too short to call degenerate
    CHECK_FALSE(EvaluateSmokeTokens({}, true).ok());
    CHECK_FALSE(EvaluateSmokeTokens({1, 2, 3}, false).ok());
    const Status degenerate = EvaluateSmokeTokens(std::vector<std::int32_t>(8, 13), true);
    CHECK_FALSE(degenerate.ok());
    CHECK(degenerate.code == ErrorCode::kLoadFailed);
}

TEST_CASE("llamacpp wrapper: startup smoke test defaults off and executes end-to-end on synthetic GGUFs") {
    CHECK_FALSE(LoadOptions{}.startup_smoke_test);

    // 1. Uniform zero weights: succeeds when smoke test is off; fails with kLoadFailed when on.
    {
        const std::string path = WriteSyntheticSmokeLlamaGguf("smoke_zero.gguf", SyntheticSmokeWeights::kZero);
        LlamaCppBackend be;
        LoadOptions opts;
        opts.model_path = path;
        opts.n_ctx = 64;
        opts.n_batch = 32;
        opts.startup_smoke_test = false;
        REQUIRE(be.Load(opts).ok());
        be.Unload();

        opts.startup_smoke_test = true;
        const Status s = be.Load(opts);
        std::error_code ec;
        std::filesystem::remove(path, ec);
        CHECK(s.code == ErrorCode::kLoadFailed);
        CHECK(s.message.find("uniform") != std::string::npos);
        CHECK_FALSE(be.IsLoaded());
    }

    // 2. NaN weights: fails with non-finite logits.
    {
        const std::string path = WriteSyntheticSmokeLlamaGguf("smoke_nan.gguf", SyntheticSmokeWeights::kNaN);
        LlamaCppBackend be;
        LoadOptions opts;
        opts.model_path = path;
        opts.n_ctx = 64;
        opts.n_batch = 32;
        opts.startup_smoke_test = true;
        const Status s = be.Load(opts);
        std::error_code ec;
        std::filesystem::remove(path, ec);
        CHECK(s.code == ErrorCode::kLoadFailed);
        CHECK(s.message.find("non-finite") != std::string::npos);
        CHECK_FALSE(be.IsLoaded());
    }

    // 3. Degenerate repeated token (sharp peak on non-EOS token 1 every step): fails EvaluateSmokeTokens.
    {
        const std::string path = WriteSyntheticSmokeLlamaGguf("smoke_repeat.gguf", SyntheticSmokeWeights::kRepeatToken);
        LlamaCppBackend be;
        LoadOptions opts;
        opts.model_path = path;
        opts.n_ctx = 64;
        opts.n_batch = 32;
        opts.startup_smoke_test = true;
        const Status s = be.Load(opts);
        std::error_code ec;
        std::filesystem::remove(path, ec);
        CHECK(s.code == ErrorCode::kLoadFailed);
        CHECK(s.message.find("degenerate output") != std::string::npos);
        CHECK_FALSE(be.IsLoaded());
    }

    // 4. Immediate EOG on step 0 (0 non-EOG content tokens): must fail, not pass silently.
    {
        const std::string path = WriteSyntheticSmokeLlamaGguf("smoke_eog.gguf", SyntheticSmokeWeights::kImmediateEog);
        LlamaCppBackend be;
        LoadOptions opts;
        opts.model_path = path;
        opts.n_ctx = 64;
        opts.n_batch = 32;
        opts.startup_smoke_test = true;
        const Status s = be.Load(opts);
        std::error_code ec;
        std::filesystem::remove(path, ec);
        CHECK(s.code == ErrorCode::kLoadFailed);
        CHECK(s.message.find("no tokens produced") != std::string::npos);
        CHECK_FALSE(be.IsLoaded());
    }

    // 5. Pooled (embedding MEAN=1) model: smoke test is skipped even when enabled.
    {
        const std::string path =
            WriteSyntheticSmokeLlamaGguf("smoke_pooled_mean.gguf", SyntheticSmokeWeights::kZero, /*pooling_type=*/1u);
        LlamaCppBackend be;
        LoadOptions opts;
        opts.model_path = path;
        opts.n_ctx = 64;
        opts.n_batch = 32;
        opts.startup_smoke_test = true;
        const Status s = be.Load(opts);
        INFO("load error: " << s.message);
        CHECK(s.ok());
        CHECK(be.IsLoaded());
        be.Unload();
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    // 6. Healthy varied weights: passes smoke test, leaves KV cache clean for normal Generate().
    {
        const std::string path = WriteSyntheticSmokeLlamaGguf("smoke_varied.gguf", SyntheticSmokeWeights::kVariedCycle);
        LlamaCppBackend be;
        LoadOptions opts;
        opts.model_path = path;
        opts.n_ctx = 64;
        opts.n_batch = 16;  // forces multi-chunk prefill inside RunStartupSmokeTest
        opts.startup_smoke_test = true;
        const Status s = be.Load(opts);
        INFO("load error: " << s.message);
        REQUIRE(s.ok());
        CHECK(be.IsLoaded());

        GenerateRequest req;
        req.prompt = {1, 2};
        req.max_new_tokens = 3;
        req.sampling.temperature = 0.0F;
        std::vector<Token> generated;
        const GenerateResult gen = be.Generate(req, [&](const TokenEvent& ev) {
            if (ev.token >= 0) generated.push_back(ev.token);
            return true;
        });
        CHECK(gen.status.ok());
        CHECK(generated.size() == 3u);
        be.Unload();
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    // 7. The smoke-test decode goes through the bound device-fault guard. A device
    //    already marked unhealthy must fail the load fast with the guard's sentinel;
    //    a raw llama_decode would run on the CPU and let the load succeed.
    {
        const std::string path = WriteSyntheticSmokeLlamaGguf("smoke_guard.gguf", SyntheticSmokeWeights::kVariedCycle);
        auto tracker = std::make_shared<DeviceHealthTracker>("llamacpp");
        LlamaCppBackend be;
        BindBackendDeviceHealth(&be, tracker, {"CUDA0"});
        REQUIRE(tracker->MarkDeviceUnhealthy("CUDA0", DeviceFaultReason::kDeviceLost));
        LoadOptions opts;
        opts.model_path = path;
        opts.n_ctx = 64;
        opts.n_batch = 32;
        opts.startup_smoke_test = true;
        const Status s = be.Load(opts);
        INFO("load error: " << s.message);
        CHECK_FALSE(s.ok());
        CHECK(s.code == ErrorCode::kLoadFailed);
        CHECK(s.message.find("rc=" + std::to_string(kDeviceUnhealthyDecodeSentinel)) != std::string::npos);
        CHECK_FALSE(be.IsLoaded());

        // After recovery the same guarded path lets the load through.
        REQUIRE(tracker->RecoverDevice("CUDA0").ok());
        const Status s2 = be.Load(opts);
        INFO("load error after recovery: " << s2.message);
        CHECK(s2.ok());
        be.Unload();
        UnbindBackendDeviceHealth(&be);
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
}
