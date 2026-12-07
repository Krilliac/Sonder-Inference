#include <doctest/doctest.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "sonder_inference.h"

TEST_SUITE("c_abi") {
TEST_CASE("version and status strings") {
    CHECK(sonder_abi_version() == SONDER_ABI_VERSION);
    CHECK(std::string(sonder_version_string()).size() > 0);
    CHECK(std::string(sonder_status_string(SONDER_ERROR_CANCELLED)) == "cancelled");
}

TEST_CASE("sampling validation through the C ABI") {
    sonder_sampling_config cfg;
    sonder_sampling_config_init(&cfg);
    CHECK(sonder_sampling_config_validate(&cfg) == SONDER_OK);
    cfg.top_p = 0.0f;
    CHECK(sonder_sampling_config_validate(&cfg) == SONDER_ERROR_INVALID_ARGUMENT);
    CHECK(std::string(sonder_last_error_message()).find("top_p") != std::string::npos);
    cfg.struct_size = 4;
    CHECK(sonder_sampling_config_validate(&cfg) == SONDER_ERROR_INVALID_ARGUMENT);
    CHECK(sonder_sampling_config_validate(nullptr) == SONDER_ERROR_INVALID_ARGUMENT);
}

TEST_CASE("extended sampling fields through the C ABI") {
    sonder_sampling_config cfg;
    std::memset(&cfg, 0xAB, sizeof(cfg));  // init must overwrite every field
    sonder_sampling_config_init(&cfg);
    CHECK(cfg.struct_size == sizeof(sonder_sampling_config));
    CHECK(cfg.typical_p == 1.0f);
    CHECK(cfg.presence_penalty == 0.0f);
    CHECK(cfg.frequency_penalty == 0.0f);
    CHECK(cfg.repeat_last_n == 64);
    CHECK(cfg.num_ctx == 0);
    CHECK(cfg.logit_bias == nullptr);
    CHECK(cfg.logit_bias_count == 0u);
    CHECK(sonder_sampling_config_validate(&cfg) == SONDER_OK);

    const sonder_logit_bias biases[] = {{5, 2.5f}, {9, -std::numeric_limits<float>::infinity()}};
    cfg.logit_bias = biases;
    cfg.logit_bias_count = 2;
    cfg.typical_p = 0.9f;
    cfg.presence_penalty = 0.5f;
    cfg.frequency_penalty = 0.25f;
    cfg.num_ctx = 4096;
    CHECK(sonder_sampling_config_validate(&cfg) == SONDER_OK);

    cfg.typical_p = 0.0f;
    CHECK(sonder_sampling_config_validate(&cfg) == SONDER_ERROR_INVALID_ARGUMENT);
    CHECK(std::string(sonder_last_error_message()).find("typical_p") != std::string::npos);
    cfg.typical_p = 1.0f;
    cfg.num_ctx = -1;
    CHECK(sonder_sampling_config_validate(&cfg) == SONDER_ERROR_INVALID_ARGUMENT);
    CHECK(std::string(sonder_last_error_message()).find("num_ctx") != std::string::npos);
    cfg.num_ctx = 0;
    cfg.logit_bias = nullptr;  // count > 0 with a null pointer
    CHECK(sonder_sampling_config_validate(&cfg) == SONDER_ERROR_INVALID_ARGUMENT);
    CHECK(std::string(sonder_last_error_message()).find("logit_bias") != std::string::npos);
    const sonder_logit_bias dup[] = {{1, 1.0f}, {1, 2.0f}};
    cfg.logit_bias = dup;
    CHECK(sonder_sampling_config_validate(&cfg) == SONDER_ERROR_INVALID_ARGUMENT);
}

TEST_CASE("callers built against the original sampling layout still work") {
    // Mirror of the first sonder_sampling_config layout (fields up to max_tokens).
    struct LegacySamplingConfig {
        uint32_t struct_size;
        float temperature;
        float top_p;
        int32_t top_k;
        float min_p;
        float repeat_penalty;
        int32_t has_seed;
        uint64_t seed;
        int32_t max_tokens;
    };
    sonder_sampling_config cfg;
    sonder_sampling_config_init(&cfg);
    // Garbage past the legacy size must be ignored when struct_size is legacy.
    cfg.typical_p = -7.0f;
    cfg.num_ctx = -7;
    cfg.logit_bias = nullptr;
    cfg.logit_bias_count = 99;
    cfg.struct_size = sizeof(LegacySamplingConfig);
    CHECK(sonder_sampling_config_validate(&cfg) == SONDER_OK);
    cfg.struct_size = sizeof(LegacySamplingConfig) - 1;
    CHECK(sonder_sampling_config_validate(&cfg) == SONDER_ERROR_INVALID_ARGUMENT);
}

TEST_CASE("init on an original-layout allocation never writes past it") {
    // A caller built against the original header allocates only the legacy
    // layout and calls the exported initializer (not the header macro).
    struct LegacySamplingConfig {
        uint32_t struct_size;
        float temperature;
        float top_p;
        int32_t top_k;
        float min_p;
        float repeat_penalty;
        int32_t has_seed;
        uint64_t seed;
        int32_t max_tokens;
    };
    constexpr std::size_t kLegacy = sizeof(LegacySamplingConfig);
    static_assert(kLegacy < sizeof(sonder_sampling_config));
    alignas(sonder_sampling_config) unsigned char buf[sizeof(sonder_sampling_config) + 16];
    std::memset(buf, 0xA5, sizeof(buf));
    (sonder_sampling_config_init)(reinterpret_cast<sonder_sampling_config*>(buf));
    for (std::size_t i = kLegacy; i < sizeof(buf); ++i) {
        CAPTURE(i);
        REQUIRE(buf[i] == 0xA5);  // adjacent memory untouched
    }
    LegacySamplingConfig legacy;
    std::memcpy(&legacy, buf, kLegacy);
    CHECK(legacy.struct_size == kLegacy);
    CHECK(legacy.max_tokens > 0);
    CHECK(legacy.has_seed == 0);
    // The legacy-sized config is usable as is.
    CHECK(sonder_sampling_config_validate(reinterpret_cast<const sonder_sampling_config*>(buf)) == SONDER_OK);

    // The sized initializer writes exactly what the caller owns.
    std::memset(buf, 0xA5, sizeof(buf));
    sonder_sampling_config_init_sized(reinterpret_cast<sonder_sampling_config*>(buf), kLegacy);
    for (std::size_t i = kLegacy; i < sizeof(buf); ++i) {
        CAPTURE(i);
        REQUIRE(buf[i] == 0xA5);
    }
    std::memset(buf, 0xA5, sizeof(buf));
    sonder_sampling_config_init_sized(reinterpret_cast<sonder_sampling_config*>(buf), kLegacy - 1);
    CHECK(buf[0] == 0xA5);  // too small to hold even the original layout: untouched
    // Through the header (current callers) the whole current struct is set.
    sonder_sampling_config cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    sonder_sampling_config_init(&cfg);
    CHECK(cfg.struct_size == sizeof(sonder_sampling_config));
    CHECK(cfg.typical_p == doctest::Approx(1.0f));
    CHECK(cfg.repeat_last_n == 64);
}

namespace {
struct Count {
    int chunks = 0;
    std::string text;
    int stop_at = -1;
};
int on_token(void* user, const char* text, size_t len) {
    auto* c = static_cast<Count*>(user);
    c->text.append(text, len);
    ++c->chunks;
    return (c->stop_at > 0 && c->chunks >= c->stop_at) ? 1 : 0;
}
}  // namespace

TEST_CASE("mock generation end to end") {
    sonder_engine_options eo;
    sonder_engine_options_init(&eo);
    eo.telemetry_level = SONDER_TELEMETRY_OFF;
    sonder_engine* engine = nullptr;
    REQUIRE(sonder_engine_create(&eo, &engine) == SONDER_OK);
    CHECK(sonder_engine_device_count(engine) >= 1);
    REQUIRE(sonder_engine_register_mock_backend(engine) == SONDER_OK);
    CHECK(sonder_engine_register_mock_backend(engine) == SONDER_ERROR_INVALID_STATE);

    sonder_model* missing = nullptr;
    CHECK(sonder_model_load(engine, "mock", "not-a-mock", &missing) == SONDER_ERROR_NOT_FOUND);
    CHECK(missing == nullptr);

    sonder_model* model = nullptr;
    REQUIRE(sonder_model_load(engine, "mock", "mock:tiny", &model) == SONDER_OK);
    sonder_sampling_config cfg;
    sonder_sampling_config_init(&cfg);
    cfg.temperature = 0.0f;
    cfg.max_tokens = 5;
    sonder_session* session = nullptr;
    REQUIRE(sonder_session_create(engine, model, &cfg, &session) == SONDER_OK);
    sonder_model_release(model);  // session keeps the model alive

    Count count;
    sonder_generation_stats stats{};
    stats.struct_size = sizeof(stats);
    REQUIRE(sonder_session_generate(session, "hello from C", on_token, &count, &stats) == SONDER_OK);
    CHECK(stats.outcome == SONDER_OUTCOME_COMPLETED);
    CHECK(stats.completion_tokens == 5);
    CHECK(stats.prompt_tokens == 3);
    CHECK(count.chunks == 5);
    CHECK_FALSE(count.text.empty());

    Count early;
    early.stop_at = 2;
    REQUIRE(sonder_session_generate(session, "stop early", on_token, &early, &stats) == SONDER_OK);
    CHECK(early.chunks == 2);

    CHECK(sonder_session_cancel(session) == SONDER_OK);  // idle cancel is a no-op
    sonder_session_destroy(session);

    // Extended fields are accepted by session creation, and invalid ones rejected.
    sonder_model* model2 = nullptr;
    REQUIRE(sonder_model_load(engine, "mock", "mock:tiny", &model2) == SONDER_OK);
    const sonder_logit_bias biases[] = {{3, 1.0f}};
    cfg.logit_bias = biases;
    cfg.logit_bias_count = 1;
    cfg.presence_penalty = 0.5f;
    cfg.num_ctx = 2048;
    sonder_session* session2 = nullptr;
    REQUIRE(sonder_session_create(engine, model2, &cfg, &session2) == SONDER_OK);
    sonder_session_destroy(session2);
    cfg.frequency_penalty = 3.0f;
    session2 = nullptr;
    CHECK(sonder_session_create(engine, model2, &cfg, &session2) == SONDER_ERROR_INVALID_ARGUMENT);
    CHECK(session2 == nullptr);
    sonder_model_release(model2);
    sonder_engine_destroy(engine);
}

TEST_CASE("destroying the engine before its sessions is safe (sessions keep the engine alive)") {
    const std::string path = "c_abi_engine_first.jsonl";
    std::remove(path.c_str());
    sonder_engine_options eo;
    sonder_engine_options_init(&eo);
    eo.telemetry_level = SONDER_TELEMETRY_METRICS;
    eo.telemetry_jsonl_path = path.c_str();
    sonder_engine* engine = nullptr;
    REQUIRE(sonder_engine_create(&eo, &engine) == SONDER_OK);
    REQUIRE(sonder_engine_register_mock_backend(engine) == SONDER_OK);
    sonder_model* model = nullptr;
    REQUIRE(sonder_model_load(engine, "mock", "mock:tiny", &model) == SONDER_OK);
    sonder_sampling_config cfg;
    sonder_sampling_config_init(&cfg);
    cfg.temperature = 0.0f;
    cfg.max_tokens = 4;
    sonder_session* session = nullptr;
    REQUIRE(sonder_session_create(engine, model, &cfg, &session) == SONDER_OK);
    sonder_model_release(model);

    // The order the header never forbade: engine first, then its session.
    sonder_engine_destroy(engine);
    Count count;
    sonder_generation_stats stats{};
    stats.struct_size = sizeof(stats);
    CHECK(sonder_session_generate(session, "still usable", on_token, &count, &stats) == SONDER_OK);
    CHECK(stats.outcome == SONDER_OUTCOME_COMPLETED);
    CHECK(count.chunks == 4);
    sonder_session_destroy(session);

    // The session closed on a live engine, and the engine stopped after it.
    std::ifstream in(path);
    std::stringstream buf;
    buf << in.rdbuf();
    const std::string log = buf.str();
    const auto closed = log.find("\"event_type\":\"session.closed\"");
    const auto stopped = log.find("\"event_type\":\"engine.stopped\"");
    CHECK(closed != std::string::npos);
    CHECK(stopped != std::string::npos);
    CHECK(closed < stopped);
    in.close();
    std::remove(path.c_str());
}

TEST_CASE("a model handle keeps its engine alive past sonder_engine_destroy") {
    const std::string path = "c_abi_model_keeps_engine.jsonl";
    std::remove(path.c_str());
    sonder_engine_options eo;
    sonder_engine_options_init(&eo);
    eo.telemetry_level = SONDER_TELEMETRY_METRICS;
    eo.telemetry_jsonl_path = path.c_str();
    sonder_engine* engine = nullptr;
    REQUIRE(sonder_engine_create(&eo, &engine) == SONDER_OK);
    REQUIRE(sonder_engine_register_mock_backend(engine) == SONDER_OK);
    sonder_model* model = nullptr;
    REQUIRE(sonder_model_load(engine, "mock", "mock:tiny", &model) == SONDER_OK);

    // Engine first, then the model: a backend model may point into its
    // engine (the llamacpp graph-telemetry sink holds the engine's bus), so
    // the engine must not stop until the model handle is released.
    sonder_engine_destroy(engine);
    auto read_log = [&] {
        std::ifstream in(path);
        std::stringstream buf;
        buf << in.rdbuf();
        return buf.str();
    };
    CHECK(read_log().find("\"event_type\":\"engine.stopped\"") == std::string::npos);
    sonder_model_release(model);
    CHECK(read_log().find("\"event_type\":\"engine.stopped\"") != std::string::npos);
    std::remove(path.c_str());
}

TEST_CASE("a session cannot be created from another engine's model") {
    sonder_engine* a = nullptr;
    sonder_engine* b = nullptr;
    REQUIRE(sonder_engine_create(nullptr, &a) == SONDER_OK);
    REQUIRE(sonder_engine_create(nullptr, &b) == SONDER_OK);
    REQUIRE(sonder_engine_register_mock_backend(a) == SONDER_OK);
    sonder_model* model = nullptr;
    REQUIRE(sonder_model_load(a, "mock", "mock:tiny", &model) == SONDER_OK);
    sonder_session* session = nullptr;
    CHECK(sonder_session_create(b, model, nullptr, &session) == SONDER_ERROR_INVALID_ARGUMENT);
    CHECK(session == nullptr);
    CHECK(std::string(sonder_last_error_message()).find("different engine") != std::string::npos);
    REQUIRE(sonder_session_create(a, model, nullptr, &session) == SONDER_OK);
    sonder_session_destroy(session);
    sonder_model_release(model);
    sonder_engine_destroy(b);
    sonder_engine_destroy(a);
}

TEST_CASE("null arguments are rejected") {
    CHECK(sonder_engine_create(nullptr, nullptr) == SONDER_ERROR_INVALID_ARGUMENT);
    CHECK(sonder_session_cancel(nullptr) == SONDER_ERROR_INVALID_ARGUMENT);
    CHECK(sonder_model_load(nullptr, "mock", "mock", nullptr) == SONDER_ERROR_INVALID_ARGUMENT);
    sonder_engine_destroy(nullptr);
    sonder_session_destroy(nullptr);
    sonder_model_release(nullptr);
}

TEST_CASE("C ABI session metadata copies correlation ids and retains handles") {
    const std::string path = "c_abi_session_metadata.jsonl";
    std::remove(path.c_str());
    sonder_engine_options eo;
    sonder_engine_options_init(&eo);
    eo.telemetry_level = SONDER_TELEMETRY_DEEP;
    eo.capture_text = 0;
    eo.telemetry_jsonl_path = path.c_str();
    sonder_engine* engine = nullptr;
    REQUIRE(sonder_engine_create(&eo, &engine) == SONDER_OK);
    REQUIRE(sonder_engine_register_mock_backend(engine) == SONDER_OK);
    sonder_model* model = nullptr;
    REQUIRE(sonder_model_load(engine, "mock", "mock:tiny", &model) == SONDER_OK);
    char sid[] = "sdk-session:copied";
    char rid[] = "sdk-run:copied";
    char aid[] = "sdk-agent:copied";
    char tid[] = "sdk-task:copied";
    struct Extended {
        sonder_session_metadata metadata;
        uint64_t future_field;
    } options{{sizeof(Extended), sid, rid, aid, tid}, 42};
    sonder_sampling_config sampling;
    sonder_sampling_config_init(&sampling);
    sampling.max_tokens = 4;
    sonder_session* session = nullptr;
    REQUIRE(sonder_session_create_with_metadata(engine, model, &sampling, &options.metadata, &session) == SONDER_OK);
    sid[0] = rid[0] = aid[0] = tid[0] = 'X';  // copied, not borrowed
    sonder_model_release(model);
    sonder_engine_destroy(engine);  // metadata sessions preserve the old lifetime contract
    sonder_generation_stats stats{};
    stats.struct_size = sizeof(stats);
    REQUIRE(sonder_session_generate(session, "private-metadata-canary", nullptr, nullptr, &stats) == SONDER_OK);
    CHECK(stats.outcome == SONDER_OUTCOME_COMPLETED);
    const sonder_chat_message message{sizeof(sonder_chat_message), "user", "private-metadata-canary"};
    const sonder_chat_message* messages[] = {&message};
    REQUIRE(sonder_session_chat(session, messages, 1, nullptr, nullptr, &stats) == SONDER_OK);
    CHECK(stats.outcome == SONDER_OUTCOME_COMPLETED);
    sonder_session_destroy(session);
    std::ifstream input(path);
    std::string line;
    unsigned session_events = 0;
    while (std::getline(input, line)) {
        CHECK(line.find("private-metadata-canary") == std::string::npos);
        if (line.find("\"session_id\":\"sdk-session:copied\"") != std::string::npos) {
            ++session_events;
            CHECK(line.find("\"run_id\":\"sdk-run:copied\"") != std::string::npos);
            CHECK(line.find("\"agent_id\":\"sdk-agent:copied\"") != std::string::npos);
            CHECK(line.find("\"task_id\":\"sdk-task:copied\"") != std::string::npos);
        }
    }
    CHECK(session_events > 10);
    input.close();
    std::remove(path.c_str());
}

TEST_CASE("C ABI session metadata validates size and bounded identifiers without echo") {
    sonder_engine_options eo;
    sonder_engine_options_init(&eo);
    eo.telemetry_level = SONDER_TELEMETRY_OFF;
    sonder_engine* engine = nullptr;
    REQUIRE(sonder_engine_create(&eo, &engine) == SONDER_OK);
    REQUIRE(sonder_engine_register_mock_backend(engine) == SONDER_OK);
    sonder_model* model = nullptr;
    REQUIRE(sonder_model_load(engine, "mock", "mock:tiny", &model) == SONDER_OK);
    sonder_session_metadata metadata{sizeof(sonder_session_metadata), nullptr, nullptr, nullptr, nullptr};
    sonder_session* session = nullptr;
    CHECK(sonder_session_create_with_metadata(nullptr, model, nullptr, &metadata, &session) == SONDER_ERROR_INVALID_ARGUMENT);
    metadata.struct_size = offsetof(sonder_session_metadata, task_id);
    CHECK(sonder_session_create_with_metadata(engine, model, nullptr, &metadata, &session) == SONDER_ERROR_INVALID_ARGUMENT);
    CHECK(session == nullptr);
    metadata.struct_size = sizeof(metadata);
    const std::string invalid[] = {"", std::string(129, 'a'), "private/id", "line\nbreak", "h\xC3\xA9llo"};
    for (const auto& value : invalid) {
        metadata.run_id = value.c_str();
        CHECK(sonder_session_create_with_metadata(engine, model, nullptr, &metadata, &session) == SONDER_ERROR_INVALID_ARGUMENT);
        CHECK(session == nullptr);
        if (!value.empty()) {
            CHECK(std::string(sonder_last_error_message()).find(value) == std::string::npos);
        }
    }
    const std::string longest(128, 'a');
    metadata.run_id = longest.c_str();
    REQUIRE(sonder_session_create_with_metadata(engine, model, nullptr, &metadata, &session) == SONDER_OK);
    sonder_session_destroy(session);
    metadata.run_id = nullptr;
    REQUIRE(sonder_session_create_with_metadata(engine, model, nullptr, &metadata, &session) == SONDER_OK);
    sonder_session_destroy(session);
    REQUIRE(sonder_session_create_with_metadata(engine, model, nullptr, nullptr, &session) == SONDER_OK);
    sonder_session_destroy(session);
    sonder_model_release(model);
    sonder_engine_destroy(engine);
}

TEST_CASE("C ABI contains a C++ token callback exception and permits session reuse") {
    sonder_engine_options eo;
    sonder_engine_options_init(&eo);
    eo.telemetry_level = SONDER_TELEMETRY_OFF;
    sonder_engine* raw_engine = nullptr;
    REQUIRE(sonder_engine_create(&eo, &raw_engine) == SONDER_OK);
    const std::unique_ptr<sonder_engine, decltype(&sonder_engine_destroy)> engine(raw_engine, &sonder_engine_destroy);
    REQUIRE(sonder_engine_register_mock_backend(engine.get()) == SONDER_OK);
    sonder_model* raw_model = nullptr;
    REQUIRE(sonder_model_load(engine.get(), "mock", "mock:tiny", &raw_model) == SONDER_OK);
    const std::unique_ptr<sonder_model, decltype(&sonder_model_release)> model(raw_model, &sonder_model_release);
    sonder_sampling_config cfg;
    sonder_sampling_config_init(&cfg);
    cfg.temperature = 0.0f;
    cfg.max_tokens = 4;
    sonder_session* raw_session = nullptr;
    REQUIRE(sonder_session_create(engine.get(), model.get(), &cfg, &raw_session) == SONDER_OK);
    const std::unique_ptr<sonder_session, decltype(&sonder_session_destroy)> session(raw_session, &sonder_session_destroy);
    int calls = 0;
    const auto throwing = [](void* user, const char*, size_t) -> int {
        ++*static_cast<int*>(user);
        throw std::runtime_error("C++ callback failure");
    };
    sonder_generation_stats stats{};
    stats.struct_size = sizeof(stats);
    sonder_status status = SONDER_OK;
    CHECK_NOTHROW(status = sonder_session_generate(session.get(), "callback exception", throwing, &calls, &stats));
    CHECK(status == SONDER_ERROR_INTERNAL);
    CHECK(calls == 1);
    Count count;
    REQUIRE(sonder_session_generate(session.get(), "immediate reuse", on_token, &count, &stats) == SONDER_OK);
    CHECK(stats.outcome == SONDER_OUTCOME_COMPLETED);
    CHECK(count.chunks == 4);
    CHECK(calls == 1);
}

namespace {
struct TelemetryCapture {
    mutable std::mutex mutex;
    std::vector<std::string> lines;

    std::vector<std::string> snapshot() const {
        std::lock_guard<std::mutex> lock(mutex);
        return lines;
    }

    std::size_t size() const {
        std::lock_guard<std::mutex> lock(mutex);
        return lines.size();
    }
};

void capture_telemetry_line(void* user_data, const char* json_line, size_t length) {
    auto* cap = static_cast<TelemetryCapture*>(user_data);
    std::lock_guard<std::mutex> lock(cap->mutex);
    cap->lines.emplace_back(json_line, length);
}

bool contains_event(const std::vector<std::string>& lines, const char* needle) {
    for (const auto& line : lines) {
        if (line.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}
}  // namespace

TEST_CASE("GPU inventory C ABI enumerates devices and validates arguments") {
    static_assert(std::is_standard_layout_v<sonder_gpu_info>);
    static_assert(std::is_trivial_v<sonder_gpu_info>);
    static_assert(std::is_trivially_copyable_v<sonder_gpu_info>);

    CHECK(sonder_gpu_device_info(0, nullptr) == SONDER_ERROR_INVALID_ARGUMENT);
    sonder_gpu_info undersized{};
    undersized.struct_size = 0;
    CHECK(sonder_gpu_device_info(0, &undersized) == SONDER_ERROR_INVALID_ARGUMENT);
    undersized.struct_size = static_cast<uint32_t>(sizeof(sonder_gpu_info) - 1);
    CHECK(sonder_gpu_device_info(0, &undersized) == SONDER_ERROR_INVALID_ARGUMENT);

    const size_t count = sonder_gpu_device_count();
    for (size_t i = 0; i < count; ++i) {
        sonder_gpu_info info;
        std::memset(&info, 0xA5, sizeof(info));
        info.struct_size = sizeof(sonder_gpu_info);
        REQUIRE(sonder_gpu_device_info(i, &info) == SONDER_OK);
        CHECK(info.struct_size == sizeof(sonder_gpu_info));
        CHECK(std::memchr(info.id, '\0', sizeof(info.id)) != nullptr);
        CHECK(std::memchr(info.name, '\0', sizeof(info.name)) != nullptr);
        CHECK(std::memchr(info.vendor, '\0', sizeof(info.vendor)) != nullptr);
        CHECK(std::memchr(info.backend_hint, '\0', sizeof(info.backend_hint)) != nullptr);
        CHECK(std::memchr(info.source, '\0', sizeof(info.source)) != nullptr);
        CHECK(info.id[0] != '\0');
        CHECK(info.vendor[0] != '\0');
        CHECK(info.source[0] != '\0');
        CHECK((info.is_integrated_uma == 0 || info.is_integrated_uma == 1));
        if (!info.has_dedicated_total) CHECK(info.dedicated_total_bytes == 0);
        if (!info.has_dedicated_free) CHECK(info.dedicated_free_bytes == 0);
        if (!info.has_shared_total) CHECK(info.shared_total_bytes == 0);
        if (!info.has_effective_vram) CHECK(info.effective_vram_mib == 0);
        if (!info.has_effective_free_vram) CHECK(info.effective_free_vram_mib == 0);
        // Implicit padding bytes between device_id and dedicated_total_bytes must be zeroed.
        const auto* raw = reinterpret_cast<const unsigned char*>(&info);
        const std::size_t pad_begin = offsetof(sonder_gpu_info, device_id) + sizeof(info.device_id);
        const std::size_t pad_end = offsetof(sonder_gpu_info, dedicated_total_bytes);
        for (std::size_t p = pad_begin; p < pad_end; ++p) {
            CHECK(raw[p] == 0u);
        }
    }

    sonder_gpu_info oob{};
    oob.struct_size = sizeof(sonder_gpu_info);
    CHECK(sonder_gpu_device_info(count, &oob) == SONDER_ERROR_NOT_FOUND);
    CHECK(sonder_gpu_device_info(count + 64, &oob) == SONDER_ERROR_NOT_FOUND);

    struct ExtendedGpuInfo {
        sonder_gpu_info base;
        uint64_t guard;
    } extended{};
    extended.base.struct_size = sizeof(ExtendedGpuInfo);
    extended.guard = 0x123456789ABCDEF0ull;
    if (count > 0) {
        REQUIRE(sonder_gpu_device_info(0, &extended.base) == SONDER_OK);
        CHECK(extended.guard == 0x123456789ABCDEF0ull);
    } else {
        CHECK(sonder_gpu_device_info(0, &extended.base) == SONDER_ERROR_NOT_FOUND);
    }
}

TEST_CASE("request metadata v1 backwards compatibility and scheduling validation") {
    struct LegacyRequestMetadata {
        uint32_t struct_size;
        const char* parent_request_id;
    };
    static_assert(std::is_standard_layout_v<sonder_request_metadata>);
    static_assert(std::is_trivial_v<sonder_request_metadata>);
    static_assert(std::is_trivially_copyable_v<sonder_request_metadata>);
    static_assert(sizeof(LegacyRequestMetadata) < sizeof(sonder_request_metadata));
    static_assert(SONDER_WORKLOAD_DEFAULT == 0);
    static_assert(SONDER_WORKLOAD_INTERACTIVE_USER == 1);
    static_assert(SONDER_WORKLOAD_MAINTENANCE == 7);

    TelemetryCapture legacy_cap;
    TelemetryCapture sched_cap;

    sonder_engine_options eo;
    sonder_engine_options_init(&eo);
    eo.telemetry_level = SONDER_TELEMETRY_METRICS;
    sonder_engine* raw_engine = nullptr;
    REQUIRE(sonder_engine_create(&eo, &raw_engine) == SONDER_OK);
    const std::unique_ptr<sonder_engine, decltype(&sonder_engine_destroy)> engine(raw_engine, &sonder_engine_destroy);

    REQUIRE(sonder_engine_set_telemetry_callback(engine.get(), capture_telemetry_line, &legacy_cap) == SONDER_OK);
    REQUIRE(sonder_engine_register_mock_backend(engine.get()) == SONDER_OK);

    sonder_model* raw_model = nullptr;
    REQUIRE(sonder_model_load(engine.get(), "mock", "mock:tiny", &raw_model) == SONDER_OK);
    const std::unique_ptr<sonder_model, decltype(&sonder_model_release)> model(raw_model, &sonder_model_release);

    sonder_sampling_config cfg;
    sonder_sampling_config_init(&cfg);
    cfg.temperature = 0.0f;
    cfg.max_tokens = 3;
    sonder_session* raw_session = nullptr;
    REQUIRE(sonder_session_create(engine.get(), model.get(), &cfg, &raw_session) == SONDER_OK);
    const std::unique_ptr<sonder_session, decltype(&sonder_session_destroy)> session(raw_session,
                                                                                     &sonder_session_destroy);

    // Legacy v1 struct_size: invalid values past v1 must be ignored.
    sonder_request_metadata legacy{};
    legacy.struct_size = sizeof(LegacyRequestMetadata);
    legacy.parent_request_id = "legacy-v1:parent";
    legacy.workload_class = 999;
    legacy.priority = -999;
    const sonder_chat_message msg{sizeof(sonder_chat_message), "user", "hi"};
    const sonder_chat_message* messages[] = {&msg};
    REQUIRE(sonder_session_generate_with_metadata(session.get(), "legacy gen", &legacy, nullptr, nullptr, nullptr) ==
            SONDER_OK);
    REQUIRE(sonder_session_chat_with_metadata(session.get(), messages, 1, &legacy, nullptr, nullptr, nullptr) ==
            SONDER_OK);

    // Zero-initialized full struct selects SONDER_WORKLOAD_DEFAULT (0) and priority 0 (no escalation).
    sonder_request_metadata zeroed;
    std::memset(&zeroed, 0, sizeof(zeroed));
    zeroed.struct_size = sizeof(sonder_request_metadata);
    zeroed.parent_request_id = "zeroed:parent";
    REQUIRE(sonder_session_generate_with_metadata(session.get(), "zeroed gen", &zeroed, nullptr, nullptr, nullptr) ==
            SONDER_OK);

    // Flush legacy + zeroed events into legacy_cap and verify no priority_class was injected.
    REQUIRE(sonder_engine_set_telemetry_callback(engine.get(), capture_telemetry_line, &sched_cap) == SONDER_OK);
    const auto legacy_lines = legacy_cap.snapshot();
    CHECK(contains_event(legacy_lines, "\"parent_request_id\":\"legacy-v1:parent\""));
    CHECK(contains_event(legacy_lines, "\"parent_request_id\":\"zeroed:parent\""));
    CHECK_FALSE(contains_event(legacy_lines, "\"priority_class\""));

    // Undersized struct_size is rejected before submission.
    sonder_request_metadata bad_size{};
    bad_size.struct_size = static_cast<uint32_t>(sizeof(LegacyRequestMetadata) - 1);
    Count count;
    CHECK(sonder_session_generate_with_metadata(session.get(), "bad size", &bad_size, on_token, &count, nullptr) ==
          SONDER_ERROR_INVALID_ARGUMENT);
    CHECK(sonder_session_chat_with_metadata(session.get(), messages, 1, &bad_size, on_token, &count, nullptr) ==
          SONDER_ERROR_INVALID_ARGUMENT);
    CHECK(count.chunks == 0);

    // Valid extended scheduling metadata (all boundaries and classes).
    sonder_request_metadata ext{};
    ext.struct_size = sizeof(sonder_request_metadata);
    ext.parent_request_id = "sched-parent:1";
    ext.workload_class = SONDER_WORKLOAD_BACKGROUND_INDEXING;
    ext.priority = 0;
    REQUIRE(sonder_session_generate_with_metadata(session.get(), "bg req", &ext, nullptr, nullptr, nullptr) ==
            SONDER_OK);

    ext.workload_class = SONDER_WORKLOAD_IMPLEMENTATION_WORKER;
    ext.priority = 0;
    REQUIRE(sonder_session_generate_with_metadata(session.get(), "subagent req", &ext, nullptr, nullptr, nullptr) ==
            SONDER_OK);

    ext.workload_class = SONDER_WORKLOAD_INTERACTIVE_USER;
    ext.priority = 16;
    REQUIRE(sonder_session_chat_with_metadata(session.get(), messages, 1, &ext, nullptr, nullptr, nullptr) ==
            SONDER_OK);

    ext.workload_class = SONDER_WORKLOAD_MAINTENANCE;
    ext.priority = -16;
    REQUIRE(sonder_session_generate_with_metadata(session.get(), "maint req", &ext, nullptr, nullptr, nullptr) ==
            SONDER_OK);

    ext.workload_class = SONDER_WORKLOAD_DEFAULT;
    ext.priority = 0;
    REQUIRE(sonder_session_generate_with_metadata(session.get(), "default req", &ext, nullptr, nullptr, nullptr) ==
            SONDER_OK);

    REQUIRE(sonder_engine_set_telemetry_callback(engine.get(), nullptr, nullptr) == SONDER_OK);
    const auto sched_lines = sched_cap.snapshot();
    CHECK(contains_event(sched_lines, "\"priority_class\":\"background\""));
    CHECK(contains_event(sched_lines, "\"priority_class\":\"subagent\""));
    CHECK(contains_event(sched_lines, "\"priority_class\":\"interactive\""));

    // Out-of-range workload_class and priority are rejected before submission.
    for (const int32_t bad_workload : {-2, -1, 8, 42}) {
        ext.workload_class = bad_workload;
        ext.priority = 0;
        CHECK(sonder_session_generate_with_metadata(session.get(), "bad wl", &ext, on_token, &count, nullptr) ==
              SONDER_ERROR_INVALID_ARGUMENT);
        CHECK(std::string(sonder_last_error_message()).find("workload_class") != std::string::npos);
        CHECK(sonder_session_chat_with_metadata(session.get(), messages, 1, &ext, on_token, &count, nullptr) ==
              SONDER_ERROR_INVALID_ARGUMENT);
    }
    ext.workload_class = SONDER_WORKLOAD_DEFAULT;
    for (const int32_t bad_priority : {-17, 17, 100}) {
        ext.priority = bad_priority;
        CHECK(sonder_session_generate_with_metadata(session.get(), "bad prio", &ext, on_token, &count, nullptr) ==
              SONDER_ERROR_INVALID_ARGUMENT);
        CHECK(std::string(sonder_last_error_message()).find("priority") != std::string::npos);
        CHECK(sonder_session_chat_with_metadata(session.get(), messages, 1, &ext, on_token, &count, nullptr) ==
              SONDER_ERROR_INVALID_ARGUMENT);
    }
    CHECK(count.chunks == 0);
}

TEST_CASE("telemetry callback receives observatory events and stops after clearing") {
    CHECK(sonder_engine_set_telemetry_callback(nullptr, capture_telemetry_line, nullptr) ==
          SONDER_ERROR_INVALID_ARGUMENT);

    TelemetryCapture cap1;
    TelemetryCapture cap2;

    sonder_engine_options eo;
    sonder_engine_options_init(&eo);
    eo.telemetry_level = SONDER_TELEMETRY_STANDARD;
    eo.telemetry_jsonl_path = nullptr;
    sonder_engine* raw_engine = nullptr;
    REQUIRE(sonder_engine_create(&eo, &raw_engine) == SONDER_OK);
    std::unique_ptr<sonder_engine, decltype(&sonder_engine_destroy)> engine(raw_engine, &sonder_engine_destroy);

    // Clearing before any callback is registered is a valid no-op.
    CHECK(sonder_engine_set_telemetry_callback(engine.get(), nullptr, nullptr) == SONDER_OK);

    REQUIRE(sonder_engine_set_telemetry_callback(engine.get(), capture_telemetry_line, &cap1) == SONDER_OK);
    REQUIRE(sonder_engine_register_mock_backend(engine.get()) == SONDER_OK);

    sonder_model* raw_model = nullptr;
    REQUIRE(sonder_model_load(engine.get(), "mock", "mock:tiny", &raw_model) == SONDER_OK);
    std::unique_ptr<sonder_model, decltype(&sonder_model_release)> model(raw_model, &sonder_model_release);

    sonder_sampling_config cfg;
    sonder_sampling_config_init(&cfg);
    cfg.temperature = 0.0f;
    cfg.max_tokens = 4;
    sonder_session* raw_session = nullptr;
    REQUIRE(sonder_session_create(engine.get(), model.get(), &cfg, &raw_session) == SONDER_OK);
    std::unique_ptr<sonder_session, decltype(&sonder_session_destroy)> session(raw_session, &sonder_session_destroy);

    sonder_generation_stats stats{};
    stats.struct_size = sizeof(stats);
    REQUIRE(sonder_session_generate(session.get(), "first callback generation", nullptr, nullptr, &stats) == SONDER_OK);
    CHECK(stats.outcome == SONDER_OUTCOME_COMPLETED);

    // Replacing callback flushes cap1 and switches delivery to cap2.
    REQUIRE(sonder_engine_set_telemetry_callback(engine.get(), capture_telemetry_line, &cap2) == SONDER_OK);
    const auto lines1 = cap1.snapshot();
    REQUIRE_FALSE(lines1.empty());
    for (const auto& line : lines1) {
        CHECK(line.find("\"schema\":\"sonder.observatory.event/1\"") != std::string::npos);
        CHECK(line.find('\n') == std::string::npos);
    }
    CHECK(contains_event(lines1, "\"event_type\":\"request.queued\""));
    CHECK(contains_event(lines1, "\"event_type\":\"request.started\""));
    CHECK(contains_event(lines1, "\"event_type\":\"inference.token.generated\""));
    CHECK(contains_event(lines1, "\"event_type\":\"request.completed\""));
    const std::size_t cap1_after_switch = cap1.size();

    REQUIRE(sonder_session_generate(session.get(), "second callback generation", nullptr, nullptr, &stats) ==
            SONDER_OK);
    CHECK(stats.outcome == SONDER_OUTCOME_COMPLETED);

    // Clearing with NULL flushes cap2 and detaches the callback sink.
    REQUIRE(sonder_engine_set_telemetry_callback(engine.get(), nullptr, nullptr) == SONDER_OK);
    const auto lines2 = cap2.snapshot();
    REQUIRE_FALSE(lines2.empty());
    CHECK(contains_event(lines2, "\"schema\":\"sonder.observatory.event/1\""));
    CHECK(contains_event(lines2, "\"event_type\":\"request.completed\""));
    const std::size_t cap2_after_clear = cap2.size();

    // Subsequent generation and full teardown drain must not invoke either detached callback.
    REQUIRE(sonder_session_generate(session.get(), "after clear generation", nullptr, nullptr, &stats) == SONDER_OK);
    CHECK(stats.outcome == SONDER_OUTCOME_COMPLETED);
    session.reset();
    model.reset();
    engine.reset();
    CHECK(cap1.size() == cap1_after_switch);
    CHECK(cap2.size() == cap2_after_clear);
}

TEST_CASE("telemetry callback contains exceptions and detaches on engine destroy") {
    sonder_engine_options eo;
    sonder_engine_options_init(&eo);
    eo.telemetry_level = SONDER_TELEMETRY_METRICS;
    sonder_engine* engine = nullptr;
    REQUIRE(sonder_engine_create(&eo, &engine) == SONDER_OK);
    REQUIRE(sonder_engine_register_mock_backend(engine) == SONDER_OK);

    sonder_model* model = nullptr;
    REQUIRE(sonder_model_load(engine, "mock", "mock:tiny", &model) == SONDER_OK);
    sonder_sampling_config cfg;
    sonder_sampling_config_init(&cfg);
    cfg.temperature = 0.0f;
    cfg.max_tokens = 3;
    sonder_session* session = nullptr;
    REQUIRE(sonder_session_create(engine, model, &cfg, &session) == SONDER_OK);
    sonder_model_release(model);

    std::atomic<int> throwing_calls{0};
    const auto throwing_cb = [](void* user, const char*, size_t) {
        static_cast<std::atomic<int>*>(user)->fetch_add(1, std::memory_order_relaxed);
        throw std::runtime_error("C++ telemetry callback exception");
    };
    REQUIRE(sonder_engine_set_telemetry_callback(engine, throwing_cb, &throwing_calls) == SONDER_OK);
    REQUIRE(sonder_session_generate(session, "throwing telemetry", nullptr, nullptr, nullptr) == SONDER_OK);

    // Switch to a clean counter callback; sink must still be alive after throwing_cb.
    std::atomic<int> clean_calls{0};
    const auto clean_cb = [](void* user, const char*, size_t) {
        static_cast<std::atomic<int>*>(user)->fetch_add(1, std::memory_order_relaxed);
    };
    REQUIRE(sonder_engine_set_telemetry_callback(engine, clean_cb, &clean_calls) == SONDER_OK);
    CHECK(throwing_calls.load(std::memory_order_relaxed) > 0);
    REQUIRE(sonder_session_generate(session, "before engine destroy", nullptr, nullptr, nullptr) == SONDER_OK);

    // Destroy engine BEFORE session: callback must flush and detach cleanly so
    // later session activity on the kept-alive engine never invokes a dangling callback.
    sonder_engine_destroy(engine);
    const int calls_at_destroy = clean_calls.load(std::memory_order_relaxed);
    CHECK(calls_at_destroy > 0);

    REQUIRE(sonder_session_generate(session, "after engine destroy", nullptr, nullptr, nullptr) == SONDER_OK);
    sonder_session_destroy(session);
    CHECK(clean_calls.load(std::memory_order_relaxed) == calls_at_destroy);
}

TEST_CASE("C ABI v1.x generation stats backward compatibility and extended timings") {
    struct LegacyGenerationStats {
        uint32_t struct_size;
        sonder_outcome outcome;
        uint64_t prompt_tokens;
        uint64_t completion_tokens;
        uint64_t chunks;
        double ttft_ms;
        double total_ms;
    };
    static_assert(sizeof(LegacyGenerationStats) == 48);
    static_assert(sizeof(sonder_generation_stats) == 136);
    static_assert(sizeof(sonder_request_metadata) == 104);
    static_assert(sizeof(sonder_tool_definition) == 32);
    static_assert(sizeof(sonder_embed_stats) == 40);

    sonder_engine_options eo;
    sonder_engine_options_init(&eo);
    eo.telemetry_level = SONDER_TELEMETRY_OFF;
    sonder_engine* raw_engine = nullptr;
    REQUIRE(sonder_engine_create(&eo, &raw_engine) == SONDER_OK);
    const std::unique_ptr<sonder_engine, decltype(&sonder_engine_destroy)> engine(raw_engine, &sonder_engine_destroy);
    REQUIRE(sonder_engine_register_mock_backend(engine.get()) == SONDER_OK);

    sonder_model* raw_model = nullptr;
    REQUIRE(sonder_model_load(engine.get(), "mock", "mock:tiny", &raw_model) == SONDER_OK);
    const std::unique_ptr<sonder_model, decltype(&sonder_model_release)> model(raw_model, &sonder_model_release);

    sonder_sampling_config cfg;
    sonder_sampling_config_init(&cfg);
    cfg.temperature = 0.0f;
    cfg.max_tokens = 4;
    sonder_session* raw_session = nullptr;
    REQUIRE(sonder_session_create(engine.get(), model.get(), &cfg, &raw_session) == SONDER_OK);
    const std::unique_ptr<sonder_session, decltype(&sonder_session_destroy)> session(raw_session,
                                                                                     &sonder_session_destroy);

    // Caller compiled against v1 48-byte struct_size must never have trailing bytes overwritten.
    alignas(sonder_generation_stats) unsigned char buf[sizeof(sonder_generation_stats) + 16];
    std::memset(buf, 0x5A, sizeof(buf));
    auto* legacy_stats = reinterpret_cast<sonder_generation_stats*>(buf);
    legacy_stats->struct_size = sizeof(LegacyGenerationStats);
    REQUIRE(sonder_session_generate(session.get(), "v1 stats compatibility", nullptr, nullptr, legacy_stats) ==
            SONDER_OK);
    CHECK(legacy_stats->outcome == SONDER_OUTCOME_COMPLETED);
    CHECK(legacy_stats->completion_tokens == 4);
    for (std::size_t i = sizeof(LegacyGenerationStats); i < sizeof(buf); ++i) {
        CAPTURE(i);
        REQUIRE(buf[i] == 0x5A);
    }

    // Undersized stats struct is rejected.
    sonder_generation_stats tiny_stats{};
    tiny_stats.struct_size = static_cast<uint32_t>(sizeof(LegacyGenerationStats) - 1);
    CHECK(sonder_session_generate(session.get(), "tiny stats", nullptr, nullptr, &tiny_stats) ==
          SONDER_ERROR_INVALID_ARGUMENT);

    // Full v1.x stats populates stop_reason and timing fields cleanly.
    sonder_generation_stats full_stats;
    std::memset(&full_stats, 0xA5, sizeof(full_stats));
    full_stats.struct_size = sizeof(sonder_generation_stats);
    REQUIRE(sonder_session_generate(session.get(), "v1x full stats", nullptr, nullptr, &full_stats) == SONDER_OK);
    CHECK(full_stats.outcome == SONDER_OUTCOME_COMPLETED);
    CHECK(full_stats.completion_tokens == 4);
    CHECK(full_stats.stop_reason == SONDER_STOP_MAX_TOKENS);
    CHECK(full_stats.has_cached_tokens == 0);
    CHECK(full_stats.cached_tokens == 0);
    CHECK(full_stats.has_draft_tokens == 0);
    CHECK(full_stats.draft_tokens == 0);
    CHECK(full_stats.draft_accepted_tokens == 0);
    CHECK(full_stats.reserved_flags == 0);
}

TEST_CASE("C ABI v1.x generate_ex, chat_ex tool calling, and request controls validation") {
    sonder_engine_options eo;
    sonder_engine_options_init(&eo);
    eo.telemetry_level = SONDER_TELEMETRY_OFF;
    sonder_engine* raw_engine = nullptr;
    REQUIRE(sonder_engine_create(&eo, &raw_engine) == SONDER_OK);
    const std::unique_ptr<sonder_engine, decltype(&sonder_engine_destroy)> engine(raw_engine, &sonder_engine_destroy);
    REQUIRE(sonder_engine_register_mock_backend(engine.get()) == SONDER_OK);

    sonder_model* raw_model = nullptr;
    REQUIRE(sonder_model_load(engine.get(), "mock", "mock:tiny", &raw_model) == SONDER_OK);
    const std::unique_ptr<sonder_model, decltype(&sonder_model_release)> model(raw_model, &sonder_model_release);

    sonder_sampling_config cfg;
    sonder_sampling_config_init(&cfg);
    cfg.temperature = 0.0f;
    cfg.max_tokens = 6;
    sonder_session* raw_session = nullptr;
    REQUIRE(sonder_session_create(engine.get(), model.get(), &cfg, &raw_session) == SONDER_OK);
    const std::unique_ptr<sonder_session, decltype(&sonder_session_destroy)> session(raw_session,
                                                                                     &sonder_session_destroy);

    struct ChunkCollector {
        std::string text;
        std::string reasoning;
        std::string tool_id;
        std::string tool_name;
        std::string tool_args;
        int text_events = 0;
        int tool_events = 0;
        int stop_after = -1;
    };
    const auto on_chunk = [](void* user, const sonder_chunk_event* ev) -> int {
        auto* c = static_cast<ChunkCollector*>(user);
        if (ev->kind == SONDER_CHUNK_TEXT) {
            c->text.append(ev->text, ev->text_length);
            ++c->text_events;
        } else if (ev->kind == SONDER_CHUNK_REASONING) {
            c->reasoning.append(ev->text, ev->text_length);
        } else if (ev->kind == SONDER_CHUNK_TOOL_CALL_DELTA) {
            if (ev->tool_call_id) {
                c->tool_id = ev->tool_call_id;
            }
            if (ev->tool_call_name) {
                c->tool_name = ev->tool_call_name;
            }
            if (ev->text && ev->text_length > 0) {
                c->tool_args.append(ev->text, ev->text_length);
            }
            ++c->tool_events;
        }
        return (c->stop_after > 0 && (c->text_events + c->tool_events) >= c->stop_after) ? 1 : 0;
    };

    // generate_ex with v1.x request controls (response_format + reasoning hints)
    sonder_request_metadata meta{};
    meta.struct_size = sizeof(sonder_request_metadata);
    meta.parent_request_id = "v1x-gen:1";
    meta.response_format_type = "json_object";
    meta.separate_reasoning = 1;
    meta.enable_thinking = 1;
    meta.reasoning_effort = "medium";
    meta.has_reasoning_budget = 1;
    meta.reasoning_budget_tokens = 256;

    ChunkCollector gen_col;
    sonder_generation_stats stats{};
    stats.struct_size = sizeof(stats);
    REQUIRE(sonder_session_generate_ex(session.get(), "structured generate", &meta, on_chunk, &gen_col, &stats) ==
            SONDER_OK);
    CHECK(stats.outcome == SONDER_OUTCOME_COMPLETED);
    CHECK(gen_col.text_events == 6);
    CHECK_FALSE(gen_col.text.empty());

    // Early callback stop through generate_ex sets SONDER_STOP_CALLBACK.
    ChunkCollector early_col;
    early_col.stop_after = 2;
    REQUIRE(sonder_session_generate_ex(session.get(), "stop early ex", nullptr, on_chunk, &early_col, &stats) ==
            SONDER_OK);
    CHECK(early_col.text_events == 2);
    CHECK(stats.stop_reason == SONDER_STOP_CALLBACK);

    // chat_ex with native tool definition and function tool_choice triggers MockBackend tool_call_deltas.
    const sonder_tool_definition tool{
        sizeof(sonder_tool_definition),
        0,
        "get_weather",
        "Look up current weather",
        R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})",
    };
    sonder_request_metadata tool_meta{};
    tool_meta.struct_size = sizeof(sonder_request_metadata);
    tool_meta.tools = &tool;
    tool_meta.tool_count = 1;
    tool_meta.tool_choice_mode = SONDER_TOOL_CHOICE_FUNCTION;
    tool_meta.tool_choice_function = "get_weather";

    const sonder_chat_message msg{sizeof(sonder_chat_message), "user", "What is the weather in Austin?"};
    const sonder_chat_message* messages[] = {&msg};
    ChunkCollector tool_col;
    REQUIRE(sonder_session_chat_ex(session.get(), messages, 1, &tool_meta, on_chunk, &tool_col, &stats) == SONDER_OK);
    CHECK(stats.outcome == SONDER_OUTCOME_COMPLETED);
    CHECK(tool_col.tool_events == 2);
    CHECK(tool_col.tool_name == "get_weather");
    CHECK(tool_col.tool_id.rfind("call_mock_", 0) == 0);
    CHECK(tool_col.tool_args.find("city") != std::string::npos);

    // Invalid v1.x request controls are rejected before submission.
    sonder_request_metadata bad{};
    bad.struct_size = sizeof(sonder_request_metadata);
    bad.response_format_type = "xml";
    CHECK(sonder_session_generate_ex(session.get(), "bad", &bad, nullptr, nullptr, nullptr) ==
          SONDER_ERROR_INVALID_ARGUMENT);

    bad = sonder_request_metadata{};
    bad.struct_size = sizeof(sonder_request_metadata);
    bad.response_format_type = "json_object";
    bad.response_format_schema = R"({"type":"object"})";
    CHECK(sonder_session_generate_ex(session.get(), "bad", &bad, nullptr, nullptr, nullptr) ==
          SONDER_ERROR_INVALID_ARGUMENT);

    bad = sonder_request_metadata{};
    bad.struct_size = sizeof(sonder_request_metadata);
    bad.enable_thinking = 2;
    CHECK(sonder_session_generate_ex(session.get(), "bad", &bad, nullptr, nullptr, nullptr) ==
          SONDER_ERROR_INVALID_ARGUMENT);

    bad = sonder_request_metadata{};
    bad.struct_size = sizeof(sonder_request_metadata);
    bad.has_reasoning_budget = 1;
    bad.reasoning_budget_tokens = -5;
    CHECK(sonder_session_generate_ex(session.get(), "bad", &bad, nullptr, nullptr, nullptr) ==
          SONDER_ERROR_INVALID_ARGUMENT);

    bad = sonder_request_metadata{};
    bad.struct_size = sizeof(sonder_request_metadata);
    bad.tool_count = 1;
    bad.tools = nullptr;
    CHECK(sonder_session_chat_ex(session.get(), messages, 1, &bad, nullptr, nullptr, nullptr) ==
          SONDER_ERROR_INVALID_ARGUMENT);

    bad = sonder_request_metadata{};
    bad.struct_size = sizeof(sonder_request_metadata);
    bad.tool_choice_mode = SONDER_TOOL_CHOICE_FUNCTION;
    bad.tool_choice_function = nullptr;
    CHECK(sonder_session_chat_ex(session.get(), messages, 1, &bad, nullptr, nullptr, nullptr) ==
          SONDER_ERROR_INVALID_ARGUMENT);

    // v1_sched struct_size ignores garbage in appended v1.x control fields.
    struct V1SchedMeta {
        uint32_t struct_size;
        const char* parent_request_id;
        int32_t workload_class;
        int32_t priority;
    };
    bad = sonder_request_metadata{};
    bad.struct_size = sizeof(V1SchedMeta);
    bad.enable_thinking = 99;
    bad.response_format_type = "invalid";
    bad.tool_count = 99999;
    REQUIRE(sonder_session_generate_ex(session.get(), "legacy sched size", &bad, nullptr, nullptr, nullptr) ==
            SONDER_OK);

    // A v1.x record cut off before the tool fields also ignores the garbage in them.
    static_assert(sizeof(void*) != 8 ||
                  (offsetof(sonder_request_metadata, tools) == 88 &&
                   offsetof(sonder_request_metadata, tool_count) == 96 &&
                   offsetof(sonder_request_metadata, tool_count) + sizeof(size_t) == sizeof(sonder_request_metadata)));
    sonder_request_metadata partial_v1x{};
    partial_v1x.struct_size = static_cast<uint32_t>(offsetof(sonder_request_metadata, tool_count));
    partial_v1x.response_format_type = "invalid";
    partial_v1x.enable_thinking = 99;
    partial_v1x.tool_count = 99999;
    REQUIRE(sonder_session_generate_ex(session.get(), "partial v1x prefix", &partial_v1x, nullptr, nullptr,
                                       nullptr) == SONDER_OK);
}

TEST_CASE("C ABI v1.x session embed returns deterministic vectors and validates arguments") {
    sonder_engine_options eo;
    sonder_engine_options_init(&eo);
    eo.telemetry_level = SONDER_TELEMETRY_OFF;
    sonder_engine* raw_engine = nullptr;
    REQUIRE(sonder_engine_create(&eo, &raw_engine) == SONDER_OK);
    const std::unique_ptr<sonder_engine, decltype(&sonder_engine_destroy)> engine(raw_engine, &sonder_engine_destroy);
    REQUIRE(sonder_engine_register_mock_backend(engine.get()) == SONDER_OK);

    sonder_model* raw_model = nullptr;
    REQUIRE(sonder_model_load(engine.get(), "mock", "mock:tiny", &raw_model) == SONDER_OK);
    const std::unique_ptr<sonder_model, decltype(&sonder_model_release)> model(raw_model, &sonder_model_release);

    sonder_session* raw_session = nullptr;
    REQUIRE(sonder_session_create(engine.get(), model.get(), nullptr, &raw_session) == SONDER_OK);
    const std::unique_ptr<sonder_session, decltype(&sonder_session_destroy)> session(raw_session,
                                                                                     &sonder_session_destroy);

    struct EmbedCollector {
        std::vector<std::vector<float>> vectors;
    };
    const auto on_embed = [](void* user, size_t index, const float* values, size_t dims) -> int {
        auto* c = static_cast<EmbedCollector*>(user);
        CHECK(index == c->vectors.size());
        c->vectors.emplace_back(values, values + dims);
        return 0;
    };

    const char* inputs[] = {"alpha beta", "gamma delta epsilon"};
    sonder_embed_stats stats{};
    stats.struct_size = sizeof(sonder_embed_stats);
    EmbedCollector col;
    REQUIRE(sonder_session_embed(session.get(), inputs, 2, nullptr, on_embed, &col, &stats) == SONDER_OK);
    CHECK(stats.embedding_count == 2);
    CHECK(stats.dimensions == 16);
    CHECK(stats.prompt_tokens >= 2);
    REQUIRE(col.vectors.size() == 2);
    CHECK(col.vectors[0].size() == 16);
    CHECK(col.vectors[1].size() == 16);
    CHECK(col.vectors[0] != col.vectors[1]);

    // Argument validation
    CHECK(sonder_session_embed(nullptr, inputs, 2, nullptr, on_embed, &col, &stats) == SONDER_ERROR_INVALID_ARGUMENT);
    CHECK(sonder_session_embed(session.get(), nullptr, 2, nullptr, on_embed, &col, &stats) ==
          SONDER_ERROR_INVALID_ARGUMENT);
    CHECK(sonder_session_embed(session.get(), inputs, 0, nullptr, on_embed, &col, &stats) ==
          SONDER_ERROR_INVALID_ARGUMENT);
    const char* with_null[] = {"ok", nullptr};
    CHECK(sonder_session_embed(session.get(), with_null, 2, nullptr, on_embed, &col, &stats) ==
          SONDER_ERROR_INVALID_ARGUMENT);
    sonder_embed_stats tiny{};
    tiny.struct_size = sizeof(sonder_embed_stats) - 1;
    CHECK(sonder_session_embed(session.get(), inputs, 2, nullptr, on_embed, &col, &tiny) ==
          SONDER_ERROR_INVALID_ARGUMENT);
}

TEST_CASE("C ABI v1.x tool_definition stride/reserved and embed_stats struct_size contract") {
    sonder_engine_options eo;
    sonder_engine_options_init(&eo);
    eo.telemetry_level = SONDER_TELEMETRY_OFF;
    sonder_engine* raw_engine = nullptr;
    REQUIRE(sonder_engine_create(&eo, &raw_engine) == SONDER_OK);
    const std::unique_ptr<sonder_engine, decltype(&sonder_engine_destroy)> engine(raw_engine, &sonder_engine_destroy);
    REQUIRE(sonder_engine_register_mock_backend(engine.get()) == SONDER_OK);

    sonder_model* raw_model = nullptr;
    REQUIRE(sonder_model_load(engine.get(), "mock", "mock:tiny", &raw_model) == SONDER_OK);
    const std::unique_ptr<sonder_model, decltype(&sonder_model_release)> model(raw_model, &sonder_model_release);

    sonder_session* raw_session = nullptr;
    REQUIRE(sonder_session_create(engine.get(), model.get(), nullptr, &raw_session) == SONDER_OK);
    const std::unique_ptr<sonder_session, decltype(&sonder_session_destroy)> session(raw_session,
                                                                                     &sonder_session_destroy);

    const sonder_chat_message msg{sizeof(sonder_chat_message), "user", "What is the weather in Austin?"};
    const sonder_chat_message* messages[] = {&msg};

    // 1) Non-zero sonder_tool_definition.reserved must be rejected.
    {
        const sonder_tool_definition bad_reserved{
            sizeof(sonder_tool_definition),
            1,
            "get_weather",
            "desc",
            "{}",
        };
        sonder_request_metadata meta{};
        meta.struct_size = sizeof(sonder_request_metadata);
        meta.tools = &bad_reserved;
        meta.tool_count = 1;
        CHECK(sonder_session_chat_ex(session.get(), messages, 1, &meta, nullptr, nullptr, nullptr) ==
              SONDER_ERROR_INVALID_ARGUMENT);
    }

    // 2) Extended ABI-v1 sonder_tool_definition array (stride > sizeof(sonder_tool_definition))
    //    must be stepped by element struct_size, not fixed sizeof(sonder_tool_definition).
    {
        struct ExtendedToolDef {
            sonder_tool_definition base;
            uint64_t future_a;
            uint64_t future_b;
        };
        static_assert(sizeof(ExtendedToolDef) > sizeof(sonder_tool_definition));
        static_assert(sizeof(ExtendedToolDef) % alignof(sonder_tool_definition) == 0);

        // future_a = 16 (< sizeof(sonder_tool_definition)) ensures fixed-stride indexing
        // reads offset 32 as a bogus small struct_size instead of crashing on RED.
        const ExtendedToolDef ext_tools[2] = {
            {{sizeof(ExtendedToolDef), 0, "first_tool", "First", "{}"}, 16u, 0u},
            {{sizeof(ExtendedToolDef), 0, "get_weather", "Weather",
              R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})"},
             16u,
             0u},
        };
        sonder_request_metadata meta{};
        meta.struct_size = sizeof(sonder_request_metadata);
        meta.tools = &ext_tools[0].base;
        meta.tool_count = 2;
        meta.tool_choice_mode = SONDER_TOOL_CHOICE_FUNCTION;
        meta.tool_choice_function = "get_weather";

        std::string observed_tool;
        const auto on_chunk = [](void* user, const sonder_chunk_event* ev) -> int {
            if (ev->kind == SONDER_CHUNK_TOOL_CALL_DELTA && ev->tool_call_name) {
                *static_cast<std::string*>(user) = ev->tool_call_name;
            }
            return 0;
        };
        CHECK(sonder_session_chat_ex(session.get(), messages, 1, &meta, on_chunk, &observed_tool, nullptr) ==
              SONDER_OK);
        CHECK(observed_tool == "get_weather");

        // Non-uniform struct_size across array elements must be rejected.
        ExtendedToolDef mismatch_tools[2] = {ext_tools[0], ext_tools[1]};
        mismatch_tools[1].base.struct_size = sizeof(sonder_tool_definition);
        meta.tools = &mismatch_tools[0].base;
        CHECK(sonder_session_chat_ex(session.get(), messages, 1, &meta, nullptr, nullptr, nullptr) ==
              SONDER_ERROR_INVALID_ARGUMENT);
    }

    // 3) sonder_session_embed with larger caller out_stats->struct_size must report
    //    the actual populated struct_size (sizeof(sonder_embed_stats)) and leave the
    //    extended caller tail untouched rather than echoing the larger size.
    {
        struct ExtendedEmbedStats {
            sonder_embed_stats base;
            uint64_t sentinel;
        };
        static_assert(sizeof(ExtendedEmbedStats) > sizeof(sonder_embed_stats));

        ExtendedEmbedStats ext{};
        ext.base.struct_size = sizeof(ExtendedEmbedStats);
        ext.sentinel = 0xDEADBEEFCAFEBABEULL;
        const char* inputs[] = {"hello world"};
        REQUIRE(sonder_session_embed(session.get(), inputs, 1, nullptr, nullptr, nullptr, &ext.base) == SONDER_OK);
        CHECK(ext.base.struct_size == sizeof(sonder_embed_stats));
        CHECK(ext.base.embedding_count == 1u);
        CHECK(ext.sentinel == 0xDEADBEEFCAFEBABEULL);
    }
}

namespace {
struct LogprobCollector {
    int text_events = 0;
    int logprob_events = 0;
    size_t max_tops = 0;
    bool top_matches_text = true;
    bool all_nonpositive = true;
};
int on_logprob_chunk(void* user, const sonder_chunk_event* ev) {
    auto* c = static_cast<LogprobCollector*>(user);
    if (ev->kind != SONDER_CHUNK_TEXT) {
        return 0;
    }
    ++c->text_events;
    if (SONDER_CHUNK_EVENT_HAS_LOGPROBS(ev) && ev->has_logprob) {
        ++c->logprob_events;
        c->all_nonpositive = c->all_nonpositive && ev->logprob <= 0.0f;
        c->max_tops = ev->top_logprob_count > c->max_tops ? ev->top_logprob_count : c->max_tops;
        if (ev->top_logprob_count > 0) {
            c->top_matches_text = c->top_matches_text && ev->top_logprobs != nullptr &&
                                  std::string(ev->top_logprobs[0].token) == std::string(ev->text, ev->text_length);
        }
    }
    return 0;
}
int collect_text(void* user, const char* text, size_t len) {
    static_cast<std::vector<std::string>*>(user)->emplace_back(text, len);
    return 0;
}
struct MockSessionFixture {
    sonder_engine* engine = nullptr;
    sonder_model* model = nullptr;
    sonder_session* session = nullptr;
    sonder_status create(const sonder_sampling_config* sampling) {
        if (!engine) {
            if (sonder_engine_create(nullptr, &engine) != SONDER_OK) return SONDER_ERROR_INTERNAL;
            if (sonder_engine_register_mock_backend(engine) != SONDER_OK) return SONDER_ERROR_INTERNAL;
            if (sonder_model_load(engine, "mock", "mock:tiny", &model) != SONDER_OK) return SONDER_ERROR_INTERNAL;
        }
        if (session) {
            sonder_session_destroy(session);
            session = nullptr;
        }
        return sonder_session_create(engine, model, sampling, &session);
    }
    ~MockSessionFixture() {
        sonder_session_destroy(session);
        sonder_model_release(model);
        sonder_engine_destroy(engine);
    }
};
}  // namespace

TEST_CASE("stop sequences set through the C struct end generation") {
    MockSessionFixture f;
    sonder_sampling_config cfg;
    sonder_sampling_config_init(&cfg);
    CHECK(cfg.stop == nullptr);
    CHECK(cfg.stop_count == 0u);
    CHECK(cfg.logprobs == 0);
    CHECK(cfg.top_logprobs == 0);
    cfg.temperature = 0.0f;
    cfg.seed = 7;
    cfg.has_seed = 1;
    cfg.max_tokens = 12;
    REQUIRE(f.create(&cfg) == SONDER_OK);
    std::vector<std::string> pieces;
    sonder_generation_stats stats{};
    stats.struct_size = sizeof(stats);
    REQUIRE(sonder_session_generate(f.session, "stop probe", collect_text, &pieces, &stats) == SONDER_OK);
    REQUIRE(pieces.size() >= 5);
    CHECK(stats.stop_reason == SONDER_STOP_MAX_TOKENS);
    std::string full;
    for (const auto& p : pieces) full += p;

    // A word from the middle of the unconstrained output becomes the stop sequence.
    std::string stop_word = pieces[3];
    while (!stop_word.empty() && stop_word.front() == ' ') stop_word.erase(stop_word.begin());
    while (!stop_word.empty() && stop_word.back() == ' ') stop_word.pop_back();
    REQUIRE_FALSE(stop_word.empty());
    const char* stops[] = {stop_word.c_str()};
    cfg.stop = stops;
    cfg.stop_count = 1;
    REQUIRE(sonder_sampling_config_validate(&cfg) == SONDER_OK);
    REQUIRE(f.create(&cfg) == SONDER_OK);
    pieces.clear();
    REQUIRE(sonder_session_generate(f.session, "stop probe", collect_text, &pieces, &stats) == SONDER_OK);
    std::string stopped;
    for (const auto& p : pieces) stopped += p;
    CHECK(stats.stop_reason == SONDER_STOP_STOP_SEQUENCE);
    CHECK(stopped.size() < full.size());
    CHECK(stopped.find(stop_word) == std::string::npos);
    CHECK(full.compare(0, stopped.size(), stopped) == 0);

    // Argument checks.
    cfg.stop = nullptr;
    CHECK(sonder_sampling_config_validate(&cfg) == SONDER_ERROR_INVALID_ARGUMENT);
    CHECK(std::string(sonder_last_error_message()).find("stop") != std::string::npos);
    const char* with_null[] = {"a", nullptr};
    cfg.stop = with_null;
    cfg.stop_count = 2;
    CHECK(sonder_sampling_config_validate(&cfg) == SONDER_ERROR_INVALID_ARGUMENT);
    const char* empty_stop[] = {""};
    cfg.stop = empty_stop;
    cfg.stop_count = 1;
    CHECK(sonder_sampling_config_validate(&cfg) == SONDER_ERROR_INVALID_ARGUMENT);
    cfg.stop = stops;
    cfg.stop_count = 17;  // above the 16-entry maximum
    CHECK(sonder_sampling_config_validate(&cfg) == SONDER_ERROR_INVALID_ARGUMENT);
}

TEST_CASE("logprobs set through the C struct come back on chunk events") {
    MockSessionFixture f;
    sonder_sampling_config cfg;
    sonder_sampling_config_init(&cfg);
    cfg.temperature = 0.0f;
    cfg.seed = 3;
    cfg.has_seed = 1;
    cfg.max_tokens = 6;
    cfg.logprobs = 1;
    cfg.top_logprobs = 3;
    REQUIRE(sonder_sampling_config_validate(&cfg) == SONDER_OK);
    REQUIRE(f.create(&cfg) == SONDER_OK);
    LogprobCollector col;
    REQUIRE(sonder_session_generate_ex(f.session, "logprob probe", nullptr, on_logprob_chunk, &col, nullptr) ==
            SONDER_OK);
    CHECK(col.text_events == 6);
    CHECK(col.logprob_events == col.text_events);
    CHECK(col.max_tops == 3u);
    CHECK(col.top_matches_text);
    CHECK(col.all_nonpositive);

    // Without the request flag no logprobs are reported.
    cfg.logprobs = 0;
    cfg.top_logprobs = 0;
    REQUIRE(f.create(&cfg) == SONDER_OK);
    LogprobCollector plain;
    REQUIRE(sonder_session_generate_ex(f.session, "logprob probe", nullptr, on_logprob_chunk, &plain, nullptr) ==
            SONDER_OK);
    CHECK(plain.text_events == 6);
    CHECK(plain.logprob_events == 0);

    // top_logprobs without logprobs is rejected.
    cfg.top_logprobs = 2;
    CHECK(sonder_sampling_config_validate(&cfg) == SONDER_ERROR_INVALID_ARGUMENT);
}

TEST_CASE("callers built against the pre-stop sampling layout ignore the appended fields") {
    // Layout that ended after logit_bias_count (before stop/logprobs were appended).
    constexpr std::size_t kPrev = offsetof(sonder_sampling_config, logit_bias_count) + sizeof(size_t);
    static_assert(kPrev < sizeof(sonder_sampling_config));
    sonder_sampling_config cfg;
    sonder_sampling_config_init(&cfg);
    cfg.temperature = 0.0f;
    cfg.has_seed = 1;
    cfg.seed = 7;
    cfg.max_tokens = 8;
    // Garbage in the appended tail must be ignored for a previous-size caller.
    const char* garbage[] = {nullptr};
    cfg.stop = garbage;
    cfg.stop_count = 5;
    cfg.logprobs = 1;
    cfg.top_logprobs = 99;
    cfg.struct_size = static_cast<uint32_t>(kPrev);
    CHECK(sonder_sampling_config_validate(&cfg) == SONDER_OK);
    MockSessionFixture f;
    REQUIRE(f.create(&cfg) == SONDER_OK);
    LogprobCollector col;
    REQUIRE(sonder_session_generate_ex(f.session, "prev layout", nullptr, on_logprob_chunk, &col, nullptr) ==
            SONDER_OK);
    CHECK(col.text_events == 8);
    CHECK(col.logprob_events == 0);

    // The sized initializer fills exactly the previous layout for such a caller.
    alignas(sonder_sampling_config) unsigned char buf[sizeof(sonder_sampling_config) + 16];
    std::memset(buf, 0xA5, sizeof(buf));
    sonder_sampling_config_init_sized(reinterpret_cast<sonder_sampling_config*>(buf), kPrev);
    for (std::size_t i = kPrev; i < sizeof(buf); ++i) {
        CAPTURE(i);
        REQUIRE(buf[i] == 0xA5);
    }
    sonder_sampling_config prev;
    std::memset(&prev, 0, sizeof(prev));
    std::memcpy(&prev, buf, kPrev);
    CHECK(prev.struct_size == kPrev);
    CHECK(prev.repeat_last_n == 64);
    CHECK(prev.typical_p == doctest::Approx(1.0f));
    CHECK(sonder_sampling_config_validate(reinterpret_cast<const sonder_sampling_config*>(buf)) == SONDER_OK);
}

TEST_CASE("llamacpp backend registration: unsupported without the module, validated with it") {
    sonder_engine* engine = nullptr;
    REQUIRE(sonder_engine_create(nullptr, &engine) == SONDER_OK);
    CHECK(sonder_engine_register_llamacpp_backend(nullptr, nullptr) == SONDER_ERROR_INVALID_ARGUMENT);

    sonder_llamacpp_options opts;
    std::memset(&opts, 0xAB, sizeof(opts));
    sonder_llamacpp_options_init(&opts);
    CHECK(opts.struct_size == sizeof(sonder_llamacpp_options));
    CHECK(opts.context_length == 4096u);
    CHECK(opts.gpu_layers == -1);
    CHECK(opts.model_dirs == nullptr);
    CHECK(opts.device_count == 0u);
    CHECK(opts.native_tools == 0);
    CHECK(opts.chat_template_engine == nullptr);
    CHECK(opts.tool_call_format == nullptr);
    CHECK(opts.tool_grammar == nullptr);

    constexpr std::size_t kLlamaCppV1Size = offsetof(sonder_llamacpp_options, split_mode) + sizeof(const char*);
    static_assert(offsetof(sonder_llamacpp_options, native_tools) == kLlamaCppV1Size);
    static_assert(sizeof(void*) != 8 ||
                  (kLlamaCppV1Size == 64 &&
                   offsetof(sonder_llamacpp_options, native_tools) == 64 &&
                   offsetof(sonder_llamacpp_options, chat_template_engine) == 72 &&
                   offsetof(sonder_llamacpp_options, tool_call_format) == 80 &&
                   offsetof(sonder_llamacpp_options, tool_grammar) == 88 &&
                   sizeof(sonder_llamacpp_options) == 96));

    // Legacy 64-byte callers and the original unsized symbol never write past kLlamaCppV1Size.
    alignas(sonder_llamacpp_options) unsigned char v1_buf[sizeof(sonder_llamacpp_options) + 16];
    std::memset(v1_buf, 0xA5, sizeof(v1_buf));
    (sonder_llamacpp_options_init)(reinterpret_cast<sonder_llamacpp_options*>(v1_buf));
    for (std::size_t i = kLlamaCppV1Size; i < sizeof(v1_buf); ++i) {
        CAPTURE(i);
        REQUIRE(v1_buf[i] == 0xA5);
    }
    sonder_llamacpp_options v1_copy{};
    std::memcpy(&v1_copy, v1_buf, kLlamaCppV1Size);
    CHECK(v1_copy.struct_size == kLlamaCppV1Size);
    CHECK(v1_copy.context_length == 4096u);
    CHECK(v1_copy.gpu_layers == -1);

    const char* devices[] = {"Vulkan0"};
    const char* dirs[] = {"."};
    opts.devices = devices;
    opts.device_count = 1;
    opts.model_dirs = dirs;
    opts.model_dir_count = 1;
#if defined(SONDER_HAS_LLAMACPP_BACKEND)
    sonder_llamacpp_options bad = opts;
    bad.split_mode = "bogus";
    CHECK(sonder_engine_register_llamacpp_backend(engine, &bad) == SONDER_ERROR_INVALID_ARGUMENT);
    bad = opts;
    bad.chat_template_engine = "bogus";
    CHECK(sonder_engine_register_llamacpp_backend(engine, &bad) == SONDER_ERROR_INVALID_ARGUMENT);
    bad = opts;
    bad.chat_template_engine = "";
    CHECK(sonder_engine_register_llamacpp_backend(engine, &bad) == SONDER_ERROR_INVALID_ARGUMENT);
    bad = opts;
    bad.tool_call_format = "bogus";
    CHECK(sonder_engine_register_llamacpp_backend(engine, &bad) == SONDER_ERROR_INVALID_ARGUMENT);
    bad = opts;
    bad.tool_grammar = "bogus";
    CHECK(sonder_engine_register_llamacpp_backend(engine, &bad) == SONDER_ERROR_INVALID_ARGUMENT);
    bad = opts;
    bad.struct_size = 4;
    CHECK(sonder_engine_register_llamacpp_backend(engine, &bad) == SONDER_ERROR_INVALID_ARGUMENT);
    bad = opts;
    bad.model_dir_count = 2;
    bad.model_dirs = nullptr;  // count > 0 with a null array
    CHECK(sonder_engine_register_llamacpp_backend(engine, &bad) == SONDER_ERROR_INVALID_ARGUMENT);

    // A caller built against the original 64-byte layout ignores garbage in the appended tool fields.
    {
        sonder_engine* legacy_engine = nullptr;
        REQUIRE(sonder_engine_create(nullptr, &legacy_engine) == SONDER_OK);
        sonder_llamacpp_options legacy_opts = opts;
        legacy_opts.struct_size = static_cast<uint32_t>(kLlamaCppV1Size);
        legacy_opts.native_tools = 1;
        legacy_opts.chat_template_engine = "bogus";
        legacy_opts.tool_call_format = "bogus";
        legacy_opts.tool_grammar = "bogus";
        CHECK(sonder_engine_register_llamacpp_backend(legacy_engine, &legacy_opts) == SONDER_OK);
        sonder_engine_destroy(legacy_engine);
    }

    opts.native_tools = 1;
    opts.chat_template_engine = "auto";
    opts.tool_call_format = "hermes";
    opts.tool_grammar = "forced";
    CHECK(sonder_engine_register_llamacpp_backend(engine, &opts) == SONDER_OK);
    // The name is taken now.
    CHECK(sonder_engine_register_llamacpp_backend(engine, nullptr) != SONDER_OK);
#else
    CHECK(sonder_engine_register_llamacpp_backend(engine, &opts) == SONDER_ERROR_UNSUPPORTED);
    CHECK(sonder_engine_register_llamacpp_backend(engine, nullptr) == SONDER_ERROR_UNSUPPORTED);
    CHECK(std::string(sonder_last_error_message()).find("llamacpp") != std::string::npos);
#endif
    sonder_engine_destroy(engine);
}

#if defined(SONDER_HAS_LLAMACPP_BACKEND)
namespace {

void append_le_u32(std::vector<uint8_t>& buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}
void append_le_i32(std::vector<uint8_t>& buf, int32_t v) {
    append_le_u32(buf, static_cast<uint32_t>(v));
}
void append_le_u64(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}
void append_le_f32(std::vector<uint8_t>& buf, float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    append_le_u32(buf, bits);
}
void append_gguf_str(std::vector<uint8_t>& buf, const std::string& s) {
    append_le_u64(buf, static_cast<uint64_t>(s.size()));
    buf.insert(buf.end(), s.begin(), s.end());
}

// Writes a tiny self-contained 1-layer llama GGUF v3 (~168 KiB, zeroed F32 weights)
// with an ASCII/ChatML GPT-2 vocabulary so forced Hermes tool grammars execute in <10 ms.
std::filesystem::path write_tiny_llamacpp_tool_gguf(const std::filesystem::path& dir) {
    std::vector<std::string> tokens;
    std::vector<int32_t> token_types;
    tokens.push_back("<|endoftext|>");
    token_types.push_back(3);
    for (int ch = 0x21; ch <= 0x7E; ++ch) {
        tokens.emplace_back(1, static_cast<char>(ch));
        token_types.push_back(1);
    }
    // GPT-2 byte-level BPE whitespace pieces (' ', '\n', '\t') + dummy merge + ChatML markers.
    tokens.emplace_back("\xC4\xA0");
    token_types.push_back(1);
    tokens.emplace_back("\xC4\x8A");
    token_types.push_back(1);
    tokens.emplace_back("\xC4\x89");
    token_types.push_back(1);
    tokens.emplace_back("ab");
    token_types.push_back(1);
    tokens.emplace_back("<|im_start|>");
    token_types.push_back(3);
    tokens.emplace_back("<|im_end|>");
    token_types.push_back(3);
    const uint64_t n_vocab = tokens.size();

    constexpr uint64_t kEmbd = 64;
    constexpr uint64_t kFf = 64;
    struct TensorSpec {
        const char* name;
        uint32_t n_dims;
        uint64_t ne0;
        uint64_t ne1;
    };
    const TensorSpec specs[] = {
        {"token_embd.weight", 2, kEmbd, n_vocab},
        {"output_norm.weight", 1, kEmbd, 1},
        {"output.weight", 2, kEmbd, n_vocab},
        {"blk.0.attn_norm.weight", 1, kEmbd, 1},
        {"blk.0.attn_q.weight", 2, kEmbd, kEmbd},
        {"blk.0.attn_k.weight", 2, kEmbd, kEmbd},
        {"blk.0.attn_v.weight", 2, kEmbd, kEmbd},
        {"blk.0.attn_output.weight", 2, kEmbd, kEmbd},
        {"blk.0.ffn_norm.weight", 1, kEmbd, 1},
        {"blk.0.ffn_gate.weight", 2, kEmbd, kFf},
        {"blk.0.ffn_down.weight", 2, kFf, kEmbd},
        {"blk.0.ffn_up.weight", 2, kEmbd, kFf},
    };
    constexpr uint64_t kNumTensors = sizeof(specs) / sizeof(specs[0]);

    std::vector<uint8_t> buf;
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    append_le_u32(buf, 3u);
    append_le_u64(buf, kNumTensors);
    append_le_u64(buf, 17u);  // kv count

    auto kv_str = [&](const char* k, const std::string& v) {
        append_gguf_str(buf, k);
        append_le_u32(buf, 8u);  // GGUF_TYPE_STRING
        append_gguf_str(buf, v);
    };
    auto kv_u32 = [&](const char* k, uint32_t v) {
        append_gguf_str(buf, k);
        append_le_u32(buf, 4u);  // GGUF_TYPE_UINT32
        append_le_u32(buf, v);
    };
    auto kv_f32 = [&](const char* k, float v) {
        append_gguf_str(buf, k);
        append_le_u32(buf, 6u);  // GGUF_TYPE_FLOAT32
        append_le_f32(buf, v);
    };

    kv_str("general.architecture", "llama");
    kv_str("general.name", "c-api-tiny-tools");
    kv_u32("llama.context_length", 1024u);
    kv_u32("llama.embedding_length", static_cast<uint32_t>(kEmbd));
    kv_u32("llama.block_count", 1u);
    kv_u32("llama.feed_forward_length", static_cast<uint32_t>(kFf));
    kv_u32("llama.attention.head_count", 1u);
    kv_u32("llama.attention.head_count_kv", 1u);
    kv_u32("llama.rope.dimension_count", static_cast<uint32_t>(kEmbd));
    kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
    kv_str("tokenizer.ggml.model", "gpt2");
    kv_u32("tokenizer.ggml.eos_token_id", 0u);
    kv_u32("tokenizer.ggml.eot_token_id", static_cast<uint32_t>(n_vocab - 1u));
    kv_str("tokenizer.chat_template",
           "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + "
           "'<|im_end|>' + '\\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}");

    append_gguf_str(buf, "tokenizer.ggml.tokens");
    append_le_u32(buf, 9u);  // GGUF_TYPE_ARRAY
    append_le_u32(buf, 8u);  // GGUF_TYPE_STRING
    append_le_u64(buf, n_vocab);
    for (const auto& t : tokens) append_gguf_str(buf, t);

    append_gguf_str(buf, "tokenizer.ggml.token_type");
    append_le_u32(buf, 9u);  // GGUF_TYPE_ARRAY
    append_le_u32(buf, 5u);  // GGUF_TYPE_INT32
    append_le_u64(buf, token_types.size());
    for (const int32_t ty : token_types) append_le_i32(buf, ty);

    append_gguf_str(buf, "tokenizer.ggml.merges");
    append_le_u32(buf, 9u);  // GGUF_TYPE_ARRAY
    append_le_u32(buf, 8u);  // GGUF_TYPE_STRING
    append_le_u64(buf, 1u);
    append_gguf_str(buf, "a b");

    uint64_t data_offset = 0;
    for (const auto& s : specs) {
        append_gguf_str(buf, s.name);
        append_le_u32(buf, s.n_dims);
        append_le_u64(buf, s.ne0);
        if (s.n_dims == 2) append_le_u64(buf, s.ne1);
        append_le_u32(buf, 0u);  // GGML_TYPE_F32
        append_le_u64(buf, data_offset);
        const uint64_t bytes = s.ne0 * s.ne1 * sizeof(float);
        data_offset += (bytes + 31u) & ~uint64_t{31u};
    }

    while ((buf.size() % 32u) != 0u) buf.push_back(0u);
    buf.resize(buf.size() + static_cast<std::size_t>(data_offset), 0u);

    std::filesystem::create_directories(dir);
    const std::filesystem::path out_path = dir / "tiny-llamacpp-tools.gguf";
    std::ofstream out(out_path, std::ios::binary);
    REQUIRE(out.good());
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    out.close();
    REQUIRE(out.good());
    return out_path;
}

struct LlamacppToolDeltaCollector {
    int tool_events = 0;
    std::string tool_id;
    std::string tool_name;
    std::string tool_args;
};

int on_llamacpp_tool_chunk(void* user, const sonder_chunk_event* ev) {
    auto* c = static_cast<LlamacppToolDeltaCollector*>(user);
    if (ev->kind == SONDER_CHUNK_TOOL_CALL_DELTA) {
        ++c->tool_events;
        if (ev->tool_call_id) c->tool_id = ev->tool_call_id;
        if (ev->tool_call_name) c->tool_name = ev->tool_call_name;
        if (ev->text && ev->text_length > 0) c->tool_args.append(ev->text, ev->text_length);
    }
    return 0;
}

}  // namespace

TEST_CASE("llamacpp session streams tool_call_delta chunk when native_tools is enabled through C ABI") {
    static std::atomic<uint64_t> seq{0};
    const auto ticks = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    const std::filesystem::path temp_dir =
        std::filesystem::temp_directory_path() /
        ("sonder-cabi-llamacpp-tools-" + std::to_string(ticks) + "-" + std::to_string(seq.fetch_add(1)));
    struct TempDirCleanup {
        std::filesystem::path path;
        ~TempDirCleanup() {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    } cleanup{temp_dir};

    const std::filesystem::path gguf_path = write_tiny_llamacpp_tool_gguf(temp_dir);
    const std::string gguf_str = gguf_path.string();

    const sonder_tool_definition tool{
        sizeof(sonder_tool_definition),
        0,
        "get_weather",
        "Look up weather",
        R"({"type":"object","properties":{"city":{"type":"string","const":"Austin"}},"required":["city"],"additionalProperties":false})",
    };
    sonder_request_metadata tool_meta{};
    tool_meta.struct_size = sizeof(sonder_request_metadata);
    tool_meta.tools = &tool;
    tool_meta.tool_count = 1;
    tool_meta.tool_choice_mode = SONDER_TOOL_CHOICE_FUNCTION;
    tool_meta.tool_choice_function = "get_weather";

    const sonder_chat_message msg{sizeof(sonder_chat_message), "user", "Weather in Austin?"};
    const sonder_chat_message* messages[] = {&msg};

    sonder_sampling_config sampling{};
    sonder_sampling_config_init(&sampling);
    sampling.temperature = 0.0f;
    sampling.max_tokens = 96;

    // 1. Default native_tools == 0 keeps tool_calling unadvertised on llamacpp (opt-in preserved).
    {
        sonder_engine_options eo{};
        sonder_engine_options_init(&eo);
        eo.telemetry_level = SONDER_TELEMETRY_OFF;
        sonder_engine* raw_engine = nullptr;
        REQUIRE(sonder_engine_create(&eo, &raw_engine) == SONDER_OK);
        const std::unique_ptr<sonder_engine, decltype(&sonder_engine_destroy)> engine(raw_engine,
                                                                                      &sonder_engine_destroy);
        sonder_llamacpp_options opts{};
        sonder_llamacpp_options_init(&opts);
        opts.context_length = 1024;
        opts.batch_size = 256;
        opts.gpu_layers = 0;
        // Same template/format/grammar settings as case 2: only native_tools differs, so a zero delta
        // count here is attributable to the opt-in being off, not to a short generation.
        opts.native_tools = 0;
        opts.chat_template_engine = "auto";
        opts.tool_call_format = "hermes";
        opts.tool_grammar = "forced";
        REQUIRE(sonder_engine_register_llamacpp_backend(engine.get(), &opts) == SONDER_OK);

        sonder_model* raw_model = nullptr;
        REQUIRE(sonder_model_load(engine.get(), "llamacpp", gguf_str.c_str(), &raw_model) == SONDER_OK);
        const std::unique_ptr<sonder_model, decltype(&sonder_model_release)> model(raw_model, &sonder_model_release);

        sonder_session* raw_session = nullptr;
        REQUIRE(sonder_session_create(engine.get(), model.get(), &sampling, &raw_session) == SONDER_OK);
        const std::unique_ptr<sonder_session, decltype(&sonder_session_destroy)> session(raw_session,
                                                                                         &sonder_session_destroy);

        LlamacppToolDeltaCollector col;
        sonder_generation_stats stats{};
        stats.struct_size = sizeof(stats);
        REQUIRE(sonder_session_chat_ex(session.get(), messages, 1, &tool_meta, on_llamacpp_tool_chunk, &col, &stats) ==
                SONDER_OK);
        CHECK(col.tool_events == 0);
        CHECK(stats.stop_reason != SONDER_STOP_TOOL_CALLS);
    }

    // 2. Opt-in native_tools == 1 advertises tool_calling and streams SONDER_CHUNK_TOOL_CALL_DELTA.
    {
        sonder_engine_options eo{};
        sonder_engine_options_init(&eo);
        eo.telemetry_level = SONDER_TELEMETRY_OFF;
        sonder_engine* raw_engine = nullptr;
        REQUIRE(sonder_engine_create(&eo, &raw_engine) == SONDER_OK);
        const std::unique_ptr<sonder_engine, decltype(&sonder_engine_destroy)> engine(raw_engine,
                                                                                      &sonder_engine_destroy);
        sonder_llamacpp_options opts{};
        sonder_llamacpp_options_init(&opts);
        opts.context_length = 1024;
        opts.batch_size = 256;
        opts.gpu_layers = 0;
        opts.native_tools = 1;
        opts.chat_template_engine = "auto";
        opts.tool_call_format = "hermes";
        opts.tool_grammar = "forced";
        REQUIRE(sonder_engine_register_llamacpp_backend(engine.get(), &opts) == SONDER_OK);

        sonder_model* raw_model = nullptr;
        REQUIRE(sonder_model_load(engine.get(), "llamacpp", gguf_str.c_str(), &raw_model) == SONDER_OK);
        const std::unique_ptr<sonder_model, decltype(&sonder_model_release)> model(raw_model, &sonder_model_release);

        sonder_session* raw_session = nullptr;
        REQUIRE(sonder_session_create(engine.get(), model.get(), &sampling, &raw_session) == SONDER_OK);
        const std::unique_ptr<sonder_session, decltype(&sonder_session_destroy)> session(raw_session,
                                                                                         &sonder_session_destroy);

        LlamacppToolDeltaCollector col;
        sonder_generation_stats stats{};
        stats.struct_size = sizeof(stats);
        REQUIRE(sonder_session_chat_ex(session.get(), messages, 1, &tool_meta, on_llamacpp_tool_chunk, &col, &stats) ==
                SONDER_OK);
        CHECK(stats.outcome == SONDER_OUTCOME_COMPLETED);
        CHECK(stats.stop_reason == SONDER_STOP_TOOL_CALLS);
        CHECK(col.tool_events >= 1);
        CHECK(col.tool_name == "get_weather");
        CHECK_FALSE(col.tool_id.empty());
        CHECK(col.tool_args == R"({"city":"Austin"})");
    }
}
#endif

TEST_CASE("model load options carry a device selection and are validated") {
    sonder_engine* engine = nullptr;
    REQUIRE(sonder_engine_create(nullptr, &engine) == SONDER_OK);
    REQUIRE(sonder_engine_register_mock_backend(engine) == SONDER_OK);

    sonder_model_load_options lo;
    std::memset(&lo, 0xAB, sizeof(lo));
    sonder_model_load_options_init(&lo);
    CHECK(lo.struct_size == sizeof(sonder_model_load_options));
    CHECK(lo.device_id == nullptr);
    CHECK(lo.devices == nullptr);
    CHECK(lo.device_count == 0u);

    sonder_model* model = nullptr;
    CHECK(sonder_model_load_ex(engine, "mock", "mock:tiny", &lo, &model) == SONDER_OK);
    CHECK(model != nullptr);
    sonder_model_release(model);
    model = nullptr;
    CHECK(sonder_model_load_ex(engine, "mock", "mock:tiny", nullptr, &model) == SONDER_OK);
    sonder_model_release(model);

    const char* devices[] = {"CUDA0", "Vulkan0"};
    lo.device_id = "cpu:0";
    lo.devices = devices;
    lo.device_count = 2;
    model = nullptr;
    CHECK(sonder_model_load_ex(engine, "mock", "mock:tiny", &lo, &model) == SONDER_OK);
    sonder_model_release(model);

    model = nullptr;
    CHECK(sonder_model_load_ex(engine, "nope", "mock:tiny", &lo, &model) == SONDER_ERROR_NOT_FOUND);
    CHECK(model == nullptr);

    sonder_model_load_options bad = lo;
    bad.struct_size = 4;
    CHECK(sonder_model_load_ex(engine, "mock", "mock:tiny", &bad, &model) == SONDER_ERROR_INVALID_ARGUMENT);
    bad = lo;
    bad.reserved = 1;
    CHECK(sonder_model_load_ex(engine, "mock", "mock:tiny", &bad, &model) == SONDER_ERROR_INVALID_ARGUMENT);
    bad = lo;
    bad.devices = nullptr;  // count 2 with a null array
    CHECK(sonder_model_load_ex(engine, "mock", "mock:tiny", &bad, &model) == SONDER_ERROR_INVALID_ARGUMENT);
    const char* with_empty[] = {""};
    bad = lo;
    bad.devices = with_empty;
    bad.device_count = 1;
    CHECK(sonder_model_load_ex(engine, "mock", "mock:tiny", &bad, &model) == SONDER_ERROR_INVALID_ARGUMENT);
    CHECK(sonder_model_load_ex(engine, "mock", "mock:tiny", nullptr, nullptr) == SONDER_ERROR_INVALID_ARGUMENT);
    sonder_engine_destroy(engine);
}

}
