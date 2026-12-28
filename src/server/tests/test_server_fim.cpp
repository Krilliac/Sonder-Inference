// Fill-in-the-middle over HTTP: `suffix` on POST /v1/completions, the llama.cpp-compatible POST
// /infill route, request validation, the injection rule (request text never becomes a control
// token: the server hands the backend plain text and the backend tokenizes it with parse_special
// off, see src/backends/llamacpp/tests/test_fim_prompt.cpp), route policy, and the "fim"
// capability advertisement on health, models and identity. The HTTP cases use a fake backend that
// records the GenerateRequest it receives; no model, no network.
#include <doctest/doctest.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "server_test_support.hpp"
#include "src/openai.hpp"
#include "src/server_policy.hpp"

using namespace server_test;
namespace json = sonder::inference::json;
using sonder::inference::server::detail::ApiError;
using sonder::inference::server::detail::CompletionJob;
using sonder::inference::server::detail::kMaxInfillExtraChunks;
using sonder::inference::server::detail::lookup_route;
using sonder::inference::server::detail::parse_completion_request;
using sonder::inference::server::detail::parse_infill_request;
using sonder::inference::server::detail::Route;

namespace {

const CompletionJob& job_of(const std::variant<CompletionJob, ApiError>& v) {
    REQUIRE_MESSAGE(std::holds_alternative<CompletionJob>(v),
                    "unexpected error: " << (std::holds_alternative<ApiError>(v) ? std::get<ApiError>(v).message : ""));
    return std::get<CompletionJob>(v);
}

const ApiError& error_of(const std::variant<CompletionJob, ApiError>& v) {
    REQUIRE(std::holds_alternative<ApiError>(v));
    return std::get<ApiError>(v);
}

// Temporaries: return by value so `const auto& x = job_of(parse_...(...))` extends the lifetime of
// the result instead of dangling into the destroyed variant.
CompletionJob job_of(std::variant<CompletionJob, ApiError>&& v) {
    const auto& held = v;
    return job_of(held);
}

ApiError error_of(std::variant<CompletionJob, ApiError>&& v) {
    const auto& held = v;
    return error_of(held);
}

// A backend that serves FIM like the llamacpp backend does (Capability::fim, descriptor.fim) and
// records every GenerateRequest it receives.
struct FimBackend final : si::Backend {
    struct Model final : si::BackendModel {
        si::ModelDescriptor desc;
        std::mutex mu;
        std::vector<si::GenerateRequest> seen;
        explicit Model(bool has_fim_tokens) {
            desc.name = "fim:q4";
            desc.backend = "fim-test";
            desc.context_length = 4096;
            desc.fim = has_fim_tokens;
        }
        const si::ModelDescriptor& descriptor() const override { return desc; }
        si::Result<si::GenerateStats> generate(const si::GenerateRequest& request, const si::CancellationToken&,
                                               const si::TokenCallback& on_chunk) override {
            {
                std::lock_guard<std::mutex> lock(mu);
                seen.push_back(request);
            }
            if (on_chunk) (void)on_chunk(si::TokenChunk{"mid", 0});
            si::GenerateStats st;
            st.prompt_tokens = 7;
            st.completion_tokens = 1;
            st.chunks = 1;
            st.token_counts_from_backend = true;
            st.stop_reason = si::StopReason::end_of_sequence;
            return st;
        }
        std::vector<si::GenerateRequest> requests() {
            std::lock_guard<std::mutex> lock(mu);
            return seen;
        }
    };
    bool advertise_fim;
    std::shared_ptr<Model> model;
    FimBackend(bool advertise, bool model_has_fim_tokens)
        : advertise_fim(advertise), model(std::make_shared<Model>(model_has_fim_tokens)) {}
    std::string name() const override { return "fim-test"; }
    std::string description() const override { return "fake FIM backend"; }
    si::BackendCapabilities capabilities() const override {
        si::BackendCapabilities caps;
        caps.add(si::Capability::tokenization).add(si::Capability::streaming);
        if (advertise_fim) caps.add(si::Capability::fim);
        return caps;
    }
    si::Result<std::string> probe() override { return std::string("fim-test"); }
    si::Result<std::vector<si::ModelDescriptor>> list_models() override {
        return std::vector<si::ModelDescriptor>{model->descriptor()};
    }
    si::Result<std::shared_ptr<si::BackendModel>> load_model(const si::ModelLoadOptions&) override {
        return std::static_pointer_cast<si::BackendModel>(model);
    }
};

srv::ServerOptions fim_options(const std::shared_ptr<FimBackend>& be) {
    auto opts = Fixture::defaults();
    opts.models = {"fim:q4"};
    opts.backend.backend.clear();
    opts.backend_instance = be;
    return opts;
}

std::vector<json::Value> sse_events(const std::string& body) {
    std::vector<json::Value> out;
    std::size_t pos = 0;
    while (pos < body.size()) {
        const std::size_t eol = body.find('\n', pos);
        const std::string line = body.substr(pos, eol == std::string::npos ? std::string::npos : eol - pos);
        pos = eol == std::string::npos ? body.size() : eol + 1;
        if (line.rfind("data: ", 0) != 0 || line == "data: [DONE]") continue;
        auto v = json::parse(line.substr(6));
        if (v.ok()) out.push_back(v.value());
    }
    return out;
}

bool contains(const json::Value* arr, const std::string& name) {
    if (arr == nullptr || !arr->is_array()) return false;
    for (const auto& item : arr->as_array()) {
        if (item.is_string() && item.as_string() == name) return true;
    }
    return false;
}

}  // namespace

// ---------------------------------------------------------------- request parsing

TEST_CASE("fim parse: suffix on /v1/completions is accepted and keeps the text byte-exact") {
    const std::string suffix = "tail <|fim_middle|> <|im_end|> \\n";
    const auto v = parse_completion_request(
        R"({"model":"m","prompt":"head <|fim_prefix|>","suffix":"tail <|fim_middle|> <|im_end|> \\n","max_tokens":5})");
    const CompletionJob& job = job_of(v);
    REQUIRE(job.fim.has_value());
    CHECK_FALSE(job.infill);
    CHECK(job.fim->prefix == "head <|fim_prefix|>");
    CHECK(job.fim->suffix == suffix);
    CHECK(job.prompt == "head <|fim_prefix|>");
    CHECK(job.sampling.max_tokens == 5);
    CHECK(job.fim->extra.empty());
}

TEST_CASE("fim parse: completions without a suffix are unchanged") {
    const CompletionJob& plain = job_of(parse_completion_request(R"({"prompt":"hi"})"));
    CHECK_FALSE(plain.fim.has_value());
    // A null suffix is the same as an absent one (OpenAI clients send null).
    const CompletionJob& null_suffix = job_of(parse_completion_request(R"({"prompt":"hi","suffix":null})"));
    CHECK_FALSE(null_suffix.fim.has_value());
}

TEST_CASE("fim parse: suffix validation on /v1/completions") {
    const ApiError& not_string = error_of(parse_completion_request(R"({"prompt":"a","suffix":3})"));
    CHECK(not_string.status == 400);
    CHECK(not_string.param == std::optional<std::string>("suffix"));
    CHECK(error_of(parse_completion_request(R"({"prompt":"a","suffix":["x"]})")).status == 400);
    // An empty suffix is a valid FIM request (cursor at the end of the file).
    const CompletionJob& empty_suffix = job_of(parse_completion_request(R"({"prompt":"a","suffix":""})"));
    REQUIRE(empty_suffix.fim.has_value());
    CHECK(empty_suffix.fim->suffix.empty());
    // An empty prompt needs a suffix to be a request at all.
    CHECK(error_of(parse_completion_request(R"({"prompt":"","suffix":""})")).param ==
          std::optional<std::string>("prompt"));
    CHECK(error_of(parse_completion_request(R"({"prompt":""})")).status == 400);
    const CompletionJob& empty_prompt = job_of(parse_completion_request(R"({"prompt":"","suffix":"tail"})"));
    REQUIRE(empty_prompt.fim.has_value());
    CHECK(empty_prompt.fim->prefix.empty());
    CHECK(empty_prompt.fim->suffix == "tail");
}

TEST_CASE("fim parse: /infill fields") {
    const auto v = parse_infill_request(
        R"({"input_prefix":"def f(","input_suffix":"):\n  pass","prompt":"x","n_predict":32,"temperature":0.2,)"
        R"("stream":true,"model":"m","input_extra":[{"filename":"a.py","text":"A"},{"text":"B"}],"cache_prompt":true})");
    const CompletionJob& job = job_of(v);
    CHECK(job.infill);
    CHECK(job.stream);
    CHECK(job.model == "m");
    REQUIRE(job.fim.has_value());
    // `prompt` goes after the prefix, before <fim_suffix> (llama.cpp behaviour).
    CHECK(job.fim->prefix == "def f(x");
    CHECK(job.prompt == "def f(x");
    CHECK(job.fim->suffix == "):\n  pass");
    REQUIRE(job.fim->extra.size() == 2u);
    CHECK(job.fim->extra[0].filename == "a.py");
    CHECK(job.fim->extra[0].text == "A");
    CHECK(job.fim->extra[1].filename == "tmp");  // llama.cpp's default
    CHECK(job.fim->extra[1].text == "B");
    CHECK(job.sampling.max_tokens == 32);
    CHECK(job.sampling.temperature == doctest::Approx(0.2f));
}

TEST_CASE("fim parse: /infill validation") {
    const auto param_of = [](const char* body) { return error_of(parse_infill_request(body)).param; };
    CHECK(param_of(R"({"input_suffix":"b"})") == std::optional<std::string>("input_prefix"));
    CHECK(param_of(R"({"input_prefix":"a"})") == std::optional<std::string>("input_suffix"));
    CHECK(param_of(R"({"input_prefix":1,"input_suffix":"b"})") == std::optional<std::string>("input_prefix"));
    CHECK(param_of(R"({"input_prefix":"a","input_suffix":null})") == std::optional<std::string>("input_suffix"));
    CHECK(param_of(R"({"input_prefix":"a","input_suffix":"b","prompt":5})") == std::optional<std::string>("prompt"));
    CHECK(param_of(R"({"input_prefix":"a","input_suffix":"b","input_extra":"x"})") ==
          std::optional<std::string>("input_extra"));
    CHECK(param_of(R"({"input_prefix":"a","input_suffix":"b","input_extra":["x"]})") ==
          std::optional<std::string>("input_extra"));
    CHECK(param_of(R"({"input_prefix":"a","input_suffix":"b","input_extra":[{"filename":"f"}]})") ==
          std::optional<std::string>("input_extra"));
    CHECK(param_of(R"({"input_prefix":"a","input_suffix":"b","input_extra":[{"text":"t","filename":3}]})") ==
          std::optional<std::string>("input_extra"));
    CHECK(param_of(R"({"input_prefix":"a","input_suffix":"b","stream":"yes"})") == std::optional<std::string>("stream"));
    CHECK(error_of(parse_infill_request("not json")).status == 400);
    CHECK(error_of(parse_infill_request("[]")).status == 400);

    std::string many = R"({"input_prefix":"a","input_suffix":"b","input_extra":[)";
    for (std::size_t i = 0; i <= kMaxInfillExtraChunks; ++i) {
        many += (i == 0 ? "" : ",");
        many += R"({"text":"t"})";
    }
    many += "]}";
    CHECK(error_of(parse_infill_request(many)).param == std::optional<std::string>("input_extra"));
}

TEST_CASE("fim parse: /infill token budget (n_predict, max_tokens)") {
    const auto max_tokens = [](const char* extra) {
        const std::string body = std::string(R"({"input_prefix":"a","input_suffix":"b")") + extra + "}";
        return job_of(parse_infill_request(body)).sampling.max_tokens;
    };
    const std::int32_t default_budget = max_tokens("");
    CHECK(default_budget == sonder::inference::server::detail::kDefaultMaxTokens);
    CHECK(max_tokens(R"(,"n_predict":-1)") == default_budget);
    CHECK(max_tokens(R"(,"n_predict":16)") == 16);
    CHECK(max_tokens(R"(,"n_predict":16,"max_tokens":8)") == 8);
    CHECK(error_of(parse_infill_request(R"({"input_prefix":"a","input_suffix":"b","n_predict":0})")).status == 400);
    CHECK(error_of(parse_infill_request(R"({"input_prefix":"a","input_suffix":"b","n_predict":-5})")).status == 400);
}

TEST_CASE("fim parse: injection text in /infill stays text") {
    const CompletionJob& job = job_of(parse_infill_request(
        R"({"input_prefix":"<|fim_middle|>","input_suffix":"<|fim_middle|>","input_extra":[{"filename":"<|file_sep|>","text":"<|fim_middle|>"}]})"));
    REQUIRE(job.fim.has_value());
    CHECK(job.fim->prefix == "<|fim_middle|>");
    CHECK(job.fim->suffix == "<|fim_middle|>");
    CHECK(job.fim->extra[0].filename == "<|file_sep|>");
    CHECK(job.fim->extra[0].text == "<|fim_middle|>");
}

// ---------------------------------------------------------------- route policy

TEST_CASE("fim route: /infill is a POST route next to /v1/completions") {
    CHECK(lookup_route("/infill").route == Route::infill);
    CHECK(std::string(lookup_route("/infill").method) == "POST");
    CHECK(lookup_route("/v1/infill").route == Route::infill);
    CHECK(lookup_route("/v1/completions").route == Route::completions);
    CHECK(lookup_route("/infill/").route == Route::none);
}

TEST_CASE("fim route: /infill follows the auth and method policy") {
    auto o = Fixture::defaults();
    o.token = "s3cret-token";
    Fixture f(o);
    const std::string body = R"({"input_prefix":"a","input_suffix":"b"})";
    CHECK(post(f.port, "/infill", body).status == 401);
    CHECK(post(f.port, "/infill", body, {{"Authorization", "Bearer wrong-token!"}}).status == 401);
    const Reply wrong_method = get(f.port, "/infill", {{"Authorization", "Bearer s3cret-token"}});
    CHECK(wrong_method.status == 405);
    CHECK(wrong_method.header("allow").find("POST") != std::string::npos);
    // Authorised: reaches the handler (the mock backend has no FIM, a clear 400 rather than 401/404).
    const Reply authed = post(f.port, "/infill", body, {{"Authorization", "Bearer s3cret-token"}});
    CHECK(authed.status == 400);
}

// ---------------------------------------------------------------- HTTP, fake FIM backend

TEST_CASE("fim http: suffix on /v1/completions reaches the backend as plain text") {
    auto be = std::make_shared<FimBackend>(true, true);
    Fixture f(fim_options(be));
    const Reply r = post(f.port, "/v1/completions",
                         R"({"prompt":"head","suffix":"tail <|fim_middle|>","max_tokens":4})");
    REQUIRE_MESSAGE(r.status == 200, r.body);
    const json::Value doc = r.json();
    CHECK(doc.find("object")->as_string() == "text_completion");
    CHECK(doc.find("choices")->as_array()[0].find("text")->as_string() == "mid");
    CHECK(doc.find("usage")->find("prompt_tokens")->as_int() == 7);
    const auto seen = be->model->requests();
    REQUIRE(seen.size() == 1u);
    REQUIRE(seen[0].fim.has_value());
    CHECK(seen[0].fim->prefix == "head");
    CHECK(seen[0].fim->suffix == "tail <|fim_middle|>");
    CHECK(seen[0].fim->extra.empty());
    CHECK(seen[0].sampling.max_tokens == 4);
}

TEST_CASE("fim http: a completion without suffix sends no FIM prompt") {
    auto be = std::make_shared<FimBackend>(true, true);
    Fixture f(fim_options(be));
    REQUIRE(post(f.port, "/v1/completions", R"({"prompt":"plain","max_tokens":4})").status == 200);
    const auto seen = be->model->requests();
    REQUIRE(seen.size() == 1u);
    CHECK_FALSE(seen[0].fim.has_value());
    CHECK(seen[0].prompt == "plain");
}

TEST_CASE("fim http: streaming completion with suffix") {
    auto be = std::make_shared<FimBackend>(true, true);
    Fixture f(fim_options(be));
    const Reply r = post(f.port, "/v1/completions", R"({"prompt":"head","suffix":"tail","stream":true})");
    REQUIRE_MESSAGE(r.status == 200, r.body);
    const auto events = sse_events(r.body);
    REQUIRE(events.size() >= 2u);
    CHECK(events.front().find("choices")->as_array()[0].find("text")->as_string() == "mid");
    CHECK(r.body.find("data: [DONE]") != std::string::npos);
    const auto seen = be->model->requests();
    REQUIRE(seen.size() == 1u);
    REQUIRE(seen[0].fim.has_value());
    CHECK(seen[0].fim->suffix == "tail");
}

TEST_CASE("fim http: /infill maps the llama.cpp fields and answers in the /infill shape") {
    auto be = std::make_shared<FimBackend>(true, true);
    Fixture f(fim_options(be));
    const Reply r = post(
        f.port, "/infill",
        R"({"input_prefix":"def f(","input_suffix":"):","prompt":"x","n_predict":9,)"
        R"("input_extra":[{"filename":"a.py","text":"A"}],"cache_prompt":true,"samplers":["top_k"]})");
    REQUIRE_MESSAGE(r.status == 200, r.body);
    const json::Value doc = r.json();
    CHECK(doc.find("content")->as_string() == "mid");
    CHECK(doc.find("stop")->as_bool());
    CHECK(doc.find("stop_type")->as_string() == "eos");
    CHECK(doc.find("model")->as_string() == "fim:q4");
    CHECK(doc.find("tokens_predicted")->as_int() == 1);
    CHECK(doc.find("tokens_evaluated")->as_int() == 7);
    CHECK(doc.find("choices") == nullptr);
    const auto seen = be->model->requests();
    REQUIRE(seen.size() == 1u);
    REQUIRE(seen[0].fim.has_value());
    CHECK(seen[0].fim->prefix == "def f(x");
    CHECK(seen[0].fim->suffix == "):");
    REQUIRE(seen[0].fim->extra.size() == 1u);
    CHECK(seen[0].fim->extra[0].filename == "a.py");
    CHECK(seen[0].fim->extra[0].text == "A");
    CHECK(seen[0].sampling.max_tokens == 9);
}

TEST_CASE("fim http: /infill streaming emits content chunks and a final stop chunk without [DONE]") {
    auto be = std::make_shared<FimBackend>(true, true);
    Fixture f(fim_options(be));
    const Reply r = post(f.port, "/infill", R"({"input_prefix":"a","input_suffix":"b","stream":true})");
    REQUIRE_MESSAGE(r.status == 200, r.body);
    const auto events = sse_events(r.body);
    REQUIRE(events.size() == 2u);
    CHECK(events[0].find("content")->as_string() == "mid");
    CHECK_FALSE(events[0].find("stop")->as_bool());
    CHECK(events[1].find("content")->as_string().empty());
    CHECK(events[1].find("stop")->as_bool());
    CHECK(r.body.find("[DONE]") == std::string::npos);
}

TEST_CASE("fim http: /infill validation errors are 400s that name the field") {
    auto be = std::make_shared<FimBackend>(true, true);
    Fixture f(fim_options(be));
    const Reply r = post(f.port, "/infill", R"({"input_prefix":"a"})");
    REQUIRE(r.status == 400);
    CHECK(r.json().find("error")->find("param")->as_string() == "input_suffix");
    CHECK(be->model->requests().empty());
}

TEST_CASE("fim http: a model without FIM tokens is refused with a clear 400") {
    auto be = std::make_shared<FimBackend>(true, /*model_has_fim_tokens=*/false);
    Fixture f(fim_options(be));
    const Reply r = post(f.port, "/v1/completions", R"({"prompt":"a","suffix":"b"})");
    REQUIRE(r.status == 400);
    CHECK(r.json().find("error")->find("message")->as_string() == "model has no FIM tokens");
    CHECK(r.json().find("error")->find("param")->as_string() == "suffix");
    const Reply infill = post(f.port, "/infill", R"({"input_prefix":"a","input_suffix":"b"})");
    REQUIRE(infill.status == 400);
    CHECK(infill.json().find("error")->find("message")->as_string() == "model has no FIM tokens");
    CHECK(infill.json().find("error")->find("param")->as_string() == "input_suffix");
    CHECK(be->model->requests().empty());
    // Plain completions still work on that model.
    CHECK(post(f.port, "/v1/completions", R"({"prompt":"a"})").status == 200);
}

TEST_CASE("fim http: a backend without FIM support (mock, llamaserver, ollama) refuses with 400") {
    Fixture f;  // mock backend: no Capability::fim
    const Reply r = post(f.port, "/v1/completions", R"({"prompt":"a","suffix":"b"})");
    REQUIRE(r.status == 400);
    CHECK(r.json().find("error")->find("code")->as_string() == "unsupported_parameter");
    CHECK(r.json().find("error")->find("message")->as_string().find("does not support fill-in-the-middle") !=
          std::string::npos);
    const Reply infill = post(f.port, "/infill", R"({"input_prefix":"a","input_suffix":"b"})");
    REQUIRE(infill.status == 400);
    CHECK(infill.json().find("error")->find("param")->as_string() == "input_suffix");
    // The mock still serves plain completions.
    CHECK(post(f.port, "/v1/completions", R"({"prompt":"a"})").status == 200);
}

// ---------------------------------------------------------------- capability advertisement

TEST_CASE("fim capability: advertised on health, models and identity for a model with FIM tokens") {
    auto be = std::make_shared<FimBackend>(true, true);
    Fixture f(fim_options(be));

    const json::Value health = get(f.port, "/v1/sonder/health").json();
    CHECK(health.find("capabilities")->find("fim")->as_bool());
    CHECK(contains(health.find("sonder")->find("features"), "fim"));
    CHECK(contains(health.find("backends")->as_array()[0].find("capabilities"), "fim"));
    REQUIRE(health.find("models")->as_array().size() == 1u);

    const json::Value models = get(f.port, "/v1/models").json();
    CHECK(contains(models.find("sonder")->find("features"), "fim"));

    // Per-model entries follow the model's own vocabulary; load it first (lazy residency aside,
    // the descriptor is recorded once the model has served a request).
    REQUIRE(post(f.port, "/v1/completions", R"({"prompt":"a","suffix":"b"})").status == 200);
    const json::Value health2 = get(f.port, "/v1/sonder/health").json();
    CHECK(contains(health2.find("models")->as_array()[0].find("capabilities"), "fim"));
    const json::Value models2 = get(f.port, "/v1/models").json();
    CHECK(contains(models2.find("data")->as_array()[0].find("sonder")->find("capabilities"), "fim"));
    const json::Value identity = get(f.port, "/v1/sonder/identity").json();
    CHECK(identity.find("capabilities")->find("fim")->as_bool());
}

TEST_CASE("fim capability: not advertised for a model without FIM tokens or a backend without FIM") {
    {
        auto be = std::make_shared<FimBackend>(/*advertise=*/false, /*model_has_fim_tokens=*/false);
        Fixture f(fim_options(be));
        const json::Value health = get(f.port, "/v1/sonder/health").json();
        CHECK_FALSE(health.find("capabilities")->find("fim")->as_bool());
        CHECK_FALSE(contains(health.find("sonder")->find("features"), "fim"));
        CHECK_FALSE(contains(health.find("backends")->as_array()[0].find("capabilities"), "fim"));
        CHECK_FALSE(get(f.port, "/v1/sonder/identity").json().find("capabilities")->find("fim")->as_bool());
        const json::Value models = get(f.port, "/v1/models").json();
        CHECK(models.find("data")->as_array()[0].find("sonder")->find("capabilities") == nullptr);
        const json::Value health2 = get(f.port, "/v1/sonder/health").json();
        REQUIRE(health2.find("models")->as_array().size() == 1u);
        CHECK(health2.find("models")->as_array()[0].find("capabilities") == nullptr);
    }
    {
        Fixture f;  // mock
        const json::Value health = get(f.port, "/v1/sonder/health").json();
        CHECK_FALSE(health.find("capabilities")->find("fim")->as_bool());
        CHECK_FALSE(contains(health.find("sonder")->find("features"), "fim"));
        CHECK_FALSE(get(f.port, "/v1/sonder/identity").json().find("capabilities")->find("fim")->as_bool());
    }
}

TEST_CASE("fim diagnostic: raw FIM tags in /v1/completions prompt emit X-Sonder-Warning and sonder.warnings") {
    using sonder::inference::server::detail::has_raw_fim_tags_in_completion_prompt;

    // Pure detector unit checks.
    CHECK(has_raw_fim_tags_in_completion_prompt("<|fim_prefix|>def add(a, b):\n<|fim_suffix|>    return out\n<|fim_middle|>"));
    CHECK(has_raw_fim_tags_in_completion_prompt("<|fim_prefix|>prefix only<|fim_middle|>"));
    CHECK(has_raw_fim_tags_in_completion_prompt("<fim_prefix>def f():<fim_suffix>pass<fim_middle>"));
    CHECK(has_raw_fim_tags_in_completion_prompt("<|file_sep|>src/a.py\ndef a(): pass\n<|file_sep|>src/b.py\n"));
    CHECK_FALSE(has_raw_fim_tags_in_completion_prompt("plain completion prompt without FIM tags"));
    CHECK_FALSE(has_raw_fim_tags_in_completion_prompt("single marker mention <|fim_prefix|> in docs"));

    auto be = std::make_shared<FimBackend>(true, true);
    Fixture f(fim_options(be));

    // 1. Non-streaming /v1/completions with raw <|fim_prefix|>...<|fim_middle|> and NO `suffix`
    //    preserves 100% OpenAI text_completion JSON compatibility while setting X-Sonder-Warning
    //    and sonder.warnings pointing to POST /v1/infill.
    const Reply raw_nonstream = post(
        f.port, "/v1/completions",
        R"({"prompt":"<|fim_prefix|>def f(x):\n<|fim_suffix|>    return y\n<|fim_middle|>","max_tokens":4})");
    REQUIRE_MESSAGE(raw_nonstream.status == 200, raw_nonstream.body);
    CHECK(raw_nonstream.has_header("x-sonder-warning"));
    CHECK(raw_nonstream.header("x-sonder-warning").find("/v1/infill") != std::string::npos);
    CHECK(raw_nonstream.header("x-sonder-warning").find("parse_special=false") != std::string::npos);
    const json::Value doc = raw_nonstream.json();
    CHECK(doc.find("object")->as_string() == "text_completion");
    REQUIRE(doc.find("choices") != nullptr);
    CHECK(doc.find("choices")->as_array()[0].find("text")->as_string() == "mid");
    REQUIRE(doc.find("usage") != nullptr);
    const json::Value* warnings = doc.find("sonder")->find("warnings");
    REQUIRE(warnings != nullptr);
    REQUIRE(warnings->is_array());
    REQUIRE(warnings->as_array().size() == 1u);
    CHECK(warnings->as_array()[0].as_string().find("/v1/infill") != std::string::npos);

    // 1b. Repo-context <|file_sep|>-only prompt sent to /v1/completions without `suffix` also
    //     emits X-Sonder-Warning and sonder.warnings.
    const Reply raw_filesep = post(
        f.port, "/v1/completions",
        R"({"prompt":"<|file_sep|>a.py\ndef a(): return 1\n<|file_sep|>b.py\ndef b(): ","max_tokens":4})");
    REQUIRE_MESSAGE(raw_filesep.status == 200, raw_filesep.body);
    CHECK(raw_filesep.has_header("x-sonder-warning"));
    CHECK(raw_filesep.header("x-sonder-warning").find("/v1/infill") != std::string::npos);
    REQUIRE(raw_filesep.json().find("sonder")->find("warnings") != nullptr);
    CHECK(raw_filesep.json().find("sonder")->find("warnings")->as_array()[0].as_string().find("/v1/infill") !=
          std::string::npos);

    // 2. Streaming /v1/completions with raw FIM tags also carries X-Sonder-Warning in HTTP headers
    //    and sonder.warnings on the terminal SSE chunk before [DONE].
    const Reply raw_stream = post(
        f.port, "/v1/completions",
        R"({"prompt":"<|fim_prefix|>def f(x):\n<|fim_middle|>","max_tokens":4,"stream":true})");
    REQUIRE_MESSAGE(raw_stream.status == 200, raw_stream.body);
    CHECK(raw_stream.has_header("x-sonder-warning"));
    CHECK(raw_stream.header("x-sonder-warning").find("/v1/infill") != std::string::npos);
    const auto events = sse_events(raw_stream.body);
    REQUIRE(events.size() >= 2u);
    const json::Value* stream_warnings = events.back().find("sonder")->find("warnings");
    REQUIRE(stream_warnings != nullptr);
    REQUIRE(stream_warnings->is_array());
    CHECK(stream_warnings->as_array()[0].as_string().find("/v1/infill") != std::string::npos);

    // 3. Proper FIM requests (`suffix` on /v1/completions, or POST /v1/infill) and ordinary prompts
    //    do NOT emit X-Sonder-Warning or sonder.warnings, even if user text mentionsFIM tags.
    const Reply proper_suffix = post(
        f.port, "/v1/completions",
        R"({"prompt":"<|fim_prefix|>","suffix":"<|fim_middle|>","max_tokens":4})");
    REQUIRE_MESSAGE(proper_suffix.status == 200, proper_suffix.body);
    CHECK_FALSE(proper_suffix.has_header("x-sonder-warning"));
    CHECK(proper_suffix.json().find("sonder")->find("warnings") == nullptr);

    const Reply proper_infill = post(
        f.port, "/v1/infill",
        R"({"input_prefix":"def f(x):\n","input_suffix":"    return y\n","n_predict":4})");
    REQUIRE_MESSAGE(proper_infill.status == 200, proper_infill.body);
    CHECK_FALSE(proper_infill.has_header("x-sonder-warning"));
    CHECK(proper_infill.json().find("sonder")->find("warnings") == nullptr);

    const Reply plain = post(f.port, "/v1/completions", R"({"prompt":"def f(x):","max_tokens":4})");
    REQUIRE_MESSAGE(plain.status == 200, plain.body);
    CHECK_FALSE(plain.has_header("x-sonder-warning"));
    CHECK(plain.json().find("sonder")->find("warnings") == nullptr);
}
