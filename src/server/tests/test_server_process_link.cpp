// Health fields for out-of-process observers (Sonder X-ray): `process.pid`
// and `models[].file`, the GGUF basename behind a model when the backend's
// descriptor names one (docs/SERVER.md, GET /v1/sonder/health).
#include <doctest/doctest.h>

#include <memory>
#include <string>

#include "server_test_support.hpp"
#include "src/server_endpoints.hpp"

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

using namespace server_test;
namespace json = sonder::inference::json;

namespace {

int this_pid() {
#if defined(_WIN32)
    return _getpid();
#else
    return static_cast<int>(getpid());
#endif
}

// A backend whose model descriptor looks like the llamacpp backend's: format
// "gguf" and named after the file (here with a directory, which health must drop).
struct GgufNamedBackend final : si::Backend {
    struct Model final : si::BackendModel {
        si::ModelDescriptor desc;
        explicit Model(std::string name, std::string format) {
            desc.name = std::move(name);
            desc.backend = "gguf-test";
            desc.format = std::move(format);
            desc.context_length = 2048;
        }
        const si::ModelDescriptor& descriptor() const override { return desc; }
        si::Result<si::GenerateStats> generate(const si::GenerateRequest&, const si::CancellationToken&,
                                               const si::TokenCallback& on_chunk) override {
            if (on_chunk) (void)on_chunk(si::TokenChunk{"x", 0});
            si::GenerateStats st;
            st.completion_tokens = 1;
            st.chunks = 1;
            st.stop_reason = si::StopReason::end_of_sequence;
            return st;
        }
    };
    std::shared_ptr<Model> model;
    GgufNamedBackend(std::string name, std::string format)
        : model(std::make_shared<Model>(std::move(name), std::move(format))) {}
    std::string name() const override { return "gguf-test"; }
    std::string description() const override { return "fake backend with a GGUF-named model"; }
    si::BackendCapabilities capabilities() const override {
        si::BackendCapabilities caps;
        caps.add(si::Capability::streaming);
        return caps;
    }
    si::Result<std::string> probe() override { return std::string("gguf-test"); }
    si::Result<std::vector<si::ModelDescriptor>> list_models() override {
        return std::vector<si::ModelDescriptor>{model->descriptor()};
    }
    si::Result<std::shared_ptr<si::BackendModel>> load_model(const si::ModelLoadOptions&) override {
        return std::static_pointer_cast<si::BackendModel>(model);
    }
};

srv::ServerOptions options_for(const std::shared_ptr<GgufNamedBackend>& be, const std::string& id) {
    auto opts = Fixture::defaults();
    opts.models = {id};
    opts.backend.backend.clear();
    opts.backend_instance = be;
    return opts;
}

}  // namespace

TEST_CASE("health: process.pid is this process") {
    Fixture f;
    const json::Value h = get(f.port, "/v1/sonder/health").json();
    const json::Value* p = h.find("process");
    REQUIRE(p != nullptr);
    CHECK(p->find("pid")->as_int() == this_pid());
    CHECK(sonder::inference::server::detail::current_process_id() == this_pid());
}

TEST_CASE("health: models[].file is the GGUF basename, never a directory") {
    auto be = std::make_shared<GgufNamedBackend>("D:/models/sub/Qwen2.5-Coder-7B-Q4_K_M.GGUF", "gguf");
    Fixture f(options_for(be, "qwen-coder"));
    const json::Value h = get(f.port, "/v1/sonder/health").json();
    const auto& models = h.find("models")->as_array();
    REQUIRE(models.size() == 1u);
    REQUIRE(models[0].find("file") != nullptr);
    CHECK(models[0].find("file")->as_string() == "Qwen2.5-Coder-7B-Q4_K_M.GGUF");
    CHECK(h.dump().find("D:/models") == std::string::npos);
}

TEST_CASE("health: models[].file is null for a non-GGUF model or an alias name") {
    {
        Fixture f;  // mock backend: format "mock"
        const json::Value h = get(f.port, "/v1/sonder/health").json();
        const auto& models = h.find("models")->as_array();
        REQUIRE(models.size() == 1u);
        REQUIRE(models[0].find("file") != nullptr);
        CHECK(models[0].find("file")->is_null());
    }
    {
        auto be = std::make_shared<GgufNamedBackend>("coder-lora", "gguf");  // a LoRA alias, not a file name
        Fixture f(options_for(be, "coder-lora"));
        const json::Value h = get(f.port, "/v1/sonder/health").json();
        CHECK(h.find("models")->as_array()[0].find("file")->is_null());
    }
}
