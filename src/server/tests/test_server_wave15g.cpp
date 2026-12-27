// Wave-15G server unit/HTTP integration tests:
//   Seam 1: Opt-in POST /slots/{id}?action=save|restore (disabled->403, auth->401,
//           strict slot_id/action/filename/JSON validation->400, traversal rejection->400,
//           missing file->404, n_slots=2 save->mutate->restore round-trip->200)
//   Seam 4: DynamicKvCapacity::update_from_vram_budget surfaced in /v1/sonder/health
//   Seam 5: ModelResidency::reconcile_footprint updates observed bytes at runtime and flips eviction order

#include <doctest/doctest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <process.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "../src/residency.hpp"
#include "../src/socket.hpp"
#include "sonder/inference/backend.hpp"
#include "sonder/inference/json.hpp"
#include "sonder/inference/server.hpp"

namespace {

namespace si = sonder::inference;
namespace srv = sonder::inference::server;
namespace det = sonder::inference::server::detail;

class TempDir {
public:
    TempDir() {
        static std::atomic<std::uint64_t> seq{0};
#ifdef _WIN32
        const auto pid = static_cast<std::uint64_t>(_getpid());
#else
        const auto pid = static_cast<std::uint64_t>(getpid());
#endif
        const auto base = std::filesystem::temp_directory_path();
        for (int attempt = 0; attempt < 1024; ++attempt) {
            const auto ticks = static_cast<std::uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count());
            const auto candidate =
                base / ("sonder-srv-wave15g-" + std::to_string(pid) + "-" +
                        std::to_string(ticks) + "-" +
                        std::to_string(seq.fetch_add(1u, std::memory_order_relaxed)));
            std::error_code ec;
            if (std::filesystem::create_directory(candidate, ec)) {
                dir_ = candidate;
                return;
            }
        }
        FAIL("TempDir failed");
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir_, ec);
    }
    std::string path_utf8() const {
        const std::u8string u = dir_.u8string();
        return std::string(u.begin(), u.end());
    }

private:
    std::filesystem::path dir_;
};

struct HttpReply {
    int status = 0;
    std::string body;
};

HttpReply SendHttp(std::uint16_t port, const std::string& method, const std::string& target,
                   const std::string& body = {}, const std::string& bearer = {}) {
    HttpReply reply;
    // Simple IPv4 loopback connect via Winsock/POSIX socket API already initialized by Server.
#ifdef _WIN32
    SOCKET s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    REQUIRE(::connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    std::string req = method + " " + target + " HTTP/1.1\r\n"
                      "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                      "Connection: close\r\n";
    if (!bearer.empty()) req += "Authorization: Bearer " + bearer + "\r\n";
    if (method == "POST") {
        req += "Content-Type: application/json\r\n"
               "Content-Length: " + std::to_string(body.size()) + "\r\n";
    }
    req += "\r\n" + body;
    const int sent = ::send(s, req.data(), static_cast<int>(req.size()), 0);
    REQUIRE(sent == static_cast<int>(req.size()));
    std::string raw;
    char buf[4096];
    for (;;) {
        const int n = ::recv(s, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<std::size_t>(n));
    }
    ::closesocket(s);
#else
    int s = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    REQUIRE(::connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    std::string req = method + " " + target + " HTTP/1.1\r\n"
                      "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                      "Connection: close\r\n";
    if (!bearer.empty()) req += "Authorization: Bearer " + bearer + "\r\n";
    if (method == "POST") {
        req += "Content-Type: application/json\r\n"
               "Content-Length: " + std::to_string(body.size()) + "\r\n";
    }
    req += "\r\n" + body;
    REQUIRE(::send(s, req.data(), req.size(), 0) == static_cast<ssize_t>(req.size()));
    std::string raw;
    char buf[4096];
    for (;;) {
        const ssize_t n = ::recv(s, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<std::size_t>(n));
    }
    ::close(s);
#endif
    const std::size_t sp1 = raw.find(' ');
    if (sp1 != std::string::npos) {
        reply.status = std::stoi(raw.substr(sp1 + 1, 3));
    }
    const std::size_t sep = raw.find("\r\n\r\n");
    if (sep != std::string::npos) {
        reply.body = raw.substr(sep + 4);
    }
    return reply;
}

class FakeSlotModel final : public si::BackendModel {
public:
    explicit FakeSlotModel(si::ModelDescriptor desc, std::uint64_t vram_bytes = 512ull << 20)
        : desc_(std::move(desc)), vram_bytes_(vram_bytes) {}

    const si::ModelDescriptor& descriptor() const override { return desc_; }

    si::Result<si::GenerateStats> generate(const si::GenerateRequest&, const si::CancellationToken&,
                                           const si::TokenCallback& on_chunk) override {
        if (on_chunk) {
            si::TokenChunk chunk;
            chunk.text = "ok";
            (void)on_chunk(chunk);
        }
        si::GenerateStats st{};
        st.prompt_tokens = 1;
        st.completion_tokens = 1;
        return st;
    }

    si::Status save_slot(std::int32_t slot_id, std::string_view, std::string_view filename) override {
        if (slot_id < 0 || slot_id >= 2) {
            return si::Status(si::ErrorCode::invalid_argument, "slot_id out of range");
        }
        std::lock_guard<std::mutex> lk(mu_);
        saved_[std::string(filename)] = slot_state_[static_cast<std::size_t>(slot_id)];
        return si::Status::success();
    }

    si::Status restore_slot(std::int32_t slot_id, std::string_view, std::string_view filename) override {
        if (slot_id < 0 || slot_id >= 2) {
            return si::Status(si::ErrorCode::invalid_argument, "slot_id out of range");
        }
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = saved_.find(std::string(filename));
        if (it == saved_.end()) {
            return si::Status(si::ErrorCode::not_found, "slot file not found");
        }
        slot_state_[static_cast<std::size_t>(slot_id)] = it->second;
        return si::Status::success();
    }

    std::optional<si::BackendModelFootprint> observed_footprint() const override {
        si::BackendModelFootprint fp;
        fp.vram_weights_bytes = vram_bytes_.load();
        fp.vram_kv_cache_bytes = 64ull << 20;
        return fp;
    }

    void set_slot_state(std::size_t slot, std::string val) {
        std::lock_guard<std::mutex> lk(mu_);
        slot_state_[slot] = std::move(val);
    }
    std::string get_slot_state(std::size_t slot) const {
        std::lock_guard<std::mutex> lk(mu_);
        return slot_state_[slot];
    }
    void set_vram_bytes(std::uint64_t b) { vram_bytes_.store(b); }

private:
    si::ModelDescriptor desc_;
    std::atomic<std::uint64_t> vram_bytes_;
    mutable std::mutex mu_;
    std::string slot_state_[2] = {"slot0-init", "slot1-init"};
    std::map<std::string, std::string> saved_;
};

class FakeSlotBackend final : public si::Backend {
public:
    explicit FakeSlotBackend(std::shared_ptr<FakeSlotModel> model) : model_(std::move(model)) {}
    std::string name() const override { return "fake_slot"; }
    std::string description() const override { return "fake slot backend"; }
    si::BackendCapabilities capabilities() const override { return si::BackendCapabilities{}; }
    si::Result<std::string> probe() override { return std::string("1.0"); }
    si::Result<std::vector<si::ModelDescriptor>> list_models() override {
        return std::vector<si::ModelDescriptor>{model_->descriptor()};
    }
    si::Result<std::shared_ptr<si::BackendModel>> load_model(const si::ModelLoadOptions&) override {
        return std::static_pointer_cast<si::BackendModel>(model_);
    }

private:
    std::shared_ptr<FakeSlotModel> model_;
};

class FakeMultiModelBackend final : public si::Backend {
public:
    explicit FakeMultiModelBackend(std::vector<std::shared_ptr<FakeSlotModel>> models) {
        for (auto& m : models) {
            models_[m->descriptor().name] = std::move(m);
        }
    }
    std::string name() const override { return "fake_slot"; }
    std::string description() const override { return "fake multi slot backend"; }
    si::BackendCapabilities capabilities() const override { return si::BackendCapabilities{}; }
    si::Result<std::string> probe() override { return std::string("1.0"); }
    si::Result<std::vector<si::ModelDescriptor>> list_models() override {
        std::vector<si::ModelDescriptor> out;
        for (const auto& [k, v] : models_) out.push_back(v->descriptor());
        return out;
    }
    si::Result<std::shared_ptr<si::BackendModel>> load_model(const si::ModelLoadOptions& opts) override {
        const auto it = models_.find(opts.model);
        if (it == models_.end()) return si::Status(si::ErrorCode::not_found, "unknown model");
        // Stabilize measured reload_ms so Windows sub-ms clock jitter cannot flip cost-per-byte eviction order.
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        return std::static_pointer_cast<si::BackendModel>(it->second);
    }

private:
    std::map<std::string, std::shared_ptr<FakeSlotModel>> models_;
};

}  // namespace

TEST_CASE("wave15g server (1,4): POST /slots disabled by default, auth, validation, round-trip, and dynamic KV health") {
    TempDir tmp;
    si::ModelDescriptor desc;
    desc.name = "m0";
    desc.backend = "fake_slot";
    desc.size_bytes = 512ull << 20;
    auto fake_model = std::make_shared<FakeSlotModel>(desc);
    auto fake_backend = std::make_shared<FakeSlotBackend>(fake_model);

    // (A) Disabled by default -> 403.
    {
        srv::ServerOptions opts;
        opts.host = "127.0.0.1";
        opts.port = 0;
        opts.backend_instance = fake_backend;
        opts.models = {"m0"};
        opts.max_resident_vram_bytes = 4ull << 30;
        srv::Server server(opts);
        REQUIRE(server.start().ok());
        const auto r = SendHttp(server.port(), "POST", "/slots/0?action=save", R"({"filename":"a.slot"})");
        CHECK(r.status == 403);

        // Verify Seam 4: residency.dynamic_kv_capacity reported in /v1/sonder/health.
        const auto h = SendHttp(server.port(), "GET", "/v1/sonder/health");
        REQUIRE(h.status == 200);
        const auto parsed = si::json::parse(h.body);
        REQUIRE(parsed.ok());
        const auto* res = parsed.value().as_object().find("residency");
        REQUIRE(res != nullptr);
        const auto* dkv = res->as_object().find("dynamic_kv_capacity");
        REQUIRE(dkv != nullptr);
        REQUIRE(dkv->is_object());
        CHECK(dkv->as_object().find("total_blocks")->as_int() > 0);
        CHECK(dkv->as_object().find("block_size_tokens")->as_int() == 16);
        server.stop();
    }

    // (B) Enabled + bearer auth + strict validation + n_slots=2 save/mutate/restore round-trip.
    {
        srv::ServerOptions opts;
        opts.host = "127.0.0.1";
        opts.port = 0;
        opts.token = "secret-token-15g";
        opts.slot_save_path = tmp.path_utf8();
        opts.backend_instance = fake_backend;
        opts.models = {"m0"};
        srv::Server server(opts);
        REQUIRE(server.start().ok());
        const std::string tok = "secret-token-15g";

        // Missing auth -> 401.
        CHECK(SendHttp(server.port(), "POST", "/slots/0?action=save", R"({"filename":"a.slot"})").status == 401);
        // Invalid slot_id (including leading zero and empty id) -> 400.
        CHECK(SendHttp(server.port(), "POST", "/slots/-1?action=save", R"({"filename":"a.slot"})", tok).status == 400);
        CHECK(SendHttp(server.port(), "POST", "/slots/abc?action=save", R"({"filename":"a.slot"})", tok).status == 400);
        CHECK(SendHttp(server.port(), "POST", "/slots/01?action=save", R"({"filename":"a.slot"})", tok).status == 400);
        CHECK(SendHttp(server.port(), "POST", "/slots/?action=save", R"({"filename":"a.slot"})", tok).status == 400);
        // Oversized body (> 4096 bytes) -> 413.
        const std::string huge_body = std::string(R"({"filename":"a.slot","pad":")") + std::string(4200, 'x') + R"("})";
        CHECK(SendHttp(server.port(), "POST", "/slots/0?action=save", huge_body, tok).status == 413);
        // Invalid action query -> 400.
        CHECK(SendHttp(server.port(), "POST", "/slots/0?action=delete", R"({"filename":"a.slot"})", tok).status == 400);
        CHECK(SendHttp(server.port(), "POST", "/slots/0?action=save&extra=1", R"({"filename":"a.slot"})", tok).status == 400);
        // Traversal / non-.slot / reserved device names -> 400.
        CHECK(SendHttp(server.port(), "POST", "/slots/0?action=save", R"({"filename":"../x.slot"})", tok).status == 400);
        CHECK(SendHttp(server.port(), "POST", "/slots/0?action=save", R"({"filename":"a/b.slot"})", tok).status == 400);
        CHECK(SendHttp(server.port(), "POST", "/slots/0?action=save", R"({"filename":"a\\b.slot"})", tok).status == 400);
        CHECK(SendHttp(server.port(), "POST", "/slots/0?action=save", R"({"filename":"C:evil.slot"})", tok).status == 400);
        CHECK(SendHttp(server.port(), "POST", "/slots/0?action=save", R"({"filename":"bad.txt"})", tok).status == 400);
        CHECK(SendHttp(server.port(), "POST", "/slots/0?action=save", R"({"filename":"CON.slot"})", tok).status == 400);
        CHECK(SendHttp(server.port(), "POST", "/slots/0?action=save", "{\"filename\":\"COM\xC2\xB9.slot\"}", tok).status == 400);
        // Unknown key -> 400.
        CHECK(SendHttp(server.port(), "POST", "/slots/0?action=save", R"({"filename":"a.slot","x":1})", tok).status == 400);
        // Missing slot file on restore -> 404.
        CHECK(SendHttp(server.port(), "POST", "/slots/0?action=restore", R"({"filename":"missing.slot"})", tok).status == 404);

        // Save slot 0, mutate both slots, restore into slot 1.
        fake_model->set_slot_state(0, "kv-state-alpha");
        fake_model->set_slot_state(1, "kv-state-beta");
        const auto sv = SendHttp(server.port(), "POST", "/slots/0?action=save", R"({"filename":"s0.slot"})", tok);
        REQUIRE(sv.status == 200);
        CHECK(sv.body.find(tmp.path_utf8()) == std::string::npos);  // no host path leak

        fake_model->set_slot_state(0, "wiped");
        const auto rs = SendHttp(server.port(), "POST", "/slots/1?action=restore", R"({"filename":"s0.slot"})", tok);
        REQUIRE(rs.status == 200);
        CHECK(fake_model->get_slot_state(1) == "kv-state-alpha");
        server.stop();
    }
}

TEST_CASE("wave15g server (5): live runtime reconcile_footprint updates observed bytes and flips eviction order") {
    constexpr std::uint64_t kMiB = 1024ull * 1024ull;
    si::ModelDescriptor d0;
    d0.name = "m0";
    d0.backend = "fake_slot";
    d0.size_bytes = 256ull * kMiB;
    auto fake_model = std::make_shared<FakeSlotModel>(d0, 256ull * kMiB);
    auto fake_backend = std::make_shared<FakeSlotBackend>(fake_model);

    srv::ServerOptions opts;
    opts.host = "127.0.0.1";
    opts.port = 0;
    opts.backend_instance = fake_backend;
    opts.models = {"m0"};
    opts.max_resident_vram_bytes = 2048ull * kMiB;
    srv::Server server(opts);
    REQUIRE(server.start().ok());

    // Initial health reflects 256 MiB weights + 64 MiB KV = 320 MiB resident VRAM.
    auto check_vram = [&]() -> std::uint64_t {
        const auto h = SendHttp(server.port(), "GET", "/v1/sonder/health");
        REQUIRE(h.status == 200);
        const auto parsed = si::json::parse(h.body);
        REQUIRE(parsed.ok());
        const auto* res = parsed.value().as_object().find("residency");
        REQUIRE(res != nullptr);
        return static_cast<std::uint64_t>(res->as_object().find("resident_vram_bytes")->as_int());
    };
    CHECK(check_vram() == 320ull * kMiB);

    // Grow backend-reported observed VRAM bytes and issue a chat request -> ReconcileGuard reconciles live!
    fake_model->set_vram_bytes(768ull * kMiB);
    const auto chat = SendHttp(server.port(), "POST", "/v1/chat/completions",
                               R"({"model":"m0","messages":[{"role":"user","content":"hi"}]})");
    REQUIRE(chat.status == 200);
    CHECK(check_vram() == 832ull * kMiB);

    // Grow again and issue a /v1/completions request -> ReconcileGuard reconciles live there too!
    fake_model->set_vram_bytes(1024ull * kMiB);
    const auto comp = SendHttp(server.port(), "POST", "/v1/completions",
                               R"({"model":"m0","prompt":"hi","max_tokens":4})");
    REQUIRE(comp.status == 200);
    CHECK(check_vram() == 1088ull * kMiB);

    // Confirm compute_eviction_cost flips when reconciled observed bytes jump.
    const double small_cost = det::ModelResidency::compute_eviction_cost(1.0, 100.0, 320ull * kMiB);
    const double big_cost = det::ModelResidency::compute_eviction_cost(1.0, 100.0, 1088ull * kMiB);
    CHECK(big_cost < small_cost);
    server.stop();

    // Real 2-model eviction test: m_a grows to 600+64=664 MiB (demand=2, cost=2/664=0.00301) vs m_b 100+64=164 MiB
    // (demand=2, cost=2/164=0.01220, >4x higher). Both fit under 900 MiB (828 <= 900); loading m_c (164 MiB) evicts m_a (not m_b).
    {
        si::ModelDescriptor da, db, dc;
        da.name = "m_a"; da.backend = "fake_slot"; da.size_bytes = 100ull * kMiB;
        db.name = "m_b"; db.backend = "fake_slot"; db.size_bytes = 100ull * kMiB;
        dc.name = "m_c"; dc.backend = "fake_slot"; dc.size_bytes = 100ull * kMiB;
        auto ma = std::make_shared<FakeSlotModel>(da, 100ull * kMiB);
        auto mb = std::make_shared<FakeSlotModel>(db, 100ull * kMiB);
        auto mc = std::make_shared<FakeSlotModel>(dc, 100ull * kMiB);
        auto multi_be = std::make_shared<FakeMultiModelBackend>(std::vector<std::shared_ptr<FakeSlotModel>>{ma, mb, mc});

        srv::ServerOptions mopts;
        mopts.host = "127.0.0.1";
        mopts.port = 0;
        mopts.backend_instance = multi_be;
        mopts.models = {"m_a", "m_b", "m_c"};
        mopts.lazy_models = true;
        mopts.max_resident_vram_bytes = 900ull * kMiB;
        srv::Server mserver(mopts);
        REQUIRE(mserver.start().ok());

        REQUIRE(SendHttp(mserver.port(), "POST", "/v1/completions",
                         R"({"model":"m_a","prompt":"a","max_tokens":2})").status == 200);
        REQUIRE(SendHttp(mserver.port(), "POST", "/v1/completions",
                         R"({"model":"m_b","prompt":"b","max_tokens":2})").status == 200);
        REQUIRE(SendHttp(mserver.port(), "POST", "/v1/completions",
                         R"({"model":"m_b","prompt":"b2","max_tokens":2})").status == 200);
        ma->set_vram_bytes(600ull * kMiB);
        REQUIRE(SendHttp(mserver.port(), "POST", "/v1/completions",
                         R"({"model":"m_a","prompt":"a2","max_tokens":2})").status == 200);
        REQUIRE(SendHttp(mserver.port(), "POST", "/v1/completions",
                         R"({"model":"m_c","prompt":"c","max_tokens":2})").status == 200);

        const auto h = SendHttp(mserver.port(), "GET", "/v1/sonder/health");
        REQUIRE(h.status == 200);
        const auto parsed = si::json::parse(h.body);
        REQUIRE(parsed.ok());
        const auto* models = parsed.value().as_object().find("models");
        REQUIRE(models != nullptr);
        REQUIRE(models->is_array());
        bool ma_res = false, mb_res = false, mc_res = false;
        for (const auto& item : models->as_array()) {
            const auto& obj = item.as_object();
            const std::string id = obj.find("id")->as_string();
            const bool res = obj.find("resident")->as_bool();
            if (id == "m_a") ma_res = res;
            if (id == "m_b") mb_res = res;
            if (id == "m_c") mc_res = res;
        }
        CHECK_FALSE(ma_res);
        CHECK(mb_res);
        CHECK(mc_res);
        mserver.stop();
    }
}

TEST_CASE("wave15k SI-RAM-01: budgeted admission rejects model with size_bytes == 0") {
    si::ModelDescriptor desc;
    desc.name = "m_zero";
    desc.backend = "fake_slot";
    desc.size_bytes = 0u;
    auto fake_model = std::make_shared<FakeSlotModel>(desc, /*vram_bytes=*/0u);
    auto fake_backend = std::make_shared<FakeSlotBackend>(fake_model);

    srv::ServerOptions opts;
    opts.host = "127.0.0.1";
    opts.port = 0;
    opts.backend_instance = fake_backend;
    opts.models = {"m_zero"};
    opts.max_resident_ram_bytes = 1024u * 1024u;
    srv::Server server(opts);
    const si::Status st = server.start();
    CHECK_FALSE(st.ok());
    CHECK(st.code() == si::ErrorCode::invalid_state);
    CHECK(st.message().find("size_bytes=0") != std::string::npos);
    server.stop();
}
