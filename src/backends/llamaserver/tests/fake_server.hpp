#pragma once

#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#include <httplib.h>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace sonder_test {
class FakeLlamaServer {
  public:
    explicit FakeLlamaServer(int port = 0, unsigned health_failures = 0) {
        svr_.Get("/health", [this, health_failures](const httplib::Request &, httplib::Response &r) {
            r.status = health_requests_.fetch_add(1) < health_failures ? 503 : 200;
            r.set_content(r.status == 200 ? R"({"status":"ok"})" : R"({"error":"Loading model"})",
                          "application/json");
        });
        // Absent (404) until set_props(): generic OpenAI upstreams have none.
        svr_.Get("/props", [this](const httplib::Request &, httplib::Response &r) {
            std::lock_guard<std::mutex> lock(mu_);
            ++props_requests_;
            if (props_status_ != 0) {
                r.status = props_status_;
                return;
            }
            if (props_.empty()) {
                r.status = 404;
                return;
            }
            r.set_content(props_, "application/json");
        });
        svr_.Get("/v1/models", [this](const httplib::Request &, httplib::Response &r) {
            ++models_requests_;
            std::string body;
            {
                std::lock_guard<std::mutex> lock(mu_);
                body = models_body_;
            }
            r.set_content(body.empty() ? std::string(R"({"object":"list","data":[{"id":"fake-model","object":"model"}]})")
                                       : body,
                          "application/json");
        });
        svr_.Get("/metrics", [this](const httplib::Request &, httplib::Response &r) {
            std::lock_guard<std::mutex> lock(mu_);
            ++metrics_requests_;
            r.status = metrics_status_;
            r.set_content(metrics_body_, "text/plain");
        });
        svr_.Get("/slots", [this](const httplib::Request &, httplib::Response &r) {
            std::lock_guard<std::mutex> lock(mu_);
            ++slots_requests_;
            r.status = slots_status_;
            r.set_content(slots_body_, "application/json");
        });
        auto stream = [this](const httplib::Request &req, httplib::Response &r) {
            const bool nonstream = req.body.find(R"("stream":false)") != std::string::npos ||
                                   req.body.find(R"("stream": false)") != std::string::npos;
            {
                std::lock_guard<std::mutex> lock(mu_);
                last_body_ = req.body;
                bodies_.push_back(req.body);
                if (nonstream)
                    nonstream_bodies_.push_back(req.body);
            }
            changed_.notify_all();
            if (nonstream) {
                std::unique_lock lock(mu_);
                changed_.wait(lock, [this] { return !hold_nonstream_; });
            }
            std::lock_guard<std::mutex> lock(mu_);
            r.status = status_;
            if (status_ != 200) {
                r.set_content(body_, nonstream ? "application/json" : "text/event-stream");
                return;
            }
            const auto payload = body_;
            const auto initial_delay = initial_delay_;
            const bool held_prefill = hold_prefill_;
            if (nonstream) {
                r.set_content(nonstream_body_.empty() ?
                                  R"({"choices":[{"finish_reason":"stop"}],"timings":{"prompt_n":3,"cache_n":9}})" :
                                  nonstream_body_,
                              "application/json");
                return;
            }
            r.set_chunked_content_provider("text/event-stream",
                                           [this, payload, initial_delay, held_prefill](std::size_t, httplib::DataSink &sink) {
                                               if (held_prefill) {
                                                   // The provider runs only after headers and httplib's
                                                   // peer check. Request-body publication is too early
                                                   // to establish this cancellation observation point.
                                                   std::unique_lock lock(mu_);
                                                   ++prefill_entries_;
                                                   changed_.notify_all();
                                                   if (!changed_.wait_for(lock, std::chrono::seconds(3),
                                                                         [this] { return !hold_prefill_; }))
                                                       return false;
                                                   lock.unlock();
                                                   // Probe before the payload: a live control must stay
                                                   // connected throughout this same bounded window.
                                                   // Only a peer check/write failure counts as closure;
                                                   // gate timeout and provider completion never do.
                                                   for (int i = 0; i < 100; ++i) {
                                                       if (!sink.is_writable() || !sink.write("\n", 1)) {
                                                           disconnects_.fetch_add(1);
                                                           return false;
                                                       }
                                                       std::this_thread::sleep_for(std::chrono::milliseconds(10));
                                                   }
                                               }
                                               if (initial_delay.count() > 0)
                                                   std::this_thread::sleep_for(initial_delay);
                                               const std::size_t step = payload.size() > 4096 ? 4093 : 7;
                                               for (std::size_t i = 0; i < payload.size(); i += step) {
                                                   const auto n = std::min(step, payload.size() - i);
                                                   if (!sink.write(payload.data() + i, n)) {
                                                       disconnects_.fetch_add(1);
                                                       return false;
                                                   }
                                               }
                                               if (initial_delay.count() > 0) {
                                                   // Probe after the delayed
                                                   // first write; a tiny fake
                                                   // response can otherwise be
                                                   // buffered after the peer
                                                   // has already closed.
                                                   for (int i = 0; i < 100; ++i) {
                                                       std::this_thread::sleep_for(std::chrono::milliseconds(10));
                                                       if (!sink.write("\n", 1)) {
                                                           disconnects_.fetch_add(1);
                                                           return false;
                                                       }
                                                   }
                                                   return false;
                                               }
                                               sink.done();
                                               return true;
                                           });
        };
        svr_.Post("/completion", stream);
        svr_.Post("/v1/completions", stream);
        svr_.Post("/v1/chat/completions", stream);
        svr_.Post("/v1/embeddings", [this](const httplib::Request &req, httplib::Response &r) {
            std::lock_guard<std::mutex> lock(mu_);
            embeddings_bodies_.push_back(req.body);
            r.status = embeddings_status_;
            r.set_content(embeddings_body_, "application/json");
        });
        svr_.Post("/v1/rerank", [this](const httplib::Request &req, httplib::Response &r) {
            std::lock_guard<std::mutex> lock(mu_);
            rerank_bodies_.push_back(req.body);
            if (!rerank_queue_.empty()) {
                auto next = std::move(rerank_queue_.front());
                rerank_queue_.erase(rerank_queue_.begin());
                r.status = next.first;
                r.set_content(next.second, "application/json");
                return;
            }
            r.status = rerank_status_;
            r.set_content(rerank_body_, "application/json");
        });
        svr_.Post(R"(/slots/(\d+))", [this](const httplib::Request &req, httplib::Response &r) {
            std::lock_guard<std::mutex> lock(mu_);
            last_slot_ = req.target;
            last_slot_body_ = req.body;
            r.set_content("{}", "application/json");
        });
        port_ = port == 0 ? svr_.bind_to_any_port("127.0.0.1")
                          : (svr_.bind_to_port("127.0.0.1", port) ? port : -1);
        if (port_ <= 0)
            throw std::runtime_error("fake llama server bind failed");
        thread_ = std::thread([this] { svr_.listen_after_bind(); });
        svr_.wait_until_ready();
    }
    ~FakeLlamaServer() {
        stop();
    }
    void stop() {
        // Release a held nonstream handler before asking httplib to stop and
        // joining its listener thread; otherwise a cancellation test can
        // leave the handler waiting forever while the destructor joins.
        hold_nonstream(false);
        hold_prefill(false);
        svr_.stop();
        if (thread_.joinable())
            thread_.join();
    }
    std::string url() const { return "http://127.0.0.1:" + std::to_string(port_); }
    void set_body(std::string body) {
        std::lock_guard<std::mutex> lock(mu_);
        body_ = std::move(body);
    }
    void set_status(int status) {
        std::lock_guard<std::mutex> lock(mu_);
        status_ = status;
    }
    void set_initial_delay(std::chrono::milliseconds delay) {
        std::lock_guard<std::mutex> lock(mu_);
        initial_delay_ = delay;
    }
    void set_nonstream_body(std::string body) {
        std::lock_guard<std::mutex> lock(mu_);
        nonstream_body_ = std::move(body);
    }
    std::string last_body() const {
        std::lock_guard<std::mutex> lock(mu_);
        return last_body_;
    }
    std::vector<std::string> bodies() const {
        std::lock_guard<std::mutex> lock(mu_);
        return bodies_;
    }
    void set_props(std::string props) {
        std::lock_guard<std::mutex> lock(mu_);
        props_ = std::move(props);
    }
    // Non-empty overrides the /v1/models response body.
    void set_models_body(std::string body) {
        std::lock_guard<std::mutex> lock(mu_);
        models_body_ = std::move(body);
    }
    // Nonzero forces /props to answer with this status (e.g. 503 while loading).
    void set_props_status(int status) {
        std::lock_guard<std::mutex> lock(mu_);
        props_status_ = status;
    }
    unsigned props_requests() const {
        std::lock_guard<std::mutex> lock(mu_);
        return props_requests_;
    }
    std::string last_slot() const {
        std::lock_guard<std::mutex> lock(mu_);
        return last_slot_;
    }
    std::string last_slot_body() const {
        std::lock_guard<std::mutex> lock(mu_);
        return last_slot_body_;
    }
    unsigned health_requests() const { return health_requests_.load(); }
    unsigned models_requests() const { return models_requests_.load(); }
    void set_metrics(std::string body, int status = 200) {
        std::lock_guard<std::mutex> lock(mu_);
        metrics_body_ = std::move(body);
        metrics_status_ = status;
    }
    void set_slots(std::string body, int status = 200) {
        std::lock_guard<std::mutex> lock(mu_);
        slots_body_ = std::move(body);
        slots_status_ = status;
    }
    unsigned metrics_requests() const {
        std::lock_guard<std::mutex> lock(mu_);
        return metrics_requests_;
    }
    unsigned slots_requests() const {
        std::lock_guard<std::mutex> lock(mu_);
        return slots_requests_;
    }
    unsigned disconnects() const { return disconnects_.load(); }
    std::vector<std::string> nonstream_bodies() const {
        std::lock_guard<std::mutex> lock(mu_);
        return nonstream_bodies_;
    }
    void hold_nonstream(bool hold = true) {
        std::lock_guard<std::mutex> lock(mu_);
        hold_nonstream_ = hold;
        if (!hold)
            changed_.notify_all();
    }
    bool wait_for_nonstream(std::size_t count) const {
        std::unique_lock lock(mu_);
        return changed_.wait_for(lock, std::chrono::seconds(3),
                                 [&] { return nonstream_bodies_.size() >= count; });
    }
    void hold_prefill(bool hold = true) {
        std::lock_guard<std::mutex> lock(mu_);
        hold_prefill_ = hold;
        if (!hold)
            changed_.notify_all();
    }
    bool wait_for_prefill(std::size_t count) const {
        std::unique_lock lock(mu_);
        return changed_.wait_for(lock, std::chrono::seconds(3),
                                 [&] { return prefill_entries_ >= count; });
    }
    unsigned prefill_entries() const {
        std::lock_guard<std::mutex> lock(mu_);
        return prefill_entries_;
    }
    void set_embeddings(std::string body, int status = 200) {
        std::lock_guard<std::mutex> lock(mu_);
        embeddings_body_ = std::move(body);
        embeddings_status_ = status;
    }
    std::vector<std::string> embeddings_bodies() const {
        std::lock_guard<std::mutex> lock(mu_);
        return embeddings_bodies_;
    }
    void set_rerank(std::string body, int status = 200) {
        std::lock_guard<std::mutex> lock(mu_);
        rerank_body_ = std::move(body);
        rerank_status_ = status;
        rerank_queue_.clear();
    }
    void enqueue_rerank(std::string body, int status = 200) {
        std::lock_guard<std::mutex> lock(mu_);
        rerank_queue_.emplace_back(status, std::move(body));
    }
    std::vector<std::string> rerank_bodies() const {
        std::lock_guard<std::mutex> lock(mu_);
        return rerank_bodies_;
    }

  private:
    httplib::Server svr_;
    std::thread thread_;
    int port_ = 0;
    mutable std::mutex mu_;
    std::string body_;
    std::string nonstream_body_;
    std::string last_body_;
    std::vector<std::string> bodies_;
    std::vector<std::string> nonstream_bodies_;
    std::string embeddings_body_;
    int embeddings_status_ = 501;
    std::vector<std::string> embeddings_bodies_;
    std::string rerank_body_;
    int rerank_status_ = 501;
    std::vector<std::pair<int, std::string>> rerank_queue_;
    std::vector<std::string> rerank_bodies_;
    mutable std::condition_variable changed_;
    bool hold_nonstream_ = false;
    bool hold_prefill_ = false;
    unsigned prefill_entries_ = 0;
    std::string props_;
    std::string models_body_;
    unsigned props_requests_ = 0;
    int props_status_ = 0;
    std::string metrics_body_;
    std::string slots_body_;
    int metrics_status_ = 404;
    int slots_status_ = 404;
    unsigned metrics_requests_ = 0;
    unsigned slots_requests_ = 0;
    std::string last_slot_;
    std::string last_slot_body_;
    int status_ = 200;
    std::chrono::milliseconds initial_delay_{0};
    std::atomic<unsigned> health_requests_{0};
    std::atomic<unsigned> models_requests_{0};
    std::atomic<unsigned> disconnects_{0};
};
} // namespace sonder_test
