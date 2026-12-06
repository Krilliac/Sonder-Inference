// Ollama HTTP client: NDJSON stream decoding, request building, model APIs.
#include <algorithm>
#include <chrono>
#include <string>
#include <utility>

#include "backends/ollama/ollama_protocol.hpp"
#include "net/http_client.hpp"
#include "sonder/inference/backends/ollama.hpp"

namespace sonder::inference::ollama {

namespace {

using Clock = std::chrono::steady_clock;

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

std::string str_field(const json::Value& v, std::string_view key) {
    const json::Value* f = v.find(key);
    return (f != nullptr && f->is_string()) ? f->as_string() : std::string();
}

std::string_view str_view(const json::Value& v, std::string_view key) {
    const json::Value* f = v.find(key);
    if (f == nullptr || !f->is_string()) {
        return {};
    }
    return f->as_string();
}

std::int64_t int_field(const json::Value& v, std::string_view key) {
    const json::Value* f = v.find(key);
    if (f == nullptr || !f->is_number()) {
        return 0;
    }
    // as_int() truncates in-range doubles and returns 0 for out-of-range ones;
    // a raw static_cast of e.g. 5e65 is undefined behaviour.
    return f->as_int(0);
}

std::string trim(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) {
        s.pop_back();
    }
    std::size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) {
        ++i;
    }
    return s.substr(i);
}

// Extracts {"error": "..."} or returns the (truncated) raw body.
std::string error_message_from_body(const std::string& body) {
    auto parsed = json::parse(body);
    if (parsed.ok()) {
        const json::Value* e = parsed.value().find("error");
        if (e != nullptr) {
            return e->is_string() ? e->as_string() : e->dump();
        }
    }
    std::string t = trim(body);
    constexpr std::size_t kMax = 512;
    if (t.size() > kMax) {
        t = t.substr(0, kMax) + "...";
    }
    return t;
}

Status http_status_error(int status, const std::string& body) {
    std::string msg = error_message_from_body(body);
    std::string text = "ollama HTTP " + std::to_string(status) + (msg.empty() ? "" : ": " + msg);
    if (status == 404) {
        return {ErrorCode::not_found, std::move(text)};
    }
    if (status == 400) {
        return {ErrorCode::invalid_argument, std::move(text)};
    }
    if (status == 503) {
        return {ErrorCode::unavailable, std::move(text)};
    }
    return {ErrorCode::backend_error, std::move(text)};
}

std::string join_target(const std::string& base_path, std::string_view api_path) {
    if (base_path.empty() || base_path == "/") {
        return std::string(api_path);
    }
    std::string t = base_path;
    if (t.back() == '/') {
        t.pop_back();
    }
    return t + std::string(api_path);
}

Result<net::HttpRequest> make_request(const OllamaConfig& config, std::string method, std::string_view api_path,
                                      std::string body) {
    auto url = net::parse_url(config.base_url);
    if (!url.ok()) {
        return url.status();
    }
    const net::Url& u = url.value();
    const bool https = u.scheme == "https";  // parse_url accepts it only in SONDER_HAS_TLS builds
    if (u.scheme != "http" && !https) {
        return Status(ErrorCode::unsupported,
                      "ollama: only http:// endpoints are supported by the internal client (got '" + u.scheme +
                          "'); front TLS workers with a local proxy");
    }
    if (!config.allow_remote && !net::is_loopback_host(u.host)) {
        return Status(ErrorCode::invalid_argument,
                      std::string(https ? "ollama: refusing non-loopback host '"
                                        : "ollama: refusing plain HTTP to non-loopback host '") +
                          u.host + "' (set allow_remote to override)");
    }
    net::HttpRequest req;
    req.method = std::move(method);
    req.host = u.host;
    req.port = u.port;
    req.target = join_target(u.path, api_path);
    req.body = std::move(body);
    req.content_type = "application/json";
    req.connect_timeout = config.connect_timeout;
    req.total_timeout = config.request_timeout;
    if (https) {
        req.use_tls = true;
        req.tls.ca_bundle_path = config.tls.ca_bundle_path;
        req.tls.pinned_sha256 = config.tls.pinned_sha256;
        req.tls.pinned_cert_path = config.tls.pinned_cert_path;
        req.tls.insecure_skip_verify = config.tls.insecure_skip_verify;
        req.tls.server_name = config.tls.server_name;
        req.tls.handshake_timeout = config.tls.handshake_timeout;
    }
    return req;
}

void apply_common(json::Object& body, const std::string& model, bool stream, const std::optional<bool>& think,
                  const std::optional<json::Value>& format, const std::string& keep_alive, const OllamaConfig& config,
                  const json::Object& options) {
    body.set("model", model);
    body.set("stream", stream);
    if (think) {
        body.set("think", *think);
    }
    if (format) {
        body.set("format", *format);
    }
    const std::string& ka = keep_alive.empty() ? config.keep_alive : keep_alive;
    if (!ka.empty()) {
        body.set("keep_alive", ka);
    }
    if (!options.empty()) {
        body.set("options", options);
    }
}

}  // namespace

double OllamaTimings::prompt_tokens_per_sec() const noexcept {
    if (prompt_eval_count <= 0 || prompt_eval_duration_ns <= 0) {
        return 0.0;
    }
    return static_cast<double>(prompt_eval_count) * 1e9 / static_cast<double>(prompt_eval_duration_ns);
}

double OllamaTimings::decode_tokens_per_sec() const noexcept {
    if (eval_count <= 0 || eval_duration_ns <= 0) {
        return 0.0;
    }
    return static_cast<double>(eval_count) * 1e9 / static_cast<double>(eval_duration_ns);
}

void apply_server_timings(const json::Value& j, OllamaTimings& t) {
    static constexpr std::string_view kKeys[] = {"total_duration",       "load_duration", "prompt_eval_count",
                                                 "prompt_eval_duration", "eval_count",    "eval_duration"};
    const bool any = std::any_of(std::begin(kKeys), std::end(kKeys), [&](std::string_view k) { return j.find(k) != nullptr; });
    if (!any) {
        return;
    }
    t.has_server_timings = true;
    t.total_duration_ns = int_field(j, "total_duration");
    t.load_duration_ns = int_field(j, "load_duration");
    t.prompt_eval_count = int_field(j, "prompt_eval_count");
    t.prompt_eval_cached_count = int_field(j, "prompt_eval_cached_count");
    t.has_prompt_eval_cached_count = j.find("prompt_eval_cached_count") != nullptr;
    t.prompt_eval_duration_ns = int_field(j, "prompt_eval_duration");
    t.eval_count = int_field(j, "eval_count");
    t.eval_duration_ns = int_field(j, "eval_duration");
}

json::Object sampling_to_options(const SamplingConfig& s) {
    json::Object o;
    // With explicit_only, a field goes out only when the caller set it, so
    // Ollama keeps the model's own defaults (from the GGUF) for the rest.
    // Otherwise the classic sampler fields are always sent.
    const auto send = [&](SamplingConfig::Field f) { return !s.explicit_only || s.is_explicit(f); };
    if (send(SamplingConfig::kTemperature)) {
        o.set("temperature", static_cast<double>(s.temperature));
    }
    if (send(SamplingConfig::kTopP)) {
        o.set("top_p", static_cast<double>(s.top_p));
    }
    if (send(SamplingConfig::kTopK)) {
        o.set("top_k", s.top_k);
    }
    if (send(SamplingConfig::kMinP)) {
        o.set("min_p", static_cast<double>(s.min_p));
    }
    if (send(SamplingConfig::kRepeatPenalty)) {
        o.set("repeat_penalty", static_cast<double>(s.repeat_penalty));
    }
    // Newer SamplingConfig fields are only sent when they differ from their
    // disabled/default value, so a default config produces the same options
    // object as before. logit_bias has no Ollama option and is not forwarded.
    // typical_p is not forwarded either: Ollama 0.34.1 dropped it and rejects
    // any request that sets it ("typical_p is no longer supported").
    if (s.num_ctx > 0) {
        o.set("num_ctx", s.num_ctx);
    }
    if (s.explicit_only ? s.is_explicit(SamplingConfig::kRepeatLastN)
                        : s.repeat_last_n != SamplingConfig{}.repeat_last_n) {
        o.set("repeat_last_n", s.repeat_last_n);
    }
    if (s.explicit_only ? s.is_explicit(SamplingConfig::kPresencePenalty) : s.presence_penalty != 0.0f) {
        o.set("presence_penalty", static_cast<double>(s.presence_penalty));
    }
    if (s.explicit_only ? s.is_explicit(SamplingConfig::kFrequencyPenalty) : s.frequency_penalty != 0.0f) {
        o.set("frequency_penalty", static_cast<double>(s.frequency_penalty));
    }
    if (s.seed) {
        // Ollama takes a signed 64-bit seed.
        o.set("seed", static_cast<std::int64_t>(*s.seed & 0x7FFFFFFFFFFFFFFFull));
    }
    o.set("num_predict", s.max_tokens);
    if (!s.stop.empty()) {
        json::Array stops;
        for (const auto& st : s.stop) {
            stops.emplace_back(st);
        }
        o.set("stop", std::move(stops));
    }
    return o;
}

json::Value build_generate_body(const GenerateParams& p, const OllamaConfig& config) {
    json::Object body;
    apply_common(body, p.model, p.stream, p.think, p.format, p.keep_alive, config, p.options);
    body.set("prompt", p.prompt);
    if (!p.system.empty()) {
        body.set("system", p.system);
    }
    if (p.raw) {
        body.set("raw", true);
    }
    return body;
}

json::Value build_chat_body(const ChatParams& p, const OllamaConfig& config) {
    json::Object body;
    apply_common(body, p.model, p.stream, p.think, p.format, p.keep_alive, config, p.options);
    json::Array msgs;
    for (const auto& m : p.messages) {
        json::Object msg{{"role", m.role}, {"content", message_text_content(m)}};
        if (m.role == "assistant" && !m.tool_calls.empty()) {
            json::Array tcs;
            tcs.reserve(m.tool_calls.size());
            for (const auto& tc : m.tool_calls) {
                json::Value args_val = json::Object{};
                if (!tc.arguments_json.empty()) {
                    auto parsed_args = json::parse(tc.arguments_json);
                    if (parsed_args.ok() && parsed_args.value().is_object()) {
                        args_val = std::move(parsed_args).value();
                    }
                }
                json::Object fn{{"name", tc.name}, {"arguments", std::move(args_val)}};
                json::Object entry{{"function", std::move(fn)}};
                if (!tc.id.empty()) {
                    entry.set("id", tc.id);
                }
                tcs.emplace_back(std::move(entry));
            }
            msg.set("tool_calls", std::move(tcs));
        }
        if (m.role == "tool") {
            if (m.name && !m.name->empty()) {
                msg.set("tool_name", *m.name);
            }
            if (m.tool_call_id && !m.tool_call_id->empty()) {
                msg.set("tool_call_id", *m.tool_call_id);
            }
        }
        msgs.emplace_back(std::move(msg));
    }
    body.set("messages", std::move(msgs));
    const bool tool_choice_none = p.tool_choice && p.tool_choice->mode == ToolChoiceMode::none;
    if (!p.tools.empty() && !tool_choice_none) {
        const bool filter_single =
            p.tool_choice && p.tool_choice->mode == ToolChoiceMode::function && !p.tool_choice->function_name.empty();
        json::Array tools_arr;
        for (const auto& t : p.tools) {
            if (filter_single && t.name != p.tool_choice->function_name) {
                continue;
            }
            json::Object fn{{"name", t.name}};
            if (!t.description.empty()) {
                fn.set("description", t.description);
            }
            json::Value params_val = json::Object{{"type", "object"}, {"properties", json::Object{}}};
            if (!t.parameters_json.empty()) {
                auto parsed_params = json::parse(t.parameters_json);
                if (parsed_params.ok() && parsed_params.value().is_object()) {
                    params_val = std::move(parsed_params).value();
                }
            }
            fn.set("parameters", std::move(params_val));
            tools_arr.emplace_back(json::Object{{"type", "function"}, {"function", std::move(fn)}});
        }
        if (!tools_arr.empty()) {
            body.set("tools", std::move(tools_arr));
        }
    }
    return body;
}

// ---------------------------------------------------------------------------
// StreamDecoder

StreamDecoder::StreamDecoder(StreamKind kind, ChunkCallback on_chunk, Clock::time_point start,
                             std::size_t max_output_bytes, bool retain_text)
    : kind_(kind),
      on_chunk_(std::move(on_chunk)),
      start_(start),
      max_output_bytes_(max_output_bytes),
      retain_text_(retain_text) {}

bool StreamDecoder::feed(std::string_view bytes) {
    if (!error_.ok()) {
        return false;
    }
    // One NDJSON chunk is small; the largest legitimate line is the final
    // /api/generate chunk carrying the deprecated "context" token array
    // (~7 bytes per token, so ~1 MiB at 128k context). 4 MiB leaves headroom
    // while bounding memory and parse time for a misbehaving server.
    constexpr std::size_t kMaxLine = kMaxNdjsonLineBytes;
    while (!bytes.empty()) {
        const auto nl = bytes.find('\n');
        if (nl == std::string_view::npos) {
            if (buffer_.size() + bytes.size() > kMaxLine) {
                error_ = Status(ErrorCode::protocol_error, "ollama: NDJSON line exceeds 4 MiB");
                return false;
            }
            buffer_.append(bytes);
            return true;
        }
        if (buffer_.size() + nl > kMaxLine) {
            error_ = Status(ErrorCode::protocol_error, "ollama: NDJSON line exceeds 4 MiB");
            return false;
        }
        bool keep_going;
        if (buffer_.empty()) {
            keep_going = on_line(bytes.substr(0, nl));
        } else {
            buffer_.append(bytes.substr(0, nl));
            std::string line;
            line.swap(buffer_);
            keep_going = on_line(line);
        }
        if (!keep_going) {
            return false;
        }
        bytes.remove_prefix(nl + 1);
    }
    return true;
}

bool StreamDecoder::on_line(std::string_view line) {
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
        line.remove_suffix(1);
    }
    while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) {
        line.remove_prefix(1);
    }
    if (line.empty()) {
        return true;
    }
    auto parsed = json::parse(line);
    if (!parsed.ok() || !parsed.value().is_object()) {
        error_ = Status(ErrorCode::protocol_error, "ollama: malformed NDJSON line");
        return false;
    }
    const json::Value& j = parsed.value();
    if (const json::Value* e = j.find("error"); e != nullptr && !e->is_null()) {
        error_ = Status(ErrorCode::backend_error, "ollama: " + (e->is_string() ? e->as_string() : e->dump()));
        return false;
    }
    StreamChunk c;
    c.raw = &j;
    if (kind_ == StreamKind::generate) {
        c.content = str_view(j, "response");
        c.thinking = str_view(j, "thinking");
    } else if (const json::Value* m = j.find("message"); m != nullptr && m->is_object()) {
        c.content = str_view(*m, "content");
        c.thinking = str_view(*m, "thinking");
        if (const json::Value* tcs = m->find("tool_calls"); tcs != nullptr && tcs->is_array()) {
            for (const auto& item : tcs->as_array()) {
                if (!item.is_object()) {
                    continue;
                }
                const json::Value* fn = item.find("function");
                if (fn == nullptr || !fn->is_object()) {
                    continue;
                }
                const std::string name = str_field(*fn, "name");
                if (name.empty()) {
                    continue;
                }
                ToolCallDelta delta;
                if (const json::Value* idx_v = fn->find("index");
                    idx_v != nullptr && idx_v->is_integer() && idx_v->as_int() >= 0 && idx_v->as_int() < 64) {
                    delta.index = static_cast<std::uint32_t>(idx_v->as_int());
                    next_tool_call_index_ = std::max(next_tool_call_index_, delta.index + 1);
                } else if (const json::Value* idx_v2 = item.find("index");
                           idx_v2 != nullptr && idx_v2->is_integer() && idx_v2->as_int() >= 0 &&
                           idx_v2->as_int() < 64) {
                    delta.index = static_cast<std::uint32_t>(idx_v2->as_int());
                    next_tool_call_index_ = std::max(next_tool_call_index_, delta.index + 1);
                } else {
                    delta.index = next_tool_call_index_++;
                }
                delta.id = str_field(item, "id");
                delta.name = name;
                if (const json::Value* args = fn->find("arguments"); args != nullptr && !args->is_null()) {
                    delta.arguments_delta = args->is_string() ? args->as_string() : args->dump();
                } else {
                    delta.arguments_delta = "{}";
                }
                c.tool_calls.push_back(std::move(delta));
            }
        }
    }
    if (const json::Value* d = j.find("done"); d != nullptr && d->is_bool()) {
        c.done = d->as_bool();
    }
    c.done_reason = str_view(j, "done_reason");
    std::size_t chunk_bytes = c.content.size() + c.thinking.size();
    for (const auto& tc : c.tool_calls) {
        chunk_bytes += tc.id.size() + tc.name.size() + tc.arguments_delta.size();
    }
    if (max_output_bytes_ > 0 &&
        (chunk_bytes > max_output_bytes_ || output_bytes_ > max_output_bytes_ - chunk_bytes)) {
        error_ = Status(ErrorCode::protocol_error, "ollama: stream output exceeds cumulative byte limit");
        return false;
    }
    output_bytes_ += chunk_bytes;
    if (!c.content.empty() || !c.thinking.empty() || !c.tool_calls.empty()) {
        if (result_.timings.ttft_ms < 0) {
            result_.timings.ttft_ms = ms_between(start_, Clock::now());
        }
        ++result_.timings.content_chunks;
    }
    if (!c.tool_calls.empty()) {
        result_.saw_tool_calls = true;
    }
    if (retain_text_) {
        result_.text.append(c.content);
        result_.thinking.append(c.thinking);
        for (const auto& tc : c.tool_calls) {
            result_.tool_calls.push_back(ToolCall{tc.id, tc.name, tc.arguments_delta});
        }
    }
    if (result_.model.empty()) {
        result_.model = str_field(j, "model");
    }
    if (c.done) {
        result_.done = true;
        result_.done_reason = std::string(c.done_reason);
        apply_server_timings(j, result_.timings);
    }
    if (on_chunk_ && !on_chunk_(c)) {
        result_.stopped_by_callback = true;
        return false;
    }
    return true;
}

Status StreamDecoder::finish() {
    if (error_.ok() && !buffer_.empty()) {
        std::string line;
        line.swap(buffer_);
        on_line(line);
    }
    if (!error_.ok()) {
        return error_;
    }
    if (!result_.done && !result_.stopped_by_callback) {
        return {ErrorCode::protocol_error, "ollama: stream ended without a done chunk"};
    }
    return Status::success();
}

// ---------------------------------------------------------------------------
// OllamaClient

OllamaClient::OllamaClient(OllamaConfig config) : config_(std::move(config)) {}

Result<json::Value> OllamaClient::get_json(const std::string& method, const std::string& path,
                                           const std::string& body) const {
    auto req = make_request(config_, method, path, body);
    if (!req.ok()) {
        return req.status();
    }
    req.value().total_timeout = std::min(config_.request_timeout, std::chrono::milliseconds(60000));
    std::string out;
    auto res = net::http_request_buffered(req.value(), out, {}, 64u * 1024u * 1024u);
    if (!res.ok()) {
        return res.status();
    }
    const int status = res.value().status;
    if (status < 200 || status >= 300) {
        return http_status_error(status, out);
    }
    auto parsed = json::parse(out);
    if (!parsed.ok() || !parsed.value().is_object()) {
        return Status(ErrorCode::protocol_error, "ollama: " + path + " did not return a JSON object");
    }
    return std::move(parsed).value();
}

Result<std::string> OllamaClient::version() const {
    auto j = get_json("GET", "/api/version", "");
    if (!j.ok()) {
        return j.status();
    }
    return str_field(j.value(), "version");
}

Result<std::vector<OllamaModelInfo>> OllamaClient::list_models() const {
    auto j = get_json("GET", "/api/tags", "");
    if (!j.ok()) {
        return j.status();
    }
    std::vector<OllamaModelInfo> out;
    const json::Value* models = j.value().find("models");
    if (models == nullptr) {
        return out;
    }
    for (const auto& m : models->as_array()) {
        if (!m.is_object()) {
            continue;
        }
        OllamaModelInfo info;
        info.name = str_field(m, "name");
        if (info.name.empty()) {
            info.name = str_field(m, "model");
        }
        info.digest = str_field(m, "digest");
        info.size_bytes = static_cast<std::uint64_t>(std::max<std::int64_t>(0, int_field(m, "size")));
        info.modified_at = str_field(m, "modified_at");
        if (const json::Value* d = m.find("details"); d != nullptr) {
            info.format = str_field(*d, "format");
            info.family = str_field(*d, "family");
            info.parameter_size = str_field(*d, "parameter_size");
            info.quantization_level = str_field(*d, "quantization_level");
        }
        out.push_back(std::move(info));
    }
    return out;
}

Result<std::vector<RunningModel>> OllamaClient::running_models() const {
    auto j = get_json("GET", "/api/ps", "");
    if (!j.ok()) {
        return j.status();
    }
    std::vector<RunningModel> out;
    if (const json::Value* models = j.value().find("models"); models != nullptr) {
        for (const auto& m : models->as_array()) {
            RunningModel r;
            r.name = str_field(m, "name");
            r.size_bytes = static_cast<std::uint64_t>(std::max<std::int64_t>(0, int_field(m, "size")));
            r.size_vram_bytes = static_cast<std::uint64_t>(std::max<std::int64_t>(0, int_field(m, "size_vram")));
            r.expires_at = str_field(m, "expires_at");
            out.push_back(std::move(r));
        }
    }
    return out;
}

Result<json::Value> OllamaClient::show_model(const std::string& name) const {
    const json::Value body = json::Object{{"model", name}};
    return get_json("POST", "/api/show", body.dump());
}

Result<StreamResult> OllamaClient::generate(const GenerateParams& params, const ChunkCallback& on_chunk,
                                            const CancellationToken& cancel) const {
    return stream(StreamKind::generate, "/api/generate", build_generate_body(params, config_).dump(), on_chunk, cancel,
                  params.retain_text);
}

Result<StreamResult> OllamaClient::chat(const ChatParams& params, const ChunkCallback& on_chunk,
                                        const CancellationToken& cancel) const {
    return stream(StreamKind::chat, "/api/chat", build_chat_body(params, config_).dump(), on_chunk, cancel,
                  params.retain_text);
}

Result<StreamResult> OllamaClient::stream(StreamKind kind, const std::string& path, const std::string& body,
                                          const ChunkCallback& on_chunk, const CancellationToken& cancel,
                                          bool retain_text) const {
    if (cancel.cancelled()) {
        return Status(ErrorCode::cancelled, "ollama: cancelled before start");
    }
    auto req = make_request(config_, "POST", path, body);
    if (!req.ok()) {
        return req.status();
    }
    int http_status = 0;
    req.value().on_status = [&http_status](int s) { http_status = s; };

    const auto start = Clock::now();
    StreamDecoder decoder(kind, on_chunk, start, config_.max_stream_output_bytes, retain_text);
    std::string error_body;
    auto res = net::http_request(
        req.value(),
        [&](std::string_view data) {
            auto& t = decoder.result().timings;
            if (t.ttfb_ms < 0) {
                t.ttfb_ms = ms_between(start, Clock::now());
            }
            if (http_status < 200 || http_status >= 300) {
                if (error_body.size() < 8192) {
                    error_body.append(data.substr(0, 8192 - error_body.size()));
                }
                return true;
            }
            return decoder.feed(data);
        },
        cancel);
    decoder.result().timings.wall_ms = ms_between(start, Clock::now());
    decoder.result().http_status = http_status;

    if (cancel.cancelled()) {
        return Status(ErrorCode::cancelled, "ollama: request cancelled");
    }
    if (!res.ok()) {
        return res.status();
    }
    if (http_status < 200 || http_status >= 300) {
        return http_status_error(http_status, error_body);
    }
    if (Status st = decoder.finish(); !st.ok()) {
        return st;
    }
    return std::move(decoder.result());
}

}  // namespace sonder::inference::ollama
