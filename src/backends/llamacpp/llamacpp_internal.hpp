// Internal helpers of the llama.cpp module adapter (not installed; exposed
// for unit tests only).
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "chat_plan.hpp"
#include "sonder/backends/llamacpp/chat_format.h"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "sonder/inference/backend.hpp"
#include "sonder/inference/backends/llamacpp.hpp"
#include "sonder/inference/device.hpp"
#include "sonder/inference/json.hpp"
#include "sonder/inference/sampling.hpp"

namespace sonder::inference::llamacpp_detail {

// UTF-8 std::string <-> std::filesystem::path without the C++20-deprecated
// u8path() and without std::u8string leaking into callers.
inline std::filesystem::path PathFromUtf8(const std::string& s) {
    return std::filesystem::path(std::u8string(s.begin(), s.end()));
}
inline std::string PathToUtf8(const std::filesystem::path& p) {
    const std::u8string u = p.u8string();
    return std::string(u.begin(), u.end());
}

// Maps the llama.cpp wrapper's error code onto the core error code. kOverloaded (pending-queue
// admission bound) is the retryable `unavailable`, not a backend fault.
ErrorCode MapLlamaCppErrorCode(sonder::backends::llamacpp::ErrorCode code);

// Maps SamplingConfig onto the wrapper's sampler parameters.
inline sonder::backends::llamacpp::SamplingParams ToLlamaSampling(const SamplingConfig& c) {
    namespace lc = sonder::backends::llamacpp;
    lc::SamplingParams p;
    p.temperature = c.temperature;
    p.top_k = c.top_k;
    p.top_p = c.top_p;
    p.min_p = c.min_p;
    // When explicit_only is set (HTTP OpenAI requests), leave repeat_penalty disabled (1.0)
    // unless the caller explicitly asked for it — matching OpenAI / llama-server defaults
    // and allowing pure GPU backend sampling on greedy/top-p requests.
    p.repeat_penalty = (c.explicit_only && !c.is_explicit(SamplingConfig::kRepeatPenalty)) ? 1.0F : c.repeat_penalty;
    p.repeat_last_n = c.repeat_last_n;
    p.presence_penalty = c.presence_penalty;
    p.frequency_penalty = c.frequency_penalty;
    p.typical_p = c.typical_p;
    p.logit_bias.reserve(c.logit_bias.size());
    for (const auto& b : c.logit_bias) p.logit_bias.emplace_back(b.token, b.bias);
    p.compute_logprobs = c.logprobs;
    p.top_logprobs = c.top_logprobs;
    if (c.seed.has_value()) {
        // llama.cpp seeds are 32-bit and 0xFFFFFFFF means "random": fold the
        // 64-bit seed and avoid the sentinel so explicit seeds stay reproducible.
        auto folded = static_cast<std::uint32_t>(*c.seed ^ (*c.seed >> 32));
        p.seed = folded == 0xFFFFFFFFU ? 0xFFFFFFFEU : folded;
    } else {
        p.seed = 0xFFFFFFFFU;
    }
    return p;
}

// Holds back text that could be the start of a stop sequence and reports a
// full match. Stop text itself is never emitted (matches Ollama/OpenAI).
class StopSequenceFilter {
public:
    explicit StopSequenceFilter(std::vector<std::string> stops) : stops_(std::move(stops)) {}

    // Appends text; returns the text now safe to emit. Sets matched() on a hit.
    std::string Push(std::string_view text) {
        if (matched_) return {};
        held_.append(text);
        if (stops_.empty()) return std::exchange(held_, {});
        std::size_t cut = std::string::npos;
        const std::string* matched = nullptr;
        for (const auto& s : stops_) {
            if (s.empty()) continue;
            const std::size_t at = held_.find(s);
            if (at != std::string::npos &&
                (at < cut || (at == cut && matched && s.size() > matched->size()))) {
                cut = at;
                matched = &s;
            }
        }
        if (cut != std::string::npos) {
            matched_ = true;
            matched_index_ = matched ? std::optional<std::string>(*matched) : std::nullopt;
            std::string out = held_.substr(0, cut);
            held_.clear();
            return out;
        }
        // Keep the longest suffix that is a proper prefix of some stop string.
        std::size_t keep = 0;
        for (const auto& s : stops_) {
            if (s.empty()) continue;
            const std::size_t limit = std::min(held_.size(), s.size() - 1);
            for (std::size_t k = limit; k > keep; --k) {
                if (std::string_view(held_).substr(held_.size() - k) == std::string_view(s).substr(0, k)) {
                    keep = k;
                    break;
                }
            }
        }
        std::string out = held_.substr(0, held_.size() - keep);
        held_.erase(0, held_.size() - keep);
        return out;
    }
    std::string Flush() { return matched_ ? std::string() : std::exchange(held_, {}); }
    [[nodiscard]] const std::string& held() const noexcept { return held_; }
    void RestoreState(std::string held, bool matched = false) {
        held_ = std::move(held);
        matched_ = matched;
    }
    [[nodiscard]] bool matched() const noexcept { return matched_; }
    [[nodiscard]] const std::optional<std::string>& matched_stop() const noexcept { return matched_index_; }

private:
    std::vector<std::string> stops_;
    std::string held_;
    bool matched_ = false;
    std::optional<std::string> matched_index_;
};

// Result of one incremental step of ThinkingStreamSplitter.
struct ThinkingSplitResult {
    std::string text;
    std::string reasoning;
};

// Streaming splitter that routes text inside <think>...</think> tags to
// `reasoning` and visible output outside tags to `text`. Safely buffers
// partial tag prefixes across arbitrary token chunk boundaries.
class ThinkingStreamSplitter {
public:
    ThinkingStreamSplitter() = default;
    // `start_in_thinking` begins inside an already-open <think> block (the rendered
    // generation prompt ended with an unclosed <think>).
    explicit ThinkingStreamSplitter(bool start_in_thinking) noexcept : in_thinking_(start_in_thinking) {}

    ThinkingSplitResult Push(std::string_view chunk) {
        ThinkingSplitResult out;
        pending_.append(chunk);
        while (!pending_.empty()) {
            if (!in_thinking_) {
                const std::size_t pos = pending_.find(kOpenTag);
                if (pos != std::string::npos) {
                    out.text.append(pending_, 0, pos);
                    pending_.erase(0, pos + kOpenTag.size());
                    in_thinking_ = true;
                    continue;
                }
                const std::size_t keep = TrailingPrefixLength(pending_, kOpenTag);
                const std::size_t emit = pending_.size() - keep;
                if (emit > 0) {
                    out.text.append(pending_, 0, emit);
                    pending_.erase(0, emit);
                }
                break;
            }
            const std::size_t pos = pending_.find(kCloseTag);
            if (pos != std::string::npos) {
                out.reasoning.append(pending_, 0, pos);
                pending_.erase(0, pos + kCloseTag.size());
                in_thinking_ = false;
                continue;
            }
            const std::size_t keep = TrailingPrefixLength(pending_, kCloseTag);
            const std::size_t emit = pending_.size() - keep;
            if (emit > 0) {
                out.reasoning.append(pending_, 0, emit);
                pending_.erase(0, emit);
            }
            break;
        }
        return out;
    }

    ThinkingSplitResult Flush() {
        ThinkingSplitResult out;
        if (!pending_.empty()) {
            if (in_thinking_) {
                out.reasoning = std::exchange(pending_, {});
            } else {
                out.text = std::exchange(pending_, {});
            }
        }
        return out;
    }

    [[nodiscard]] bool in_thinking() const noexcept { return in_thinking_; }
    [[nodiscard]] std::size_t pending() const noexcept { return pending_.size(); }

private:
    static constexpr std::string_view kOpenTag = "<think>";
    static constexpr std::string_view kCloseTag = "</think>";

    static std::size_t TrailingPrefixLength(std::string_view s, std::string_view tag) noexcept {
        const std::size_t limit = std::min(s.size(), tag.size() - 1);
        for (std::size_t k = limit; k > 0; --k) {
            if (s.substr(s.size() - k) == tag.substr(0, k)) return k;
        }
        return 0;
    }

    std::string pending_;
    bool in_thinking_ = false;
};

// True when the trailing trusted (parse_special) run of the prompt ends inside an
// unclosed <think> block, so the model's first output is reasoning and the
// splitter must start in thinking mode. On the legacy llama_chat_apply_template
// path only a template whose generation prompt ends in an open <think> (the
// built-in bailing-think renderer) triggers this. The ChatML renderer (Qwen3.5)
// ends in `<|im_start|>assistant\n` and the DeepSeek-3 renderer (R1-Distill) ends
// in the Assistant token, neither writes <think>, so a bare leading </think> from
// those models still leaks into content until Jinja/common_chat rendering lands.
inline bool PromptEndsInsideThink(const std::vector<ChatPromptSegment>& segments) {
    std::string trailing;
    std::size_t idx = segments.size();
    while (idx > 0 && segments[idx - 1].parse_special) {
        --idx;
    }
    for (std::size_t i = idx; i < segments.size(); ++i) {
        trailing.append(segments[i].text);
    }
    static constexpr std::string_view kOpen = "<think>";
    static constexpr std::string_view kClose = "</think>";
    const std::size_t open = trailing.rfind(kOpen);
    if (open == std::string::npos) return false;
    return trailing.find(kClose, open) == std::string::npos;
}

// When thinking is explicitly disabled on Qwen3/ChatML-style templates ending
// in `<|im_start|>assistant\n` (and not already containing `<think>`), appends
// `<think>\n\n</think>\n\n` as a parse_special=true scaffolding segment so the
// model skips its reasoning block cleanly (matching Prism's reasoning = off).
inline bool ApplyNoThinkScaffolding(std::vector<ChatPromptSegment>& segments, bool enable_thinking) {
    if (enable_thinking || segments.empty()) return false;
    static constexpr std::string_view kAssistantCue = "<|im_start|>assistant\n";
    std::string trailing;
    std::size_t idx = segments.size();
    while (idx > 0 && segments[idx - 1].parse_special) {
        --idx;
    }
    for (std::size_t i = idx; i < segments.size(); ++i) {
        trailing.append(segments[i].text);
    }
    if (trailing.size() < kAssistantCue.size()) return false;
    if (std::string_view(trailing).substr(trailing.size() - kAssistantCue.size()) != kAssistantCue) {
        return false;
    }
    if (trailing.find("<think>") != std::string::npos) return false;
    segments.push_back(ChatPromptSegment{"<think>\n\n</think>\n\n", /*parse_special=*/true});
    return true;
}

// Serializes an assistant tool call as `<tool_call>{...}</tool_call>`, preserving
// optional call id and safely encoding non-JSON arguments instead of corrupting
// template structure.
inline std::string FormatLlamaCppToolCallMarkup(const ToolCall& tc) {
    json::Object obj;
    if (!tc.id.empty()) {
        obj.set("id", tc.id);
    }
    obj.set("name", tc.name);
    json::Value args_val = json::Object{};
    if (!tc.arguments_json.empty()) {
        auto parsed = json::parse(tc.arguments_json);
        if (parsed.ok() && (parsed.value().is_object() || parsed.value().is_array())) {
            args_val = std::move(parsed).value();
        } else {
            args_val = tc.arguments_json;
        }
    }
    obj.set("arguments", std::move(args_val));
    return "<tool_call>" + json::Value(std::move(obj)).dump() + "</tool_call>";
}

// Formats a `tool` role message so `tool_call_id` and `name` correlation survive
// llama_chat_apply_template() (which only accepts `(role, content)`). Plain tool
// turns without correlation metadata keep raw content unless `wrap_plain_content`
// is set (e.g. when coercing `tool` -> `user` for templates that drop `tool`).
inline std::string FormatLlamaCppToolResultContent(const ChatMessage& m, bool wrap_plain_content = false) {
    const bool has_call_id = m.tool_call_id.has_value() && !m.tool_call_id->empty();
    const bool has_name = m.name.has_value() && !m.name->empty();
    if (!has_call_id && !has_name && !wrap_plain_content) {
        return m.content;
    }
    json::Object obj;
    if (has_call_id) {
        obj.set("tool_call_id", *m.tool_call_id);
    }
    if (has_name) {
        obj.set("name", *m.name);
    }
    obj.set("content", m.content);
    return "<tool_response>" + json::Value(std::move(obj)).dump() + "</tool_response>";
}

// Normalizes assistant `tool_calls` and `tool` result correlation fields into
// G0028-safe `ChatMessage::content` text before template rendering. When
// `coerce_tool_role_to_user` is true, `role == "tool"` messages are mapped to
// `"user"` `<tool_response>` turns for templates whose llama_chat_apply_template()
// branch skips `tool` roles.
inline std::vector<ChatMessage> NormalizeChatMessagesForLlamaCpp(const std::vector<ChatMessage>& messages,
                                                                 bool coerce_tool_role_to_user = false) {
    std::vector<ChatMessage> out = messages;
    for (auto& m : out) {
        if (m.role == "assistant" && !m.tool_calls.empty()) {
            std::string tool_text;
            for (const auto& tc : m.tool_calls) {
                if (!tool_text.empty()) tool_text.push_back('\n');
                tool_text += FormatLlamaCppToolCallMarkup(tc);
            }
            if (!m.content.empty()) {
                m.content += "\n" + tool_text;
            } else {
                m.content = std::move(tool_text);
            }
        } else if (m.role == "tool") {
            m.content = FormatLlamaCppToolResultContent(m, coerce_tool_role_to_user);
            if (coerce_tool_role_to_user) {
                m.role = "user";
            }
        }
    }
    return out;
}

inline std::string LowerAscii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char ch : s) {
        if (ch >= 'A' && ch <= 'Z') {
            out.push_back(static_cast<char>(ch - 'A' + 'a'));
        } else {
            out.push_back(static_cast<char>(ch));
        }
    }
    return out;
}

inline GpuVendor InferGgmlDeviceVendor(const sonder::backends::llamacpp::DeviceInfo& d) {
    const std::string name = LowerAscii(d.name);
    const std::string desc = LowerAscii(d.description);
    if (name.rfind("cuda", 0) == 0 || desc.find("nvidia") != std::string::npos ||
        desc.find("geforce") != std::string::npos || desc.find("rtx") != std::string::npos ||
        desc.find("quadro") != std::string::npos || desc.find("tesla") != std::string::npos) {
        return GpuVendor::nvidia;
    }
    if (name.rfind("rocm", 0) == 0 || name.rfind("hip", 0) == 0 || desc.find("amd") != std::string::npos ||
        desc.find("radeon") != std::string::npos) {
        return GpuVendor::amd;
    }
    if (name.rfind("sycl", 0) == 0 || desc.find("intel") != std::string::npos ||
        desc.find("arc") != std::string::npos) {
        return GpuVendor::intel;
    }
    if (name.rfind("metal", 0) == 0 || desc.find("apple") != std::string::npos) {
        return GpuVendor::apple;
    }
    return GpuVendor::unknown;
}

// Pins `gpu:<index>` requests onto the matching discrete llama.cpp GPU device
// when the caller did not pass explicit ggml device names (prevents silent
// fallback to GPU 0, unintended layer splitting across discrete + integrated
// GPUs, duplicate CUDA0/Vulkan0 counting, or cross-vendor ordinal mismatch).
// Integrated GPUs are never counted by `gpu:<index>`; use an explicit `devices`
// allowlist to place a model onto an integrated GPU.
inline Status ResolveGpuDevicePin(std::string_view device_id,
                                  const std::vector<sonder::backends::llamacpp::DeviceInfo>& available_devices,
                                  std::vector<std::string>& out_devices, std::int32_t& out_main_gpu,
                                  const std::vector<float>& tensor_split = {},
                                  const std::vector<GpuDeviceInfo>& os_gpus = {},
                                  std::string* out_os_gpu_id = nullptr) {
    // `out_os_gpu_id`, when given, is set to the matched OS adapter's GpuDeviceInfo::id (the health
    // `gpus[].id`, which counts integrated GPUs too) only when this call pinned a device through
    // `os_gpus`. It stays empty for an allowlist (nothing is pinned), a tensor split, or a pin made
    // without the OS inventory.
    namespace lc = sonder::backends::llamacpp;
    if (out_os_gpu_id != nullptr) out_os_gpu_id->clear();
    if (!out_devices.empty()) return Status::success();
    if (device_id.rfind("gpu:", 0) != 0) {
        if (!tensor_split.empty() && device_id.rfind("gpu", 0) == 0) {
            lc::DeviceSelection auto_sel;
            if (!lc::SelectDevices(available_devices, {}, tensor_split, 0, &auto_sel).ok() || auto_sel.names.empty()) {
                return Status(ErrorCode::invalid_argument,
                              "tensor_split requires at least one discrete GPU when no device allowlist is set");
            }
        }
        return Status::success();
    }
    const std::string_view suffix = device_id.substr(4);
    if (suffix.empty()) {
        return Status(ErrorCode::invalid_argument, "invalid gpu device id: " + std::string(device_id));
    }
    std::size_t idx = 0;
    for (char ch : suffix) {
        if (ch < '0' || ch > '9') {
            return Status(ErrorCode::invalid_argument, "invalid gpu device index in: " + std::string(device_id));
        }
        if (idx > 1000) {
            return Status(ErrorCode::not_found, "gpu device index out of range: " + std::string(device_id));
        }
        idx = idx * 10 + static_cast<std::size_t>(ch - '0');
    }

    // Auto-select de-duplicated discrete GPUs only (never integrated GPUs, and
    // collapsing CUDA0 + Vulkan0 views of the same physical card).
    lc::DeviceSelection auto_sel;
    (void)lc::SelectDevices(available_devices, {}, &auto_sel);
    std::vector<const lc::DeviceInfo*> gpus;
    gpus.reserve(auto_sel.names.size());
    for (const std::string& name : auto_sel.names) {
        const auto it = std::find_if(available_devices.begin(), available_devices.end(),
                                     [&](const lc::DeviceInfo& d) { return d.name == name; });
        if (it != available_devices.end()) gpus.push_back(&*it);
    }

    if (!tensor_split.empty()) {
        if (gpus.empty()) {
            return Status(ErrorCode::invalid_argument,
                          "tensor_split requires at least one discrete GPU when no device allowlist is set");
        }
        return Status::success();
    }

    if (gpus.empty()) {
        return Status(ErrorCode::not_found,
                      "requested device '" + std::string(device_id) +
                          "' has no available discrete llama.cpp GPU (integrated GPUs require an explicit devices "
                          "allowlist)");
    }

    // When OS GPU inventory is supplied, filter to discrete OS GPUs (excluding
    // integrated UMA adapters) and match `gpu:<idx>` against the de-duplicated
    // discrete GGML devices by PCI bus id, adapter name, or intra-vendor ordinal.
    if (!os_gpus.empty()) {
        std::vector<const GpuDeviceInfo*> os_discrete;
        os_discrete.reserve(os_gpus.size());
        for (const auto& g : os_gpus) {
            if (!g.is_integrated_uma) os_discrete.push_back(&g);
        }
        if (idx >= os_discrete.size()) {
            return Status(ErrorCode::not_found, "requested device '" + std::string(device_id) +
                                                    "' exceeds detected discrete OS GPU count (" +
                                                    std::to_string(os_discrete.size()) + ")");
        }
        const GpuDeviceInfo& target = *os_discrete[idx];
        const std::string target_bus = lc::NormalizePciBusId(target.pci_bus_id);
        if (!target_bus.empty()) {
            for (const auto* g : gpus) {
                if (!g->device_id.empty() && lc::NormalizePciBusId(g->device_id) == target_bus) {
                    out_devices = {g->name};
                    out_main_gpu = 0;
                    if (out_os_gpu_id != nullptr) *out_os_gpu_id = target.id;
                    return Status::success();
                }
            }
        }
        const std::string target_name = LowerAscii(target.name);
        std::size_t vendor_ordinal = 0;
        for (std::size_t i = 0; i < idx; ++i) {
            if (os_discrete[i]->vendor == target.vendor) ++vendor_ordinal;
        }
        std::vector<const lc::DeviceInfo*> same_vendor;
        std::vector<const lc::DeviceInfo*> name_matches;
        for (const auto* g : gpus) {
            const GpuVendor gv = InferGgmlDeviceVendor(*g);
            if (target.vendor != GpuVendor::unknown && gv == target.vendor) {
                same_vendor.push_back(g);
            }
            const std::string gd = LowerAscii(g->description);
            if (!target_name.empty() && !gd.empty() &&
                (gd.find(target_name) != std::string::npos || target_name.find(gd) != std::string::npos)) {
                name_matches.push_back(g);
            }
        }
        if (name_matches.size() == 1) {
            out_devices = {name_matches[0]->name};
            out_main_gpu = 0;
            if (out_os_gpu_id != nullptr) *out_os_gpu_id = target.id;
            return Status::success();
        }
        if (!same_vendor.empty() && vendor_ordinal < same_vendor.size()) {
            out_devices = {same_vendor[vendor_ordinal]->name};
            out_main_gpu = 0;
            if (out_os_gpu_id != nullptr) *out_os_gpu_id = target.id;
            return Status::success();
        }
        return Status(ErrorCode::not_found,
                      "requested device '" + std::string(device_id) + "' (" + target.name +
                          ") has no matching compiled llama.cpp GPU backend device; specify an explicit "
                          "backend device name such as CUDA0, ROCm0, or Vulkan0");
    }

    if (idx >= gpus.size()) {
        return Status(ErrorCode::not_found, "requested device '" + std::string(device_id) +
                                                "' exceeds available discrete llama.cpp GPU count (" +
                                                std::to_string(gpus.size()) + ")");
    }
    out_devices = {gpus[idx]->name};
    out_main_gpu = 0;
    return Status::success();
}

// Classification of the ggml device names llama.cpp was given, against the device inventory.
struct EffectiveDeviceClass {
    std::size_t gpu_count = 0;  // devices of kind kGpu or kIntegratedGpu
    bool has_cpu = false;       // the CPU device is in the list
};

// Names match the inventory case-insensitively (as ggml does). A name that is not in the inventory
// and any other kind (accelerator, other) is neither a GPU nor the CPU.
inline EffectiveDeviceClass ClassifyEffectiveDevices(
    const std::vector<std::string>& names, const std::vector<sonder::backends::llamacpp::DeviceInfo>& inventory) {
    namespace lc = sonder::backends::llamacpp;
    EffectiveDeviceClass out;
    for (const std::string& name : names) {
        const auto it = std::find_if(inventory.begin(), inventory.end(), [&](const lc::DeviceInfo& d) {
            return LowerAscii(d.name) == LowerAscii(name);
        });
        if (it == inventory.end()) continue;
        if (it->kind == lc::DeviceKind::kGpu || it->kind == lc::DeviceKind::kIntegratedGpu) {
            ++out.gpu_count;
        } else if (it->kind == lc::DeviceKind::kCpu) {
            out.has_cpu = true;
        }
    }
    return out;
}

// Inputs of the GPU offload summary a loaded llamacpp model reports (telemetry and health).
struct LlamaCppOffloadInputs {
    std::int32_t n_layer = 0;         // llama_model_n_layer (blocks without the NextN/MTP blocks)
    std::int32_t n_layer_nextn = 0;   // llama_model_n_layer_nextn (0 when the tree lacks it)
    std::int32_t n_gpu_layers = 0;    // as passed to llama.cpp (after ResolveGpuLayers)
    // Devices llama.cpp was actually given that can hold layers on a GPU (GPU or integrated GPU
    // only; an accelerator such as BLAS or AMX works with the CPU backend and is not a GPU).
    // A CPU-only selection, or a list with only the CPU entry, is 0.
    std::size_t gpu_device_count = 0;
    // The selection also holds the CPU device. llama.cpp splits layers over every device it is
    // given, so beside a GPU the GPU layer count is an upper bound.
    bool cpu_device_present = false;
    sonder::backends::llamacpp::SplitMode split_mode = sonder::backends::llamacpp::SplitMode::kLayer;
    // Health `gpus[].id` of the OS adapter a `gpu:N` request was pinned to (see ResolveGpuDevicePin);
    // empty when nothing was pinned or the adapter could not be identified.
    std::string pinned_os_gpu_id;
    bool tensor_overrides = false;    // per-tensor overrides configured
    bool moe_host_cache = false;      // MoE host cache configured (moe_cache_mib > 0)
};

// Builds the "requested" offload summary. llama.cpp places layers over n_layer_all = n_layer +
// n_layer_nextn (the GGUF block_count), with the output layer at index n_layer_all. With no GPU
// device in the selection every layer stays on the CPU whatever n_gpu_layers says.
inline ModelOffloadSummary BuildLlamaCppOffloadSummary(const LlamaCppOffloadInputs& in) {
    const std::int32_t nextn = in.n_layer_nextn < 0 ? 0 : in.n_layer_nextn;
    const std::int32_t n_layer = in.n_layer < 0 ? 0 : in.n_layer;
    const bool gpu_active = in.n_gpu_layers != 0 && in.gpu_device_count > 0;
    ModelOffloadSummary s = compute_requested_offload(in.n_gpu_layers, n_layer + nextn, gpu_active);
    s.nextn_layers = nextn;
    s.source = OffloadSource::requested;
    // The flag means "the per-layer split is approximate": overrides, the MoE host cache, or the CPU
    // sharing the split with a GPU.
    s.tensor_overrides = in.tensor_overrides || in.moe_host_cache || (gpu_active && in.cpu_device_present);
    if (gpu_active) {
        s.split_mode = std::string(sonder::backends::llamacpp::ToString(in.split_mode));
        // Health ids are reported only when the request pinned exactly one adapter that was identified.
        if (in.gpu_device_count == 1u && !in.pinned_os_gpu_id.empty()) {
            s.devices.push_back(in.pinned_os_gpu_id);
            if (in.split_mode == sonder::backends::llamacpp::SplitMode::kNone) s.main_gpu = in.pinned_os_gpu_id;
        }
    }
    return s;
}

// One snapshot from the in-process GPU memory probe used by LlamaCppCoreBackend.
struct ProcessGpuMemoryReading {
    std::string probe;   // e.g. "pdh", "amdgpu-fdinfo", "nvml", "ggml", "none"
    std::string status;  // "ok", "unsupported", or "error"
    std::string error;
    std::uint64_t dedicated_bytes = 0;
    std::uint64_t shared_bytes = 0;
};

using ProcessGpuMemoryProbe = std::function<ProcessGpuMemoryReading()>;

// Aggregates GGML GPU device memory usage as a cross-platform fallback when
// OS per-process GPU memory counters are unavailable.
ProcessGpuMemoryReading SummarizeGgmlDeviceMemory(
    const std::vector<sonder::backends::llamacpp::DeviceInfo>& devices,
    const std::vector<std::string>& configured_devices);

// Returns true when any active GGML GPU target is an integrated UMA device
// (shared/GTT allocations are expected rather than a PCIe VRAM spill).
bool HasIntegratedUmaTarget(
    const std::vector<sonder::backends::llamacpp::DeviceInfo>& devices,
    const std::vector<std::string>& configured_devices);

// Populates Sonder GenerateStats from a llama.cpp GenerateResult, keeping
// total prompt tokens (`stats.prompt_tokens = evaluated + cached`), cached
// tokens (`stats.cached_tokens = cached`), and uncached evaluated prompt tokens
// (`stats.backend_timings->prompt_n = evaluated`) strictly separated.
void PopulateGenerateStats(const sonder::backends::llamacpp::GenerateResult& result,
                           std::size_t restore_tokens, std::uint64_t load_ns,
                           GenerateStats& stats) noexcept;

struct DirectChatPromptPlan {
    Status status = Status::success();
    bool template_unsupported = false;
    std::vector<ChatPromptSegment> segments;
    std::vector<std::vector<std::uint8_t>> media_blobs;
    std::vector<sonder::backends::llamacpp::GenerateRequest::MediaPromptPart> media_prompt_parts;
};

// Media attachments of one request, each replaced in the message text by a unique sentinel tag
// (`<prefix>_<blob index>_END`). Shared by the legacy and the template-native render: both keep
// message text in parse_special=false segments, where BuildChatMediaPromptParts finds the tags.
struct ChatMediaSentinels {
    std::vector<std::vector<std::uint8_t>> blobs;
    std::vector<std::pair<std::string, std::size_t>> tags;  // (sentinel text, index into blobs)
};

// A sentinel prefix that occurs in no role, text, id, name, reasoning_content, tool-call,
// tool definition, or extra rendered field. Factored with an explicit seed for unit tests.
inline std::string ChooseChatMediaSentinelPrefixWithSeed(const std::vector<ChatMessage>& messages,
                                                         const std::vector<ToolDefinition>& tools,
                                                         std::uint64_t seed_lo, std::uint64_t seed_hi,
                                                         std::string_view extra_text = {}) {
    std::uint64_t lo = seed_lo;
    std::uint64_t hi = seed_hi;
    auto next_media_prefix = [&]() {
        char buf[48];
        std::snprintf(buf, sizeof(buf), "SNDRMM%016llx%016llxM",
                      static_cast<unsigned long long>(hi), static_cast<unsigned long long>(lo));
        lo = lo * 6364136223846793005ULL + 1442695040888963407ULL;
        hi = hi * 2862933555777941757ULL + 3037000493ULL;
        return std::string(buf);
    };
    std::string sentinel_prefix = next_media_prefix();
    auto prefix_collides = [&](std::string_view pfx) {
        if (!extra_text.empty() && extra_text.find(pfx) != std::string::npos) return true;
        for (const auto& m : messages) {
            if (m.content.find(pfx) != std::string::npos || m.role.find(pfx) != std::string::npos) return true;
            if (m.tool_call_id && m.tool_call_id->find(pfx) != std::string::npos) return true;
            if (m.name && m.name->find(pfx) != std::string::npos) return true;
            if (m.reasoning_content && m.reasoning_content->find(pfx) != std::string::npos) return true;
            for (const auto& part : m.parts) {
                if (const auto* tp = std::get_if<TextContentPart>(&part)) {
                    if (tp->text.find(pfx) != std::string::npos) return true;
                }
            }
            for (const auto& tc : m.tool_calls) {
                if (tc.id.find(pfx) != std::string::npos || tc.name.find(pfx) != std::string::npos ||
                    tc.arguments_json.find(pfx) != std::string::npos) {
                    return true;
                }
            }
        }
        for (const auto& t : tools) {
            if (t.name.find(pfx) != std::string::npos || t.description.find(pfx) != std::string::npos ||
                t.parameters_json.find(pfx) != std::string::npos) {
                return true;
            }
        }
        return false;
    };
    while (prefix_collides(sentinel_prefix)) {
        sentinel_prefix = next_media_prefix();
    }
    return sentinel_prefix;
}

// Unpredictable (OS-entropy seeded) sentinel prefix that collides with no rendered request field.
inline std::string ChooseChatMediaSentinelPrefix(const std::vector<ChatMessage>& messages,
                                                 const std::vector<ToolDefinition>& tools = {},
                                                 std::string_view extra_text = {}) {
    static std::atomic<std::uint64_t> fallback_seq{0};
    std::uint64_t lo = 0;
    std::uint64_t hi = 0;
    try {
        std::random_device rd;
        lo = (static_cast<std::uint64_t>(rd()) << 32u) ^ static_cast<std::uint64_t>(rd());
        hi = (static_cast<std::uint64_t>(rd()) << 32u) ^ static_cast<std::uint64_t>(rd());
    } catch (...) {
        const auto ticks = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        lo = ticks ^ (fallback_seq.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL);
        hi = reinterpret_cast<std::uintptr_t>(&fallback_seq) ^ 0x51a7c9e2f03b8d11ULL;
    }
    return ChooseChatMediaSentinelPrefixWithSeed(messages, tools, lo, hi, extra_text);
}

// Rewrites `m.content` with its media inline: ordered `parts` become their text with each image
// replaced by its sentinel; otherwise legacy `media` sentinels are prepended to the current
// content. A message with neither is left as it is.
inline void InlineChatMessageMedia(ChatMessage& m, std::string_view sentinel_prefix, ChatMediaSentinels& media) {
    if (!m.parts.empty()) {
        std::string combined;
        for (const auto& part : m.parts) {
            if (const auto* tp = std::get_if<TextContentPart>(&part)) {
                combined += tp->text;
            } else if (const auto* ip = std::get_if<ImageContentPart>(&part)) {
                const std::size_t blob_idx = media.blobs.size();
                media.blobs.push_back(ip->media.bytes);
                std::string tag = std::string(sentinel_prefix) + "_" + std::to_string(blob_idx) + "_END";
                media.tags.emplace_back(tag, blob_idx);
                combined += tag;
            }
        }
        m.content = std::move(combined);
    } else if (!m.media.empty()) {
        std::string markers;
        for (const auto& blob : m.media) {
            const std::size_t blob_idx = media.blobs.size();
            media.blobs.push_back(blob.bytes);
            std::string tag = std::string(sentinel_prefix) + "_" + std::to_string(blob_idx) + "_END";
            media.tags.emplace_back(tag, blob_idx);
            markers += tag;
        }
        m.content = markers + m.content;
    }
}

// Structured multimodal prompt parts from rendered segments, preserving each segment's
// parse_special boundary: template text stays parse_special=true, message text stays
// parse_special=false, and sentinel tags (searched for in parse_special=false segments only)
// become explicit bitmap parts, so no marker string is ever parsed out of untrusted text.
inline std::vector<sonder::backends::llamacpp::GenerateRequest::MediaPromptPart> BuildChatMediaPromptParts(
    const std::vector<ChatPromptSegment>& segments, const std::vector<std::pair<std::string, std::size_t>>& tags) {
    namespace lc = sonder::backends::llamacpp;
    std::vector<lc::GenerateRequest::MediaPromptPart> parts;
    for (const auto& seg : segments) {
        if (seg.parse_special) {
            if (!seg.text.empty()) {
                parts.push_back(lc::GenerateRequest::MediaPromptPart{seg.text, /*parse_special=*/true, std::nullopt});
            }
            continue;
        }
        std::size_t cursor = 0;
        while (cursor < seg.text.size()) {
            std::size_t best_pos = std::string::npos;
            std::size_t best_len = 0;
            std::size_t best_blob = 0;
            for (const auto& [tag, bidx] : tags) {
                const std::size_t p = seg.text.find(tag, cursor);
                if (p != std::string::npos && p < best_pos) {
                    best_pos = p;
                    best_len = tag.size();
                    best_blob = bidx;
                }
            }
            if (best_pos == std::string::npos) {
                parts.push_back(
                    lc::GenerateRequest::MediaPromptPart{seg.text.substr(cursor), /*parse_special=*/false, std::nullopt});
                break;
            }
            if (best_pos > cursor) {
                parts.push_back(lc::GenerateRequest::MediaPromptPart{seg.text.substr(cursor, best_pos - cursor),
                                                                     /*parse_special=*/false, std::nullopt});
            }
            parts.push_back(lc::GenerateRequest::MediaPromptPart{{}, /*parse_special=*/false, best_blob});
            cursor = best_pos + best_len;
        }
    }
    return parts;
}

// Normalizes chat messages (ordered `parts`, legacy `media`, assistant `tool_calls`,
// and `tool` result correlation metadata), renders template segments with G0028
// `parse_special` boundaries (with automatic fallback coercing `role == "tool"` onto
// `"user"` `<tool_response>` turns if a built-in template skips `tool` messages),
// applies optional `enable_thinking=false` scaffolding, and builds structured multimodal
// prompt parts matching `EvaluateMultimodalPrompt` execution order.
inline DirectChatPromptPlan BuildDirectChatPromptPlan(
    const ChatRequest& request,
    const std::function<Result<std::string>(const std::vector<sonder::backends::llamacpp::ChatTurn>&, bool)>&
        apply_template) {
    namespace lc = sonder::backends::llamacpp;
    DirectChatPromptPlan plan;
    if (Status st = validate_chat_messages(request.messages); !st.ok()) {
        plan.status = st;
        return plan;
    }

    ChatMediaSentinels media;
    bool has_tool_messages = false;
    bool has_media = false;
    bool needs_normalized = false;
    for (const auto& m : request.messages) {
        if (m.role == "tool") has_tool_messages = true;
        if (count_message_images(m) > 0 || !m.parts.empty()) has_media = true;
        if (count_message_images(m) > 0 || !m.parts.empty() || !m.tool_calls.empty() ||
            (m.role == "tool" &&
             ((m.tool_call_id && !m.tool_call_id->empty()) || (m.name && !m.name->empty())))) {
            needs_normalized = true;
        }
    }

    auto prepare_messages = [&](bool coerce_tool_role_to_user,
                                std::vector<ChatMessage>& normalized_out) -> const std::vector<ChatMessage>* {
        media = ChatMediaSentinels{};
        if (!needs_normalized && !coerce_tool_role_to_user) {
            return &request.messages;
        }
        if (!has_media) {
            normalized_out = NormalizeChatMessagesForLlamaCpp(request.messages, coerce_tool_role_to_user);
            return &normalized_out;
        }
        normalized_out = request.messages;
        const std::string sentinel_prefix = ChooseChatMediaSentinelPrefix(
            normalized_out, request.tools,
            request.thinking.reasoning_effort.value_or(std::string{}));
        for (auto& m : normalized_out) {
            if (m.role == "tool") {
                m.content = FormatLlamaCppToolResultContent(m, coerce_tool_role_to_user);
                if (coerce_tool_role_to_user) {
                    m.role = "user";
                }
            }
            InlineChatMessageMedia(m, sentinel_prefix, media);
            if (m.role == "assistant" && !m.tool_calls.empty()) {
                std::string tool_text;
                for (const auto& tc : m.tool_calls) {
                    if (!tool_text.empty()) tool_text.push_back('\n');
                    tool_text += FormatLlamaCppToolCallMarkup(tc);
                }
                if (!m.content.empty()) {
                    m.content += "\n" + tool_text;
                } else {
                    m.content = std::move(tool_text);
                }
            }
        }
        return &normalized_out;
    };

    std::vector<ChatMessage> normalized_messages;
    const std::vector<ChatMessage>* template_messages =
        prepare_messages(/*coerce_tool_role_to_user=*/false, normalized_messages);
    auto render_cb = [&](const std::vector<ChatMessage>& placeholder_msgs) -> Result<std::string> {
        std::vector<lc::ChatTurn> turns;
        turns.reserve(placeholder_msgs.size());
        for (const auto& m : placeholder_msgs) turns.push_back(lc::ChatTurn{m.role, m.content});
        auto rendered = apply_template ? apply_template(turns, /*add_assistant=*/true)
                                       : Result<std::string>(Status(ErrorCode::invalid_argument,
                                                                    "chat: template callback is empty"));
        if (!rendered.ok()) {
            plan.template_unsupported = true;
            return rendered.status();
        }
        return rendered;
    };
    auto segments = build_chat_template_segments(*template_messages, render_cb);
    if (!segments.ok() && !plan.template_unsupported && has_tool_messages) {
        template_messages = prepare_messages(/*coerce_tool_role_to_user=*/true, normalized_messages);
        segments = build_chat_template_segments(*template_messages, render_cb);
    }
    plan.media_blobs = std::move(media.blobs);
    if (!segments.ok()) {
        plan.status = segments.status();
        return plan;
    }

    plan.segments = std::move(segments.value());
    if (request.thinking.enable_thinking.has_value() && !*request.thinking.enable_thinking) {
        ApplyNoThinkScaffolding(plan.segments, /*enable_thinking=*/false);
    }

    // Build G0028-safe structured multimodal parts preserving per-segment
    // parse_special boundaries: trusted template scaffolding stays
    // parse_special=true, untrusted message text stays parse_special=false,
    // and media sentinels become explicit bitmap parts (zero marker parsing).
    if (!plan.media_blobs.empty()) {
        plan.media_prompt_parts = BuildChatMediaPromptParts(plan.segments, media.tags);
    }
    return plan;
}

// The template-native render (design 5.3, jinja path): media inlined as sentinels, the request
// mapped onto the seam with its structure kept (MapChatRequest), PlanChat, and for a named
// function the second, forced plan (SelectNamedPromptParts). The prompt segments come from the
// plan's parts (template text parse_special=true, input parse_special=false), multimodal parts
// from those segments exactly as on the legacy path.
struct JinjaChatPrompt {
    Status status = Status::success();
    // PlanChat itself failed (status says why): the caller may fall back to another route. False
    // for a malformed request or for media markers the template did not keep in message text.
    bool plan_failed = false;
    sonder::backends::llamacpp::ChatFmtPlan plan;  // the forced plan for a named function
    std::vector<ChatPromptSegment> segments;
    std::unique_ptr<sonder::backends::llamacpp::ChatFmtStream> stream;
    std::vector<std::vector<std::uint8_t>> media_blobs;
    std::vector<sonder::backends::llamacpp::GenerateRequest::MediaPromptPart> media_prompt_parts;
};

using PlanChatFn = std::function<sonder::backends::llamacpp::Status(
    const sonder::backends::llamacpp::ChatFmtRequest&, sonder::backends::llamacpp::ChatFmtPlan&,
    std::unique_ptr<sonder::backends::llamacpp::ChatFmtStream>&)>;

// `tools` are rendered when non-empty (see MapChatRequest). The caller validated the messages.
inline JinjaChatPrompt BuildJinjaChatPrompt(const ChatRequest& request, const std::vector<ToolDefinition>& tools,
                                            ToolGrammarMode grammar_mode, const PlanChatFn& plan_chat) {
    namespace lc = sonder::backends::llamacpp;
    JinjaChatPrompt out;
    ChatMediaSentinels media;
    std::vector<std::string> contents;
    const bool has_media = has_chat_media(request.messages);
    if (has_media) {
        const std::string prefix = ChooseChatMediaSentinelPrefix(
            request.messages, tools,
            request.thinking.reasoning_effort.value_or(std::string{}));
        contents.reserve(request.messages.size());
        for (const ChatMessage& m : request.messages) {
            ChatMessage copy = m;
            if (copy.parts.empty() && copy.media.empty()) {
                contents.push_back(message_text_content(copy));
                continue;
            }
            InlineChatMessageMedia(copy, prefix, media);
            contents.push_back(std::move(copy.content));
        }
    }
    auto mapped = MapChatRequest(request, has_media ? &contents : nullptr, tools, grammar_mode);
    if (!mapped.ok()) {
        out.status = mapped.status();
        return out;
    }
    if (!plan_chat) {
        out.status = Status(ErrorCode::invalid_state, "chat: template planner is not available");
        out.plan_failed = true;
        return out;
    }
    const auto to_status = [](const lc::Status& s) {
        ErrorCode code = ErrorCode::backend_error;
        switch (s.code) {
            case lc::ErrorCode::kInvalidArgument: code = ErrorCode::invalid_argument; break;
            case lc::ErrorCode::kUnsupported: code = ErrorCode::unsupported; break;
            case lc::ErrorCode::kOverloaded: code = ErrorCode::unavailable; break;
            case lc::ErrorCode::kNotLoaded: code = ErrorCode::invalid_state; break;
            default: break;
        }
        return Status(code, s.message);
    };
    ChatFmtRequestSet& set = mapped.value();
    lc::ChatFmtPlan primary;
    std::unique_ptr<lc::ChatFmtStream> primary_stream;
    if (const lc::Status s = plan_chat(set.primary, primary, primary_stream); !s.ok()) {
        out.status = to_status(s);
        out.plan_failed = true;
        return out;
    }
    if (set.forced.has_value()) {
        lc::ChatFmtPlan forced;
        std::unique_ptr<lc::ChatFmtStream> forced_stream;
        if (const lc::Status s = plan_chat(*set.forced, forced, forced_stream); !s.ok()) {
            out.status = to_status(s);
            out.plan_failed = true;
            return out;
        }
        out.segments = SegmentsFromPlanParts(SelectNamedPromptParts(primary, forced));
        out.plan = std::move(forced);
        out.stream = std::move(forced_stream);
    } else {
        out.segments = SegmentsFromPlanParts(primary.parts);
        out.plan = std::move(primary);
        out.stream = std::move(primary_stream);
    }
    if (!media.blobs.empty()) {
        out.media_prompt_parts = BuildChatMediaPromptParts(out.segments, media.tags);
        // Every sentinel must come back exactly once from message text: a template that dropped,
        // duplicated or moved one into template text would desynchronise images and markers.
        std::vector<std::size_t> seen(media.blobs.size(), 0);
        for (const auto& part : out.media_prompt_parts) {
            if (part.media_index.has_value() && *part.media_index < seen.size()) ++seen[*part.media_index];
        }
        if (std::any_of(seen.begin(), seen.end(), [](std::size_t n) { return n != 1; })) {
            out.status = Status(ErrorCode::invalid_argument,
                                "multimodal chat: the chat template did not keep each image in the message text");
            out.media_prompt_parts.clear();
            return out;
        }
        out.media_blobs = std::move(media.blobs);
    }
    return out;
}

// Deterministic test factory allowing unit tests to inject a fake per-process
// GPU memory probe and refresh cadence without live GPU counters or weights.
std::shared_ptr<Backend> MakeLlamaCppBackendForTest(
    LlamaCppBackendOptions options, ProcessGpuMemoryProbe probe,
    std::chrono::milliseconds sample_interval = std::chrono::milliseconds{0},
    bool force_uma_mode = false, std::optional<bool> force_gpu_offload = std::nullopt);

}  // namespace sonder::inference::llamacpp_detail
