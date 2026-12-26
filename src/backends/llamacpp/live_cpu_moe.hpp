#pragma once
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

struct llama_context;

namespace sonder::backends::llamacpp {
struct LiveCpuMoe;

// The owner must keep the result and counter alive through llama_free(ctx).
// Install only on a serialized CPU generation context with immutable weights.
std::shared_ptr<LiveCpuMoe> InstallCpuMoe(llama_context* ctx, int threads,
                                         std::atomic<std::uint64_t>& counter, std::string& reason);
}  // namespace sonder::backends::llamacpp
