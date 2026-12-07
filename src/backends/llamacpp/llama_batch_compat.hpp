// Forwarders for the llama_batch / llama_decode / llama_encode API.
//
// llama.cpp v1.1.1 marks llama_batch_get_one, llama_batch_init, llama_batch_free,
// llama_encode and llama_decode DEPRECATED (include/llama.h, in favour of llama_batch_ext and
// llama_process). They still exist and behave as before. SI keeps calling them through these
// forwarders, so the deprecation warning is silenced in one place (it would fail the /WX and
// -Werror CI builds) and a later move to the new API has a single seam to change.
//
// Each forwarder is a plain inline call with the same arguments, result and ownership as the
// llama.cpp function it wraps: a batch from BatchInit is owned by the caller and must go back
// through BatchFree; BatchGetOne returns a view over the caller's tokens and owns nothing.
// Thread affinity is that of the wrapped call (a llama_context is used by one thread at a time).
#pragma once

#include <cstdint>

#include "llama.h"

#if defined(__clang__)
#    pragma clang diagnostic push
#    pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elif defined(__GNUC__)
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#elif defined(_MSC_VER)
#    pragma warning(push)
#    pragma warning(disable : 4996)
#endif

namespace sonder::backends::llamacpp::llama_compat {

inline llama_batch BatchGetOne(llama_token* tokens, int32_t n_tokens) {
    return llama_batch_get_one(tokens, n_tokens);
}

inline llama_batch BatchInit(int32_t n_tokens, int32_t embd, int32_t n_seq_max) {
    return llama_batch_init(n_tokens, embd, n_seq_max);
}

inline void BatchFree(llama_batch batch) { llama_batch_free(batch); }

inline int32_t Encode(llama_context* ctx, llama_batch batch) { return llama_encode(ctx, batch); }

inline int32_t Decode(llama_context* ctx, llama_batch batch) { return llama_decode(ctx, batch); }

}  // namespace sonder::backends::llamacpp::llama_compat

#if defined(__clang__)
#    pragma clang diagnostic pop
#elif defined(__GNUC__)
#    pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#    pragma warning(pop)
#endif
