// A server-wide --context-length must not push an embedding/rerank model past
// its n_ctx_train (live RET-01: bge-m3, n_ctx_train 8192, loaded at 24576).
#include <cstdint>
#include <string>

#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include <doctest/doctest.h>

using namespace sonder::backends::llamacpp;

TEST_CASE("embed ctx clamp: embedding model is clamped to n_ctx_train with a clear log line") {
    const ContextClampDecision d = ClampContextForModel(24576, 8192, /*embedding_or_rerank=*/true, /*explicit=*/false);
    CHECK(d.n_ctx == 8192u);
    CHECK(d.clamped);
    CHECK(d.log.find("24576") != std::string::npos);
    CHECK(d.log.find("8192") != std::string::npos);
    CHECK(d.log.find("n_ctx_train") != std::string::npos);
}

TEST_CASE("embed ctx clamp: request at or below n_ctx_train is untouched") {
    const ContextClampDecision below = ClampContextForModel(4096, 8192, true, false);
    CHECK(below.n_ctx == 4096u);
    CHECK_FALSE(below.clamped);
    CHECK(below.log.empty());
    const ContextClampDecision equal = ClampContextForModel(8192, 8192, true, false);
    CHECK(equal.n_ctx == 8192u);
    CHECK_FALSE(equal.clamped);
    const ContextClampDecision one_over = ClampContextForModel(8193, 8192, true, false);
    CHECK(one_over.n_ctx == 8192u);
    CHECK(one_over.clamped);
}

TEST_CASE("embed ctx clamp: unknown n_ctx_train or default (0) context never clamps") {
    const ContextClampDecision unknown_train = ClampContextForModel(24576, 0, true, false);
    CHECK(unknown_train.n_ctx == 24576u);
    CHECK_FALSE(unknown_train.clamped);
    const ContextClampDecision default_ctx = ClampContextForModel(0, 8192, true, false);
    CHECK(default_ctx.n_ctx == 0u);
    CHECK_FALSE(default_ctx.clamped);
}

TEST_CASE("embed ctx clamp: generative model keeps the requested context") {
    const ContextClampDecision d = ClampContextForModel(24576, 8192, /*embedding_or_rerank=*/false, false);
    CHECK(d.n_ctx == 24576u);
    CHECK_FALSE(d.clamped);
    CHECK(d.log.empty());
}

TEST_CASE("embed ctx clamp: an explicit per-model context on an embedder is honoured") {
    const ContextClampDecision d = ClampContextForModel(24576, 8192, true, /*explicit_per_model=*/true);
    CHECK(d.n_ctx == 24576u);
    CHECK_FALSE(d.clamped);
}
