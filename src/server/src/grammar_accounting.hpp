#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>

#include "json_schema_gbnf.hpp"
#include "sonder/inference/error.hpp"
#include "sonder/inference/json.hpp"

namespace sonder::inference::server::detail {

// Request-local diagnostics. Borrows the matcher, which must outlive this object;
// neither may be moved while accounting is in use. All access is serialized with
// the request callback and completion, like GrammarMatcher itself (no locking).
class GrammarAccounting {
public:
    explicit GrammarAccounting(GrammarMatcher* matcher) noexcept : matcher_(matcher) {}
    GrammarAccounting(const GrammarAccounting&) = delete;
    GrammarAccounting& operator=(const GrammarAccounting&) = delete;
    GrammarAccounting(GrammarAccounting&&) = delete;
    GrammarAccounting& operator=(GrammarAccounting&&) = delete;

    // Does not influence delivery. No allocation on successful feeds; a failed
    // matcher call can allocate its Status message, retained by move only once.
    void accept_chunk(std::string_view piece) {
        if (!matcher_ || piece.empty()) return;
        Status status = matcher_->accept_chunk(piece);
        if (!status.ok() && !first_failure_) first_failure_ = std::move(status);
    }

    // Snapshot accepted bytes before finishing. Repeated completion is harmless.
    void finish() noexcept {
        if (!matcher_ || accepted_bytes_) return;
        accepted_bytes_ = matcher_->bytes_fed();
        rejected_ = first_failure().has_value() || matcher_->rejected();
        matcher_->mark_finished();
    }

    // Final metadata only. Owns no content or schema; JSON insertion can allocate.
    void append_metadata(json::Object& metadata) const {
        if (!accepted_bytes_) return;
        metadata.set("grammar_bytes_fed", static_cast<std::uint64_t>(*accepted_bytes_));
        metadata.set("grammar_rejected", rejected_);
    }

    [[nodiscard]] const std::optional<Status>& first_failure() const noexcept { return first_failure_; }

private:
    GrammarMatcher* matcher_ = nullptr;
    std::optional<Status> first_failure_;
    std::optional<std::size_t> accepted_bytes_;
    bool rejected_ = false;
};

}  // namespace sonder::inference::server::detail
