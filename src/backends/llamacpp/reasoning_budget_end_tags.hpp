// Internal: the extra end-of-reasoning markers the in-process reasoning budget watches for, besides
// "</think>". Its own header because both reasoning_budget_controller.hpp (which consumes it) and
// chat_plan.hpp (which builds it from a template plan) need the complete type, and
// reasoning_budget_controller.hpp already depends on chat_plan.hpp through llamacpp_internal.hpp.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace sonder::inference::llamacpp_detail {

// A forced template grammar can end the reasoning block at markers other than "</think>" (the
// qwen3-coder handler's grammar also leaves reasoning at "<tool_call>"). The budget treats each of
// them like "</think>": the model closed its own reasoning, no trip, no closer.
//   texts:     extra end tags matched in the generated text; non-empty, none contains "</think>"
//              (the splitter already handles that tag). Usually one or two entries.
//   token_ids: end tags that are exactly one token (tokenized with parse_special=true); matched on
//              the sampled id, which also covers a special token rendered as "" in the text.
// Value type: copyable and movable, no invariants beyond the field comments.
struct BudgetEndTags {
    std::vector<std::string> texts;
    std::vector<std::int32_t> token_ids;
};

}  // namespace sonder::inference::llamacpp_detail
