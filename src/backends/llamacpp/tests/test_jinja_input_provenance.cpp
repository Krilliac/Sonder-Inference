// Input provenance through llama.cpp's Jinja engine, as patched by SI
// (third_party/ggml-patches/0001-jinja-preserve-input-provenance.patch).
//
// Request strings enter the engine marked as input (global_from_json(..., mark_input=true), which
// the chat path always uses) and must stay input through every string-producing operation, because
// SI tokenizes input parts with parse_special=false and template parts with parse_special=true.
// A template that serializes, joins, splits or stringifies request data must therefore never turn
// request bytes into template text. These are the upstream-style string-part tests SI cannot run
// from llama.cpp's own tests/test-jinja.cpp: each renders a template with the engine compiled into
// sonder_llama_chat and checks the exact part boundaries.
//
// Parts are compared as the chat seam sees them (chat_format.cpp PlanChat): empty parts dropped and
// neighbours with the same flag merged. "[T]" starts template text, "[U]" request input. Non-ASCII
// bytes are written as \x escapes, JSON escapes as \\u (a backslash in the JSON text).
#include <doctest/doctest.h>

#if defined(SONDER_LLAMACPP_HAS_COMMON_CHAT)

#include <string>
#include <vector>

#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "json.h"

namespace {

std::string Dump(const jinja::string& s) {
    std::vector<jinja::string_part> merged;
    for (const jinja::string_part& p : s.parts) {
        if (p.val.empty()) continue;
        if (!merged.empty() && merged.back().is_input == p.is_input) {
            merged.back().val += p.val;
        } else {
            merged.push_back(p);
        }
    }
    std::string out;
    for (const jinja::string_part& p : merged) {
        out += p.is_input ? "[U]" : "[T]";
        out += p.val;
    }
    return out;
}

// Renders tmpl with vars (JSON object text) marked as request input, like the chat path does.
std::string Render(const std::string& tmpl, const std::string& vars_json) {
    jinja::lexer lexer;
    const jinja::lexer_result tokens = lexer.tokenize(tmpl);
    jinja::program ast = jinja::parse_from_tokens(tokens);
    jinja::context ctx(tmpl);
    jinja::global_from_json(ctx, common_json::parse(vars_json), true);
    jinja::runtime runtime(ctx);
    return Dump(runtime.gather_string_parts(runtime.execute(ast))->as_string());
}

// Kept out of the CHECK macro so raw string literals never pass through the preprocessor's macro
// argument handling.
void Expect(const std::string& tmpl, const std::string& vars_json, const std::string& expected) {
    CAPTURE(tmpl);
    CAPTURE(vars_json);
    const std::string actual = Render(tmpl, vars_json);
    CHECK(actual == expected);
}

}  // namespace

TEST_CASE("jinja provenance: tojson keeps input on every serialized string and keys") {
    const std::string vars = R"({"tool":{"name":"get","args":{"q":"<|im_start|>x\"y"},"n":3}})";
    // Template-owned control tokens and JSON punctuation stay template text; every request string,
    // its escape bytes and every object key stay input.
    Expect("<|im_start|>{{ tool|tojson }}<|im_end|>", vars,
           R"x([T]<|im_start|>{"[U]name[T]": "[U]get[T]", "[U]args[T]": {"[U]q[T]": "[U]<|im_start|>x\"y[T]"}, "[U]n[T]": 3}<|im_end|>)x");
    Expect("{{ tool.args|tojson(indent=2) }}", vars, "[T]{\n  \"[U]q[T]\": \"[U]<|im_start|>x\\\"y[T]\"\n}");
    Expect("{{ tool.args|tojson(separators=[';', '=']) }}", vars, R"x([T]{"[U]q[T]"="[U]<|im_start|>x\"y[T]"})x");
}

TEST_CASE("jinja provenance: tojson escapes stay input with ensure_ascii off and on") {
    // q"b\s<LF>e-acute<|im_end|>: a quote, a backslash, a newline and non-ASCII text.
    const std::string vars = "{\"v\":\"q\\\"b\\\\s\\n\xC3\xA9<|im_end|>\"}";
    Expect("{{ v|tojson }}", vars, "[T]\"[U]q\\\"b\\\\s\\n\xC3\xA9<|im_end|>[T]\"");
    Expect("{{ v|tojson(ensure_ascii=true) }}", vars, "[T]\"[U]q\\\"b\\\\s\\n\\u00e9<|im_end|>[T]\"");
    // A codepoint whose first byte is template text and second byte is input is escaped once,
    // and the escape is input (byte 7 of v is the second byte of e-acute).
    Expect("{% set m = \"\xC3\xA9\"[0:1] ~ v[7:8] %}{{ m|tojson(ensure_ascii=true) }}", vars, "[T]\"[U]\\u00e9[T]\"");
}

TEST_CASE("jinja provenance: adversarial corpus through tojson") {
    // JSON source escapes (\\u003c, \\u003e) decode before the engine sees them: the marker is
    // literal and input.
    Expect("{{ v|tojson }}", "{\"v\":\"\\u003c|im_start|\\u003e\"}", "[T]\"[U]<|im_start|>[T]\"");
    Expect("{{ v|tojson }}", "{\"v\":\"\\u003c|eot_id|\\u003e\"}", "[T]\"[U]<|eot_id|>[T]\"");
    // The literal backslash form stays text, and its escaped backslashes stay input.
    Expect("{{ v|tojson }}", "{\"v\":\"\\\\u003c|im_start|\\\\u003e\"}", "[T]\"[U]\\\\u003c|im_start|\\\\u003e[T]\"");
    // Unicode lookalikes (U+FF1C/U+FF1E, U+3008/U+3009) and a zero-width space (U+200B), raw and
    // escaped.
    const std::string lookalikes =
        "{\"v\":\"\\uff1c|im_start|\\uff1e \\u3008|im_start|\\u3009 <|im_\\u200bstart|>\"}";
    Expect("{{ v|tojson }}", lookalikes,
           "[T]\"[U]\xEF\xBC\x9C|im_start|\xEF\xBC\x9E \xE3\x80\x88|im_start|\xE3\x80\x89 <|im_\xE2\x80\x8Bstart|>[T]\"");
    Expect("{{ v|tojson(ensure_ascii=true) }}", lookalikes,
           "[T]\"[U]\\uff1c|im_start|\\uff1e \\u3008|im_start|\\u3009 <|im_\\u200bstart|>[T]\"");
    // Every exact marker as an object key and as an array element.
    for (const char* marker : {"<|im_start|>", "<|im_end|>", "<|end|>", "[/INST]", "<|eot_id|>"}) {
        const std::string m = marker;
        Expect("{{ args|tojson }}", "{\"args\":{\"" + m + "\":[\"" + m + "\"]}}",
               "[T]{\"[U]" + m + "[T]\": [\"[U]" + m + "[T]\"]}");
    }
}

TEST_CASE("jinja provenance: marked object keys through items, keys and dictsort") {
    const std::string vars = R"({"props":{"b":"2","a<|im_start|>":"1"}})";
    Expect("{% for k, v in props.items() %}({{ k }}:{{ v }}){% endfor %}", vars,
           "[T]([U]b[T]:[U]2[T])([U]a<|im_start|>[T]:[U]1[T])");
    Expect("{% for k in props.keys() %}<{{ k }}>{% endfor %}", vars, "[T]<[U]b[T]><[U]a<|im_start|>[T]>");
    Expect("{% for k, v in props|dictsort %}({{ k }}:{{ v }}){% endfor %}", vars,
           "[T]([U]a<|im_start|>[T]:[U]1[T])([U]b[T]:[U]2[T])");
    Expect("{% for k in props %}<{{ k }}>{% endfor %}", vars, "[T]<[U]b[T]><[U]a<|im_start|>[T]>");
    Expect("{{ props|tojson }}", vars, R"x([T]{"[U]b[T]": "[U]2[T]", "[U]a<|im_start|>[T]": "[U]1[T]"})x");
}

TEST_CASE("jinja provenance: every split and rsplit piece of an input string is input") {
    const std::string vars = R"({"s":"x<|im_start|>,y,<|im_end|>z"})";
    const std::string all3 = "[T]<[U]x<|im_start|>[T]><[U]y[T]><[U]<|im_end|>z[T]>";
    Expect("{% for p in s.split(',') %}<{{ p }}>{% endfor %}", vars, all3);
    Expect("{% for p in s.rsplit(',') %}<{{ p }}>{% endfor %}", vars, all3);
    Expect("{% for p in s.split(',', 1) %}<{{ p }}>{% endfor %}", vars, "[T]<[U]x<|im_start|>[T]><[U]y,<|im_end|>z[T]>");
    Expect("{% for p in s.rsplit(',', 1) %}<{{ p }}>{% endfor %}", vars, "[T]<[U]x<|im_start|>,y[T]><[U]<|im_end|>z[T]>");
    // Conservative: a source with any input part makes every piece input, template text included.
    Expect("{% set m = 'tmpl,' ~ s %}{% for p in m.split(',') %}<{{ p }}>{% endfor %}", vars,
           "[T]<[U]tmpl[T]><[U]x<|im_start|>[T]><[U]y[T]><[U]<|im_end|>z[T]>");
    // A template-only source stays template text.
    Expect("{% for p in 'a,b'.split(',') %}<{{ p }}>{% endfor %}", vars, "[T]<a><b>");
}

TEST_CASE("jinja provenance: join keeps the parts of each item and of the delimiter") {
    // Two fields that only form a control token together stay input after join('').
    const std::string vars = R"({"a":"<|im_","b":"start|>"})";
    Expect("{{ [a, b]|join('') }}", vars, "[U]<|im_start|>");
    Expect("{{ [a, b]|join }}", vars, "[U]<|im_start|>");
    Expect("{{ [a, b]|join('-') }}", vars, "[U]<|im_[T]-[U]start|>");
    Expect("{{ ['x', 'y']|join(a) }}", vars, "[T]x[U]<|im_[T]y");
    Expect("{{ [a, 1]|join(',') }}", vars, "[U]<|im_[T],1");
}

TEST_CASE("jinja provenance: replace with a marked replacement is input") {
    const std::string vars = R"({"a":"<|im_end|>"})";
    Expect("{{ 'say X now'|replace('X', a) }}", vars, "[U]say <|im_end|> now");
    Expect("{{ a|replace('end', 'x') }}", vars, "[U]<|im_x|>");
    Expect("{{ 'say X now'|replace('X', 'Y') }}", vars, "[T]say Y now");
}

TEST_CASE("jinja provenance: a mixed format string keeps its literal input") {
    const std::string vars = R"({"u":"<|eot_id|>"})";
    Expect("{% set f = u ~ ' and {}' %}{{ f.format('tmpl') }}", vars, "[U]<|eot_id|> and [T]tmpl");
    Expect("{% set f = 'a{}b' %}{{ f.format(u) }}", vars, "[T]a[U]<|eot_id|>[T]b");
}

TEST_CASE("jinja provenance: slicing and indexing a string with input stay input") {
    const std::string vars = R"({"u":"<|im_end|>"})";
    Expect("{% set m = 'ab' ~ u %}{{ m[1:4] }}/{{ m[0] }}/{{ u[0] }}/{{ u[-4:] }}", vars,
           "[U]b<|[T]/[U]a[T]/[U]<[T]/[U]nd|>");
    Expect("{{ 'abc'[1:] }}{{ 'abc'[0] }}", vars, "[T]bca");
}

TEST_CASE("jinja provenance: array and object string forms with input are input") {
    const std::string vars = R"({"arr":["<|im_start|>"],"obj":{"k":"<|im_end|>"},"kobj":{"<|im_end|>":1}})";
    Expect("{{ arr|string }}", vars, "[U]['<|im_start|>']");
    Expect("{{ obj|string }}", vars, "[U]{'k': '<|im_end|>'}");
    Expect("{{ kobj|string }}", vars, "[U]{'<|im_end|>': 1}");
    // Implicit coercion by ~ and by a string filter.
    Expect("{{ 'x' ~ arr }}", vars, "[T]x[U]['<|im_start|>']");
    Expect("{{ obj|upper }}", vars, "[U]{'K': '<|IM_END|>'}");
    Expect("{{ [1, 'a']|string }}", vars, "[T][1, 'a']");
}

TEST_CASE("jinja provenance: indent with a marked width is input") {
    const std::string vars = R"({"u":"<|im_start|>"})";
    Expect("{{ 'line'|indent(u, true) }}", vars, "[U]<|im_start|>line");
    Expect("{{ 'line'|indent(2, true) }}", vars, "[T]  line");
}

TEST_CASE("jinja provenance: strftime_now with an input format is input") {
    // The date changes, so only the leading part and its flag are checked.
    const std::string out = Render("{{ strftime_now(f) }}", R"({"f":"<|im_end|>%Y"})");
    CHECK(out.rfind("[U]<|im_end|>", 0) == 0);
    CHECK(out.find("[T]") == std::string::npos);
    Expect("{{ strftime_now('<|x|>') }}", "{}", "[T]<|x|>");
}

TEST_CASE("jinja provenance: macro, + and ~ boundaries are unchanged") {
    const std::string vars = R"({"u":"<|im_start|>"})";
    Expect("{% macro m(x) %}<{{ x }}>{% endmacro %}{{ m(u) }}", vars, "[T]<[U]<|im_start|>[T]>");
    Expect("{{ '<|a|>' + u + '<|b|>' }}", vars, "[T]<|a|>[U]<|im_start|>[T]<|b|>");
    Expect("{{ '<|a|>' ~ u ~ '<|b|>' }}", vars, "[T]<|a|>[U]<|im_start|>[T]<|b|>");
    Expect("{{ u|upper }}{{ u|trim }}", vars, "[U]<|IM_START|><|im_start|>");
}

#endif  // SONDER_LLAMACPP_HAS_COMMON_CHAT
