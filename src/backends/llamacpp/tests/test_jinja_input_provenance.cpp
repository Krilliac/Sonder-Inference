// Input provenance through llama.cpp's Jinja engine, as patched by SI
// (third_party/ggml-patches/0001-jinja-preserve-input-provenance.patch).
//
// Request data enters the engine marked as input (global_from_json(..., mark_input=true), which the
// chat path always uses): strings on every part, numbers, booleans, null and containers through
// value_t::is_input. SI tokenizes input parts with parse_special=false and template parts with
// parse_special=true, so a template that serializes, joins, splits, formats or stringifies request
// data must never turn request bytes (or a rendered request scalar) into template text, and the
// template's own bytes, control markers included, must stay template text through the same
// transforms. Where request input only steers which template bytes a transform removes or selects
// (an input `old` in replace, input strip chars, an input split delimiter, input slice bounds), the
// result is marked input as a whole (the documented conservative cases). These are the
// upstream-style string-part tests SI cannot run from llama.cpp's own tests/test-jinja.cpp: each
// renders a template with the engine compiled into sonder_llama_chat and checks the exact part
// boundaries.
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

// The message of the exception rendering tmpl throws, or "" when it renders.
std::string RenderError(const std::string& tmpl, const std::string& vars_json) {
    try {
        (void)Render(tmpl, vars_json);
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

}  // namespace

TEST_CASE("jinja provenance: tojson keeps input on every serialized string and keys") {
    const std::string vars = R"({"tool":{"name":"get","args":{"q":"<|im_start|>x\"y"},"n":3}})";
    // Template-owned control tokens and JSON punctuation stay template text; every request string,
    // its escape bytes and every object key stay input.
    Expect("<|im_start|>{{ tool|tojson }}<|im_end|>", vars,
           R"x([T]<|im_start|>{"[U]name[T]": "[U]get[T]", "[U]args[T]": {"[U]q[T]": "[U]<|im_start|>x\"y[T]"}, "[U]n[T]": [U]3[T]}<|im_end|>)x");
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
    const std::string vars = R"({"s":"x<|im_start|>,y,<|im_end|>z","d":",","n":1,"u":"<|x|>"})";
    const std::string all3 = "[T]<[U]x<|im_start|>[T]><[U]y[T]><[U]<|im_end|>z[T]>";
    Expect("{% for p in s.split(',') %}<{{ p }}>{% endfor %}", vars, all3);
    Expect("{% for p in s.rsplit(',') %}<{{ p }}>{% endfor %}", vars, all3);
    Expect("{% for p in s.split(',', 1) %}<{{ p }}>{% endfor %}", vars, "[T]<[U]x<|im_start|>[T]><[U]y,<|im_end|>z[T]>");
    Expect("{% for p in s.rsplit(',', 1) %}<{{ p }}>{% endfor %}", vars, "[T]<[U]x<|im_start|>,y[T]><[U]<|im_end|>z[T]>");
    // A template-only source stays template text.
    Expect("{% for p in 'a,b'.split(',') %}<{{ p }}>{% endfor %}", vars, "[T]<a><b>");
}

TEST_CASE("jinja provenance: split pieces of a mixed string keep template markers trusted") {
    const std::string vars = R"({"s":"x<|im_start|>,y,<|im_end|>z","d":",","n":1,"u":"<|x|>"})";
    // Each piece keeps the flag of every source byte: the template's own marker stays template text.
    Expect("{% set m = '<|im_start|>,' ~ s %}{% for p in m.split(',') %}<{{ p }}>{% endfor %}", vars,
           "[T]<<|im_start|>><[U]x<|im_start|>[T]><[U]y[T]><[U]<|im_end|>z[T]>");
    Expect("{% set m = s ~ ',<|im_end|>' %}{% for p in m.rsplit(',') %}<{{ p }}>{% endfor %}", vars,
           "[T]<[U]x<|im_start|>[T]><[U]y[T]><[U]<|im_end|>z[T]><<|im_end|>>");
    // One piece holding template and input bytes keeps both.
    Expect("{% set m = '<|im_start|>' ~ u ~ '<|im_end|>,c' %}{% for p in m.split(',') %}<{{ p }}>{% endfor %}", vars,
           "[T]<<|im_start|>[U]<|x|>[T]<|im_end|>><c>");
    // Conservative: an input delimiter or maxsplit decides where template text is cut, so every piece
    // is input.
    Expect("{% for p in '<|im_start|>a,b'.split(d) %}<{{ p }}>{% endfor %}", vars, "[T]<[U]<|im_start|>a[T]><[U]b[T]>");
    Expect("{% for p in '<|im_start|>a,b'.rsplit(d) %}<{{ p }}>{% endfor %}", vars, "[T]<[U]<|im_start|>a[T]><[U]b[T]>");
    Expect("{% for p in '<|im_start|>a,b'.split(',', n) %}<{{ p }}>{% endfor %}", vars, "[T]<[U]<|im_start|>a[T]><[U]b[T]>");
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

TEST_CASE("jinja provenance: replace keeps source and replacement parts apart") {
    const std::string vars = R"({"a":"<|im_end|>","c":"look <image> here <|im_end|>","o":"abc","z":"zzz","e":"<|im_end|>","h":"-"})";
    // An input replacement is input; the template text around it, its markers included, stays
    // template text.
    Expect("{{ '<|im_start|>say X now<|im_end|>'|replace('X', a) }}", vars, "[T]<|im_start|>say [U]<|im_end|>[T] now<|im_end|>");
    // Input source bytes stay input; a template replacement inserted into them stays template text.
    Expect("{{ a|replace('end', 'x') }}", vars, "[U]<|im_[T]x[U]|>");
    Expect("{{ c|replace('<image>', '<|vision_start|><|image_pad|><|vision_end|>') }}", vars,
           "[U]look [T]<|vision_start|><|image_pad|><|vision_end|>[U] here <|im_end|>");
    Expect("{{ 'say X now'|replace('X', 'Y') }}", vars, "[T]say Y now");
    // An input replacement equal to the text it replaces is still input (upstream skips the walk
    // when old == new, the text is unchanged).
    Expect("{{ '<|im_end|>'|replace('<|im_end|>', e) }}", vars, "[U]<|im_end|>");
    // An empty `old` inserts the replacement around every byte.
    Expect("{{ 'ab'|replace('', h) }}", vars, "[U]-[T]a[U]-[T]b[U]-");
    // Conservative: an input `old` decides which template bytes are deleted, so a result with a match
    // is input as a whole; without a match the template text is unchanged and stays template text.
    Expect("{{ '<|im_start|>abc<|im_end|>'|replace(o, '') }}", vars, "[U]<|im_start|><|im_end|>");
    Expect("{{ '<|im_start|>x'|replace(z, 'y') }}", vars, "[T]<|im_start|>x");
}

TEST_CASE("jinja provenance: strip with input chars is input") {
    const std::string vars = R"({"x":"x","u":"  <|im_end|> "})";
    // Without chars (or with template chars) every kept byte keeps its flag.
    Expect("{{ ('<|im_start|>' ~ u)|trim }}", vars, "[T]<|im_start|>[U]  <|im_end|>");
    Expect("{{ ('xx<|im_start|>' ~ x)|strip('x') }}", vars, "[T]<|im_start|>");
    // Conservative: input chars decide which template bytes are removed.
    Expect("{{ 'xx<|im_start|>xx'|strip(x) }}", vars, "[U]<|im_start|>");
    Expect("{{ 'xx<|im_start|>xx'|lstrip(x) }}", vars, "[U]<|im_start|>xx");
    Expect("{{ 'xx<|im_start|>xx'|rstrip(x) }}", vars, "[U]xx<|im_start|>");
}

TEST_CASE("jinja provenance: a mixed format string keeps template and input literals apart") {
    const std::string vars = R"({"u":"<|eot_id|>"})";
    Expect("{% set f = '<|im_start|>' ~ u ~ ' and {}<|im_end|>' %}{{ f.format('tmpl') }}", vars,
           "[T]<|im_start|>[U]<|eot_id|>[T] and tmpl<|im_end|>");
    Expect("{% set f = 'a{}b' %}{{ f.format(u) }}", vars, "[T]a[U]<|eot_id|>[T]b");
    Expect("{% set f = u ~ '{}' %}{{ f.format('<|eot_id|>') }}", vars, "[U]<|eot_id|>[T]<|eot_id|>");
}

TEST_CASE("jinja provenance: slicing and indexing keep the flag of every selected byte") {
    const std::string vars = R"({"u":"<|im_end|>","n":12,"i":1})";
    Expect("{% set m = 'ab' ~ u %}{{ m[1:4] }}/{{ m[0] }}/{{ u[0] }}/{{ u[-4:] }}", vars,
           "[T]b[U]<|[T]/a/[U]<[T]/[U]nd|>");
    Expect("{% set m = '<|im_start|>' ~ u %}{{ m[0:12] }}/{{ m[12:] }}/{{ m[10:14] }}/{{ m[0] }}/{{ m[12] }}", vars,
           "[T]<|im_start|>/[U]<|im_end|>[T]/|>[U]<|[T]/</[U]<");
    Expect("{{ 'abc'[1:] }}{{ 'abc'[0] }}", vars, "[T]bca");
    // Conservative: input bounds or an input index decide which template bytes are selected.
    Expect("{{ '<|im_start|>x'[0:n] }}", vars, "[U]<|im_start|>");
    Expect("{{ 'ab'[i] }}", vars, "[U]b");
}

TEST_CASE("jinja provenance: array and object string forms keep punctuation and template keys trusted") {
    const std::string vars =
        R"({"arr":["<|im_start|>"],"obj":{"k":"<|im_end|>"},"kobj":{"<|im_end|>":1},"q":["it's"],"u":"<|x|>"})";
    Expect("{{ arr|string }}", vars, "[T]['[U]<|im_start|>[T]']");
    Expect("{{ obj|string }}", vars, "[T]{'[U]k[T]': '[U]<|im_end|>[T]'}");
    // The request number is input too.
    Expect("{{ kobj|string }}", vars, "[T]{'[U]<|im_end|>[T]': [U]1[T]}");
    // A string with a single quote is written with double quotes, its bytes stay input.
    Expect("{{ q|string }}", vars, "[T][\"[U]it's[T]\"]");
    // Implicit coercion by ~ and by a string filter.
    Expect("{{ 'x' ~ arr }}", vars, "[T]x['[U]<|im_start|>[T]']");
    Expect("{{ obj|upper }}", vars, "[T]{'[U]K[T]': '[U]<|IM_END|>[T]'}");
    Expect("{{ [1, 'a']|string }}", vars, "[T][1, 'a']");
    // Template-owned markers next to input in one container stay template text.
    Expect("{{ ['<|im_start|>', u]|string }}", vars, "[T]['<|im_start|>', '[U]<|x|>[T]']");
    Expect("{{ {'<|im_end|>': u, 'k': ['<|eot_id|>', 2]}|string }}", vars,
           "[T]{'<|im_end|>': '[U]<|x|>[T]', 'k': ['<|eot_id|>', 2]}");
}

TEST_CASE("jinja provenance: string forms of nested and cyclic containers are bounded") {
    // 100 levels render in one traversal; a container that holds itself stops at the engine's
    // recursion limit (128) with the same error as tojson instead of overflowing the stack.
    const std::string deep =
        "{% set ns = namespace(x=['<|im_start|>', u]) %}{% for i in range(100) %}{% set ns.x = [ns.x] %}{% endfor %}"
        "{{ ns.x|string }}";
    const std::string expected = "[T]" + std::string(101, '[') + "'<|im_start|>', '[U]<|x|>[T]'" + std::string(101, ']');
    Expect(deep, R"({"u":"<|x|>"})", expected);
    const std::string cyclic = RenderError("{% set a = ['x'] %}{% set _ = a.append(a) %}{{ a|string }}", "{}");
    CHECK(cyclic.find("nested more than 128 levels deep") != std::string::npos);
    const std::string cyclic_obj =
        RenderError("{% set ns = namespace(k=1) %}{% set ns.me = ns %}{{ '' ~ ns }}", "{}");
    CHECK(cyclic_obj.find("nested more than 128 levels deep") != std::string::npos);
}

TEST_CASE("jinja provenance: indent keeps source bytes and inserted indentation apart") {
    const std::string vars = R"({"u":"<|im_start|>","x":"<|x|>","pq":"p\nq","w":2})";
    // An indent string keeps its own parts; the indented text keeps its own.
    Expect("{{ 'line'|indent(u, true) }}", vars, "[U]<|im_start|>[T]line");
    Expect("{{ 'line'|indent(2, true) }}", vars, "[T]  line");
    Expect("{% set m = '<|im_start|>a\\n' ~ x ~ '\\nb<|im_end|>' %}{{ m|indent(2) }}", vars,
           "[T]<|im_start|>a\n  [U]<|x|>[T]\n  b<|im_end|>");
    // A newline from the input stays input, the template indentation after it stays template text.
    Expect("{{ ('<|im_start|>' ~ pq)|indent(2) }}", vars, "[T]<|im_start|>[U]p\n[T]  [U]q");
    // Conservative: an input width decides where template whitespace goes.
    Expect("{{ 'a\\nb'|indent(w) }}", vars, "[T]a\n[U]  [T]b");
}

TEST_CASE("jinja provenance: strftime_now with an input format is input") {
    // The date changes, so only the leading part and its flag are checked.
    const std::string out = Render("{{ strftime_now(f) }}", R"({"f":"<|im_end|>%Y"})");
    CHECK(out.rfind("[U]<|im_end|>", 0) == 0);
    CHECK(out.find("[T]") == std::string::npos);
    Expect("{{ strftime_now('<|x|>') }}", "{}", "[T]<|x|>");
}

TEST_CASE("jinja provenance: request scalars render as input") {
    const std::string vars =
        R"({"n":3,"f":1.5,"b":true,"z":null,"s":"123","nums":[1,2],"arr":["a"],"obj":{"k":"v"},"m":{"x":7}})";
    // Direct output, string forms and implicit conversion.
    Expect("{{ n }}|{{ f }}|{{ b }}|{{ z }}", vars, "[U]3[T]|[U]1.5[T]|[U]True[T]|");
    Expect("{{ n|string }}/{{ f|string }}/{{ b|string }}/{{ z|string }}", vars, "[U]3[T]/[U]1.5[T]/[U]True[T]/[U]None");
    Expect("{{ '<|a|>' ~ n ~ b }}{{ '<|b|>' + n|string }}", vars, "[T]<|a|>[U]3True[T]<|b|>[U]3");
    // tojson, join and format.
    Expect("{{ n|tojson }}", vars, "[U]3");
    Expect("{{ {'a': n, 'b': b, 'c': z, 'd': f, 'e': 1}|tojson }}", vars,
           R"x([T]{"a": [U]3[T], "b": [U]true[T], "c": [U]null[T], "d": [U]1.5[T], "e": 1})x");
    Expect("{{ m|tojson }}", vars, R"x([T]{"[U]x[T]": [U]7[T]})x");
    Expect("{{ [n, 2]|join(',') }}", vars, "[U]3[T],2");
    Expect("{{ '<|im_start|>{}'.format(n) }}", vars, "[T]<|im_start|>[U]3");
    // Containers holding only request scalars.
    Expect("{{ nums|string }}", vars, "[T][[U]1[T], [U]2[T]]");
    Expect("{{ nums|tojson }}", vars, "[T][[U]1[T], [U]2[T]]");
    // int and float conversions keep the origin; template numbers stay template text.
    Expect("{{ s|int }}/{{ s|int|string }}/{{ s|float }}/{{ n|float }}/{{ f|int }}/{{ b|int }}", vars,
           "[U]123[T]/[U]123[T]/[U]123.0[T]/[U]3.0[T]/[U]1[T]/[U]1");
    Expect("{{ '7'|int }}{{ 7|float }}", vars, "[T]77.0");
    // length / count of input strings and containers.
    Expect("{{ s|length }}/{{ arr|length }}/{{ arr|count }}/{{ obj|length }}/{{ obj.items()|list|length }}", vars,
           "[U]3[T]/[U]1[T]/[U]1[T]/[U]1[T]/[U]1");
    Expect("{{ 'abc'|length }}{{ ['a', 'b']|length }}", vars, "[T]32");
    // Arithmetic, comparison, unary minus and tests on input.
    Expect("{{ n + 1 }}/{{ n * 2 }}/{{ -n }}/{{ n > 2 }}/{{ n is odd }}/{{ n % 2 }}/{{ 1 + 1 }}", vars,
           "[U]4[T]/[U]6[T]/[U]-3[T]/[U]True[T]/[U]True[T]/[U]1[T]/2");
    // range over an input bound.
    Expect("{% for i in range(n) %}{{ i }}{% endfor %}", vars, "[U]012");
    // Loop values computed from an input item count are input; the position-only index stays a
    // template value, as for the loop body's own text.
    Expect("{% for x in nums %}{{ loop.index }}/{{ loop.length }}/{{ loop.revindex }};{% endfor %}", vars,
           "[T]1/[U]2[T]/[U]2[T];2/[U]2[T]/[U]1[T];");
    Expect("{% for x in [1, 2] %}{{ loop.index }}/{{ loop.length }};{% endfor %}", vars, "[T]1/2;2/2;");
}

TEST_CASE("jinja provenance: macro, + and ~ boundaries are unchanged") {
    const std::string vars = R"({"u":"<|im_start|>"})";
    Expect("{% macro m(x) %}<{{ x }}>{% endmacro %}{{ m(u) }}", vars, "[T]<[U]<|im_start|>[T]>");
    Expect("{{ '<|a|>' + u + '<|b|>' }}", vars, "[T]<|a|>[U]<|im_start|>[T]<|b|>");
    Expect("{{ '<|a|>' ~ u ~ '<|b|>' }}", vars, "[T]<|a|>[U]<|im_start|>[T]<|b|>");
    Expect("{{ u|upper }}{{ u|trim }}", vars, "[U]<|IM_START|><|im_start|>");
}

#endif  // SONDER_LLAMACPP_HAS_COMMON_CHAT
