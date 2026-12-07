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
// (an input `old` in replace that matched, an input split delimiter, input slice bounds), or a
// transform removes or interprets input bytes (a replace or split match, a format placeholder, an
// unanchored slice cut), the result is marked input as a whole; strip instead leaves a boundary at
// each edge where it removed request bytes, and request data that renders as nothing leaves one
// too. Either way deleting request bytes can never fuse the template text around them into a
// trusted control marker. Containers whose items request input chose (structural_input) render as
// input when joined or stringified. These are the
// upstream-style string-part tests SI cannot run from llama.cpp's own tests/test-jinja.cpp: each
// renders a template with the engine compiled into sonder_llama_chat and checks the exact part
// boundaries.
//
// Parts are compared as the chat seam builds them (MergeChatFmtPromptParts, used by PlanChat): empty
// parts dropped and neighbours with the same flag merged, except that template text is never merged
// across an input part, even an empty one, so "[T]a[T]b" is two template runs tokenized separately
// (request data that rendered as nothing lies between them). "[T]" starts a template run, "[U]"
// request input. Non-ASCII bytes are written as \x escapes, JSON escapes as \\u (a backslash in the
// JSON text).
//
// Threat model: the template is trusted and not adversarially constructed; the request is adversarial.
// Guaranteed: no request byte is tokenized with parse_special=true, and request data cannot make
// template bytes fuse across a removed, interpreted or empty request value. Excluded (implicit flow):
// control flow on input; choosing whole template values by input, and filtering or ordering by input
// item values; repetition counts; loop.index / first; the quote style of a container's string form;
// fallbacks the template chooses itself (x|default(''), x or '', get(k, default)). The template and
// the GGUF are trusted artifacts (an operational assumption SI does not enforce yet).
#include <doctest/doctest.h>

#if defined(SONDER_LLAMACPP_HAS_COMMON_CHAT)

#include <string>
#include <vector>

#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "json.h"
#include "sonder/backends/llamacpp/chat_format.h"

namespace {

// The parts as the chat seam builds them (MergeChatFmtPromptParts): each one is tokenized on its own.
std::vector<sonder::backends::llamacpp::ChatFmtPromptPart> Merge(const jinja::string& s) {
    std::vector<sonder::backends::llamacpp::ChatFmtPromptPart> rendered;
    for (const jinja::string_part& p : s.parts) rendered.push_back({p.val, p.is_input()});
    return sonder::backends::llamacpp::MergeChatFmtPromptParts(rendered);
}

std::string Dump(const jinja::string& s) {
    std::string out;
    for (const auto& p : Merge(s)) {
        out += p.is_input ? "[U]" : "[T]";
        out += p.text;
    }
    return out;
}

// Renders tmpl with vars (JSON object text) marked as request input, like the chat path does, and
// returns the rendered string as gather_string_parts (the chat path's last engine step) leaves it.
jinja::string RenderString(const std::string& tmpl, const std::string& vars_json) {
    jinja::lexer lexer;
    const jinja::lexer_result tokens = lexer.tokenize(tmpl);
    jinja::program ast = jinja::parse_from_tokens(tokens);
    jinja::context ctx(tmpl);
    jinja::global_from_json(ctx, common_json::parse(vars_json), true);
    jinja::runtime runtime(ctx);
    return runtime.gather_string_parts(runtime.execute(ast))->as_string();
}

std::string Render(const std::string& tmpl, const std::string& vars_json) {
    return Dump(RenderString(tmpl, vars_json));
}

// No merged template part of the rendering contains marker: the marker either is request input or
// is absent. (A marker the template writes whole is checked with Expect instead.)
void ExpectNoTrustedMarker(const std::string& tmpl, const std::string& vars_json, const std::string& marker) {
    CAPTURE(tmpl);
    CAPTURE(vars_json);
    const jinja::string out = RenderString(tmpl, vars_json);
    std::string trusted;  // every template part, for the report
    bool leaked = false;
    for (const auto& p : Merge(out)) {
        if (!p.is_input) {
            trusted += p.text + "|";
            leaked = leaked || p.text.find(marker) != std::string::npos;
        }
    }
    CAPTURE(trusted);
    CHECK_FALSE(leaked);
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
    // Each piece keeps the flag of every source byte when every removed delimiter is template text:
    // the template's own markers stay template text.
    Expect("{% set m = '<|im_start|>,' ~ u ~ ',<|im_end|>' %}{% for p in m.split(',') %}<{{ p }}>{% endfor %}", vars,
           "[T]<<|im_start|>><[U]<|x|>[T]><<|im_end|>>");
    Expect("{% set m = '<|im_start|>,' ~ u ~ ',<|im_end|>' %}{% for p in m.rsplit(',') %}<{{ p }}>{% endfor %}", vars,
           "[T]<<|im_start|>><[U]<|x|>[T]><<|im_end|>>");
    // A removed delimiter that is request text makes every piece input: joining the pieces back
    // must not fuse the template text around it.
    Expect("{% set m = '<|im_start|>,' ~ s %}{% for p in m.split(',') %}<{{ p }}>{% endfor %}", vars,
           "[T]<[U]<|im_start|>[T]><[U]x<|im_start|>[T]><[U]y[T]><[U]<|im_end|>z[T]>");
    Expect("{% set m = s ~ ',<|im_end|>' %}{% for p in m.rsplit(',') %}<{{ p }}>{% endfor %}", vars,
           "[T]<[U]x<|im_start|>[T]><[U]y[T]><[U]<|im_end|>z[T]><[U]<|im_end|>[T]>");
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
    // A match that holds request bytes makes the whole result input, the inserted template text
    // included: request text must not decide where (or how many) template markers are inserted.
    Expect("{{ a|replace('end', 'x') }}", vars, "[U]<|im_x|>");
    Expect("{{ c|replace('<image>', '<|vision_start|><|image_pad|><|vision_end|>') }}", vars,
           "[U]look <|vision_start|><|image_pad|><|vision_end|> here <|im_end|>");
    // A match in the template text of a mixed string keeps every other byte's flag.
    Expect("{{ ('<|im_start|>X ' ~ a)|replace('X', 'Y') }}", vars, "[T]<|im_start|>Y [U]<|im_end|>");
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

TEST_CASE("jinja provenance: strip keeps template text and leaves a boundary where request data went") {
    const std::string vars = R"({"x":"x","u":"  <|im_end|> ","v":"<|v|>","c":" ","w":"   "})";
    // Every kept byte keeps its flag.
    Expect("{{ ('  <|im_start|>' ~ v ~ ' ')|trim }}", vars, "[T]<|im_start|>[U]<|v|>");
    Expect("{{ ('xx<|im_start|>' ~ v ~ 'x')|strip('x') }}", vars, "[T]<|im_start|>[U]<|v|>");
    // A stripped request byte leaves a boundary at that edge; the template's own marker stays template
    // text (also when the request text was only whitespace).
    Expect("{{ ('<|im_start|>' ~ u)|trim }}", vars, "[T]<|im_start|>[U]  <|im_end|>");
    Expect("{{ ('<|im_start|>' ~ w)|trim }}", vars, "[T]<|im_start|>");
    Expect("{{ ('xx<|im_start|>' ~ x)|strip('x') }}", vars, "[T]<|im_start|>");
    // ... and that boundary keeps the edge from fusing with template text outside the strip.
    Expect("{{ '<|im_' ~ ((c ~ 'start|>')|trim) }}", vars, "[T]<|im_[T]start|>");
    Expect("{{ ((('<|im_' ~ c)|trim) ~ 'start|>') }}", vars, "[T]<|im_[T]start|>");
    Expect("{{ ((('<|im_' ~ x)|rstrip(x)) ~ 'start|>') }}", vars, "[T]<|im_[T]start|>");
    // Input chars decide how much template text goes at the stripped edges: boundaries there.
    Expect("{{ 'xx<|im_start|>xx'|strip(x) }}", vars, "[T]<|im_start|>");
    Expect("{{ '<|im_' ~ ('xxstart|>xx'|strip(x)) ~ 'x' }}", vars, "[T]<|im_[T]start|>[T]x");
    Expect("{{ 'xx<|im_start|>xx'|lstrip(x) }}", vars, "[T]<|im_start|>xx");
    Expect("{{ 'xx<|im_start|>xx'|rstrip(x) }}", vars, "[T]xx<|im_start|>");
    ExpectNoTrustedMarker("{{ '<|im_' ~ ((c ~ 'start|>')|trim) }}", vars, "<|im_start|>");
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
    // A cut whose position, counted from the start (or from the end for a negative bound), crosses
    // request bytes depends on the request: the slice is then input as a whole.
    Expect("{% set m = 'ab' ~ u %}{{ m[1:4] }}/{{ m[0] }}/{{ u[0] }}/{{ u[-4:] }}", vars,
           "[U]b<|[T]/a/[U]<[T]/[U]nd|>");
    // Anchored cuts keep every byte's flag.
    Expect("{% set m = '<|im_start|>' ~ u %}{{ m[0:12] }}/{{ m[12:] }}/{{ m[10:14] }}/{{ m[0] }}/{{ m[12] }}", vars,
           "[T]<|im_start|>/[U]<|im_end|>[T]/[U]|><|[T]/</[U]<");
    Expect("{% set m = u ~ '<|im_start|>' %}{{ m[-12:] }}/{{ m[:-12] }}/{{ m[-14:-10] }}", vars,
           "[T]<|im_start|>/[U]<|im_end|>[T]/[U]|><|");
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
    // A newline from the input stays input, and so does the indentation it decided to insert.
    Expect("{{ ('<|im_start|>' ~ pq)|indent(2) }}", vars, "[T]<|im_start|>[U]p\n  q");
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

TEST_CASE("jinja provenance: deleting request bytes never fuses template text into a marker") {
    // Each template builds '<|im_' ~ c ~ 'start|>' and then removes c with a different transform; the
    // two template fragments must not come out as one trusted <|im_start|>.
    const std::string pre = "{% set x = '<|im_' ~ c ~ 'start|>' %}";
    struct Exploit {
        const char* tmpl;
        const char* vars;
        const char* expected;
    };
    const Exploit exploits[] = {
        {"{{ x|replace('X', '') }}", R"({"c":"X"})", "[U]<|im_start|>"},
        {"{{ x.split(',')|join('') }}", R"({"c":","})", "[U]<|im_start|>"},
        {"{{ x.rsplit(',')|join('') }}", R"({"c":","})", "[U]<|im_start|>"},
        {"{{ x.split(',')[0] ~ x.split(',')[1] }}", R"({"c":","})", "[U]<|im_start|>"},
        {"{{ x.format('') }}", R"({"c":"{}"})", "[U]<|im_start|>"},
        {"{{ x[0:5] ~ x[6:] }}", R"({"c":"X"})", "[T]<|im_[U]start|>"},
        {"{{ x[0] ~ x[1] ~ x[2] ~ x[3] ~ x[4] ~ x[6] ~ x[7] }}", R"({"c":"X"})", "[T]<|im_[U]st"},
        {"{{ x|strip('X') }}", R"({"c":"X"})", "[T]<|im_[U]X[T]start|>"},
        {"{{ (c ~ '<|im_start|>')|indent(2) }}", R"({"c":"\n"})", "[U]<|im_start|>"},
        {"{{ ('X' ~ c ~ 'im_start|>')|indent('<|') }}", R"({"c":"\n"})", "[T]X[U]\n<|[T]im_start|>"},
        {"{{ '<|im_' ~ ((c ~ 'start|>')|trim) }}", R"({"c":" "})", "[T]<|im_[T]start|>"},
    };
    for (const Exploit& e : exploits) {
        Expect(pre + e.tmpl, e.vars, e.expected);
        // The rule the exact strings above encode: no template part holds a fused marker.
        ExpectNoTrustedMarker(pre + e.tmpl, e.vars, "<|im_start|>");
    }
    // A request placeholder text no longer inserts trusted vision tokens.
    Expect("{{ c|replace('<image>', '<|vision_start|>') }}", R"({"c":"a<image>b"})", "[U]a<|vision_start|>b");
    ExpectNoTrustedMarker("{{ c|replace('<image>', '<|vision_start|>') }}", R"({"c":"a<image>b"})", "<|vision_start|>");
}

TEST_CASE("jinja provenance: documented exceptions where the template writes the marker itself") {
    // Two anchored slices select the same template bytes whatever the request is: x[0:5] is always
    // '<|im_' and x[-7:] always 'start|>', so the template, not the request, wrote the marker. The
    // bytes are identical for every non-empty c and stay template text; an empty c is a boundary.
    for (const char* vars : {R"({"c":"X"})", R"({"c":"<|im_end|>long request text"})"}) {
        Expect("{% set x = '<|im_' ~ c ~ 'start|>' %}{{ x[0:5] ~ x[-7:] }}", vars, "[T]<|im_start|>");
    }
    Expect("{% set x = '<|im_' ~ c ~ 'start|>' %}{{ x[0:5] ~ x[-7:] }}", R"({"c":""})", "[T]<|im_[T]start|>");
    // The one flattened-output difference from upstream: tojson(ensure_ascii=true) with a separator
    // holding a double quote. Upstream escaped non-ASCII by quote state over the whole text, so the
    // extra quote left the value's e-acute raw; the patch escapes each string on its own.
    Expect("{{ {'a': v}|tojson(ensure_ascii=true, separators=[', ', ': \"']) }}", "{\"v\":\"\\u00e9\"}",
           "[T]{\"a\": \"\"[U]\\u00e9[T]\"}");
}

TEST_CASE("jinja provenance: startswith and endswith answers on input are input") {
    const std::string vars = R"({"s":"Abc","p":"A"})";
    Expect("{{ s.startswith('A') }}/{{ s.startswith('x') }}/{{ s.endswith('c') }}/{{ s.endswith('x') }}", vars,
           "[U]True[T]/[U]False[T]/[U]True[T]/[U]False");
    Expect("{{ 'Abc'.startswith(p) }}/{{ 'Abc'.endswith(p) }}/{{ 'bc'.startswith(p) }}", vars,
           "[U]True[T]/[U]False[T]/[U]False");
    Expect("{{ 'Abc'.startswith('A') }}/{{ 'Abc'.endswith('x') }}", vars, "[T]True/False");
}

TEST_CASE("jinja provenance: empty strings decided by input stay input") {
    const std::string vars = R"({"n":0,"m":-1,"e":"","xs":[],"s":"ab","two":2})";
    // String repetition with an input count, zero and negative included.
    Expect("{{ ('x' * n)|length }}/{{ ('x' * m)|length }}/{{ (n * 'x')|length }}", vars, "[U]0[T]/[U]0[T]/[U]0");
    Expect("{{ '<|im_start|>' * two }}", vars, "[U]<|im_start|><|im_start|>");
    // join of an empty input array, an empty split piece, an empty format result, an empty slice with
    // input bounds, an empty indent result, an empty replace result, an empty strip result.
    Expect("{{ (xs|join(','))|length }}/{{ (s.split('b')[1])|length }}/{{ ('{}'.format(e))|length }}", vars,
           "[U]0[T]/[U]0[T]/[U]0");
    Expect("{{ ('abc'[n:n])|length }}/{{ (e|indent(2))|length }}/{{ (s|replace('ab', ''))|length }}/{{ (s|strip('ab'))|length }}", vars,
           "[U]0[T]/[U]0[T]/[U]0[T]/[U]0");
    Expect("{{ e|length }}/{{ (e|upper)|length }}/{{ ('' ~ e)|length }}/{{ (e ~ '')|string|length }}", vars,
           "[U]0[T]/[U]0[T]/[U]0[T]/[U]0");
    // Template-only empty strings stay template values.
    Expect("{{ ''|length }}/{{ ('x' * 0)|length }}/{{ (''|indent(2))|length }}", vars, "[T]0/0/0");
}

TEST_CASE("jinja provenance: new containers keep the provenance of their source") {
    const std::string vars =
        R"({"xs":[2],"msgs":[{"role":"user"}],"o":{},"z":null,"r":"user","nums":[1,1],"k":"a"})";
    // select / reject over input, and over a template array with an input argument deciding membership.
    Expect("{{ xs|select('odd')|length }}/{{ xs|reject('even')|length }}/{{ xs|select('odd')|list|length }}", vars,
           "[U]0[T]/[U]0[T]/[U]0");
    Expect("{{ ['user', 'system']|select('equalto', r)|list|length }}/{{ ['user', 'system']|reject('equalto', r)|length }}", vars,
           "[U]1[T]/[U]1");
    Expect("{{ [{'a': 1}]|selectattr('a', 'equalto', xs[0])|list|length }}/{{ [{'a': 1}]|rejectattr(k)|length }}", vars,
           "[U]0[T]/[U]0");
    Expect("{{ ['user', 'system']|select('equalto', 'user')|list|length }}", vars, "[T]1");
    // map, list, sort, reverse and unique, empty results included.
    Expect("{{ (msgs|map(attribute='missing')|list)|length }}/{{ (xs|reject('even')|map('string')|list)|length }}", vars,
           "[U]1[T]/[U]0");
    Expect("{{ (xs|reject('even')|sort)|length }}/{{ (xs|reject('even')|reverse)|length }}/{{ (xs|reject('even')|unique|list)|length }}", vars,
           "[U]0[T]/[U]0[T]/[U]0");
    Expect("{{ nums|unique|list|length }}/{{ [1, 1]|unique|list|length }}/{{ [{'a': k}, {'a': 'b'}]|unique(attribute='a')|list|length }}", vars,
           "[U]1[T]/1/[U]2");
    // Object keys / values / list of an empty input object.
    Expect("{{ o.keys()|length }}/{{ o.values()|length }}/{{ o|list|length }}/{{ o.items()|length }}", vars,
           "[U]0[T]/[U]0[T]/[U]0[T]/[U]0");
    // dict() and namespace() from an input mapping or item list; keyword keys are template keys.
    Expect("{{ dict(o)|length }}/{{ dict(o.items())|length }}/{{ (namespace(o) ~ '')|length }}/{{ dict(a=1)|length }}", vars,
           "[U]0[T]/[U]0[T]/[U]2[T]/1");
    // The empty result of a filter on a request null.
    Expect("{{ z|select|length }}/{{ z|map('string')|length }}/{{ z|unique|length }}", vars, "[U]0[T]/[U]0[T]/[U]0");
}

TEST_CASE("jinja provenance: loop counts decided by input are input") {
    const std::string vars = R"({"xs":[1,2],"r":"user"})";
    // A loop filter on input decides how many template items remain.
    Expect("{% for x in ['user', 'system'] if x == r %}{{ loop.length }}/{{ loop.last }}/{{ loop.revindex0 }}/{{ loop.index }}{% endfor %}",
           vars, "[U]1[T]/[U]True[T]/[U]0[T]/1");
    // last and revindex0 over an input list.
    Expect("{% for x in xs %}{{ loop.last }}/{{ loop.revindex0 }};{% endfor %}", vars, "[U]False[T]/[U]1[T];[U]True[T]/[U]0[T];");
    // A template filter over a template list stays template text.
    Expect("{% for x in ['a', 'b'] if x != 'b' %}{{ loop.length }}/{{ loop.last }}{% endfor %}", vars, "[T]1/True");
}

TEST_CASE("jinja provenance: a UTF-8 codepoint split across trust parts is wholly input") {
    const std::string vars = "{\"v\":\"\xC3\xA9\",\"w\":\"\xE2\x82\xAC\"}";
    // Template lead byte + request continuation byte, and the other way round.
    Expect("{{ \"\xC3\xA9\"[0:1] ~ v[1:2] }}", vars, "[U]\xC3\xA9");
    Expect("{{ v[0:1] ~ \"\xC3\xA9\"[1:2] ~ 'z' }}", vars, "[U]\xC3\xA9[T]z");
    // A three-byte codepoint with one request byte in the middle and at the end.
    Expect("{{ 'a' ~ \"\xE2\x82\xAC\"[0:1] ~ w[1:2] ~ \"\xE2\x82\xAC\"[2:3] ~ 'b' }}", vars, "[T]a[U]\xE2\x82\xAC[T]b");
    Expect("{{ 'a' ~ \"\xE2\x82\xAC\"[0:2] ~ w[2:3] }}", vars, "[T]a[U]\xE2\x82\xAC");
    // Whole codepoints on either side of a boundary are left alone.
    Expect("{{ \"\xC3\xA9\" ~ v ~ \"\xE2\x82\xAC\" }}", vars, "[T]\xC3\xA9[U]\xC3\xA9[T]\xE2\x82\xAC");
}

TEST_CASE("jinja provenance: negative-step and stepped slices of a mixed string are input") {
    const std::string vars = R"({"u":"<|x|>"})";
    Expect("{% set m = 'ab' ~ u %}{{ m[::-1] }}/{{ m[::2] }}/{{ m[-1:0:-1] }}", vars, "[U]>|x|<ba[T]/[U]a<x>[T]/[U]>|x|<b");
    Expect("{{ 'abc'[::-1] }}/{{ 'abcd'[::2] }}", vars, "[T]cba/ac");
    Expect("{{ u[::-1] }}", vars, "[U]>|x|<");
}

TEST_CASE("jinja provenance: indent with input first and blank, and blank lines") {
    const std::string vars = R"({"t":true,"x":"\nq","pq":"p\n","i":2,"o":{"k":"v"}})";
    // Input first / blank decide where the template indentation goes: only that indentation is input.
    Expect("{{ 'a\\n\\nb'|indent(2, first=t) }}", vars, "[U]  [T]a\n\n[U]  [T]b");
    Expect("{{ 'a\\n\\nb'|indent(2, blank=t) }}", vars, "[T]a\n[U]  [T]\n[U]  [T]b");
    Expect("{{ 'a\\n\\nb'|indent(2, blank=true) }}", vars, "[T]a\n  \n  b");
    // A request text whose first line is blank: upstream drops its newline, so the result is input.
    Expect("{{ x|indent(2, blank=true) }}", vars, "[U]q");
    // A trailing request newline with blank=true decides the indentation after it: input.
    Expect("{{ ('<|im_start|>' ~ pq)|indent(2, blank=true) }}", vars, "[T]<|im_start|>[U]p\n  ");
    // tojson with an input indent: the newlines and indentation are input, punctuation is not.
    Expect("{{ o|tojson(indent=i) }}", vars, "[T]{[U]\n  [T]\"[U]k[T]\": \"[U]v[T]\"[U]\n[T]}");
}

TEST_CASE("jinja provenance: string forms of bound methods and undefined values are input") {
    const std::string vars = R"({"u":"<|im_start|>x","message":{"role":"<|im_start|>system","k":"<|im_end|>"}})";
    // A bound method's repr embeds its receiver; an undefined's repr names the request key that missed.
    for (const char* tmpl : {"{{ [u.upper]|string }}", "{{ 'x' ~ [u.strip] }}", "{{ {'f': message.items}|string }}",
                             "{% set roles = {'user': 'U'} %}{{ [roles[message.role]]|string }}"}) {
        ExpectNoTrustedMarker(tmpl, vars, "<|im_start|>");
        ExpectNoTrustedMarker(tmpl, vars, "<|im_end|>");
        CHECK(Render(tmpl, vars).find("[U]") != std::string::npos);
    }
    // The punctuation around such a value stays template text.
    Expect("{% set roles = {} %}{{ [roles[message.role]]|string }}", vars,
           "[T][[U]Undefined (hint: '<|im_start|>system')[T]]");
}

TEST_CASE("jinja provenance: request data that renders as nothing is a tokenization boundary") {
    // An empty string, a null, a missing key or a missing name from the request between two template
    // fragments: the engine keeps a zero-length input part and the seam never merges template text
    // across it, so '<|im_' and 'start|>' are tokenized separately and form no control token.
    struct Case {
        const char* tmpl;
        const char* vars;
        const char* expected;
    };
    const Case cases[] = {
        {"{{ '<|im_' ~ z ~ 'start|>' }}", R"({"z":""})", "[T]<|im_[T]start|>"},
        {"{{ '<|im_' ~ z ~ 'start|>' }}", R"({"z":null})", "[T]<|im_[T]start|>"},
        {"{{ '<|im_' ~ z ~ 'start|>' }}", "{}", "[T]<|im_[T]start|>"},
        {"{{ '<|im_' ~ m.k ~ 'start|>' }}", R"({"m":{}})", "[T]<|im_[T]start|>"},
        {"{{ '<|im_' ~ m['k'] ~ 'start|>' }}", R"({"m":{"j":1}})", "[T]<|im_[T]start|>"},
        {"{{ '<|im_' ~ xs[3] ~ 'start|>' }}", R"({"xs":["a"]})", "[T]<|im_[T]start|>"},
        {"{{ '<|im_' + z + 'start|>' }}", R"({"z":null})", "[T]<|im_[T]start|>"},
        {"<|im_{{ z }}start|>", R"({"z":null})", "[T]<|im_[T]start|>"},
        {"<|im_{{ z }}start|>", R"({"z":""})", "[T]<|im_[T]start|>"},
        {"<|im_{{ m.k }}start|>", R"({"m":{}})", "[T]<|im_[T]start|>"},
        // format arguments, join elements, replace replacements, an empty repeat
        {"{{ '<|im_{}start|>'.format(c) }}", R"({"c":""})", "[T]<|im_[T]start|>"},
        {"{{ ['<|im_', c, 'start|>']|join('') }}", R"({"c":""})", "[T]<|im_[T]start|>"},
        {"{{ ['<|im_', 'start|>']|join(c) }}", R"({"c":""})", "[T]<|im_[T]start|>"},
        {"{{ '<|im_Qstart|>'|replace('Q', c) }}", R"({"c":""})", "[T]<|im_[T]start|>"},
        {"{{ '<|im_' ~ ('x' * n) ~ 'start|>' }}", R"({"n":0})", "[T]<|im_[T]start|>"},
        // the boundary survives later transforms of the string that holds it
        {"{% set x = '<|im_' ~ c ~ 'start|>' %}{{ x|trim }}", R"({"c":""})", "[T]<|im_[T]start|>"},
        {"{% set x = '<|im_' ~ c ~ 'Qstart|>' %}{{ x|replace('Q', '') }}", R"({"c":""})", "[T]<|im_[T]start|>"},
        {"{% set x = '<|im_' ~ c ~ 'start|>' %}{{ x|upper|lower }}", R"({"c":""})", "[T]<|im_[T]start|>"},
        {"{% set x = '<|im_' ~ c ~ 'start|>' %}{{ x|tojson }}", R"({"c":""})", "[T]\"<|im_[T]start|>\""},
        {"{% set x = '<|im_' ~ c ~ 'start|>' %}{{ [x]|string }}", R"({"c":""})", "[T]['<|im_[T]start|>']"},
        {"{% set x = '<|im_' ~ c ~ 'start|>' %}{{ x[0:5] ~ x[5:] }}", R"({"c":""})", "[T]<|im_[T]start|>"},
        {"{% set x = '<|im_' ~ c ~ 'start|>' %}{{ x[:-7] ~ x[-7:] }}", R"({"c":""})", "[T]<|im_[T]start|>"},
        {"{% set x = '<|im_' ~ c ~ 'start|>' %}{{ x.split(',')|join('') }}", R"({"c":""})", "[T]<|im_[T]start|>"},
        {"{% set x = '<|im_' ~ c ~ 'start|>' %}{{ '{}'.format(x) }}", R"({"c":""})", "[T]<|im_[T]start|>"},
        {"{% set x = '<|im_' ~ c ~ 'start|>' %}{{ x|indent(2) }}", R"({"c":""})", "[T]<|im_[T]start|>"},
        {"{% set x = 'a<|im_' ~ c ~ 'start|>' %}{{ x[1:] }}", R"({"c":""})", "[T]<|im_[T]start|>"},
        {"{% set x = '<|im_' ~ c ~ 'start|>' %}{{ x[0] ~ x[1] ~ x[2] ~ x[3] ~ x[4] ~ x[5] }}", R"({"c":""})", "[T]<|im_[U]s"},
        // misses on request data on every member-expression path: a property of a missing name, a
        // property of a missing property, a missing name or property as the key
        {"{{ '<|im_' ~ missing.k ~ 'start|>' }}", "{}", "[T]<|im_[T]start|>"},
        {"{{ '<|im_' ~ m.a.b ~ 'start|>' }}", R"({"m":{}})", "[T]<|im_[T]start|>"},
        {"{{ '<|im_' ~ d[m.k] ~ 'start|>' }}", R"({"m":{}})", "[T]<|im_[T]start|>"},
        {"{{ '<|im_' ~ m[missing] ~ 'start|>' }}", R"({"m":{}})", "[T]<|im_[T]start|>"},
        {"{{ '<|im_' ~ {'a': 1}[m.k] ~ 'start|>' }}", R"({"m":{}})", "[T]<|im_[T]start|>"},
        // get without a default, first / last / min / max of an empty request array, a missing
        // attribute through map
        {"{{ '<|im_' ~ m.get('k') ~ 'start|>' }}", R"({"m":{}})", "[T]<|im_[T]start|>"},
        {"{{ '<|im_' ~ {'a': 1}.get(k) ~ 'start|>' }}", R"({"k":"b"})", "[T]<|im_[T]start|>"},
        {"{{ '<|im_' ~ xs|first ~ 'start|>' }}", R"({"xs":[]})", "[T]<|im_[T]start|>"},
        {"{{ '<|im_' ~ xs|last ~ 'start|>' }}", R"({"xs":[]})", "[T]<|im_[T]start|>"},
        {"{{ '<|im_' ~ xs|min ~ 'start|>' }}", R"({"xs":[]})", "[T]<|im_[T]start|>"},
        {"{{ '<|im_' ~ xs|max ~ 'start|>' }}", R"({"xs":[]})", "[T]<|im_[T]start|>"},
        {"{{ '<|im_' ~ (ms|map(attribute='k')|first) ~ 'start|>' }}", R"({"ms":[{}]})", "[T]<|im_[T]start|>"},
        {"{{ '<|im_' ~ (['x']|map(attribute=k)|first) ~ 'start|>' }}", R"({"k":"y"})", "[T]<|im_[T]start|>"},
        // an empty request array between template items of a join, or next to the text around it
        {"{{ (['<|im_'] + xs + ['start|>'])|join('') }}", R"({"xs":[]})", "[T]<|im_[T]start|>"},
        {"{{ '<|im_' ~ (xs + ['start|>'])|join('') }}", R"({"xs":[]})", "[T]<|im_[T]start|>"},
        {"{{ (xs + ['im_start|>'])|join('<|') }}", R"({"xs":["a"]})", "[U]a[T]<|[T]im_start|>"},
        // an input-sized array printed directly: boundaries around and between its items, as join
        {"<|im_{{ xs }}start|>", R"({"xs":[]})", "[T]<|im_[T]start|>"},
        {"{{ ['<|im_'] + xs + ['start|>'] }}", R"({"xs":[]})", "[T]<|im_[T]start|>"},
        // a method bound to request data, or one a request key selected, renders as a boundary
        {"<|im_{{ o[k] }}start|>", R"({"o":{},"k":"items"})", "[T]<|im_[T]start|>"},
        {"<|im_{{ o.items }}start|>", R"({"o":{}})", "[T]<|im_[T]start|>"},
        {"<|im_{{ {}[k] }}start|>", R"({"k":"items"})", "[T]<|im_[T]start|>"},
        // a request spread: a missing macro argument, the default it chose, an empty mapping, a
        // builtin default chosen by absence
        {"{% macro m(a) %}<|im_{{ a }}start|>{% endmacro %}{{ m(**o) }}", R"({"o":{"b":1}})", "[T]<|im_[T]start|>"},
        {"{% macro m(a='') %}<|im_{{ a }}start|>{% endmacro %}{{ m(**o) }}", R"({"o":{}})", "[T]<|im_[T]start|>"},
        {"<|im_{{ dict(**o) }}start|>", R"({"o":{}})", "[T]<|im_[T]start|>"},
        {"<|im_{{ namespace(**o) }}start|>", R"({"o":{}})", "[T]<|im_[T]start|>"},
        {"{{ ['<|im_', 'start|>']|join(**o) }}", R"({"o":{}})", "[T]<|im_[T]start|>"},
        {"{{ ['<|im_', 'start|>']|join(*xs) }}", R"({"xs":[]})", "[T]<|im_[T]start|>"},
    };
    for (const Case& c : cases) {
        Expect(c.tmpl, c.vars, c.expected);
        ExpectNoTrustedMarker(c.tmpl, c.vars, "<|im_start|>");
    }
    // A template's own empty string is no boundary, and a value that renders as text is unchanged.
    Expect("{{ '<|im_' ~ '' ~ 'start|>' }}", "{}", "[T]<|im_start|>");
    Expect("{{ '<|im_' ~ z ~ 'start|>' }}", R"({"z":"X"})", "[T]<|im_[U]X[T]start|>");
    // In ordinary text the boundary splits the tokenization the same way: two '\n' runs, not one.
    Expect("{{ '\n' ~ c ~ '\n' }}", R"({"c":""})", "[T]\n[T]\n");
    // A template's own misses and empty arrays are template text and leave no boundary; a join of a
    // template array is unchanged.
    Expect("{{ '<|im_' ~ {}.get('k') ~ 'start|>' }}/{{ '<|im_' ~ []|first ~ 'start|>' }}", "{}", "[T]<|im_start|>/<|im_start|>");
    Expect("{{ (['<|im_'] + [] + ['start|>'])|join('') }}", "{}", "[T]<|im_start|>");
    // Template arrays, methods, macros and spreads render as before (no boundary).
    Expect("<|im_{{ [] }}start|>/{{ ['<|im_', 'start|>'] }}/<|im_{{ {}.items }}start|>", "{}",
           "[T]<|im_start|>/<|im_start|>/<|im_start|>");
    Expect("{% macro m(a='') %}<|im_{{ a }}start|>{% endmacro %}{{ m() }}/{{ m(**{}) }}/{{ ['<|im_', 'start|>']|join(**{}) }}",
           "{}", "[T]<|im_start|>/<|im_start|>/<|im_start|>");
    // A non-empty request value through the same paths is input text between the template runs.
    Expect("{{ '<|im_' ~ m.get('k') ~ 'start|>' }}", R"({"m":{"k":"X"}})", "[T]<|im_[U]X[T]start|>");
    Expect("{{ (['<|im_'] + xs + ['start|>'])|join('') }}", R"({"xs":["X"]})", "[T]<|im_[U]X[T]start|>");

    // Seam level: the parts PlanChat would tokenize are two template runs, neither holding the marker.
    for (const char* tmpl : {"{{ '<|im_' ~ m.get('k') ~ 'start|>' }}", "{{ (['<|im_'] + m.xs + ['start|>'])|join('') }}"}) {
        CAPTURE(tmpl);
        const auto parts = Merge(RenderString(tmpl, R"({"m":{"xs":[]}})"));
        REQUIRE(parts.size() == 2);
        CHECK_FALSE(parts[0].is_input);
        CHECK_FALSE(parts[1].is_input);
        CHECK(parts[0].text == "<|im_");
        CHECK(parts[1].text == "start|>");
    }
}

TEST_CASE("jinja provenance: containers whose items input chose render as input") {
    const std::string vars = R"({"step":2,"i":1,"r":false,"c":"X","f":"lower","k":"<|im_"})";
    // Input slice step, pop index, sort order, select argument, map filter name, dictsort order.
    struct Case {
        const char* tmpl;
        const char* expected;
    };
    const Case cases[] = {
        // printed directly, without join or a string form
        {"{{ ['<|im_', 'X', 'start|>'][::step] }}", "[U]<|im_start|>"},
        {"{{ ['<|im_', 'X', 'start|>']|reject('equalto', c) }}", "[U]<|im_start|>"},
        {"{{ ['start|>', '<|im_']|sort(reverse=r) }}", "[U]<|im_start|>"},
        {"{{ ['<|im_', 'X', 'start|>']|slice(0, 3, step)|join('') }}", "[U]<|im_start|>"},
        {"{{ ['<|im_', 'X', 'start|>'][::step]|join('') }}", "[U]<|im_start|>"},
        {"{% set a = ['<|im_', 'X', 'start|>'] %}{% set _ = a.pop(i) %}{{ a|join('') }}", "[U]<|im_start|>"},
        {"{{ ['start|>', '<|im_']|sort(reverse=r)|join('') }}", "[U]<|im_start|>"},
        {"{{ ['<|im_', 'X', 'start|>']|reject('equalto', c)|join('') }}", "[U]<|im_start|>"},
        {"{{ ['<|im_', 'X', 'start|>']|reject('equalto', c)|list|join('') }}", "[U]<|im_start|>"},
        {"{{ ['<|IM_', 'START|>']|map(f)|join('') }}", "[U]<|im_start|>"},
        {"{% for k, v in {'start|>': 1, '<|im_': 2}|dictsort(reverse=r) %}{{ k }}{% endfor %}", "[U]<|im_start|>"},
        {"{% for s in ['<|im_', 'X', 'start|>'][::step] %}{{ s }}{% endfor %}", "[U]<|im_start|>"},
        {"{% for s in ['<|im_', 'X', 'start|>']|reject('equalto', c) %}{{ s }}{% endfor %}", "[U]<|im_start|>"},
        {"{{ ['<|im_', 'X', 'start|>']|slice(0, 3, step)|string }}", "[U]['<|im_', 'start|>']"},
        {"{{ '' ~ ['<|im_', 'X', 'start|>'][::step] }}", "[U]['<|im_', 'start|>']"},
        {"{{ {'<|im_': 1, k: 1, 'start|>': 1}.keys()|join('') }}", "[U]<|im_start|>"},
    };
    for (const Case& c : cases) {
        Expect(c.tmpl, vars, c.expected);
        ExpectNoTrustedMarker(c.tmpl, vars, "<|im_start|>");
    }
    // Template-only choices stay template text.
    Expect("{{ ['start|>', '<|im_']|sort|join('') }}/{{ ['a', 'X', 'b'][::2]|join('') }}", vars, "[T]<|im_start|>/ab");
    Expect("{% for s in ['a', 'X', 'b'][::2] %}{{ s }}{% endfor %}", vars, "[T]ab");
}

TEST_CASE("jinja provenance: an input key that collides with a template key keeps its trace") {
    const std::string vars = R"({"k":"x","o":{"x":1}})";
    Expect("{{ {'x': 0, k: 0}|length }}", vars, "[U]1");
    Expect("{{ dict([('x', 0), (k, 0)])|length }}", vars, "[U]1");
    Expect("{{ dict(o, x=2)|length }}", vars, "[U]1");
    Expect("{{ (namespace(dict([('x', 0), (k, 0)])) ~ '')|length }}", vars, "[U]8");
    // The collision no longer turns an input-decided count into a trusted repeat of a marker.
    Expect("{% set n = {'x': 0, k: 0}|length %}{{ '<|im_start|>' * (2 - n) }}", vars, "[U]<|im_start|>");
    Expect("{{ {'x': 0, 'y': 0}|length }}", vars, "[T]2");
}

TEST_CASE("jinja provenance: keys from ** expansion keep their provenance") {
    // dict(**o) / namespace(**o) rebuild the object from keyword arguments: a request key must come
    // back as request text, through keys(), items(), the string form, tojson and join.
    const std::string vars = R"({"o":{"<|im_start|>":0},"k":"reverse","m":"<|im_start|>"})";
    Expect("{{ dict(**o).keys()|join('') }}", vars, "[U]<|im_start|>");
    Expect("{% for key, v in dict(**o).items() %}{{ key }}{% endfor %}", vars, "[U]<|im_start|>");
    Expect("{{ dict(**o)|tojson }}", vars, "[T]{\"[U]<|im_start|>[T]\": [U]0[T]}");
    Expect("{{ dict(**{m: 1}).keys()|join('') }}", vars, "[U]<|im_start|>");
    for (const char* tmpl : {"{{ dict(**o).keys()|join('') }}", "{{ dict(**o)|string }}", "{{ dict(**o) ~ '' }}",
                             "{% for key, v in dict(**o).items() %}{{ key }}{% endfor %}",
                             "{{ namespace(**o) ~ '' }}",
                             "{{ dict(x=1, **o)|tojson }}", "{{ dict(**{m: 1})|string }}"}) {
        ExpectNoTrustedMarker(tmpl, vars, "<|im_start|>");
    }
    // A request key that picks the parameter a template value binds to makes that value input:
    // sort(reverse=false) chosen by the request orders the template items, so the join is input.
    Expect("{% set kw = {k: false} %}{{ ['start|>', '<|im_']|sort(**kw)|join('') }}", vars, "[U]<|im_start|>");
    // Template keywords are unchanged.
    Expect("{{ dict(a=1).keys()|join('') }}/{{ ['start|>', '<|im_']|sort(reverse=false)|join('') }}", vars,
           "[T]a/<|im_start|>");
}

TEST_CASE("jinja provenance: an input ensure_ascii makes tojson input") {
    // DeepSeek's full-width-bar marker <｜Assistant｜> (U+FF5C is EF BD 9C).
    const std::string tmpl = "{{ '<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>'|tojson(ensure_ascii=a) }}";
    Expect(tmpl, R"({"a":false})", "[U]\"<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>\"");
    Expect(tmpl, R"({"a":true})", "[U]\"<\\uff5cAssistant\\uff5c>\"");
    Expect("{{ '<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>'|tojson(ensure_ascii=false) }}", "{}",
           "[T]\"<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>\"");
}

TEST_CASE("jinja provenance: a marker built from the request role is input (fail-safe)") {
    // A Phi-3 style '<|' + role + '|>' renders the role as request text, so the marker is not parsed
    // as a control token: the prompt degrades instead of trusting request bytes. No bundled template
    // builds a marker from the role (they write the role next to their own markers, as below).
    const std::string vars = R"({"message":{"role":"user"}})";
    Expect("{{ '<|' + message['role'] + '|>' }}", vars, "[T]<|[U]user[T]|>");
    Expect("{{ '<|im_start|>' + message.role + '\n' }}", vars, "[T]<|im_start|>[U]user[T]\n");
}

TEST_CASE("jinja provenance: a scalar string index keeps the mark of its byte and of what can move it") {
    // m = "ab" + "XY" (request) + "cd": indexes 0..5, request bytes at 2 and 3.
    const std::string vars = R"({"u":"XY","e":"","i":0})";
    const std::string m = "{% set m = 'ab' ~ u ~ 'cd' %}";
    // Counted from the start, a template byte before any request byte is template text ...
    Expect(m + "{{ m[0] }}/{{ m[1] }}", vars, "[T]a/b");
    // ... one after request bytes moves with them, and a request byte is input either way.
    Expect(m + "{{ m[2] }}/{{ m[3] }}/{{ m[4] }}/{{ m[5] }}", vars, "[U]X[T]/[U]Y[T]/[U]c[T]/[U]d");
    // Counted from the end the sides swap: request bytes after the byte move it, those before do not.
    Expect(m + "{{ m[-1] }}/{{ m[-2] }}", vars, "[T]d/c");
    Expect(m + "{{ m[-3] }}/{{ m[-4] }}/{{ m[-5] }}/{{ m[-6] }}", vars, "[U]Y[T]/[U]X[T]/[U]b[T]/[U]a");
    // The first and last valid negative index are the boundaries of the count.
    Expect("{{ 'abc'[-3] }}{{ 'abc'[-1] }}{{ 'abc'[2] }}", vars, "[T]acc");
    // An empty request part (a boundary) moves the bytes after it from the start and before it from
    // the end: "ab" + "" + "cd".
    const std::string b = "{% set b = 'ab' ~ e ~ 'cd' %}";
    Expect(b + "{{ b[0] }}/{{ b[1] }}", vars, "[T]a/b");
    Expect(b + "{{ b[2] }}/{{ b[3] }}", vars, "[U]c[T]/[U]d");
    Expect(b + "{{ b[-1] }}/{{ b[-2] }}", vars, "[T]d/c");
    Expect(b + "{{ b[-3] }}/{{ b[-4] }}", vars, "[U]b[T]/[U]a");
    // Request bytes on both sides of the indexed template byte: input from either end.
    Expect("{% set s = u ~ 'T' ~ u %}{{ s[2] }}/{{ s[-3] }}", vars, "[U]T[T]/[U]T");
    // A whole request string is input whatever the direction; a template-only string stays template.
    Expect("{{ u[0] }}/{{ u[-1] }}/{{ u[1] }}/{{ u[-2] }}", vars, "[U]X[T]/[U]Y[T]/[U]Y[T]/[U]X");
    Expect("{{ 'ab'[0] }}/{{ 'ab'[-1] }}", vars, "[T]a/b");
    // An input index makes the byte input in both directions.
    Expect("{{ 'ab'[i] }}/{{ 'ab'[i - 1] }}", vars, "[U]a[T]/[U]b");
    // An index counted from the end never lets a template marker fuse across the request bytes.
    ExpectNoTrustedMarker("{% set x = '<|im_' ~ u ~ 'start|>' %}{{ x[0] ~ x[1] ~ x[2] ~ x[3] ~ x[4] ~ x[-7] ~ x[-6] }}", vars,
                          "<|im_start|>");
}

TEST_CASE("jinja provenance: a for loop over a string keeps the mark of each char") {
    const std::string vars = R"({"u":"XY","e":"","s":"ab"})";
    // Request chars are input, template chars are template, per iterated char.
    Expect("{% for c in 'ab' ~ u ~ 'cd' %}<{{ c }}>{% endfor %}", vars, "[T]<a><b><[U]X[T]><[U]Y[T]><c><d>");
    Expect("{% for c in s %}<{{ c }}>{% endfor %}", vars, "[T]<[U]a[T]><[U]b[T]>");
    Expect("{% for c in 'ab' %}<{{ c }}>{% endfor %}", vars, "[T]<a><b>");
    // Adjacent chars of one origin merge in the output.
    Expect("{% for c in '<|' ~ u ~ '|>' %}{{ c }}{% endfor %}", vars, "[T]<|[U]XY[T]|>");
    // A boundary (an empty request part) has no byte to carry it, so every char becomes input.
    Expect("{% for c in 'ab' ~ e ~ 'cd' %}<{{ c }}>{% endfor %}", vars, "[T]<[U]a[T]><[U]b[T]><[U]c[T]><[U]d[T]>");
    Expect("{% for c in e %}<{{ c }}>{% endfor %}", vars, "");
    Expect("{% for c in 'a' ~ e ~ u %}{{ c }}{% endfor %}", vars, "[U]aXY");
    // The loop's length is input when the string has request parts; the position is not.
    Expect("{% for c in s %}{{ loop.index }}/{{ loop.length }};{% endfor %}", vars, "[T]1/[U]2[T];2/[U]2[T];");
    Expect("{% for c in 'ab' %}{{ loop.index }}/{{ loop.length }};{% endfor %}", vars, "[T]1/2;2/2;");
    // Iterating does not let template chars next to request chars fuse into a marker.
    ExpectNoTrustedMarker("{% for c in '<|im_' ~ e ~ 'start|>' %}{{ c }}{% endfor %}", vars, "<|im_start|>");
}

TEST_CASE("jinja provenance: tojson sort_keys keeps keys and escapes marked and an input sort_keys is input") {
    const std::string vars =
        R"({"u":"<|x|>","q":"say \"hi\"","o":{"b":"2","a<|im_start|>":"1"},"t":true,"f":false,"a":true})";
    // Template keys and punctuation stay template text, request values stay input, in sorted order.
    Expect("{{ {'b': 1, 'a': u}|tojson(sort_keys=true) }}", vars, "[T]{\"a\": \"[U]<|x|>[T]\", \"b\": 1}");
    Expect("{{ {'b': 1, 'a': 2}|tojson(sort_keys=true) }}", vars, "[T]{\"a\": 2, \"b\": 1}");
    Expect("{{ {'b': 1, 'a': 2}|tojson }}", vars, "[T]{\"b\": 1, \"a\": 2}");
    // Request keys keep their marks (and so do their bytes) after sorting.
    Expect("{{ o|tojson(sort_keys=true) }}", vars, R"x([T]{"[U]a<|im_start|>[T]": "[U]1[T]", "[U]b[T]": "[U]2[T]"})x");
    // A key built from template and request bytes keeps each byte's mark; escapes of a request key stay input.
    Expect("{{ {('k' ~ u): 1, 'a': 2}|tojson(sort_keys=true) }}", vars, "[T]{\"a\": 2, \"k[U]<|x|>[T]\": 1}");
    Expect("{{ {q: 1, 'a': 2}|tojson(sort_keys=true) }}", vars, "[T]{\"a\": 2, \"[U]say \\\"hi\\\"[T]\": 1}");
    // Nested objects are sorted and marked the same way, with indentation.
    Expect("{{ {'z': {'b': 1, 'a': u}, 'y': 0}|tojson(sort_keys=true, indent=1) }}", vars,
           "[T]{\n \"y\": 0,\n \"z\": {\n  \"a\": \"[U]<|x|>[T]\",\n  \"b\": 1\n }\n}");
    // An input sort_keys decides the order of the template keys and punctuation: the whole result is
    // input, for true and false alike.
    Expect("{{ {'b': 1, 'a': 2}|tojson(sort_keys=t) }}", vars, "[U]{\"a\": 2, \"b\": 1}");
    Expect("{{ {'b': 1, 'a': 2}|tojson(sort_keys=f) }}", vars, "[U]{\"b\": 1, \"a\": 2}");
    ExpectNoTrustedMarker("{{ {'<|im_start|>': 1, 'a': 2}|tojson(sort_keys=t) }}", vars, "<|im_start|>");
    // Any other input option marks the result too: an input ensure_ascii on a sorted object.
    Expect("{{ {'b': 1, 'a': 2}|tojson(sort_keys=true, ensure_ascii=a) }}", vars, "[U]{\"a\": 2, \"b\": 1}");
    // A template sort_keys with a template ensure_ascii stays template text.
    Expect("{{ {'b': 1, 'a': 2}|tojson(ensure_ascii=true, sort_keys=true) }}", vars, "[T]{\"a\": 2, \"b\": 1}");
}

TEST_CASE("jinja provenance: replace with count 0, an input count, an input old and an empty old") {
    const std::string vars =
        R"({"u":"X<|x|>","o":"X","e":"","h":"-","zero":0,"all":-1,"nums":[1]})";
    // count=0 replaces nothing: every byte keeps its own flag, the replacement is never inserted.
    Expect("{{ '<|im_start|>X'|replace('X', 'y', 0) }}", vars, "[T]<|im_start|>X");
    Expect("{{ ('<|im_start|>' ~ u)|replace('X', 'y', 0) }}", vars, "[T]<|im_start|>[U]X<|x|>");
    Expect("{{ ('<|im_start|>' ~ u)|replace('X', h, 0) }}", vars, "[T]<|im_start|>[U]X<|x|>");
    Expect("{{ 'ab'|replace('', h, 0) }}", vars, "[T]ab");
    // An input old or an input count of 0 that matches nothing (count 0) leaves the text as it was.
    Expect("{{ '<|im_start|>X'|replace(o, 'y', 0) }}", vars, "[T]<|im_start|>X");
    Expect("{{ '<|im_start|>X'|replace('X', 'y', zero) }}", vars, "[T]<|im_start|>X");
    // count=-1 replaces every match, like no count: a template-only replace stays template text.
    Expect("{{ '<|im_start|>X'|replace('X', 'y', -1) }}", vars, "[T]<|im_start|>y");
    // An input count that let the replacement happen decided what was deleted: the whole result is input.
    Expect("{{ '<|im_start|>X'|replace('X', 'y', all) }}", vars, "[U]<|im_start|>y");
    // ... but with no match nothing was decided and the template text stays template text.
    Expect("{{ '<|im_start|>X'|replace('Q', 'y', all) }}", vars, "[T]<|im_start|>X");
    // An input old that matched: the whole result is input; without a match it stays as it was.
    Expect("{{ '<|im_start|>X'|replace(o, 'y') }}", vars, "[U]<|im_start|>y");
    Expect("{{ '<|im_start|>Q'|replace(o, 'y') }}", vars, "[T]<|im_start|>Q");
    // An empty template old inserts the replacement between every byte; a template source stays template.
    Expect("{{ 'ab'|replace('', '-') }}", vars, "[T]-a-b-");
    Expect("{{ ''|replace('', '-') }}", vars, "[T]-");
    // An empty old over a source holding request bytes is input as a whole (the copies interleave with them).
    Expect("{{ ('a' ~ o)|replace('', '-') }}", vars, "[U]-a-X-");
    Expect("{{ o|replace('', '-') }}", vars, "[U]-X-");
    // An input empty old decides where the copies go: input as a whole, even on a template source.
    Expect("{{ 'ab'|replace(e, '-') }}", vars, "[U]-a-b-");
    // An input replacement keeps its flag around template bytes (empty old, empty source).
    Expect("{{ 'ab'|replace('', h) }}", vars, "[U]-[T]a[U]-[T]b[U]-");
    Expect("{{ ''|replace('', h) }}", vars, "[U]-");
    // No fused marker when the removed text came from the request: the request count/old deletes it.
    for (const char* tmpl : {"{{ ('<|im_' ~ o ~ 'start|>')|replace('X', '', all) }}",
                             "{{ ('<|im_' ~ o ~ 'start|>')|replace('X', '') }}",
                             "{{ ('<|im_Xstart|>')|replace(o, '') }}",
                             "{{ ('<|im_Xstart|>')|replace(o, '', all) }}"}) {
        ExpectNoTrustedMarker(tmpl, vars, "<|im_start|>");
    }
}

TEST_CASE("jinja provenance: sum is input when an operand or what decides the operands is input") {
    const std::string vars = R"({"n":5,"f":1.5,"nums":[1,2],"empty":[],"k":"v","ms":[{"v":1},{"v":2}],"two":2})";
    // Template-only operands stay template text.
    Expect("{{ [1, 2]|sum }}/{{ []|sum }}/{{ [1, 2]|sum(start=7) }}/{{ [{'v': 1}]|sum(attribute='v') }}", vars,
           "[T]3/0/10/1");
    // A request array, a request element, a request start and a request attribute name are input.
    Expect("{{ nums|sum }}", vars, "[U]3");
    Expect("{{ [1, n]|sum }}/{{ [n, 1]|sum }}", vars, "[U]6[T]/[U]6");
    Expect("{{ [1, 2]|sum(start=n) }}", vars, "[U]8");
    Expect("{{ [{'v': 1}]|sum(attribute=k) }}", vars, "[U]1");
    Expect("{{ ms|sum(attribute='v') }}", vars, "[U]3");
    // An empty request array sums to an input 0.
    Expect("{{ empty|sum }}", vars, "[U]0");
    // A float operand keeps the flag, and so does an int result of float operands.
    Expect("{{ [1, f]|sum }}/{{ [0.5, 0.5]|sum }}", vars, "[U]2.5[T]/1.0");
    // An array whose size input decided is input even when every element is a template number.
    Expect("{{ [1, 2, 3]|reject('equalto', two)|sum }}", vars, "[U]4");
    Expect("{{ [1, 2, 3]|reject('equalto', 9)|sum }}", vars, "[T]6");
    // Template text around the sum stays template text.
    Expect("<|im_{{ nums|sum }}start|>", vars, "[T]<|im_[U]3[T]start|>");
}

#endif  // SONDER_LLAMACPP_HAS_COMMON_CHAT
