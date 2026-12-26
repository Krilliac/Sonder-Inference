#include "cplm_sidecar.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <utility>

#include "cplm_sidecar_avx2_internal.hpp"

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && !defined(_M_ARM64) && !defined(_M_ARM64EC)
#include <intrin.h>
#endif

namespace sonder::backends::llamacpp {

namespace {

[[nodiscard]] bool DetectCplmAvx2FmaOnce() noexcept {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
    const bool osxsave = (ecx & (1u << 27u)) != 0u;
    const bool avx = (ecx & (1u << 28u)) != 0u;
    const bool fma = (ecx & (1u << 12u)) != 0u;
    if (!osxsave || !avx || !fma) {
        return false;
    }
    unsigned int xcr0_lo = 0, xcr0_hi = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 0x6u) != 0x6u) {
        return false;
    }
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
    return (ebx & (1u << 5u)) != 0u;
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && !defined(_M_ARM64) && !defined(_M_ARM64EC)
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 0);
    if (info[0] < 7) {
        return false;
    }
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool avx = (info[2] & (1 << 28)) != 0;
    const bool fma = (info[2] & (1 << 12)) != 0;
    if (!osxsave || !avx || !fma) {
        return false;
    }
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ULL) != 0x6ULL) {
        return false;
    }
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#else
    return false;
#endif
}

[[nodiscard]] bool HasCplmAvx2FmaSupport() noexcept {
    static const bool supported = DetectCplmAvx2FmaOnce();
    return supported;
}

void ScalarPackCplmQ8_0(const float* src, std::size_t num_blocks32, CplmPointerBlockQ8_0* dst) noexcept {
    for (std::size_t b = 0; b < num_blocks32; ++b) {
        const float* x = src + b * 32u;
        float amax = 0.0F;
        bool nonfinite = false;
        for (std::size_t i = 0; i < 32u; ++i) {
            if (!std::isfinite(x[i])) {
                nonfinite = true;
                break;
            }
            amax = std::max(amax, std::fabs(x[i]));
        }
        if (nonfinite) {
            dst[b].d = std::numeric_limits<float>::quiet_NaN();
            std::memset(dst[b].qs, 0, sizeof(dst[b].qs));
            continue;
        }
        const float d = amax / 127.0F;
        const float inv = (d >= 1.17549435e-38F) ? (1.0F / d) : 0.0F;
        dst[b].d = d;
        for (std::size_t i = 0; i < 32u; ++i) {
            const float r = std::clamp(x[i] * inv, -127.0F, 127.0F);
            const int q = static_cast<int>(std::nearbyint(r));
            dst[b].qs[i] = static_cast<std::int8_t>(std::clamp(q, -127, 127));
        }
    }
}

[[nodiscard]] float ScalarDotCplmQ8_0(const CplmPointerBlockQ8_0* a, const CplmPointerBlockQ8_0* b,
                                      std::size_t num_blocks32) noexcept {
    float sum = 0.0F;
    for (std::size_t i = 0; i < num_blocks32; ++i) {
        int acc = 0;
        for (std::size_t j = 0; j < 32u; ++j) {
            acc += static_cast<int>(a[i].qs[j]) * static_cast<int>(b[i].qs[j]);
        }
        sum += static_cast<float>(acc) * (a[i].d * b[i].d);
    }
    return sum;
}

void ScalarPointerDotsCplmQ8_0(const CplmPointerBlockQ8_0* q_blocks, const CplmPointerBlockQ8_0* keys,
                               std::size_t n_keys, std::size_t num_blocks32, float scale,
                               float* out_scores) noexcept {
    for (std::size_t j = 0; j < n_keys; ++j) {
        out_scores[j] = scale * ScalarDotCplmQ8_0(q_blocks, keys + j * num_blocks32, num_blocks32);
    }
}

// ---- Numeric helpers ----

[[nodiscard]] inline float Softplus(float x) noexcept {
    if (x > 20.0F) return x;
    if (x < -20.0F) return std::exp(x);
    return std::log1p(std::exp(x));
}

[[nodiscard]] inline float Silu(float x) noexcept {
    if (x >= 0.0F) {
        const float e = std::exp(-x);
        return x / (1.0F + e);
    }
    const float e = std::exp(x);
    return x * e / (1.0F + e);
}

[[nodiscard]] inline float LogSigmoid(float x) noexcept {
    if (x >= 0.0F) {
        return -std::log1p(std::exp(-x));
    }
    return x - std::log1p(std::exp(x));
}

[[nodiscard]] inline float Sigmoid(float x) noexcept {
    if (x >= 0.0F) {
        const float e = std::exp(-x);
        return 1.0F / (1.0F + e);
    }
    const float e = std::exp(x);
    return e / (1.0F + e);
}

[[nodiscard]] inline float LogAddExp(float a, float b) noexcept {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    if (a == neg_inf) return b;
    if (b == neg_inf) return a;
    if (a >= b) {
        return a + std::log1p(std::exp(b - a));
    }
    return b + std::log1p(std::exp(a - b));
}

[[nodiscard]] inline float Bf16ToFp32Cplm(std::uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16u);
}

[[nodiscard]] inline float Fp16ToFp32Cplm(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h >> 15u) << 31u;
    const std::uint32_t exp = (static_cast<std::uint32_t>(h) >> 10u) & 0x1Fu;
    const std::uint32_t mant = static_cast<std::uint32_t>(h) & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign);
        }
        // Subnormal IEEE FP16 -> normalized FP32.
        float v = std::ldexp(static_cast<float>(mant), -24);
        return sign != 0u ? -v : v;
    }
    if (exp == 31u) {
        const std::uint32_t u = sign | 0x7F800000u | (mant << 13u);
        return std::bit_cast<float>(u);
    }
    const std::uint32_t u = sign | ((exp + 112u) << 23u) | (mant << 13u);
    return std::bit_cast<float>(u);
}

[[nodiscard]] inline void RmsNormInPlace(float* x, const float* weight_opt, std::size_t dim, float eps) noexcept {
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        const double v = static_cast<double>(x[i]);
        sum_sq += v * v;
    }
    const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(dim) + static_cast<double>(eps)));
    if (weight_opt != nullptr) {
        for (std::size_t i = 0; i < dim; ++i) {
            x[i] = (x[i] * inv_rms) * weight_opt[i];
        }
    } else {
        for (std::size_t i = 0; i < dim; ++i) {
            x[i] *= inv_rms;
        }
    }
}

// Split-half RoPE matching `modeling_orrery.py:apply_rope`:
//   x1 = x[0..half), x2 = x[half..dim)
//   out[i]        = x1 * cos - x2 * sin
//   out[i + half] = x2 * cos + x1 * sin
inline void ApplySplitHalfRopeInPlace(float* x, std::size_t rope_dim, std::int32_t doc_pos,
                                      std::span<const float> inv_freq) noexcept {
    const std::size_t half = rope_dim / 2u;
    const float pos = static_cast<float>(doc_pos);
    for (std::size_t i = 0; i < half; ++i) {
        const float angle = pos * inv_freq[i];
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float x1 = x[i];
        const float x2 = x[i + half];
        x[i] = x1 * c - x2 * s;
        x[i + half] = x2 * c + x1 * s;
    }
}

[[nodiscard]] inline std::uint64_t ReadLeU64(const std::uint8_t* p) noexcept {
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<std::uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

[[nodiscard]] inline std::int64_t ReadLeI64(const std::uint8_t* p) noexcept {
    return std::bit_cast<std::int64_t>(ReadLeU64(p));
}

[[nodiscard]] inline std::uint16_t ReadLeU16(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(static_cast<std::uint16_t>(p[0]) |
                                      (static_cast<std::uint16_t>(p[1]) << 8u));
}

[[nodiscard]] inline std::uint32_t ReadLeU32(const std::uint8_t* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8u) |
           (static_cast<std::uint32_t>(p[2]) << 16u) |
           (static_cast<std::uint32_t>(p[3]) << 24u);
}

[[nodiscard]] inline std::int32_t ReadLeI32(const std::uint8_t* p) noexcept {
    return std::bit_cast<std::int32_t>(ReadLeU32(p));
}

// ---- Strict minimal JSON parser for safetensors header ----

struct JsonValue {
    enum class Kind { Null, Bool, Int, String, Array, Object };
    Kind kind = Kind::Null;
    bool bool_val = false;
    std::uint64_t uint_val = 0;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::map<std::string, JsonValue> obj_val;
};

class StrictJsonParser {
public:
    StrictJsonParser(const char* data, std::size_t size) : data_(data), size_(size) {}

    bool Parse(JsonValue& out, std::string& err) {
        SkipWs();
        if (!ParseValue(out, 0, err)) {
            return false;
        }
        SkipWs();
        if (pos_ != size_) {
            err = "trailing bytes after safetensors JSON header";
            return false;
        }
        return true;
    }

private:
    static constexpr int kMaxDepth = 16;

    void SkipWs() noexcept {
        while (pos_ < size_) {
            const char c = data_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    static bool ParseHex4(const char* p, std::uint32_t& out) noexcept {
        std::uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = p[i];
            std::uint32_t d = 0;
            if (c >= '0' && c <= '9') d = static_cast<std::uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<std::uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = static_cast<std::uint32_t>(c - 'A' + 10);
            else return false;
            v = (v << 4u) | d;
        }
        out = v;
        return true;
    }

    static void AppendUtf8(std::string& s, std::uint32_t cp) {
        if (cp <= 0x7Fu) {
            s.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            s.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            s.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            s.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool ParseString(std::string& out, std::string& err) {
        if (pos_ >= size_ || data_[pos_] != '"') {
            err = "expected JSON string";
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < size_) {
            const unsigned char uc = static_cast<unsigned char>(data_[pos_++]);
            if (uc == '"') {
                return true;
            }
            if (uc < 0x20u) {
                err = "unescaped control character in JSON string";
                return false;
            }
            if (uc == '\\') {
                if (pos_ >= size_) {
                    err = "truncated JSON escape";
                    return false;
                }
                const char esc = data_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > size_) {
                            err = "truncated \\u escape";
                            return false;
                        }
                        std::uint32_t cp = 0;
                        if (!ParseHex4(data_ + pos_, cp)) {
                            err = "invalid \\u hex escape";
                            return false;
                        }
                        pos_ += 4;
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos_ + 6 > size_ || data_[pos_] != '\\' || data_[pos_ + 1] != 'u') {
                                err = "unpaired UTF-16 high surrogate in JSON string";
                                return false;
                            }
                            std::uint32_t low = 0;
                            if (!ParseHex4(data_ + pos_ + 2, low) || low < 0xDC00u || low > 0xDFFFu) {
                                err = "invalid UTF-16 low surrogate in JSON string";
                                return false;
                            }
                            pos_ += 6;
                            cp = 0x10000u + (((cp - 0xD800u) << 10u) | (low - 0xDC00u));
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            err = "unexpected UTF-16 low surrogate in JSON string";
                            return false;
                        }
                        AppendUtf8(out, cp);
                        break;
                    }
                    default:
                        err = "invalid JSON escape sequence";
                        return false;
                }
            } else {
                out.push_back(static_cast<char>(uc));
            }
        }
        err = "unterminated JSON string";
        return false;
    }

    bool ParseUInt(std::uint64_t& out, std::string& err) {
        if (pos_ >= size_) {
            err = "expected JSON integer";
            return false;
        }
        const char first = data_[pos_];
        if (first < '0' || first > '9') {
            err = "expected non-negative JSON integer";
            return false;
        }
        if (first == '0' && pos_ + 1 < size_ && data_[pos_ + 1] >= '0' && data_[pos_ + 1] <= '9') {
            err = "leading zero in JSON integer";
            return false;
        }
        std::uint64_t v = 0;
        while (pos_ < size_) {
            const char c = data_[pos_];
            if (c < '0' || c > '9') break;
            const std::uint64_t d = static_cast<std::uint64_t>(c - '0');
            if (v > (std::numeric_limits<std::uint64_t>::max() - d) / 10u) {
                err = "JSON integer overflow";
                return false;
            }
            v = v * 10u + d;
            ++pos_;
        }
        if (pos_ < size_ && (data_[pos_] == '.' || data_[pos_] == 'e' || data_[pos_] == 'E')) {
            err = "floating-point numbers are not allowed in safetensors header";
            return false;
        }
        out = v;
        return true;
    }

    bool ParseValue(JsonValue& out, int depth, std::string& err) {
        if (depth > kMaxDepth) {
            err = "JSON nesting depth exceeded";
            return false;
        }
        SkipWs();
        if (pos_ >= size_) {
            err = "unexpected end of JSON header";
            return false;
        }
        const char c = data_[pos_];
        if (c == '{') {
            ++pos_;
            out = JsonValue{};
            out.kind = JsonValue::Kind::Object;
            SkipWs();
            if (pos_ < size_ && data_[pos_] == '}') {
                ++pos_;
                return true;
            }
            while (true) {
                SkipWs();
                std::string key;
                if (!ParseString(key, err)) return false;
                if (out.obj_val.find(key) != out.obj_val.end()) {
                    err = "duplicate key '" + key + "' in safetensors JSON header";
                    return false;
                }
                SkipWs();
                if (pos_ >= size_ || data_[pos_] != ':') {
                    err = "expected ':' after JSON object key";
                    return false;
                }
                ++pos_;
                JsonValue val;
                if (!ParseValue(val, depth + 1, err)) return false;
                out.obj_val.emplace(std::move(key), std::move(val));
                SkipWs();
                if (pos_ >= size_) {
                    err = "unterminated JSON object";
                    return false;
                }
                if (data_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (data_[pos_] == '}') {
                    ++pos_;
                    return true;
                }
                err = "expected ',' or '}' in JSON object";
                return false;
            }
        }
        if (c == '[') {
            ++pos_;
            out = JsonValue{};
            out.kind = JsonValue::Kind::Array;
            SkipWs();
            if (pos_ < size_ && data_[pos_] == ']') {
                ++pos_;
                return true;
            }
            while (true) {
                JsonValue elem;
                if (!ParseValue(elem, depth + 1, err)) return false;
                out.arr_val.push_back(std::move(elem));
                SkipWs();
                if (pos_ >= size_) {
                    err = "unterminated JSON array";
                    return false;
                }
                if (data_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (data_[pos_] == ']') {
                    ++pos_;
                    return true;
                }
                err = "expected ',' or ']' in JSON array";
                return false;
            }
        }
        if (c == '"') {
            out = JsonValue{};
            out.kind = JsonValue::Kind::String;
            return ParseString(out.str_val, err);
        }
        if (c >= '0' && c <= '9') {
            out = JsonValue{};
            out.kind = JsonValue::Kind::Int;
            return ParseUInt(out.uint_val, err);
        }
        if (pos_ + 4 <= size_ && std::memcmp(data_ + pos_, "null", 4) == 0) {
            pos_ += 4;
            out = JsonValue{};
            out.kind = JsonValue::Kind::Null;
            return true;
        }
        if (pos_ + 4 <= size_ && std::memcmp(data_ + pos_, "true", 4) == 0) {
            pos_ += 4;
            out = JsonValue{};
            out.kind = JsonValue::Kind::Bool;
            out.bool_val = true;
            return true;
        }
        if (pos_ + 5 <= size_ && std::memcmp(data_ + pos_, "false", 5) == 0) {
            pos_ += 5;
            out = JsonValue{};
            out.kind = JsonValue::Kind::Bool;
            out.bool_val = false;
            return true;
        }
        err = "unexpected token in safetensors JSON header";
        return false;
    }

    const char* data_;
    std::size_t size_;
    std::size_t pos_ = 0;
};

struct TensorEntry {
    std::string dtype;
    std::size_t elem_bytes = 0;
    std::vector<std::uint64_t> shape;
    std::uint64_t begin = 0;
    std::uint64_t end = 0;
};

[[nodiscard]] bool ParseBoolMeta(const std::map<std::string, std::string>& meta, const char* key,
                                 bool default_val, bool& out, std::string& err) {
    const auto it = meta.find(key);
    if (it == meta.end()) {
        out = default_val;
        return true;
    }
    if (it->second == "1") {
        out = true;
        return true;
    }
    if (it->second == "0") {
        out = false;
        return true;
    }
    err = std::string("CPLM metadata '") + key + "' must be '0' or '1', got '" + it->second + "'";
    return false;
}

[[nodiscard]] bool ParseU64Strict(const std::string& s, std::uint64_t& out) noexcept {
    if (s.empty()) return false;
    std::uint64_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        const std::uint64_t d = static_cast<std::uint64_t>(c - '0');
        if (v > (std::numeric_limits<std::uint64_t>::max() - d) / 10u) return false;
        v = v * 10u + d;
    }
    out = v;
    return true;
}

[[nodiscard]] bool ParseI32Strict(const std::string& s, std::int32_t& out) noexcept {
    if (s.empty()) return false;
    bool neg = false;
    std::size_t idx = 0;
    if (s[0] == '-') {
        neg = true;
        idx = 1;
    }
    if (idx >= s.size()) return false;
    std::uint64_t mag = 0;
    for (; idx < s.size(); ++idx) {
        const char c = s[idx];
        if (c < '0' || c > '9') return false;
        mag = mag * 10u + static_cast<std::uint64_t>(c - '0');
        if (mag > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) + (neg ? 1u : 0u)) {
            return false;
        }
    }
    if (neg) {
        out = (mag == static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) + 1u)
                  ? std::numeric_limits<std::int32_t>::min()
                  : -static_cast<std::int32_t>(mag);
    } else {
        out = static_cast<std::int32_t>(mag);
    }
    return true;
}

[[nodiscard]] bool ParseDoubleStrict(const std::string& s, double& out) noexcept {
    if (s.empty()) return false;
    char* end_ptr = nullptr;
    const double v = std::strtod(s.c_str(), &end_ptr);
    if (end_ptr != s.c_str() + s.size() || !std::isfinite(v)) {
        return false;
    }
    out = v;
    return true;
}

[[nodiscard]] bool CheckedMulSize(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (a == 0u || b == 0u) {
        out = 0u;
        return true;
    }
    if (a > std::numeric_limits<std::uint64_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

[[nodiscard]] bool DecodeTensorToFp32(const std::string& name, const TensorEntry& entry,
                                      const std::uint8_t* payload,
                                      const std::vector<std::uint64_t>& expected_shape,
                                      std::vector<float>& out, std::string& err) {
    if (entry.shape != expected_shape) {
        err = "CPLM tensor '" + name + "' has unexpected shape (rank " +
              std::to_string(entry.shape.size()) + " vs expected " +
              std::to_string(expected_shape.size()) + ")";
        return false;
    }
    std::uint64_t n_elems = 1u;
    for (std::uint64_t dim : entry.shape) {
        if (!CheckedMulSize(n_elems, dim, n_elems)) {
            err = "CPLM tensor '" + name + "' element count overflow";
            return false;
        }
    }
    const std::size_t n = static_cast<std::size_t>(n_elems);
    out.resize(n);
    const std::uint8_t* src = payload + entry.begin;
    if (entry.dtype == "F32") {
        for (std::size_t i = 0; i < n; ++i) {
            const float f = std::bit_cast<float>(ReadLeU32(src + i * 4u));
            if (!std::isfinite(f)) {
                err = "CPLM tensor '" + name + "' contains non-finite value";
                return false;
            }
            out[i] = f;
        }
    } else if (entry.dtype == "BF16") {
        for (std::size_t i = 0; i < n; ++i) {
            const float f = Bf16ToFp32Cplm(ReadLeU16(src + i * 2u));
            if (!std::isfinite(f)) {
                err = "CPLM tensor '" + name + "' contains non-finite value";
                return false;
            }
            out[i] = f;
        }
    } else if (entry.dtype == "F16") {
        for (std::size_t i = 0; i < n; ++i) {
            const float f = Fp16ToFp32Cplm(ReadLeU16(src + i * 2u));
            if (!std::isfinite(f)) {
                err = "CPLM tensor '" + name + "' contains non-finite value";
                return false;
            }
            out[i] = f;
        }
    } else {
        err = "CPLM tensor '" + name + "' has unsupported dtype '" + entry.dtype + "'";
        return false;
    }
    return true;
}

[[nodiscard]] bool DecodeScalarToFp32(const std::string& name, const TensorEntry& entry,
                                      const std::uint8_t* payload, bool allow_len1_1d,
                                      float& out, std::string& err) {
    const bool is_0d = entry.shape.empty();
    const bool is_1d_one = allow_len1_1d && entry.shape.size() == 1u && entry.shape[0] == 1u;
    if (!is_0d && !is_1d_one) {
        err = "CPLM scalar tensor '" + name + "' has unexpected shape";
        return false;
    }
    std::vector<float> tmp;
    if (!DecodeTensorToFp32(name, entry, payload, entry.shape, tmp, err)) {
        return false;
    }
    if (tmp.size() != 1u || !std::isfinite(tmp[0])) {
        err = "CPLM scalar tensor '" + name + "' is non-finite";
        return false;
    }
    out = tmp[0];
    return true;
}

[[nodiscard]] bool DecodeTensorToI64(const std::string& name, const TensorEntry& entry,
                                     const std::uint8_t* payload,
                                     std::vector<std::int64_t>& out, std::string& err) {
    if (entry.dtype != "I64") {
        err = "CPLM integer tensor '" + name + "' must have dtype I64, got '" + entry.dtype + "'";
        return false;
    }
    if (entry.shape.size() != 1u) {
        err = "CPLM integer tensor '" + name + "' must be 1-D";
        return false;
    }
    const std::size_t n = static_cast<std::size_t>(entry.shape[0]);
    out.resize(n);
    const std::uint8_t* src = payload + entry.begin;
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = ReadLeI64(src + i * 8u);
    }
    return true;
}

[[nodiscard]] bool DecodeTensorToI32(const std::string& name, const TensorEntry& entry,
                                     const std::uint8_t* payload,
                                     const std::vector<std::uint64_t>& expected_shape,
                                     std::vector<std::int32_t>& out, std::string& err) {
    if (entry.dtype != "I32") {
        err = "CPLM integer tensor '" + name + "' must have dtype I32, got '" + entry.dtype + "'";
        return false;
    }
    if (entry.shape != expected_shape) {
        err = "CPLM integer tensor '" + name + "' has unexpected shape";
        return false;
    }
    std::uint64_t n_elems = 1u;
    for (std::uint64_t dim : entry.shape) {
        if (!CheckedMulSize(n_elems, dim, n_elems)) {
            err = "CPLM integer tensor '" + name + "' element count overflow";
            return false;
        }
    }
    const std::size_t n = static_cast<std::size_t>(n_elems);
    out.resize(n);
    const std::uint8_t* src = payload + entry.begin;
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = ReadLeI32(src + i * 4u);
    }
    return true;
}

}  // namespace

// ---- CplmCsrLexTable ----

bool CplmCsrLexTable::build_bigram_directory(std::uint32_t vocab_size) noexcept {
    if (!is_bigram || !compact_u16_vocab || vocab_size == 0u || vocab_size > 65536u) {
        return false;
    }
    if (rows == 0u) {
        if (!keys_bi_u32.empty() || !prev_offsets.empty() || !cur_keys_u16.empty()) {
            return false;
        }
        dir_vocab_size = 0u;
        return true;
    }
    if (!prev_offsets.empty() || !cur_keys_u16.empty()) {
        // Already built: validate consistency with vocab_size without mutating.
        return keys_bi_u32.empty() && dir_vocab_size == vocab_size &&
               prev_offsets.size() == static_cast<std::size_t>(vocab_size) + 1u &&
               cur_keys_u16.size() == static_cast<std::size_t>(rows) &&
               prev_offsets[0] == 0u && prev_offsets[vocab_size] == rows;
    }
    const std::size_t m = static_cast<std::size_t>(rows);
    if (keys_bi_u32.size() != m) {
        return false;
    }
    for (std::size_t i = 0u; i < m; ++i) {
        const std::uint32_t k = keys_bi_u32[i];
        if ((k >> 16u) >= vocab_size || (k & 0xFFFFu) >= vocab_size ||
            (i != 0u && keys_bi_u32[i - 1u] >= k)) {
            return false;
        }
    }
    try {
        std::vector<std::uint32_t> offsets(static_cast<std::size_t>(vocab_size) + 1u, 0u);
        std::vector<std::uint16_t> currents(m, 0u);
        std::size_t cursor = 0u;
        for (std::uint32_t p = 0u; p < vocab_size; ++p) {
            offsets[p] = static_cast<std::uint32_t>(cursor);
            while (cursor < m && (keys_bi_u32[cursor] >> 16u) == p) {
                currents[cursor] = static_cast<std::uint16_t>(keys_bi_u32[cursor] & 0xFFFFu);
                ++cursor;
            }
        }
        offsets[vocab_size] = rows;
        prev_offsets = std::move(offsets);
        cur_keys_u16 = std::move(currents);
        dir_vocab_size = vocab_size;
        // Release packed u32 keys with guaranteed 0 capacity (~639 KB saved at M_bi=385k, V=32768).
        std::vector<std::uint32_t>{}.swap(keys_bi_u32);
        return true;
    } catch (...) {
        return false;
    }
}

bool CplmCsrLexTable::find_row(std::int32_t prev_tok, std::int32_t cur_tok,
                               std::size_t& out_row, bool allow_avx2) const noexcept {
    if (rows == 0u || cur_tok < 0) {
        return false;
    }
    if (!is_bigram) {
        if (compact_u16_vocab) {
            if (static_cast<std::uint32_t>(cur_tok) > 0xFFFFu) return false;
            const auto q = static_cast<std::uint16_t>(cur_tok);
            const auto it = std::lower_bound(keys_uni_u16.begin(), keys_uni_u16.end(), q);
            if (it == keys_uni_u16.end() || *it != q) return false;
            out_row = static_cast<std::size_t>(it - keys_uni_u16.begin());
            return true;
        }
        const auto q = static_cast<std::uint32_t>(cur_tok);
        const auto it = std::lower_bound(keys_uni_u32.begin(), keys_uni_u32.end(), q);
        if (it == keys_uni_u32.end() || *it != q) return false;
        out_row = static_cast<std::size_t>(it - keys_uni_u32.begin());
        return true;
    }
    if (prev_tok < 0) {
        return false;
    }
    if (!prev_offsets.empty()) {
        const auto p = static_cast<std::uint32_t>(prev_tok);
        const auto c = static_cast<std::uint32_t>(cur_tok);
        if (p >= dir_vocab_size || c >= dir_vocab_size) return false;
        std::size_t lo = prev_offsets[p];
        std::size_t hi = prev_offsets[p + 1u];
        if (lo >= hi || hi > static_cast<std::size_t>(rows)) return false;
        const auto q = static_cast<std::uint16_t>(c);
        while (hi - lo > 32u) {
            const std::size_t mid = lo + (hi - lo) / 2u;
            if (cur_keys_u16[mid] < q) lo = mid + 1u;
            else hi = mid + 1u;  // Retain equality at mid inside [lo, hi).
        }
        if (allow_avx2 && rows >= 16u && HasCplmAvx2FmaSupport()) {
            return detail::Avx2CplmCsrFindU16(cur_keys_u16.data(), static_cast<std::size_t>(rows),
                                               lo, hi, q, &out_row);
        }
        const std::size_t end = hi;
        while (lo < hi) {
            const std::size_t mid = lo + (hi - lo) / 2u;
            if (cur_keys_u16[mid] < q) lo = mid + 1u;
            else hi = mid;
        }
        if (lo == end || cur_keys_u16[lo] != q) return false;
        out_row = lo;
        return true;
    }
    if (compact_u16_vocab) {
        if (static_cast<std::uint32_t>(prev_tok) > 0xFFFFu ||
            static_cast<std::uint32_t>(cur_tok) > 0xFFFFu) {
            return false;
        }
        const std::uint32_t q = (static_cast<std::uint32_t>(prev_tok) << 16u) |
                                static_cast<std::uint32_t>(cur_tok);
        const auto it = std::lower_bound(keys_bi_u32.begin(), keys_bi_u32.end(), q);
        if (it == keys_bi_u32.end() || *it != q) return false;
        out_row = static_cast<std::size_t>(it - keys_bi_u32.begin());
        return true;
    }
    const std::uint64_t q = (static_cast<std::uint64_t>(prev_tok) << 32u) |
                            static_cast<std::uint64_t>(cur_tok);
    const auto it = std::lower_bound(keys_bi_u64.begin(), keys_bi_u64.end(), q);
    if (it == keys_bi_u64.end() || *it != q) return false;
    out_row = static_cast<std::size_t>(it - keys_bi_u64.begin());
    return true;
}

// ---- CplmWorkspace ----

void CplmWorkspace::EnsureVocab(std::size_t vocab_size) {
    if (accum_gen.size() != vocab_size) {
        accum_gen.assign(vocab_size, 0u);
        accum_val.assign(vocab_size, 0.0F);
        cur_accum_gen = 0u;
    }
    if (seen_gen.size() != vocab_size) {
        seen_gen.assign(vocab_size, 0u);
        cur_seen_gen = 0u;
    }
    if (logits_buf.size() < vocab_size) {
        logits_buf.resize(vocab_size);
    }
}

void CplmWorkspace::EnsureDim(std::size_t dim) {
    if (q_sym.size() < dim) q_sym.resize(dim);
    if (k_sym.size() < dim) k_sym.resize(dim);
    if (q_ind.size() < dim) q_ind.resize(dim);
    if (k_ind.size() < dim) k_ind.resize(dim);
}

void CplmWorkspace::EnsureDocLen(std::size_t doc_len) {
    if (sc_sym.size() < doc_len) sc_sym.resize(doc_len);
    if (la_sym.size() < doc_len) la_sym.resize(doc_len);
    if (sc_ind.size() < doc_len) sc_ind.resize(doc_len);
    if (la_ind.size() < doc_len) la_ind.resize(doc_len);
}

std::uint32_t CplmWorkspace::NextAccumGen() {
    ++cur_accum_gen;
    if (cur_accum_gen == 0u) {
        std::fill(accum_gen.begin(), accum_gen.end(), 0u);
        cur_accum_gen = 1u;
    }
    touched_ids.clear();
    return cur_accum_gen;
}

std::uint32_t CplmWorkspace::NextSeenGen() {
    ++cur_seen_gen;
    if (cur_seen_gen == 0u) {
        std::fill(seen_gen.begin(), seen_gen.end(), 0u);
        cur_seen_gen = 1u;
    }
    return cur_seen_gen;
}

// ---- CplmSession ----

void CplmSession::Init(const CplmHead* head) {
    Reset();
    if (head == nullptr) {
        dim_ = 0;
        blocks_per_key_ = 0;
        use_induction_ = false;
        use_q8_pointer_keys_ = false;
        bos_token_id_ = -1;
        return;
    }
    dim_ = head->config().dim;
    use_induction_ = head->config().use_induction;
    use_q8_pointer_keys_ = head->config().use_q8_pointer_keys && (dim_ > 0u && (dim_ % 32u) == 0u);
    blocks_per_key_ = (dim_ % 32u == 0u) ? (dim_ / 32u) : 0u;
    bos_token_id_ = head->config().bos_token_id;
}

bool CplmSession::SetUseQ8PointerKeys(bool enabled) noexcept {
    if (!tokens_.empty()) {
        return false;
    }
    if (enabled && dim_ != 0u && (dim_ % 32u) != 0u) {
        return false;
    }
    use_q8_pointer_keys_ = enabled;
    blocks_per_key_ = (dim_ % 32u == 0u) ? (dim_ / 32u) : 0u;
    if (enabled) {
        k_sym_.clear();
        k_ind_.clear();
    } else {
        k_sym_q8_.clear();
        k_ind_q8_.clear();
    }
    return true;
}

void CplmSession::Reset() noexcept {
    tokens_.clear();
    doc_ids_.clear();
    doc_pos_.clear();
    doc_starts_.clear();
    k_sym_.clear();
    k_ind_.clear();
    k_sym_q8_.clear();
    k_ind_q8_.clear();
}

void CplmSession::Truncate(std::size_t new_len) noexcept {
    if (new_len >= tokens_.size()) {
        return;
    }
    tokens_.resize(new_len);
    doc_ids_.resize(new_len);
    doc_pos_.resize(new_len);
    while (!doc_starts_.empty() && doc_starts_.back() >= new_len) {
        doc_starts_.pop_back();
    }
    if (use_q8_pointer_keys_) {
        k_sym_q8_.resize(new_len * blocks_per_key_);
        if (use_induction_) {
            k_ind_q8_.resize(new_len * blocks_per_key_);
        }
    } else {
        k_sym_.resize(new_len * dim_);
        if (use_induction_) {
            k_ind_.resize(new_len * dim_);
        }
    }
}

bool CplmSession::CloneFrom(const CplmSession& src, std::size_t prefix_len) {
    if (prefix_len > src.tokens_.size()) {
        return false;
    }
    if (&src == this) {
        Truncate(prefix_len);
        return true;
    }
    dim_ = src.dim_;
    blocks_per_key_ = src.blocks_per_key_;
    use_induction_ = src.use_induction_;
    use_q8_pointer_keys_ = src.use_q8_pointer_keys_;
    bos_token_id_ = src.bos_token_id_;
    tokens_.assign(src.tokens_.begin(), src.tokens_.begin() + static_cast<std::ptrdiff_t>(prefix_len));
    doc_ids_.assign(src.doc_ids_.begin(), src.doc_ids_.begin() + static_cast<std::ptrdiff_t>(prefix_len));
    doc_pos_.assign(src.doc_pos_.begin(), src.doc_pos_.begin() + static_cast<std::ptrdiff_t>(prefix_len));
    doc_starts_.clear();
    for (std::size_t ds : src.doc_starts_) {
        if (ds < prefix_len) {
            doc_starts_.push_back(ds);
        } else {
            break;
        }
    }
    if (use_q8_pointer_keys_) {
        k_sym_.clear();
        k_ind_.clear();
        k_sym_q8_.assign(src.k_sym_q8_.begin(),
                         src.k_sym_q8_.begin() + static_cast<std::ptrdiff_t>(prefix_len * blocks_per_key_));
        if (use_induction_) {
            k_ind_q8_.assign(src.k_ind_q8_.begin(),
                             src.k_ind_q8_.begin() + static_cast<std::ptrdiff_t>(prefix_len * blocks_per_key_));
        } else {
            k_ind_q8_.clear();
        }
    } else {
        k_sym_q8_.clear();
        k_ind_q8_.clear();
        k_sym_.assign(src.k_sym_.begin(), src.k_sym_.begin() + static_cast<std::ptrdiff_t>(prefix_len * dim_));
        if (use_induction_) {
            k_ind_.assign(src.k_ind_.begin(), src.k_ind_.begin() + static_cast<std::ptrdiff_t>(prefix_len * dim_));
        } else {
            k_ind_.clear();
        }
    }
    return true;
}

void CplmSession::Reserve(std::size_t capacity) {
    tokens_.reserve(capacity);
    doc_ids_.reserve(capacity);
    doc_pos_.reserve(capacity);
    doc_starts_.reserve(capacity);
    if (use_q8_pointer_keys_) {
        k_sym_q8_.reserve(capacity * blocks_per_key_);
        if (use_induction_) {
            k_ind_q8_.reserve(capacity * blocks_per_key_);
        }
    } else {
        k_sym_.reserve(capacity * dim_);
        if (use_induction_) {
            k_ind_.reserve(capacity * dim_);
        }
    }
}

bool CplmSession::Append(const CplmHead& head, const float* h_normed, std::int32_t token_id,
                         float* out_q_sym, float* out_q_ind, std::string* err_out) {
    const auto& cfg = head.config();
    if (h_normed == nullptr) {
        if (err_out != nullptr) *err_out = "CplmSession::Append received null hidden state";
        return false;
    }
    if (token_id < 0 || static_cast<std::size_t>(token_id) >= cfg.vocab_size) {
        if (err_out != nullptr) *err_out = "CplmSession::Append token_id out of vocab range";
        return false;
    }
    if (dim_ == 0) {
        if (use_q8_pointer_keys_ && (cfg.dim == 0u || (cfg.dim % 32u) != 0u)) {
            if (err_out != nullptr) {
                *err_out = "CplmSession::Append Q8_0 pointer keys require dim divisible by 32";
            }
            return false;
        }
        const bool keep_q8 = use_q8_pointer_keys_;
        Init(&head);
        if (keep_q8) {
            use_q8_pointer_keys_ = true;
            blocks_per_key_ = dim_ / 32u;
        }
    } else if (dim_ != cfg.dim || use_induction_ != cfg.use_induction) {
        if (err_out != nullptr) *err_out = "CplmSession::Append head geometry mismatch";
        return false;
    }
    if (use_q8_pointer_keys_ && (dim_ == 0u || (dim_ % 32u) != 0u)) {
        if (err_out != nullptr) {
            *err_out = "CplmSession::Append Q8_0 pointer keys require dim divisible by 32";
        }
        return false;
    }

    const std::size_t idx = tokens_.size();
    const bool is_new_doc =
        (idx == 0u) || (bos_token_id_ >= 0 && token_id == bos_token_id_);
    const std::int32_t doc_id = is_new_doc ? (doc_ids_.empty() ? 1 : doc_ids_.back() + 1) : doc_ids_.back();
    const std::int32_t doc_pos = is_new_doc ? 0 : (doc_pos_.back() + 1);
    if (is_new_doc) {
        doc_starts_.push_back(idx);
    }

    tokens_.push_back(token_id);
    doc_ids_.push_back(doc_id);
    doc_pos_.push_back(doc_pos);

    std::vector<float> tmp_q;
    float* q_sym_dst = out_q_sym;
    if (q_sym_dst == nullptr) {
        tmp_q.resize(dim_);
        q_sym_dst = tmp_q.data();
    }

    if (use_q8_pointer_keys_) {
        alignas(32) float stack_k[128];
        std::vector<float> heap_k;
        float* k_dst = stack_k;
        if (dim_ > 128u) {
            heap_k.resize(dim_);
            k_dst = heap_k.data();
        }
        k_sym_q8_.resize((idx + 1u) * blocks_per_key_);
        head.ProjectSymQK(h_normed, doc_pos, q_sym_dst, k_dst);
        QuantizeCplmKeyFp32ToQ8_0(k_dst, blocks_per_key_, k_sym_q8_.data() + idx * blocks_per_key_);

        if (use_induction_) {
            k_ind_q8_.resize((idx + 1u) * blocks_per_key_);
            float* q_ind_dst = out_q_ind;
            if (q_ind_dst == nullptr) {
                tmp_q.resize(dim_);
                q_ind_dst = tmp_q.data();
            }
            head.ProjectIndQK(h_normed, doc_pos, q_ind_dst, k_dst);
            QuantizeCplmKeyFp32ToQ8_0(k_dst, blocks_per_key_, k_ind_q8_.data() + idx * blocks_per_key_);
        }
        return true;
    }

    k_sym_.resize((idx + 1u) * dim_);
    head.ProjectSymQK(h_normed, doc_pos, q_sym_dst, k_sym_.data() + idx * dim_);

    if (use_induction_) {
        k_ind_.resize((idx + 1u) * dim_);
        float* q_ind_dst = out_q_ind;
        if (q_ind_dst == nullptr) {
            tmp_q.resize(dim_);
            q_ind_dst = tmp_q.data();
        }
        head.ProjectIndQK(h_normed, doc_pos, q_ind_dst, k_ind_.data() + idx * dim_);
    }
    return true;
}

// ---- CplmHead ----

std::optional<std::filesystem::path> CplmHead::DiscoverSidecarPath(
    const std::filesystem::path& model_path, std::string* err_out) {
    if (err_out != nullptr) err_out->clear();
    if (model_path.empty()) return std::nullopt;
    std::filesystem::path candidate = model_path;
    candidate += ".cplm.safetensors";

    std::error_code ec;
    const std::filesystem::file_status lst = std::filesystem::symlink_status(candidate, ec);
    if (ec) {
        if (ec == std::errc::no_such_file_or_directory || ec == std::errc::not_a_directory) {
            return std::nullopt;
        }
        if (err_out != nullptr) {
            *err_out = "failed to stat CPLM sidecar '" + candidate.string() + "': " + ec.message();
        }
        return std::nullopt;
    }
    if (std::filesystem::is_symlink(lst)) {
        if (err_out != nullptr) {
            *err_out = "CPLM sidecar path must not be a symlink: " + candidate.string();
        }
        return std::nullopt;
    }
    const std::filesystem::file_status st = std::filesystem::status(candidate, ec);
    if (ec) {
        if (ec == std::errc::no_such_file_or_directory || ec == std::errc::not_a_directory) {
            return std::nullopt;
        }
        if (err_out != nullptr) {
            *err_out = "failed to stat CPLM sidecar '" + candidate.string() + "': " + ec.message();
        }
        return std::nullopt;
    }
    if (!std::filesystem::exists(st)) {
        return std::nullopt;
    }
    if (!std::filesystem::is_regular_file(st)) {
        if (err_out != nullptr) {
            *err_out = "CPLM sidecar path exists but is not a regular file: " + candidate.string();
        }
        return std::nullopt;
    }
    return candidate;
}

bool CplmHead::LoadFromSafetensors(const std::filesystem::path& path,
                                   std::size_t expected_hidden_size,
                                   std::size_t expected_vocab_size,
                                   CplmHead& out_head,
                                   std::string& err_out) {
    err_out.clear();
    std::error_code ec;
    const std::filesystem::file_status lst = std::filesystem::symlink_status(path, ec);
    if (ec) {
        err_out = "cannot stat CPLM sidecar '" + path.string() + "': " + ec.message();
        return false;
    }
    if (std::filesystem::is_symlink(lst)) {
        err_out = "CPLM sidecar path must not be a symlink: " + path.string();
        return false;
    }
    if (!std::filesystem::is_regular_file(lst)) {
        err_out = "CPLM sidecar path is not a regular file: " + path.string();
        return false;
    }
    const std::uint64_t fsize = std::filesystem::file_size(path, ec);
    if (ec) {
        err_out = "cannot read CPLM sidecar size '" + path.string() + "': " + ec.message();
        return false;
    }
    if (fsize < 8u) {
        err_out = "CPLM sidecar truncated (< 8 bytes): " + path.string();
        return false;
    }
    // Safety cap: 512 MiB prevents accidental huge read on bad file.
    if (fsize > 512ull * 1024ull * 1024ull) {
        err_out = "CPLM sidecar exceeds 512 MiB safety limit: " + path.string();
        return false;
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        err_out = "failed to open CPLM sidecar: " + path.string();
        return false;
    }
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(fsize));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()))) {
        err_out = "failed to read CPLM sidecar bytes: " + path.string();
        return false;
    }
    return LoadFromMemory(buf.data(), buf.size(), expected_hidden_size, expected_vocab_size, out_head, err_out);
}

bool CplmHead::LoadFromMemory(const void* data, std::size_t size,
                              std::size_t expected_hidden_size,
                              std::size_t expected_vocab_size,
                              CplmHead& out_head,
                              std::string& err_out) {
    err_out.clear();
    if (data == nullptr || size < 8u) {
        err_out = "CPLM safetensors buffer truncated (< 8 bytes)";
        return false;
    }
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    const std::uint64_t header_len = ReadLeU64(bytes);
    if (header_len == 0u || header_len > kMaxCplmHeaderBytes) {
        err_out = "CPLM safetensors header length out of bounds (max 16 MiB)";
        return false;
    }
    if (header_len > size - 8u) {
        err_out = "CPLM safetensors header length exceeds file size";
        return false;
    }

    JsonValue root;
    StrictJsonParser parser(reinterpret_cast<const char*>(bytes + 8u), static_cast<std::size_t>(header_len));
    if (!parser.Parse(root, err_out)) {
        return false;
    }
    if (root.kind != JsonValue::Kind::Object) {
        err_out = "CPLM safetensors header root must be a JSON object";
        return false;
    }

    const std::uint8_t* payload = bytes + 8u + static_cast<std::size_t>(header_len);
    const std::uint64_t payload_size = static_cast<std::uint64_t>(size) - 8u - header_len;

    // Extract metadata and tensor directory.
    std::map<std::string, std::string> meta;
    std::map<std::string, TensorEntry> tensors;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;

    for (const auto& [k, v] : root.obj_val) {
        if (k == "__metadata__") {
            if (v.kind != JsonValue::Kind::Object) {
                err_out = "CPLM safetensors __metadata__ must be a JSON object";
                return false;
            }
            for (const auto& [mk, mv] : v.obj_val) {
                if (mv.kind != JsonValue::Kind::String) {
                    err_out = "CPLM safetensors __metadata__ value for '" + mk + "' must be a string";
                    return false;
                }
                meta.emplace(mk, mv.str_val);
            }
            continue;
        }
        if (v.kind != JsonValue::Kind::Object) {
            err_out = "CPLM safetensors tensor entry '" + k + "' must be an object";
            return false;
        }
        TensorEntry entry;
        const auto dt_it = v.obj_val.find("dtype");
        const auto sh_it = v.obj_val.find("shape");
        const auto of_it = v.obj_val.find("data_offsets");
        if (dt_it == v.obj_val.end() || sh_it == v.obj_val.end() || of_it == v.obj_val.end()) {
            err_out = "CPLM safetensors tensor '" + k + "' missing dtype/shape/data_offsets";
            return false;
        }
        if (dt_it->second.kind != JsonValue::Kind::String) {
            err_out = "CPLM safetensors tensor '" + k + "' dtype must be a string";
            return false;
        }
        entry.dtype = dt_it->second.str_val;
        if (entry.dtype == "F32" || entry.dtype == "I32" || entry.dtype == "U32") entry.elem_bytes = 4u;
        else if (entry.dtype == "I64" || entry.dtype == "U64") entry.elem_bytes = 8u;
        else if (entry.dtype == "BF16" || entry.dtype == "F16" || entry.dtype == "U16") entry.elem_bytes = 2u;
        else {
            err_out = "CPLM safetensors tensor '" + k + "' has unsupported dtype '" + entry.dtype + "'";
            return false;
        }
        if (sh_it->second.kind != JsonValue::Kind::Array) {
            err_out = "CPLM safetensors tensor '" + k + "' shape must be an array";
            return false;
        }
        std::uint64_t n_elems = 1u;
        for (const auto& dim_v : sh_it->second.arr_val) {
            if (dim_v.kind != JsonValue::Kind::Int) {
                err_out = "CPLM safetensors tensor '" + k + "' shape dimensions must be integers";
                return false;
            }
            entry.shape.push_back(dim_v.uint_val);
            if (!CheckedMulSize(n_elems, dim_v.uint_val, n_elems)) {
                err_out = "CPLM safetensors tensor '" + k + "' shape overflow";
                return false;
            }
        }
        if (of_it->second.kind != JsonValue::Kind::Array || of_it->second.arr_val.size() != 2u ||
            of_it->second.arr_val[0].kind != JsonValue::Kind::Int ||
            of_it->second.arr_val[1].kind != JsonValue::Kind::Int) {
            err_out = "CPLM safetensors tensor '" + k + "' data_offsets must be [begin, end]";
            return false;
        }
        entry.begin = of_it->second.arr_val[0].uint_val;
        entry.end = of_it->second.arr_val[1].uint_val;
        std::uint64_t expected_bytes = 0u;
        if (!CheckedMulSize(n_elems, static_cast<std::uint64_t>(entry.elem_bytes), expected_bytes)) {
            err_out = "CPLM safetensors tensor '" + k + "' byte-size overflow";
            return false;
        }
        if (entry.end < entry.begin || entry.end > payload_size || (entry.end - entry.begin) != expected_bytes) {
            err_out = "CPLM safetensors tensor '" + k + "' has invalid data_offsets";
            return false;
        }
        if (expected_bytes > 0u) {
            ranges.emplace_back(entry.begin, entry.end);
        }
        tensors.emplace(k, std::move(entry));
    }

    // Reject overlapping tensor byte slices.
    std::sort(ranges.begin(), ranges.end());
    for (std::size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first < ranges[i - 1].second) {
            err_out = "CPLM safetensors contains overlapping tensor byte ranges";
            return false;
        }
    }

    // Parse and validate metadata flags.
    CplmConfig cfg{};
    cfg.hidden_size = expected_hidden_size;
    cfg.vocab_size = expected_vocab_size;
    std::uint64_t dim_u64 = 64u;
    if (const auto it = meta.find("orrery_cplm_dim"); it != meta.end()) {
        if (!ParseU64Strict(it->second, dim_u64)) {
            err_out = "CPLM metadata 'orrery_cplm_dim' is not a valid unsigned integer";
            return false;
        }
    }
    if (dim_u64 < 2u || dim_u64 > 512u || (dim_u64 % 2u) != 0u) {
        err_out = "CPLM metadata 'orrery_cplm_dim' must be an even integer in [2, 512]";
        return false;
    }
    cfg.dim = static_cast<std::size_t>(dim_u64);

    if (!ParseBoolMeta(meta, "orrery_cplm_use_induction", false, cfg.use_induction, err_out) ||
        !ParseBoolMeta(meta, "orrery_cplm_use_pmi_prior", false, cfg.use_pmi_prior, err_out) ||
        !ParseBoolMeta(meta, "orrery_cplm_use_uncertainty_gate", false, cfg.use_uncertainty_gate, err_out) ||
        !ParseBoolMeta(meta, "orrery_cplm_use_support_tilt", false, cfg.use_support_tilt, err_out) ||
        !ParseBoolMeta(meta, "orrery_cplm_use_novel_lexical_mem", false, cfg.use_novel_lexical_mem, err_out) ||
        !ParseBoolMeta(meta, "orrery_cplm_use_dirichlet_backoff", false, cfg.use_dirichlet_backoff, err_out)) {
        return false;
    }
    if (const auto it = meta.find("orrery_cplm_lexical_top_k"); it != meta.end()) {
        std::uint64_t lex_k_u64 = 0u;
        if (!ParseU64Strict(it->second, lex_k_u64) || lex_k_u64 == 0u || lex_k_u64 > 256u) {
            err_out = "CPLM metadata 'orrery_cplm_lexical_top_k' must be an integer in [1, 256]";
            return false;
        }
        cfg.lexical_top_k = static_cast<std::size_t>(lex_k_u64);
    }
    if (cfg.use_uncertainty_gate && !cfg.use_induction) {
        err_out = "CPLM metadata 'orrery_cplm_use_uncertainty_gate=1' requires 'orrery_cplm_use_induction=1'";
        return false;
    }
    if (cfg.use_support_tilt && !(cfg.use_uncertainty_gate && cfg.use_induction)) {
        err_out = "CPLM metadata 'orrery_cplm_use_support_tilt=1' requires induction and uncertainty gate";
        return false;
    }
    if (cfg.use_novel_lexical_mem && !(cfg.use_uncertainty_gate && cfg.use_induction)) {
        err_out = "CPLM metadata 'orrery_cplm_use_novel_lexical_mem=1' requires induction and uncertainty gate";
        return false;
    }
    if (cfg.use_dirichlet_backoff &&
        !(cfg.use_induction && cfg.use_uncertainty_gate && cfg.use_novel_lexical_mem)) {
        err_out = "CPLM metadata 'orrery_cplm_use_dirichlet_backoff=1' requires induction, uncertainty gate, and novel lexical memory";
        return false;
    }
    if (cfg.use_induction) {
        cfg.ind_rope_dim = std::max<std::size_t>(2u, (cfg.dim / 2u) & ~static_cast<std::size_t>(1u));
    }

    if (const auto it = meta.find("orrery_rope_theta"); it != meta.end()) {
        if (!ParseDoubleStrict(it->second, cfg.rope_theta) || cfg.rope_theta <= 0.0) {
            err_out = "CPLM metadata 'orrery_rope_theta' must be a finite positive float";
            return false;
        }
    }
    if (const auto it = meta.find("orrery_rms_norm_eps"); it != meta.end()) {
        double eps_d = 0.0;
        if (!ParseDoubleStrict(it->second, eps_d) || eps_d <= 0.0) {
            err_out = "CPLM metadata 'orrery_rms_norm_eps' must be a finite positive float";
            return false;
        }
        cfg.rms_norm_eps = static_cast<float>(eps_d);
    }
    if (const auto it = meta.find("orrery_bos_token_id"); it != meta.end()) {
        if (!ParseI32Strict(it->second, cfg.bos_token_id)) {
            err_out = "CPLM metadata 'orrery_bos_token_id' is not a valid int32";
            return false;
        }
    }

    // Track expected tensor names to fail closed on both missing and unexpected keys.
    std::set<std::string> consumed;
    auto require_tensor = [&](const std::string& name, const std::vector<std::uint64_t>& shape,
                              std::vector<float>& dst) -> bool {
        const auto it = tensors.find(name);
        if (it == tensors.end()) {
            err_out = "CPLM sidecar missing required tensor '" + name + "'";
            return false;
        }
        consumed.insert(name);
        return DecodeTensorToFp32(name, it->second, payload, shape, dst, err_out);
    };
    auto require_scalar = [&](const std::string& name, bool allow_len1_1d, float& dst) -> bool {
        const auto it = tensors.find(name);
        if (it == tensors.end()) {
            err_out = "CPLM sidecar missing required scalar tensor '" + name + "'";
            return false;
        }
        consumed.insert(name);
        return DecodeScalarToFp32(name, it->second, payload, allow_len1_1d, dst, err_out);
    };

    // Infer D/V when caller passed 0 (standalone unit tests), otherwise enforce exact match.
    if (cfg.hidden_size == 0u) {
        const auto it = tensors.find("cplm_head.q_sym_proj.weight");
        if (it == tensors.end() || it->second.shape.size() != 2u || it->second.shape[1] == 0u) {
            err_out = "CPLM sidecar missing valid 'cplm_head.q_sym_proj.weight' to infer hidden_size";
            return false;
        }
        cfg.hidden_size = static_cast<std::size_t>(it->second.shape[1]);
    }
    if (cfg.vocab_size == 0u && cfg.use_pmi_prior) {
        const auto it = tensors.find("cplm_head.unigram_log_prior");
        if (it == tensors.end() || it->second.shape.size() != 1u || it->second.shape[0] == 0u) {
            err_out = "CPLM sidecar missing valid 'cplm_head.unigram_log_prior' to infer vocab_size";
            return false;
        }
        cfg.vocab_size = static_cast<std::size_t>(it->second.shape[0]);
    }

    const std::uint64_t dc = static_cast<std::uint64_t>(cfg.dim);
    const std::uint64_t d = static_cast<std::uint64_t>(cfg.hidden_size);
    const std::uint64_t v = static_cast<std::uint64_t>(cfg.vocab_size);

    CplmWeights w{};
    if (!require_tensor("cplm_head.q_sym_proj.weight", {dc, d}, w.q_sym_proj) ||
        !require_tensor("cplm_head.k_sym_proj.weight", {dc, d}, w.k_sym_proj) ||
        !require_tensor("cplm_head.q_sym_norm.weight", {dc}, w.q_sym_norm) ||
        !require_tensor("cplm_head.k_sym_norm.weight", {dc}, w.k_sym_norm) ||
        !require_tensor("cplm_head.w_copy_sym", {d}, w.w_copy_sym) ||
        !require_scalar("cplm_head.copy_sym_bias", true, w.copy_sym_bias) ||
        !require_tensor("cplm_head.k_sym_sink", {dc}, w.k_sym_sink) ||
        !require_scalar("cplm_head.sink_sym_bias", true, w.sink_sym_bias)) {
        return false;
    }

    if (cfg.use_induction) {
        std::vector<float> sfx_vec;
        if (!require_tensor("cplm_head.q_ind_proj.weight", {dc, d}, w.q_ind_proj) ||
            !require_tensor("cplm_head.k_ind_proj.weight", {dc, d}, w.k_ind_proj) ||
            !require_tensor("cplm_head.q_ind_norm.weight", {dc}, w.q_ind_norm) ||
            !require_tensor("cplm_head.k_ind_norm.weight", {dc}, w.k_ind_norm) ||
            !require_tensor("cplm_head.w_copy_ind", {d}, w.w_copy_ind) ||
            !require_scalar("cplm_head.copy_ind_bias", true, w.copy_ind_bias) ||
            !require_tensor("cplm_head.k_ind_sink", {dc}, w.k_ind_sink) ||
            !require_scalar("cplm_head.sink_ind_bias", true, w.sink_ind_bias) ||
            !require_scalar("cplm_head.sink_ind_len_scale", true, w.sink_ind_len_scale) ||
            !require_scalar("cplm_head.ssmax_ind", true, w.ssmax_ind) ||
            !require_tensor("cplm_head.sfx_weights", {3u}, sfx_vec) ||
            !require_scalar("cplm_head.raw_recency", true, w.raw_recency)) {
            return false;
        }
        w.sfx_weights[0] = sfx_vec[0];
        w.sfx_weights[1] = sfx_vec[1];
        w.sfx_weights[2] = sfx_vec[2];
    }

    if (cfg.use_uncertainty_gate) {
        if (!require_tensor("cplm_head.router_gate_prior", {kCplmNumGateFeatures, 2u}, w.router_gate_prior) ||
            !require_tensor("cplm_head.router_gate_fc1.weight", {kCplmGateHiddenDim, kCplmNumGateFeatures}, w.router_gate_fc1_w) ||
            !require_tensor("cplm_head.router_gate_fc1.bias", {kCplmGateHiddenDim}, w.router_gate_fc1_b) ||
            !require_tensor("cplm_head.router_gate_fc2.weight", {2u, kCplmGateHiddenDim}, w.router_gate_fc2_w)) {
            return false;
        }
    }

    if (cfg.use_pmi_prior) {
        if (!require_tensor("cplm_head.unigram_log_prior", {v}, w.unigram_log_prior) ||
            !require_scalar("cplm_head.prior_scale", true, w.prior_scale) ||
            !require_tensor("cplm_head.lm_delta_bias", {v}, w.lm_delta_bias)) {
            return false;
        }
    }

    if (cfg.use_support_tilt) {
        if (!require_tensor("cplm_head.support_tilt_proj.weight", {1u, kCplmSupportTiltFeatures}, w.support_tilt_w) ||
            !require_scalar("cplm_head.support_tilt_proj.bias", true, w.support_tilt_b)) {
            return false;
        }
    }

    if (cfg.use_novel_lexical_mem) {
        const std::uint64_t expected_lex_feats =
            cfg.use_dirichlet_backoff ? kCplmDirichletLexGateFeatures : kCplmNovelLexGateFeatures;
        if (!require_tensor("cplm_head.novel_lex_gate_proj.weight", {1u, expected_lex_feats}, w.novel_lex_gate_w) ||
            !require_scalar("cplm_head.novel_lex_gate_proj.bias", true, w.novel_lex_gate_b)) {
            return false;
        }
        if (cfg.use_dirichlet_backoff) {
            if (!require_scalar("cplm_head.raw_dirichlet_tau", true, w.raw_dirichlet_tau) ||
                !require_scalar("cplm_head.raw_count_gamma", true, w.raw_count_gamma)) {
                return false;
            }
        }
        // Optional provenance gate: fail closed if overlap_detected is present and != "0".
        if (const auto ov_it = meta.find("orrery_cplm_lex_overlap_detected"); ov_it != meta.end()) {
            if (ov_it->second != "0") {
                err_out = "CPLM metadata 'orrery_cplm_lex_overlap_detected' must be '0', got '" +
                          ov_it->second + "'";
                return false;
            }
        }
        std::string lex_format = "dense_v1";
        if (const auto fmt_it = meta.find("orrery_cplm_lex_format"); fmt_it != meta.end()) {
            lex_format = fmt_it->second;
        }
        if (lex_format == "dense_v1") {
            auto require_i64 = [&](const std::string& name, std::vector<std::int64_t>& dst) -> bool {
                const auto it = tensors.find(name);
                if (it == tensors.end()) {
                    err_out = "CPLM sidecar missing required lexical tensor '" + name + "'";
                    return false;
                }
                consumed.insert(name);
                return DecodeTensorToI64(name, it->second, payload, dst, err_out);
            };
            auto require_i32 = [&](const std::string& name, const std::vector<std::uint64_t>& shape,
                                   std::vector<std::int32_t>& dst) -> bool {
                const auto it = tensors.find(name);
                if (it == tensors.end()) {
                    err_out = "CPLM sidecar missing required lexical tensor '" + name + "'";
                    return false;
                }
                consumed.insert(name);
                return DecodeTensorToI32(name, it->second, payload, shape, dst, err_out);
            };
            if (!require_i64("cplm_head.lex_uni_keys", w.lex_uni_keys) ||
                !require_i64("cplm_head.lex_bi_keys", w.lex_bi_keys)) {
                return false;
            }
            const std::uint64_t m_uni = static_cast<std::uint64_t>(w.lex_uni_keys.size());
            const std::uint64_t m_bi = static_cast<std::uint64_t>(w.lex_bi_keys.size());
            const std::uint64_t k_lex = static_cast<std::uint64_t>(cfg.lexical_top_k);
            if (!require_i32("cplm_head.lex_uni_ids", {m_uni, k_lex}, w.lex_uni_ids) ||
                !require_tensor("cplm_head.lex_uni_cnts", {m_uni, k_lex}, w.lex_uni_cnts) ||
                !require_i32("cplm_head.lex_bi_ids", {m_bi, k_lex}, w.lex_bi_ids) ||
                !require_tensor("cplm_head.lex_bi_cnts", {m_bi, k_lex}, w.lex_bi_cnts)) {
                return false;
            }
            if (m_uni == 0u && m_bi == 0u) {
                err_out = "CPLM sidecar has orrery_cplm_use_novel_lexical_mem=1 but both lex_uni_keys and lex_bi_keys are empty";
                return false;
            }
        } else if (lex_format == "csr_v1") {
            auto require_meta_str = [&](const char* key, std::string& out) -> bool {
                const auto it = meta.find(key);
                if (it == meta.end()) {
                    err_out = std::string("CPLM CSR v1 sidecar missing required metadata key '") + key + "'";
                    return false;
                }
                out = it->second;
                return true;
            };
            auto require_meta_u64 = [&](const char* key, std::uint64_t& out) -> bool {
                std::string s;
                if (!require_meta_str(key, s)) return false;
                if (!ParseU64Strict(s, out)) {
                    err_out = std::string("CPLM CSR v1 metadata '") + key + "' is not a valid unsigned integer";
                    return false;
                }
                return true;
            };
            // Optional provenance integer checks
            if (const auto it = meta.find("orrery_cplm_lex_tokens_read"); it != meta.end()) {
                std::uint64_t tok_read = 0u;
                if (!ParseU64Strict(it->second, tok_read)) {
                    err_out = "CPLM metadata 'orrery_cplm_lex_tokens_read' is not a valid unsigned integer";
                    return false;
                }
            }
            if (const auto it = meta.find("orrery_cplm_lex_min_count"); it != meta.end()) {
                std::uint64_t min_cnt = 0u;
                if (!ParseU64Strict(it->second, min_cnt) || min_cnt == 0u) {
                    err_out = "CPLM metadata 'orrery_cplm_lex_min_count' must be a positive unsigned integer";
                    return false;
                }
            }
            std::string dummy_top_k;
            if (!require_meta_str("orrery_cplm_lexical_top_k", dummy_top_k)) {
                return false;
            }
            std::uint64_t meta_vocab = 0u;
            std::uint64_t uni_rows = 0u, bi_rows = 0u;
            std::uint64_t uni_nnz = 0u, bi_nnz = 0u;
            std::uint64_t bi_shift = 0u;
            std::string uni_keys_dt, bi_keys_dt, indptr_dt, ids_dt, uni_cnts_dt, bi_cnts_dt;
            if (!require_meta_u64("orrery_cplm_lex_vocab_size", meta_vocab) ||
                !require_meta_u64("orrery_cplm_lex_uni_rows", uni_rows) ||
                !require_meta_u64("orrery_cplm_lex_bi_rows", bi_rows) ||
                !require_meta_u64("orrery_cplm_lex_uni_nnz", uni_nnz) ||
                !require_meta_u64("orrery_cplm_lex_bi_nnz", bi_nnz) ||
                !require_meta_str("orrery_cplm_lex_uni_keys_dtype", uni_keys_dt) ||
                !require_meta_str("orrery_cplm_lex_bi_keys_dtype", bi_keys_dt) ||
                !require_meta_u64("orrery_cplm_lex_bi_key_shift", bi_shift) ||
                !require_meta_str("orrery_cplm_lex_indptr_dtype", indptr_dt) ||
                !require_meta_str("orrery_cplm_lex_ids_dtype", ids_dt) ||
                !require_meta_str("orrery_cplm_lex_uni_cnts_dtype", uni_cnts_dt) ||
                !require_meta_str("orrery_cplm_lex_bi_cnts_dtype", bi_cnts_dt)) {
                return false;
            }
            if (meta_vocab == 0u || meta_vocab > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
                err_out = "CPLM CSR v1 metadata 'orrery_cplm_lex_vocab_size' out of [1, INT32_MAX]";
                return false;
            }
            if (cfg.vocab_size == 0u) {
                cfg.vocab_size = static_cast<std::size_t>(meta_vocab);
            } else if (meta_vocab != static_cast<std::uint64_t>(cfg.vocab_size)) {
                err_out = "CPLM CSR v1 metadata 'orrery_cplm_lex_vocab_size' does not match expected vocab_size";
                return false;
            }
            const std::uint64_t eff_v = static_cast<std::uint64_t>(cfg.vocab_size);
            if (uni_rows == 0u && bi_rows == 0u) {
                err_out = "CPLM CSR v1 sidecar has both uni_rows == 0 and bi_rows == 0";
                return false;
            }
            if (uni_rows > eff_v) {
                err_out = "CPLM CSR v1 metadata 'orrery_cplm_lex_uni_rows' exceeds vocab_size";
                return false;
            }
            if (eff_v <= std::numeric_limits<std::uint64_t>::max() / eff_v && bi_rows > eff_v * eff_v) {
                err_out = "CPLM CSR v1 metadata 'orrery_cplm_lex_bi_rows' exceeds vocab_size^2";
                return false;
            }
            const std::uint64_t k_u64 = static_cast<std::uint64_t>(cfg.lexical_top_k);
            if (uni_nnz < uni_rows || (uni_rows > 0u && uni_nnz / uni_rows > k_u64) ||
                (uni_rows == 0u && uni_nnz != 0u) ||
                (uni_rows > std::numeric_limits<std::uint64_t>::max() / k_u64) || uni_nnz > uni_rows * k_u64 ||
                bi_nnz < bi_rows || (bi_rows > 0u && bi_nnz / bi_rows > k_u64) ||
                (bi_rows == 0u && bi_nnz != 0u) ||
                (bi_rows > std::numeric_limits<std::uint64_t>::max() / k_u64) || bi_nnz > bi_rows * k_u64) {
                err_out = "CPLM CSR v1 metadata nnz violates rows <= nnz <= rows * lexical_top_k";
                return false;
            }
            const std::uint64_t u32_max = static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max());
            if (uni_rows >= u32_max || bi_rows >= u32_max || uni_nnz > u32_max || bi_nnz > u32_max) {
                err_out = "CPLM CSR v1 table rows or nnz exceed uint32_t capacity";
                return false;
            }
            const bool compact_u16_vocab = (eff_v <= 65536ULL);
            constexpr std::uint64_t kMaxCsrBytes = 256ULL * 1024ULL * 1024ULL;
            auto table_compact_bytes = [&](std::uint64_t rows, std::uint64_t nnz, bool is_bi,
                                           const std::string& cnts_dt, std::uint64_t& out_b) -> bool {
                out_b = 0u;
                if (rows == 0u) return true;
                const std::uint64_t key_elem = is_bi ? (compact_u16_vocab ? 4ULL : 8ULL)
                                                     : (compact_u16_vocab ? 2ULL : 4ULL);
                const std::uint64_t id_elem = compact_u16_vocab ? 2ULL : 4ULL;
                const std::uint64_t cnt_elem = (cnts_dt == "U16") ? 2ULL : 4ULL;
                std::uint64_t b_keys = 0u, b_ip = 0u, b_ids = 0u, b_cnts = 0u;
                if (is_bi && compact_u16_vocab) {
                    std::uint64_t b_dir = 0u, b_cur = 0u;
                    if (!CheckedMulSize(eff_v + 1u, 4ULL, b_dir) ||
                        !CheckedMulSize(rows, 2ULL, b_cur) ||
                        b_dir > std::numeric_limits<std::uint64_t>::max() - b_cur) {
                        return false;
                    }
                    b_keys = b_dir + b_cur;
                } else if (!CheckedMulSize(rows, key_elem, b_keys)) {
                    return false;
                }
                if (!CheckedMulSize(rows + 1u, 4ULL, b_ip) ||
                    !CheckedMulSize(nnz, id_elem, b_ids) ||
                    !CheckedMulSize(nnz, cnt_elem, b_cnts)) {
                    return false;
                }
                if (b_keys > std::numeric_limits<std::uint64_t>::max() - b_ip) return false;
                const std::uint64_t t0 = b_keys + b_ip;
                if (b_ids > std::numeric_limits<std::uint64_t>::max() - b_cnts) return false;
                const std::uint64_t t1 = b_ids + b_cnts;
                if (t0 > std::numeric_limits<std::uint64_t>::max() - t1) return false;
                out_b = t0 + t1;
                return true;
            };
            std::uint64_t uni_bytes = 0u, bi_bytes = 0u;
            if (!table_compact_bytes(uni_rows, uni_nnz, false, uni_cnts_dt, uni_bytes) ||
                !table_compact_bytes(bi_rows, bi_nnz, true, bi_cnts_dt, bi_bytes) ||
                uni_bytes > std::numeric_limits<std::uint64_t>::max() - bi_bytes ||
                (uni_bytes + bi_bytes) > kMaxCsrBytes) {
                err_out = "CPLM CSR v1 compact resident table exceeds 256 MiB cap";
                return false;
            }
            if (uni_keys_dt != "U16" && uni_keys_dt != "U32" && uni_keys_dt != "I64") {
                err_out = "CPLM CSR v1 invalid uni_keys_dtype '" + uni_keys_dt + "'";
                return false;
            }
            if (uni_keys_dt == "U16" && eff_v > 65536ULL) {
                err_out = "CPLM CSR v1 uni_keys_dtype 'U16' requires vocab_size <= 65536";
                return false;
            }
            if (bi_keys_dt == "U32") {
                if (bi_shift != 16ULL || eff_v > 65536ULL) {
                    err_out = "CPLM CSR v1 bi_keys_dtype 'U32' requires bi_key_shift=16 and vocab_size <= 65536";
                    return false;
                }
            } else if (bi_keys_dt == "I64") {
                if (bi_shift != 32ULL) {
                    err_out = "CPLM CSR v1 bi_keys_dtype 'I64' requires bi_key_shift=32";
                    return false;
                }
            } else {
                err_out = "CPLM CSR v1 invalid bi_keys_dtype '" + bi_keys_dt + "'";
                return false;
            }
            if (indptr_dt != "U32" && indptr_dt != "U64") {
                err_out = "CPLM CSR v1 invalid indptr_dtype '" + indptr_dt + "'";
                return false;
            }
            if (ids_dt != "U16" && ids_dt != "U32") {
                err_out = "CPLM CSR v1 invalid ids_dtype '" + ids_dt + "'";
                return false;
            }
            if (ids_dt == "U16" && eff_v > 65536ULL) {
                err_out = "CPLM CSR v1 ids_dtype 'U16' requires vocab_size <= 65536";
                return false;
            }
            if ((uni_cnts_dt != "U16" && uni_cnts_dt != "U32" && uni_cnts_dt != "F32") ||
                (bi_cnts_dt != "U16" && bi_cnts_dt != "U32" && bi_cnts_dt != "F32")) {
                err_out = "CPLM CSR v1 invalid cnts dtype";
                return false;
            }

            auto require_1d = [&](const std::string& name, const std::string& exp_dt, std::uint64_t exp_len,
                                  const TensorEntry*& out_entry) -> bool {
                const auto it = tensors.find(name);
                if (it == tensors.end()) {
                    err_out = "CPLM CSR v1 sidecar missing required tensor '" + name + "'";
                    return false;
                }
                consumed.insert(name);
                if (it->second.dtype != exp_dt) {
                    err_out = "CPLM CSR v1 tensor '" + name + "' dtype mismatch: got '" +
                              it->second.dtype + "', expected '" + exp_dt + "'";
                    return false;
                }
                if (it->second.shape.size() != 1u || it->second.shape[0] != exp_len) {
                    err_out = "CPLM CSR v1 tensor '" + name + "' shape mismatch (expected 1-D length " +
                              std::to_string(exp_len) + ")";
                    return false;
                }
                out_entry = &it->second;
                return true;
            };

            auto decode_csr_table = [&](const char* label,
                                        std::uint64_t rows,
                                        std::uint64_t nnz,
                                        const std::string& keys_dt,
                                        bool is_bigram,
                                        const std::string& cnts_dt,
                                        CplmCsrLexTable& out_table) -> bool {
                const std::string prefix = std::string("cplm_head.lex_") + label;
                const TensorEntry* e_keys = nullptr;
                const TensorEntry* e_indptr = nullptr;
                const TensorEntry* e_ids = nullptr;
                const TensorEntry* e_cnts = nullptr;
                if (!require_1d(prefix + "_keys", keys_dt, rows, e_keys) ||
                    !require_1d(prefix + "_indptr", indptr_dt, rows + 1u, e_indptr) ||
                    !require_1d(prefix + "_ids", ids_dt, nnz, e_ids) ||
                    !require_1d(prefix + "_cnts", cnts_dt, nnz, e_cnts)) {
                    return false;
                }
                const std::size_t m = static_cast<std::size_t>(rows);
                const std::size_t nnz_sz = static_cast<std::size_t>(nnz);
                const std::size_t k_lex = cfg.lexical_top_k;
                const std::uint8_t* p_ip = payload + e_indptr->begin;

                if (m == 0u) {
                    const std::uint64_t ip0 = (indptr_dt == "U32")
                                                  ? static_cast<std::uint64_t>(ReadLeU32(p_ip))
                                                  : ReadLeU64(p_ip);
                    if (ip0 != 0u || nnz != 0u) {
                        err_out = std::string("CPLM CSR v1 ") + label + "_indptr endpoints do not match [0, nnz]";
                        return false;
                    }
                    out_table.clear();
                    return true;
                }

                out_table.clear();
                out_table.rows = static_cast<std::uint32_t>(rows);
                out_table.nnz = static_cast<std::uint32_t>(nnz);
                out_table.is_bigram = is_bigram;
                out_table.compact_u16_vocab = compact_u16_vocab;
                out_table.cnts_is_u16 = (cnts_dt == "U16");

                // 1. Decode & validate indptr directly into uint32_t storage (no transient U64 copy).
                out_table.indptr.resize(m + 1u);
                for (std::size_t r = 0; r <= m; ++r) {
                    const std::uint64_t ip = (indptr_dt == "U32")
                                                 ? static_cast<std::uint64_t>(ReadLeU32(p_ip + r * 4u))
                                                 : ReadLeU64(p_ip + r * 8u);
                    if (ip > nnz) {
                        err_out = std::string("CPLM CSR v1 ") + label + "_indptr entry exceeds nnz";
                        return false;
                    }
                    out_table.indptr[r] = static_cast<std::uint32_t>(ip);
                }
                if (out_table.indptr[0] != 0u || out_table.indptr[m] != out_table.nnz) {
                    err_out = std::string("CPLM CSR v1 ") + label + "_indptr endpoints do not match [0, nnz]";
                    return false;
                }
                for (std::size_t r = 0; r < m; ++r) {
                    if (out_table.indptr[r + 1u] <= out_table.indptr[r]) {
                        err_out = std::string("CPLM CSR v1 ") + label + "_indptr contains empty or decreasing row";
                        return false;
                    }
                    if (out_table.indptr[r + 1u] - out_table.indptr[r] > static_cast<std::uint32_t>(k_lex)) {
                        err_out = std::string("CPLM CSR v1 ") + label + "_indptr row length exceeds lexical_top_k";
                        return false;
                    }
                }

                // 2. Decode & validate strictly ascending keys directly into compact width-adaptive array.
                if (!is_bigram) {
                    if (compact_u16_vocab) out_table.keys_uni_u16.resize(m);
                    else out_table.keys_uni_u32.resize(m);
                } else {
                    if (compact_u16_vocab) out_table.keys_bi_u32.resize(m);
                    else out_table.keys_bi_u64.resize(m);
                }
                const std::uint8_t* p_k = payload + e_keys->begin;
                const std::uint64_t mask_lo = (bi_shift == 16ULL) ? 0xFFFFULL : 0xFFFFFFFFULL;
                std::uint64_t prev_key = 0u;
                for (std::size_t r = 0; r < m; ++r) {
                    std::uint64_t raw_key = 0u;
                    if (keys_dt == "U16") {
                        raw_key = static_cast<std::uint64_t>(ReadLeU16(p_k + r * 2u));
                    } else if (keys_dt == "U32") {
                        raw_key = static_cast<std::uint64_t>(ReadLeU32(p_k + r * 4u));
                    } else {
                        const std::int64_t sk = ReadLeI64(p_k + r * 8u);
                        if (sk < 0) {
                            err_out = std::string("CPLM CSR v1 ") + label + "_keys contains negative I64 key";
                            return false;
                        }
                        raw_key = static_cast<std::uint64_t>(sk);
                    }
                    std::uint64_t compact_key = 0u;
                    if (!is_bigram) {
                        if (raw_key >= eff_v) {
                            err_out = "CPLM CSR v1 uni_keys token ID >= vocab_size";
                            return false;
                        }
                        compact_key = raw_key;
                    } else {
                        const std::uint64_t prev_t = raw_key >> bi_shift;
                        const std::uint64_t cur_t = raw_key & mask_lo;
                        if (prev_t >= eff_v || cur_t >= eff_v) {
                            err_out = "CPLM CSR v1 bi_keys unpacked token ID >= vocab_size";
                            return false;
                        }
                        compact_key = compact_u16_vocab
                                          ? ((prev_t << 16u) | cur_t)
                                          : ((prev_t << 32u) | cur_t);
                    }
                    if (r > 0u && compact_key <= prev_key) {
                        err_out = std::string("CPLM CSR v1 ") + label + "_keys must be strictly sorted ascending";
                        return false;
                    }
                    prev_key = compact_key;
                    if (!is_bigram) {
                        if (compact_u16_vocab) out_table.keys_uni_u16[r] = static_cast<std::uint16_t>(compact_key);
                        else out_table.keys_uni_u32[r] = static_cast<std::uint32_t>(compact_key);
                    } else {
                        if (compact_u16_vocab) out_table.keys_bi_u32[r] = static_cast<std::uint32_t>(compact_key);
                        else out_table.keys_bi_u64[r] = compact_key;
                    }
                }

                // 3. Decode & validate ids + cnts directly into compact CSR arrays (zero dense [M, K] alloc).
                if (compact_u16_vocab) out_table.ids_u16.resize(nnz_sz);
                else out_table.ids_u32.resize(nnz_sz);
                if (out_table.cnts_is_u16) out_table.cnts_u16.resize(nnz_sz);
                else out_table.cnts_f32.resize(nnz_sz);

                const std::uint8_t* p_id = payload + e_ids->begin;
                const std::uint8_t* p_c = payload + e_cnts->begin;
                std::vector<std::uint32_t> row_seen;
                row_seen.reserve(k_lex);
                for (std::size_t r = 0; r < m; ++r) {
                    const std::uint32_t beg = out_table.indptr[r];
                    const std::uint32_t end = out_table.indptr[r + 1u];
                    row_seen.clear();
                    double prev_cnt_d = std::numeric_limits<double>::infinity();
                    std::uint32_t prev_id_ord = 0u;
                    bool have_prev = false;
                    for (std::uint32_t idx = beg; idx < end; ++idx) {
                        const std::uint64_t cid_u64 = (ids_dt == "U16")
                                                          ? static_cast<std::uint64_t>(ReadLeU16(p_id + static_cast<std::size_t>(idx) * 2u))
                                                          : static_cast<std::uint64_t>(ReadLeU32(p_id + static_cast<std::size_t>(idx) * 4u));
                        if (cid_u64 >= eff_v) {
                            err_out = std::string("CPLM CSR v1 ") + label + "_ids contains token ID >= vocab_size";
                            return false;
                        }
                        const auto cid = static_cast<std::uint32_t>(cid_u64);
                        for (std::uint32_t prev_cid : row_seen) {
                            if (prev_cid == cid) {
                                err_out = std::string("CPLM CSR v1 ") + label + "_ids contains duplicate ID within row";
                                return false;
                            }
                        }
                        row_seen.push_back(cid);

                        double cnt_ord = 0.0;
                        if (cnts_dt == "U16") {
                            const std::uint16_t u = ReadLeU16(p_c + static_cast<std::size_t>(idx) * 2u);
                            if (u == 0u) {
                                err_out = std::string("CPLM CSR v1 ") + label + "_cnts must be strictly positive and finite";
                                return false;
                            }
                            cnt_ord = static_cast<double>(u);
                            out_table.cnts_u16[idx] = u;
                        } else if (cnts_dt == "U32") {
                            const std::uint32_t u = ReadLeU32(p_c + static_cast<std::size_t>(idx) * 4u);
                            if (u == 0u) {
                                err_out = std::string("CPLM CSR v1 ") + label + "_cnts must be strictly positive and finite";
                                return false;
                            }
                            cnt_ord = static_cast<double>(u);
                            out_table.cnts_f32[idx] = static_cast<float>(u);
                        } else {
                            const float cval = std::bit_cast<float>(ReadLeU32(p_c + static_cast<std::size_t>(idx) * 4u));
                            if (!std::isfinite(cval) || cval <= 0.0F) {
                                err_out = std::string("CPLM CSR v1 ") + label + "_cnts must be strictly positive and finite";
                                return false;
                            }
                            cnt_ord = static_cast<double>(cval);
                            out_table.cnts_f32[idx] = cval;
                        }
                        if (have_prev && (cnt_ord > prev_cnt_d || (cnt_ord == prev_cnt_d && cid <= prev_id_ord))) {
                            err_out = std::string("CPLM CSR v1 ") + label +
                                      " row is not canonically sorted by (-cnt, id)";
                            return false;
                        }
                        have_prev = true;
                        prev_cnt_d = cnt_ord;
                        prev_id_ord = cid;
                        if (compact_u16_vocab) out_table.ids_u16[idx] = static_cast<std::uint16_t>(cid);
                        else out_table.ids_u32[idx] = cid;
                    }
                }
                return true;
            };

            if (!decode_csr_table("uni", uni_rows, uni_nnz, uni_keys_dt, false, uni_cnts_dt, w.lex_uni_csr) ||
                !decode_csr_table("bi", bi_rows, bi_nnz, bi_keys_dt, true, bi_cnts_dt, w.lex_bi_csr)) {
                return false;
            }
        } else {
            err_out = "CPLM sidecar has unsupported orrery_cplm_lex_format '" + lex_format + "'";
            return false;
        }
    }

    // Check no unexpected extra tensors exist (fail closed on unimplemented features like bigram_log_pmi).
    for (const auto& [name, _] : tensors) {
        if (consumed.find(name) == consumed.end()) {
            err_out = "CPLM sidecar contains unexpected tensor '" + name + "'";
            return false;
        }
    }

    return BuildFromWeights(cfg, std::move(w), out_head, err_out);
}

bool CplmHead::BuildFromWeights(const CplmConfig& cfg, CplmWeights weights,
                                CplmHead& out_head, std::string& err_out) {
    err_out.clear();
    if (cfg.dim < 2u || (cfg.dim % 2u) != 0u || cfg.hidden_size == 0u || cfg.vocab_size == 0u) {
        err_out = "CplmHead invalid config dimensions";
        return false;
    }
    if (cfg.vocab_size > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        err_out = "CplmHead vocab_size exceeds INT32_MAX";
        return false;
    }
    if (cfg.use_uncertainty_gate && !cfg.use_induction) {
        err_out = "CplmHead use_uncertainty_gate requires use_induction";
        return false;
    }
    if (cfg.use_support_tilt && !(cfg.use_uncertainty_gate && cfg.use_induction)) {
        err_out = "CplmHead use_support_tilt requires use_uncertainty_gate and use_induction";
        return false;
    }
    if (cfg.use_novel_lexical_mem && !(cfg.use_uncertainty_gate && cfg.use_induction)) {
        err_out = "CplmHead use_novel_lexical_mem requires use_uncertainty_gate and use_induction";
        return false;
    }
    if (cfg.use_dirichlet_backoff &&
        !(cfg.use_induction && cfg.use_uncertainty_gate && cfg.use_novel_lexical_mem)) {
        err_out = "CplmHead use_dirichlet_backoff requires use_induction, use_uncertainty_gate, and use_novel_lexical_mem";
        return false;
    }
    if (cfg.use_novel_lexical_mem && (cfg.lexical_top_k == 0u || cfg.lexical_top_k > 256u)) {
        err_out = "CplmHead lexical_top_k must be in [1, 256]";
        return false;
    }
    if (!std::isfinite(cfg.rope_theta) || cfg.rope_theta <= 0.0 ||
        !std::isfinite(cfg.rms_norm_eps) || cfg.rms_norm_eps <= 0.0F) {
        err_out = "CplmHead invalid rope_theta or rms_norm_eps";
        return false;
    }
    const std::size_t dc = cfg.dim;
    const std::size_t d = cfg.hidden_size;
    const std::size_t v = cfg.vocab_size;
    if (weights.q_sym_proj.size() != dc * d || weights.k_sym_proj.size() != dc * d ||
        weights.q_sym_norm.size() != dc || weights.k_sym_norm.size() != dc ||
        weights.w_copy_sym.size() != d || weights.k_sym_sink.size() != dc) {
        err_out = "CplmHead symbol stream weight shape mismatch";
        return false;
    }
    auto check_all_finite = [&](const std::vector<float>& vec, const char* label) -> bool {
        for (float f : vec) {
            if (!std::isfinite(f)) {
                err_out = std::string("CplmHead non-finite weight in ") + label;
                return false;
            }
        }
        return true;
    };
    if (!check_all_finite(weights.q_sym_proj, "q_sym_proj") ||
        !check_all_finite(weights.k_sym_proj, "k_sym_proj") ||
        !check_all_finite(weights.q_sym_norm, "q_sym_norm") ||
        !check_all_finite(weights.k_sym_norm, "k_sym_norm") ||
        !check_all_finite(weights.w_copy_sym, "w_copy_sym") ||
        !std::isfinite(weights.copy_sym_bias) ||
        !check_all_finite(weights.k_sym_sink, "k_sym_sink") ||
        !std::isfinite(weights.sink_sym_bias)) {
        if (err_out.empty()) err_out = "CplmHead non-finite symbol stream scalar";
        return false;
    }
    if (cfg.use_induction) {
        if (weights.q_ind_proj.size() != dc * d || weights.k_ind_proj.size() != dc * d ||
            weights.q_ind_norm.size() != dc || weights.k_ind_norm.size() != dc ||
            weights.w_copy_ind.size() != d || weights.k_ind_sink.size() != dc) {
            err_out = "CplmHead induction stream weight shape mismatch";
            return false;
        }
        if (!check_all_finite(weights.q_ind_proj, "q_ind_proj") ||
            !check_all_finite(weights.k_ind_proj, "k_ind_proj") ||
            !check_all_finite(weights.q_ind_norm, "q_ind_norm") ||
            !check_all_finite(weights.k_ind_norm, "k_ind_norm") ||
            !check_all_finite(weights.w_copy_ind, "w_copy_ind") ||
            !std::isfinite(weights.copy_ind_bias) ||
            !check_all_finite(weights.k_ind_sink, "k_ind_sink") ||
            !std::isfinite(weights.sink_ind_bias) ||
            !std::isfinite(weights.sink_ind_len_scale) ||
            !std::isfinite(weights.ssmax_ind) ||
            !std::isfinite(weights.sfx_weights[0]) ||
            !std::isfinite(weights.sfx_weights[1]) ||
            !std::isfinite(weights.sfx_weights[2]) ||
            !std::isfinite(weights.raw_recency)) {
            if (err_out.empty()) err_out = "CplmHead non-finite induction stream scalar";
            return false;
        }
    }
    if (cfg.use_uncertainty_gate) {
        if (weights.router_gate_prior.size() != kCplmNumGateFeatures * 2u ||
            weights.router_gate_fc1_w.size() != kCplmGateHiddenDim * kCplmNumGateFeatures ||
            weights.router_gate_fc1_b.size() != kCplmGateHiddenDim ||
            weights.router_gate_fc2_w.size() != 2u * kCplmGateHiddenDim) {
            err_out = "CplmHead uncertainty gate weight shape mismatch";
            return false;
        }
        if (!check_all_finite(weights.router_gate_prior, "router_gate_prior") ||
            !check_all_finite(weights.router_gate_fc1_w, "router_gate_fc1_w") ||
            !check_all_finite(weights.router_gate_fc1_b, "router_gate_fc1_b") ||
            !check_all_finite(weights.router_gate_fc2_w, "router_gate_fc2_w")) {
            return false;
        }
    }
    if (cfg.use_pmi_prior) {
        if (weights.unigram_log_prior.size() != v || weights.lm_delta_bias.size() != v) {
            err_out = "CplmHead PMI prior weight shape mismatch";
            return false;
        }
        if (!check_all_finite(weights.unigram_log_prior, "unigram_log_prior") ||
            !std::isfinite(weights.prior_scale) ||
            !check_all_finite(weights.lm_delta_bias, "lm_delta_bias")) {
            if (err_out.empty()) err_out = "CplmHead non-finite PMI prior_scale";
            return false;
        }
    }
    if (cfg.use_support_tilt) {
        if (weights.support_tilt_w.size() != kCplmSupportTiltFeatures) {
            err_out = "CplmHead support_tilt weight shape mismatch";
            return false;
        }
        if (!check_all_finite(weights.support_tilt_w, "support_tilt_w") ||
            !std::isfinite(weights.support_tilt_b)) {
            if (err_out.empty()) err_out = "CplmHead non-finite support_tilt bias";
            return false;
        }
    }
    if (cfg.use_novel_lexical_mem) {
        const std::size_t expected_lex_feats =
            cfg.use_dirichlet_backoff ? kCplmDirichletLexGateFeatures : kCplmNovelLexGateFeatures;
        if (weights.novel_lex_gate_w.size() != expected_lex_feats) {
            err_out = "CplmHead novel_lex_gate_w shape mismatch";
            return false;
        }
        if (!check_all_finite(weights.novel_lex_gate_w, "novel_lex_gate_w") ||
            !std::isfinite(weights.novel_lex_gate_b)) {
            if (err_out.empty()) err_out = "CplmHead non-finite novel_lex_gate_b";
            return false;
        }
        if (cfg.use_dirichlet_backoff &&
            (!std::isfinite(weights.raw_dirichlet_tau) || !std::isfinite(weights.raw_count_gamma))) {
            err_out = "CplmHead non-finite Dirichlet backoff scalar";
            return false;
        }
        const std::size_t k_lex = cfg.lexical_top_k;
        const bool compact_u16_vocab = (v <= 65536u);
        auto validate_csr_table = [&](const char* label, bool is_bigram, const CplmCsrLexTable& tbl) -> bool {
            if (tbl.empty()) {
                if (tbl.has_any_storage()) {
                    err_out = std::string("CplmHead lexical CSR ") + label + " empty table has dangling storage";
                    return false;
                }
                return true;
            }
            if (tbl.is_bigram != is_bigram || tbl.compact_u16_vocab != compact_u16_vocab) {
                err_out = std::string("CplmHead lexical CSR ") + label + " metadata flags mismatch config";
                return false;
            }
            const std::size_t m = static_cast<std::size_t>(tbl.rows);
            const std::size_t nnz_sz = static_cast<std::size_t>(tbl.nnz);
            if (tbl.rows == std::numeric_limits<std::uint32_t>::max() ||
                tbl.indptr.size() != m + 1u) {
                err_out = std::string("CplmHead lexical CSR ") + label + " indptr shape mismatch";
                return false;
            }
            const bool has_bi_dir = !tbl.prev_offsets.empty() || !tbl.cur_keys_u16.empty() || tbl.dir_vocab_size != 0u;
            const bool keys_ok =
                (!is_bigram && !has_bi_dir &&  compact_u16_vocab && tbl.keys_uni_u16.size() == m && tbl.keys_uni_u32.empty() && tbl.keys_bi_u32.empty() && tbl.keys_bi_u64.empty()) ||
                (!is_bigram && !has_bi_dir && !compact_u16_vocab && tbl.keys_uni_u32.size() == m && tbl.keys_uni_u16.empty() && tbl.keys_bi_u32.empty() && tbl.keys_bi_u64.empty()) ||
                ( is_bigram &&  compact_u16_vocab && !has_bi_dir && tbl.keys_bi_u32.size() == m && tbl.keys_uni_u16.empty() && tbl.keys_uni_u32.empty() && tbl.keys_bi_u64.empty()) ||
                ( is_bigram &&  compact_u16_vocab &&  has_bi_dir && tbl.keys_bi_u32.empty() && tbl.dir_vocab_size == static_cast<std::uint32_t>(v) && tbl.prev_offsets.size() == v + 1u && tbl.cur_keys_u16.size() == m && tbl.keys_uni_u16.empty() && tbl.keys_uni_u32.empty() && tbl.keys_bi_u64.empty()) ||
                ( is_bigram && !has_bi_dir && !compact_u16_vocab && tbl.keys_bi_u64.size() == m && tbl.keys_uni_u16.empty() && tbl.keys_uni_u32.empty() && tbl.keys_bi_u32.empty());
            const bool ids_ok =
                ( compact_u16_vocab && tbl.ids_u16.size() == nnz_sz && tbl.ids_u32.empty()) ||
                (!compact_u16_vocab && tbl.ids_u32.size() == nnz_sz && tbl.ids_u16.empty());
            const bool cnts_ok =
                ( tbl.cnts_is_u16 && tbl.cnts_u16.size() == nnz_sz && tbl.cnts_f32.empty()) ||
                (!tbl.cnts_is_u16 && tbl.cnts_f32.size() == nnz_sz && tbl.cnts_u16.empty());
            if (!keys_ok || !ids_ok || !cnts_ok) {
                err_out = std::string("CplmHead lexical CSR ") + label + " array length mismatch";
                return false;
            }
            if (tbl.indptr[0] != 0u || tbl.indptr[m] != tbl.nnz) {
                err_out = std::string("CplmHead lexical CSR ") + label + " indptr endpoints mismatch";
                return false;
            }
            if (is_bigram && compact_u16_vocab && has_bi_dir) {
                if (tbl.prev_offsets[0] != 0u || tbl.prev_offsets[v] != tbl.rows) {
                    err_out = std::string("CplmHead lexical CSR ") + label + " prev_offsets endpoints mismatch";
                    return false;
                }
                for (std::size_t p = 0u; p < v; ++p) {
                    const std::uint32_t begin = tbl.prev_offsets[p];
                    const std::uint32_t end = tbl.prev_offsets[p + 1u];
                    if (begin > end || end > tbl.rows) {
                        err_out = std::string("CplmHead lexical CSR ") + label + " invalid prev_offsets span";
                        return false;
                    }
                    for (std::uint32_t r = begin; r < end; ++r) {
                        const std::uint32_t ck = tbl.cur_keys_u16[r];
                        if (ck >= v || (r > begin && ck <= tbl.cur_keys_u16[r - 1u])) {
                            err_out = std::string("CplmHead lexical CSR ") + label + " invalid cur_keys_u16 ordering";
                            return false;
                        }
                    }
                }
                for (std::size_t r = 0; r < m; ++r) {
                    if (tbl.indptr[r + 1u] < tbl.indptr[r] ||
                        tbl.indptr[r + 1u] - tbl.indptr[r] > static_cast<std::uint32_t>(k_lex)) {
                        err_out = std::string("CplmHead lexical CSR ") + label + " invalid indptr row span";
                        return false;
                    }
                }
            } else {
                std::uint64_t prev_key = 0u;
                for (std::size_t r = 0; r < m; ++r) {
                    if (tbl.indptr[r + 1u] < tbl.indptr[r] ||
                        tbl.indptr[r + 1u] - tbl.indptr[r] > static_cast<std::uint32_t>(k_lex)) {
                        err_out = std::string("CplmHead lexical CSR ") + label + " invalid indptr row span";
                        return false;
                    }
                    std::uint64_t cur_key = 0u;
                    if (!is_bigram) {
                        cur_key = compact_u16_vocab ? static_cast<std::uint64_t>(tbl.keys_uni_u16[r])
                                                    : static_cast<std::uint64_t>(tbl.keys_uni_u32[r]);
                        if (cur_key >= v) {
                            err_out = std::string("CplmHead lexical CSR ") + label + " key out of vocab range";
                            return false;
                        }
                    } else {
                        cur_key = compact_u16_vocab ? static_cast<std::uint64_t>(tbl.keys_bi_u32[r])
                                                    : tbl.keys_bi_u64[r];
                        const std::uint64_t p_t = compact_u16_vocab ? (cur_key >> 16u) : (cur_key >> 32u);
                        const std::uint64_t c_t = compact_u16_vocab ? (cur_key & 0xFFFFULL) : (cur_key & 0xFFFFFFFFULL);
                        if (p_t >= v || c_t >= v) {
                            err_out = std::string("CplmHead lexical CSR ") + label + " bigram key out of vocab range";
                            return false;
                        }
                    }
                    if (r > 0u && cur_key <= prev_key) {
                        err_out = std::string("CplmHead lexical CSR ") + label + " keys must be strictly sorted ascending";
                        return false;
                    }
                    prev_key = cur_key;
                }
            }
            for (std::size_t idx = 0; idx < nnz_sz; ++idx) {
                const std::uint64_t cid = compact_u16_vocab ? static_cast<std::uint64_t>(tbl.ids_u16[idx])
                                                            : static_cast<std::uint64_t>(tbl.ids_u32[idx]);
                if (cid >= v) {
                    err_out = std::string("CplmHead lexical CSR ") + label + " id out of vocab range";
                    return false;
                }
                if (tbl.cnts_is_u16) {
                    if (tbl.cnts_u16[idx] == 0u) {
                        err_out = std::string("CplmHead lexical CSR ") + label + " count must be strictly positive";
                        return false;
                    }
                } else {
                    const float c = tbl.cnts_f32[idx];
                    if (!std::isfinite(c) || c <= 0.0F) {
                        err_out = std::string("CplmHead lexical CSR ") + label + " count must be finite and positive";
                        return false;
                    }
                }
            }
            return true;
        };

        auto validate_and_compact_lex = [&](const char* label,
                                            bool is_bigram,
                                            std::vector<std::int64_t>& keys,
                                            std::vector<std::int32_t>& ids,
                                            std::vector<float>& cnts,
                                            CplmCsrLexTable& csr) -> bool {
            const bool has_legacy = !keys.empty() || !ids.empty() || !cnts.empty();
            if (!has_legacy) {
                return validate_csr_table(label, is_bigram, csr);
            }
            if (csr.has_any_storage()) {
                err_out = std::string("CplmHead lexical ") + label + " specifies both native CSR and legacy dense arrays";
                return false;
            }
            const std::size_t m = keys.size();
            if (m > std::numeric_limits<std::size_t>::max() / k_lex ||
                ids.size() != m * k_lex || cnts.size() != m * k_lex) {
                err_out = std::string("CplmHead lexical ") + label + " table shape mismatch";
                return false;
            }
            if (m >= static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
                err_out = std::string("CplmHead lexical ") + label + " row count exceeds uint32_t capacity";
                return false;
            }
            for (std::size_t i = 0; i < m; ++i) {
                if (keys[i] < 0) {
                    err_out = std::string("CplmHead lexical ") + label + "_keys contains negative key";
                    return false;
                }
                if (!is_bigram) {
                    if (static_cast<std::uint64_t>(keys[i]) >= v) {
                        err_out = std::string("CplmHead lexical ") + label + "_keys token ID >= vocab_size";
                        return false;
                    }
                } else {
                    const std::uint64_t raw = static_cast<std::uint64_t>(keys[i]);
                    const std::uint64_t p_t = raw >> 32u;
                    const std::uint64_t c_t = raw & 0xFFFFFFFFULL;
                    if (p_t >= v || c_t >= v) {
                        err_out = std::string("CplmHead lexical ") + label + "_keys bigram token ID >= vocab_size";
                        return false;
                    }
                }
                if (i > 0u && keys[i] <= keys[i - 1u]) {
                    err_out = std::string("CplmHead lexical ") + label + "_keys must be strictly sorted ascending";
                    return false;
                }
            }
            for (std::int32_t tid : ids) {
                if (tid < 0 || static_cast<std::size_t>(tid) > v) {
                    err_out = std::string("CplmHead lexical ") + label + "_ids out of [0, vocab_size] range";
                    return false;
                }
            }
            for (float c : cnts) {
                if (!std::isfinite(c) || c < 0.0F) {
                    err_out = std::string("CplmHead lexical ") + label + "_cnts must be finite and non-negative";
                    return false;
                }
            }

            // Count exact active non-zeros and check whether counts fit lossless uint16_t.
            std::uint64_t nnz_u64 = 0u;
            bool all_u16 = true;
            for (std::size_t idx = 0; idx < ids.size(); ++idx) {
                const std::size_t tid = static_cast<std::size_t>(ids[idx]);
                const float c = cnts[idx];
                if (tid < v && c > 0.0F) {
                    ++nnz_u64;
                    if (!(c >= 1.0F && c <= 65535.0F && std::floor(c) == c)) {
                        all_u16 = false;
                    }
                }
            }
            if (nnz_u64 > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
                err_out = std::string("CplmHead lexical ") + label + " active nnz exceeds uint32_t capacity";
                return false;
            }
            if (m > 0u) {
                csr.clear();
                csr.rows = static_cast<std::uint32_t>(m);
                csr.nnz = static_cast<std::uint32_t>(nnz_u64);
                csr.is_bigram = is_bigram;
                csr.compact_u16_vocab = compact_u16_vocab;
                csr.cnts_is_u16 = all_u16;
                csr.indptr.resize(m + 1u);
                if (!is_bigram) {
                    if (compact_u16_vocab) csr.keys_uni_u16.resize(m);
                    else csr.keys_uni_u32.resize(m);
                } else {
                    if (compact_u16_vocab) csr.keys_bi_u32.resize(m);
                    else csr.keys_bi_u64.resize(m);
                }
                const std::size_t nnz_sz = static_cast<std::size_t>(nnz_u64);
                if (compact_u16_vocab) csr.ids_u16.resize(nnz_sz);
                else csr.ids_u32.resize(nnz_sz);
                if (all_u16) csr.cnts_u16.resize(nnz_sz);
                else csr.cnts_f32.resize(nnz_sz);

                std::uint32_t out_pos = 0u;
                csr.indptr[0] = 0u;
                for (std::size_t r = 0; r < m; ++r) {
                    if (!is_bigram) {
                        if (compact_u16_vocab) csr.keys_uni_u16[r] = static_cast<std::uint16_t>(keys[r]);
                        else csr.keys_uni_u32[r] = static_cast<std::uint32_t>(keys[r]);
                    } else {
                        const std::uint64_t raw = static_cast<std::uint64_t>(keys[r]);
                        const std::uint64_t p_t = raw >> 32u;
                        const std::uint64_t c_t = raw & 0xFFFFFFFFULL;
                        if (compact_u16_vocab) csr.keys_bi_u32[r] = static_cast<std::uint32_t>((p_t << 16u) | c_t);
                        else csr.keys_bi_u64[r] = raw;
                    }
                    const std::size_t row_base = r * k_lex;
                    for (std::size_t j = 0; j < k_lex; ++j) {
                        const std::size_t tid = static_cast<std::size_t>(ids[row_base + j]);
                        const float c = cnts[row_base + j];
                        if (tid < v && c > 0.0F) {
                            if (compact_u16_vocab) csr.ids_u16[out_pos] = static_cast<std::uint16_t>(tid);
                            else csr.ids_u32[out_pos] = static_cast<std::uint32_t>(tid);
                            if (all_u16) csr.cnts_u16[out_pos] = static_cast<std::uint16_t>(c);
                            else csr.cnts_f32[out_pos] = c;
                            ++out_pos;
                        }
                    }
                    csr.indptr[r + 1u] = out_pos;
                }
            } else {
                csr.clear();
            }

            // Release legacy dense vectors with guaranteed zero capacity so only compact native CSR stays resident.
            std::vector<std::int64_t>{}.swap(keys);
            std::vector<std::int32_t>{}.swap(ids);
            std::vector<float>{}.swap(cnts);
            return true;
        };

        if (!validate_and_compact_lex("uni", false, weights.lex_uni_keys, weights.lex_uni_ids,
                                      weights.lex_uni_cnts, weights.lex_uni_csr) ||
            !validate_and_compact_lex("bi", true, weights.lex_bi_keys, weights.lex_bi_ids,
                                      weights.lex_bi_cnts, weights.lex_bi_csr)) {
            return false;
        }
        if (compact_u16_vocab && !weights.lex_bi_csr.empty()) {
            if (!weights.lex_bi_csr.build_bigram_directory(static_cast<std::uint32_t>(v))) {
                err_out = "CplmHead failed to build compact bigram prefix directory";
                return false;
            }
        }
    }

    CplmHead candidate;
    candidate.cfg_ = cfg;
    if (candidate.cfg_.use_induction) {
        candidate.cfg_.ind_rope_dim =
            std::max<std::size_t>(2u, (candidate.cfg_.dim / 2u) & ~static_cast<std::size_t>(1u));
    } else {
        candidate.cfg_.ind_rope_dim = 0u;
    }
    candidate.w_ = std::move(weights);
    if (!candidate.Finalize(err_out)) {
        return false;
    }
    out_head = std::move(candidate);
    return true;
}

bool CplmHead::Finalize(std::string& err_out) {
    const std::size_t dc = cfg_.dim;
    if (cfg_.use_q8_pointer_keys && (dc == 0u || (dc % 32u) != 0u)) {
        err_out = "CplmHead use_q8_pointer_keys requires dim to be a positive multiple of 32";
        return false;
    }
    inv_sqrt_dim_ = 1.0F / std::sqrt(static_cast<float>(dc));
    ln_vocab_ = std::log(static_cast<float>(std::max<std::size_t>(2u, cfg_.vocab_size)));

    // Precompute RoPE inverse frequencies in FP64 (matches Orrery `RotaryEmbedding`).
    const std::size_t sym_half = dc / 2u;
    inv_freq_sym_.resize(sym_half);
    for (std::size_t i = 0; i < sym_half; ++i) {
        const double exponent = static_cast<double>(2u * i) / static_cast<double>(dc);
        inv_freq_sym_[i] = static_cast<float>(1.0 / std::pow(cfg_.rope_theta, exponent));
    }

    k_sym_sink_normed_ = w_.k_sym_sink;
    RmsNormInPlace(k_sym_sink_normed_.data(), nullptr, dc, cfg_.rms_norm_eps);

    if (cfg_.use_induction) {
        const std::size_t ind_half = cfg_.ind_rope_dim / 2u;
        inv_freq_ind_.resize(ind_half);
        for (std::size_t i = 0; i < ind_half; ++i) {
            const double exponent = static_cast<double>(2u * i) / static_cast<double>(cfg_.ind_rope_dim);
            inv_freq_ind_[i] = static_cast<float>(1.0 / std::pow(cfg_.rope_theta, exponent));
        }
        k_ind_sink_normed_ = w_.k_ind_sink;
        RmsNormInPlace(k_ind_sink_normed_.data(), nullptr, dc, cfg_.rms_norm_eps);

        const float sw0 = Softplus(w_.sfx_weights[0]);
        const float sw1 = Softplus(w_.sfx_weights[1]);
        const float sw2 = Softplus(w_.sfx_weights[2]);
        sfx_c1_ = sw0;
        sfx_c2_ = sw0 + sw1;
        sfx_c3_ = sfx_c2_ + sw2;
        recency_coef_ = Softplus(w_.raw_recency);
        ssmax_coef_ = Softplus(w_.ssmax_ind);
        sink_len_coef_ = Softplus(w_.sink_ind_len_scale);
    }

    (void)err_out;
    return true;
}

std::size_t CplmHead::LexicalResidentBytes() const noexcept {
    return w_.lex_uni_csr.resident_bytes() +
           w_.lex_bi_csr.resident_bytes() +
           w_.lex_uni_keys.size() * sizeof(std::int64_t) +
           w_.lex_uni_ids.size() * sizeof(std::int32_t) +
           w_.lex_uni_cnts.size() * sizeof(float) +
           w_.lex_bi_keys.size() * sizeof(std::int64_t) +
           w_.lex_bi_ids.size() * sizeof(std::int32_t) +
           w_.lex_bi_cnts.size() * sizeof(float);
}

std::size_t CplmHead::LexicalAllocatedBytes() const noexcept {
    return w_.lex_uni_csr.allocated_bytes() +
           w_.lex_bi_csr.allocated_bytes() +
           w_.lex_uni_keys.capacity() * sizeof(std::int64_t) +
           w_.lex_uni_ids.capacity() * sizeof(std::int32_t) +
           w_.lex_uni_cnts.capacity() * sizeof(float) +
           w_.lex_bi_keys.capacity() * sizeof(std::int64_t) +
           w_.lex_bi_ids.capacity() * sizeof(std::int32_t) +
           w_.lex_bi_cnts.capacity() * sizeof(float);
}

void CplmHead::ProjectSymQK(const float* h_normed, std::int32_t doc_pos, float* out_q, float* out_k) const noexcept {
    const std::size_t dc = cfg_.dim;
    const std::size_t d = cfg_.hidden_size;
    detail::Avx2CplmMatVec(w_.q_sym_proj.data(), h_normed, dc, d, out_q);
    detail::Avx2CplmMatVec(w_.k_sym_proj.data(), h_normed, dc, d, out_k);
    RmsNormInPlace(out_q, w_.q_sym_norm.data(), dc, cfg_.rms_norm_eps);
    RmsNormInPlace(out_k, w_.k_sym_norm.data(), dc, cfg_.rms_norm_eps);
    ApplySplitHalfRopeInPlace(out_q, dc, doc_pos, inv_freq_sym_);
    ApplySplitHalfRopeInPlace(out_k, dc, doc_pos, inv_freq_sym_);
}

void CplmHead::ProjectIndQK(const float* h_normed, std::int32_t doc_pos, float* out_q, float* out_k) const noexcept {
    const std::size_t dc = cfg_.dim;
    const std::size_t d = cfg_.hidden_size;
    const std::size_t rdim = cfg_.ind_rope_dim;
    const std::size_t off = dc - rdim;
    detail::Avx2CplmMatVec(w_.q_ind_proj.data(), h_normed, dc, d, out_q);
    detail::Avx2CplmMatVec(w_.k_ind_proj.data(), h_normed, dc, d, out_k);
    RmsNormInPlace(out_q, w_.q_ind_norm.data(), dc, cfg_.rms_norm_eps);
    RmsNormInPlace(out_k, w_.k_ind_norm.data(), dc, cfg_.rms_norm_eps);
    ApplySplitHalfRopeInPlace(out_q + off, rdim, doc_pos, inv_freq_ind_);
    ApplySplitHalfRopeInPlace(out_k + off, rdim, doc_pos, inv_freq_ind_);
}

bool CplmHead::Score(CplmSession& session, CplmWorkspace& ws, const float* h_normed,
                     std::int32_t current_token_id, const float* base_logits,
                     const float* lm_w_mean_opt, float softcap,
                     float* out_log_probs, CplmScoreResult& out_result,
                     bool commit_to_session, std::string* err_out) const {
    if (h_normed == nullptr || base_logits == nullptr || out_log_probs == nullptr) {
        if (err_out != nullptr) *err_out = "CplmHead::Score received null pointer argument";
        return false;
    }
    if (current_token_id < 0 || static_cast<std::size_t>(current_token_id) >= cfg_.vocab_size) {
        if (err_out != nullptr) *err_out = "CplmHead::Score token_id out of vocab range";
        return false;
    }
    if (cfg_.use_pmi_prior && lm_w_mean_opt == nullptr) {
        if (err_out != nullptr) *err_out = "CplmHead PMI prior requires non-null lm_w_mean_opt vector";
        return false;
    }
    ws.EnsureDim(cfg_.dim);
    if (commit_to_session) {
        const std::size_t prev_len = session.size();
        if (!session.Append(*this, h_normed, current_token_id, ws.q_sym.data(),
                            cfg_.use_induction ? ws.q_ind.data() : nullptr, err_out)) {
            return false;
        }
        const std::size_t doc_start = session.current_doc_start();
        const std::size_t doc_len = session.size() - doc_start;
        const std::int32_t dp_q = session.current_doc_pos();
        const bool use_q8 = session.use_q8_pointer_keys_;
        const bool ok = ScoreInternal(session.tokens_.data(),
                                      use_q8 ? nullptr : session.k_sym_.data(),
                                      (!use_q8 && cfg_.use_induction) ? session.k_ind_.data() : nullptr,
                                      use_q8 ? session.k_sym_q8_.data() : nullptr,
                                      (use_q8 && cfg_.use_induction) ? session.k_ind_q8_.data() : nullptr,
                                      doc_start, doc_len, dp_q,
                                      ws.q_sym.data(), cfg_.use_induction ? ws.q_ind.data() : nullptr,
                                      ws, h_normed, base_logits, lm_w_mean_opt, softcap,
                                      out_log_probs, out_result, err_out);
        if (!ok) {
            session.Truncate(prev_len);
        }
        return ok;
    }

    // Non-mutating score: construct temporary view of the active doc + pending token.
    if (session.use_q8_pointer_keys_ && (cfg_.dim == 0u || (cfg_.dim % 32u) != 0u)) {
        if (err_out != nullptr) {
            *err_out = "CplmHead::Score Q8_0 pointer keys require dim divisible by 32";
        }
        return false;
    }
    if (!session.empty() && (session.dim_ != cfg_.dim || session.use_induction_ != cfg_.use_induction)) {
        if (err_out != nullptr) {
            *err_out = "CplmHead::Score session head geometry mismatch";
        }
        return false;
    }
    const std::size_t prev_len = session.size();
    const bool is_new_doc = (prev_len == 0u) || (cfg_.bos_token_id >= 0 && current_token_id == cfg_.bos_token_id);
    const std::size_t doc_start = is_new_doc ? prev_len : session.current_doc_start();
    const std::int32_t dp_q = is_new_doc ? 0 : (session.current_doc_pos() + 1);
    const std::size_t doc_len = static_cast<std::size_t>(dp_q) + 1u;

    std::vector<std::int32_t> tmp_toks(doc_len);
    if (doc_len > 1u) {
        std::memcpy(tmp_toks.data(), session.tokens_.data() + doc_start, (doc_len - 1u) * sizeof(std::int32_t));
    }
    tmp_toks[doc_len - 1u] = current_token_id;

    if (session.use_q8_pointer_keys_) {
        const std::size_t bpk = cfg_.dim / 32u;
        std::vector<CplmPointerBlockQ8_0> tmp_ks_q8(doc_len * bpk);
        std::vector<CplmPointerBlockQ8_0> tmp_ki_q8;
        if (doc_len > 1u) {
            std::memcpy(tmp_ks_q8.data(), session.k_sym_q8_.data() + doc_start * bpk,
                        (doc_len - 1u) * bpk * sizeof(CplmPointerBlockQ8_0));
        }
        ProjectSymQK(h_normed, dp_q, ws.q_sym.data(), ws.k_sym.data());
        QuantizeCplmKeyFp32ToQ8_0(ws.k_sym.data(), bpk, tmp_ks_q8.data() + (doc_len - 1u) * bpk);
        if (cfg_.use_induction) {
            tmp_ki_q8.resize(doc_len * bpk);
            if (doc_len > 1u) {
                std::memcpy(tmp_ki_q8.data(), session.k_ind_q8_.data() + doc_start * bpk,
                            (doc_len - 1u) * bpk * sizeof(CplmPointerBlockQ8_0));
            }
            ProjectIndQK(h_normed, dp_q, ws.q_ind.data(), ws.k_ind.data());
            QuantizeCplmKeyFp32ToQ8_0(ws.k_ind.data(), bpk, tmp_ki_q8.data() + (doc_len - 1u) * bpk);
        }
        return ScoreInternal(tmp_toks.data(), nullptr, nullptr,
                             tmp_ks_q8.data(), cfg_.use_induction ? tmp_ki_q8.data() : nullptr,
                             0u, doc_len, dp_q,
                             ws.q_sym.data(), cfg_.use_induction ? ws.q_ind.data() : nullptr,
                             ws, h_normed, base_logits, lm_w_mean_opt, softcap,
                             out_log_probs, out_result, err_out);
    }

    std::vector<float> tmp_ks(doc_len * cfg_.dim);
    std::vector<float> tmp_ki;
    if (doc_len > 1u) {
        std::memcpy(tmp_ks.data(), session.k_sym_.data() + doc_start * cfg_.dim,
                    (doc_len - 1u) * cfg_.dim * sizeof(float));
    }
    ProjectSymQK(h_normed, dp_q, ws.q_sym.data(), tmp_ks.data() + (doc_len - 1u) * cfg_.dim);
    if (cfg_.use_induction) {
        tmp_ki.resize(doc_len * cfg_.dim);
        if (doc_len > 1u) {
            std::memcpy(tmp_ki.data(), session.k_ind_.data() + doc_start * cfg_.dim,
                        (doc_len - 1u) * cfg_.dim * sizeof(float));
        }
        ProjectIndQK(h_normed, dp_q, ws.q_ind.data(), tmp_ki.data() + (doc_len - 1u) * cfg_.dim);
    }
    return ScoreInternal(tmp_toks.data(), tmp_ks.data(),
                         cfg_.use_induction ? tmp_ki.data() : nullptr,
                         nullptr, nullptr,
                         0u, doc_len, dp_q,
                         ws.q_sym.data(), cfg_.use_induction ? ws.q_ind.data() : nullptr,
                         ws, h_normed, base_logits, lm_w_mean_opt, softcap,
                         out_log_probs, out_result, err_out);
}

bool CplmHead::ScoreLast(const CplmSession& session, CplmWorkspace& ws, const float* h_normed,
                         const float* base_logits, const float* lm_w_mean_opt, float softcap,
                         float* out_log_probs, CplmScoreResult& out_result,
                         std::string* err_out) const {
    if (session.empty() || h_normed == nullptr) {
        if (err_out != nullptr) *err_out = "CplmHead::ScoreLast called with empty session or null hidden state";
        return false;
    }
    if (session.use_q8_pointer_keys_ && (cfg_.dim == 0u || (cfg_.dim % 32u) != 0u)) {
        if (err_out != nullptr) {
            *err_out = "CplmHead::ScoreLast Q8_0 pointer keys require dim divisible by 32";
        }
        return false;
    }
    if (session.dim_ != cfg_.dim || session.use_induction_ != cfg_.use_induction) {
        if (err_out != nullptr) {
            *err_out = "CplmHead::ScoreLast session head geometry mismatch";
        }
        return false;
    }
    ws.EnsureDim(cfg_.dim);
    const std::size_t doc_start = session.current_doc_start();
    const std::size_t doc_len = session.size() - doc_start;
    const std::int32_t dp_q = session.current_doc_pos();
    ProjectSymQK(h_normed, dp_q, ws.q_sym.data(), ws.k_sym.data());
    if (cfg_.use_induction) {
        ProjectIndQK(h_normed, dp_q, ws.q_ind.data(), ws.k_ind.data());
    }
    const bool use_q8 = session.use_q8_pointer_keys_;
    return ScoreInternal(session.tokens_.data(),
                         use_q8 ? nullptr : session.k_sym_.data(),
                         (!use_q8 && cfg_.use_induction) ? session.k_ind_.data() : nullptr,
                         use_q8 ? session.k_sym_q8_.data() : nullptr,
                         (use_q8 && cfg_.use_induction) ? session.k_ind_q8_.data() : nullptr,
                         doc_start, doc_len, dp_q,
                         ws.q_sym.data(), cfg_.use_induction ? ws.q_ind.data() : nullptr,
                         ws, h_normed, base_logits, lm_w_mean_opt, softcap,
                         out_log_probs, out_result, err_out);
}

bool CplmHead::ScoreInternal(const std::int32_t* tok_ptr, const float* k_sym_ptr, const float* k_ind_ptr,
                             const CplmPointerBlockQ8_0* k_sym_q8_ptr, const CplmPointerBlockQ8_0* k_ind_q8_ptr,
                             std::size_t doc_start, std::size_t doc_len, std::int32_t dp_q,
                             const float* q_sym, const float* q_ind,
                             CplmWorkspace& ws, const float* h_normed,
                             const float* base_logits, const float* lm_w_mean_opt, float softcap,
                             float* out_log_probs, CplmScoreResult& out_result,
                             std::string* err_out) const {
    out_result = {};
    if (base_logits == nullptr || out_log_probs == nullptr || doc_len == 0u) {
        if (err_out != nullptr) *err_out = "CplmHead::ScoreInternal invalid pointers or empty doc";
        return false;
    }
    if ((k_sym_q8_ptr != nullptr || k_ind_q8_ptr != nullptr) &&
        (cfg_.dim == 0u || (cfg_.dim % 32u) != 0u)) {
        if (err_out != nullptr) {
            *err_out = "CplmHead::ScoreInternal Q8_0 pointer keys require dim divisible by 32";
        }
        return false;
    }
    const std::size_t v = cfg_.vocab_size;
    const std::size_t dc = cfg_.dim;
    const std::size_t d = cfg_.hidden_size;

    ws.EnsureVocab(v);
    ws.EnsureDocLen(doc_len);

    // 1. Optional output centering + softcap + PMI prior (`modeling_orrery.py:base_lm_logits`).
    const float* eff_logits = base_logits;
    if (cfg_.use_pmi_prior || softcap > 0.0F) {
        float centering_bias = 0.0F;
        if (cfg_.use_pmi_prior) {
            if (lm_w_mean_opt == nullptr) {
                if (err_out != nullptr) {
                    *err_out = "CplmHead PMI prior requires non-null lm_w_mean_opt vector";
                }
                return false;
            }
            centering_bias = -detail::Avx2CplmDot(h_normed, lm_w_mean_opt, d);
        }
        if (softcap > 0.0F) {
            const float inv_sc = 1.0F / softcap;
            for (std::size_t i = 0; i < v; ++i) {
                float z = base_logits[i] + centering_bias;
                z = softcap * std::tanh(z * inv_sc);
                if (cfg_.use_pmi_prior) {
                    z += w_.prior_scale * w_.unigram_log_prior[i] + w_.lm_delta_bias[i];
                }
                ws.logits_buf[i] = z;
            }
        } else {
            detail::Avx2CplmAddCenteredPrior(base_logits, v, centering_bias, w_.prior_scale,
                                             w_.unigram_log_prior.data(), w_.lm_delta_bias.data(),
                                             ws.logits_buf.data());
        }
        eff_logits = ws.logits_buf.data();
    }

    // 2. Mark active-doc seen tokens for `support_tilt` / `novel_lexical_mem` (O(doc_len), generation-stamped).
    const bool need_support = cfg_.use_support_tilt || cfg_.use_novel_lexical_mem;
    const std::uint32_t* seen_ptr = nullptr;
    std::uint32_t cur_seen = 0u;
    if (need_support) {
        cur_seen = ws.NextSeenGen();
        for (std::size_t j = 0; j < doc_len; ++j) {
            const std::int32_t tid = tok_ptr[doc_start + j];
            if (tid >= 0 && static_cast<std::size_t>(tid) < v) {
                ws.seen_gen[static_cast<std::size_t>(tid)] = cur_seen;
            }
        }
        seen_ptr = ws.seen_gen.data();
    }

    // 3. Base LM vocab stats: exact LSE + optional uncertainty features + unseen-support LSE.
    const detail::CplmVocabStatsRaw stats = detail::Avx2CplmVocabStats(eff_logits, v, seen_ptr, cur_seen);
    if (!stats.has_finite || !(stats.sum_exp > 0.0F)) {
        if (err_out != nullptr) *err_out = "CplmHead received non-finite base logits";
        return false;
    }
    const float ln_s = std::log(stats.sum_exp);
    const float lse_base = stats.top1 + ln_s;
    out_result.lse_base = lse_base;

    // 4. Symbol stream pointer attention over active doc `[doc_start, doc_start + doc_len)`.
    if (k_sym_q8_ptr != nullptr) {
        const std::size_t bpk = dc / 32u;
        PointerDotsCplmQ8_0(q_sym, k_sym_q8_ptr + doc_start * bpk, doc_len, bpk, inv_sqrt_dim_, ws.sc_sym.data());
    } else {
        const float* doc_ks = k_sym_ptr + doc_start * dc;
        detail::Avx2CplmPointerDots(q_sym, doc_ks, doc_len, dc, inv_sqrt_dim_, ws.sc_sym.data());
    }
    const float sk_sym = detail::Avx2CplmDot(q_sym, k_sym_sink_normed_.data(), dc) * inv_sqrt_dim_ + w_.sink_sym_bias;

    float max_sc_sym = ws.sc_sym[0];
    for (std::size_t j = 1; j < doc_len; ++j) {
        if (ws.sc_sym[j] > max_sc_sym) max_sc_sym = ws.sc_sym[j];
    }
    const float max_sym_all = std::max(max_sc_sym, sk_sym);
    double sum_exp_sc_sym = 0.0;
    for (std::size_t j = 0; j < doc_len; ++j) {
        sum_exp_sc_sym += std::exp(static_cast<double>(ws.sc_sym[j] - max_sc_sym));
    }
    const float lse_sc_sym = max_sc_sym + static_cast<float>(std::log(sum_exp_sc_sym));
    double sum_exp_sym_all = 0.0;
    for (std::size_t j = 0; j < doc_len; ++j) {
        sum_exp_sym_all += std::exp(static_cast<double>(ws.sc_sym[j] - max_sym_all));
    }
    sum_exp_sym_all += std::exp(static_cast<double>(sk_sym - max_sym_all));
    const float lse_sym_all = max_sym_all + static_cast<float>(std::log(sum_exp_sym_all));
    for (std::size_t j = 0; j < doc_len; ++j) {
        ws.la_sym[j] = ws.sc_sym[j] - lse_sym_all;
    }
    const float ls_sym = sk_sym - lse_sym_all;

    // 5. Induction stream pointer attention over `j in [0, doc_len - 1)` -> token `j + 1`.
    const std::size_t n_ind = (cfg_.use_induction && doc_len > 1u) ? (doc_len - 1u) : 0u;
    float ls_ind = -std::numeric_limits<float>::infinity();
    float max_sc_ind = 0.0F;
    float sk_ind = 0.0F;
    bool has_m1 = false;
    bool has_m2 = false;
    bool has_m3 = false;

    if (cfg_.use_induction) {
        const float dp_q_f = static_cast<float>(dp_q);
        const float ss_mult_ind = 1.0F + ssmax_coef_ * std::log(dp_q_f + 2.718281828459045F) * 0.25F;
        const float sink_len_ind = sink_len_coef_ * std::log(dp_q_f + 1.0F);
        sk_ind = detail::Avx2CplmDot(q_ind, k_ind_sink_normed_.data(), dc) * inv_sqrt_dim_ +
                 w_.sink_ind_bias + sink_len_ind;

        if (n_ind > 0u) {
            const float ind_scale = inv_sqrt_dim_ * ss_mult_ind;
            if (k_ind_q8_ptr != nullptr) {
                const std::size_t bpk = dc / 32u;
                PointerDotsCplmQ8_0(q_ind, k_ind_q8_ptr + doc_start * bpk, n_ind, bpk, ind_scale, ws.sc_ind.data());
            } else {
                const float* doc_ki = k_ind_ptr + doc_start * dc;
                detail::Avx2CplmPointerDots(q_ind, doc_ki, n_ind, dc, ind_scale, ws.sc_ind.data());
            }

            const std::size_t q_abs_in_doc = doc_len - 1u;
            const std::int32_t q_tok0 = tok_ptr[doc_start + q_abs_in_doc];
            const std::int32_t q_tok1 = (dp_q >= 1) ? tok_ptr[doc_start + q_abs_in_doc - 1u] : -2;
            const std::int32_t q_tok2 = (dp_q >= 2) ? tok_ptr[doc_start + q_abs_in_doc - 2u] : -3;

            for (std::size_t j = 0; j < n_ind; ++j) {
                const std::int32_t k_tok0 = tok_ptr[doc_start + j];
                const bool m1 = (q_tok0 == k_tok0);
                bool m2 = false;
                bool m3 = false;
                if (m1) {
                    has_m1 = true;
                    if (dp_q >= 1 && j >= 1u && q_tok1 == tok_ptr[doc_start + j - 1u]) {
                        m2 = true;
                        has_m2 = true;
                        if (dp_q >= 2 && j >= 2u && q_tok2 == tok_ptr[doc_start + j - 2u]) {
                            m3 = true;
                            has_m3 = true;
                        }
                    }
                }
                const float sfx_bonus = m3 ? sfx_c3_ : (m2 ? sfx_c2_ : (m1 ? sfx_c1_ : 0.0F));
                const float dist = static_cast<float>(q_abs_in_doc - j);
                ws.sc_ind[j] += sfx_bonus - recency_coef_ * std::log(dist);
            }

            max_sc_ind = ws.sc_ind[0];
            for (std::size_t j = 1; j < n_ind; ++j) {
                if (ws.sc_ind[j] > max_sc_ind) max_sc_ind = ws.sc_ind[j];
            }
            const float max_ind_all = std::max(max_sc_ind, sk_ind);
            double sum_exp_ind_all = 0.0;
            for (std::size_t j = 0; j < n_ind; ++j) {
                sum_exp_ind_all += std::exp(static_cast<double>(ws.sc_ind[j] - max_ind_all));
            }
            sum_exp_ind_all += std::exp(static_cast<double>(sk_ind - max_ind_all));
            const float lse_ind_all = max_ind_all + static_cast<float>(std::log(sum_exp_ind_all));
            for (std::size_t j = 0; j < n_ind; ++j) {
                ws.la_ind[j] = ws.sc_ind[j] - lse_ind_all;
            }
            ls_ind = sk_ind - lse_ind_all;
        } else {
            // No valid induction keys (`doc_pos == 0`): sink absorbs 100% of induction mass.
            ls_ind = 0.0F;
        }
    }

    // 6. Mixture gate (`log_w_lm0`, `log_w_sym`, `log_w_ind`).
    float phi[kCplmNumGateFeatures]{};
    const float base_z_sym = detail::Avx2CplmDot(h_normed, w_.w_copy_sym.data(), d) + w_.copy_sym_bias;
    float base_z_ind = -std::numeric_limits<float>::infinity();
    float log_w_lm0 = 0.0F;
    float log_w_sym = 0.0F;
    float log_w_ind = -std::numeric_limits<float>::infinity();

    if (cfg_.use_induction) {
        base_z_ind = detail::Avx2CplmDot(h_normed, w_.w_copy_ind.data(), d) + w_.copy_ind_bias;
    }

    if (cfg_.use_uncertainty_gate) {
        const float ent = ln_s + stats.sum_neg_d_exp / stats.sum_exp;
        const float doc_len_q = static_cast<float>(dp_q) + 1.0F;
        const float raw_ind_adv = (n_ind > 0u) ? ((max_sc_ind - sk_ind) / 3.5F) : -4.0F;

        phi[0] = ent / ln_vocab_ - 0.50F;
        phi[1] = -(stats.top1 - lse_base) / ln_vocab_ - 0.40F;
        phi[2] = 0.50F - std::tanh(std::max(0.0F, stats.top1 - stats.top2) * 0.35F);
        phi[3] = std::tanh((max_sc_sym - sk_sym) / 3.0F);
        phi[4] = std::tanh((max_sc_sym - (lse_sc_sym - std::log(doc_len_q))) / 2.5F);
        phi[5] = std::tanh(raw_ind_adv);
        phi[6] = std::log(doc_len_q) / std::log(257.0F) - 0.50F;
        phi[7] = (dp_q == 0) ? 1.0F : 0.0F;
        phi[8] = (has_m1 ? 1.0F : 0.0F) - 0.65F;
        phi[9] = (has_m2 ? 1.0F : 0.0F) + (has_m3 ? 0.50F : 0.0F);

        float hidden[kCplmGateHiddenDim]{};
        for (std::size_t h_i = 0; h_i < kCplmGateHiddenDim; ++h_i) {
            float acc = w_.router_gate_fc1_b[h_i];
            const float* row = w_.router_gate_fc1_w.data() + h_i * kCplmNumGateFeatures;
            for (std::size_t f_i = 0; f_i < kCplmNumGateFeatures; ++f_i) {
                acc += row[f_i] * phi[f_i];
            }
            hidden[h_i] = Silu(acc);
        }
        float gate_mod[2]{};
        for (std::size_t o = 0; o < 2u; ++o) {
            float prior_acc = 0.0F;
            for (std::size_t f_i = 0; f_i < kCplmNumGateFeatures; ++f_i) {
                prior_acc += phi[f_i] * w_.router_gate_prior[f_i * 2u + o];
            }
            float mlp_acc = 0.0F;
            const float* row = w_.router_gate_fc2_w.data() + o * kCplmGateHiddenDim;
            for (std::size_t h_i = 0; h_i < kCplmGateHiddenDim; ++h_i) {
                mlp_acc += hidden[h_i] * row[h_i];
            }
            gate_mod[o] = prior_acc + 4.0F * mlp_acc;
        }
        const float z_lm = 0.0F;
        const float z_sym = base_z_sym + gate_mod[0];
        const float z_ind = base_z_ind + gate_mod[1];
        const float z_max = std::max({z_lm, z_sym, z_ind});
        const float lse_g = z_max + std::log(std::exp(z_lm - z_max) + std::exp(z_sym - z_max) +
                                             std::exp(z_ind - z_max));
        log_w_lm0 = z_lm - lse_g;
        log_w_sym = z_sym - lse_g;
        log_w_ind = z_ind - lse_g;
    } else if (cfg_.use_induction) {
        const float z_lm = lse_base;
        const float z_max = std::max({z_lm, base_z_sym, base_z_ind});
        const float lse_g = z_max + std::log(std::exp(z_lm - z_max) + std::exp(base_z_sym - z_max) +
                                             std::exp(base_z_ind - z_max));
        log_w_lm0 = z_lm - lse_g;
        log_w_sym = base_z_sym - lse_g;
        log_w_ind = base_z_ind - lse_g;
    } else {
        const float z_lm = lse_base;
        const float z_max = std::max(z_lm, base_z_sym);
        const float lse_g = z_max + std::log(std::exp(z_lm - z_max) + std::exp(base_z_sym - z_max));
        log_w_lm0 = z_lm - lse_g;
        log_w_sym = base_z_sym - lse_g;
    }

    const float log_w_gen = cfg_.use_induction
                                ? LogAddExp(LogAddExp(log_w_lm0, log_w_sym + ls_sym), log_w_ind + ls_ind)
                                : LogAddExp(log_w_lm0, log_w_sym + ls_sym);

    // 7. Fill dense generative log-probs, then fuse ONLY O(|S_t|) copy entries via generation-stamped LogAddExp.
    detail::Avx2CplmFillBaseLogProbs(eff_logits, v, log_w_gen - lse_base, out_log_probs);

    const std::uint32_t cur_gen = ws.NextAccumGen();
    auto scatter_copy = [&](std::int32_t tok_id, float log_val) noexcept {
        if (tok_id < 0 || static_cast<std::size_t>(tok_id) >= v || !std::isfinite(log_val)) {
            return;
        }
        const std::size_t uid = static_cast<std::size_t>(tok_id);
        if (ws.accum_gen[uid] != cur_gen) {
            ws.accum_gen[uid] = cur_gen;
            ws.accum_val[uid] = log_val;
            ws.touched_ids.push_back(tok_id);
        } else {
            ws.accum_val[uid] = LogAddExp(ws.accum_val[uid], log_val);
        }
    };

    for (std::size_t j = 0; j < doc_len; ++j) {
        scatter_copy(tok_ptr[doc_start + j], log_w_sym + ws.la_sym[j]);
    }
    if (cfg_.use_induction) {
        for (std::size_t j = 0; j < n_ind; ++j) {
            scatter_copy(tok_ptr[doc_start + j + 1u], log_w_ind + ws.la_ind[j]);
        }
    }

    for (std::int32_t tok_id : ws.touched_ids) {
        const std::size_t uid = static_cast<std::size_t>(tok_id);
        out_log_probs[uid] = LogAddExp(out_log_probs[uid], ws.accum_val[uid]);
    }

    const std::size_t sym_ind_touched = ws.touched_ids.size();

    // 8. Optional support-partitioned log-odds tilt + disjoint exclusive novel-token lexical memory
    //    (`modeling_orrery.py:6945-7250`).
    float log_z = 0.0F;
    float support_tilt_delta = 0.0F;
    float novel_lex_alpha = 0.0F;
    float dirichlet_lam_bi = 0.0F;
    std::size_t lex_touched = 0u;
    if (need_support) {
        const bool has_outside = (stats.has_unseen != 0) && (stats.unseen_sum_exp > 0.0F);
        float lu = -std::numeric_limits<float>::infinity();
        float u_prob = 0.0F;
        if (has_outside) {
            const float lse_unseen = stats.unseen_max + std::log(stats.unseen_sum_exp);
            const float lb_outside = lse_unseen - lse_base;
            const float raw_lu = log_w_gen + lb_outside;
            if (std::isfinite(raw_lu)) {
                lu = std::min(0.0F, raw_lu);
                u_prob = std::exp(lu);
            }
        }
        const float top1_seen =
            (ws.seen_gen[static_cast<std::size_t>(stats.top1_idx)] == cur_seen) ? 1.0F : 0.0F;

        if (cfg_.use_support_tilt) {
            float tilt_dot = w_.support_tilt_b;
            for (std::size_t i = 0; i < kCplmNumGateFeatures; ++i) {
                tilt_dot += w_.support_tilt_w[i] * phi[i];
            }
            tilt_dot += w_.support_tilt_w[10] * top1_seen;
            tilt_dot += w_.support_tilt_w[11] * u_prob;
            const float cand_delta = 2.0F * std::tanh(tilt_dot * 0.5F);
            const float cand_arg = std::max(-1.0F + 1.0e-7F, u_prob * std::expm1(cand_delta));
            const float cand_log_z = std::log1p(cand_arg);
            if (std::isfinite(cand_delta) && std::isfinite(cand_log_z)) {
                support_tilt_delta = cand_delta;
                log_z = cand_log_z;
            }
        }

        if (cfg_.use_novel_lexical_mem) {
            const std::size_t q_abs_in_doc = doc_len - 1u;
            const std::int32_t q_tok = tok_ptr[doc_start + q_abs_in_doc];
            const std::int32_t q_prev_tok = (dp_q >= 1) ? tok_ptr[doc_start + q_abs_in_doc - 1u] : -1;

            auto lookup_csr = [&](const CplmCsrLexTable& tbl,
                                  bool valid_q,
                                  std::int32_t prev_tok,
                                  std::int32_t cur_tok,
                                  std::uint32_t& out_beg,
                                  std::uint32_t& out_end,
                                  float& out_unseen_sum) noexcept -> bool {
                out_beg = 0u;
                out_end = 0u;
                out_unseen_sum = 0.0F;
                std::size_t row = 0u;
                if (!valid_q || !tbl.find_row(prev_tok, cur_tok, row, /*allow_avx2=*/true)) return false;
                out_beg = tbl.indptr[row];
                out_end = tbl.indptr[row + 1u];
                double s = 0.0;
                if (tbl.compact_u16_vocab) {
                    const std::uint16_t* ids_p = tbl.ids_u16.data();
                    if (tbl.cnts_is_u16) {
                        const std::uint16_t* cnts_p = tbl.cnts_u16.data();
                        for (std::uint32_t idx = out_beg; idx < out_end; ++idx) {
                            const std::size_t cid = static_cast<std::size_t>(ids_p[idx]);
                            if (cid < v && ws.seen_gen[cid] != cur_seen) {
                                s += static_cast<double>(cnts_p[idx]);
                            }
                        }
                    } else {
                        const float* cnts_p = tbl.cnts_f32.data();
                        for (std::uint32_t idx = out_beg; idx < out_end; ++idx) {
                            const std::size_t cid = static_cast<std::size_t>(ids_p[idx]);
                            if (cid < v && ws.seen_gen[cid] != cur_seen) {
                                s += static_cast<double>(cnts_p[idx]);
                            }
                        }
                    }
                } else {
                    const std::uint32_t* ids_p = tbl.ids_u32.data();
                    if (tbl.cnts_is_u16) {
                        const std::uint16_t* cnts_p = tbl.cnts_u16.data();
                        for (std::uint32_t idx = out_beg; idx < out_end; ++idx) {
                            const std::size_t cid = static_cast<std::size_t>(ids_p[idx]);
                            if (cid < v && ws.seen_gen[cid] != cur_seen) {
                                s += static_cast<double>(cnts_p[idx]);
                            }
                        }
                    } else {
                        const float* cnts_p = tbl.cnts_f32.data();
                        for (std::uint32_t idx = out_beg; idx < out_end; ++idx) {
                            const std::size_t cid = static_cast<std::size_t>(ids_p[idx]);
                            if (cid < v && ws.seen_gen[cid] != cur_seen) {
                                s += static_cast<double>(cnts_p[idx]);
                            }
                        }
                    }
                }
                out_unseen_sum = static_cast<float>(s);
                return std::isfinite(out_unseen_sum);
            };

            std::uint32_t bi_beg = 0u, bi_end = 0u;
            float bi_unseen_sum = 0.0F;
            const bool bi_valid = (q_prev_tok >= 0) && (static_cast<std::size_t>(q_prev_tok) < v) &&
                                  (q_tok >= 0) && (static_cast<std::size_t>(q_tok) < v);
            const bool bi_ok = lookup_csr(w_.lex_bi_csr, bi_valid, q_prev_tok, q_tok,
                                          bi_beg, bi_end, bi_unseen_sum);

            std::uint32_t uni_beg = 0u, uni_end = 0u;
            float uni_unseen_sum = 0.0F;
            const bool uni_valid = (q_tok >= 0) && (static_cast<std::size_t>(q_tok) < v);
            const bool uni_ok = lookup_csr(w_.lex_uni_csr, uni_valid, -1, q_tok,
                                           uni_beg, uni_end, uni_unseen_sum);

            if (cfg_.use_dirichlet_backoff) {
                // Wave-11 A/B #13 H1 champion (`modeling_orrery.py:7174-7250`):
                // Smooth Bayesian Dirichlet interpolation of novel 2-gram (bi) + 1-gram (uni)
                // distributions with learnable precision tau >= 0.25 and count power gamma in (0.5, 1.0).
                const float raw_tau = w_.raw_dirichlet_tau;
                const float softplus_tau = (raw_tau > 20.0F) ? raw_tau : std::log1p(std::exp(raw_tau));
                const float tau = std::max(softplus_tau, 0.25F);
                const float gamma = 0.5F + 0.5F * Sigmoid(w_.raw_count_gamma);

                auto gather_unmasked = [&](const CplmCsrLexTable& tbl,
                                           bool ok,
                                           std::uint32_t beg,
                                           std::uint32_t end,
                                           std::size_t* out_ids,
                                           float* out_p,
                                           std::size_t& out_n,
                                           float& out_sum_c) noexcept {
                    out_n = 0u;
                    out_sum_c = 0.0F;
                    if (!ok || beg >= end) return;
                    constexpr std::size_t kMaxLexStack = 256u;
                    float sum_p_num = 0.0F;
                    for (std::uint32_t idx = beg; idx < end && out_n < kMaxLexStack; ++idx) {
                        const std::size_t cid = tbl.compact_u16_vocab
                                                    ? static_cast<std::size_t>(tbl.ids_u16[idx])
                                                    : static_cast<std::size_t>(tbl.ids_u32[idx]);
                        if (cid >= v || ws.seen_gen[cid] == cur_seen) continue;
                        const float c = tbl.cnts_is_u16 ? static_cast<float>(tbl.cnts_u16[idx])
                                                        : tbl.cnts_f32[idx];
                        if (!std::isfinite(c) || c <= 0.0F) continue;
                        out_ids[out_n] = cid;
                        out_sum_c += c;
                        const float pnum = std::pow(c, gamma);
                        out_p[out_n] = pnum;
                        sum_p_num += pnum;
                        ++out_n;
                    }
                    const float denom = std::max(sum_p_num, 1.0e-12F);
                    for (std::size_t i = 0u; i < out_n; ++i) {
                        out_p[i] /= denom;
                    }
                };

                std::size_t bi_ids[256];
                float bi_p[256];
                std::size_t bi_n = 0u;
                float s_bi = 0.0F;
                gather_unmasked(w_.lex_bi_csr, bi_ok, bi_beg, bi_end, bi_ids, bi_p, bi_n, s_bi);

                std::size_t uni_ids[256];
                float uni_p[256];
                std::size_t uni_n = 0u;
                float s_uni = 0.0F;
                gather_unmasked(w_.lex_uni_csr, uni_ok, uni_beg, uni_end, uni_ids, uni_p, uni_n, s_uni);

                const bool has_bi = (s_bi > 0.0F);
                const bool has_uni = (s_uni > 0.0F);
                const float lam_bi = (has_bi && has_uni)
                                         ? (s_bi / (s_bi + tau))
                                         : (has_bi ? 1.0F : 0.0F);
                dirichlet_lam_bi = lam_bi;
                const float count_tot = s_bi + s_uni;
                const bool has_cand = std::isfinite(count_tot) && (count_tot > 0.0F) &&
                                      has_outside && std::isfinite(lu);

                if (has_cand) {
                    const std::uint32_t lex_gen = ws.NextAccumGen();
                    auto scatter_w = [&](std::size_t uid, float w_sc) noexcept {
                        if (!std::isfinite(w_sc) || w_sc <= 0.0F) return;
                        if (ws.accum_gen[uid] != lex_gen) {
                            ws.accum_gen[uid] = lex_gen;
                            ws.accum_val[uid] = w_sc;
                            ws.touched_ids.push_back(static_cast<std::int32_t>(uid));
                        } else {
                            // Deduplicates overlapping bi+uni token IDs (`match_bu`).
                            ws.accum_val[uid] += w_sc;
                        }
                    };
                    for (std::size_t i = 0u; i < bi_n; ++i) {
                        scatter_w(bi_ids[i], lam_bi * bi_p[i]);
                    }
                    const float lam_uni = 1.0F - lam_bi;
                    for (std::size_t j = 0u; j < uni_n; ++j) {
                        scatter_w(uni_ids[j], lam_uni * uni_p[j]);
                    }
                    float max_w_norm = 0.0F;
                    for (std::int32_t cid : ws.touched_ids) {
                        const float wm = ws.accum_val[static_cast<std::size_t>(cid)];
                        if (wm > max_w_norm) max_w_norm = wm;
                    }
                    float lex_dot = w_.novel_lex_gate_b;
                    for (std::size_t i = 0u; i < kCplmNumGateFeatures; ++i) {
                        lex_dot += w_.novel_lex_gate_w[i] * phi[i];
                    }
                    lex_dot += w_.novel_lex_gate_w[10] * top1_seen;
                    lex_dot += w_.novel_lex_gate_w[11] * u_prob;
                    lex_dot += w_.novel_lex_gate_w[12] * (std::log1p(s_bi) / 8.0F);
                    lex_dot += w_.novel_lex_gate_w[13] * (std::log1p(s_uni) / 8.0F);
                    lex_dot += w_.novel_lex_gate_w[14] * lam_bi;
                    lex_dot += w_.novel_lex_gate_w[15] * max_w_norm;
                    const float raw_b = lex_dot + kCplmNovelLexPriorBias;
                    const float log_keep = LogSigmoid(-raw_b);
                    const float log_mem_w = lu + LogSigmoid(raw_b);
                    const float cand_alpha = Sigmoid(raw_b);
                    if (std::isfinite(raw_b) && std::isfinite(log_keep) &&
                        std::isfinite(log_mem_w) && std::isfinite(cand_alpha)) {
                        novel_lex_alpha = cand_alpha;
                        detail::Avx2CplmAddToUnseen(out_log_probs, v, ws.seen_gen.data(), cur_seen, log_keep);
                        lex_touched = ws.touched_ids.size();
                        for (std::int32_t cid : ws.touched_ids) {
                            const std::size_t uid = static_cast<std::size_t>(cid);
                            const float r_prob = ws.accum_val[uid];
                            if (std::isfinite(r_prob) && r_prob > 0.0F) {
                                out_log_probs[uid] = LogAddExp(out_log_probs[uid], log_mem_w + std::log(r_prob));
                            }
                        }
                    }
                }
            } else {
                const bool use2 = bi_ok && (bi_unseen_sum > 0.0F);
                const CplmCsrLexTable& sel_tbl = use2 ? w_.lex_bi_csr : w_.lex_uni_csr;
                const bool sel_ok = use2 ? bi_ok : uni_ok;
                const std::uint32_t sel_beg = use2 ? bi_beg : uni_beg;
                const std::uint32_t sel_end = use2 ? bi_end : uni_end;
                const float count_tot = use2 ? bi_unseen_sum : uni_unseen_sum;
                const bool has_cand = sel_ok && (sel_beg < sel_end) && std::isfinite(count_tot) &&
                                      (count_tot > 0.0F) && has_outside && std::isfinite(lu);

                if (has_cand) {
                    const float inv_tot = 1.0F / std::max(count_tot, 1.0F);
                    const std::uint32_t lex_gen = ws.NextAccumGen();
                    float max_w_norm = 0.0F;
                    auto scatter_lex = [&](std::size_t uid, float cval) noexcept {
                        if (uid < v && ws.seen_gen[uid] != cur_seen) {
                            const float wn = cval * inv_tot;
                            if (std::isfinite(wn) && wn > 0.0F) {
                                if (wn > max_w_norm) max_w_norm = wn;
                                if (ws.accum_gen[uid] != lex_gen) {
                                    ws.accum_gen[uid] = lex_gen;
                                    ws.accum_val[uid] = wn;
                                    ws.touched_ids.push_back(static_cast<std::int32_t>(uid));
                                } else {
                                    ws.accum_val[uid] += wn;
                                }
                            }
                        }
                    };
                    if (sel_tbl.compact_u16_vocab) {
                        const std::uint16_t* ids_p = sel_tbl.ids_u16.data();
                        if (sel_tbl.cnts_is_u16) {
                            const std::uint16_t* cnts_p = sel_tbl.cnts_u16.data();
                            for (std::uint32_t idx = sel_beg; idx < sel_end; ++idx) {
                                scatter_lex(static_cast<std::size_t>(ids_p[idx]), static_cast<float>(cnts_p[idx]));
                            }
                        } else {
                            const float* cnts_p = sel_tbl.cnts_f32.data();
                            for (std::uint32_t idx = sel_beg; idx < sel_end; ++idx) {
                                scatter_lex(static_cast<std::size_t>(ids_p[idx]), cnts_p[idx]);
                            }
                        }
                    } else {
                        const std::uint32_t* ids_p = sel_tbl.ids_u32.data();
                        if (sel_tbl.cnts_is_u16) {
                            const std::uint16_t* cnts_p = sel_tbl.cnts_u16.data();
                            for (std::uint32_t idx = sel_beg; idx < sel_end; ++idx) {
                                scatter_lex(static_cast<std::size_t>(ids_p[idx]), static_cast<float>(cnts_p[idx]));
                            }
                        } else {
                            const float* cnts_p = sel_tbl.cnts_f32.data();
                            for (std::uint32_t idx = sel_beg; idx < sel_end; ++idx) {
                                scatter_lex(static_cast<std::size_t>(ids_p[idx]), cnts_p[idx]);
                            }
                        }
                    }
                    float lex_dot = w_.novel_lex_gate_b;
                    for (std::size_t i = 0; i < kCplmNumGateFeatures; ++i) {
                        lex_dot += w_.novel_lex_gate_w[i] * phi[i];
                    }
                    lex_dot += w_.novel_lex_gate_w[10] * top1_seen;
                    lex_dot += w_.novel_lex_gate_w[11] * u_prob;
                    lex_dot += w_.novel_lex_gate_w[12] * (std::log1p(count_tot) / 8.0F);
                    lex_dot += w_.novel_lex_gate_w[13] * max_w_norm;
                    const float raw_b = lex_dot + kCplmNovelLexPriorBias;
                    const float log_keep = LogSigmoid(-raw_b);
                    const float log_mem_w = lu + LogSigmoid(raw_b);
                    const float cand_alpha = Sigmoid(raw_b);
                    if (std::isfinite(raw_b) && std::isfinite(log_keep) &&
                        std::isfinite(log_mem_w) && std::isfinite(cand_alpha)) {
                        novel_lex_alpha = cand_alpha;
                        detail::Avx2CplmAddToUnseen(out_log_probs, v, ws.seen_gen.data(), cur_seen, log_keep);
                        lex_touched = ws.touched_ids.size();
                        for (std::int32_t cid : ws.touched_ids) {
                            const std::size_t uid = static_cast<std::size_t>(cid);
                            const float r_prob = ws.accum_val[uid];
                            if (std::isfinite(r_prob) && r_prob > 0.0F) {
                                out_log_probs[uid] = LogAddExp(out_log_probs[uid], log_mem_w + std::log(r_prob));
                            }
                        }
                    }
                }
            }
        }

        if (cfg_.use_support_tilt) {
            detail::Avx2CplmApplySupportTilt(out_log_probs, v, ws.seen_gen.data(), cur_seen,
                                             support_tilt_delta, log_z);
        }
    }

    const float raw_gate = need_support
                               ? ((1.0F - std::exp(log_w_gen)) * std::exp(-log_z))
                               : (1.0F - std::exp(log_w_gen));
    out_result.copy_gate = std::clamp(raw_gate, 0.0F, 1.0F);
    out_result.log_w_lm0 = log_w_lm0;
    out_result.log_w_sym = log_w_sym;
    out_result.log_w_ind = log_w_ind;
    out_result.log_w_gen = log_w_gen;
    out_result.log_z = log_z;
    out_result.support_tilt_delta = support_tilt_delta;
    out_result.novel_lex_alpha = novel_lex_alpha;
    out_result.dirichlet_lam_bi = dirichlet_lam_bi;
    out_result.touched_vocab = sym_ind_touched + lex_touched;
    return true;
}

bool HasCplmPointerAvx2Support() noexcept {
    return HasCplmAvx2FmaSupport();
}

void QuantizeCplmKeyFp32ToQ8_0(const float* src, std::size_t num_blocks32,
                               CplmPointerBlockQ8_0* dst, bool allow_avx2) noexcept {
    if (src == nullptr || dst == nullptr || num_blocks32 == 0u) {
        return;
    }
    if (allow_avx2 && HasCplmAvx2FmaSupport()) {
        detail::Avx2CplmPackQ8_0(src, num_blocks32, dst);
        return;
    }
    ScalarPackCplmQ8_0(src, num_blocks32, dst);
}

float DotCplmKeyQ8_0(const CplmPointerBlockQ8_0* a, const CplmPointerBlockQ8_0* b,
                     std::size_t num_blocks32, bool allow_avx2) noexcept {
    if (a == nullptr || b == nullptr || num_blocks32 == 0u) {
        return 0.0F;
    }
    if (allow_avx2 && HasCplmAvx2FmaSupport()) {
        return detail::Avx2CplmDotQ8_0(a, b, num_blocks32);
    }
    return ScalarDotCplmQ8_0(a, b, num_blocks32);
}

void PointerDotsCplmQ8_0(const float* q_fp32, const CplmPointerBlockQ8_0* keys, std::size_t n_keys,
                         std::size_t num_blocks32, float scale, float* out_scores,
                         bool allow_avx2) {
    if (q_fp32 == nullptr || keys == nullptr || out_scores == nullptr || n_keys == 0u || num_blocks32 == 0u) {
        return;
    }
    alignas(32) CplmPointerBlockQ8_0 q_stack[4];
    std::vector<CplmPointerBlockQ8_0> q_heap;
    CplmPointerBlockQ8_0* q_blocks = q_stack;
    if (num_blocks32 > 4u) {
        q_heap.resize(num_blocks32);
        q_blocks = q_heap.data();
    }
    const bool use_avx2 = allow_avx2 && HasCplmAvx2FmaSupport();
    if (use_avx2) {
        detail::Avx2CplmPackQ8_0(q_fp32, num_blocks32, q_blocks);
        detail::Avx2CplmPointerDotsQ8_0(q_blocks, keys, n_keys, num_blocks32, scale, out_scores);
    } else {
        ScalarPackCplmQ8_0(q_fp32, num_blocks32, q_blocks);
        ScalarPointerDotsCplmQ8_0(q_blocks, keys, n_keys, num_blocks32, scale, out_scores);
    }
}

}  // namespace sonder::backends::llamacpp
