#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "cplm_sidecar.hpp"
#include "ocsr14_unpack.hpp"

namespace lc = sonder::backends::llamacpp;

namespace {

constexpr std::uint32_t kV = lc::kOcsr14VocabSize;
constexpr std::uint32_t kSep = lc::kOcsr14SepToken;
constexpr std::uint32_t kMinState = 65536u;

void AppendLe16(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
}

void AppendLe32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
}

void AppendLeU16Vec(std::vector<std::uint8_t>& out, const std::vector<std::uint16_t>& v) {
    for (std::uint16_t x : v) AppendLe16(out, x);
}

void AppendLeI16Vec(std::vector<std::uint8_t>& out, const std::vector<std::int16_t>& v) {
    for (std::int16_t x : v) AppendLe16(out, std::bit_cast<std::uint16_t>(x));
}

void AppendLeU32Vec(std::vector<std::uint8_t>& out, const std::vector<std::uint32_t>& v) {
    for (std::uint32_t x : v) AppendLe32(out, x);
}

enum class EncForm { Direct, Mapped, High };

// Pure C++20 reference encoder matching `csrv2_compact_codec.py:ans_frame` byte-for-byte.
std::vector<std::uint8_t> EncodeAnsFrame(const std::vector<std::uint16_t>& vals, EncForm form) {
    const std::size_t n = vals.size();
    std::array<std::uint16_t, 256> lut{};
    for (std::uint32_t i = 0; i < 256; ++i) lut[i] = static_cast<std::uint16_t>(i);

    std::vector<std::uint8_t> syms;
    syms.reserve((n + 63u) & ~63u);
    std::vector<std::uint8_t> extra;

    if (form == EncForm::High) {
        extra.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            extra[i] = static_cast<std::uint8_t>(vals[i] & 0xFFu);
            syms.push_back(static_cast<std::uint8_t>(vals[i] >> 8));
        }
    } else if (form == EncForm::Mapped) {
        std::vector<std::uint32_t> hist(65536u, 0u);
        for (std::uint16_t v : vals) ++hist[v];
        std::vector<std::uint16_t> order(65536u);
        for (std::uint32_t i = 0; i < 65536u; ++i) order[i] = static_cast<std::uint16_t>(i);
        std::stable_sort(order.begin(), order.end(), [&](std::uint16_t a, std::uint16_t b) {
            return hist[a] > hist[b];
        });
        std::vector<std::uint8_t> remap(65536u, 255u);
        for (std::uint32_t i = 0; i < 255u; ++i) {
            lut[i] = order[i];
            remap[order[i]] = static_cast<std::uint8_t>(i);
        }
        for (std::uint16_t v : vals) {
            const std::uint8_t s = remap[v];
            syms.push_back(s);
            if (s == 255u) AppendLe16(extra, v);
        }
    } else {
        for (std::uint16_t v : vals) {
            if (v < 255u) {
                syms.push_back(static_cast<std::uint8_t>(v));
            } else {
                syms.push_back(255u);
                AppendLe16(extra, v);
            }
        }
    }

    while ((syms.size() & 63u) != 0u) syms.push_back(0u);

    // Normalized frequencies summing to 4096.
    std::array<std::uint32_t, 256> raw_cnt{};
    for (std::uint8_t s : syms) ++raw_cnt[s];
    std::array<std::uint16_t, 256> freq{};
    std::uint32_t total = static_cast<std::uint32_t>(syms.size());
    std::uint32_t sum_f = 0u;
    if (total == 0u) {
        freq[0] = 4096u;
        sum_f = 4096u;
    } else {
        int largest_s = 0;
        for (std::uint32_t s = 0; s < 256u; ++s) {
            if (raw_cnt[s] > 0u) {
                const std::uint32_t f = std::max<std::uint32_t>(1u, static_cast<std::uint32_t>((static_cast<std::uint64_t>(raw_cnt[s]) * 4096ULL) / total));
                freq[s] = static_cast<std::uint16_t>(f);
                sum_f += f;
                if (raw_cnt[s] > raw_cnt[static_cast<std::size_t>(largest_s)]) largest_s = static_cast<int>(s);
            }
        }
        if (sum_f < 4096u) {
            freq[static_cast<std::size_t>(largest_s)] = static_cast<std::uint16_t>(freq[static_cast<std::size_t>(largest_s)] + (4096u - sum_f));
        } else {
            while (sum_f > 4096u) {
                for (std::uint32_t s = 0; s < 256u && sum_f > 4096u; ++s) {
                    if (freq[s] > 1u) {
                        --freq[s];
                        --sum_f;
                    }
                }
            }
        }
    }

    std::array<std::uint32_t, 256> cum{};
    std::uint32_t acc = 0u;
    for (std::uint32_t s = 0; s < 256u; ++s) {
        cum[s] = acc;
        acc += freq[s];
    }

    std::array<std::uint32_t, 64> states{};
    states.fill(kMinState);
    std::vector<std::uint16_t> words_rev;
    for (std::size_t i = syms.size(); i > 0u; --i) {
        const std::size_t idx = i - 1u;
        const std::size_t lane = idx & 63u;
        const std::uint8_t s = syms[idx];
        const std::uint32_t f = freq[s];
        const std::uint32_t c = cum[s];
        std::uint32_t x = states[lane];
        const std::uint64_t x_max = static_cast<std::uint64_t>(f) << 20;
        if (static_cast<std::uint64_t>(x) >= x_max) {
            words_rev.push_back(static_cast<std::uint16_t>(x & 0xFFFFu));
            x >>= 16;
        }
        states[lane] = ((x / f) << 12) + c + (x % f);
    }
    std::reverse(words_rev.begin(), words_rev.end());

    std::vector<std::uint8_t> out;
    AppendLe32(out, static_cast<std::uint32_t>(words_rev.size() * 2u));
    AppendLe32(out, static_cast<std::uint32_t>(extra.size()));
    for (std::uint16_t f : freq) AppendLe16(out, f);
    for (std::uint16_t l : lut) AppendLe16(out, l);
    for (std::uint32_t st : states) AppendLe32(out, st);
    for (std::uint16_t w : words_rev) AppendLe16(out, w);
    out.insert(out.end(), extra.begin(), extra.end());
    return out;
}

struct SyntheticCsr {
    lc::Ocsr14UnpackedGroup bi;
    lc::Ocsr14UnpackedGroup skip;
    lc::Ocsr14UnpackedGroup uni;
    std::vector<std::uint16_t> stem_indptr;
    std::vector<std::uint16_t> stem_members;
    std::vector<std::int16_t> stem_of_tok;
    std::vector<std::uint8_t> blob;
    std::array<std::uint8_t, 32> payload_sha{};
};

SyntheticCsr BuildSyntheticOcsr14() {
    SyntheticCsr sc;

    // Bigram table: prev=10 -> cur=20 (ids [30, 40]), prev=20 -> cur=30 (ids [40, 50, 300]), prev=20 -> cur=300 (id [10]).
    sc.bi.is_uni = false;
    sc.bi.prev_offsets.assign(kV + 1u, 0u);
    sc.bi.keys = {20u, 30u, 300u};
    sc.bi.rows = 3u;
    sc.bi.indptr = {0u, 2u, 5u, 6u};
    sc.bi.ids = {30u, 40u, 40u, 50u, 300u, 10u};
    sc.bi.codes = {1200u, 1500u, 900u, 1100u, 60000u, 2000u};
    sc.bi.nnz = 6u;
    for (std::uint32_t b = 0u; b <= kV; ++b) {
        if (b <= 10u) sc.bi.prev_offsets[b] = 0u;
        else if (b <= 20u) sc.bi.prev_offsets[b] = 1u;
        else sc.bi.prev_offsets[b] = 3u;
    }

    // Skip table: prev=5 -> cur=20 (ids [30, 777]), prev=6 -> cur=20 (id [40]).
    sc.skip.is_uni = false;
    sc.skip.prev_offsets.assign(kV + 1u, 0u);
    sc.skip.keys = {20u, 20u};
    sc.skip.rows = 2u;
    sc.skip.indptr = {0u, 2u, 3u};
    sc.skip.ids = {30u, 777u, 40u};
    sc.skip.codes = {800u, 65000u, 1400u};
    sc.skip.nnz = 3u;
    for (std::uint32_t b = 0u; b <= kV; ++b) {
        if (b <= 5u) sc.skip.prev_offsets[b] = 0u;
        else if (b == 6u) sc.skip.prev_offsets[b] = 1u;
        else sc.skip.prev_offsets[b] = 2u;
    }

    // Uni table: keys=[15 (SEP allowed in uni!), 20, 30].
    sc.uni.is_uni = true;
    sc.uni.keys = {kSep, 20u, 30u};
    sc.uni.rows = 3u;
    sc.uni.indptr = {0u, 1u, 3u, 4u};
    sc.uni.ids = {10u, 30u, 999u, 40u};
    sc.uni.codes = {500u, 1000u, 600u, 1800u};
    sc.uni.nnz = 4u;

    // Stem CSR: 2 classes: stem 0 -> {20, 21}, stem 1 -> {30, 31}.
    sc.stem_indptr = {0u, 2u, 4u};
    sc.stem_members = {20u, 21u, 30u, 31u};
    sc.stem_of_tok.assign(kV, -1);
    sc.stem_of_tok[20] = 0;
    sc.stem_of_tok[21] = 0;
    sc.stem_of_tok[30] = 1;
    sc.stem_of_tok[31] = 1;

    // Canonical raw payload for SHA-256.
    std::vector<std::uint8_t> raw;
    AppendLeU32Vec(raw, sc.bi.indptr);
    AppendLeU32Vec(raw, sc.bi.prev_offsets);
    AppendLeU32Vec(raw, sc.skip.indptr);
    AppendLeU32Vec(raw, sc.skip.prev_offsets);
    AppendLeU32Vec(raw, sc.uni.indptr);
    AppendLeU16Vec(raw, sc.bi.keys);
    AppendLeU16Vec(raw, sc.bi.ids);
    AppendLeU16Vec(raw, sc.bi.codes);
    AppendLeU16Vec(raw, sc.skip.keys);
    AppendLeU16Vec(raw, sc.skip.ids);
    AppendLeU16Vec(raw, sc.skip.codes);
    AppendLeU16Vec(raw, sc.uni.ids);
    AppendLeU16Vec(raw, sc.uni.keys);
    AppendLeU16Vec(raw, sc.uni.codes);
    AppendLeU16Vec(raw, sc.stem_indptr);
    AppendLeU16Vec(raw, sc.stem_members);
    AppendLeI16Vec(raw, sc.stem_of_tok);
    sc.payload_sha = lc::Ocsr14Sha256(raw.data(), raw.size());

    // Header (108 bytes).
    sc.blob.insert(sc.blob.end(), {'O', 'C', 'S', 'R', '1', '4', 0x00u, 0x01u});
    AppendLe32(sc.blob, lc::kOcsr14ModeAns);
    AppendLe32(sc.blob, sc.bi.rows);
    AppendLe32(sc.blob, sc.bi.nnz);
    AppendLe32(sc.blob, sc.skip.rows);
    AppendLe32(sc.blob, sc.skip.nnz);
    AppendLe32(sc.blob, sc.uni.rows);
    AppendLe32(sc.blob, sc.uni.nnz);
    AppendLe32(sc.blob, static_cast<std::uint32_t>(sc.stem_indptr.size() - 1u));
    AppendLe32(sc.blob, static_cast<std::uint32_t>(sc.stem_members.size()));
    std::array<std::uint8_t, 32> tok_sha{};
    tok_sha[0] = 0x4Fu;
    sc.blob.insert(sc.blob.end(), tok_sha.begin(), tok_sha.end());
    sc.blob.insert(sc.blob.end(), sc.payload_sha.begin(), sc.payload_sha.end());

    auto encode_group = [&](const lc::Ocsr14UnpackedGroup& g) {
        if (!g.is_uni) {
            std::vector<std::uint16_t> counts(kV, 0u);
            for (std::uint32_t b = 0u; b < kV; ++b) {
                counts[b] = static_cast<std::uint16_t>(g.prev_offsets[b + 1u] - g.prev_offsets[b]);
            }
            const auto f = EncodeAnsFrame(counts, EncForm::Direct);
            sc.blob.insert(sc.blob.end(), f.begin(), f.end());
        }
        std::vector<std::uint16_t> kd(g.rows, 0u);
        if (g.is_uni) {
            for (std::uint32_t r = 0u; r < g.rows; ++r) {
                kd[r] = (r == 0u) ? g.keys[r] : static_cast<std::uint16_t>(g.keys[r] - g.keys[r - 1u]);
            }
        } else {
            for (std::uint32_t b = 0u; b < kV; ++b) {
                const std::uint32_t lo = g.prev_offsets[b];
                const std::uint32_t hi = g.prev_offsets[b + 1u];
                for (std::uint32_t j = lo; j < hi; ++j) {
                    kd[j] = (j == lo) ? g.keys[j] : static_cast<std::uint16_t>(g.keys[j] - g.keys[j - 1u]);
                }
            }
        }
        {
            const auto f = EncodeAnsFrame(kd, g.is_uni ? EncForm::Direct : EncForm::High);
            sc.blob.insert(sc.blob.end(), f.begin(), f.end());
        }
        std::vector<std::uint16_t> lens(g.rows, 0u);
        for (std::uint32_t r = 0u; r < g.rows; ++r) {
            lens[r] = static_cast<std::uint16_t>(g.indptr[r + 1u] - g.indptr[r]);
        }
        {
            const auto f = EncodeAnsFrame(lens, EncForm::Direct);
            sc.blob.insert(sc.blob.end(), f.begin(), f.end());
        }
        // Encode ranks using bigram table as dictionary.
        std::vector<std::uint16_t> ranks(g.nnz, 0u);
        for (std::uint32_t r = 0u; r < g.rows; ++r) {
            const std::uint32_t cur = g.keys[r];
            const std::uint32_t blo = sc.bi.prev_offsets[cur];
            const std::uint32_t bhi = sc.bi.prev_offsets[cur + 1u];
            for (std::uint32_t i = g.indptr[r]; i < g.indptr[r + 1u]; ++i) {
                const std::uint16_t id = g.ids[i];
                bool found = false;
                for (std::uint32_t j = blo; j < bhi; ++j) {
                    if (sc.bi.keys[j] == id) {
                        ranks[i] = static_cast<std::uint16_t>(j - blo);
                        found = true;
                        break;
                    }
                }
                if (!found) ranks[i] = static_cast<std::uint16_t>(kV + id);
            }
        }
        {
            const auto f = EncodeAnsFrame(ranks, g.is_uni ? EncForm::Mapped : EncForm::Direct);
            sc.blob.insert(sc.blob.end(), f.begin(), f.end());
        }
        if (g.is_uni) {
            std::vector<std::uint16_t> diff(g.nnz, 0u);
            std::uint16_t prev = 0u;
            for (std::uint32_t i = 0u; i < g.nnz; ++i) {
                diff[i] = static_cast<std::uint16_t>(prev - g.codes[i]);
                prev = g.codes[i];
            }
            const auto f = EncodeAnsFrame(diff, EncForm::High);
            sc.blob.insert(sc.blob.end(), f.begin(), f.end());
        } else {
            std::vector<std::uint16_t> last(g.rows, 0u);
            std::vector<std::uint16_t> diff;
            for (std::uint32_t r = 0u; r < g.rows; ++r) {
                const std::uint32_t lo = g.indptr[r];
                const std::uint32_t hi = g.indptr[r + 1u];
                const std::uint16_t lw = g.codes[hi - 1u];
                last[r] = lw;
                for (std::uint32_t i = lo; i + 1u < hi; ++i) {
                    diff.push_back(static_cast<std::uint16_t>(g.codes[i] - lw));
                }
            }
            const auto f1 = EncodeAnsFrame(last, EncForm::Mapped);
            const auto f2 = EncodeAnsFrame(diff, EncForm::Mapped);
            sc.blob.insert(sc.blob.end(), f1.begin(), f1.end());
            sc.blob.insert(sc.blob.end(), f2.begin(), f2.end());
        }
    };

    encode_group(sc.bi);
    encode_group(sc.skip);
    encode_group(sc.uni);
    AppendLeU16Vec(sc.blob, sc.stem_indptr);
    AppendLeU16Vec(sc.blob, sc.stem_members);
    AppendLeI16Vec(sc.blob, sc.stem_of_tok);
    return sc;
}

}  // namespace

TEST_CASE("ocsr14_unpack: round-trip 0-bit diff AVX2==scalar and fail-closed rejections") {
    const SyntheticCsr sc = BuildSyntheticOcsr14();
    const auto blob_sha = lc::Ocsr14Sha256(sc.blob.data(), sc.blob.size());

    lc::Ocsr14Unpacked u_avx;
    lc::Ocsr14Unpacked u_sca;
    std::string err;
    const bool ok_avx = lc::UnpackOcsr14Ans(sc.blob.data(), sc.blob.size(), u_avx, err, true, &blob_sha);
    INFO("err=" << err);
    REQUIRE(ok_avx);
    const bool ok_sca = lc::UnpackOcsr14Ans(sc.blob.data(), sc.blob.size(), u_sca, err, false, &blob_sha);
    INFO("err_sca=" << err);
    REQUIRE(ok_sca);

    CHECK(u_avx.bi.indptr == sc.bi.indptr);
    CHECK(u_avx.bi.prev_offsets == sc.bi.prev_offsets);
    CHECK(u_avx.bi.keys == sc.bi.keys);
    CHECK(u_avx.bi.ids == sc.bi.ids);
    CHECK(u_avx.bi.codes == sc.bi.codes);
    CHECK(u_avx.skip.ids == sc.skip.ids);
    CHECK(u_avx.skip.codes == sc.skip.codes);
    CHECK(u_avx.uni.keys == sc.uni.keys);
    CHECK(u_avx.uni.ids == sc.uni.ids);
    CHECK(u_avx.uni.codes == sc.uni.codes);
    CHECK(u_avx.stem_indptr == sc.stem_indptr);
    CHECK(u_avx.stem_members == sc.stem_members);
    CHECK(u_avx.stem_of_tok == sc.stem_of_tok);

    CHECK(u_avx.bi.ids == u_sca.bi.ids);
    CHECK(u_avx.skip.ids == u_sca.skip.ids);
    CHECK(u_avx.uni.codes == u_sca.uni.codes);

    // Fail-closed rejection suite.
    auto expect_reject = [&](std::vector<std::uint8_t> mut, const std::array<std::uint8_t, 32>* pin = nullptr) {
        lc::Ocsr14Unpacked bad;
        std::string bad_err;
        CHECK_FALSE(lc::UnpackOcsr14Ans(mut.data(), mut.size(), bad, bad_err, true, pin));
        CHECK_FALSE(bad_err.empty());
        CHECK(bad.bi.rows == 0u);
    };

    // 1. Bad receipt digest.
    auto wrong_pin = blob_sha;
    wrong_pin[0] ^= 0xFFu;
    expect_reject(sc.blob, &wrong_pin);

    // 2. Bad magic.
    {
        auto b = sc.blob;
        b[0] = 'X';
        expect_reject(b);
    }
    // 3. Wrong mode / non-zero flags.
    {
        auto b = sc.blob;
        b[8] = 4u;
        expect_reject(b);
        b[8] = 5u;
        b[9] = 1u;
        expect_reject(b);
    }
    // 4. Truncated header / trailing byte.
    expect_reject(std::vector<std::uint8_t>(sc.blob.begin(), sc.blob.begin() + 64));
    {
        auto b = sc.blob;
        b.push_back(0xAAu);
        expect_reject(b);
    }
    // 5. Expansion bomb (> 16 MiB decoded payload).
    {
        auto b = sc.blob;
        b[12] = 0xFFu; b[13] = 0xFFu; b[14] = 0x05u; b[15] = 0x00u;  // huge bi_rows
        expect_reject(b);
    }
    // 6. Corrupted first frame freq_sum != 4096.
    {
        auto b = sc.blob;
        b[lc::kOcsr14HeaderBytes + 8u] ^= 1u;
        expect_reject(b);
    }
    // 7. Corrupted payload SHA-256.
    {
        auto b = sc.blob;
        b[76] ^= 0x01u;
        expect_reject(b);
    }
    // 8. Corrupted initial rANS state < 65536.
    {
        auto b = sc.blob;
        std::memset(b.data() + lc::kOcsr14HeaderBytes + 1032u, 0, 4u);
        expect_reject(b);
    }

    // 9. Exact-sized High-frame buffer with n % 64 == 1 (guards against 63-byte OOB read, R2 blocker #4).
    {
        std::vector<std::uint16_t> one_val = {0x1234u};
        const auto frame = EncodeAnsFrame(one_val, EncForm::High);
        const std::uint32_t m = static_cast<std::uint32_t>(frame[0]) |
                                (static_cast<std::uint32_t>(frame[1]) << 8) |
                                (static_cast<std::uint32_t>(frame[2]) << 16) |
                                (static_cast<std::uint32_t>(frame[3]) << 24);
        const std::uint32_t e = static_cast<std::uint32_t>(frame[4]) |
                                (static_cast<std::uint32_t>(frame[5]) << 8) |
                                (static_cast<std::uint32_t>(frame[6]) << 16) |
                                (static_cast<std::uint32_t>(frame[7]) << 24);
        REQUIRE(e == 1u);
        const std::uint8_t* lit_exact = frame.data() + 1288u + m;
        // Build a synthetic blob with bi_rows=1, bi_nnz=1, skip_rows=1, skip_nnz=1, uni_rows=1, uni_nnz=1.
        std::vector<std::uint8_t> mini;
        lc::Ocsr14UnpackedGroup gbi, gsk, gun;
        gbi.is_uni = false; gbi.prev_offsets.assign(kV + 1u, 0u);
        for (std::uint32_t b = 11u; b <= kV; ++b) gbi.prev_offsets[b] = 1u;
        gbi.keys = {20u}; gbi.rows = 1u; gbi.indptr = {0u, 1u}; gbi.ids = {30u}; gbi.codes = {1200u}; gbi.nnz = 1u;
        gsk = gbi;
        gun.is_uni = true; gun.keys = {20u}; gun.rows = 1u; gun.indptr = {0u, 1u}; gun.ids = {30u}; gun.codes = {500u}; gun.nnz = 1u;
        std::vector<std::uint16_t> sip = {0u, 1u}, smem = {20u};
        std::vector<std::int16_t> sof(kV, -1); sof[20] = 0;
        std::vector<std::uint8_t> raw;
        AppendLeU32Vec(raw, gbi.indptr); AppendLeU32Vec(raw, gbi.prev_offsets);
        AppendLeU32Vec(raw, gsk.indptr); AppendLeU32Vec(raw, gsk.prev_offsets);
        AppendLeU32Vec(raw, gun.indptr);
        AppendLeU16Vec(raw, gbi.keys); AppendLeU16Vec(raw, gbi.ids); AppendLeU16Vec(raw, gbi.codes);
        AppendLeU16Vec(raw, gsk.keys); AppendLeU16Vec(raw, gsk.ids); AppendLeU16Vec(raw, gsk.codes);
        AppendLeU16Vec(raw, gun.ids); AppendLeU16Vec(raw, gun.keys); AppendLeU16Vec(raw, gun.codes);
        AppendLeU16Vec(raw, sip); AppendLeU16Vec(raw, smem); AppendLeI16Vec(raw, sof);
        const auto psha = lc::Ocsr14Sha256(raw.data(), raw.size());
        mini.insert(mini.end(), {'O', 'C', 'S', 'R', '1', '4', 0x00u, 0x01u});
        AppendLe32(mini, lc::kOcsr14ModeAns);
        AppendLe32(mini, 1u); AppendLe32(mini, 1u);
        AppendLe32(mini, 1u); AppendLe32(mini, 1u);
        AppendLe32(mini, 1u); AppendLe32(mini, 1u);
        AppendLe32(mini, 1u); AppendLe32(mini, 1u);
        mini.insert(mini.end(), 32u, 0x4Fu);
        mini.insert(mini.end(), psha.begin(), psha.end());
        auto enc_one = [&](const lc::Ocsr14UnpackedGroup& g) {
            if (!g.is_uni) {
                std::vector<std::uint16_t> cnt(kV, 0u);
                cnt[10] = 1u;
                auto f = EncodeAnsFrame(cnt, EncForm::Direct);
                mini.insert(mini.end(), f.begin(), f.end());
            }
            auto fkd = EncodeAnsFrame({20u}, g.is_uni ? EncForm::Direct : EncForm::High);
            mini.insert(mini.end(), fkd.begin(), fkd.end());
            auto fl = EncodeAnsFrame({1u}, EncForm::Direct);
            mini.insert(mini.end(), fl.begin(), fl.end());
            auto fr = EncodeAnsFrame({static_cast<std::uint16_t>(kV + 30u)}, g.is_uni ? EncForm::Mapped : EncForm::Direct);
            mini.insert(mini.end(), fr.begin(), fr.end());
            if (g.is_uni) {
                auto fd = EncodeAnsFrame({static_cast<std::uint16_t>(0u - 500u)}, EncForm::High);
                mini.insert(mini.end(), fd.begin(), fd.end());
            } else {
                auto fw = EncodeAnsFrame({1200u}, EncForm::Mapped);
                mini.insert(mini.end(), fw.begin(), fw.end());
                auto fd = EncodeAnsFrame({}, EncForm::Mapped);
                mini.insert(mini.end(), fd.begin(), fd.end());
            }
        };
        enc_one(gbi); enc_one(gsk); enc_one(gun);
        AppendLeU16Vec(mini, sip); AppendLeU16Vec(mini, smem); AppendLeI16Vec(mini, sof);
        lc::Ocsr14Unpacked ua, us;
        std::string e2;
        const bool ok_a = lc::UnpackOcsr14Ans(mini.data(), mini.size(), ua, e2, true);
        INFO("mini_err_avx2=" << e2);
        CHECK(ok_a);
        std::string e2s;
        const bool ok_s = lc::UnpackOcsr14Ans(mini.data(), mini.size(), us, e2s, false);
        INFO("mini_err_sca=" << e2s);
        CHECK(ok_s);
        CHECK(ua.bi.keys == std::vector<std::uint16_t>{20u});
        CHECK(ua.uni.codes == std::vector<std::uint16_t>{500u});
        CHECK(us.uni.codes == std::vector<std::uint16_t>{500u});
        (void)lit_exact;
    }
}

namespace {

bool IsOcsr14GroupEmpty(const lc::Ocsr14UnpackedGroup& g) {
    return g.rows == 0u && g.nnz == 0u && !g.is_uni && g.indptr.empty() &&
           g.prev_offsets.empty() && g.keys.empty() && g.ids.empty() && g.codes.empty();
}

bool IsOcsr14Cleared(const lc::Ocsr14Unpacked& o) {
    const std::array<std::uint8_t, 32> zero{};
    return o.header.mode == 0u && o.header.flags == 0u &&
           o.header.bi_rows == 0u && o.header.bi_nnz == 0u &&
           o.header.skip_rows == 0u && o.header.skip_nnz == 0u &&
           o.header.uni_rows == 0u && o.header.uni_nnz == 0u &&
           o.header.stems == 0u && o.header.members == 0u &&
           o.header.tokenizer_sha256 == zero && o.header.payload_sha256 == zero &&
           IsOcsr14GroupEmpty(o.bi) && IsOcsr14GroupEmpty(o.skip) && IsOcsr14GroupEmpty(o.uni) &&
           o.stem_indptr.empty() && o.stem_members.empty() && o.stem_of_tok.empty();
}

void PoisonOcsr14(lc::Ocsr14Unpacked& o) {
    o.header.mode = 99u;
    o.header.flags = 99u;
    o.header.bi_rows = 99u;
    o.header.payload_sha256.fill(0xA5u);
    o.header.tokenizer_sha256.fill(0x5Au);
    for (lc::Ocsr14UnpackedGroup* g : {&o.bi, &o.skip, &o.uni}) {
        g->rows = 99u;
        g->nnz = 99u;
        g->is_uni = true;
        g->indptr.assign(1u, 99u);
        g->prev_offsets.assign(1u, 99u);
        g->keys.assign(1u, 99u);
        g->ids.assign(1u, 99u);
        g->codes.assign(1u, 99u);
    }
    o.stem_indptr.assign(1u, 99u);
    o.stem_members.assign(1u, 99u);
    o.stem_of_tok.assign(1u, 99);
}

bool EqualOcsr14Unpacked(const lc::Ocsr14Unpacked& a, const lc::Ocsr14Unpacked& b) {
    auto eq_g = [](const lc::Ocsr14UnpackedGroup& x, const lc::Ocsr14UnpackedGroup& y) {
        return x.rows == y.rows && x.nnz == y.nnz && x.is_uni == y.is_uni &&
               x.indptr == y.indptr && x.prev_offsets == y.prev_offsets &&
               x.keys == y.keys && x.ids == y.ids && x.codes == y.codes;
    };
    return a.header.mode == b.header.mode && a.header.flags == b.header.flags &&
           a.header.bi_rows == b.header.bi_rows && a.header.bi_nnz == b.header.bi_nnz &&
           a.header.skip_rows == b.header.skip_rows && a.header.skip_nnz == b.header.skip_nnz &&
           a.header.uni_rows == b.header.uni_rows && a.header.uni_nnz == b.header.uni_nnz &&
           a.header.stems == b.header.stems && a.header.members == b.header.members &&
           a.header.tokenizer_sha256 == b.header.tokenizer_sha256 &&
           a.header.payload_sha256 == b.header.payload_sha256 &&
           eq_g(a.bi, b.bi) && eq_g(a.skip, b.skip) && eq_g(a.uni, b.uni) &&
           a.stem_indptr == b.stem_indptr && a.stem_members == b.stem_members &&
           a.stem_of_tok == b.stem_of_tok;
}

std::vector<std::uint8_t> BuildMiniOcsr14Tail1() {
    std::vector<std::uint8_t> mini;
    lc::Ocsr14UnpackedGroup gbi, gsk, gun;
    gbi.is_uni = false;
    gbi.prev_offsets.assign(kV + 1u, 0u);
    for (std::uint32_t b = 11u; b <= kV; ++b) gbi.prev_offsets[b] = 1u;
    gbi.keys = {20u}; gbi.rows = 1u; gbi.indptr = {0u, 1u}; gbi.ids = {30u}; gbi.codes = {1200u}; gbi.nnz = 1u;
    gsk = gbi;
    gun.is_uni = true; gun.keys = {20u}; gun.rows = 1u; gun.indptr = {0u, 1u}; gun.ids = {30u}; gun.codes = {500u}; gun.nnz = 1u;
    std::vector<std::uint16_t> sip = {0u, 1u}, smem = {20u};
    std::vector<std::int16_t> sof(kV, -1); sof[20] = 0;
    std::vector<std::uint8_t> raw;
    AppendLeU32Vec(raw, gbi.indptr); AppendLeU32Vec(raw, gbi.prev_offsets);
    AppendLeU32Vec(raw, gsk.indptr); AppendLeU32Vec(raw, gsk.prev_offsets);
    AppendLeU32Vec(raw, gun.indptr);
    AppendLeU16Vec(raw, gbi.keys); AppendLeU16Vec(raw, gbi.ids); AppendLeU16Vec(raw, gbi.codes);
    AppendLeU16Vec(raw, gsk.keys); AppendLeU16Vec(raw, gsk.ids); AppendLeU16Vec(raw, gsk.codes);
    AppendLeU16Vec(raw, gun.ids); AppendLeU16Vec(raw, gun.keys); AppendLeU16Vec(raw, gun.codes);
    AppendLeU16Vec(raw, sip); AppendLeU16Vec(raw, smem); AppendLeI16Vec(raw, sof);
    const auto psha = lc::Ocsr14Sha256(raw.data(), raw.size());
    mini.insert(mini.end(), {'O', 'C', 'S', 'R', '1', '4', 0x00u, 0x01u});
    AppendLe32(mini, lc::kOcsr14ModeAns);
    AppendLe32(mini, 1u); AppendLe32(mini, 1u);
    AppendLe32(mini, 1u); AppendLe32(mini, 1u);
    AppendLe32(mini, 1u); AppendLe32(mini, 1u);
    AppendLe32(mini, 1u); AppendLe32(mini, 1u);
    mini.insert(mini.end(), 32u, 0x4Fu);
    mini.insert(mini.end(), psha.begin(), psha.end());
    auto enc_one = [&](const lc::Ocsr14UnpackedGroup& g) {
        if (!g.is_uni) {
            std::vector<std::uint16_t> cnt(kV, 0u);
            cnt[10] = 1u;
            auto f = EncodeAnsFrame(cnt, EncForm::Direct);
            mini.insert(mini.end(), f.begin(), f.end());
        }
        auto fkd = EncodeAnsFrame({20u}, g.is_uni ? EncForm::Direct : EncForm::High);
        mini.insert(mini.end(), fkd.begin(), fkd.end());
        auto fl = EncodeAnsFrame({1u}, EncForm::Direct);
        mini.insert(mini.end(), fl.begin(), fl.end());
        auto fr = EncodeAnsFrame({static_cast<std::uint16_t>(kV + 30u)}, g.is_uni ? EncForm::Mapped : EncForm::Direct);
        mini.insert(mini.end(), fr.begin(), fr.end());
        if (g.is_uni) {
            auto fd = EncodeAnsFrame({static_cast<std::uint16_t>(0u - 500u)}, EncForm::High);
            mini.insert(mini.end(), fd.begin(), fd.end());
        } else {
            auto fw = EncodeAnsFrame({1200u}, EncForm::Mapped);
            mini.insert(mini.end(), fw.begin(), fw.end());
            auto fd = EncodeAnsFrame({}, EncForm::Mapped);
            mini.insert(mini.end(), fd.begin(), fd.end());
        }
    };
    enc_one(gbi); enc_one(gsk); enc_one(gun);
    AppendLeU16Vec(mini, sip); AppendLeU16Vec(mini, smem); AppendLeI16Vec(mini, sof);
    return mini;
}

}  // namespace

TEST_CASE("ocsr14_unpack: Wave-15C scalar, 1T AVX2, and 4T exactness, tamper rejection, poisoned clear, and recovery") {
    const SyntheticCsr sc = BuildSyntheticOcsr14();
    const auto sc_sha = lc::Ocsr14Sha256(sc.blob.data(), sc.blob.size());
    const std::vector<std::uint8_t> mini = BuildMiniOcsr14Tail1();
    const auto mini_sha = lc::Ocsr14Sha256(mini.data(), mini.size());

    lc::Ocsr14Unpacked ref_scalar, out_1t_avx, out_4t_oneshot, out_4t_team;
    lc::Ocsr14Unpacked ref_mini_scalar, out_mini_team;
    std::string err;

    REQUIRE(lc::UnpackOcsr14Ans(sc.blob.data(), sc.blob.size(), ref_scalar, err, false, &sc_sha));
    REQUIRE(lc::UnpackOcsr14Ans1T(sc.blob.data(), sc.blob.size(), out_1t_avx, err, true, &sc_sha));
    REQUIRE(lc::UnpackOcsr14Ans(sc.blob.data(), sc.blob.size(), out_4t_oneshot, err, true, &sc_sha));

    lc::Ocsr14Decoder4T team;
    REQUIRE(team.unpack(sc.blob.data(), sc.blob.size(), out_4t_team, err, &sc_sha));

    CHECK(EqualOcsr14Unpacked(ref_scalar, out_1t_avx));
    CHECK(EqualOcsr14Unpacked(ref_scalar, out_4t_oneshot));
    CHECK(EqualOcsr14Unpacked(ref_scalar, out_4t_team));

    REQUIRE(lc::UnpackOcsr14Ans1T(mini.data(), mini.size(), ref_mini_scalar, err, false, &mini_sha));
    REQUIRE(team.unpack(mini.data(), mini.size(), out_mini_team, err, &mini_sha));
    CHECK(EqualOcsr14Unpacked(ref_mini_scalar, out_mini_team));

    // Embedded payload SHA-256 and external receipt SHA-256 tamper rejection across ALL 32 bytes
    // and ALL 4 paths (scalar 1T, AVX2 1T, 4T one-shot, reusable Ocsr14Decoder4T), verifying
    // fail-closed false return, non-empty error, and complete clearing of poisoned outputs.
    auto check_reject_all_paths = [&](const std::uint8_t* p, std::size_t n,
                                      const std::array<std::uint8_t, 32>* receipt) {
        for (int path = 0; path < 4; ++path) {
            lc::Ocsr14Unpacked dst;
            PoisonOcsr14(dst);
            std::string e;
            bool ok = true;
            if (path == 0) ok = lc::UnpackOcsr14Ans(p, n, dst, e, false, receipt);
            else if (path == 1) ok = lc::UnpackOcsr14Ans1T(p, n, dst, e, true, receipt);
            else if (path == 2) ok = lc::UnpackOcsr14Ans(p, n, dst, e, true, receipt);
            else ok = team.unpack(p, n, dst, e, receipt);
            CHECK_FALSE(ok);
            CHECK_FALSE(e.empty());
            CHECK(IsOcsr14Cleared(dst));
        }
    };

    for (std::size_t b = 0u; b < 32u; ++b) {
        auto tampered = sc.blob;
        tampered[76u + b] ^= 0x01u;
        check_reject_all_paths(tampered.data(), tampered.size(), nullptr);

        auto bad_receipt = sc_sha;
        bad_receipt[b] ^= 0x01u;
        check_reject_all_paths(sc.blob.data(), sc.blob.size(), &bad_receipt);
    }

    // Valid mixed-size reload recovery on the exact same reusable Ocsr14Decoder4T interleaved with errors.
    for (int step = 0; step < 6; ++step) {
        const bool use_mini = (step % 2) == 1;
        const auto& blob = use_mini ? mini : sc.blob;
        const auto& sha = use_mini ? mini_sha : sc_sha;
        const auto& expected = use_mini ? ref_mini_scalar : ref_scalar;

        auto bad_blob = blob;
        bad_blob[76u] ^= 0x80u;
        lc::Ocsr14Unpacked dst;
        PoisonOcsr14(dst);
        std::string e;
        CHECK_FALSE(team.unpack(bad_blob.data(), bad_blob.size(), dst, e, nullptr));
        CHECK_FALSE(e.empty());
        CHECK(IsOcsr14Cleared(dst));

        REQUIRE(team.unpack(blob.data(), blob.size(), dst, e, &sha));
        CHECK(EqualOcsr14Unpacked(dst, expected));
    }
}

namespace {

SyntheticCsr BuildLargeOcsr14MultiTile() {
    SyntheticCsr sc;

    // 16,450 bigram rows (> 16,384 PrefixStream boundary, 16450 % 64 == 2 partial tail)
    // and 33,000 nnz (> 32,768 multi-tile BiHead boundary), mixing dictionary hits and misses.
    constexpr std::uint32_t kBiRows = 16450u;
    constexpr std::uint32_t kBiBuckets = 1024u;
    constexpr std::uint32_t kBiNnz = 33000u;

    sc.bi.is_uni = false;
    sc.bi.rows = kBiRows;
    sc.bi.nnz = kBiNnz;
    sc.bi.prev_offsets.assign(kV + 1u, 0u);
    sc.bi.keys.reserve(kBiRows);
    sc.bi.indptr.reserve(kBiRows + 1u);
    sc.bi.ids.reserve(kBiNnz);
    sc.bi.codes.reserve(kBiNnz);

    std::uint32_t offset = 0u;
    for (std::uint32_t b = 0u; b < kBiBuckets; ++b) {
        sc.bi.prev_offsets[b] = offset;
        const std::uint32_t cnt = (kBiRows / kBiBuckets) + ((b < (kBiRows % kBiBuckets)) ? 1u : 0u);
        for (std::uint32_t j = 0u; j < cnt; ++j) {
            std::uint16_t cur = static_cast<std::uint16_t>(20u + j * 3u);
            if (cur == kSep) ++cur;
            sc.bi.keys.push_back(cur);
        }
        offset += cnt;
    }
    for (std::uint32_t b = kBiBuckets; b <= kV; ++b) sc.bi.prev_offsets[b] = offset;
    REQUIRE(offset == kBiRows);

    sc.bi.indptr.push_back(0u);
    for (std::uint32_t r = 0u; r < kBiRows; ++r) {
        const std::uint32_t len = (r < 100u) ? 3u : 2u;
        const std::uint32_t cur = sc.bi.keys[r];
        const std::uint32_t blo = sc.bi.prev_offsets[cur];
        const std::uint32_t bhi = sc.bi.prev_offsets[cur + 1u];
        for (std::uint32_t k = 0u; k < len; ++k) {
            std::uint16_t id = 0u;
            if (k == 0u && blo < bhi) {
                // Force dictionary hit (`rank < kV`).
                id = sc.bi.keys[blo + (r % (bhi - blo))];
            } else {
                // Mix direct misses (`rank >= kV`) and valid non-SEP token IDs.
                id = static_cast<std::uint16_t>(100u + ((r * 7u + k * 13u) % 4000u));
                if (id == kSep) ++id;
            }
            sc.bi.ids.push_back(id);
            sc.bi.codes.push_back(static_cast<std::uint16_t>(1u + ((r * 5u + k * 17u) % 60000u)));
        }
        sc.bi.indptr.push_back(static_cast<std::uint32_t>(sc.bi.ids.size()));
    }
    REQUIRE(sc.bi.ids.size() == kBiNnz);

    // Skip: 128 rows, 256 nnz (exercises Avx2Ranks with last + diff).
    constexpr std::uint32_t kSmallRows = 128u;
    constexpr std::uint32_t kSmallNnz = 256u;
    sc.skip.is_uni = false;
    sc.skip.rows = kSmallRows;
    sc.skip.nnz = kSmallNnz;
    sc.skip.prev_offsets.assign(kV + 1u, 0u);
    for (std::uint32_t b = 0u; b < 32u; ++b) {
        sc.skip.prev_offsets[b] = b * 4u;
        for (std::uint32_t j = 0u; j < 4u; ++j) {
            sc.skip.keys.push_back(static_cast<std::uint16_t>(20u + j * 2u));
        }
    }
    for (std::uint32_t b = 32u; b <= kV; ++b) sc.skip.prev_offsets[b] = kSmallRows;
    sc.skip.indptr.push_back(0u);
    for (std::uint32_t r = 0u; r < kSmallRows; ++r) {
        sc.skip.ids.push_back(static_cast<std::uint16_t>(20u + (r % 20u)));
        sc.skip.ids.push_back(static_cast<std::uint16_t>(500u + r));
        sc.skip.codes.push_back(static_cast<std::uint16_t>(200u + r));
        sc.skip.codes.push_back(static_cast<std::uint16_t>(400u + r));
        sc.skip.indptr.push_back(static_cast<std::uint32_t>(sc.skip.ids.size()));
    }

    // Uni: 128 rows, 256 nnz (exercises Avx2Ranks with last == nullptr).
    sc.uni.is_uni = true;
    sc.uni.rows = kSmallRows;
    sc.uni.nnz = kSmallNnz;
    sc.uni.indptr.push_back(0u);
    for (std::uint32_t r = 0u; r < kSmallRows; ++r) {
        sc.uni.keys.push_back(static_cast<std::uint16_t>(20u + r));
        sc.uni.ids.push_back(static_cast<std::uint16_t>(20u + (r % 30u)));
        sc.uni.ids.push_back(static_cast<std::uint16_t>(700u + r));
        sc.uni.codes.push_back(static_cast<std::uint16_t>(1000u + r));
        sc.uni.codes.push_back(static_cast<std::uint16_t>(2000u + r));
        sc.uni.indptr.push_back(static_cast<std::uint32_t>(sc.uni.ids.size()));
    }

    sc.stem_indptr = {0u, 2u, 4u};
    sc.stem_members = {20u, 21u, 30u, 31u};
    sc.stem_of_tok.assign(kV, -1);
    sc.stem_of_tok[20] = 0;
    sc.stem_of_tok[21] = 0;
    sc.stem_of_tok[30] = 1;
    sc.stem_of_tok[31] = 1;

    std::vector<std::uint8_t> raw;
    AppendLeU32Vec(raw, sc.bi.indptr);
    AppendLeU32Vec(raw, sc.bi.prev_offsets);
    AppendLeU32Vec(raw, sc.skip.indptr);
    AppendLeU32Vec(raw, sc.skip.prev_offsets);
    AppendLeU32Vec(raw, sc.uni.indptr);
    AppendLeU16Vec(raw, sc.bi.keys);
    AppendLeU16Vec(raw, sc.bi.ids);
    AppendLeU16Vec(raw, sc.bi.codes);
    AppendLeU16Vec(raw, sc.skip.keys);
    AppendLeU16Vec(raw, sc.skip.ids);
    AppendLeU16Vec(raw, sc.skip.codes);
    AppendLeU16Vec(raw, sc.uni.ids);
    AppendLeU16Vec(raw, sc.uni.keys);
    AppendLeU16Vec(raw, sc.uni.codes);
    AppendLeU16Vec(raw, sc.stem_indptr);
    AppendLeU16Vec(raw, sc.stem_members);
    AppendLeI16Vec(raw, sc.stem_of_tok);
    sc.payload_sha = lc::Ocsr14Sha256(raw.data(), raw.size());

    sc.blob.insert(sc.blob.end(), {'O', 'C', 'S', 'R', '1', '4', 0x00u, 0x01u});
    AppendLe32(sc.blob, lc::kOcsr14ModeAns);
    AppendLe32(sc.blob, sc.bi.rows);
    AppendLe32(sc.blob, sc.bi.nnz);
    AppendLe32(sc.blob, sc.skip.rows);
    AppendLe32(sc.blob, sc.skip.nnz);
    AppendLe32(sc.blob, sc.uni.rows);
    AppendLe32(sc.blob, sc.uni.nnz);
    AppendLe32(sc.blob, static_cast<std::uint32_t>(sc.stem_indptr.size() - 1u));
    AppendLe32(sc.blob, static_cast<std::uint32_t>(sc.stem_members.size()));
    std::array<std::uint8_t, 32> tok_sha{};
    tok_sha[0] = 0x5Au;
    sc.blob.insert(sc.blob.end(), tok_sha.begin(), tok_sha.end());
    sc.blob.insert(sc.blob.end(), sc.payload_sha.begin(), sc.payload_sha.end());

    auto encode_group = [&](const lc::Ocsr14UnpackedGroup& g) {
        if (!g.is_uni) {
            std::vector<std::uint16_t> counts(kV, 0u);
            for (std::uint32_t b = 0u; b < kV; ++b) {
                counts[b] = static_cast<std::uint16_t>(g.prev_offsets[b + 1u] - g.prev_offsets[b]);
            }
            const auto f = EncodeAnsFrame(counts, EncForm::Direct);
            sc.blob.insert(sc.blob.end(), f.begin(), f.end());
        }
        std::vector<std::uint16_t> kd(g.rows, 0u);
        if (g.is_uni) {
            for (std::uint32_t r = 0u; r < g.rows; ++r) {
                kd[r] = (r == 0u) ? g.keys[r] : static_cast<std::uint16_t>(g.keys[r] - g.keys[r - 1u]);
            }
        } else {
            for (std::uint32_t b = 0u; b < kV; ++b) {
                const std::uint32_t lo = g.prev_offsets[b];
                const std::uint32_t hi = g.prev_offsets[b + 1u];
                for (std::uint32_t j = lo; j < hi; ++j) {
                    kd[j] = (j == lo) ? g.keys[j] : static_cast<std::uint16_t>(g.keys[j] - g.keys[j - 1u]);
                }
            }
        }
        {
            const auto f = EncodeAnsFrame(kd, g.is_uni ? EncForm::Direct : EncForm::High);
            sc.blob.insert(sc.blob.end(), f.begin(), f.end());
        }
        std::vector<std::uint16_t> lens(g.rows, 0u);
        for (std::uint32_t r = 0u; r < g.rows; ++r) {
            lens[r] = static_cast<std::uint16_t>(g.indptr[r + 1u] - g.indptr[r]);
        }
        {
            const auto f = EncodeAnsFrame(lens, EncForm::Direct);
            sc.blob.insert(sc.blob.end(), f.begin(), f.end());
        }
        std::vector<std::uint16_t> ranks(g.nnz, 0u);
        for (std::uint32_t r = 0u; r < g.rows; ++r) {
            const std::uint32_t cur = g.keys[r];
            const std::uint32_t blo = sc.bi.prev_offsets[cur];
            const std::uint32_t bhi = sc.bi.prev_offsets[cur + 1u];
            for (std::uint32_t i = g.indptr[r]; i < g.indptr[r + 1u]; ++i) {
                const std::uint16_t id = g.ids[i];
                const auto it = std::lower_bound(sc.bi.keys.begin() + blo, sc.bi.keys.begin() + bhi, id);
                if (it != sc.bi.keys.begin() + bhi && *it == id) {
                    ranks[i] = static_cast<std::uint16_t>(it - (sc.bi.keys.begin() + blo));
                } else {
                    ranks[i] = static_cast<std::uint16_t>(kV + id);
                }
            }
        }
        {
            const auto f = EncodeAnsFrame(ranks, g.is_uni ? EncForm::Mapped : EncForm::Direct);
            sc.blob.insert(sc.blob.end(), f.begin(), f.end());
        }
        if (g.is_uni) {
            std::vector<std::uint16_t> diff(g.nnz, 0u);
            std::uint16_t prev = 0u;
            for (std::uint32_t i = 0u; i < g.nnz; ++i) {
                diff[i] = static_cast<std::uint16_t>(prev - g.codes[i]);
                prev = g.codes[i];
            }
            const auto f = EncodeAnsFrame(diff, EncForm::High);
            sc.blob.insert(sc.blob.end(), f.begin(), f.end());
        } else {
            std::vector<std::uint16_t> last(g.rows, 0u);
            std::vector<std::uint16_t> diff;
            diff.reserve(g.nnz - g.rows);
            for (std::uint32_t r = 0u; r < g.rows; ++r) {
                const std::uint32_t lo = g.indptr[r];
                const std::uint32_t hi = g.indptr[r + 1u];
                const std::uint16_t lw = g.codes[hi - 1u];
                last[r] = lw;
                for (std::uint32_t i = lo; i + 1u < hi; ++i) {
                    diff.push_back(static_cast<std::uint16_t>(g.codes[i] - lw));
                }
            }
            const auto f1 = EncodeAnsFrame(last, EncForm::Mapped);
            const auto f2 = EncodeAnsFrame(diff, EncForm::Mapped);
            sc.blob.insert(sc.blob.end(), f1.begin(), f1.end());
            sc.blob.insert(sc.blob.end(), f2.begin(), f2.end());
        }
    };

    encode_group(sc.bi);
    encode_group(sc.skip);
    encode_group(sc.uni);
    AppendLeU16Vec(sc.blob, sc.stem_indptr);
    AppendLeU16Vec(sc.blob, sc.stem_members);
    AppendLeI16Vec(sc.blob, sc.stem_of_tok);
    return sc;
}

}  // namespace

TEST_CASE("ocsr14_unpack: large multi-tile fixture exercises Avx2Ranks, PrefixStream >16384, and BiHead >32768") {
    const SyntheticCsr sc = BuildLargeOcsr14MultiTile();
    REQUIRE(sc.bi.rows == 16450u);
    REQUIRE(sc.bi.nnz == 33000u);
    REQUIRE(sc.blob.size() < lc::kOcsr14MaxBytes);
    const auto sha = lc::Ocsr14Sha256(sc.blob.data(), sc.blob.size());

    lc::Ocsr14Unpacked ref_scalar, out_1t_avx, out_4t_oneshot, out_4t_team;
    std::string err;
    REQUIRE(lc::UnpackOcsr14Ans(sc.blob.data(), sc.blob.size(), ref_scalar, err, false, &sha));
    REQUIRE(lc::UnpackOcsr14Ans1T(sc.blob.data(), sc.blob.size(), out_1t_avx, err, true, &sha));
    REQUIRE(lc::UnpackOcsr14Ans(sc.blob.data(), sc.blob.size(), out_4t_oneshot, err, true, &sha));

    lc::Ocsr14Decoder4T team;
    REQUIRE(team.unpack(sc.blob.data(), sc.blob.size(), out_4t_team, err, &sha));

    CHECK(ref_scalar.bi.rows == 16450u);
    CHECK(ref_scalar.bi.nnz == 33000u);
    CHECK(ref_scalar.bi.indptr.back() == 33000u);
    CHECK(ref_scalar.bi.ids == sc.bi.ids);
    CHECK(ref_scalar.bi.codes == sc.bi.codes);
    CHECK(ref_scalar.skip.ids == sc.skip.ids);
    CHECK(ref_scalar.uni.ids == sc.uni.ids);
    CHECK(EqualOcsr14Unpacked(ref_scalar, out_1t_avx));
    CHECK(EqualOcsr14Unpacked(ref_scalar, out_4t_oneshot));
    CHECK(EqualOcsr14Unpacked(ref_scalar, out_4t_team));

    // Tampered embedded digest and receipt digest must fail closed across all 4 paths.
    auto bad_embedded = sc.blob;
    bad_embedded[76u + 15u] ^= 0x01u;
    auto bad_receipt = sha;
    bad_receipt[15u] ^= 0x01u;
    for (int path = 0; path < 4; ++path) {
        for (int kind = 0; kind < 2; ++kind) {
            const auto& blob = (kind == 0) ? bad_embedded : sc.blob;
            const auto* rec = (kind == 0) ? nullptr : &bad_receipt;
            lc::Ocsr14Unpacked dst;
            PoisonOcsr14(dst);
            std::string e;
            bool ok = true;
            if (path == 0) ok = lc::UnpackOcsr14Ans(blob.data(), blob.size(), dst, e, false, rec);
            else if (path == 1) ok = lc::UnpackOcsr14Ans1T(blob.data(), blob.size(), dst, e, true, rec);
            else if (path == 2) ok = lc::UnpackOcsr14Ans(blob.data(), blob.size(), dst, e, true, rec);
            else ok = team.unpack(blob.data(), blob.size(), dst, e, rec);
            CHECK_FALSE(ok);
            CHECK_FALSE(e.empty());
            CHECK(IsOcsr14Cleared(dst));
        }
    }

    // Valid reload on the same team recovers cleanly after multi-tile rejection.
    lc::Ocsr14Unpacked recovered;
    REQUIRE(team.unpack(sc.blob.data(), sc.blob.size(), recovered, err, &sha));
    CHECK(EqualOcsr14Unpacked(ref_scalar, recovered));
}
