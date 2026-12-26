#include "gguf_q4_moe_load.hpp"
#include "gguf.h"

#include <bit>
#include <fstream>
#include <limits>
#include <memory>

namespace sonder::backends::llamacpp::gguf_moe {

bool LoadLayer(const std::filesystem::path& path, int block, std::size_t budget,
               RoutedMoeLayerPacked& layer, predispatch::Router& router, std::string& error) {
    static_assert(GGML_TYPE_Q4_0 == 2);
    error.clear();
    auto fail = [&](const char* msg) { error = msg; return false; };
    if (std::endian::native != std::endian::little || block < 0 || layer.experts.capacity() != 0)
        return fail("Require little endian, a valid layer index and a fresh destination");
    try {
        const auto u8 = path.u8string();
        const std::string file(u8.begin(), u8.end());
        std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(
            gguf_init_from_file(file.c_str(), {true, nullptr}), &gguf_free);
        if (!meta) return fail("GGUF metadata unavailable");
        std::ifstream input(path, std::ios::binary | std::ios::ate);
        const std::streamoff end = input.tellg();
        if (!input || end <= 0) return fail("GGUF stream unavailable");
        const auto size = static_cast<std::uint64_t>(end);
        const auto base = gguf_get_data_offset(meta.get());
        const std::string prefix = "blk." + std::to_string(block) + ".ffn_";
        auto tensor = [&](const char* name, ggml_type type, int rank, Q4TensorView& t) {
            const auto id = gguf_find_tensor(meta.get(), (prefix + name + ".weight").c_str());
            if (id < 0 || gguf_get_tensor_type(meta.get(), id) != type ||
                gguf_get_tensor_n_dims(meta.get(), id) != static_cast<unsigned>(rank)) return false;
            const auto* ne = gguf_get_tensor_ne(meta.get(), id);
            for (int i = 0; i < rank; ++i) {
                if (ne[i] <= 0 || ne[i] > std::numeric_limits<int>::max()) return false;
            }
            if (ne[0] % ggml_blck_size(type) != 0) return false;
            const auto off = gguf_get_tensor_offset(meta.get(), id);
            const auto len = gguf_get_tensor_size(meta.get(), id);
            if (base > size || off > size - base || len > size - base - off) return false;
            const auto rows = static_cast<std::uint64_t>(ne[1]);
            const auto cols = static_cast<std::uint64_t>(ne[0]);
            const auto count = static_cast<std::uint64_t>(ne[2]);
            const auto stride = ggml_row_size(type, ne[0]);
            if (stride > len / rows || stride * rows > len / count ||
                stride * rows * count != len) return false;
            t = {{{}, &input, size}, base + off, count, rows, cols, ggml_type_size(type),
                 stride, stride * rows, static_cast<std::uint32_t>(type)};
            return true;
        };
        TensorTriplet shared{}, routed{};
        Q4TensorView route{};
        if (!tensor("gate_shexp", GGML_TYPE_Q4_0, 2, shared.gate) ||
            !tensor("up_shexp", GGML_TYPE_Q4_0, 2, shared.up) ||
            !tensor("down_shexp", GGML_TYPE_Q4_0, 2, shared.down) ||
            !tensor("gate_exps", GGML_TYPE_Q4_0, 3, routed.gate) ||
            !tensor("up_exps", GGML_TYPE_Q4_0, 3, routed.up) ||
            !tensor("down_exps", GGML_TYPE_Q4_0, 3, routed.down) ||
            !tensor("gate_inp", GGML_TYPE_F32, 2, route) ||
            route.columns != predispatch::width || routed.gate.columns != route.columns ||
            route.rows != routed.gate.experts || route.rows < 3 || route.rows > 16)
            return fail("Unsupported or truncated GGUF expert and router tensors");
        const auto reserve = 2 * sizeof(router) + route.expert_stride;
        if (budget < reserve) return fail("Insufficient router budget");
        std::vector<float> rows(route.rows * route.columns);
        input.seekg(static_cast<std::streamoff>(route.offset));
        if (!input.read(reinterpret_cast<char*>(rows.data()), static_cast<std::streamsize>(route.expert_stride)))
            return fail("Short read in GGUF router");
        auto next = std::make_unique<predispatch::Router>();
        if (!PrepareRouter(rows, static_cast<int>(route.rows), budget - route.expert_stride - sizeof(router),
                           *next, &error)) return false;
        if (!PackLayer(routed, &shared, DownEncoding::Native, budget - reserve, layer, &error)) return false;
        router = *next;
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}
} // namespace sonder::backends::llamacpp::gguf_moe
