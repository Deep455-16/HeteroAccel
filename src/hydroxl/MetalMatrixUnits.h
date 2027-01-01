// Prompt processing on the matrix units of newer Apple GPUs (M5 and later, Metal 4).
//
// Products of many tokens with a weight matrix are limited by arithmetic, not by memory, and these units
// multiply several times faster than ordinary GPU cores. Packed weights are unpacked straight into the registers
// that feed them. Where the GPU, the system or the compiler does not offer this, available() stays false and the
// kernels in MetalTensorOps.mm are used. Single tokens always use those: they are limited by memory.
#pragma once

#import <Metal/Metal.h>

#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace agr {
namespace hydroxl {

class MetalMatrixUnits {
public:
    /// Smallest batch for which these kernels are used.
    static constexpr uint32_t kMinBatch = 16;

    /// A matrix of `rows` x `cols` packed weights; for experts, one such matrix every `slice_bytes`.
    struct Weights {
        id<MTLBuffer> buf = nil;
        uint64_t offset = 0, row_bytes = 0, slice_bytes = 0;
        uint32_t rows = 0, cols = 0;
        uint32_t type = 0;  ///< GGMLType
    };
    /// Pairs of (token, expert) sorted by expert, as built by hydroxl_moe_build_expert_groups_par.
    struct Groups {
        id<MTLBuffer> counts = nil, offsets = nil, tokens = nil, active = nil;
        uint32_t n_experts = 0, n_pairs = 0, batch = 0;
    };
    struct Attention {
        uint32_t start_pos, batch, sliding_window, n_heads, n_kv_heads, head_dim, max_seq, layer;
        float    scale;
    };

    /// Compiles the kernels and checks that the hardware behaves as they expect.
    void init(id<MTLDevice> device);
    bool available() const { return available_; }
    const std::string& reason() const { return reason_; }

    /// Compiles what a model needs, so that its first prompt does not wait for that.
    bool prepare(const std::vector<Weights>& dense, const std::vector<std::pair<Weights, Weights>>& gate_up,
                 const std::vector<Weights>& down);

    /// Whether these weights can be multiplied here.
    bool supports(const Weights& w) const;
    bool supports(const Attention& a) const;

    /// out[token][row] = W * x[token]; x and out are float.
    void multiply(id<MTLComputeCommandEncoder> enc, const Weights& w, id<MTLBuffer> x, id<MTLBuffer> out, uint32_t batch);
    /// gathered[pair] = x[token of the pair], in half precision.
    void gather(id<MTLComputeCommandEncoder> enc, const Groups& g, id<MTLBuffer> x, id<MTLBuffer> gathered, uint32_t dim);
    /// x[0] = x[row]
    void moveRow(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint32_t row, uint32_t dim);
    /// act[pair] = silu(gate * x) * (up * x), in half precision.
    void gateUp(id<MTLComputeCommandEncoder> enc, const Weights& gate, const Weights& up, const Groups& g,
                id<MTLBuffer> gathered, id<MTLBuffer> act);
    /// out[pair] = down * act[pair], in half precision.
    void down(id<MTLComputeCommandEncoder> enc, const Weights& w, const Groups& g, id<MTLBuffer> act, id<MTLBuffer> out);
    /// hidden[token] += sum of out[pairs[token][i]] * weights[token][i] over its experts.
    void reduce(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> out, id<MTLBuffer> weights, id<MTLBuffer> pairs,
                id<MTLBuffer> hidden, uint32_t batch, uint32_t experts_used, uint32_t dim);
    /// Grouped-query attention over a cache of half-precision keys and values [layer][head][position][dim].
    void attend(id<MTLComputeCommandEncoder> enc, const Attention& a, id<MTLBuffer> q, id<MTLBuffer> keys,
                id<MTLBuffer> values, id<MTLBuffer> out);

private:
    id<MTLComputePipelineState> pipeline(const char* name, uint32_t type_a = 0, uint32_t type_b = 0);
    bool probe(id<MTLCommandQueue> queue);

    id<MTLDevice>  device_ = nil;
    id<MTLLibrary> library_ = nil;
    bool           available_ = false;
    std::string    reason_ = "not initialised";
    std::map<std::tuple<std::string, uint32_t, uint32_t>, id<MTLComputePipelineState>> pipelines_;
};

} // namespace hydroxl
} // namespace agr
