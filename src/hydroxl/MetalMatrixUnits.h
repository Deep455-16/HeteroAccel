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
    /// A place in a buffer.
    struct At {
        id<MTLBuffer> buf = nil;
        NSUInteger    offset = 0;
        At() = default;
        At(id<MTLBuffer> b, NSUInteger o = 0) : buf(b), offset(o) {}
    };
    /// Pairs of (token, expert) sorted by expert, as built by hydroxl_moe_build_expert_groups_par.
    struct Groups {
        id<MTLBuffer> counts = nil, offsets = nil, tokens = nil, active = nil;
        uint32_t n_experts = 0, n_pairs = 0, batch = 0;
    };
    /// An expert anywhere in the GPU's memory, by address, and its share of the pairs.
    struct Expert {
        uint64_t gate = 0, up = 0, down = 0;
        uint32_t first = 0, count = 0;
    };
    /// Keys and values are in half precision. Position p of key head h starts at first + h * per_head + p * stride.
    struct Attention {
        uint32_t start_pos, batch, sliding_window, n_heads, n_kv_heads, head_dim;
        uint64_t first, per_head;
        uint32_t stride;
        float    scale;
    };

    /// Compiles the kernels and checks that the hardware behaves as they expect.
    void init(id<MTLDevice> device);
    bool available() const { return available_; }
    const std::string& reason() const { return reason_; }

    /// Compiles what a model needs, so that its first prompt does not wait for that.
    bool prepare(const std::vector<Weights>& dense, const std::vector<std::pair<Weights, Weights>>& gate_up,
                 const std::vector<Weights>& down, uint32_t batch);
    /// Working memory that prepare() takes twice to unpack one of these matrices, 0 if batches stay too small for that.
    uint64_t unpackedBytes(const std::vector<Weights>& dense, uint32_t batch) const;

    /// Whether these weights can be multiplied here.
    bool supports(const Weights& w) const;
    bool supports(const Attention& a) const;

    struct Product {
        bool same_x = false;      ///< x is that of the previous call and unchanged
        bool half_x = false;      ///< x is in half precision
        bool half_out = false;    ///< so shall out be
        At   gate = {};           ///< out = silu(gate) * (W * x), with gate and out in half precision
        Weights next = {};        ///< the matrix of the next product, which can be unpacked meanwhile
    };
    /// out[token][row] = W * x[token], in float unless `how` says otherwise. Returns what ran, for reports.
    const char* multiply(id<MTLComputeCommandEncoder> enc, const Weights& w, At x, At out, uint32_t batch, const Product& how);
    const char* multiply(id<MTLComputeCommandEncoder> enc, const Weights& w, At x, At out, uint32_t batch) {
        return multiply(enc, w, x, out, batch, Product{});
    }
    /// To be called before the first product of a command buffer: nothing left by an earlier one is used.
    void restart() { held_[0] = held_[1] = nil; halved_ = false; }
    /// Batches from which weights of this type are unpacked first.
    static uint32_t unpackFrom(uint32_t type);
    /// How many tokens one SIMD group takes: 64, 32 or 16.
    static uint32_t tokensPerTile(const Weights& w, uint32_t batch);
    /// gathered[pair] = x[token of the pair], in half precision.
    void gather(id<MTLComputeCommandEncoder> enc, At tokens, uint32_t n_pairs, At x, At gathered, uint32_t dim);
    void gather(id<MTLComputeCommandEncoder> enc, const Groups& g, At x, At gathered, uint32_t dim) { gather(enc, g.tokens, g.n_pairs, x, gathered, dim); }
    /// x[0] = x[row]
    void moveRow(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint32_t row, uint32_t dim);
    /// act[pair] = silu(gate * x) * (up * x), in half precision.
    void gateUp(id<MTLComputeCommandEncoder> enc, const Weights& gate, const Weights& up, const Groups& g,
                id<MTLBuffer> gathered, id<MTLBuffer> act);
    /// out[pair] = down * act[pair], in half precision.
    void down(id<MTLComputeCommandEncoder> enc, const Weights& w, const Groups& g, id<MTLBuffer> act, id<MTLBuffer> out);
    /// The same with a list of `n_experts` of them, each with at most `most` tokens. Only type, size and row_bytes of the
    /// weights count. They have to be prepared with prepareAt(), and the experts made resident by the caller.
    void gateUp(id<MTLComputeCommandEncoder> enc, const Weights& gate, const Weights& up, At experts, uint32_t n_experts, uint32_t most,
                At gathered, At act);
    void down(id<MTLComputeCommandEncoder> enc, const Weights& w, At experts, uint32_t n_experts, uint32_t most, At act, At out);
    bool prepareAt(const Weights& gate, const Weights& up, const Weights& down);
    /// hidden[token] += sum of out[pairs[token][i]] * weights[token][i] over its experts.
    void reduce(id<MTLComputeCommandEncoder> enc, At out, At weights, At pairs, At hidden, uint32_t batch, uint32_t experts_used, uint32_t dim);
    /// Grouped-query attention.
    void attend(id<MTLComputeCommandEncoder> enc, const Attention& a, At q, At keys, At values, At out);

private:
    bool supportsShape(const Weights& w) const;
    id<MTLComputePipelineState> pipeline(const char* name, uint32_t type_a = 0, uint32_t type_b = 0);
    bool probe(id<MTLCommandQueue> queue);

    id<MTLDevice>  device_ = nil;
    id<MTLLibrary> library_ = nil;
    id<MTLBuffer>  halves_ = nil;        ///< tokens in half precision
    id<MTLBuffer>  unpacked_[2] = {};    ///< weights in half precision, [row][column]
    int            next_ = 0;
    id<MTLBuffer>  held_[2] = {};        ///< whose weights those are
    uint64_t       held_at_[2] = {};
    bool           halved_ = false;      ///< halves_ holds the x of the previous call
    bool           available_ = false;
    std::string    reason_ = "not initialised";
    std::map<std::tuple<std::string, uint32_t, uint32_t>, id<MTLComputePipelineState>> pipelines_;
};

} // namespace hydroxl
} // namespace agr
