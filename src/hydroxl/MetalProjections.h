// Products of one token with packed weights that take neighbouring steps along.
//
// While a token is generated, a layer has eight steps that wait for each other. A product reads its whole input anyway,
// so it can normalise it on the way, and its result can be added to the residual stream directly. That leaves five steps.
// It pays for small models, where the steps around the products take a noticeable share of the time.
#pragma once

#include "hydroxl/MetalMatrixUnits.h"

namespace agr {
namespace hydroxl {

class MetalProjections {
public:
    using Weights = MetalMatrixUnits::Weights;

    struct Job {
        Weights       a;                ///< out = a * x
        Weights       b = {};           ///< if given: out = silu(a * x) * (b * x)
        id<MTLBuffer> x = nil, out = nil;
        id<MTLBuffer> norm = nil;       ///< if given: x is divided by its root mean square and multiplied with this first
        float         eps = 0.0f;       ///< ... with this under the root
        bool          add = false;      ///< out += instead of out =
    };

    void init(id<MTLDevice> device);
    bool available() const { return library_ != nil; }
    bool supports(const Weights& w) const;
    /// Compiles what the job needs. Jobs must be prepared before they are encoded.
    bool prepare(const Job& job);
    void encode(id<MTLComputeCommandEncoder> enc, const Job& job);

private:
    id<MTLComputePipelineState> pipeline(const Job& job);

    id<MTLDevice>  device_ = nil;
    id<MTLLibrary> library_ = nil;
    std::map<uint32_t, id<MTLComputePipelineState>> pipelines_;
};

}  // namespace hydroxl
}  // namespace agr
