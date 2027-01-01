// src/hydroxl/GatedDeltaMetalStub.cpp
#include "hydroxl/GatedDeltaMetal.h"

namespace agr {
namespace hydroxl {

struct GatedDeltaMetal::Impl {};

GatedDeltaMetal::GatedDeltaMetal() = default;
GatedDeltaMetal::~GatedDeltaMetal() = default;
bool GatedDeltaMetal::init(HydroXLModel&, uint32_t, uint64_t, std::string& error) {
    error = "This build has no Apple Metal support";
    return false;
}
bool GatedDeltaMetal::run(const uint32_t*, uint32_t, uint32_t, std::vector<float>&, bool, std::string& error, bool) {
    error = "This build has no Apple Metal support";
    return false;
}
bool GatedDeltaMetal::save(std::string&) { return false; }
bool GatedDeltaMetal::restore(std::string&) { return false; }
uint32_t GatedDeltaMetal::nextPosition() const { return UINT32_MAX; }
uint32_t GatedDeltaMetal::maxBatch() const { return 1; }
std::string GatedDeltaMetal::deviceName() const { return std::string(); }
uint64_t GatedDeltaMetal::gpuBytes() const { return 0; }
bool GatedDeltaMetal::sharedSignalling() const { return false; }
void GatedDeltaMetal::setSharedSignalling(bool, uint32_t) {}
const std::string& GatedDeltaMetal::unitsReason() const {
    static const std::string none = "built without Metal";
    return none;
}
const std::string& GatedDeltaMetal::fallbackReason() const {
    static const std::string none;
    return none;
}
GatedDeltaMetal::Stats GatedDeltaMetal::stats() const { return {}; }
void GatedDeltaMetal::resetStats() {}
uint64_t GatedDeltaMetal::workingSetLimit() { return 0; }

} // namespace hydroxl
} // namespace agr
