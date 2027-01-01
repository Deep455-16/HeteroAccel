// src/hydroxl/MetalError.h
// How a finished Metal command buffer ended. For Objective-C++ only.
#pragma once

#include "hardware/MemoryTelemetry.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <string>

namespace agr {
namespace hydroxl {

/// Whether a command buffer that was waited for did its work. If not, `error` says why, and `out_of_memory` whether it
/// was for lack of memory: then the same work can succeed later, or once something else was given back.
inline bool commandBufferSucceeded(id<MTLCommandBuffer> cb, std::string& error, bool& out_of_memory) {
    const bool simulated = MemoryTelemetry::takeSimulatedGpuMemoryFailure();
    if (cb.status == MTLCommandBufferStatusCompleted && !simulated) return true;
    NSError* e = cb.error;
    if (simulated || (e && [e.domain isEqualToString:MTLCommandBufferErrorDomain] && e.code == MTLCommandBufferErrorOutOfMemory)) {
        out_of_memory = true;
        error = kGpuOutOfMemory;
    } else {
        error = std::string("The GPU reported an error: ") + (e ? e.localizedDescription.UTF8String : "unknown");
    }
    return false;
}

} // namespace hydroxl
} // namespace agr
