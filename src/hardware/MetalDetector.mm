// src/hardware/MetalDetector.mm
#include "hardware/MetalDetector.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <string>

namespace agr {

namespace {

std::string detectGpuFamily(id<MTLDevice> dev) {
#if defined(__MAC_14_0) || defined(__MAC_13_0) || defined(__MAC_11_0)
    if (@available(macOS 14.0, *)) {
        if ([dev supportsFamily:MTLGPUFamilyApple9]) return "Apple9";
    }
    if (@available(macOS 13.0, *)) {
        if ([dev supportsFamily:MTLGPUFamilyApple8]) return "Apple8";
    }
    if (@available(macOS 11.0, *)) {
        if ([dev supportsFamily:MTLGPUFamilyApple7]) return "Apple7";
        if ([dev supportsFamily:MTLGPUFamilyApple6]) return "Apple6";
        if ([dev supportsFamily:MTLGPUFamilyApple5]) return "Apple5";
        if ([dev supportsFamily:MTLGPUFamilyMac2])   return "Mac2";
    }
#endif
    return "Metal";
}

bool supportsSimdgroupMatrix(id<MTLDevice> dev) {
    if (@available(macOS 11.0, *)) {
        return [dev supportsFamily:MTLGPUFamilyApple7];
    }
    return false;
}

bool supportsBFloat16(id<MTLDevice> dev) {
    if (@available(macOS 14.0, *)) {
        return [dev supportsFamily:MTLGPUFamilyApple9];
    }
    return false;
}

} // namespace

MetalInfo MetalDetector::detect() {
    MetalInfo info;
    @autoreleasepool {
        NSArray<id<MTLDevice>>* devs = MTLCopyAllDevices();
        NSMutableArray<id<MTLDevice>>* collected = [NSMutableArray array];
        if (devs && [devs count] > 0) {
            [collected addObjectsFromArray:devs];
        } else {
            id<MTLDevice> def = MTLCreateSystemDefaultDevice();
            if (def) {
                [collected addObject:def];
            }
        }

        if ([collected count] == 0) {
            info.available = false;
            info.unavailable_reason =
                "No Metal GPU device available in this environment (MTLCopyAllDevices returned 0 devices)";
            return info;
        }

        info.available = true;
        int idx = 0;
        for (id<MTLDevice> d in collected) {
            MetalDeviceInfo md;
            md.index = idx++;
            md.name = (d.name && d.name.UTF8String) ? d.name.UTF8String : "Apple Metal GPU";
            md.registry_id = static_cast<uint64_t>(d.registryID);
            md.has_unified_memory = d.hasUnifiedMemory ? true : false;
            md.is_low_power = d.isLowPower ? true : false;
            md.is_removable = d.isRemovable ? true : false;
            md.is_headless = d.isHeadless ? true : false;
            md.recommended_max_working_set_bytes =
                static_cast<uint64_t>(d.recommendedMaxWorkingSetSize);
            if (@available(macOS 10.14, *)) {
                md.max_buffer_length_bytes = static_cast<uint64_t>(d.maxBufferLength);
            }
            md.max_threads_per_threadgroup =
                static_cast<uint32_t>(d.maxThreadsPerThreadgroup.width);
            md.gpu_family = detectGpuFamily(d);
            md.supports_float16 = true;
            md.supports_bfloat16 = supportsBFloat16(d);
            md.supports_simdgroup_matrix = supportsSimdgroupMatrix(d);
            info.devices.push_back(std::move(md));
        }
    }
    return info;
}

} // namespace agr
