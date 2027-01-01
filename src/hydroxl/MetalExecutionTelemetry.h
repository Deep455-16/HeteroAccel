// src/hydroxl/MetalExecutionTelemetry.h
// Phase 38: Operation-level execution transparency, GPU hardware timing,
// CPU/GPU split auditing, fallback tracking, and unified memory breakdown.
#pragma once

#include "hydroxl/SpeculativeDecoder.h"
#include "hydroxl/ExpertStats.h"
#include "hardware/MemoryTelemetry.h"

#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace agr {
namespace hydroxl {

struct OpExecutionRecord {
    std::string op_name;
    std::string stage;            // "load" | "prefill" | "decode" | "postprocess"
    std::string selected_backend; // e.g. "hydroxl_metal"
    std::string actual_backend;   // "metal_gpu" | "cpu"
    std::string input_shape;
    std::string output_shape;
    std::string dtype;            // e.g. "IQ4_XS", "Q5_K", "Q6_K", "F32", "F16"
    uint64_t call_count = 0;
    uint64_t dispatch_count = 0;
    double   execution_ms = 0.0;        // GPU hardware duration or CPU wall time
    double   sync_or_transfer_ms = 0.0; // host encode/sync or buffer copy time
    bool     executed_on_gpu = false;
    bool     fallback_occurred = false;
    std::string fallback_reason;
    // Phase 39: kernel selection auditability
    std::string selected_kernel;
    std::string kernel_reason;
};

struct MetalMemoryBreakdown {
    uint64_t mapped_model_virtual_bytes = 0;
    uint64_t mapped_model_resident_bytes = 0; // mincore() resident bytes
    uint64_t uploaded_f32_weights_bytes = 0;
    uint64_t kv_cache_allocated_bytes = 0;
    uint64_t scratch_allocated_bytes = 0;
    uint64_t metal_driver_allocated_bytes = 0;          // MTLDevice.currentAllocatedSize
    uint64_t metal_recommended_max_working_set_bytes = 0;
    bool     zero_copy_mmap = false;
    bool     residency_set_pinned = false;
};

struct ExecutionTransparencyReport {
    std::string pipeline_mode;   // e.g. "batched_prefill+single_cb_decode"
    std::string op_timing_mode = "command_buffer_hw_timestamps";
    uint64_t command_buffers_submitted = 0;
    uint64_t gpu_kernel_dispatches = 0;
    uint64_t gpu_op_calls = 0;
    uint64_t cpu_op_calls = 0;
    uint64_t fallback_count = 0;
    std::vector<std::string> fallback_reasons;
    uint64_t gpu_memory_recoveries = 0;  ///< Times the GPU was out of memory and the same work succeeded on another try

    double gpu_hardware_ms = 0.0;          // sum(GPUEndTime - GPUStartTime) * 1000
    double prefill_gpu_hardware_ms = 0.0;
    double decode_gpu_hardware_ms = 0.0;
    double host_encode_and_sync_overhead_ms = 0.0;
    SpeculativeDecoder::Stats speculation;  ///< All zero unless the request asked for it
    double cpu_expert_selection_ms = 0.0;  ///< Part of decoding: choosing and loading experts for the GPU
    double cpu_tokenize_ms = 0.0;
    double cpu_logits_transfer_ms = 0.0;
    double cpu_sampling_detok_ms = 0.0;

    bool     prefill_batched = false;
    uint32_t prefill_batch_size_used = 1;
    std::vector<std::string> active_quant_formats;

    ExpertCacheStats          expert_prefill, expert_decode;  ///< Inactive unless experts are paged

    MetalMemoryBreakdown      metal_memory;
    SystemMemorySnapshot      sys_mem_before;
    SystemMemorySnapshot      sys_mem_after;
    ProcessMemorySnapshot     proc_mem_after;
    ModelExecutionFeasibility feasibility;
    std::vector<OpExecutionRecord> op_records;

    static std::string jsonEsc(const std::string& s) {
        std::string out;
        out.reserve(s.size() + 8);
        for (unsigned char c : s) {
            switch (c) {
                case '\"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char b[8];
                        std::snprintf(b, sizeof(b), "\\u%04x", static_cast<unsigned>(c));
                        out += b;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
                    break;
            }
        }
        return out;
    }

    int64_t swapDeltaBytes() const noexcept {
        return static_cast<int64_t>(sys_mem_after.swap_used_bytes) -
               static_cast<int64_t>(sys_mem_before.swap_used_bytes);
    }

    std::string toTextReport() const {
        auto mib = [](uint64_t b) -> double { return static_cast<double>(b) / (1024.0 * 1024.0); };
        std::ostringstream o;
        o << std::fixed << std::setprecision(2);
        o << "Execution Audit:\n";
        o << "  Pipeline     : " << (pipeline_mode.empty() ? "unknown" : pipeline_mode)
          << " (batched_prefill=" << (prefill_batched ? "YES" : "NO")
          << ", batch_cap=" << prefill_batch_size_used
          << ", timing=" << op_timing_mode << ")\n";
        o << "  GPU Hardware : " << gpu_hardware_ms << " ms"
          << " (prefill=" << prefill_gpu_hardware_ms << " ms"
          << ", decode=" << decode_gpu_hardware_ms << " ms)"
          << " | Sync/Host Overhead: " << host_encode_and_sync_overhead_ms << " ms\n";
        o << "  Ops & Sync   : cmd_buffers=" << command_buffers_submitted
          << ", gpu_dispatches=" << gpu_kernel_dispatches
          << ", gpu_ops=" << gpu_op_calls
          << ", cpu_ops=" << cpu_op_calls
          << ", fallbacks=" << fallback_count;
        if (gpu_memory_recoveries > 0) o << ", gpu_memory_recoveries=" << gpu_memory_recoveries;
        o << "\n";
        o << "  CPU Stages   : tokenize=" << cpu_tokenize_ms << " ms"
          << ", logits_xfer=" << cpu_logits_transfer_ms << " ms"
          << ", sample/detok=" << cpu_sampling_detok_ms << " ms\n";
        o << "  Memory       : virtual_mmap=" << mib(metal_memory.mapped_model_virtual_bytes) << " MiB"
          << ", resident_mmap(mincore)=" << mib(metal_memory.mapped_model_resident_bytes) << " MiB"
          << ", f32_weights=" << mib(metal_memory.uploaded_f32_weights_bytes) << " MiB"
          << ", kv_cache=" << mib(metal_memory.kv_cache_allocated_bytes) << " MiB"
          << ", scratch=" << mib(metal_memory.scratch_allocated_bytes) << " MiB\n";
        o << "  Process/OS   : metal_alloc=" << mib(metal_memory.metal_driver_allocated_bytes) << " MiB"
          << ", rss=" << mib(proc_mem_after.resident_rss_bytes) << " MiB"
          << ", peak_rss=" << mib(proc_mem_after.peak_resident_rss_bytes) << " MiB"
          << ", phys_footprint=" << mib(proc_mem_after.phys_footprint_bytes) << " MiB"
          << ", peak_footprint=" << mib(proc_mem_after.peak_phys_footprint_bytes) << " MiB\n";
        o << "  System Pool  : avail=" << mib(sys_mem_after.available_reclaimable_bytes) << " MiB"
          << ", pressure=" << memoryPressureToString(sys_mem_after.pressure)
          << ", swap_delta=" << (static_cast<double>(swapDeltaBytes()) / (1024.0 * 1024.0)) << " MiB"
          << ", zero_copy=" << (metal_memory.zero_copy_mmap ? "YES" : "NO")
          << ", residency_set=" << (metal_memory.residency_set_pinned ? "YES" : "NO") << "\n";
        if (!fallback_reasons.empty()) {
            o << "  Fallbacks    : ";
            for (size_t i = 0; i < fallback_reasons.size(); ++i) {
                if (i) o << "; ";
                o << fallback_reasons[i];
            }
            o << "\n";
        }
        if (!op_records.empty()) {
            o << "  Op Breakdown (" << op_records.size() << " entries):\n";
            for (const auto& r : op_records) {
                o << "    - [" << r.stage << "] " << r.op_name
                  << " | actual=" << r.actual_backend
                  << " | calls=" << r.call_count
                  << " | dispatches=" << r.dispatch_count
                  << " | dtype=" << r.dtype
                  << " | shape=" << r.input_shape << "->" << r.output_shape
                  << " | exec=" << r.execution_ms << " ms";
                if (!r.selected_kernel.empty()) {
                    o << " | kernel=" << r.selected_kernel;
                    if (!r.kernel_reason.empty()) {
                        o << " (" << r.kernel_reason << ")";
                    }
                }
                if (r.sync_or_transfer_ms > 0.0) {
                    o << " | sync=" << r.sync_or_transfer_ms << " ms";
                }
                if (r.fallback_occurred) {
                    o << " | FALLBACK(" << r.fallback_reason << ")";
                }
                o << "\n";
            }
        }
        return o.str();
    }

    std::string toJson() const {
        std::ostringstream o;
        o << std::fixed << std::setprecision(4);
        o << "{\n";
        o << "  \"pipeline_mode\": \"" << jsonEsc(pipeline_mode) << "\",\n";
        o << "  \"op_timing_mode\": \"" << jsonEsc(op_timing_mode) << "\",\n";
        o << "  \"command_buffers_submitted\": " << command_buffers_submitted << ",\n";
        o << "  \"gpu_kernel_dispatches\": " << gpu_kernel_dispatches << ",\n";
        o << "  \"gpu_op_calls\": " << gpu_op_calls << ",\n";
        o << "  \"cpu_op_calls\": " << cpu_op_calls << ",\n";
        o << "  \"fallback_count\": " << fallback_count << ",\n";
        o << "  \"gpu_memory_recoveries\": " << gpu_memory_recoveries << ",\n";
        o << "  \"gpu_hardware_ms\": " << gpu_hardware_ms << ",\n";
        o << "  \"prefill_gpu_hardware_ms\": " << prefill_gpu_hardware_ms << ",\n";
        o << "  \"decode_gpu_hardware_ms\": " << decode_gpu_hardware_ms << ",\n";
        o << "  \"host_encode_and_sync_overhead_ms\": " << host_encode_and_sync_overhead_ms << ",\n";
        o << "  \"cpu_tokenize_ms\": " << cpu_tokenize_ms << ",\n";
        o << "  \"cpu_logits_transfer_ms\": " << cpu_logits_transfer_ms << ",\n";
        o << "  \"cpu_sampling_detok_ms\": " << cpu_sampling_detok_ms << ",\n";
        o << "  \"prefill_batched\": " << (prefill_batched ? "true" : "false") << ",\n";
        o << "  \"prefill_batch_size_used\": " << prefill_batch_size_used << ",\n";
        o << "  \"metal_memory\": {\n";
        o << "    \"mapped_model_virtual_bytes\": " << metal_memory.mapped_model_virtual_bytes << ",\n";
        o << "    \"mapped_model_resident_bytes\": " << metal_memory.mapped_model_resident_bytes << ",\n";
        o << "    \"uploaded_f32_weights_bytes\": " << metal_memory.uploaded_f32_weights_bytes << ",\n";
        o << "    \"kv_cache_allocated_bytes\": " << metal_memory.kv_cache_allocated_bytes << ",\n";
        o << "    \"scratch_allocated_bytes\": " << metal_memory.scratch_allocated_bytes << ",\n";
        o << "    \"metal_driver_allocated_bytes\": " << metal_memory.metal_driver_allocated_bytes << ",\n";
        o << "    \"metal_recommended_max_working_set_bytes\": " << metal_memory.metal_recommended_max_working_set_bytes << ",\n";
        o << "    \"zero_copy_mmap\": " << (metal_memory.zero_copy_mmap ? "true" : "false") << ",\n";
        o << "    \"residency_set_pinned\": " << (metal_memory.residency_set_pinned ? "true" : "false") << "\n";
        o << "  },\n";
        o << "  \"process_memory\": {\n";
        o << "    \"virtual_bytes\": " << proc_mem_after.virtual_bytes << ",\n";
        o << "    \"resident_rss_bytes\": " << proc_mem_after.resident_rss_bytes << ",\n";
        o << "    \"peak_resident_rss_bytes\": " << proc_mem_after.peak_resident_rss_bytes << ",\n";
        o << "    \"phys_footprint_bytes\": " << proc_mem_after.phys_footprint_bytes << ",\n";
        o << "    \"peak_phys_footprint_bytes\": " << proc_mem_after.peak_phys_footprint_bytes << ",\n";
        o << "    \"anonymous_resident_bytes\": " << proc_mem_after.anonymous_resident_bytes << ",\n";
        o << "    \"file_backed_resident_bytes\": " << proc_mem_after.file_backed_resident_bytes << "\n";
        o << "  },\n";
        o << "  \"system_memory\": {\n";
        o << "    \"total_physical_bytes\": " << sys_mem_after.total_physical_bytes << ",\n";
        o << "    \"available_reclaimable_bytes\": " << sys_mem_after.available_reclaimable_bytes << ",\n";
        o << "    \"swap_used_before_bytes\": " << sys_mem_before.swap_used_bytes << ",\n";
        o << "    \"swap_used_after_bytes\": " << sys_mem_after.swap_used_bytes << ",\n";
        o << "    \"swap_delta_bytes\": " << swapDeltaBytes() << ",\n";
        o << "    \"pressure\": \"" << memoryPressureToString(sys_mem_after.pressure) << "\"\n";
        o << "  },\n";
        o << "  \"feasibility\": {\n";
        o << "    \"loadable\": " << (feasibility.loadable ? "true" : "false") << ",\n";
        o << "    \"execution_feasible\": " << (feasibility.execution_feasible ? "true" : "false") << ",\n";
        o << "    \"full_residency_feasible\": " << (feasibility.full_residency_feasible ? "true" : "false") << ",\n";
        o << "    \"performance_feasible\": " << (feasibility.performance_feasible ? "true" : "false") << ",\n";
        o << "    \"recommended_prefill_batch\": " << feasibility.recommended_prefill_batch << ",\n";
        o << "    \"active_weights_per_token_bytes\": " << feasibility.active_weights_per_token_bytes << ",\n";
        o << "    \"full_residency_working_set_bytes\": " << feasibility.full_residency_working_set_bytes << "\n";
        o << "  },\n";
        o << "  \"op_records\": [\n";
        for (size_t i = 0; i < op_records.size(); ++i) {
            const auto& r = op_records[i];
            o << "    {"
              << "\"op_name\": \"" << jsonEsc(r.op_name) << "\", "
              << "\"stage\": \"" << jsonEsc(r.stage) << "\", "
              << "\"selected_backend\": \"" << jsonEsc(r.selected_backend) << "\", "
              << "\"actual_backend\": \"" << jsonEsc(r.actual_backend) << "\", "
              << "\"input_shape\": \"" << jsonEsc(r.input_shape) << "\", "
              << "\"output_shape\": \"" << jsonEsc(r.output_shape) << "\", "
              << "\"dtype\": \"" << jsonEsc(r.dtype) << "\", "
              << "\"call_count\": " << r.call_count << ", "
              << "\"dispatch_count\": " << r.dispatch_count << ", "
              << "\"execution_ms\": " << r.execution_ms << ", "
              << "\"sync_or_transfer_ms\": " << r.sync_or_transfer_ms << ", "
              << "\"executed_on_gpu\": " << (r.executed_on_gpu ? "true" : "false") << ", "
              << "\"fallback_occurred\": " << (r.fallback_occurred ? "true" : "false") << ", "
              << "\"fallback_reason\": \"" << jsonEsc(r.fallback_reason) << "\", "
              << "\"selected_kernel\": \"" << jsonEsc(r.selected_kernel) << "\", "
              << "\"kernel_reason\": \"" << jsonEsc(r.kernel_reason) << "\""
              << "}" << (i + 1 < op_records.size() ? "," : "") << "\n";
        }
        o << "  ]\n";
        o << "}\n";
        return o.str();
    }
};

} // namespace hydroxl
} // namespace agr
