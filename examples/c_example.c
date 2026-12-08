// examples/c_example.c
// Phase 23: Minimal C SDK Consumer Example

#define _CRT_SECURE_NO_WARNINGS
#include <heteroaccel/heteroaccel.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int on_token_c(const char* token_text, int token_id, void* user_data) {
    (void)token_id;
    (void)user_data;
    if (token_text && token_text[0] != '\0') {
        fputs(token_text, stdout);
        fflush(stdout);
    }
    return 0; // continue
}

int main(int argc, char** argv) {
    const char* model_path = getenv("HETEROACCEL_MODEL_PATH");
    const char* prompt = "Explain in two sentences why unified memory speeds up LLM inference.";
    const char* backend_override = NULL;
    int max_tokens = 24;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            prompt = argv[++i];
        } else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            backend_override = argv[++i];
        } else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            max_tokens = atoi(argv[++i]);
        } else if (argv[i][0] != '-') {
            if (!model_path) model_path = argv[i];
            else prompt = argv[i];
        }
    }

    printf("=== HeteroAccel C99 SDK Example (v%s) ===\n", ha_version_string());

    HaRuntime rt = ha_runtime_create();
    if (!rt) {
        fprintf(stderr, "Failed to create HeteroAccel runtime.\n");
        return 1;
    }

    HaSystemMemoryInfo mem;
    if (ha_system_memory_query(&mem) == HA_OK) {
        printf("System Memory: total=%.2f GiB, avail=%.2f GiB, pressure=%d\n",
               mem.total_physical_bytes / (1024.0 * 1024.0 * 1024.0),
               mem.available_reclaimable_bytes / (1024.0 * 1024.0 * 1024.0),
               mem.pressure_level);
    }

    int count = ha_backend_count(rt);
    printf("Registered backends: %d\n", count);
    for (int i = 0; i < count; ++i) {
        HaBackendCapabilities cap;
        if (ha_backend_get_capabilities(rt, i, &cap) == HA_OK) {
            printf("  [%d] %-16s avail=%s gpu=%s unified=%s dev=\"%s\" rec_ws=%.2f GiB\n",
                   i, cap.id,
                   cap.available ? "YES" : "NO",
                   cap.is_gpu ? "YES" : "NO",
                   cap.unified_memory ? "YES" : "NO",
                   cap.name,
                   cap.recommended_max_working_set_bytes / (1024.0 * 1024.0 * 1024.0));
        }
    }

    if (!model_path || model_path[0] == '\0') {
        printf("No model path supplied (--model or HETEROACCEL_MODEL_PATH). Skipping inference.\n");
        ha_runtime_destroy(rt);
        return 0;
    }

    HaValidationInfo vinfo;
    if (ha_model_validate_path(model_path, 1, &vinfo) == HA_OK) {
        printf("Validation: valid=%d arch=%s quant=%s chat=%s size=%.2f GiB\n",
               vinfo.valid, vinfo.architecture, vinfo.quantization, vinfo.chat_family,
               vinfo.file_size_bytes / (1024.0 * 1024.0 * 1024.0));
    }

    HaMemoryAssessment massess;
    if (ha_model_assess_memory(rt, model_path, 2048u, &massess) == HA_OK) {
        printf("Memory Assessment: %s\n", massess.summary);
    }

    printf("Loading model: %s\n", model_path);
    HaError err = HA_OK;
    HaModel model = ha_model_load(rt, model_path, &err);
    if (!model || err != HA_OK) {
        fprintf(stderr, "Failed to load model: %s\n", ha_error_string(err));
        ha_runtime_destroy(rt);
        return 1;
    }

    HaSessionOptions sopts;
    memset(&sopts, 0, sizeof(sopts));
    sopts.n_ctx = 2048u;
    sopts.backend_override = backend_override;
    sopts.allow_cpu_fallback = 1;

    HaSession session = ha_session_create_ex(model, &sopts, &err);
    if (!session || err != HA_OK) {
        fprintf(stderr, "Failed to create session: %s\n", ha_error_string(err));
        ha_model_unload(model);
        ha_runtime_destroy(rt);
        return 1;
    }

    HaInferParamsEx params;
    memset(&params, 0, sizeof(params));
    params.prompt = prompt;
    params.max_tokens = (max_tokens > 0) ? max_tokens : 24;
    params.temperature = 0.0f;
    params.top_p = 0.95f;
    params.top_k = 40;
    params.repeat_penalty = 1.0f;
    params.use_chat_template = 1;
    params.no_think = 1;
    params.collect_op_trace = 0;

    printf("Streaming inference:\n");
    HaResult res;
    err = ha_infer_stream_ex(session, &params, on_token_c, NULL, &res);
    printf("\n");
    if (err != HA_OK || res.error != HA_OK) {
        fprintf(stderr, "Inference error: %s (%s)\n",
                ha_error_string(res.error != HA_OK ? res.error : err),
                res.error_message ? res.error_message : "");
        ha_session_destroy(session);
        ha_model_unload(model);
        ha_runtime_destroy(rt);
        return 1;
    }

    printf("Tokens generated: %d (prompt=%d) | Speed: %.2f tok/s | Backend: %s (GPU=%s)\n",
           res.n_output_tokens, res.n_prompt_tokens, res.tokens_per_second,
           res.backend_used ? res.backend_used : "?", res.gpu_used ? "YES" : "NO");

    HaExecutionTelemetry tel;
    if (ha_session_last_telemetry(session, &tel, NULL, 0) == HA_OK) {
        printf("Telemetry: pipeline=%s gpu_hw=%.2f ms (prefill=%.2f ms decode=%.2f ms) "
               "host_sync=%.2f ms mmap_res=%.2f MiB driver_alloc=%.2f MiB fallbacks=%llu swap_delta=%.2f MiB\n",
               tel.pipeline_mode, tel.gpu_hardware_ms,
               tel.prefill_gpu_hardware_ms, tel.decode_gpu_hardware_ms,
               tel.host_sync_overhead_ms,
               tel.mapped_model_resident_bytes / (1024.0 * 1024.0),
               tel.metal_driver_allocated_bytes / (1024.0 * 1024.0),
               (unsigned long long)tel.fallback_count,
               tel.swap_delta_bytes / (1024.0 * 1024.0));
    }

    ha_session_destroy(session);
    ha_model_unload(model);
    ha_runtime_destroy(rt);
    return 0;
}
