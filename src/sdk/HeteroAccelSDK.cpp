// src/sdk/HeteroAccelSDK.cpp
// HeteroAccel Phase 24: Native Streaming and Intelligent Runtime Resource Management

#define _CRT_SECURE_NO_WARNINGS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "heteroaccel/heteroaccel.h"

#include "orchestration/EngineOrchestrator.h"
#include "orchestration/OrchestratorInit.h"
#include "orchestration/HardwareDetector.h"
#include "orchestration/HydroXLEngineAdapter.h"
#include "orchestration/MemoryEstimator.h"
#include "orchestration/PerfProfile.h"
#include "hydroxl/HydroXLModel.h"
#include "hydroxl/HydroXLTokenizer.h"
#include "hydroxl/GGUFLoader.h"
#include "collaboration/CollaborativeExecutionOrchestrator.h"
#include "compat/ModelValidator.h"
#include "generation/GenerationBudget.h"
#include "generation/PromptTemplates.h"
#include "hardware/MemoryTelemetry.h"
#include "hydroxl/MetalExecutionTelemetry.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

// Internal implementation structures backing opaque C handles

struct BackendEntry {
    std::string id;
    int available = 0;
    int requires_vulkan = 0;
    int requires_cuda = 0;
};

struct HaRuntime_ {
    agr::orchestration::HardwareDetector* hw = nullptr;
    agr::orchestration::EngineOrchestrator* orch = nullptr;
    std::vector<BackendEntry> backends;
    agr::orchestration::PerfProfile perf_profile;
    std::string perf_profile_path;
    std::mutex perf_mutex;
};

struct HaModel_ {
    HaRuntime rt = nullptr;
    std::string path;
    std::string arch;
    uint32_t context_length = 0;
    uint32_t vocab_size = 0;
    size_t model_size_bytes = 0;
    int quant_type = 12; // default GGML_TYPE_Q4_K
    std::unique_ptr<agr::hydroxl::HydroXLTokenizer> tokenizer;

    // Hyperparameters for memory estimation & profiling
    uint32_t n_layers = 0;
    uint32_t n_embd = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t n_ff = 0;
    std::string model_hash;
    mutable std::string last_notes;
};

struct HaSession_ {
    std::mutex mutex;
    HaModel model = nullptr;
    std::shared_ptr<agr::orchestration::IInferenceEngine> engine;
    std::atomic<bool> cancelled{false};

    // Output memory buffers owned by session (valid until next call or destroy)
    std::string last_output_text;
    std::vector<int> last_output_token_ids;
    std::string last_backend_used;
    std::string last_error_message;
    std::string last_telemetry_report;
    std::string last_query_category;
    agr::hydroxl::ExecutionTransparencyReport last_transparency;
    std::string last_transparency_json;
    agr::collaboration::CollaborativeExecutionOrchestrator collab_orch;
};

// ---------------------------------------------------------------------------
// Runtime Lifecycle
// ---------------------------------------------------------------------------

HaRuntime ha_runtime_create(void) {
    try {
        auto* rt = new HaRuntime_();
        rt->hw = &agr::orchestration::HardwareDetector::instance();
        rt->hw->detect();

        rt->orch = &agr::orchestration::EngineOrchestrator::instance();
        agr::orchestration::register_default_backends(*rt->orch, *rt->hw);

        auto registered = rt->orch->backends();
        rt->backends.clear();
        rt->backends.reserve(registered.size());
        for (const auto& b : registered) {
            BackendEntry entry;
            entry.id = b.backend_id;
            entry.available = b.is_available(*rt->hw) ? 1 : 0;
            entry.requires_vulkan = b.requires_vulkan ? 1 : 0;
            entry.requires_cuda = b.requires_cuda ? 1 : 0;
            rt->backends.push_back(std::move(entry));
        }

        rt->perf_profile_path = agr::orchestration::PerfProfile::default_profile_path();
        rt->perf_profile = agr::orchestration::PerfProfile::load(rt->perf_profile_path);

        // Seed orchestrator benchmark history with known records from profile
        for (const auto& rec : rt->perf_profile.records()) {
            if (rec.tokens_per_second > 0.0f) {
                rt->orch->record_performance(rec.backend_id, rec.tokens_per_second, 0);
            }
        }

        return rt;
    } catch (...) {
        return nullptr;
    }
}

void ha_runtime_destroy(HaRuntime rt) {
    if (!rt) return;
    try {
        delete rt;
    } catch (...) {}
}

const char* ha_version_string(void) {
    return "0.36.0";
}

HaError ha_runtime_perf_reset(HaRuntime rt) {
    if (!rt) return HA_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> plk(rt->perf_mutex);
    rt->perf_profile.reset();
    rt->perf_profile.save(rt->perf_profile_path);
    return HA_OK;
}

HaError ha_runtime_perf_path(HaRuntime rt, char* buf, size_t buf_size) {
    if (!rt || !buf || buf_size == 0) return HA_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> plk(rt->perf_mutex);
    const auto& p = rt->perf_profile_path;
    if (p.size() >= buf_size) {
        std::strncpy(buf, p.c_str(), buf_size - 1);
        buf[buf_size - 1] = '\0';
    } else {
        std::strcpy(buf, p.c_str());
    }
    return HA_OK;
}

// ---------------------------------------------------------------------------
// Model Loading & Metadata
// ---------------------------------------------------------------------------

HaModel ha_model_load(HaRuntime rt, const char* path, HaError* err_out) {
    if (err_out) *err_out = HA_OK;

    if (!rt || !path || path[0] == '\0') {
        if (err_out) *err_out = HA_ERR_INVALID_ARG;
        return nullptr;
    }

    try {
        std::filesystem::path fs_path(path);
        if (!std::filesystem::exists(fs_path) || !std::filesystem::is_regular_file(fs_path)) {
            if (err_out) *err_out = HA_ERR_MODEL_LOAD;
            return nullptr;
        }

        agr::hydroxl::GGUFLoader loader;
        if (!loader.open(path)) {
            if (err_out) *err_out = HA_ERR_MODEL_LOAD;
            return nullptr;
        }

        std::string arch = loader.kvString("general.architecture", "qwen2");
        if (arch.empty()) arch = "qwen2";

        uint32_t ctx = loader.kvUInt32(arch + ".context_length", 0);
        if (ctx == 0) ctx = loader.kvUInt32("qwen2.context_length", 32768);

        uint32_t vocab = loader.kvUInt32("llm.vocab_size", 0);
        if (vocab == 0) vocab = loader.kvUInt32(arch + ".vocab_size", 0);
        if (vocab == 0) vocab = loader.kvUInt32("qwen2.vocab_size", 151936);

        auto tokenizer = std::make_unique<agr::hydroxl::HydroXLTokenizer>();
        if (tokenizer->loadFromGGUF(loader)) {
            if (vocab == 0 || vocab == 151936) {
                if (tokenizer->vocabSize() > 0) {
                    vocab = tokenizer->vocabSize();
                }
            }
        }

        int quant_type = 12; // default Q4_K
        for (const auto& t : loader.tensors()) {
            if (t.type != agr::hydroxl::GGMLType::UNKNOWN) {
                quant_type = static_cast<int>(t.type);
                break;
            }
        }

        uint32_t n_layers   = loader.kvUInt32(arch + ".block_count", 0);
        if (n_layers == 0) n_layers = loader.kvUInt32("qwen2.block_count", 24);

        uint32_t n_embd     = loader.kvUInt32(arch + ".embedding_length", 0);
        if (n_embd == 0) n_embd = loader.kvUInt32("qwen2.embedding_length", 896);

        uint32_t n_heads    = loader.kvUInt32(arch + ".attention.head_count", 0);
        if (n_heads == 0) n_heads = loader.kvUInt32("qwen2.attention.head_count", 14);

        uint32_t n_kv_heads = loader.kvUInt32(arch + ".attention.head_count_kv", 0);
        if (n_kv_heads == 0) n_kv_heads = loader.kvUInt32("qwen2.attention.head_count_kv", 2);

        uint32_t n_ff       = loader.kvUInt32(arch + ".feed_forward_length", 0);
        if (n_ff == 0 && arch == "qwen3moe") n_ff = loader.kvUInt32(arch + ".expert_feed_forward_length", 768);
        if (n_ff == 0) n_ff = loader.kvUInt32("qwen2.feed_forward_length", 4864);

        auto* model = new HaModel_();
        model->rt = rt;
        model->path = path;
        model->arch = arch;
        model->context_length = ctx;
        model->vocab_size = vocab;
        model->model_size_bytes = static_cast<size_t>(loader.fileSize());
        model->quant_type = quant_type;
        model->tokenizer = std::move(tokenizer);
        model->n_layers = n_layers;
        model->n_embd = n_embd;
        model->n_heads = n_heads;
        model->n_kv_heads = n_kv_heads;
        model->n_ff = n_ff;
        model->model_hash = agr::orchestration::PerfProfile::compute_model_hash(path);

        return model;
    } catch (const std::bad_alloc&) {
        if (err_out) *err_out = HA_ERR_OOM;
        return nullptr;
    } catch (...) {
        if (err_out) *err_out = HA_ERR_INTERNAL;
        return nullptr;
    }
}

void ha_model_unload(HaModel model) {
    if (!model) return;
    try {
        delete model;
    } catch (...) {}
}

const char* ha_model_arch(HaModel model) {
    if (!model) return "";
    return model->arch.c_str();
}

uint32_t ha_model_context_length(HaModel model) {
    if (!model) return 0;
    return model->context_length;
}

uint32_t ha_model_vocab_size(HaModel model) {
    if (!model) return 0;
    return model->vocab_size;
}

HaError ha_model_memory_estimate(HaModel model, uint32_t max_seq_len,
                                 HaMemoryEstimate* out) {
    if (!model || !out) return HA_ERR_INVALID_ARG;

    if (max_seq_len == 0) max_seq_len = 2048;

    auto est = agr::orchestration::MemoryEstimator::estimate(
        model->n_layers,
        model->n_embd,
        model->n_heads,
        model->n_kv_heads,
        model->n_ff,
        model->vocab_size,
        max_seq_len
    );

    model->last_notes = est.notes;

    out->weights_bytes = est.weights_bytes;
    out->kv_cache_bytes = est.kv_cache_bytes;
    out->activations_bytes = est.activations_bytes;
    out->overhead_bytes = est.overhead_bytes;
    out->total_estimated = est.total_estimated;
    out->unified_memory = est.unified_memory ? 1 : 0;
    out->notes = model->last_notes.c_str();

    return HA_OK;
}

// ---------------------------------------------------------------------------
// Inference Session
// ---------------------------------------------------------------------------

HaSession ha_session_create(HaModel model, HaError* err_out) {
    if (err_out) *err_out = HA_OK;

    if (!model || model->path.empty()) {
        if (err_out) *err_out = HA_ERR_INVALID_ARG;
        return nullptr;
    }

    try {
        agr::orchestration::EngineOrchestrator::SelectionRequest sel_req;
        sel_req.model_path = model->path;
        sel_req.model_arch = model->arch;
        sel_req.quant_type = model->quant_type;
        sel_req.model_size_bytes = model->model_size_bytes;
        sel_req.n_ctx = (model->context_length > 0) ? (std::min)(model->context_length, 2048u) : 512;
        sel_req.prefer_latency = false;
        sel_req.allow_cpu_fallback = true;
        sel_req.n_layers = model->n_layers;
        sel_req.n_embd = model->n_embd;
        sel_req.n_heads = model->n_heads;
        sel_req.n_kv_heads = model->n_kv_heads;
        sel_req.n_ff = model->n_ff;
        sel_req.vocab_size = model->vocab_size;

        auto& orch = agr::orchestration::EngineOrchestrator::instance();
        auto sel_res = orch.select_backend(sel_req);

        std::string create_err;
        auto engine = orch.create_engine(sel_res, sel_req, create_err);

        // Explicit fallback to CPU if orchestrator returned null
        if (!engine) {
            auto cpu_engine = std::make_shared<agr::orchestration::HydroXLCpuEngineAdapter>();
            std::string cpu_err;
            if (cpu_engine->initialize(model->path, cpu_err)) {
                engine = cpu_engine;
            } else {
                if (err_out) *err_out = HA_ERR_MODEL_LOAD;
                return nullptr;
            }
        }

        if (!engine || !engine->is_ready()) {
            if (err_out) *err_out = HA_ERR_NO_BACKEND;
            return nullptr;
        }

        auto* session = new HaSession_();
        session->model = model;
        session->engine = engine;
        session->last_backend_used = engine->backend_id();

        return session;
    } catch (const std::bad_alloc&) {
        if (err_out) *err_out = HA_ERR_OOM;
        return nullptr;
    } catch (...) {
        if (err_out) *err_out = HA_ERR_INTERNAL;
        return nullptr;
    }
}

void ha_session_destroy(HaSession session) {
    if (!session) return;
    try {
        if (session->engine) {
            session->engine->shutdown();
        }
        delete session;
    } catch (...) {}
}

HaError ha_session_cancel(HaSession session) {
    if (!session) return HA_ERR_INVALID_ARG;
    session->cancelled.store(true);
    return HA_OK;
}

HaError ha_infer_cancel(HaSession session) {
    return ha_session_cancel(session);
}

// ---------------------------------------------------------------------------
// Inference Execution
// ---------------------------------------------------------------------------

HaResult ha_infer(HaSession session, const HaInferParams* params) {
    HaResult res = {};
    res.error = HA_OK;
    res.error_message = "";
    res.output_text = const_cast<char*>("");
    res.output_token_ids = nullptr;
    res.n_output_tokens = 0;
    res.n_prompt_tokens = 0;
    res.tokens_per_second = 0.0f;
    res.gpu_used = 0;
    res.backend_used = "";

    if (!session || !params) {
        res.error = HA_ERR_INVALID_ARG;
        res.error_message = "Session or params pointer is NULL";
        return res;
    }

    std::lock_guard<std::mutex> lk(session->mutex);
    if (session->cancelled.exchange(false)) {
        session->last_error_message = "Operation cancelled before execution";
        res.error = HA_ERR_CANCELLED;
        res.error_message = session->last_error_message.c_str();
        return res;
    }

    if (!session->engine || !session->engine->is_ready()) {
        session->last_error_message = "Inference engine is not initialized or ready";
        res.error = HA_ERR_INFERENCE;
        res.error_message = session->last_error_message.c_str();
        return res;
    }

    try {
        agr::orchestration::InferenceRequest req;
        req.max_new_tokens = (params->max_new_tokens > 0)
                                 ? std::min(params->max_new_tokens, agr::generation::BudgetLimits::kMaxOutputTokens)
                                 : 16;
        req.temperature = params->temperature;
        req.top_p = (params->top_p > 0.0f) ? params->top_p : 0.95f;
        req.stream = false;
        req.cancel_flag = &session->cancelled;

        if (params->prompt && params->prompt[0] != '\0') {
            req.prompt = params->prompt;
        }
        if (params->token_ids && params->n_token_ids > 0) {
            req.prompt_token_ids.assign(params->token_ids, params->token_ids + params->n_token_ids);
        } else if (params->prompt && params->prompt[0] != '\0') {
            if (session->model && session->model->tokenizer && session->model->tokenizer->isLoaded()) {
                auto ids = session->model->tokenizer->encode(params->prompt, session->model->tokenizer->addsBos());
                req.prompt_token_ids.reserve(ids.size());
                for (auto id : ids) {
                    req.prompt_token_ids.push_back(static_cast<int>(id));
                }
            }
        }

        agr::orchestration::InferenceResult inf_res = session->engine->run(req);

        session->last_backend_used = inf_res.backend_used;
        if (!inf_res.success) {
            session->last_error_message = inf_res.error.empty() ? "Inference run failed" : inf_res.error;
            session->last_output_text.clear();
            session->last_output_token_ids.clear();

            res.error = HA_ERR_INFERENCE;
            res.error_message = session->last_error_message.c_str();
            res.backend_used = session->last_backend_used.c_str();
            res.gpu_used = inf_res.gpu_used ? 1 : 0;
            return res;
        }

        session->last_output_text = std::move(inf_res.output_text);
        session->last_output_token_ids = std::move(inf_res.output_token_ids);
        session->last_transparency = inf_res.transparency;
        session->last_error_message.clear();

        res.output_text = const_cast<char*>(session->last_output_text.c_str());
        res.output_token_ids = session->last_output_token_ids.empty() ? nullptr : session->last_output_token_ids.data();
        res.n_output_tokens = static_cast<int>(session->last_output_token_ids.size());
        res.n_prompt_tokens = inf_res.prompt_tokens;
        res.tokens_per_second = inf_res.tokens_per_second;
        res.gpu_used = inf_res.gpu_used ? 1 : 0;
        res.backend_used = session->last_backend_used.c_str();
        res.error = HA_OK;
        res.error_message = "";

        // Record performance measurement and save asynchronously
        if (session->model && session->model->rt && res.tokens_per_second > 0.0f) {
            auto* rt = session->model->rt;
            std::string b_id = session->last_backend_used;
            std::string m_hash = session->model->model_hash;
            uint32_t q_type = static_cast<uint32_t>(session->model->quant_type);
            uint32_t n_lay = session->model->n_layers;
            uint32_t n_emb = session->model->n_embd;
            float tps = res.tokens_per_second;

            {
                std::lock_guard<std::mutex> plk(rt->perf_mutex);
                rt->perf_profile.record(b_id, m_hash, q_type, n_lay, n_emb, tps);
            }

            auto profile_copy = rt->perf_profile;
            std::string save_path = rt->perf_profile_path;
            try {
                std::thread([profile_copy, save_path]() {
                    profile_copy.save(save_path);
                }).detach();
            } catch (...) {
                rt->perf_profile.save(save_path);
            }
        }

        return res;
    } catch (const std::bad_alloc&) {
        session->last_error_message = "Out of memory during inference";
        res.error = HA_ERR_OOM;
        res.error_message = session->last_error_message.c_str();
        return res;
    } catch (const std::exception& e) {
        session->last_error_message = e.what();
        res.error = HA_ERR_INTERNAL;
        res.error_message = session->last_error_message.c_str();
        return res;
    } catch (...) {
        session->last_error_message = "Unknown exception during inference";
        res.error = HA_ERR_INTERNAL;
        res.error_message = session->last_error_message.c_str();
        return res;
    }
}

HaError ha_infer_stream(HaSession session, const HaInferParams* params,
                        HaTokenCallback cb, void* user_data) {
    if (!session || !params || !cb) {
        return HA_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lk(session->mutex);
    if (session->cancelled.exchange(false)) {
        session->last_error_message = "Operation cancelled before execution";
        return HA_ERR_CANCELLED;
    }

    if (!session->engine || !session->engine->is_ready()) {
        session->last_error_message = "Inference engine is not initialized or ready";
        return HA_ERR_INFERENCE;
    }

    try {
        agr::orchestration::InferenceRequest req;
        req.max_new_tokens = (params->max_new_tokens > 0)
                                 ? std::min(params->max_new_tokens, agr::generation::BudgetLimits::kMaxOutputTokens)
                                 : 16;
        req.temperature = params->temperature;
        req.top_p = (params->top_p > 0.0f) ? params->top_p : 0.95f;
        req.stream = true;
        req.cancel_flag = &session->cancelled;

        if (params->prompt && params->prompt[0] != '\0') {
            req.prompt = params->prompt;
        }
        if (params->token_ids && params->n_token_ids > 0) {
            req.prompt_token_ids.assign(params->token_ids, params->token_ids + params->n_token_ids);
        } else if (params->prompt && params->prompt[0] != '\0') {
            if (session->model && session->model->tokenizer && session->model->tokenizer->isLoaded()) {
                auto ids = session->model->tokenizer->encode(params->prompt, session->model->tokenizer->addsBos());
                req.prompt_token_ids.reserve(ids.size());
                for (auto id : ids) {
                    req.prompt_token_ids.push_back(static_cast<int>(id));
                }
            }
        }

        // Native incremental token streaming
        if (session->engine->supports_streaming()) {
            agr::orchestration::InferenceResult inf_res;
            bool ok = session->engine->run_stream(req, [&](const std::string& text, int id) -> bool {
                if (session->cancelled.load()) {
                    return false;
                }
                int cancel = cb(text.c_str(), id, user_data);
                if (cancel != 0) {
                    session->cancelled.store(true);
                    return false;
                }
                return true;
            }, inf_res);

            session->last_backend_used = inf_res.backend_used;
            session->last_output_text = std::move(inf_res.output_text);
            session->last_output_token_ids = std::move(inf_res.output_token_ids);
            session->last_transparency = inf_res.transparency;

            // Record perf if available
            if (session->model && session->model->rt && inf_res.tokens_per_second > 0.0f) {
                auto* rt = session->model->rt;
                std::string b_id = session->last_backend_used;
                std::string m_hash = session->model->model_hash;
                uint32_t q_type = static_cast<uint32_t>(session->model->quant_type);
                uint32_t n_lay = session->model->n_layers;
                uint32_t n_emb = session->model->n_embd;
                float tps = inf_res.tokens_per_second;

                {
                    std::lock_guard<std::mutex> plk(rt->perf_mutex);
                    rt->perf_profile.record(b_id, m_hash, q_type, n_lay, n_emb, tps);
                }

                auto profile_copy = rt->perf_profile;
                std::string save_path = rt->perf_profile_path;
                try {
                    std::thread([profile_copy, save_path]() {
                        profile_copy.save(save_path);
                    }).detach();
                } catch (...) {
                    rt->perf_profile.save(save_path);
                }
            }

            if (session->cancelled.load()) {
                session->last_error_message = "Operation cancelled";
                return HA_ERR_CANCELLED;
            }

            if (!ok || !inf_res.success) {
                session->last_error_message = inf_res.error.empty() ? "Inference streaming failed" : inf_res.error;
                return HA_ERR_INFERENCE;
            }

            session->last_error_message.clear();
            return HA_OK;
        }

        // Fallback: post-hoc simulated streaming for engines that don't support native streaming
        agr::orchestration::InferenceResult inf_res = session->engine->run(req);
        session->last_backend_used = inf_res.backend_used;
        if (!inf_res.success) {
            session->last_error_message = inf_res.error.empty() ? "Inference run failed" : inf_res.error;
            return HA_ERR_INFERENCE;
        }

        session->last_output_text = std::move(inf_res.output_text);
        session->last_output_token_ids = std::move(inf_res.output_token_ids);
        session->last_transparency = inf_res.transparency;

        if (session->model && session->model->tokenizer && session->model->tokenizer->isLoaded()
            && !session->last_output_token_ids.empty()) {
            for (int tid : session->last_output_token_ids) {
                if (session->cancelled.load()) return HA_ERR_CANCELLED;
                std::string piece = session->model->tokenizer->decodeToken(static_cast<agr::hydroxl::TokenID>(tid));
                int cancel = cb(piece.c_str(), tid, user_data);
                if (cancel != 0) {
                    session->cancelled.store(true);
                    return HA_ERR_CANCELLED;
                }
            }
        } else {
            std::istringstream iss(session->last_output_text);
            std::string word;
            int idx = 0;
            while (iss >> word) {
                if (session->cancelled.load()) return HA_ERR_CANCELLED;
                int cancel = cb(word.c_str(), idx++, user_data);
                if (cancel != 0) {
                    session->cancelled.store(true);
                    return HA_ERR_CANCELLED;
                }
            }
        }

        return HA_OK;
    } catch (const std::bad_alloc&) {
        session->last_error_message = "Out of memory during streaming inference";
        return HA_ERR_OOM;
    } catch (const std::exception& e) {
        session->last_error_message = e.what();
        return HA_ERR_INTERNAL;
    } catch (...) {
        session->last_error_message = "Unknown exception during streaming inference";
        return HA_ERR_INTERNAL;
    }
}

// ---------------------------------------------------------------------------
// Backend Introspection & Error Strings
// ---------------------------------------------------------------------------

int ha_backend_count(HaRuntime rt) {
    if (!rt) return 0;
    return static_cast<int>(rt->backends.size());
}

HaError ha_backend_get(HaRuntime rt, int index, HaBackendInfo* info_out) {
    if (!rt || !info_out || index < 0 || index >= static_cast<int>(rt->backends.size())) {
        return HA_ERR_INVALID_ARG;
    }

    const auto& b = rt->backends[index];
    info_out->backend_id = b.id.c_str();
    info_out->available = b.available;
    info_out->requires_vulkan = b.requires_vulkan;
    info_out->requires_cuda = b.requires_cuda;
    return HA_OK;
}

const char* ha_error_string(HaError err) {
    switch (err) {
        case HA_OK:              return "Success";
        case HA_ERR_INVALID_ARG: return "Invalid argument";
        case HA_ERR_MODEL_LOAD:  return "Failed to load model";
        case HA_ERR_NO_BACKEND:  return "No suitable backend found";
        case HA_ERR_INFERENCE:   return "Inference execution failed";
        case HA_ERR_CANCELLED:   return "Operation cancelled";
        case HA_ERR_OOM:         return "Out of memory";
        case HA_ERR_UNSUPPORTED: return "Operation unsupported";
        case HA_ERR_INTERNAL:    return "Internal runtime error";
        default:                 return "Unknown error";
    }
}

HaError ha_collaborate_stream(HaSession session,
                              const HaCollaborateParams* params,
                              HaTokenCallback cb,
                              void* user_data,
                              HaCollaborateResult* result_out) {
    HaCollaborateResult local_res = {};
    local_res.error = HA_OK;
    local_res.error_message = "";

    if (!session || !params || !params->prompt || params->prompt[0] == '\0') {
        local_res.error = HA_ERR_INVALID_ARG;
        local_res.error_message = "Session or prompt is NULL or empty";
        if (result_out) *result_out = local_res;
        return HA_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lk(session->mutex);
    session->cancelled.store(false);

    try {
        agr::collaboration::CollaborativeRequest creq;
        if (session->model) {
            creq.model_path = session->model->path;
        }
        creq.prompt = params->prompt;
        creq.max_new_tokens_per_task = (params->max_new_tokens > 0) ? params->max_new_tokens : 0;
        creq.temperature = params->temperature;
        creq.top_p = (params->top_p > 0.0f) ? params->top_p : 0.95f;
        creq.max_ram_budget_bytes = params->max_ram_budget_bytes;
        creq.allow_parallel_waves = (params->allow_parallel_waves != 0);
        if (params->preferred_gpu_backend) {
            creq.preferred_gpu_backend = params->preferred_gpu_backend;
        }
        creq.cancel_flag = &session->cancelled;

        agr::collaboration::CollaborativeStreamCallback stream_cb = nullptr;
        if (cb) {
            stream_cb = [&](const std::string& chunk, int idx) -> bool {
                if (session->cancelled.load()) return false;
                int cancel = cb(chunk.c_str(), idx, user_data);
                if (cancel != 0) {
                    session->cancelled.store(true);
                    return false;
                }
                return true;
            };
        }

        agr::collaboration::CollaborativeResult cres =
            session->collab_orch.executeStreaming(creq, stream_cb);

        session->last_output_text = cres.unified_response;
        session->last_telemetry_report = cres.formatTelemetryReport();
        session->last_query_category = agr::collaboration::queryCategoryToString(cres.query_category);
        session->last_error_message = cres.error;

        local_res.unified_response = session->last_output_text.c_str();
        local_res.telemetry_report = session->last_telemetry_report.c_str();
        local_res.query_category = session->last_query_category.c_str();
        local_res.n_tasks_total = static_cast<int>(cres.tasks.size());
        int completed = 0;
        for (const auto& t : cres.tasks) {
            if (t.state == agr::collaboration::TaskState::COMPLETED && t.output.success) {
                ++completed;
            }
        }
        local_res.n_tasks_completed = completed;
        local_res.n_waves = static_cast<int>(cres.execution_waves.size());
        local_res.hydroxl_participated = cres.engineParticipated("hydroxl") ? 1 : 0;
        local_res.llamacpp_participated = cres.engineParticipated("llama.cpp") ? 1 : 0;
        local_res.colibri_participated = cres.engineParticipated("colibri") ? 1 : 0;
        local_res.memory_constrained_mode = cres.resource_telemetry.memory_constrained_mode ? 1 : 0;
        local_res.concurrent_wave_ran = cres.resource_telemetry.concurrent_wave_executed ? 1 : 0;
        local_res.conflicts_detected = cres.fusion.conflicts_detected;
        local_res.deduplicated_findings = cres.fusion.deduplicated_findings_count;
        local_res.overall_confidence = cres.fusion.overall_confidence;
        local_res.total_ms = cres.total_ms;

        if (!cres.success) {
            local_res.error = (cres.error.find("Cancel") != std::string::npos)
                                  ? HA_ERR_CANCELLED
                                  : HA_ERR_INFERENCE;
            local_res.error_message = session->last_error_message.c_str();
            if (result_out) *result_out = local_res;
            return local_res.error;
        }

        local_res.error = HA_OK;
        local_res.error_message = "";
        if (result_out) *result_out = local_res;
        return HA_OK;
    } catch (const std::bad_alloc&) {
        session->last_error_message = "Out of memory during collaborative inference";
        local_res.error = HA_ERR_OOM;
        local_res.error_message = session->last_error_message.c_str();
        if (result_out) *result_out = local_res;
        return HA_ERR_OOM;
    } catch (const std::exception& e) {
        session->last_error_message = e.what();
        local_res.error = HA_ERR_INTERNAL;
        local_res.error_message = session->last_error_message.c_str();
        if (result_out) *result_out = local_res;
        return HA_ERR_INTERNAL;
    } catch (...) {
        session->last_error_message = "Unknown error during collaborative inference";
        local_res.error = HA_ERR_INTERNAL;
        local_res.error_message = session->last_error_message.c_str();
        if (result_out) *result_out = local_res;
        return HA_ERR_INTERNAL;
    }
}

HaCollaborateResult ha_collaborate(HaSession session, const HaCollaborateParams* params) {
    HaCollaborateResult res = {};
    ha_collaborate_stream(session, params, nullptr, nullptr, &res);
    return res;
}

// ---------------------------------------------------------------------------
// Phase 38: Additive Hardware Capabilities, Telemetry, Validation & Ex APIs
// ---------------------------------------------------------------------------

namespace {

inline void copyCStr(char* dst, size_t dst_sz, const std::string& src) {
    if (!dst || dst_sz == 0) return;
    const size_t n = std::min(src.size(), dst_sz - 1);
    if (n > 0) std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

inline int pressureToInt(agr::SystemMemoryPressure p) {
    switch (p) {
        case agr::SystemMemoryPressure::WARNING:  return 1;
        case agr::SystemMemoryPressure::CRITICAL: return 2;
        default:                                  return 0;
    }
}

std::string formatPromptEx(const std::string& arch, const HaInferParamsEx* params,
                           bool& parse_special_out, std::vector<std::string>& extra_stops_out) {
    parse_special_out = false;
    std::string raw = (params && params->prompt) ? params->prompt : "";
    if (!params || !params->use_chat_template) return raw;

    const auto fam = agr::generation::familyForArchitecture(arch);
    if (fam == agr::generation::TemplateFamily::CHATML) {
        std::ostringstream oss;
        if (params->system_prompt && params->system_prompt[0] != '\0') {
            oss << "<|im_start|>system\n" << params->system_prompt << "<|im_end|>\n";
        }
        oss << "<|im_start|>user\n" << raw << "<|im_end|>\n<|im_start|>assistant\n";
        if (params->no_think) {
            oss << "<think>\n\n</think>\n\n";
        }
        parse_special_out = true;
        extra_stops_out.push_back("<|im_end|>");
        return oss.str();
    }
    return raw;
}

} // namespace

HaError ha_backend_get_capabilities(HaRuntime rt, int index, HaBackendCapabilities* out) {
    if (!rt || !out) return HA_ERR_INVALID_ARG;
    std::memset(out, 0, sizeof(*out));
    if (index < 0 || static_cast<size_t>(index) >= rt->backends.size()) {
        return HA_ERR_INVALID_ARG;
    }
    try {
        const auto& b = rt->backends[static_cast<size_t>(index)];
        copyCStr(out->id, sizeof(out->id), b.id);
        out->available = b.available;
        out->is_gpu = (b.id != "hydroxl_cpu") ? 1 : 0;
        out->supports_fp16 = 1;
        out->supports_quantized_mmap = (b.id == "hydroxl_metal" || b.id == "hydroxl_cpu" ||
                                        b.id == "metal" || b.id == "llamacpp_metal") ? 1 : 0;
        out->supports_op_trace = (b.id == "hydroxl_metal" || b.id == "metal" || b.id == "llamacpp_metal") ? 1 : 0;

        auto& hw = agr::orchestration::HardwareDetector::instance();
        hw.detect();

        if (b.id == "hydroxl_metal" || b.id == "metal" || b.id == "llamacpp_metal") {
            const auto* gpu = hw.best_metal_gpu();
            copyCStr(out->architecture, sizeof(out->architecture), "metal");
            out->supports_int4 = 1;
            if (gpu) {
                copyCStr(out->name, sizeof(out->name), gpu->name);
                out->unified_memory = gpu->is_unified_memory ? 1 : 0;
                out->total_memory_bytes = gpu->system_ram_bytes > 0 ? gpu->system_ram_bytes : gpu->vram_bytes;
                out->recommended_max_working_set_bytes = gpu->vram_bytes;
                out->compute_units = static_cast<int>(gpu->compute_units);
            } else {
                copyCStr(out->name, sizeof(out->name), "Apple Metal GPU");
            }
        } else if (b.id == "vulkan" || b.id == "hydroxl_vulkan") {
            const auto* gpu = hw.best_vulkan_gpu();
            copyCStr(out->architecture, sizeof(out->architecture), "vulkan");
            out->supports_int4 = 0;
            if (gpu) {
                copyCStr(out->name, sizeof(out->name), gpu->vulkan_device_name.empty() ? gpu->name : gpu->vulkan_device_name);
                out->unified_memory = gpu->is_unified_memory ? 1 : 0;
                out->total_memory_bytes = gpu->vram_bytes;
                out->recommended_max_working_set_bytes = gpu->vram_bytes;
                out->compute_units = static_cast<int>(gpu->compute_units);
            } else {
                copyCStr(out->name, sizeof(out->name), "Vulkan Compute GPU");
            }
        } else if (b.id == "cuda") {
            const auto* gpu = hw.best_cuda_gpu();
            copyCStr(out->architecture, sizeof(out->architecture), "cuda");
            out->supports_int4 = 1;
            if (gpu) {
                copyCStr(out->name, sizeof(out->name), gpu->name);
                out->unified_memory = gpu->is_unified_memory ? 1 : 0;
                out->total_memory_bytes = gpu->cuda_total_bytes > 0 ? gpu->cuda_total_bytes : gpu->vram_bytes;
                out->recommended_max_working_set_bytes = out->total_memory_bytes;
                out->compute_units = static_cast<int>(gpu->compute_units);
            } else {
                copyCStr(out->name, sizeof(out->name), "NVIDIA CUDA GPU");
            }
        } else {
            copyCStr(out->architecture, sizeof(out->architecture), "cpu");
            copyCStr(out->name, sizeof(out->name), "Host CPU (HydroXL / llama.cpp)");
            out->supports_int4 = 1;
            out->unified_memory = 1;
            const auto sys = agr::MemoryTelemetry::captureSystem();
            out->total_memory_bytes = sys.total_physical_bytes;
            out->recommended_max_working_set_bytes = sys.available_reclaimable_bytes;
            out->compute_units = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
        }
        return HA_OK;
    } catch (...) {
        return HA_ERR_INTERNAL;
    }
}

HaError ha_system_memory_query(HaSystemMemoryInfo* out) {
    if (!out) return HA_ERR_INVALID_ARG;
    std::memset(out, 0, sizeof(*out));
    try {
        const auto sys = agr::MemoryTelemetry::captureSystem();
        const auto proc = agr::MemoryTelemetry::captureProcess();
        out->total_physical_bytes = sys.total_physical_bytes;
        out->available_reclaimable_bytes = sys.available_reclaimable_bytes;
        out->free_bytes = sys.free_bytes;
        out->swap_total_bytes = sys.swap_total_bytes;
        out->swap_used_bytes = sys.swap_used_bytes;
        out->process_rss_bytes = proc.resident_rss_bytes;
        out->process_peak_rss_bytes = proc.peak_resident_rss_bytes;
        out->process_phys_footprint_bytes = proc.phys_footprint_bytes;
        out->pressure_level = pressureToInt(sys.pressure);
        return HA_OK;
    } catch (...) {
        return HA_ERR_INTERNAL;
    }
}

HaError ha_model_validate_path(const char* path, int use_hydroxl, HaValidationInfo* out) {
    if (!path || path[0] == '\0' || !out) return HA_ERR_INVALID_ARG;
    std::memset(out, 0, sizeof(*out));
    try {
        auto rep = agr::compat::validateModelFile(path);
        const std::string engine_key = use_hydroxl ? "hydroxl_metal" : "llamacpp";
        out->valid = rep.hasErrors() ? 0 : 1;
        out->hydroxl_supported = (rep.usableBy("hydroxl_metal") || rep.usableBy("hydroxl_cpu")) ? 1 : 0;
        out->llamacpp_supported = rep.usableBy("llamacpp") ? 1 : 0;
        copyCStr(out->architecture, sizeof(out->architecture), rep.info.architecture);
        copyCStr(out->chat_family, sizeof(out->chat_family), rep.info.chat_family);
        std::string dominant_q;
        uint32_t dominant_cnt = 0;
        for (const auto& kv : rep.info.quant_histogram) {
            if (kv.second >= dominant_cnt && kv.first != "F32") {
                dominant_cnt = kv.second;
                dominant_q = kv.first;
            }
        }
        if (dominant_q.empty() && !rep.info.quant_histogram.empty()) {
            dominant_q = rep.info.quant_histogram.begin()->first;
        }
        copyCStr(out->quantization, sizeof(out->quantization), dominant_q);
        out->file_size_bytes = rep.info.file_size_bytes;
        out->estimated_hydroxl_bytes = rep.estimated_hydroxl_bytes;
        out->estimated_llamacpp_bytes = rep.estimated_llamacpp_bytes;
        const auto* first_err = rep.firstError(use_hydroxl ? "hydroxl" : "llamacpp");
        if (first_err) {
            copyCStr(out->error_summary, sizeof(out->error_summary),
                     "[" + first_err->code + "] " + first_err->message);
        } else {
            const auto* v = rep.verdict(engine_key);
            if (v && !v->usable && !v->reason.empty()) {
                copyCStr(out->error_summary, sizeof(out->error_summary), v->reason);
            }
        }
        return HA_OK;
    } catch (...) {
        return HA_ERR_INTERNAL;
    }
}

HaError ha_model_assess_memory(HaRuntime /*rt*/, const char* path, uint32_t n_ctx, HaMemoryAssessment* out) {
    if (!path || path[0] == '\0' || !out) return HA_ERR_INVALID_ARG;
    std::memset(out, 0, sizeof(*out));
    try {
        auto rep = agr::compat::validateModelFile(path);
        if (rep.info.file_size_bytes == 0) {
            copyCStr(out->summary, sizeof(out->summary), "Model file invalid or unreadable");
            return HA_ERR_MODEL_LOAD;
        }
        const uint32_t ctx = (n_ctx > 0) ? n_ctx : 2048u;
        const uint32_t hd = (rep.info.n_heads > 0 && rep.info.n_embd >= rep.info.n_heads)
                                ? (rep.info.n_embd / rep.info.n_heads) : 128u;
        const uint64_t kv_bytes = 2ULL * std::max(1u, rep.info.n_layers) *
                                  std::max(1u, rep.info.n_kv_heads) * ctx * hd * sizeof(uint16_t);
        auto& hw = agr::orchestration::HardwareDetector::instance();
        hw.detect();
        const auto* mtl = hw.best_metal_gpu();

        agr::ModelMemoryInputs minp;
        minp.file_size_bytes = rep.info.file_size_bytes;
        minp.quantized_mmap_virtual_bytes = rep.info.file_size_bytes;
        minp.uploaded_f32_bytes = std::max<uint64_t>(4ULL << 20, rep.info.n_layers * rep.info.n_embd * 16ULL);
        minp.kv_cache_bytes = kv_bytes;
        minp.scratch_bytes = 96ULL << 20;
        minp.active_weights_per_token_bytes =
            (rep.info.architecture.find("moe") != std::string::npos)
                ? std::max<uint64_t>(rep.info.file_size_bytes / 6ULL, 256ULL << 20)
                : rep.info.file_size_bytes;
        minp.gpu_recommended_working_set_bytes = mtl ? mtl->vram_bytes : 0ULL;
        minp.unified_memory = mtl ? mtl->is_unified_memory : true;

        const auto f = agr::MemoryTelemetry::assessFeasibility(minp);
        out->file_size_bytes = f.file_size_bytes;
        out->quantized_mmap_virtual_bytes = f.quantized_mmap_virtual_bytes;
        out->kv_cache_bytes = f.kv_cache_bytes;
        out->scratch_bytes = f.scratch_bytes;
        out->active_weights_per_token_bytes = f.active_weights_per_token_bytes;
        out->minimum_execution_bytes = f.minimum_execution_bytes;
        out->full_residency_working_set_bytes = f.full_residency_working_set_bytes;
        out->host_available_bytes = f.host_available_bytes;
        out->gpu_recommended_working_set_bytes = f.gpu_recommended_working_set_bytes;
        out->loadable = f.loadable ? 1 : 0;
        out->execution_feasible = f.execution_feasible ? 1 : 0;
        out->full_residency_feasible = f.full_residency_feasible ? 1 : 0;
        out->performance_feasible = f.performance_feasible ? 1 : 0;
        out->recommended_prefill_batch = f.recommended_prefill_batch;
        out->pressure_level = pressureToInt(f.pressure);
        copyCStr(out->summary, sizeof(out->summary), f.summary);
        return HA_OK;
    } catch (...) {
        return HA_ERR_INTERNAL;
    }
}

HaSession ha_session_create_ex(HaModel model, const HaSessionOptions* opts, HaError* err_out) {
    if (err_out) *err_out = HA_OK;
    if (!model || model->path.empty()) {
        if (err_out) *err_out = HA_ERR_INVALID_ARG;
        return nullptr;
    }
    try {
        agr::orchestration::EngineOrchestrator::SelectionRequest sel_req;
        sel_req.model_path = model->path;
        sel_req.model_arch = model->arch;
        sel_req.quant_type = model->quant_type;
        sel_req.model_size_bytes = model->model_size_bytes;
        const uint32_t req_ctx = (opts && opts->n_ctx > 0)
                                     ? opts->n_ctx
                                     : ((model->context_length > 0) ? (std::min)(model->context_length, 2048u) : 512u);
        sel_req.n_ctx = req_ctx;
        sel_req.context_size_override = static_cast<int>(req_ctx);
        sel_req.prefer_latency = false;
        sel_req.allow_cpu_fallback = opts ? (opts->allow_cpu_fallback != 0) : true;
        if (opts && opts->backend_override && opts->backend_override[0] != '\0') {
            std::string b = opts->backend_override;
            if (b == "cpu") b = "hydroxl_cpu";
            else if (b == "vulkan") b = "hydroxl_vulkan";
            sel_req.forced_backend = b;
        }
        sel_req.n_layers = model->n_layers;
        sel_req.n_embd = model->n_embd;
        sel_req.n_heads = model->n_heads;
        sel_req.n_kv_heads = model->n_kv_heads;
        sel_req.n_ff = model->n_ff;
        sel_req.vocab_size = model->vocab_size;

        auto& orch = agr::orchestration::EngineOrchestrator::instance();
        auto sel_res = orch.select_backend(sel_req);

        std::string create_err;
        auto engine = orch.create_engine(sel_res, sel_req, create_err);
        if (!engine && sel_req.allow_cpu_fallback) {
            auto cpu_engine = std::make_shared<agr::orchestration::HydroXLCpuEngineAdapter>();
            std::string cpu_err;
            if (cpu_engine->initialize(model->path, cpu_err)) {
                engine = cpu_engine;
            }
        }
        if (!engine || !engine->is_ready()) {
            if (err_out) *err_out = HA_ERR_NO_BACKEND;
            return nullptr;
        }

        auto* session = new HaSession_();
        session->model = model;
        session->engine = engine;
        session->last_backend_used = engine->backend_id();
        return session;
    } catch (const std::bad_alloc&) {
        if (err_out) *err_out = HA_ERR_OOM;
        return nullptr;
    } catch (...) {
        if (err_out) *err_out = HA_ERR_INTERNAL;
        return nullptr;
    }
}

HaError ha_infer_stream_ex(HaSession session,
                           const HaInferParamsEx* params,
                           HaTokenCallback cb,
                           void* user_data,
                           HaResult* result_out) {
    HaResult local_res = {};
    local_res.error = HA_OK;
    if (!session || !session->engine || !params || !params->prompt) {
        local_res.error = HA_ERR_INVALID_ARG;
        local_res.error_message = "Invalid session or parameters";
        if (result_out) *result_out = local_res;
        return HA_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lock(session->mutex);
    session->cancelled.store(false);

    try {
        agr::orchestration::InferenceRequest req;
        bool parse_special = false;
        std::vector<std::string> extra_stops;
        const std::string arch = session->model ? session->model->arch : "";
        req.prompt = formatPromptEx(arch, params, parse_special, extra_stops);
        req.max_new_tokens = params->max_tokens > 0 ? params->max_tokens : 64;
        req.temperature = params->temperature;
        req.top_p = params->top_p > 0.0f ? params->top_p : 0.95f;
        req.repeat_penalty = params->repeat_penalty > 0.0f ? params->repeat_penalty : 1.0f;
        req.parse_special = parse_special;
        req.stop_sequences = std::move(extra_stops);
        req.stream = (cb != nullptr);
        req.cancel_flag = &session->cancelled;
        req.collect_op_trace = (params->collect_op_trace != 0);

        agr::orchestration::InferenceResult inf_res;
        bool ok = false;
        if (cb && session->engine->supports_streaming()) {
            ok = session->engine->run_stream(req, [session, cb, user_data](const std::string& tok, int tid) -> bool {
                if (session->cancelled.load()) return false;
                return cb(tok.c_str(), tid, user_data) == 0;
            }, inf_res);
        } else {
            inf_res = session->engine->run(req);
            ok = inf_res.success;
            if (ok && cb && !inf_res.output_text.empty()) {
                cb(inf_res.output_text.c_str(),
                   inf_res.output_token_ids.empty() ? 0 : inf_res.output_token_ids[0],
                   user_data);
            }
        }

        session->last_backend_used = inf_res.backend_used;
        session->last_transparency = inf_res.transparency;
        if (!ok || !inf_res.success) {
            session->last_error_message = inf_res.error.empty() ? "Inference failed" : inf_res.error;
            session->last_output_text.clear();
            session->last_output_token_ids.clear();
            local_res.error = HA_ERR_INFERENCE;
            local_res.error_message = session->last_error_message.c_str();
            local_res.backend_used = session->last_backend_used.c_str();
            local_res.gpu_used = inf_res.gpu_used ? 1 : 0;
            if (result_out) *result_out = local_res;
            return HA_ERR_INFERENCE;
        }

        session->last_output_text = std::move(inf_res.output_text);
        session->last_output_token_ids = std::move(inf_res.output_token_ids);
        session->last_error_message.clear();

        local_res.output_text = const_cast<char*>(session->last_output_text.c_str());
        local_res.output_token_ids = session->last_output_token_ids.empty() ? nullptr : session->last_output_token_ids.data();
        local_res.n_output_tokens = static_cast<int>(session->last_output_token_ids.size());
        local_res.n_prompt_tokens = inf_res.prompt_tokens;
        local_res.tokens_per_second = inf_res.tokens_per_second;
        local_res.gpu_used = inf_res.gpu_used ? 1 : 0;
        local_res.backend_used = session->last_backend_used.c_str();
        local_res.error = HA_OK;
        local_res.error_message = "";
        if (result_out) *result_out = local_res;
        return HA_OK;
    } catch (const std::bad_alloc&) {
        session->last_error_message = "Out of memory during inference";
        local_res.error = HA_ERR_OOM;
        local_res.error_message = session->last_error_message.c_str();
        if (result_out) *result_out = local_res;
        return HA_ERR_OOM;
    } catch (const std::exception& e) {
        session->last_error_message = e.what();
        local_res.error = HA_ERR_INTERNAL;
        local_res.error_message = session->last_error_message.c_str();
        if (result_out) *result_out = local_res;
        return HA_ERR_INTERNAL;
    } catch (...) {
        session->last_error_message = "Unknown error during inference";
        local_res.error = HA_ERR_INTERNAL;
        local_res.error_message = session->last_error_message.c_str();
        if (result_out) *result_out = local_res;
        return HA_ERR_INTERNAL;
    }
}

HaResult ha_infer_ex(HaSession session, const HaInferParamsEx* params) {
    HaResult res = {};
    ha_infer_stream_ex(session, params, nullptr, nullptr, &res);
    return res;
}

HaError ha_session_last_telemetry(HaSession session,
                                  HaExecutionTelemetry* out,
                                  char* json_buf,
                                  size_t json_buf_size) {
    if (!session) return HA_ERR_INVALID_ARG;
    try {
        const auto& tr = session->last_transparency;
        if (out) {
            std::memset(out, 0, sizeof(*out));
            copyCStr(out->pipeline_mode, sizeof(out->pipeline_mode), tr.pipeline_mode);
            copyCStr(out->actual_backend, sizeof(out->actual_backend), session->last_backend_used);
            out->prefill_batched = tr.prefill_batched ? 1 : 0;
            out->prefill_batch_size_used = tr.prefill_batch_size_used;
            out->zero_copy_mmap = tr.metal_memory.zero_copy_mmap ? 1 : 0;
            out->residency_set_pinned = tr.metal_memory.residency_set_pinned ? 1 : 0;
            out->command_buffers_submitted = tr.command_buffers_submitted;
            out->gpu_kernel_dispatches = tr.gpu_kernel_dispatches;
            out->gpu_op_calls = tr.gpu_op_calls;
            out->cpu_op_calls = tr.cpu_op_calls;
            out->fallback_count = tr.fallback_count;
            out->gpu_hardware_ms = tr.gpu_hardware_ms;
            out->prefill_gpu_hardware_ms = tr.prefill_gpu_hardware_ms;
            out->decode_gpu_hardware_ms = tr.decode_gpu_hardware_ms;
            out->host_sync_overhead_ms = tr.host_encode_and_sync_overhead_ms;
            out->cpu_tokenize_ms = tr.cpu_tokenize_ms;
            out->cpu_sampling_detok_ms = tr.cpu_sampling_detok_ms;
            out->mapped_model_virtual_bytes = tr.metal_memory.mapped_model_virtual_bytes;
            out->mapped_model_resident_bytes = tr.metal_memory.mapped_model_resident_bytes;
            out->kv_cache_allocated_bytes = tr.metal_memory.kv_cache_allocated_bytes;
            out->scratch_allocated_bytes = tr.metal_memory.scratch_allocated_bytes;
            out->metal_driver_allocated_bytes = tr.metal_memory.metal_driver_allocated_bytes;
            out->process_rss_bytes = tr.proc_mem_after.resident_rss_bytes;
            out->process_phys_footprint_bytes = tr.proc_mem_after.phys_footprint_bytes;
            out->swap_delta_bytes = (tr.sys_mem_after.swap_used_bytes > tr.sys_mem_before.swap_used_bytes)
                                        ? (tr.sys_mem_after.swap_used_bytes - tr.sys_mem_before.swap_used_bytes)
                                        : 0ULL;
            out->pressure_after = pressureToInt(tr.sys_mem_after.pressure);
        }
        if (json_buf && json_buf_size > 0) {
            session->last_transparency_json = tr.toJson();
            copyCStr(json_buf, json_buf_size, session->last_transparency_json);
        }
        return HA_OK;
    } catch (...) {
        return HA_ERR_INTERNAL;
    }
}
