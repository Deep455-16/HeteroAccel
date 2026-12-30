// src/hydroxl/HydroXLDebugTrace.cpp
// Phase 39.1: Implementation of optional HydroXL numerical stage tracing.

#include "hydroxl/HydroXLDebugTrace.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>

namespace agr {
namespace hydroxl {

namespace {

std::string jsonEscape(const std::string& s) {
    std::ostringstream o;
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o << "\\\""; break;
            case '\\': o << "\\\\"; break;
            case '\n': o << "\\n"; break;
            case '\r': o << "\\r"; break;
            case '\t': o << "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    o << buf;
                } else {
                    o << static_cast<char>(c);
                }
        }
    }
    return o.str();
}

std::string formatFloatJson(double v) {
    if (std::isnan(v)) return "null";
    if (std::isinf(v)) return "null";
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.7g", v);
    return std::string(buf);
}

} // namespace

void HydroXLDebugTrace::clear() {
    input_token_ids.clear();
    stages.clear();
    selected_next_token = 0;
    has_selected_next_token = false;
}

bool HydroXLDebugTrace::shouldTraceLayer(uint32_t layer_idx, uint32_t n_layers) const noexcept {
    if (!enabled) return false;
    if (trace_all_layers) return true;
    if (!traced_layers.empty()) {
        for (uint32_t l : traced_layers) {
            if (l == layer_idx) return true;
        }
        return false;
    }
    if (n_layers == 0) return false;
    const uint32_t mid = n_layers / 2u;
    const uint32_t last = n_layers - 1u;
    return layer_idx == 0u || layer_idx == mid || layer_idx == last;
}

void HydroXLDebugTrace::recordInputTokens(const uint32_t* tokens, uint32_t count) {
    if (!enabled || !tokens || count == 0) return;
    input_token_ids.assign(tokens, tokens + count);
    stages.push_back(summarizeIntTokens("input_tokens", tokens, count));
}

void HydroXLDebugTrace::recordFloatStage(const std::string& stage_name,
                                         int32_t layer,
                                         uint32_t pos,
                                         const std::string& tensor_name,
                                         const std::vector<uint32_t>& dims,
                                         const float* data,
                                         size_t count,
                                         bool capture_top_k) {
    if (!enabled || !data || count == 0) return;
    stages.push_back(summarizeFloatTensor(stage_name, layer, pos, tensor_name, dims,
                                          data, count, max_head_values,
                                          capture_top_k ? top_k_count : 0u));
}

void HydroXLDebugTrace::recordExpertSelection(int32_t layer,
                                              uint32_t pos,
                                              const uint32_t* expert_ids,
                                              const float* expert_weights,
                                              uint32_t k_used) {
    if (!enabled || !expert_ids || !expert_weights || k_used == 0) return;
    StageTensorSummary s;
    s.stage_name = "moe_topk_experts";
    s.layer = layer;
    s.pos = pos;
    s.tensor_name = "blk." + std::to_string(layer) + ".moe_topk";
    s.dims = {k_used};
    s.dtype = "U32+F32";
    s.count = k_used;
    double sum = 0.0;
    double sum_sq = 0.0;
    float mn = std::numeric_limits<float>::infinity();
    float mx = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0; i < k_used; ++i) {
        const float w = expert_weights[i];
        s.top_k.push_back({expert_ids[i], w});
        if (std::isnan(w)) { ++s.nan_count; continue; }
        if (std::isinf(w)) { ++s.inf_count; continue; }
        if (w < mn) mn = w;
        if (w > mx) mx = w;
        sum += w;
        sum_sq += static_cast<double>(w) * static_cast<double>(w);
    }
    if (k_used > s.nan_count + s.inf_count) {
        const double valid = static_cast<double>(k_used - s.nan_count - s.inf_count);
        s.min_val = mn;
        s.max_val = mx;
        s.mean = sum / valid;
        const double var = std::max(0.0, (sum_sq / valid) - s.mean * s.mean);
        s.stddev = std::sqrt(var);
        s.l2_norm = std::sqrt(sum_sq);
    }
    stages.push_back(std::move(s));
}

void HydroXLDebugTrace::recordSelectedToken(uint32_t token_id, float logit_value, uint32_t pos) {
    if (!enabled) return;
    selected_next_token = token_id;
    has_selected_next_token = true;
    StageTensorSummary s;
    s.stage_name = "selected_token";
    s.layer = -1;
    s.pos = pos;
    s.tensor_name = "next_token_id";
    s.dims = {1};
    s.dtype = "U32";
    s.count = 1;
    s.min_val = logit_value;
    s.max_val = logit_value;
    s.mean = logit_value;
    s.top_k.push_back({token_id, logit_value});
    stages.push_back(std::move(s));
}

StageTensorSummary HydroXLDebugTrace::summarizeFloatTensor(const std::string& stage_name,
                                                           int32_t layer,
                                                           uint32_t pos,
                                                           const std::string& tensor_name,
                                                           const std::vector<uint32_t>& dims,
                                                           const float* data,
                                                           size_t count,
                                                           uint32_t max_head,
                                                           uint32_t top_k) {
    StageTensorSummary s;
    s.stage_name = stage_name;
    s.layer = layer;
    s.pos = pos;
    s.tensor_name = tensor_name;
    s.dims = dims;
    s.dtype = "F32";
    s.count = static_cast<uint64_t>(count);

    if (!data || count == 0) return s;

    float mn = std::numeric_limits<float>::infinity();
    float mx = -std::numeric_limits<float>::infinity();
    double sum = 0.0;
    double sum_sq = 0.0;
    uint64_t valid = 0;

    for (size_t i = 0; i < count; ++i) {
        const float v = data[i];
        if (std::isnan(v)) {
            ++s.nan_count;
            continue;
        }
        if (std::isinf(v)) {
            ++s.inf_count;
            continue;
        }
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        const double dv = static_cast<double>(v);
        sum += dv;
        sum_sq += dv * dv;
        ++valid;
    }

    if (valid > 0) {
        s.min_val = mn;
        s.max_val = mx;
        s.mean = sum / static_cast<double>(valid);
        const double var = std::max(0.0, (sum_sq / static_cast<double>(valid)) - s.mean * s.mean);
        s.stddev = std::sqrt(var);
        s.l2_norm = std::sqrt(sum_sq);
    }

    const size_t nh = std::min<size_t>(count, max_head);
    s.head_values.assign(data, data + nh);

    if (top_k > 0) {
        const size_t k = std::min<size_t>(count, top_k);
        std::vector<TopKEntry> top;
        top.reserve(k);
        for (size_t i = 0; i < count; ++i) {
            const float v = data[i];
            if (std::isnan(v)) continue;
            if (top.size() < k) {
                top.push_back({static_cast<uint32_t>(i), v});
                if (top.size() == k) {
                    std::sort(top.begin(), top.end(), [](const TopKEntry& a, const TopKEntry& b) {
                        if (a.value != b.value) return a.value > b.value;
                        return a.index < b.index;
                    });
                }
            } else if (v > top.back().value ||
                       (v == top.back().value && static_cast<uint32_t>(i) < top.back().index)) {
                top.back() = {static_cast<uint32_t>(i), v};
                for (size_t j = k - 1; j > 0; --j) {
                    if (top[j].value > top[j - 1].value ||
                        (top[j].value == top[j - 1].value && top[j].index < top[j - 1].index)) {
                        std::swap(top[j], top[j - 1]);
                    } else {
                        break;
                    }
                }
            }
        }
        if (top.size() < k) {
            std::sort(top.begin(), top.end(), [](const TopKEntry& a, const TopKEntry& b) {
                if (a.value != b.value) return a.value > b.value;
                return a.index < b.index;
            });
        }
        s.top_k = std::move(top);
    }

    return s;
}

StageTensorSummary HydroXLDebugTrace::summarizeIntTokens(const std::string& stage_name,
                                                         const uint32_t* tokens,
                                                         uint32_t count) {
    StageTensorSummary s;
    s.stage_name = stage_name;
    s.layer = -1;
    s.pos = 0;
    s.tensor_name = stage_name;
    s.dims = {count};
    s.dtype = "I32";
    s.count = count;
    if (!tokens || count == 0) return s;

    uint32_t mn = tokens[0];
    uint32_t mx = tokens[0];
    double sum = 0.0;
    for (uint32_t i = 0; i < count; ++i) {
        mn = std::min(mn, tokens[i]);
        mx = std::max(mx, tokens[i]);
        sum += static_cast<double>(tokens[i]);
        if (i < 16u) s.top_k.push_back({i, static_cast<float>(tokens[i])});
    }
    s.min_val = static_cast<float>(mn);
    s.max_val = static_cast<float>(mx);
    s.mean = sum / static_cast<double>(count);
    return s;
}

TensorDiffMetrics HydroXLDebugTrace::compareFloatTensors(const float* actual,
                                                         const float* reference,
                                                         size_t n) {
    TensorDiffMetrics m;
    m.count = static_cast<uint64_t>(n);
    if (!actual || !reference || n == 0) return m;

    double sum_abs = 0.0;
    double sum_sq_diff = 0.0;
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    uint64_t valid = 0;

    for (size_t i = 0; i < n; ++i) {
        const float a = actual[i];
        const float b = reference[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            ++m.nan_or_inf_count;
            continue;
        }
        const double da = static_cast<double>(a);
        const double db = static_cast<double>(b);
        const double d = std::fabs(da - db);
        if (d > m.max_abs_diff) {
            m.max_abs_diff = d;
            m.max_diff_index = static_cast<uint32_t>(i);
        }
        const double rel = d / std::max(std::fabs(db), 1e-6);
        if (rel > m.max_rel_error) m.max_rel_error = rel;
        sum_abs += d;
        sum_sq_diff += d * d;
        dot += da * db;
        na += da * da;
        nb += db * db;
        ++valid;
    }

    if (valid > 0) {
        m.mean_abs_diff = sum_abs / static_cast<double>(valid);
        m.rms_diff = std::sqrt(sum_sq_diff / static_cast<double>(valid));
        const double denom = std::sqrt(na) * std::sqrt(nb);
        m.cosine_similarity = (denom > 0.0) ? (dot / denom) : (sum_sq_diff == 0.0 ? 1.0 : 0.0);
    } else {
        m.cosine_similarity = 0.0;
    }
    return m;
}

const StageTensorSummary* HydroXLDebugTrace::findStage(const std::string& stage_name,
                                                       int32_t layer) const noexcept {
    for (const auto& s : stages) {
        if (s.stage_name == stage_name && s.layer == layer) return &s;
    }
    return nullptr;
}

std::string HydroXLDebugTrace::toJson() const {
    std::ostringstream o;
    o << "{\n";
    o << "  \"schema\": \"heteroaccel.hydroxl.debug_trace.v1\",\n";
    o << "  \"input_token_ids\": [";
    for (size_t i = 0; i < input_token_ids.size(); ++i) {
        if (i) o << ", ";
        o << input_token_ids[i];
    }
    o << "],\n";
    o << "  \"has_selected_next_token\": " << (has_selected_next_token ? "true" : "false") << ",\n";
    o << "  \"selected_next_token\": " << selected_next_token << ",\n";
    o << "  \"stages\": [\n";
    for (size_t i = 0; i < stages.size(); ++i) {
        const auto& s = stages[i];
        o << "    {\"stage\": \"" << jsonEscape(s.stage_name) << "\""
          << ", \"layer\": " << s.layer
          << ", \"pos\": " << s.pos
          << ", \"tensor\": \"" << jsonEscape(s.tensor_name) << "\""
          << ", \"dtype\": \"" << jsonEscape(s.dtype) << "\""
          << ", \"dims\": [";
        for (size_t d = 0; d < s.dims.size(); ++d) {
            if (d) o << ", ";
            o << s.dims[d];
        }
        o << "], \"count\": " << s.count
          << ", \"min\": " << formatFloatJson(s.min_val)
          << ", \"max\": " << formatFloatJson(s.max_val)
          << ", \"mean\": " << formatFloatJson(s.mean)
          << ", \"stddev\": " << formatFloatJson(s.stddev)
          << ", \"l2_norm\": " << formatFloatJson(s.l2_norm)
          << ", \"nan_count\": " << s.nan_count
          << ", \"inf_count\": " << s.inf_count;
        if (!s.head_values.empty()) {
            o << ", \"head\": [";
            for (size_t h = 0; h < s.head_values.size(); ++h) {
                if (h) o << ", ";
                o << formatFloatJson(s.head_values[h]);
            }
            o << "]";
        }
        if (!s.top_k.empty()) {
            o << ", \"top_k\": [";
            for (size_t k = 0; k < s.top_k.size(); ++k) {
                if (k) o << ", ";
                o << "[" << s.top_k[k].index << ", " << formatFloatJson(s.top_k[k].value) << "]";
            }
            o << "]";
        }
        o << "}";
        if (i + 1 < stages.size()) o << ",";
        o << "\n";
    }
    o << "  ]\n}\n";
    return o.str();
}

std::string HydroXLDebugTrace::toTextReport() const {
    std::ostringstream o;
    o << "=== HydroXL Numerical Stage Trace (" << stages.size() << " entries) ===\n";
    if (!input_token_ids.empty()) {
        o << "Input tokens (" << input_token_ids.size() << "): [";
        for (size_t i = 0; i < input_token_ids.size(); ++i) {
            if (i) o << ", ";
            o << input_token_ids[i];
        }
        o << "]\n";
    }
    for (const auto& s : stages) {
        o << "  ";
        if (s.layer >= 0) o << "L" << std::setw(2) << s.layer << " ";
        else o << "    ";
        o << std::left << std::setw(20) << s.stage_name
          << " pos=" << s.pos
          << " dtype=" << s.dtype
          << " n=" << s.count
          << " min=" << std::scientific << std::setprecision(4) << s.min_val
          << " max=" << s.max_val
          << " mean=" << s.mean
          << " std=" << s.stddev
          << " nan=" << s.nan_count
          << " inf=" << s.inf_count;
        if (!s.top_k.empty() && (s.stage_name == "moe_topk_experts" || s.stage_name == "final_logits")) {
            o << " topk=[";
            for (size_t k = 0; k < s.top_k.size(); ++k) {
                if (k) o << ", ";
                o << s.top_k[k].index << ":" << std::fixed << std::setprecision(4) << s.top_k[k].value;
            }
            o << "]";
        }
        o << "\n";
    }
    if (has_selected_next_token) {
        o << "Selected next token: " << selected_next_token << "\n";
    }
    return o.str();
}

} // namespace hydroxl
} // namespace agr
