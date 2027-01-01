// apps/hydroxl-cli/src/backend_choice.cpp
#include "backend_choice.h"

#include "orchestration/PerfProfile.h"

#include <iomanip>
#include <sstream>

namespace hydroxl_cli {

using agr::orchestration::EngineOrchestrator;
using agr::orchestration::PerfProfile;

namespace {
std::string profilePath(const HydroXLConfig& cfg) { return cfg.resolvePath(".hydroxl/measured_speeds.txt"); }
} // namespace

std::string chooseBackend(const HydroXLConfig& cfg, EngineOrchestrator& orch, const std::string& model_path, int n_ctx,
                          std::string& reason) {
    EngineOrchestrator::SelectionRequest req;
    req.model_path = model_path;
    req.n_ctx = static_cast<size_t>(n_ctx);
    req.engine_family = "HydroXL";
    req.allow_cpu_fallback = false;  // say why nothing fits instead of trying regardless
    if (!EngineOrchestrator::describe_model(req)) {
        reason = "the model file cannot be read";
        return "";
    }
    const PerfProfile profile = PerfProfile::load(profilePath(cfg));
    orch.load_perf_profile(profile);
    const auto sel = orch.select_backend(req);

    std::ostringstream why;
    if (sel.selected_backend.empty()) {
        why << "no HydroXL backend can run this model";
    } else {
        const char* sep = "";
        for (const auto& r : profile.records()) {
            if (r.model_hash != req.model_hash) continue;
            why << sep << r.backend_id << " measured at " << std::fixed << std::setprecision(1) << r.tokens_per_second << " tok/s";
            sep = ", ";
        }
        if (*sep == '\0') why << "expected to be the fastest here; not measured yet with this model";
        else if (!sel.used_benchmark_history) why << "; " << sel.selected_backend << " is not measured yet and expected to be faster";
    }
    for (const auto& r : sel.rejected_backends) why << "; " << r;
    reason = why.str();
    return sel.selected_backend;
}

void rememberSpeed(const HydroXLConfig& cfg, const std::string& backend_id, const std::string& model_path, double tokens_per_second) {
    if (tokens_per_second <= 0.0) return;
    PerfProfile profile = PerfProfile::load(profilePath(cfg));
    profile.record(backend_id, PerfProfile::compute_model_hash(model_path), 0, 0, 0, static_cast<float>(tokens_per_second));
    (void)profile.save(profilePath(cfg));
}

} // namespace hydroxl_cli
