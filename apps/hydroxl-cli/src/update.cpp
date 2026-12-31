// apps/hydroxl-cli/src/update.cpp
#include "update.h"

#include "subprocess.h"
#include "terminal.h"
#include "updater.h"

#include <iostream>

#ifndef HYDROXL_UPDATE_BASE_URL
#define HYDROXL_UPDATE_BASE_URL "https://github.com/Deep455-16/HeteroAccel/releases"
#endif

namespace hydroxl_cli {

int runUpdate(const HydroXLConfig& cfg, const ParsedCommand& cmd) {
    UpdateContext ctx;
    ctx.version    = HYDROXL_CLI_VERSION;
    ctx.commit     = HYDROXL_GIT_COMMIT;
    ctx.executable = currentExecutablePath();
    ctx.base_url   = HYDROXL_UPDATE_BASE_URL;
    ctx.os         = buildOs();
    ctx.arch       = buildArch();
    ctx.trusted_keys = {
#include "release_keys.inc"
    };
#if defined(HYDROXL_PACKAGED)
    ctx.packaged = true;
    (void)cfg;
#else
    ctx.source_root = cfg.repo_root;
#endif

    UpdateRequest req;
    req.check    = cmd.check;
    req.yes      = cmd.yes;
    req.rollback = cmd.rollback;
    req.version  = cmd.version;
    req.channel  = cmd.channel;
    return runUpdater(ctx, req, std::cin);
}

void explainOutdatedBuild(const HydroXLConfig& cfg) {
#if !defined(HYDROXL_PACKAGED)
    const std::string built = HYDROXL_GIT_COMMIT;
    const auto r = runProcess({"git", "-C", cfg.repo_root, "rev-parse", "HEAD"}, Output::CAPTURE_MERGED, 10);
    if (r.ok() && built.size() >= 7 && built != "unknown" && r.out.compare(0, built.size(), built) != 0) {
        std::cerr << term::yellow() << "This executable was built from commit " << built << ", but the sources are at " << r.out.substr(0, 9)
                  << ". Rebuild it first:\n  cmake -B build && cmake --build build --target hydroxl-cli -j\n" << term::reset();
        return;
    }
#else
    (void)cfg;
#endif
    std::cerr << "A newer HydroXL may support this model: ./hydroxl update --check\n";
}

} // namespace hydroxl_cli
