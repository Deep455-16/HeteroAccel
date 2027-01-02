// A minimal self-updating program: the real update engine with its context taken from
// the environment instead of the build. Used by test_update.py.
#include "subprocess.h"
#include "update_notice.h"
#include "updater.h"

#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>

#ifndef FIXTURE_COMMIT
#define FIXTURE_COMMIT "fixture"
#endif
#ifndef FIXTURE_FAILS
#define FIXTURE_FAILS 0
#endif

using namespace hydroxl_cli;

static std::string env(const char* name, const std::string& fallback = "") {
    const char* v = std::getenv(name);
    return v ? v : fallback;
}

int main(int argc, char** argv) {
    const std::string self = currentExecutablePath();
    if (FIXTURE_FAILS == 1 || (FIXTURE_FAILS == 2 && self.find("extract") == std::string::npos)) return 3;
    const std::string cmd = argc > 1 ? argv[1] : "";
    if (cmd == "version") {
        std::cout << "{\"name\": \"hydroxl\", \"version\": \"" FIXTURE_VERSION "\", \"commit\": \"" FIXTURE_COMMIT "\"}\n";
        return 0;
    }
    UpdateContext ctx;
    ctx.version     = FIXTURE_VERSION;
    ctx.commit      = FIXTURE_COMMIT;
    ctx.executable  = self;
    ctx.source_root = env("FIXTURE_ROOT");
    ctx.packaged    = ctx.source_root.empty();
    ctx.base_url    = env("FIXTURE_URL");
    ctx.os          = env("FIXTURE_OS", buildOs());
    ctx.arch        = env("FIXTURE_ARCH", buildArch());
    if (!env("FIXTURE_KEY").empty()) ctx.trusted_keys = {env("FIXTURE_KEY")};

    if (cmd == "notice" && argc > 2) {  // the line in `hydroxl chat`, at the time in argv[2]
        if (UpdateNotice::turnedOff()) return 0;
        UpdateNotice notice(ctx, env("FIXTURE_STATE"));
        notice.start(std::stoll(argv[2]));
        if (argc > 3) return 0;  // ends while it is still looking
        notice.wait();
        std::cout << notice.line() << notice.line();  // it is said once
        return 0;
    }

    UpdateRequest req;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--check") req.check = true;
        else if (a == "--yes") req.yes = true;
        else if (a == "--rollback") req.rollback = true;
        else if (a == "--version" && i + 1 < argc) req.version = argv[++i];
        else if (a == "--channel" && i + 1 < argc) req.channel = argv[++i];
        else return 2;
    }
    return runUpdater(ctx, req, std::cin);
}
