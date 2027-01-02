// apps/hydroxl-cli/src/update_notice.cpp
#include "update_notice.h"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <system_error>

namespace fs = std::filesystem;

namespace hydroxl_cli {

namespace {
constexpr int64_t kDay = 24 * 60 * 60;

void remember(const std::string& file, int64_t asked, const std::string& version) {
    std::error_code ec;
    fs::create_directories(fs::path(file).parent_path(), ec);
    std::ofstream(file) << asked << " " << version << "\n";
}
} // namespace

UpdateNotice::UpdateNotice(UpdateContext ctx, std::string state_file) : ctx_(std::move(ctx)), state_file_(std::move(state_file)) {
    std::ifstream in(state_file_);
    int64_t asked = 0;
    std::string version;
    if (!(in >> asked)) return;
    asked_ = asked;
    if (in >> version && isValidVersion(version)) found_ = version;
}

UpdateNotice::~UpdateNotice() {
    stop_ = true;
    if (worker_.joinable()) worker_.join();
}

void UpdateNotice::start(int64_t now) {
    if (worker_.joinable() || (asked_ <= now && now - asked_ < kDay)) return;
    try {
        worker_ = std::thread([this, now] {
            const std::string version = latestStableVersion(ctx_, stop_);
            if (stop_) return;  // interrupted, so ask again next time
            std::lock_guard<std::mutex> lock(mutex_);
            if (!version.empty()) found_ = version;
            remember(state_file_, now, found_);
        });
    } catch (const std::system_error&) {
        // No thread, no notice.
    }
}

std::string UpdateNotice::line() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (shown_ || found_.empty() || compareVersions(found_, ctx_.version) <= 0) return "";
    shown_ = true;
    return "HydroXL " + found_ + " is available. Run: hydroxl update";
}

void UpdateNotice::wait() {
    if (worker_.joinable()) worker_.join();
}

bool UpdateNotice::turnedOff() {
    const char* v = std::getenv("HYDROXL_NO_UPDATE_CHECK");
    return v && *v && std::strcmp(v, "0") != 0;
}

} // namespace hydroxl_cli
