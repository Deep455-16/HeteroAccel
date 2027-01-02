// apps/hydroxl-cli/src/update_notice.h
// "A new version is available": looked up in the background at most once a day, never installed from here.
#pragma once

#include "updater.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

namespace hydroxl_cli {

/// Nobody waits for it and failures are silent. It fetches the same public manifest as `hydroxl update --check` and sends
/// nothing about the user. Without internet the next try is a day later.
class UpdateNotice {
public:
    /// `state_file` remembers when was asked last and which version was found.
    UpdateNotice(UpdateContext ctx, std::string state_file);
    /// Ends a lookup that is still running.
    ~UpdateNotice();
    UpdateNotice(const UpdateNotice&) = delete;
    UpdateNotice& operator=(const UpdateNotice&) = delete;

    /// Asks if the last time is a day ago. `now` in seconds since 1970.
    void start(int64_t now);

    /// "HydroXL X.Y.Z is available. Run: hydroxl update", once, as soon as it is known. "" otherwise.
    std::string line();

    /// For tests: waits for the lookup.
    void wait();

    /// Turned off by HYDROXL_NO_UPDATE_CHECK, whatever its value is except "0".
    static bool turnedOff();

private:
    UpdateContext     ctx_;
    std::string       state_file_;
    std::thread       worker_;
    std::atomic<bool> stop_{false};
    std::mutex        mutex_;
    std::string       found_;
    int64_t           asked_ = 0;
    bool              shown_ = false;
};

} // namespace hydroxl_cli
