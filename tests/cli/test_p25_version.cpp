// tests/cli/test_p25_version.cpp
// Phase 25: Version string and compile-time macro verification
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "mini_test.h"
#include <heteroaccel/heteroaccel.h>
#include <cstring>
#include <iostream>

int main() {
    std::cout << "--- Phase 25: Version Verification ---\n";

    // Compile-time macros
    AGR_CHECK(HETEROACCEL_VERSION_MAJOR == AGR_PROJECT_VERSION_MAJOR);
    AGR_CHECK(HETEROACCEL_VERSION_MINOR == AGR_PROJECT_VERSION_MINOR);
    AGR_CHECK(HETEROACCEL_VERSION_PATCH == AGR_PROJECT_VERSION_PATCH);

    // Runtime version string
    HaRuntime rt = ha_runtime_create();
    AGR_CHECK(rt != nullptr);

    const char* ver = ha_version_string();
    AGR_CHECK(ver != nullptr);
    AGR_CHECK(std::strcmp(ver, AGR_PROJECT_VERSION) == 0);
    std::cout << "  ha_version_string(): " << ver << "\n";

    ha_runtime_destroy(rt);
    AGR_TEST_MAIN_END();
}
