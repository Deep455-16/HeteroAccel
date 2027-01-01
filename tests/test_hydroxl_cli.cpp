// tests/test_hydroxl_cli.cpp
// Automated tests for native hydroxl CLI command parsing, slash commands,
// backend normalization, TOML config, GGUF discovery/error handling,
// unavailable-metric reporting, and dirty-tree update safety.

#include "commands.h"
#include "hub.h"
#include "config.h"
#include "monitor.h"
#include "performance.h"
#include "terminal.h"

#include "hardware/MemoryBandwidthBench.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace hydroxl_cli;

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                 \
    do {                                                                 \
        if (cond) {                                                      \
            ++g_pass;                                                    \
        } else {                                                         \
            ++g_fail;                                                    \
            std::cerr << "[FAIL] " << msg << " (line " << __LINE__ << ")\n"; \
        }                                                                \
    } while (0)

void testCommandParsing() {
    auto c0 = parseCliArgs({});
    CHECK(c0.command == "chat" && c0.error.empty(), "Empty args default to chat");

    auto ch = parseCliArgs({"--help"});
    CHECK(ch.command == "help" && ch.help, "--help sets help");

    auto cv = parseCliArgs({"--version"});
    CHECK(cv.command == "version", "--version sets version");

    CHECK(parseCliArgs({"bench", "--new-prompts"}).new_prompts && !parseCliArgs({"bench"}).new_prompts, "bench --new-prompts");
    auto cb = parseCliArgs({"bench", "--backend", "metal", "--runs", "3", "--warmup", "1", "--json"});
    CHECK(cb.command == "bench" && cb.backend == "metal" && cb.runs == 3 && cb.warmup == 1 && cb.json,
          "bench flags parsed");

    auto cbad = parseCliArgs({"notacommand"});
    CHECK(!cbad.error.empty(), "Unknown command returns error");

    auto cmiss = parseCliArgs({"bench", "--backend"});
    CHECK(!cmiss.error.empty(), "Missing flag value returns error");

    auto cm = parseCliArgs({"models", "inspect", "foo.gguf", "--json"});
    CHECK(cm.command == "models" && cm.subcommand == "inspect" &&
          cm.positional.size() == 1 && cm.positional[0] == "foo.gguf" && cm.json,
          "models inspect parsed");

    auto cd = parseCliArgs({"devices", "--detail", "--memory", "--backends", "--bandwidth"});
    CHECK(cd.command == "devices" && cd.detail && cd.memory && cd.backends && cd.bandwidth,
          "devices flags parsed");

    CHECK(parseCliArgs({"calc", "-7", "*", "3"}).expression == "-7 * 3", "calc keeps negative numbers");
    CHECK(quantizationFromFileName("Q/Qwen_Qwen3-Coder-Next-Q4_1-00001-of-00002.gguf") == "Q4_1", "quantization of a shard");
    CHECK(quantizationFromFileName("Qwen3-30B-A3B-IQ4_XS.gguf") == "IQ4_XS", "IQ quantization");
    CHECK(quantizationFromFileName("m-bf16.gguf") == "BF16" && quantizationFromFileName("model.gguf").empty(), "BF16 and unnamed files");
    CHECK(looksLikeRepository("Qwen/Qwen3-Coder-Next"), "repository name");
    CHECK(!looksLikeRepository("models/x/y.gguf") && !looksLikeRepository("a/b.gguf") && !looksLikeRepository("../x") &&
          !looksLikeRepository("a/b?c=d") && !looksLikeRepository("model"), "paths are not repositories");
    auto cu = parseCliArgs({"update", "--check"});
    CHECK(cu.command == "update" && cu.check, "update --check parsed");
    auto cuv = parseCliArgs({"update", "--version", "1.2.3", "--yes"});
    CHECK(cuv.error.empty() && cuv.version == "1.2.3" && cuv.yes, "update --version parsed");
    auto cur = parseCliArgs({"update", "--rollback"});
    CHECK(cur.error.empty() && cur.rollback && !cur.check, "update --rollback parsed");
    auto cuc = parseCliArgs({"update", "--channel", "nightly"});
    CHECK(cuc.error.empty() && cuc.channel == "nightly", "update --channel parsed");
    CHECK(!parseCliArgs({"update", "--version"}).error.empty(), "update --version needs a value");
    CHECK(!parseCliArgs({"chat", "--rollback"}).error.empty(), "--rollback belongs to update only");
    CHECK(parseCliArgs({"--version"}).command == "version", "top-level --version still prints the version");
}

void testSlashCommands() {
    auto p = parseSlashCommand("hello world");
    CHECK(!p.is_slash, "Ordinary prompt is not slash command");

    auto s1 = parseSlashCommand("/help");
    CHECK(s1.is_slash && s1.name == "/help", "/help parsed");

    auto s2 = parseSlashCommand("  /MODEL switch models/a.gguf  ");
    CHECK(s2.is_slash && s2.name == "/model" && s2.args.size() == 2 && s2.args[0] == "switch",
          "/model switch parsed");

    auto s3 = parseSlashCommand("/speed history");
    CHECK(s3.is_slash && s3.name == "/speed" && s3.args.size() == 1 && s3.args[0] == "history",
          "/speed history parsed");

    auto s4 = parseSlashCommand("/save my chat.txt");
    CHECK(s4.is_slash && s4.name == "/save" && s4.raw_arg == "my chat.txt",
          "/save preserves raw_arg spaces");

    auto s5 = parseSlashCommand("/think off");
    CHECK(s5.is_slash && s5.name == "/think" && s5.args.size() == 1 && s5.args[0] == "off",
          "/think off parsed");

    auto s6 = parseSlashCommand("/mode auto");
    CHECK(s6.is_slash && s6.name == "/mode" && s6.args.size() == 1 && s6.args[0] == "auto",
          "/mode auto parsed");

    auto s7 = parseSlashCommand("/system Be concise.");
    CHECK(s7.is_slash && s7.name == "/system" && s7.raw_arg == "Be concise.",
          "/system preserves raw_arg");
}

void testBackendNormalization() {
    CHECK(normalizeBackendName("metal") == "hydroxl_metal", "metal -> hydroxl_metal");
    CHECK(normalizeBackendName("HYDROXL_METAL") == "hydroxl_metal", "case-insensitive metal");
    CHECK(normalizeBackendName("cpu") == "hydroxl_cpu", "cpu -> hydroxl_cpu");
    CHECK(normalizeBackendName("Auto") == "auto", "auto stays a choice to be made");
    CHECK(normalizeBackendName("llama.cpp") == "metal", "llama.cpp -> metal");
    CHECK(normalizeBackendName("vulkan") == "hydroxl_vulkan", "vulkan -> hydroxl_vulkan");
    CHECK(normalizeBackendName("cuda") == "cuda", "cuda -> cuda");
    CHECK(normalizeBackendName("bogus_backend").empty(), "unknown backend returns empty");
}

void testConfigAndModelDiscovery() {
    fs::path tmp = fs::temp_directory_path() / "hydroxl_cli_test_tmp";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp / ".hydroxl", ec);
    fs::create_directories(tmp / "models", ec);

    // Invalid GGUF file (bad magic)
    {
        std::ofstream bad(tmp / "models" / "bad.gguf", std::ios::binary);
        bad << "NOT_A_GGUF_FILE_1234567890";
    }
    auto dm_bad = inspectGgufModel((tmp / "models" / "bad.gguf").string());
    CHECK(dm_bad.accessible && !dm_bad.valid_gguf && !dm_bad.error.empty(),
          "Invalid GGUF flagged cleanly");

    auto dm_missing = inspectGgufModel((tmp / "models" / "does_not_exist.gguf").string());
    CHECK(!dm_missing.accessible && !dm_missing.valid_gguf,
          "Missing model flagged cleanly");

    // TOML config round-trip
    HydroXLConfig cfg;
    cfg.repo_root = tmp.string();
    cfg.config_path = (tmp / ".hydroxl" / "config.toml").string();
    cfg.default_backend = "cpu";
    cfg.context_length = 4096;
    cfg.max_tokens = 128;
    cfg.model_dirs = {"models"};
    CHECK(cfg.save(), "Config save succeeds");

    HydroXLConfig loaded;
    CHECK(loaded.load(tmp.string()), "Config load succeeds");
    CHECK(loaded.default_backend == "cpu" && loaded.context_length == 4096 && loaded.max_tokens == 128,
          "Config round-trip values match");
    CHECK(loaded.chat_mode == "auto" && loaded.runtime_identity && loaded.reuse_kv_prefix,
          "Conversational defaults preserved in config round-trip");

    auto found = scanModels(loaded);
    CHECK(found.size() == 1 && found[0].filename == "bad.gguf", "scanModels finds GGUF files");

    fs::remove_all(tmp, ec);
}

void testTelemetryAndBandwidthStubBehavior() {
    SessionTelemetry tel;
    RuntimeSpeedSample s1; s1.decode_tps = 80.0; s1.prefill_tps = 120.0; s1.ms_per_token = 12.5;
    RuntimeSpeedSample s2; s2.decode_tps = 90.0; s2.prefill_tps = 140.0; s2.ms_per_token = 11.1;
    tel.record(s1);
    tel.record(s2);
    CHECK(tel.peak_decode_tps == 90.0 && tel.min_decode_tps == 80.0 && tel.rolling_avg_decode_tps == 85.0,
          "SessionTelemetry tracks peak/min/rolling avg");
    tel.clear();
    CHECK(tel.history.empty() && tel.last_decode_tps == 0.0, "SessionTelemetry clear resets state");

    // Check honest bandwidth availability reporting on current build configuration
    auto bw = agr::MemoryBandwidthBench::measureMetal(16ULL * 1024ULL * 1024ULL, true, 1, 1);
#if defined(AGR_HAVE_METAL) && AGR_HAVE_METAL
    // On Metal-enabled hosts inside a GPU-less sandbox, available may be false with explicit reason.
    if (!bw.available) CHECK(!bw.reason.empty(), "Unavailable Metal BW reports explicit reason");
    else CHECK(bw.triad.median_gbps > 0.0, "Available Metal BW reports positive GB/s");
#else
    CHECK(!bw.available && !bw.reason.empty(), "Metal-OFF build explicitly reports BW unavailable");
#endif
}

void testPerformanceObjectives() {
    const uint64_t GiB = 1ull << 30;
    ModelFacts small, moe80, moe120;
    small.size_bytes = 2 * GiB;
    small.parameters = 3000000000ull;
    moe80.size_bytes = 47 * GiB;
    moe80.parameters = 80000000000ull;
    moe80.experts = 512;
    moe120.size_bytes = 60 * GiB;
    moe120.parameters = 117000000000ull;
    moe120.experts = 128;
    CHECK(objectiveFor(small, 24 * GiB).target_tps == 50 && objectiveFor(moe80, 24 * GiB).target_tps == 50, "Standard objective is 50 tok/s");
    CHECK(objectiveFor(moe120, 24 * GiB).target_tps == 35, "A 120B model that exceeds memory aims for 35 tok/s");
    CHECK(objectiveFor(moe120, 128 * GiB).target_tps == 50, "The same model in enough memory aims for 50 tok/s");

    // Targets that follow from the weights read per token (1.8478 GB) and 240 GB/s.
    ModelFacts moe30;
    moe30.name = "moe30.gguf";
    moe30.size_bytes = 15 * GiB;
    moe30.experts = 128;
    moe30.layers = 48;
    moe30.bytes_per_token = 1847800000ull;
    const Objective o30 = objectiveFor(moe30, 24 * GiB, 240);
    CHECK(o30.target_tps >= 94 && o30.target_tps <= 96 && o30.goal_tps >= 109 && o30.goal_tps <= 111, "A 30B mixture of experts: about 95, goal about 110");
    CHECK(o30.limit_tps > 129 && o30.limit_tps < 131, "One pass per token allows about 130");
    CHECK(objectiveFor(moe30, 24 * GiB).target_tps == 50 && objectiveFor(moe30, 24 * GiB).goal_tps == 0, "Without a known bandwidth the floor applies");
    CHECK(verdictFor(o30, 101, 0).status == kAchieved && verdictFor(o30, 90, 0).status == kBelow, "Verdicts use the model's own target");
    ModelFacts dense24 = moe30;
    dense24.bytes_per_token = 14000000000ull;  // at most 17 tok/s
    CHECK(objectiveFor(dense24, 24 * GiB, 240).target_tps == 50 && verdictFor(objectiveFor(dense24, 24 * GiB, 240), 15, 0).status == kHardwareLimited,
          "A target beyond the memory's bandwidth is the hardware's limit, not silently lowered");

    std::string terr;
    const auto targets = parseTargets(R"({"machines":[{"machine":"m","gpu_read_gbps":240}],"models":[{"model":"moe30.gguf","decode_min":97,"decode_goal":120}],
        "times_llama_cpp":{"min":1.5,"goal":1.7}})", terr);
    CHECK(terr.empty() && targets.llama_cpp_min == 1.5 && targets.llama_cpp_goal == 1.7, "Targets are read");
    CHECK(applyTargets(targets, "m", "hydroxl_cpu", moe30) == 0 && moe30.wanted_tps == 0, "They hold for the GPU");
    CHECK(applyTargets(targets, "other", "hydroxl_metal", moe30) == 0, "And for the machine they were made for");
    CHECK(applyTargets(targets, "m", "hydroxl_metal", moe30) == 240 && objectiveFor(moe30, 24 * GiB, 240).target_tps == 97 &&
          objectiveFor(moe30, 24 * GiB, 240).goal_tps == 120, "A named model gets its own");
    for (const char* bad : {"", "[]", "{}", R"({"machines":[{"machine":"m","gpu_read_gbps":0}],"models":[],"times_llama_cpp":{"min":1,"goal":2}})",
                            R"({"machines":[],"models":[{"model":"a","decode_min":9,"decode_goal":8}],"times_llama_cpp":{"min":1,"goal":2}})"}) {
        terr.clear();
        CHECK(parseTargets(bad, terr).models.empty() && !terr.empty(), "Broken targets are rejected");
    }

    Measured r;
    r.sustained_tps = 60;
    r.runs = 1;
    r.fewest_tokens = 128;
    r.memory_bytes = 24 * GiB;
    CHECK(judge(small, r).status == kNotBenchmarked, "One run achieves nothing");
    r.runs = 5;
    CHECK(judge(small, r).status == kAchieved, "Five runs above the target achieve it");
    r.fewest_tokens = 8;
    CHECK(judge(small, r).status == kNotBenchmarked, "Runs of eight tokens achieve nothing");
    r.fewest_tokens = 128;
    r.experts_paged = true;
    CHECK(judge(moe80, r).status == kNotBenchmarked, "A repeated prompt says nothing about a model read from disk");
    r.new_prompts = true;
    CHECK(judge(moe80, r).status == kAchieved, "New prompts do");
    r.sustained_tps = 40;  // 25 ms per token
    r.waiting_ms_per_token = 2;
    CHECK(judge(moe80, r).status == kBelow, "Below target when waiting for the disk is not the reason");
    r.waiting_ms_per_token = 10;
    CHECK(judge(moe80, r).status == kHardwareLimited, "Hardware limited when it is");

    std::string err;
    const auto b = parseBaselines(R"({"baselines":[{"model":"a.gguf","backend":"hydroxl_cpu","machine":"m","prompt_mode":"new",
        "max_tokens":128,"runs":5,"decode_tps":30.5}]})", err);
    CHECK(err.empty() && b.size() == 1 && b[0].runs == 5 && b[0].decode_tps == 30.5, "Baselines are read");
    for (const char* bad : {"", "[]", R"({"baselines":[{"model":"a"}]})",
                            R"({"baselines":[{"model":"a","backend":"b","machine":"m","prompt_mode":"x","max_tokens":1,"runs":1,"decode_tps":1}]})"}) {
        err.clear();
        CHECK(parseBaselines(bad, err).empty() && !err.empty(), "Broken baselines are rejected");
    }
    CHECK(parseCliArgs({"bench", "--report"}).report && parseCliArgs({"bench", "--check"}).check, "bench --report and --check");
    CHECK(parseCliArgs({"bench", "--standard"}).standard && !parseCliArgs({"bench"}).standard, "bench --standard");

    err.clear();
    const auto refs = parseReferences(R"({"references":[{"model":"a.gguf","machine":"m","version":"v1, Metal","tests":{"pp512":1551.8,"tg128":93.35}}]})", err);
    CHECK(err.empty() && refs.size() == 1 && refs[0].tests.size() == 2 && refs[0].tests.at("pp512") == 1551.8 && refs[0].version == "v1, Metal",
          "llama.cpp reference speeds are read");
    for (const char* bad : {"{", "{}", R"({"references":[{"model":"a"}]})", R"({"references":[{"model":"a","machine":"m","version":"v","tests":{"pp512":"fast"}}]})"}) {
        err.clear();
        CHECK(parseReferences(bad, err).empty() && !err.empty(), "Broken references are rejected");
    }
}

} // namespace

int main() {
    std::cout << "=== test_hydroxl_cli ===\n";
    testCommandParsing();
    testSlashCommands();
    testBackendNormalization();
    testConfigAndModelDiscovery();
    testTelemetryAndBandwidthStubBehavior();
    testPerformanceObjectives();
    std::cout << "Passed: " << g_pass << ", Failed: " << g_fail << "\n";
    return g_fail == 0 ? 0 : 1;
}
