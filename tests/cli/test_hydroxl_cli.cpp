// tests/cli/test_hydroxl_cli.cpp
// Automated tests for native hydroxl CLI command parsing, slash commands,
// backend normalization, TOML config, GGUF discovery/error handling,
// unavailable-metric reporting, and dirty-tree update safety.

#include "commands.h"
#include "hub.h"
#include "config.h"
#include "home.h"
#include "monitor.h"
#include "model_library.h"
#include "performance.h"
#include "selector.h"
#include "terminal.h"
#include "tui.h"

#include "hardware/MemoryBandwidthBench.h"
#include "orchestration/HardwareDetector.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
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
    CHECK(parseCliArgs({"chat"}).max_tokens == 0 && parseCliArgs({"chat", "--max-tokens", "8192"}).max_tokens == 8192 &&
              parseCliArgs({"chat", "--max-tokens", "unlimited"}).max_tokens == -1, "chat --max-tokens");
    for (const char* bad : {"0", "-7", "many", "12x", ""}) CHECK(!parseCliArgs({"chat", "--max-tokens", bad}).error.empty(), "A wrong limit is an error");
    CHECK(!parseCliArgs({"bench", "--max-tokens", "unlimited"}).error.empty() && parseCliArgs({"bench", "--max-tokens", "64"}).error.empty(), "A benchmark needs a number");
    CHECK(parseCliArgs({"chat", "--n-ctx", "auto"}).error.empty() && parseCliArgs({"chat", "--n-ctx", "auto"}).n_ctx == 0, "chat --n-ctx auto");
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

    // How long an answer may get: until it is finished, unless a limit is set
    CHECK(HydroXLConfig().max_tokens == -1 && HydroXLConfig().context_length == 0, "No limit and an automatic context by default");
    cfg.max_tokens = -1;
    cfg.context_length = 0;
    CHECK(cfg.save(), "Config save succeeds without a limit");
    std::ifstream saved(cfg.config_path);
    const std::string toml((std::istreambuf_iterator<char>(saved)), std::istreambuf_iterator<char>());
    saved.close();
    CHECK(toml.find("max_tokens = \"unlimited\"") != std::string::npos && toml.find("context_length = \"auto\"") != std::string::npos, "Both are written as words");
    HydroXLConfig adaptive;
    CHECK(adaptive.load(tmp.string()) && adaptive.max_tokens == -1 && adaptive.context_length == 0 && adaptive.bench_max_tokens > 0, "... and read again; benchmarks keep their limit");
    for (const char* limit : {"2048", "4096", "8192"}) {
        std::ofstream(cfg.config_path) << "[runtime]\nmax_tokens = " << limit << "\ncontext_length = 4096\n";
        HydroXLConfig explicit_limit;
        CHECK(explicit_limit.load(tmp.string()) && explicit_limit.max_tokens == std::stoi(limit) && explicit_limit.context_length == 4096, "A limit in the configuration holds");
    }
    std::ofstream(cfg.config_path) << "[runtime]\nmax_tokens = 2O48\ncontext_length = \"auto\"  # a comment\n";
    std::ostringstream warnings;
    auto* const cerr_buffer = std::cerr.rdbuf(warnings.rdbuf());
    HydroXLConfig mistyped;
    const bool read = mistyped.load(tmp.string());
    std::cerr.rdbuf(cerr_buffer);
    CHECK(read && mistyped.context_length == 0 && warnings.str().find("max_tokens = 2O48 is neither") != std::string::npos &&
              warnings.str().find("context_length") == std::string::npos, "A limit that cannot be read is reported");

    // Windows paths come back as they were saved ...
    const std::vector<std::string> folders = {R"(C:\Users\me\.lmstudio\models)", R"(D:\models\)", R"(\\server\share\new)", "/home/me/a b", R"(odd "name")"};
    HydroXLConfig windows = cfg;
    windows.external_dirs = folders;
    windows.default_model = R"(D:\models\new\file.gguf)";
    windows.cache_dir = R"(C:\temp\)";
    windows.system_prompt = R"(Say "hi" and C:\\x)";
    CHECK(windows.save(), "Config with Windows paths is saved");
    HydroXLConfig back;
    CHECK(back.load(tmp.string()) && back.external_dirs == folders && back.default_model == windows.default_model && back.cache_dir == windows.cache_dir &&
              back.system_prompt == windows.system_prompt, "Windows paths survive saving and loading");
    CHECK(back.save() && back.load(tmp.string()) && back.external_dirs == folders, "... however often");
    // ... and files written by older versions or by hand, with single backslashes, load too
    std::ofstream(cfg.config_path) << R"([model]
default_path = "D:\models\new\file.gguf"  # a comment
directories = ['C:\raw\', "models"]
external_directories = ["C:\Users\me\.lmstudio\models", "D:\models\", "\\server\share\new", "D:\\escaped\\path", plain]
[runtime]
system_prompt = "Be brief."
)";
    HydroXLConfig older;
    CHECK(older.load(tmp.string()) && older.default_model == R"(D:\models\new\file.gguf)" && older.system_prompt == "Be brief.", "An older file with a Windows path loads");
    CHECK(older.model_dirs == std::vector<std::string>({R"(C:\raw\)", "models"}), "Single quotes change nothing");
    CHECK(older.external_dirs == std::vector<std::string>({folders[0], folders[1], folders[2], R"(D:\escaped\path)", "plain"}), "An older folder list loads");

    auto found = scanModels(loaded);
    CHECK(found.size() == 1 && found[0].filename == "bad.gguf", "scanModels finds GGUF files");

    fs::remove_all(tmp, ec);
}

/// Sets a variable of the environment, or removes it with nullptr.
void setVariable(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

std::string contents(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void touch(const fs::path& p) {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << "not read";
}

/// Where a package keeps its data, models of other programs, and the answers that are needed before they are used.
void testHome() {
    std::error_code ec;
    const fs::path start = fs::current_path(), tmp = fs::canonical(fs::temp_directory_path()) / "hydroxl home test";
    fs::remove_all(tmp, ec);
    const fs::path home = tmp / "home", data = home / "data", project = tmp / "project";
    fs::create_directories(home);
    fs::create_directories(project / "a" / "b");
    for (const char* v : {"HYDROXL_ROOT", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME"}) setVariable(v, nullptr);
    setVariable("HOME", home.string().c_str());
    setVariable("USERPROFILE", home.string().c_str());
    setVariable("LOCALAPPDATA", (home / "AppData" / "Local").string().c_str());

    // The data folder
    fs::current_path(project / "a" / "b");
#if defined(_WIN32)
    CHECK(userDataFolder() == (home / "AppData" / "Local" / "HydroXL").string(), "Data folder on Windows");
#else
    CHECK(userDataFolder() == (home / ".local/share/hydroxl/data").string(), "Data folder");
#endif
    CHECK(findRoot(true) == userDataFolder(), "A package uses the folder of the user");
    touch(project / "CMakeLists.txt");
    touch(project / "hydroxl");
    CHECK(findRoot(true) == userDataFolder() && findRoot(false) == project.string(), "A source checkout is no data folder for a package, but is found without one");
    touch(project / ".hydroxl" / "config.toml");
    CHECK(findRoot(true) == project.string(), "A folder above with settings comes first");
    setVariable("HYDROXL_ROOT", data.string().c_str());
    CHECK(findRoot(true) == data.string() && findRoot(false) == data.string(), "HYDROXL_ROOT comes before everything");
    setVariable("HYDROXL_ROOT", nullptr);
    fs::current_path(start);

    // The first start
    HydroXLConfig cfg;
    setPackageDefaults(cfg);
    CHECK(!cfg.load(data.string()), "There are no settings yet");
    std::string error;
    CHECK(createSettings(cfg, error) && error.empty() && fs::is_directory(data / "models"), "Settings and models folder are created");
    auto& hw = agr::orchestration::HardwareDetector::instance();
    const bool metal = agr::orchestration::HardwareDetector::metal_inference_compiled() && hw.has_metal();
    HydroXLConfig first;
    CHECK(first.load(data.string()) && first.default_backend == (metal ? "metal" : "cpu") && first.ask_to_search && first.update_check &&
              first.default_model.empty() && first.bench_output_dir == "benchmarks", "The backend suits this computer");
    std::ofstream(data / ".hydroxl" / "config.toml", std::ios::app) << "# mine\n";
    const std::string before = contents(data / ".hydroxl" / "config.toml");
    CHECK(createSettings(cfg, error) && contents(data / ".hydroxl" / "config.toml") == before, "Existing settings stay as they are");

    // Other programs
    CHECK(knownModelPlaces().empty(), "Nothing is invented");
    const fs::path lm = home / ".lmstudio" / "models", hub = home / ".cache" / "huggingface" / "hub", downloads = home / "Downloads";
    touch(lm / "publisher" / "Model-GGUF" / "first.gguf");
    touch(lm / "publisher" / "Model-GGUF" / "mmproj-first.gguf");
    touch(hub / "models--a--b" / "blobs" / "0123");
    fs::create_directories(hub / "models--a--b" / "snapshots" / "abc");
    fs::create_symlink("../../blobs/0123", hub / "models--a--b" / "snapshots" / "abc" / "second.gguf", ec);
    if (ec) touch(hub / "models--a--b" / "snapshots" / "abc" / "second.gguf");  // Windows without the right to make links
    touch(downloads / "third.gguf");
    touch(downloads / "one" / "two" / "fourth.gguf");
    touch(downloads / "one" / "two" / "three" / "too-deep.gguf");
    auto places = knownModelPlaces();
    CHECK(places.size() == 2 && places[0].name == "LM Studio" && places[0].path == lm.string() && places[1].path == hub.string(), "LM Studio and Hugging Face are found");
    touch(home / ".cache" / "lm-studio" / "models" / "old.gguf");
    std::ofstream(home / ".lmstudio-home-pointer") << (home / "elsewhere").string() << "\n";
    fs::create_directories(home / "elsewhere" / "models");
    places = knownModelPlaces();
    CHECK(places.size() == 4 && places[0].path == (home / "elsewhere" / "models").string(), "LM Studio: the folder it names, the new one and the old one");
    setVariable("HF_HOME", (home / "hf").string().c_str());
    fs::create_directories(home / "hf" / "hub");
    CHECK(knownModelPlaces().back().path == (home / "hf" / "hub").string(), "HF_HOME");
    setVariable("HF_HUB_CACHE", "~/hf");
    CHECK(knownModelPlaces().back().path == (home / "hf").string(), "HF_HUB_CACHE comes before HF_HOME, with ~");
    setVariable("HF_HUB_CACHE", nullptr);
    setVariable("HF_HOME", nullptr);
    places = {{"LM Studio", lm.string()}, {"Hugging Face cache", hub.string()}};

    // Nothing without a yes
    const auto search = [&](const std::string& answers, std::string& said) {
        std::istringstream in(answers);
        std::ostringstream out;
        const int n = searchForModels(first, places, downloads.string(), in, out);
        said = out.str();
        return n;
    };
    std::string said;
    CHECK(search("", said) == 0 && first.external_dirs.empty() && modelFiles(first).empty(), "The end of input is a no");
    CHECK(said.find("third.gguf") == std::string::npos, "Downloads is not looked at without a yes");
    CHECK(search("n\nn\nn\n", said) == 0 && said.find("first.gguf") != std::string::npos && said.find("1 GGUF model in") != std::string::npos,
          "Found models are shown, companions are not");
    CHECK(search("n\n\nn\n", said) == 1 && first.external_dirs == std::vector<std::string>({lm.string()}), "Enter means yes for a folder that was shown");
    const bool near_top = downloadsFolder() == downloads.string();  // Windows takes the folder from the system, not from the environment
    CHECK(search("y\ny\ny\n", said) == 2 && said.find("LM Studio") == std::string::npos && said.find("fourth.gguf") != std::string::npos &&
              (said.find("too-deep") == std::string::npos) == near_top, "A folder is offered once; Downloads only near the top: " + said);
    fs::create_directories(tmp / "empty");
    places.push_back({"Empty", (tmp / "empty").string()});
    places.push_back({"Gone", (tmp / "gone").string()});
    CHECK(search("", said) == 0 && said.find("Empty: no GGUF models") != std::string::npos && said.find("Gone: no GGUF models") != std::string::npos,
          "An empty folder and one without access are no error");

    // What was written is read again, by a package here or by a source checkout from local.toml
    HydroXLConfig again;
    CHECK(again.load(data.string()) && again.external_dirs == first.external_dirs && again.external_dirs.size() == 3, "The folders are kept");
    std::vector<std::string> names;
    for (const auto& f : modelFiles(again)) names.push_back(fs::path(f).filename().string());
    std::sort(names.begin(), names.end());
    if (!near_top) names.pop_back();  // "too-deep.gguf"
    CHECK(names == std::vector<std::string>({"first.gguf", "fourth.gguf", "mmproj-first.gguf", "second.gguf", "third.gguf"}), "Their models are in the list");
    CHECK(contents(data / ".hydroxl" / "config.toml") == before, "config.toml of a source checkout is not touched, because Git tracks it");
    CHECK(again.searchOffered() && !again.ask_to_search, "The first offer is over");
    HydroXLConfig later;
    const std::string after = contents(data / ".hydroxl" / "config.toml");
    CHECK(later.load(data.string()) && !later.ask_to_search && after.find("# mine") != std::string::npos && after.size() == before.size() + 1,
          "Only that value changed");
    CHECK(contents(lm / "publisher" / "Model-GGUF" / "first.gguf") == "not read" && contents(downloads / "third.gguf") == "not read", "No model was changed");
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
    const auto cpu = parseReferences(R"({"references":[{"model":"a.gguf","machine":"m","version":"v1, CPU","backend":"cpu","tests":{"pp512":162.3}}]})", err);
    CHECK(cpu.size() == 1 && cpu[0].comparableTo("hydroxl_cpu") && !cpu[0].comparableTo("hydroxl_metal"), "A CPU is only compared with a CPU");
    for (const char* bad : {"{", "{}", R"({"references":[{"model":"a"}]})", R"({"references":[{"model":"a","machine":"m","version":"v","tests":{"pp512":"fast"}}]})"}) {
        err.clear();
        CHECK(parseReferences(bad, err).empty() && !err.empty(), "Broken references are rejected");
    }
}

void testModelNames() {
    CHECK(modelDisplayName("m/Qwen_Qwen3-Coder-Next-Q4_1-00001-of-00002.gguf") == "Qwen3-Coder-Next", "Split model, publisher and quantization removed");
    CHECK(modelDisplayName("m/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf") == "Qwen3-30B-A3B", "Single file");
    CHECK(modelDisplayName("m/Meta-Llama-3.1-8B-Instruct.Q4_K_M.gguf") == "Meta-Llama-3.1-8B-Instruct", "Dot before the quantization");
    CHECK(modelDisplayName("m/gemma_2b.gguf") == "gemma_2b", "An underscore alone is no publisher");
    CHECK(modelDisplayName("Mistral-Small/ggml-model-Q4_K_M.gguf") == "Mistral-Small", "A file called just model is named after its folder");
    CHECK(modelDisplayName("m/evil\x1b[2J.gguf").find('\x1b') == std::string::npos, "No control characters from file names");

    const std::vector<std::string> files = {"/m/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf", "/m/Qwen_Qwen3-Coder-Next-Q4_1-00001-of-00002.gguf", "/m/Qwen3-30B-A3B-Q3_K_M.gguf",
                                            "/m/Llama-3.2-3B-Instruct-Q4_K_M.gguf"};
    const auto only = [&](const char* wanted, size_t i) { const auto r = matchModelName(files, wanted); return r.size() == 1 && r[0] == files[i]; };
    CHECK(only("coder-next", 1) && only("Coder Next", 1) && only("CODERNEXT", 1) && only("qwen3-coder-next", 1), "Part of a name, in any spelling");
    CHECK(only("qwen3-30b-a3b-iq4_xs", 0) && only("Qwen3-30B-A3B-Q3_K_M", 2), "The quantization tells two files apart");
    CHECK(only("Qwen_Qwen3-Coder-Next-Q4_1-00001-of-00002.gguf", 1) && only("Qwen3-30B-A3B-Q3_K_M.gguf", 2), "File names");
    CHECK(matchModelName(files, "Qwen3-30B-A3B").size() == 2, "Two quantizations of a model are ambiguous");
    CHECK(matchModelName(files, "qwen3").size() == 3, "So is a family");
    CHECK(matchModelName(files, "qwen3-3").empty() && matchModelName(files, "3b-a3b").empty() && matchModelName(files, "qwen3-4b").empty() && matchModelName(files, "-").empty(),
          "Parts of words never match: another model must not be taken for the wanted one");
    CHECK(only("3b", 3), "3B is not 30B-A3B");

    for (const char* id : {"hydroxl_metal", "hydroxl_cpu", "hydroxl_vulkan", "metal", "cuda", "auto"}) {
        CHECK(normalizeBackendName(backendArgument(id)) == id, "A backend survives the command line: " << id);
    }
    const uint64_t GiB = 1ull << 30;
    CHECK(gpuMemoryGap(15 * GiB, 18 * GiB).empty() && !gpuMemoryGap(47 * GiB, 18 * GiB).empty() && !gpuMemoryGap(GiB, 0).empty(),
          "llama.cpp may not pin more than the GPU allows");
}

void testModelArguments() {
    CHECK(parseCliArgs({"bench", "coder-next"}).positional == std::vector<std::string>{"coder-next"}, "bench NAME");
    CHECK(parseCliArgs({"chat", "/a b/m.gguf", "--backend", "cpu"}).positional == std::vector<std::string>{"/a b/m.gguf"}, "chat PATH with options");
    CHECK(parseCliArgs({"bench"}).positional.empty() && parseCliArgs({"bench"}).model.empty(), "bench alone names no model");
    CHECK(parseCliArgs({"bench", "--all"}).all && !parseCliArgs({"bench", "--all"}).all_backends, "--all means every model");
    CHECK(parseCliArgs({"bench", "x", "--all-backends"}).all_backends, "--all-backends");
    for (const std::vector<std::string>& bad : std::vector<std::vector<std::string>>{{"bench", "x", "--all"}, {"bench", "--all", "--model", "x"}, {"bench", "--all", "--check"},
                                                                                    {"bench", ""}, {"chat", "--model", ""}, {"bench", "--new-prompts", "--same-prompt"}}) {
        CHECK(!parseCliArgs(bad).error.empty(), "Contradicting or empty arguments are refused");
    }
}

/// Files are only named like models here; modelFiles() does not open them.
void testSplitModels() {
    const fs::path tmp = fs::temp_directory_path() / "hydroxl_cli_split_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    for (const char* f : {"models/a/Big-Q4_1-00001-of-00003.gguf", "models/a/Big-Q4_1-00002-of-00003.gguf", "models/a/Big-Q4_1-00003-of-00003.gguf",
                          "models/b/Torn-00002-of-00002.gguf", "models/One.GGUF", "models/readme.txt", "models/a/Big-Q8_0-00001-of-00001.gguf"}) {
        fs::create_directories((tmp / f).parent_path(), ec);
        std::ofstream(tmp / f) << "x";
    }
    HydroXLConfig cfg;
    cfg.repo_root = tmp.string();
    cfg.model_dirs = {"models"};
    cfg.external_dirs = {"models/a"};
    const auto files = modelFiles(cfg);
    const auto has = [&](const char* name) { return std::count_if(files.begin(), files.end(), [&](const std::string& f) { return fs::path(f).filename() == name; }); };
    CHECK(files.size() == 4, "Four models, whatever the number of files, and no folder counted twice");
    CHECK(has("Big-Q4_1-00001-of-00003.gguf") == 1 && has("Big-Q4_1-00002-of-00003.gguf") == 0, "A split model is its first part");
    CHECK(has("Torn-00002-of-00002.gguf") == 1, "One without its first part is listed, to say what is missing");

    const std::string first = (tmp / "models/a/Big-Q4_1-00001-of-00003.gguf").lexically_normal().string();
    const auto one = [&](const std::string& wanted) { const auto r = findModel(cfg, wanted); return r.paths.size() == 1 && fs::equivalent(r.paths[0], first, ec); };
    CHECK(one(first) && one((tmp / "models/a/Big-Q4_1-00003-of-00003.gguf").string()), "The path of any part means the whole model");
    CHECK(one("models/a/Big-Q4_1-00001-of-00003.gguf") && one("big-q4_1"), "Relative path and name");
    CHECK(findModel(cfg, (tmp / "models/a").string()).paths.size() == 2, "A folder means the models in it");
    const auto gone = findModel(cfg, (tmp / "elsewhere/Big-Q4_1-00001-of-00003.gguf").string());
    CHECK(gone.paths.empty() && !gone.error.empty(), "A path that does not exist is never replaced by a model of the same name");
    const InstalledModel torn = describeModel((tmp / "models/b/Torn-00002-of-00002.gguf").string(), 2048);
    CHECK(!torn.usable() && !torn.problem().empty(), "An incomplete model cannot be used");
    fs::remove_all(tmp, ec);
}

using tui::Event;
using tui::Key;

std::vector<Event> decode(const std::string& bytes) {
    tui::InputDecoder d;
    std::vector<Event> out;
    Event e;
    for (char c : bytes) {  // one at a time, as a slow connection delivers them
        d.feed(&c, 1);
        while (d.next(e)) out.push_back(e);
    }
    if (d.timeout(e)) out.push_back(e);
    return out;
}

void testInputDecoder() {
    const auto key = [](const std::string& bytes, Key k) { const auto e = decode(bytes); return e.size() == 1 && e[0].key == k; };
    CHECK(key("\x1b[A", Key::UP) && key("\x1b[B", Key::DOWN) && key("\x1b[C", Key::RIGHT) && key("\x1b[D", Key::LEFT), "Arrow keys");
    CHECK(key("\x1bOA", Key::UP) && key("\x1bOB", Key::DOWN), "Arrow keys in application mode");
    CHECK(key("\x1b[5~", Key::PAGE_UP) && key("\x1b[6~", Key::PAGE_DOWN) && key("\x1b[H", Key::HOME) && key("\x1b[4~", Key::END), "Page, Home, End");
    CHECK(key("\r", Key::ENTER) && key("\n", Key::ENTER) && key("\x03", Key::INTERRUPT) && key("\x7f", Key::BACKSPACE), "Enter, Ctrl+C, Backspace");
    CHECK(key("\x1b", Key::ESCAPE), "Escape alone is the Escape key");
    CHECK(key("\x1b[<0;15", Key::NONE) && key("\x1b[", Key::NONE), "Half a mouse report is not the Escape key");
    const auto two = decode("\x1b\x1b[B");
    CHECK(two.size() == 2 && two[0].key == Key::ESCAPE && two[1].key == Key::DOWN, "Escape before an arrow key");
    const auto text = decode("12");
    CHECK(text.size() == 2 && text[0].key == Key::TEXT && text[0].text == '1' && text[1].text == '2', "Digits");

    const auto press = decode("\x1b[<0;15;9M"), both = decode("\x1b[<0;15;9M\x1b[<0;15;9m");
    CHECK(press.size() == 1 && press[0].key == Key::NONE, "Pressing the button does nothing yet");
    CHECK(both.size() == 2 && both[1].key == Key::CLICK && both[1].column == 15 && both[1].row == 9, "Releasing it is the click");
    CHECK(decode("\x1b[<2;15;9m")[0].key == Key::NONE && decode("\x1b[<35;15;9M")[0].key == Key::NONE, "Other buttons and movement are ignored");
    CHECK(key("\x1b[<64;1;1M", Key::UP) && key("\x1b[<65;1;1M", Key::DOWN), "Wheel");
    const auto old = decode(std::string("\x1b[M") + char(32 + 3) + char(32 + 15) + char(32 + 9));
    CHECK(old.size() == 1 && old[0].key == Key::CLICK && old[0].column == 15 && old[0].row == 9, "Mouse reports of old terminals");
    CHECK(tui::fit("abcdef", 4) == "abc\xE2\x80\xA6" && tui::fit("abcd", 4) == "abcd" && tui::width("\xE2\x80\xBA x") == 3, "Text is cut by characters, not bytes");
}

Event press(Key k) { Event e; e.key = k; return e; }
Event type(char c) { Event e; e.key = Key::TEXT; e.text = c; return e; }

InstalledModel fakeModel(const std::string& name, bool metal, bool cpu) {
    InstalledModel m;
    m.name = name;
    m.file.valid_gguf = true;
    m.file.architecture = "arch-of-" + name;
    m.file.context_length = 32768;
    m.backends = {{"hydroxl_metal", metal, metal ? "" : "no kernels"}, {"hydroxl_cpu", cpu, cpu ? "" : "no graph"}};
    return m;
}

int rowWith(const std::vector<tui::Row>& rows, const std::string& text) {
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].text.find(text) != std::string::npos) return static_cast<int>(i) + 1;
    }
    return 0;
}

Event clickOn(const std::vector<tui::Row>& rows, const std::string& text, int column = 5) {
    Event e;
    e.key = Key::CLICK;
    e.row = rowWith(rows, text);
    e.column = column;
    return e;
}

void testModelMenu() {
    std::vector<InstalledModel> models;
    for (int i = 1; i <= 12; ++i) models.push_back(fakeModel("model-" + std::string(1, static_cast<char>('a' + i - 1)), i != 3, i != 3));
    models[4] = fakeModel("model-e", false, true);

    ModelMenu m(models, "benchmark");
    CHECK(m.handle(press(Key::DOWN)) == MenuState::OPEN && m.current() == 1 && m.handle(press(Key::ENTER)) == MenuState::DONE, "Down and Enter select the second");
    CHECK(m.handle(press(Key::HOME)) == MenuState::OPEN && m.handle(press(Key::UP)) == MenuState::OPEN && m.current() == 0, "The list has a beginning");
    m.handle(press(Key::END));
    m.handle(press(Key::DOWN));
    CHECK(m.current() == 11, "And an end");
    m.handle(type('4'));
    CHECK(m.current() == 3, "A number moves there");
    m.handle(press(Key::UP));
    m.handle(type('1'));
    CHECK(m.current() == 0, "One digit");
    m.handle(type('2'));
    CHECK(m.current() == 11, "Two digits");
    m.handle(type('5'));
    CHECK(m.current() == 4, "125 does not exist, 5 does");
    for (Key k : {Key::ESCAPE, Key::INTERRUPT, Key::CLOSED}) CHECK(m.handle(press(k)) == MenuState::CANCELLED, "Escape, Ctrl+C and a closed terminal cancel");

    m.handle(press(Key::HOME));
    auto rows = m.render(200, 100);
    CHECK(rowWith(rows, "Architecture: arch-of-model-b") && rowWith(rows, "Backend: Metal + CPU") && rowWith(rows, "HYDROXL MODEL SELECTOR") == 1, "The list shows what is known");
    CHECK(m.handle(clickOn(rows, "model-d")) == MenuState::DONE && m.current() == 3, "A click selects");
    CHECK(m.handle(clickOn(rows, "Which model")) == MenuState::OPEN && m.current() == 3, "A click elsewhere does nothing");
    CHECK(m.handle(clickOn(rows, "Cannot be used")) == MenuState::OPEN && m.current() == 2 && m.message().find("no kernels") != std::string::npos,
          "A model that cannot run is not selected, and the reason is given");

    m.handle(press(Key::END));
    rows = m.render(16, 60);
    CHECK(rows.size() == 16 && rowWith(rows, "12. model-l") && !rowWith(rows, "1. model-a"), "A long list scrolls to the current model");
    CHECK(m.handle(clickOn(rows, "12. model-l")) == MenuState::DONE && m.current() == 11, "Clicks hit the right model after scrolling");
    m.handle(press(Key::HOME));
    CHECK(rowWith(m.render(16, 60), "1. model-a") == 4, "And back");

    ModelMenu metal(models, "chat with", "hydroxl_metal", 4);
    CHECK(metal.handle(press(Key::ENTER)) == MenuState::OPEN && metal.message().find("does not run on Metal") != std::string::npos,
          "A model is not offered on another backend than the requested one");
}

void testBenchForm() {
    BenchSettings s;
    s.backend = "hydroxl_metal";
    BenchForm f(fakeModel("m", true, true), s);
    auto rows = f.render(40, 100);
    for (const char* t : {"HYDROXL BENCHMARK CONFIGURATION", "Selected model:", "Backend:", "2048", "Warmup:", "Runs:", "256"}) CHECK(rowWith(rows, t), "Settings are shown: " << t);
    CHECK(f.handle(press(Key::ENTER)) == MenuState::DONE && f.settings().n_ctx == 2048 && f.settings().runs == 5 && f.settings().max_tokens == 256 && f.settings().warmup == 1,
          "Enter starts with the settings as they are");

    f.handle(press(Key::HOME));
    f.handle(press(Key::RIGHT));
    CHECK(f.settings().backend == "hydroxl_cpu", "Right changes the backend");
    f.handle(press(Key::DOWN));
    f.handle(press(Key::RIGHT));
    CHECK(f.settings().n_ctx == 4096, "The context doubles");
    for (int i = 0; i < 9; ++i) f.handle(press(Key::RIGHT));
    CHECK(f.settings().n_ctx == 32768, "Up to what the model allows");
    f.handle(press(Key::DOWN));
    f.handle(press(Key::LEFT));
    f.handle(press(Key::LEFT));
    CHECK(f.settings().warmup == 0, "No fewer than no warmup");
    f.handle(press(Key::DOWN));
    f.handle(type('1'));
    f.handle(type('2'));
    CHECK(f.settings().runs == 12, "Digits replace the value");
    f.handle(press(Key::BACKSPACE));
    f.handle(press(Key::BACKSPACE));
    CHECK(f.settings().runs == 0 && f.handle(press(Key::ENTER)) == MenuState::OPEN && !f.message().empty(), "No run at all is refused");
    f.handle(type('3'));
    rows = f.render(40, 100);
    const int tokens = rowWith(rows, "Generated tokens:");
    f.handle(clickOn(rows, "Generated tokens:", rows[static_cast<size_t>(tokens) - 1].less));
    CHECK(f.settings().max_tokens == 128, "A click on the arrow changes a value");
    CHECK(f.handle(clickOn(rows, "[ Start benchmark ]")) == MenuState::DONE && f.settings().runs == 3, "A click starts");
    CHECK(f.handle(press(Key::ESCAPE)) == MenuState::CANCELLED, "Escape cancels");

    BenchForm wrong(fakeModel("m", false, true), s);
    CHECK(wrong.handle(press(Key::ENTER)) == MenuState::OPEN && wrong.settings().backend == "hydroxl_metal" && wrong.message().find("no kernels") != std::string::npos,
          "A backend that cannot run the model is refused, not replaced");
    wrong.handle(press(Key::RIGHT));
    CHECK(wrong.settings().backend == "hydroxl_cpu" && wrong.handle(press(Key::ENTER)) == MenuState::DONE, "Until the user changes it");

    DiscoveredModel big;
    big.size_bytes = 1ull << 60;
    CHECK(!needsNewPrompts(big), "Only experts are read from disk");
    big.n_experts = 8;
    CHECK(needsNewPrompts(big), "A mixture-of-experts model larger than memory needs new prompts");
    big.size_bytes = 1;
    CHECK(!needsNewPrompts(big), "A small one does not");
}

} // namespace

int main() {
    std::cout << "=== test_hydroxl_cli ===\n";
    testModelNames();
    testModelArguments();
    testSplitModels();
    testInputDecoder();
    testModelMenu();
    testBenchForm();
    testCommandParsing();
    testSlashCommands();
    testBackendNormalization();
    testConfigAndModelDiscovery();
    testHome();
    testTelemetryAndBandwidthStubBehavior();
    testPerformanceObjectives();
    std::cout << "Passed: " << g_pass << ", Failed: " << g_fail << "\n";
    return g_fail == 0 ? 0 : 1;
}
