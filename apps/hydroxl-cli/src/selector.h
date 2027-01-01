// apps/hydroxl-cli/src/selector.h
// Choosing a model, and the settings of a benchmark, before anything is loaded.
#pragma once

#include "commands.h"
#include "model_library.h"
#include "tui.h"

#include <cstdint>
#include <string>
#include <vector>

namespace hydroxl_cli {

enum class MenuState { OPEN, DONE, CANCELLED };

/// The list of models. Arrow keys, wheel and numbers move; Enter or a click selects; Escape cancels.
class ModelMenu {
public:
    /// `purpose` completes "Which model do you want to ...?". With `backend`, only models that run there can be selected.
    ModelMenu(std::vector<InstalledModel> models, std::string purpose, std::string backend = "", size_t current = 0);

    MenuState handle(const tui::Event& e);
    std::vector<tui::Row> render(int rows, int columns);
    size_t current() const { return current_; }
    const std::string& message() const { return message_; }

private:
    MenuState choose();
    void move(long by);

    std::vector<InstalledModel> models_;
    std::string purpose_, backend_, message_, typed_;
    size_t current_;
    size_t first_row_ = 0;           ///< Of the list, when it is longer than the window
    std::vector<tui::Row> drawn_;
};

struct BenchSettings {
    std::string backend;  ///< "hydroxl_metal"
    int  n_ctx = 2048, warmup = 1, runs = 5, max_tokens = 256;
    bool new_prompts = false;
};

/// The settings of a benchmark. Up and down move, left and right or digits change, Enter starts, Escape cancels.
class BenchForm {
public:
    BenchForm(InstalledModel model, BenchSettings settings);

    MenuState handle(const tui::Event& e);
    std::vector<tui::Row> render(int rows, int columns);
    const BenchSettings& settings() const { return s_; }
    const std::string& message() const { return message_; }

private:
    enum Field { BACKEND, CONTEXT, WARMUP, RUNS, TOKENS, PROMPTS, START, FIELDS };
    int* number(int field);
    void change(int by);
    MenuState start();

    InstalledModel model_;
    BenchSettings s_;
    int field_ = START;
    bool typing_ = false;
    std::string message_;
    std::vector<tui::Row> drawn_;
};

/// Whether a benchmark of this model should use a new prompt in every run. A model larger than memory reads experts
/// from disk; repeating one prompt would find them all in memory, which normal use does not.
bool needsNewPrompts(const DiscoveredModel& m);

enum class Choice { SELECTED, CANCELLED, FAILED };
/// What a command returns after CANCELLED, as after Ctrl+C.
inline constexpr int kCancelled = 130;

/// The model for `cmd`: the one it names, or the one selected from the list. Nothing else is ever used instead: without
/// a terminal to ask on, several models and no name are an error. `listed` tells whether the list was shown.
Choice chooseModel(const HydroXLConfig& cfg, const ParsedCommand& cmd, const std::string& purpose, InstalledModel& out, bool* listed = nullptr);

/// Shows the settings and lets the user change them.
Choice configureBench(const InstalledModel& model, BenchSettings& settings);

} // namespace hydroxl_cli
