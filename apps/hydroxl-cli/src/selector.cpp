// apps/hydroxl-cli/src/selector.cpp
#include "selector.h"

#include "home.h"

#include "terminal.h"

#include "hardware/MemoryTelemetry.h"

#include <algorithm>
#include <filesystem>
#include <iostream>

namespace fs = std::filesystem;

namespace hydroxl_cli {

using tui::Event;
using tui::Key;
using tui::Row;
using tui::Style;
using term::printable;

namespace {

constexpr int kMaxRuns = 100, kMaxContext = 1 << 20;

std::string sizeOf(const DiscoveredModel& m) {
    return term::formatBytes(m.size_bytes) + (m.parts > 1 ? " in " + std::to_string(m.parts) + " files" : "");
}

/// Why `m` cannot be selected, or "".
std::string refusal(const InstalledModel& m, const std::string& backend) {
    if (!m.usable()) return m.name + " cannot be used: " + printable(m.problem());
    if (backend.empty() || backend == "auto") return "";
    const auto* b = m.backend(backend);
    if (b && b->usable) return "";
    return m.name + " does not run on " + backendLabel(backend) + ": " + (b ? printable(b->reason) : "not available in this build or on this machine");
}

/// Keeps header and footer and as much of the middle as fits, with `current` visible.
std::vector<Row> layout(const std::vector<Row>& head, const std::vector<Row>& list, const std::vector<Row>& foot, int rows, int current, size_t& first) {
    const size_t room = static_cast<size_t>(std::max<long>(1, rows - static_cast<long>(head.size() + foot.size())));
    size_t from = 0, to = 0;
    for (size_t i = 0; i < list.size(); ++i) {
        if (list[i].item != current) continue;
        if (to == 0) from = i;
        to = i + 1;
    }
    if (to > first + room) first = to - room;
    if (from < first) first = from;
    if (list.size() <= room) first = 0;
    else first = std::min(first, list.size() - room);
    std::vector<Row> out = head;
    for (size_t i = first; i < std::min(list.size(), first + room); ++i) out.push_back(list[i]);
    out.insert(out.end(), foot.begin(), foot.end());
    return out;
}

/// Breaks a message at spaces, so that the whole reason can be read.
void addWrapped(std::vector<Row>& out, const std::string& text, int columns, const std::string& indent, Style style, int item = -1) {
    const int room = std::max(20, columns - 2 - tui::width(indent));
    std::string line;
    size_t at = 0;
    while (at < text.size()) {
        const size_t end = std::min(text.find(' ', at), text.size());
        const std::string word = text.substr(at, end - at);
        if (!line.empty() && tui::width(line) + 1 + tui::width(word) > room) {
            out.push_back({indent + line, style, item});
            line.clear();
        }
        line += (line.empty() ? "" : " ") + word;
        at = end + 1;
    }
    out.push_back({indent + line, style, item});
}

const Row* rowAt(const std::vector<Row>& drawn, int row) {
    return row >= 1 && static_cast<size_t>(row) <= drawn.size() ? &drawn[static_cast<size_t>(row) - 1] : nullptr;
}

} // namespace

// ---------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------

ModelMenu::ModelMenu(std::vector<InstalledModel> models, std::string purpose, std::string backend, size_t current)
    : models_(std::move(models)), purpose_(std::move(purpose)), backend_(std::move(backend)),
      current_(models_.empty() ? 0 : std::min(current, models_.size() - 1)) {}

void ModelMenu::move(long by) {
    const long n = static_cast<long>(models_.size());
    if (n > 0) current_ = static_cast<size_t>(std::clamp(static_cast<long>(current_) + by, 0L, n - 1));
}

MenuState ModelMenu::choose() {
    if (models_.empty()) return MenuState::OPEN;
    message_ = refusal(models_[current_], backend_);
    return message_.empty() ? MenuState::DONE : MenuState::OPEN;
}

MenuState ModelMenu::handle(const Event& e) {
    if (e.key == Key::NONE) return MenuState::OPEN;
    message_.clear();
    if (e.key == Key::TEXT && e.text >= '0' && e.text <= '9') {
        // "1" then "2" means 12 if there are that many, otherwise 2.
        for (std::string t : {typed_ + e.text, std::string(1, e.text)}) {
            const unsigned long n = std::stoul(t);
            if (n < 1 || n > models_.size()) continue;
            current_ = n - 1;
            typed_ = t;
            return MenuState::OPEN;
        }
        typed_.clear();
        return MenuState::OPEN;
    }
    typed_.clear();
    switch (e.key) {
        case Key::UP:        move(-1); break;
        case Key::DOWN:      move(1); break;
        case Key::PAGE_UP:   move(-5); break;
        case Key::PAGE_DOWN: move(5); break;
        case Key::HOME:      move(-static_cast<long>(models_.size())); break;
        case Key::END:       move(static_cast<long>(models_.size())); break;
        case Key::ENTER:     return choose();
        case Key::CLICK:
            if (const Row* r = rowAt(drawn_, e.row); r && r->item >= 0) {
                current_ = static_cast<size_t>(r->item);
                return choose();
            }
            break;
        case Key::ESCAPE: case Key::INTERRUPT: case Key::CLOSED: return MenuState::CANCELLED;
        case Key::TEXT:      return e.text == 'q' ? MenuState::CANCELLED : MenuState::OPEN;
        default: break;
    }
    return MenuState::OPEN;
}

std::vector<Row> ModelMenu::render(int rows, int columns) {
    std::vector<Row> head = {{"HYDROXL MODEL SELECTOR", Style::TITLE},
                             {"Which model do you want to " + purpose_ + "?"},
                             {""}};
    std::vector<Row> list;
    const size_t digits = std::to_string(models_.size()).size();
    for (size_t i = 0; i < models_.size(); ++i) {
        const InstalledModel& m = models_[i];
        const bool current = i == current_, possible = refusal(m, backend_).empty();
        const int item = static_cast<int>(i);
        const Style detail = current ? Style::PLAIN : Style::DIM;
        std::string number = std::to_string(i + 1);
        number.insert(0, digits - number.size(), ' ');
        const std::string indent(digits + 4, ' ');
        list.push_back({(current ? "\xE2\x80\xBA " : "  ") + number + ". " + m.name, current ? Style::CURRENT : possible ? Style::PLAIN : Style::DIM, item});
        if (m.file.valid_gguf) {
            list.push_back({indent + "Architecture: " + printable(m.file.architecture), detail, item});
            list.push_back({indent + "Quantization: " + printable(m.file.quantization), detail, item});
        }
        list.push_back({indent + "Size: " + sizeOf(m.file), detail, item});
        if (m.usable()) list.push_back({indent + "Backend: " + m.usableBackends(), detail, item});
        else addWrapped(list, "Cannot be used: " + printable(m.problem()), columns, indent, Style::WARNING, item);
        list.push_back({""});
    }
    const char* keys = "\xE2\x86\x91/\xE2\x86\x93 or number: move   Enter or click: select   Esc: cancel";
    std::vector<Row> foot;
    addWrapped(foot, message_, columns, "", Style::WARNING);
    foot.push_back({tui::width(keys) < columns ? keys : "Enter: select   Esc: cancel", Style::DIM});
    drawn_ = layout(head, list, foot, rows, static_cast<int>(current_), first_row_);
    return drawn_;
}

// ---------------------------------------------------------------------------
// Benchmark settings
// ---------------------------------------------------------------------------

BenchForm::BenchForm(InstalledModel model, BenchSettings settings) : model_(std::move(model)), s_(std::move(settings)) {}

int* BenchForm::number(int field) {
    switch (field) {
        case CONTEXT: return &s_.n_ctx;
        case WARMUP:  return &s_.warmup;
        case RUNS:    return &s_.runs;
        case TOKENS:  return &s_.max_tokens;
        default:      return nullptr;
    }
}

void BenchForm::change(int by) {
    typing_ = false;
    if (field_ == PROMPTS) {
        s_.new_prompts = !s_.new_prompts;
    } else if (field_ == BACKEND) {
        // Only backends that can run this model. One that was asked for and cannot stays until the user changes it.
        std::vector<std::string> ids;
        for (const auto& b : model_.backends) {
            if (b.usable) ids.push_back(b.id);
        }
        if (ids.empty()) return;
        const auto at = std::find(ids.begin(), ids.end(), s_.backend);
        const long n = static_cast<long>(ids.size()), i = at == ids.end() ? (by > 0 ? -1 : 0) : static_cast<long>(at - ids.begin());
        s_.backend = ids[static_cast<size_t>(((i + by) % n + n) % n)];
    } else if (field_ == CONTEXT || field_ == TOKENS) {
        int& v = *number(field_);
        const int most = field_ == CONTEXT && model_.file.context_length ? static_cast<int>(std::min<uint32_t>(model_.file.context_length, kMaxContext)) : kMaxContext;
        int next = 1;
        while (next < v) next *= 2;                  // next power of two at or above
        if (by > 0) next = next == v ? v * 2 : next;
        else next = std::max(1, next / 2);
        v = std::min(next, most);
    } else if (int* v = number(field_)) {
        *v = std::clamp(*v + by, field_ == WARMUP ? 0 : 1, kMaxRuns);
    }
}

MenuState BenchForm::start() {
    typing_ = false;
    const auto* b = model_.backend(s_.backend);
    if (!b || !b->usable) {
        message_ = refusal(model_, s_.backend);
        field_ = BACKEND;
        return MenuState::OPEN;
    }
    const auto wrong = [&](int field, const std::string& why) {
        message_ = why;
        field_ = field;
        return MenuState::OPEN;
    };
    const int most = model_.file.context_length ? static_cast<int>(std::min<uint32_t>(model_.file.context_length, kMaxContext)) : kMaxContext;
    if (s_.n_ctx < 16 || s_.n_ctx > most) return wrong(CONTEXT, "The context of this model can be 16 to " + std::to_string(most) + " tokens.");
    if (s_.warmup > kMaxRuns) return wrong(WARMUP, "At most " + std::to_string(kMaxRuns) + " warmup runs.");
    if (s_.runs < 1 || s_.runs > kMaxRuns) return wrong(RUNS, "1 to " + std::to_string(kMaxRuns) + " runs.");
    if (s_.max_tokens < 1 || s_.max_tokens >= s_.n_ctx) return wrong(TOKENS, "Generated tokens and the prompt must fit into the context: 1 to " + std::to_string(s_.n_ctx - 1) + ".");
    return MenuState::DONE;
}

MenuState BenchForm::handle(const Event& e) {
    if (e.key == Key::NONE) return MenuState::OPEN;
    message_.clear();
    int* value = number(field_);
    switch (e.key) {
        case Key::UP:    field_ = (field_ + FIELDS - 1) % FIELDS; typing_ = false; break;
        case Key::DOWN:  field_ = (field_ + 1) % FIELDS; typing_ = false; break;
        case Key::HOME: case Key::PAGE_UP:   field_ = 0; typing_ = false; break;
        case Key::END: case Key::PAGE_DOWN:  field_ = START; typing_ = false; break;
        case Key::LEFT:  change(-1); break;
        case Key::RIGHT: change(1); break;
        case Key::ENTER: return start();
        case Key::BACKSPACE:
            if (value) { *value /= 10; typing_ = true; }
            break;
        case Key::TEXT:
            if (e.text == 'q') return MenuState::CANCELLED;
            if (value && e.text >= '0' && e.text <= '9') {
                if (!typing_) *value = 0;
                typing_ = true;
                if (*value < kMaxContext) *value = 10 * *value + (e.text - '0');
            }
            break;
        case Key::CLICK:
            if (const Row* r = rowAt(drawn_, e.row); r && r->item >= 0) {
                field_ = r->item;
                typing_ = false;
                if (field_ == START) return start();
                if (r->less > 0 && e.column >= r->less - 1 && e.column <= r->less + 1) change(-1);
                else if (r->more > 0 && e.column >= r->more - 1 && e.column <= r->more + 1) change(1);
            }
            break;
        case Key::ESCAPE: case Key::INTERRUPT: case Key::CLOSED: return MenuState::CANCELLED;
        default: break;
    }
    return MenuState::OPEN;
}

std::vector<Row> BenchForm::render(int rows, int columns) {
    std::vector<Row> head = {{"HYDROXL BENCHMARK CONFIGURATION", Style::TITLE}, {""},
                             {"  Selected model:    " + model_.name},
                             {"                     " + printable(model_.file.architecture) + ", " + printable(model_.file.quantization) + ", " + sizeOf(model_.file), Style::DIM}};
    const auto* b = model_.backend(s_.backend);
    const std::string values[FIELDS] = {
        backendLabel(s_.backend) + (b && b->usable ? "" : " (cannot run this model)"),
        std::to_string(s_.n_ctx), std::to_string(s_.warmup), std::to_string(s_.runs), std::to_string(s_.max_tokens),
        s_.new_prompts ? "new every run" : "same every run", ""};
    const char* names[FIELDS] = {"Backend:", "Context:", "Warmup:", "Runs:", "Generated tokens:", "Prompts:", ""};
    std::vector<Row> list;
    for (int f = 0; f < START; ++f) {
        Row r;
        std::string name = names[f];
        name.resize(19, ' ');
        r.text = (f == field_ ? "\xE2\x80\xBA " : "  ") + name;
        r.less = tui::width(r.text) + 1;
        r.text += "\xE2\x80\xB9 " + values[f] + (f == field_ && typing_ ? "_" : "") + " ";
        r.more = tui::width(r.text) + 1;
        r.text += "\xE2\x80\xBA";
        r.style = f == field_ ? Style::CURRENT : Style::PLAIN;
        r.item = f;
        list.push_back(r);
    }
    list.push_back({""});
    list.push_back({std::string(field_ == START ? "\xE2\x80\xBA " : "  ") + "[ Start benchmark ]", field_ == START ? Style::CURRENT : Style::PLAIN, START});
    std::string note;
    if (field_ == PROMPTS) note = s_.new_prompts ? "Different subjects, as in normal use." : needsNewPrompts(model_.file) ? "This model is larger than memory: a repeated prompt makes it look faster than it is." : "";
    const char* keys = "\xE2\x86\x91/\xE2\x86\x93: move   \xE2\x86\x90/\xE2\x86\x92, digits or click: change   Enter: start   Esc: cancel";
    std::vector<Row> foot = {{""}};
    addWrapped(foot, message_.empty() ? note : message_, columns, "", message_.empty() ? Style::DIM : Style::WARNING);
    foot.push_back({tui::width(keys) < columns ? keys : "Enter: start   Esc: cancel", Style::DIM});
    size_t first = 0;
    drawn_ = layout(head, list, foot, rows, field_, first);
    return drawn_;
}

// ---------------------------------------------------------------------------
// Asking
// ---------------------------------------------------------------------------

namespace {

template <typename Menu>
MenuState runMenu(Menu& menu) {
    tui::Screen screen;
    if (!screen.ok()) return MenuState::CANCELLED;
    MenuState s = MenuState::OPEN;
    while (s == MenuState::OPEN) {
        screen.draw(menu.render(screen.rows(), screen.columns()));
        s = menu.handle(screen.read());
    }
    return s;
}

void fail(const std::string& why) { std::cerr << term::red() << "Error: " << why << term::reset() << "\n"; }

void listModels(const std::vector<InstalledModel>& models) {
    for (size_t i = 0; i < models.size(); ++i) {
        std::cerr << "  " << i + 1 << ". " << models[i].name << " (" << printable(models[i].file.quantization) << ", " << sizeOf(models[i].file) << ", "
                  << (models[i].usable() ? models[i].usableBackends() : "cannot be used") << ")\n";
    }
}

/// For terminals without cursor control: a numbered list and a line of input.
MenuState askForNumber(const std::vector<InstalledModel>& models, const std::string& backend, size_t& index) {
    std::cerr << "HYDROXL MODEL SELECTOR\n";
    listModels(models);
    std::string line;
    while (true) {
        std::cerr << "Number of the model (empty to cancel): " << std::flush;
        if (!std::getline(std::cin, line)) return MenuState::CANCELLED;
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty()) return MenuState::CANCELLED;
        if (line.size() > 4 || line.find_first_not_of("0123456789") != std::string::npos) continue;
        index = std::stoul(line);
        if (index < 1 || index > models.size()) continue;
        --index;
        const std::string why = refusal(models[index], backend);
        if (why.empty()) return MenuState::DONE;
        std::cerr << why << "\n";
    }
}

Choice pick(std::vector<InstalledModel> models, const std::string& purpose, const std::string& backend, size_t current, InstalledModel& out) {
    size_t index = current;
    MenuState s;
    if (tui::Screen::available()) {
        ModelMenu menu(models, purpose, backend, current);
        s = runMenu(menu);
        index = menu.current();
    } else {
        s = askForNumber(models, backend, index);
    }
    if (s != MenuState::DONE) {
        std::cerr << "Cancelled. No model was loaded.\n";
        return Choice::CANCELLED;
    }
    out = std::move(models[index]);
    return Choice::SELECTED;
}

} // namespace

bool needsNewPrompts(const DiscoveredModel& m) {
    const uint64_t memory = agr::MemoryTelemetry::captureSystem().total_physical_bytes;
    return m.n_experts > 0 && memory > 0 && m.size_bytes >= memory;
}

Choice chooseModel(const HydroXLConfig& cfg, const ParsedCommand& cmd, const std::string& purpose, InstalledModel& out, bool* listed) {
    if (listed) *listed = false;
    const int n_ctx = cmd.n_ctx > 0 ? cmd.n_ctx : cmd.command == "bench" ? cfg.bench_context_length : cfg.context_length > 0 ? cfg.context_length : kSmallestContext;
    if (cmd.positional.size() + (cmd.model.empty() ? 0 : 1) > 1) {
        fail("name one model. A name or path with spaces needs quotes.");
        return Choice::FAILED;
    }
    const std::string wanted = !cmd.model.empty() ? cmd.model : cmd.positional.empty() ? "" : cmd.positional[0];
    const std::string backend = cmd.backend.empty() ? "" : normalizeBackendName(cmd.backend);
    if (!cmd.backend.empty() && backend.empty()) {
        fail("unknown backend '" + cmd.backend + "'. There are: auto, metal, cpu, llama.cpp, vulkan, cuda.");
        return Choice::FAILED;
    }
    const bool can_ask = term::isInteractive();

    std::vector<InstalledModel> models;
    size_t current = 0;
    if (!wanted.empty()) {
        const ModelLookup found = findModel(cfg, wanted);
        if (found.paths.empty()) {
            fail(found.error);
            return Choice::FAILED;
        }
        for (const auto& p : found.paths) models.push_back(describeModel(p, n_ctx));
        if (models.size() == 1) {
            if (const std::string why = refusal(models[0], backend); !why.empty()) {
                fail(why);
                return Choice::FAILED;
            }
            out = std::move(models[0]);
            return Choice::SELECTED;
        }
        if (!can_ask) {
            fail("'" + wanted + "' fits several models. Be more specific, or give the path:");
            listModels(models);
            return Choice::FAILED;
        }
    } else {
        if (can_ask) std::cerr << term::dim() << "Looking for models..." << term::reset() << "\r" << std::flush;
        models = installedModels(cfg, n_ctx);
        if (can_ask) std::cerr << "                     \r" << std::flush;
        if (models.empty()) {
            std::string dirs;
            for (const auto& list : {cfg.model_dirs, cfg.external_dirs}) {
                for (const auto& d : list) dirs += (dirs.empty() ? "" : ", ") + cfg.resolvePath(d);
            }
            fail("no GGUF models are installed in " + dirs + ".");
            std::cerr << howToGetAModel(cfg);
            return Choice::FAILED;
        }
        if (!can_ask) {
            if (models.size() == 1 && refusal(models[0], backend).empty()) {
                out = std::move(models[0]);
                return Choice::SELECTED;
            }
            fail("no model was named, and there is no terminal to ask on. Add one of these, for example: hydroxl " + cmd.command + " \"" + models[0].name + "\"");
            listModels(models);
            return Choice::FAILED;
        }
        std::error_code ec;
        const fs::path standard = cfg.resolvePath(cfg.default_model);
        for (size_t i = 0; i < models.size(); ++i) {
            if (fs::equivalent(standard, models[i].file.path, ec) && !ec) current = i;
        }
    }
    if (listed) *listed = true;
    return pick(std::move(models), purpose, backend, current, out);
}

Choice configureBench(const InstalledModel& model, BenchSettings& settings) {
    if (!tui::Screen::available()) return Choice::SELECTED;
    BenchForm form(model, settings);
    if (runMenu(form) != MenuState::DONE) {
        std::cerr << "Cancelled. No model was loaded.\n";
        return Choice::CANCELLED;
    }
    settings = form.settings();
    return Choice::SELECTED;
}

} // namespace hydroxl_cli
