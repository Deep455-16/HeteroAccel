// tests/generation/test_response_completion.cpp
// How replies end, for any model and backend: completion status, repeated text, context limits, and answers of more than
// 1,024 tokens from small real models (random weights) on every backend that runs here.
//
//   test_response_completion [moe.gguf]          all tests; the MoE model is for the Metal backend
//   test_response_completion --reply MODEL PROMPT [backend] [ctx] [seed] [max_tokens]
//                                                one reply from an installed model, checked against its raw output
#include "mini_test.h"
#include "gguf_fixture.h"

#include "generation/Completion.h"
#include "generation/ConversationManager.h"
#include "generation/ConversationRecall.h"
#include "generation/GenerationBudget.h"
#include "generation/RepetitionFilter.h"
#include "hardware/MemoryTelemetry.h"
#include "hydroxl/GGUFLoader.h"
#include "hydroxl/HydroXLSampler.h"
#include "orchestration/HardwareDetector.h"
#include "orchestration/HydroXLEngineAdapter.h"
#include "orchestration/LlamaCppEngineAdapter.h"
#include "orchestration/ResponseGenerator.h"

#include <cstdlib>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <random>

using namespace agr;
using namespace agr::generation;
using namespace agr::orchestration;

namespace {

const std::string P = "The product is computed by multiplying each digit in turn. We then add the partial results together, "
                      "taking care of the carries. This gives the final value.\n\n";
const std::string Q = "Another method uses a table of squares, which trades memory for speed. It was common before calculators "
                      "were cheap enough for everybody to own.\n\n";
const std::string CODE = "```python\ndef add(a, b):\n    # adds two numbers and returns the result\n    total = a + b\n"
                         "    print('the total is', total)\n    return total\n```\n";

std::string trimEnd(const std::string& s) {
    const size_t e = s.find_last_not_of(" \n");
    return e == std::string::npos ? "" : s.substr(0, e + 1);
}

// ---------------------------------------------------------------------------
void testStatus() {
    AGR_CHECK(completionOf(finish::kEos, true) == Completion::COMPLETED_EOS);
    AGR_CHECK(completionOf(finish::kStopSequence, true) == Completion::COMPLETED_STOP_SEQUENCE);
    AGR_CHECK(completionOf(finish::kMaxTokens, true) == Completion::USER_TOKEN_LIMIT_REACHED);
    AGR_CHECK(completionOf(finish::kTimeBudget, true) == Completion::TIME_LIMIT_REACHED);
    AGR_CHECK(completionOf(finish::kContextLimit, true) == Completion::CONTEXT_EXHAUSTED);
    AGR_CHECK(completionOf(finish::kContextLimit, false) == Completion::CONTEXT_EXHAUSTED);
    AGR_CHECK(completionOf(finish::kCancelled, false) == Completion::USER_INTERRUPTED);
    AGR_CHECK(completionOf(finish::kError, false) == Completion::BACKEND_ERROR);
    // An engine that failed or does not say why it stopped has not finished.
    AGR_CHECK(completionOf(finish::kEos, false) == Completion::BACKEND_ERROR);
    AGR_CHECK(completionOf("", true) == Completion::BACKEND_ERROR && completionOf("", false) == Completion::BACKEND_ERROR);
    int complete = 0;
    for (auto c : {Completion::COMPLETED_EOS, Completion::COMPLETED_STOP_SEQUENCE, Completion::USER_INTERRUPTED,
                   Completion::USER_TOKEN_LIMIT_REACHED, Completion::TIME_LIMIT_REACHED, Completion::CONTEXT_EXHAUSTED,
                   Completion::REPETITION_STOPPED, Completion::BACKEND_ERROR}) complete += isComplete(c);
    AGR_CHECK(complete == 2);

    int n = 7;
    AGR_CHECK(parseTokenLimit("unlimited", n) && n == kUntilDone);
    AGR_CHECK(parseTokenLimit("8192", n) && n == 8192);
    AGR_CHECK(parseTokenLimit("Auto", n) && n == kUntilDone);
    AGR_CHECK(parseTokenLimit("-1", n) && n == kUntilDone);
    n = 7;
    for (const char* bad : {"", "0", "-5", "12abc", "1e3", "99999999999", "many"}) AGR_CHECK(!parseTokenLimit(bad, n) && n == 7);
    AGR_CHECK(tokenLimitText(kUntilDone) == "unlimited" && tokenLimitText(2048) == "2048");

    AGR_CHECK(replyRoom(kUntilDone, 100, 4096).tokens == 3997 && replyRoom(kUntilDone, 100, 4096).reason == std::string(finish::kContextLimit));
    AGR_CHECK(replyRoom(8192, 100, 4096).tokens == 3997 && replyRoom(8192, 100, 4096).reason == std::string(finish::kContextLimit));
    AGR_CHECK(replyRoom(2048, 100, 4096).tokens == 2048 && replyRoom(2048, 100, 4096).reason == std::string(finish::kMaxTokens));
    AGR_CHECK(replyRoom(0, 100, 4096).tokens == 16);
    AGR_CHECK(replyRoom(kUntilDone, 4096, 4096).tokens == 0);

    // A failed forward pass is not a choice of token 0.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float bad[3] = {nan, nan, nan}, good[3] = {nan, 1.0f, 0.5f};
    const uint32_t ids[3] = {5, 6, 7};
    for (float t : {0.0f, 0.8f}) {
        hydroxl::SamplerParams sp;
        sp.temperature = t;
        sp.top_p = 0.1f;
        hydroxl::HydroXLSampler s(sp);
        AGR_CHECK(s.sample(bad, 3, {}) == hydroxl::TOKEN_INVALID && s.sample(good, 3, {}) == 1);
        AGR_CHECK(s.sampleCandidates(bad, ids, 3) == hydroxl::TOKEN_INVALID && s.sampleCandidates(good, ids, 3) == 6);
    }
}

// ---------------------------------------------------------------------------
struct Filtered {
    std::string shown;
    bool looping, clean;
    int passages, code;
};

Filtered filter(const std::string& in, size_t step, bool requested = false) {
    std::string shown;
    RepetitionFilter f([&](const std::string& s) { shown += s; }, requested);
    for (size_t i = 0; i < in.size() && !f.feed(in.substr(i, step)); i += step) {}
    f.finish();
    if (shown != f.text()) shown = "text() is not what was shown";
    return {shown, f.looping(), f.clean(), f.passagesLeftOut(), f.codeBlocksLeftOut()};
}

/// The same for every way the text may be cut into pieces. Blank lines at the end do not matter.
bool shows(const std::string& in, const std::string& want, bool loop = false) {
    for (size_t step : {size_t(1), size_t(2), size_t(3), size_t(7), size_t(50), size_t(100000)}) {
        const auto got = filter(in, step);
        if (trimEnd(got.shown) == trimEnd(want) && got.looping == loop) continue;
        std::cerr << "in steps of " << step << ", looping " << got.looping << ":\n" << got.shown << "\n--- expected:\n" << want << "\n";
        return false;
    }
    return true;
}

void testRepeatsLeftOut() {
    AGR_CHECK(shows(P + Q + P + "Done here.", P + Q + "Done here."));
    AGR_CHECK(shows(P + Q + P, P + Q));
    AGR_CHECK(shows(P + "Here is the code:\n\n" + CODE + "\n" + Q + "Here is the code:\n\n" + CODE + "\nThat is all.",
                    P + "Here is the code:\n\n" + CODE + "\n" + Q + "Here is the code:\n\nThat is all."));
    AGR_CHECK(shows(CODE + CODE.substr(0, CODE.size() - 1), CODE));
    AGR_CHECK(shows("## Intro\n\n" + P + Q + "## Intro\n\n" + P + "New text follows here.\n", "## Intro\n\n" + P + Q + "New text follows here.\n"));
    AGR_CHECK(shows("The exact answer is not known. The exact answer is not known. So we guess.", "The exact answer is not known. So we guess."));
    const auto one = filter(P + Q + P + CODE + CODE + "Done.", 4);
    AGR_CHECK(one.passages == 1 && one.code == 1 && !one.looping);

    // Nothing but repeats: a loop, noticed before any of it is shown.
    AGR_CHECK(shows(P + P + P + P, P, true));
    AGR_CHECK(shows(P + CODE + Q + P + CODE + Q + P + CODE + Q, P + CODE + Q, true));
    AGR_CHECK(shows("We start. The exact answer is not known. The exact answer is not known. The exact answer is not known. The",
                    "We start. The exact answer is not known. ", true));
    AGR_CHECK(filter(P + P + P, 1).clean);
    // A new heading alone does not make the same text new.
    AGR_CHECK(shows("## Introduction\n\n" + P + "## Method\n\n" + Q + "## Conclusion\n\n" + P, "## Introduction\n\n" + P + "## Method\n\n" + Q + "## Conclusion\n\n"));
    std::string word = "Now def test_stack_after";
    for (int i = 0; i < 40; ++i) word += "_pops_and_pushes_and_peeks_and";
    AGR_CHECK(filter(word, 3).looping && filter(word, 3).shown.size() < 200);
    const std::string zh = "首先我们需要准备面粉和水。然后把它们混合在一起，揉成一个光滑的面团。";
    AGR_CHECK(shows(zh + zh + zh + zh, zh, true));
    // Loops of another shape are still LoopGuard's, and less of them is shown than it needs to be sure.
    std::string phrase = "First some text. ";
    for (int i = 0; i < 30; ++i) phrase += "and then the result is ";
    const auto p = filter(phrase, 3);
    AGR_CHECK(p.looping && !p.clean && p.shown.size() < 130);
    AGR_CHECK(filter(phrase, 3, true).shown == phrase && filter(P + P + P, 3, true).shown == P + P + P);
}

/// Lists that go round in circles with new numbers, or in another order each time
void testLists() {
    const std::vector<std::string> steps = {"Check that every cable is firmly connected to the board.", "Restart the router and look for the green light.",
                                            "Open the settings and look for the network name.", "Type the password exactly as it is printed below.",
                                            "Ask the provider whether there is an outage nearby.", "Move the router closer to the computer if possible."};
    const auto list = [&](const std::vector<std::vector<int>>& rounds, const std::string& between = "\n") {
        std::string s = "Try this:\n\n";
        int number = 0;
        for (const auto& round : rounds) for (int i : round) s += std::to_string(++number) + ". " + steps[static_cast<size_t>(i)] + between;
        return s;
    };
    const std::vector<int> all = {0, 1, 2, 3, 4, 5};
    for (const char* between : {"\n", "\n\n"}) {
        const std::string once = list({all}, between);
        AGR_CHECK(shows(list({all, all, all, all, all}, between), once, true));
        AGR_CHECK(shows(list({all, {3, 1, 5, 0, 2, 4}, {2, 4, 1, 0, 5, 3}, {1, 0, 3, 5, 4, 2}}, between), once, true));
        AGR_CHECK(shows(list({{0, 1}, {2, 3, 4, 5}, {5, 3, 4, 2}, {4, 2, 3, 5}, {2, 3, 4, 5}}, between), once, true));
    }
    std::string bullets = "Try this:\n";
    for (int i : {0, 1, 2, 3, 2, 0, 3, 1, 1, 3, 0, 2, 3, 2}) bullets += "  - " + steps[static_cast<size_t>(i)] + "\n";
    AGR_CHECK(filter(bullets, 3).looping && filter(bullets, 3).clean);

    // Steps may be repeated, and the whole list after other text. Nothing is lost if something new follows or the answer ends.
    const auto same = [](const std::string& s) { return shows(s, s); };
    AGR_CHECK(same(list({all, {1, 2, 4, 3}}) + "11. Call a technician.\n"));
    AGR_CHECK(same(list({all, {1, 2, 4, 3}})));
    AGR_CHECK(same(list({all, {1, 3, 2, 4}}, "\n\n") + "That is all."));
    AGR_CHECK(same(list({all}) + "\nFor the second router:\n\n" + list({{5, 4, 3, 2, 1, 0}}) + "\nFor the third:\n\n" + list({{3, 1, 5, 0, 2, 4}})));
    // Plans with the same exercises on several days, as items below new ones
    std::string plan;
    const std::vector<std::string> exercises = {"Squats with the bar: 3 sets of 10 repetitions", "Bench press with dumbbells: 3 sets of 8 repetitions",
                                                "Rowing on the machine for 15 minutes at a steady pace", "Plank on the forearms: 3 times 45 seconds",
                                                "Stretching of the legs and the lower back for 10 minutes"};
    for (int day = 1; day <= 7; ++day) {
        plan += std::to_string(day) + ". **Day " + std::to_string(day) + "**\n";
        for (int i = 0; i < 5; ++i) plan += "   - " + exercises[static_cast<size_t>((i * (1 + day % 4) + day) % 5)] + "\n";
    }
    AGR_CHECK(same(plan));
    // A few answers to many questions
    std::string answers;
    const std::vector<std::string> few = {"This is true according to the text above.", "This is false according to the text above.", "The text above does not say anything about it."};
    for (int i = 1; i <= 12; ++i) answers += std::to_string(i) + ". " + few[static_cast<size_t>(i * i + i / 3) % 3] + "\n";
    AGR_CHECK(filter(answers, 3).shown.size() >= filter(answers, 3, true).shown.size() / 3);
    std::string yes;
    for (int i = 1; i <= 40; ++i) yes += std::to_string(i) + (i % 3 ? ". Yes\n" : ". No\n");
    AGR_CHECK(same(yes));
    AGR_CHECK(same("• one\n• two\n• one\n3.14 is pi\n12\n- \n---\n— dash\n**bold** text\n  1. x\n```\n- a b c d e f g\n- a b c d e f g\n```\n"));

    // Going on in the middle of a list
    for (const std::string shown : {"Try this:\n1. First.\n12", "Try this:\n1. First.\n  ", "Try this:\n1. First.\n2. Sec", "Try this:\n1. First.\n-"}) {
        std::string more;
        RepetitionFilter f([&](const std::string& s) { more += s; });
        f.resume(shown);
        f.feed(" something new\n");
        f.finish();
        AGR_CHECK(more == " something new\n");
    }
}

void testLegitimateRepetition() {
    const auto same = [](const std::string& s) { return shows(s, s); };
    AGR_CHECK(same(P + Q));
    AGR_CHECK(same("Divide 17 by 5 to get 3. Bring down the next digit. Divide 23 by 5 to get 4. Bring down the next digit. "
                   "Divide 31 by 5 to get 6. Bring down the next digit. Done."));
    const std::string chorus = "Oh the river runs so deep\nAnd the mountains never sleep\nCarry me home again\nCarry me home\n\n";
    AGR_CHECK(same(chorus + "I was walking in the rain\nThinking of a distant train\nWith a letter in my hand\nFrom a faraway land\n\n" + chorus));
    AGR_CHECK(same("## Python\n\n**Pros:**\n- Easy to read\n- Large library\n\n**Cons:**\n- Slow loops\n\n"
                   "## Ruby\n\n**Pros:**\n- Easy to read\n- Nice blocks\n\n**Cons:**\n- Slow loops\n\n"));
    AGR_CHECK(same("The bytes are \\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000 and "
                   "the line is ------------------------------------------------------------------------------------------------------------------------ long."));
    AGR_CHECK(same("| 0 | 0 | 0 |\n| 0 | 0 | 0 |\n| 0 | 0 | 0 |\n| yes | yes | no |\n| yes | yes | no |\n"));
    // Letters to several people share most of their text. (LoopGuard stops a sentence that comes five times within 2,000
    // characters, so these are as long as real ones.)
    const std::string body = "I have five years of experience in the field and a strong background in the skills you need. My commitment to good "
                             "results has earned me a reputation as a reliable colleague.\n\n" + Q + "In my last position I was responsible for planning, "
                             "testing and delivery, and I worked closely with customers in several countries to understand what they needed.\n\nThank you for considering my application. I would "
                             "welcome the opportunity to discuss this position with you in person.\n\nSincerely,\n\n[Your Name]\n\n";
    std::string letters, bold, zh_letters;
    for (const char* who : {"Apple", "Siemens", "Toyota", "Nokia", "Bosch"}) {
        letters += std::string("Dear ") + who + " team,\n\n" + body;
        bold += std::string("**Company: ") + who + "**\n\nI am excited to apply at " + who + ".\n\n" + body + "---\n\n";
        zh_letters += std::string("尊敬的") + who + "：\n\n我有五年的工作经验，并且具备贵公司所需要的各种技能。感谢您考虑我的申请，期待与您见面详谈。\n\n此致\n\n";
    }
    AGR_CHECK(same(letters));
    AGR_CHECK(same(bold));
    AGR_CHECK(same(zh_letters));
    AGR_CHECK(same("Run:\n```\nmake\n```\nThen again:\n```\nmake\n```\n"));
    std::string minus = CODE;
    minus.replace(minus.find("a + b"), 5, "a - b");
    AGR_CHECK(same(CODE + "Now with minus:\n" + minus));
    std::string indented = CODE;
    indented.replace(indented.find("    return"), 4, "        ");
    AGR_CHECK(same(CODE + "Mind the indentation:\n" + indented));
    // A paragraph or list that only shares its beginning or its end with an earlier one stays whole.
    AGR_CHECK(same(P + P.substr(0, P.find("This gives")) + "But here we stop early.\n"));
    const std::string shared = "- **Delete**: Users can delete a task from the list.\n- **View**: Users can view all the tasks in the list.\n\n";
    AGR_CHECK(same("- **Add**: Users can add a new task to the list.\n" + shared + Q + "- **Sort**: Users can sort.\n" + shared));
    std::string functions = "```python\n";
    for (int i = 0; i < 12; ++i) functions += "def get_" + std::to_string(i) + "(self):\n    if self.data is None:\n        return None\n    return self.data\n\n";
    AGR_CHECK(same(functions + "```\n"));

    // Random mixtures: independent of how the text is cut, in order, and nothing is lost without being counted.
    std::mt19937 rng(7);
    const std::vector<std::string> parts = {P, Q, CODE, minus, "## Title\n\n", "- an item\n", "word ", "A short sentence. ", "\n\n", "```\n", chorus, "1. ", "é ", "- a longer item that says the same again\n", "2. a longer item that says the same again\n", "• ", "  - sub\n"};
    int changed = 0;
    bool fine = true;
    for (int k = 0; k < 400 && fine; ++k) {
        std::string text;
        for (int i = 0; i < 12; ++i) text += parts[rng() % parts.size()];
        const auto a = filter(text, 1), b = filter(text, 1 + rng() % 9);
        fine = a.shown == b.shown && a.looping == b.looping && (a.shown == text || a.passages + a.code > 0 || a.looping);
        size_t at = 0;
        for (char c : a.shown) {
            at = text.find(c, at);
            fine = fine && at++ != std::string::npos;
        }
        changed += a.shown != text;
        if (!fine) std::cerr << text << "\n--- became:\n" << a.shown << "\n";
    }
    AGR_CHECK(fine && changed > 20);

    // Going on from text that was shown before
    std::string shown;
    RepetitionFilter f([&](const std::string& s) { shown += s; });
    f.resume(P + Q);
    AGR_CHECK(f.text() == P + Q && shown.empty());
    f.feed(P + "New.");
    f.finish();
    AGR_CHECK(f.text() == P + Q + shown && trimEnd(shown) == "\nNew.");
}

// ---------------------------------------------------------------------------
/// An engine that says what the test wants: one script per run. A token is four characters.
class ScriptedEngine final : public IInferenceEngine {
public:
    struct Script {
        Script(std::string t = "", std::string f = finish::kEos, std::string e = "") : text(std::move(t)), finish(std::move(f)), error(std::move(e)) {}
        std::string text, finish, error;
    };
    std::vector<Script> scripts;
    int context = 4096;
    std::vector<InferenceRequest> requests;
    std::function<void(size_t)> on_piece;

    bool initialize(const std::string&, std::string&) override { return true; }
    InferenceResult run(const InferenceRequest& r) override { InferenceResult o; run_stream(r, nullptr, o); return o; }
    bool supports_streaming() const override { return true; }
    void shutdown() override {}
    std::string backend_id() const override { return "scripted"; }
    bool is_ready() const override { return true; }
    int context_size() const override { return context; }
    int count_tokens(const std::string& t, bool) const override { return static_cast<int>((t.size() + 3) / 4); }

    bool run_stream(const InferenceRequest& req, StreamCallback cb, InferenceResult& out) override {
        requests.push_back(req);
        out = InferenceResult();
        out.prompt_tokens = count_tokens(req.prompt, true);
        const Script s = requests.size() <= scripts.size() ? scripts[requests.size() - 1] : Script{};
        const ReplyRoom room = replyRoom(req.max_new_tokens, out.prompt_tokens, context);
        out.finish_reason = s.finish;
        out.error = s.error;
        out.success = s.error.empty();
        for (size_t i = 0; i < s.text.size(); i += 4) {
            if (out.output_tokens == room.tokens) { out.finish_reason = room.reason; break; }
            ++out.output_tokens;
            out.output_text += s.text.substr(i, 4);
            if (on_piece) on_piece(i);
            if (cb && !cb(s.text.substr(i, 4), 1)) {
                out.finish_reason = finish::kCancelled;
                out.success = false;
                break;
            }
        }
        out.generation_ms = out.output_tokens;
        return out.success;
    }
};

ConversationManager conversation(const std::string& arch = "qwen3") {
    ConversationManager c(detectModelChatProfile(arch, ""), {});
    c.addUserMessage("Explain multiplication.");
    return c;
}

struct Heard { std::string text, thought; std::vector<std::string> notes; };

Reply ask(ScriptedEngine& e, ConversationManager& c, const ReplyOptions& o, Heard& h) {
    return generateReply(e, c, o, {[&](const std::string& s) { h.thought += s; }, [&](const std::string& s) { h.text += s; },
                                   [&](const std::string& s) { h.notes.push_back(s); }});
}

ReplyOptions untilDone() {
    ReplyOptions o;
    o.request.max_new_tokens = kUntilDone;
    o.request.repeat_penalty = 1.05f;
    o.request.seed = 42;
    return o;
}

std::string longText(int paragraphs) {
    std::string s;
    for (int i = 0; i < paragraphs; ++i) s += "Paragraph " + std::to_string(i) + " tells something new about the number " + std::to_string(i * i) + ".\n\n";
    return s;
}

void testReplies() {
    {   // A long answer arrives whole and in order.
        ScriptedEngine e;
        const std::string text = longText(120);
        e.scripts = {{text}};
        auto c = conversation();
        Heard h;
        const auto r = ask(e, c, untilDone(), h);
        AGR_CHECK(r.status == Completion::COMPLETED_EOS && r.detail.empty() && r.result.output_tokens > 1024);
        AGR_CHECK(h.text == text && r.text == text && r.keep == text && r.passes == 1 && h.notes.empty());
        AGR_CHECK(e.requests[0].max_new_tokens == kUntilDone);
    }
    {   // A limit somebody set holds, and is named as what it is. It also covers every further pass.
        ScriptedEngine e;
        e.scripts = {{longText(120)}};
        auto c = conversation();
        auto o = untilDone();
        o.request.max_new_tokens = 300;
        Heard h;
        const auto r = ask(e, c, o, h);
        AGR_CHECK(r.status == Completion::USER_TOKEN_LIMIT_REACHED && r.result.output_tokens == 300 && r.passes == 1);

        ScriptedEngine loop;
        loop.scripts = {{P + P + P + P + P + P + P + P}, {longText(120)}};
        auto c2 = conversation();
        Heard h2;
        const auto r2 = ask(loop, c2, o, h2);
        AGR_CHECK(r2.status == Completion::USER_TOKEN_LIMIT_REACHED && r2.result.output_tokens == 300 && r2.recoveries == 1);
    }
    {   // A loop is not shown, and the model goes on after what was shown.
        ScriptedEngine e;
        e.scripts = {{P + P + P + P}, {"\n\nFor example, 12 times 12 is 144."}};
        auto c = conversation();
        Heard h;
        const auto r = ask(e, c, untilDone(), h);
        AGR_CHECK(r.status == Completion::COMPLETED_EOS && r.recoveries == 1 && r.passes == 2);
        AGR_CHECK(h.text == P + "For example, 12 times 12 is 144." && r.text == h.text);
        const auto &a = e.requests[0], &b = e.requests[1];
        AGR_CHECK(b.prompt.compare(0, a.prompt.size(), a.prompt) == 0 && b.prompt.size() == a.prompt.size() + trimEnd(P).size());
        AGR_CHECK(b.repeat_penalty > a.repeat_penalty && b.repeat_penalty <= 1.3f && b.seed != a.seed);
    }
    {   // If that does not help, it stops. Never more than three runs, and the answer does not pass for complete.
        ScriptedEngine e;
        e.scripts = {{P + P + P}, {"\n\n" + Q + P + Q + P + Q}, {"\n\n" + P + Q + P + Q + P + Q}, {P + P + P}, {P + P + P}};
        auto c = conversation();
        Heard h;
        const auto r = ask(e, c, untilDone(), h);
        AGR_CHECK(r.status == Completion::REPETITION_STOPPED && !isComplete(r.status) && !r.detail.empty() && r.passes == 3);
        AGR_CHECK(trimEnd(h.text) == trimEnd(P + Q));
        ScriptedEngine none;
        none.scripts = {{P + P + P}, {P + P + P}, {"never asked"}};
        auto c2 = conversation();
        Heard h2;
        const auto r2 = ask(none, c2, untilDone(), h2);
        AGR_CHECK(r2.status == Completion::REPETITION_STOPPED && r2.passes == 2 && trimEnd(h2.text) == trimEnd(P));
    }
    {   // Requested repetition is left alone.
        ScriptedEngine e;
        e.scripts = {{P + P + P + P}};
        auto c = conversation();
        auto o = untilDone();
        o.repetition_requested = true;
        Heard h;
        AGR_CHECK(ask(e, c, o, h).status == Completion::COMPLETED_EOS && h.text == P + P + P + P);
    }
    {   // Errors keep what was written and are not retried.
        ScriptedEngine e;
        e.scripts = {{P, finish::kError, "the GPU is gone"}};
        auto c = conversation();
        Heard h;
        const auto r = ask(e, c, untilDone(), h);
        AGR_CHECK(r.status == Completion::BACKEND_ERROR && r.detail == "the GPU is gone" && r.passes == 1 && trimEnd(r.keep) == trimEnd(P));
    }
    {   // So does the user's interruption, also in the middle of a sentence.
        ScriptedEngine e;
        e.scripts = {{longText(50)}, {"more"}};
        std::atomic<bool> cancel{false};
        e.on_piece = [&](size_t i) { if (i >= 400) cancel = true; };
        auto c = conversation();
        auto o = untilDone();
        o.request.cancel_flag = &cancel;
        Heard h;
        const auto r = ask(e, c, o, h);
        AGR_CHECK(r.status == Completion::USER_INTERRUPTED && r.passes == 1 && h.text.size() == 400);
    }
    {   // A stop sequence is never shown, and ends the reply as complete.
        ScriptedEngine e;
        e.scripts = {{P, finish::kStopSequence}};
        auto c = conversation();
        Heard h;
        AGR_CHECK(ask(e, c, untilDone(), h).status == Completion::COMPLETED_STOP_SEQUENCE);
    }
}

void testReasoning() {
    ReplyOptions o = untilDone();
    o.think = true;
    std::string loop;
    for (int i = 0; i < 20; ++i) loop += "Wait, let me check the sum of the digits again. ";
    {
        ScriptedEngine e;
        e.scripts = {{"The user wants an explanation.\n</think>\n\n" + P}};
        auto c = conversation();
        Heard h;
        const auto r = ask(e, c, o, h);
        AGR_CHECK(r.status == Completion::COMPLETED_EOS && trimEnd(h.text) == trimEnd(P) && h.thought.find("explanation") != std::string::npos && r.passes == 1);
    }
    for (const auto& s : {ScriptedEngine::Script{loop}, ScriptedEngine::Script{longText(900)}, ScriptedEngine::Script{"Hm."}}) {
        // Reasoning that loops, fills the context or just ends: the answer then comes without it.
        ScriptedEngine e;
        e.scripts = {s, {P}};
        auto c = conversation();
        Heard h;
        const auto r = ask(e, c, o, h);
        AGR_CHECK(r.status == Completion::COMPLETED_EOS && trimEnd(h.text) == trimEnd(P) && r.passes == 2 && h.notes.size() == 1);
        AGR_CHECK(e.requests[1].prompt.find("<think>\n\n</think>") != std::string::npos);
    }
}

// ---------------------------------------------------------------------------
/// Details of a conversation that the summary has lost
void testRecall() {
    std::vector<ChatMessage> old;
    const auto say = [&](const std::string& user, const std::string& assistant) {
        old.push_back({"user", user});
        old.push_back({"assistant", assistant});
    };
    say("I want to plan a trip. Some facts first. We are four people and we like to hike. My sister Zephyrine is allergic to walnuts. We start on 12 May.",
        "Noted. A hut in the mountains would suit four people.");
    say("The server runs at port 48211 and the deployment is done by Marek every Tuesday.", "Understood.\nThe port has to be open in the firewall as well.");
    say("Write a function that adds two numbers.", "Here it is:\n```python\ndef add_numbers(first, second):\n    return first + second\n```\nCall it with two numbers.");
    say("我的猫叫小雪，它今年三岁。", "很可爱的名字！");
    say("Mein Zahnarzttermin ist am 3. März um 14 Uhr bei Frau Dr. Özdemir.", "Alles klar.");
    for (int i = 0; i < 40; ++i) {
        say("Tell me something about the number " + std::to_string(i) + " and about planets.", "The number " + std::to_string(i) + " is a number. Planets move around a star.");
    }
    const auto finds = [&](const std::string& question, const std::string& what) { return recallPassages(old, question, 1500).find(what) != std::string::npos; };
    AGR_CHECK(finds("What is my sister called?", "Zephyrine") && finds("WHAT IS MY SISTER ALLERGIC TO?", "walnuts"));
    AGR_CHECK(finds("Which port does the server use?", "48211") && finds("Who deploys it, and when?", "") && finds("When do we do deployments?", "Marek"));
    AGR_CHECK(finds("Show me the add_numbers function again", "```python\ndef add_numbers(first, second):\n    return first + second\n```"));
    AGR_CHECK(finds("我的猫叫什么名字？", "小雪") && finds("Wann ist mein Zahnarzttermin?", "14 Uhr") && finds("Wie heißt die Ärztin, Frau ÖZDEMIR?", "März"));
    // Nothing that only looks similar, and nothing for a message that is about nothing
    for (const char* q : {"Write a poem about the sea.", "continue", "go on please", "And now?", "?", "", "What is the capital of France?", "你好吗？"}) {
        const std::string got = recallPassages(old, q, 1500);
        if (!got.empty()) std::cerr << "  '" << q << "' found: " << got << "\n";
        AGR_CHECK(got.empty());
    }
    AGR_CHECK(recallPassages(old, "What is my sister called?", 1500, recallPassages(old, "What is my sister called?", 1500)).find("Zephyrine") == std::string::npos);
    AGR_CHECK(recallPassages({}, "What?", 1500).empty() && recallPassages(old, "the number and planets", 300).size() <= 300);
    for (const auto& m : {std::string(5000, 'x'), std::string("```\nnever closed"), [] { std::string s; for (int i = 0; i < 900; ++i) s += "é"; return s; }()}) {
        const std::string got = recallPassages({{"user", m + " walrus"}}, "walrus", 100000);
        bool valid = got.find("walrus") != std::string::npos;
        for (size_t i = 0; i + 1 < got.size(); ++i) {
            if (static_cast<unsigned char>(got[i]) == 0xC3) valid = valid && static_cast<unsigned char>(got[i + 1]) == 0xA9;
        }
        AGR_CHECK(valid);
    }

    // In a conversation: a detail far behind the part of the message that the summary keeps.
    const auto count = [](const std::string& t, bool) { return static_cast<int>((t.size() + 3) / 4); };
    for (const char* arch : {"qwen3", "llama", "gemma3", "mistral"}) {
        ConversationManager c(detectModelChatProfile(arch, ""), {});
        ConversationConfig cfg;
        cfg.context_tokens = 2048;
        c.setConfig(cfg);
        std::string facts = "Here are the notes for the project. ";
        for (int i = 0; i < 12; ++i) facts += "Item " + std::to_string(i) + " is not important at all. ";
        c.addUserMessage(facts + "The password of the harbour camera is tangerine-77. Everything else can wait.");
        c.commitAssistantReply("Thanks, I have read them.");
        for (int i = 0; i < 20; ++i) {
            c.addUserMessage("Question " + std::to_string(i) + "? " + std::string(300, 'q'));
            c.commitAssistantReply("Answer " + std::to_string(i) + ". " + std::string(300, 'a'));
        }
        c.addUserMessage("What is the password of the harbour camera?");
        const auto a = c.buildTurnPrompt(false, count);
        AGR_CHECK(a.fits && a.turns_evicted > 2 && a.prompt.find("tangerine-77") != std::string::npos && a.prompt.find("tangerine-77") < a.prompt.rfind("What is the password"));
        AGR_CHECK(c.history().back().content == "What is the password of the harbour camera?");
        AGR_CHECK(c.buildTurnPrompt(false, count).prompt == a.prompt);
        // The next prompt begins the same way, and does not say it twice.
        c.commitAssistantReply("It is tangerine-77.");
        c.addUserMessage("And the camera of the harbour, what was that?");
        const auto b = c.buildTurnPrompt(false, count);
        const size_t alike = a.prompt.rfind("What is the password");
        AGR_CHECK(b.newly_evicted == 0 && b.prompt.compare(0, alike, a.prompt, 0, alike) == 0);
        AGR_CHECK(b.prompt.find("harbour camera is tangerine-77") == b.prompt.rfind("harbour camera is tangerine-77"));
        // A message that is taken back takes what was found for it with it.
        c.rollbackLastUserMessage();
        c.addUserMessage("Write a poem about the sea.");
        AGR_CHECK(c.buildTurnPrompt(false, count).prompt.find("earlier in this conversation:\n", alike) == std::string::npos);
        c.reset();
        c.addUserMessage("What is the password of the harbour camera?");
        AGR_CHECK(c.buildTurnPrompt(false, count).prompt.find("tangerine") == std::string::npos);
    }
}

void testEndings() {
    Reply r;
    r.sent = true;
    r.keep = "Something";
    const auto says = [&](Completion status, const std::string& what) {
        r.status = status;
        const std::string s = replyEnding(r, 200);
        return what.empty() ? s.empty() : s.find(what) != std::string::npos;
    };
    AGR_CHECK(says(Completion::COMPLETED_EOS, "") && says(Completion::COMPLETED_STOP_SEQUENCE, ""));
    AGR_CHECK(says(Completion::USER_TOKEN_LIMIT_REACHED, "incomplete: your limit of 200 tokens") && says(Completion::TIME_LIMIT_REACHED, "incomplete"));
    AGR_CHECK(says(Completion::CONTEXT_EXHAUSTED, "incomplete") && says(Completion::REPETITION_STOPPED, "incomplete") && says(Completion::USER_INTERRUPTED, "interrupted"));
    AGR_CHECK(says(Completion::BACKEND_ERROR, "incomplete: the backend failed") && says(Completion::TIME_LIMIT_REACHED, "continue"));
    r.keep.clear();
    AGR_CHECK(says(Completion::BACKEND_ERROR, "not answered") && !says(Completion::TIME_LIMIT_REACHED, "continue"));
    r.sent = false;
    AGR_CHECK(says(Completion::CONTEXT_EXHAUSTED, "not sent"));
}

void testContext() {
    const auto talk = [](int exchanges, size_t size) {
        ConversationManager c(detectModelChatProfile("qwen3", ""), {});
        for (int i = 0; i < exchanges; ++i) {
            c.addUserMessage("Question " + std::to_string(i) + "? " + std::string(size, 'q'));
            c.commitAssistantReply("Answer " + std::to_string(i) + ". " + std::string(size, 'a'));
        }
        c.addUserMessage("And the newest question?");
        return c;
    };
    const auto count = [](const std::string& t, bool) { return static_cast<int>((t.size() + 3) / 4); };
    {   // Older exchanges are condensed, several at once, and the next prompt then begins the same way.
        auto c = talk(20, 300);
        ConversationConfig cfg = c.config();
        cfg.context_tokens = 2048;
        c.setConfig(cfg);
        const auto a = c.buildTurnPrompt(false, count);
        AGR_CHECK(a.fits && a.newly_evicted > 0 && a.turns_evicted % 2 == 0 && a.estimated_prompt_tokens <= c.promptBudget());
        AGR_CHECK(a.prompt.find("Question 19?") != std::string::npos && a.prompt.find("newest question") != std::string::npos);
        AGR_CHECK(a.prompt.find("- User: Question") != std::string::npos);
        c.commitAssistantReply("Short.");
        c.addUserMessage("One more?");
        const auto b = c.buildTurnPrompt(false, count);
        AGR_CHECK(b.newly_evicted == 0 && b.turns_evicted == a.turns_evicted);
        const size_t alike = a.prompt.find("newest question");
        AGR_CHECK(b.prompt.compare(0, alike, a.prompt, 0, alike) == 0);
        c.reset();
        c.addUserMessage("Fresh.");
        AGR_CHECK(c.buildTurnPrompt(false, count).turns_evicted == 0);
    }
    {   // When an answer has filled the context, "continue" still finds its end, and so does the turn after that.
        ConversationManager c(detectModelChatProfile("qwen3", ""), {});
        ConversationConfig cfg;
        cfg.context_tokens = 1024;
        c.setConfig(cfg);
        c.addUserMessage("Write a story about Ada.");
        c.commitAssistantReply(longText(60) + "Then the stranger said that his name was Jack.");
        c.addUserMessage("continue");
        for (int i = 0; i < 2; ++i) {
            const auto t = c.buildTurnPrompt(false, count);
            AGR_CHECK(t.fits && t.turns_evicted == 2 && t.prompt.find("story about Ada") != std::string::npos && t.prompt.find("his name was Jack.") != std::string::npos);
            c.commitAssistantReply("He sat down.");
            c.addUserMessage("go on");
        }
    }
    {   // Cutting a summary never breaks a character.
        ConversationManager c(detectModelChatProfile("qwen3", ""), {});
        for (int i = 0; i < 30; ++i) {
            std::string s(static_cast<size_t>(i % 3), 'x');
            for (int k = 0; k < 200; ++k) s += "é";
            c.addUserMessage(s);
            c.commitAssistantReply(s);
        }
        c.addUserMessage("?");
        ConversationConfig cfg;
        cfg.context_tokens = 2048;
        c.setConfig(cfg);
        std::string prompt = c.buildTurnPrompt(false, count).prompt;
        bool valid = prompt.find("...") != std::string::npos;
        for (size_t i = 0; i < prompt.size(); ++i) {
            if (static_cast<unsigned char>(prompt[i]) == 0xC3) valid = valid && i + 1 < prompt.size() && static_cast<unsigned char>(prompt[i + 1]) == 0xA9;
        }
        AGR_CHECK(valid);
    }
    {   // A message that cannot fit is not sent, and nothing of it is dropped to make it fit.
        ScriptedEngine e;
        e.context = 1024;
        e.scripts = {{"never"}};
        ConversationManager c(detectModelChatProfile("qwen3", ""), {});
        c.addUserMessage(std::string(8000, 'x'));
        Heard h;
        const auto r = ask(e, c, untilDone(), h);
        AGR_CHECK(r.status == Completion::CONTEXT_EXHAUSTED && !r.sent && e.requests.empty() && r.detail.find("no room") != std::string::npos);
    }
    {   // The context fills up in the middle of an answer: older turns make room, and the answer goes on.
        ScriptedEngine e;
        e.context = 2048;
        const std::string text = longText(100);
        e.scripts = {{text, finish::kContextLimit}, {" and this is the end."}};
        auto c = talk(8, 450);
        Heard h;
        const auto r = ask(e, c, untilDone(), h);
        AGR_CHECK(e.requests.size() == 2 && r.status == Completion::COMPLETED_EOS && !h.notes.empty());
        AGR_CHECK(h.text.size() > 1000 && text.compare(0, h.text.size() - 21, h.text, 0, h.text.size() - 21) == 0);
        AGR_CHECK(e.requests[1].prompt.size() > 0 && count(e.requests[1].prompt, true) < 2048 - 64);
        AGR_CHECK(e.requests[1].prompt.find("newest question") != std::string::npos);
    }
    {   // With nothing left to condense, it says that the context is full.
        ScriptedEngine e;
        e.context = 1024;
        e.scripts = {{longText(200)}, {"never"}};
        auto c = conversation();
        Heard h;
        const auto r = ask(e, c, untilDone(), h);
        AGR_CHECK(r.status == Completion::CONTEXT_EXHAUSTED && r.sent && r.passes == 1 && r.detail.find("1024") != std::string::npos && !r.keep.empty());
    }
}

// ---------------------------------------------------------------------------
bool patchU32(const std::string& path, const std::string& key, uint32_t value) {
    std::ifstream in(path, std::ios::binary);
    std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    const size_t at = data.find(key);
    if (at == std::string::npos) return false;
    for (size_t i = 0; i < 4; ++i) data[at + key.size() + 4 + i] = static_cast<char>(value >> (8 * i));  // after the type
    std::ofstream(path, std::ios::binary) << data;
    return true;
}

using MakeEngine = std::function<std::unique_ptr<IInferenceEngine>()>;

std::unique_ptr<IInferenceEngine> started(const MakeEngine& make, const std::string& model, int context) {
    auto e = make();
    e->set_context_size(context);
    std::string err;
    if (!e->initialize(model, err)) {
        std::cerr << err << "\n";
        return nullptr;
    }
    return e;
}

void testBackend(const std::string& name, const MakeEngine& make, const std::string& model) {
    std::cout << "--- " << name << "\n";
    auto e = started(make, model, 4096);
    AGR_CHECK(e && e->context_size() == 4096);
    if (!e) return;
    InferenceRequest req;
    req.prompt = "hello world";
    req.max_new_tokens = kUntilDone;
    req.temperature = 1.0f;
    req.top_k = 0;
    req.top_p = 1.0f;

    // Random weights choose every token about equally often, so some seed gives a long answer: with 1,500 words nearly every
    // second one. Which one it is depends on the system's random numbers.
    InferenceResult whole;
    for (req.seed = 1; req.seed < 1000; ++req.seed) {
        whole = e->run(req);
        if (!whole.success || (whole.output_tokens > 1100 && whole.finish_reason == finish::kEos)) break;
    }
    std::cout << "  seed " << req.seed << ": " << whole.output_tokens << " tokens, " << whole.finish_reason << " " << whole.error << "\n";
    AGR_CHECK(whole.success && whole.finish_reason == finish::kEos && whole.output_tokens > 1100);
    AGR_CHECK(e->count_tokens(req.prompt, false) == whole.prompt_tokens);
    AGR_CHECK(whole.output_token_ids.size() == static_cast<size_t>(whole.output_tokens));
    if (whole.output_tokens <= 1100) return;
    const auto begins = [&](const InferenceResult& r) {
        return std::equal(r.output_token_ids.begin(), r.output_token_ids.end(), whole.output_token_ids.begin());
    };

    std::string streamed;
    InferenceResult r;
    AGR_CHECK(e->run_stream(req, [&](const std::string& s, int) { streamed += s; return true; }, r) && streamed == whole.output_text && begins(r));

    auto limited = req;
    limited.max_new_tokens = 1100;
    r = e->run(limited);
    AGR_CHECK(r.success && r.finish_reason == finish::kMaxTokens && r.output_tokens == 1100 && begins(r));
    limited.max_new_tokens = 0;
    AGR_CHECK(e->run(limited).output_tokens == 16);

    // Interrupted after a few tokens, then used again
    int pieces = 0;
    AGR_CHECK(!e->run_stream(req, [&](const std::string&, int) { return ++pieces < 5; }, r) && r.finish_reason == finish::kCancelled && pieces == 5);

    // A control token among the stop sequences: it has no text, so it must be recognized as a token.
    auto stop = req;
    stop.stop_sequences = {"<s>"};
    for (stop.seed = 1; stop.seed < 60; ++stop.seed) {
        r = e->run(stop);
        if (r.finish_reason == finish::kStopSequence) break;
    }
    const bool has_bos = e->count_tokens("<s>", true) == e->count_tokens("", true) + 1;
    AGR_CHECK(!has_bos || (r.success && r.finish_reason == finish::kStopSequence));
    e.reset();

    // The same answer in a context that is too small for it: cut at the last token that fits, and it says so.
    e = started(make, model, 600);
    AGR_CHECK(e && e->context_size() == 600);
    if (!e) return;
    r = e->run(req);
    AGR_CHECK(r.success && r.finish_reason == finish::kContextLimit && r.prompt_tokens + r.output_tokens == 601 && begins(r));
    auto greedy = req;
    greedy.temperature = 0.0f;
    r = e->run(greedy);
    AGR_CHECK(r.success && (r.finish_reason == finish::kEos || (r.finish_reason == finish::kContextLimit && r.prompt_tokens + r.output_tokens == 601)));

    // A prompt that does not fit is refused, not shortened.
    auto big = req;
    for (int i = 0; i < 700; ++i) big.prompt += " hello";
    r = e->run(big);
    AGR_CHECK(!r.success && r.finish_reason == finish::kContextLimit && r.output_tokens == 0 && r.error.find("does not fit") != std::string::npos);
    r = e->run(req);
    AGR_CHECK(r.success && begins(r));

    // The shared layer on a real engine. Random text may loop by chance, but the status must always be explained.
    ConversationManager c(detectModelChatProfile("", ""), {});
    c.addUserMessage("hello");
    ReplyOptions o;
    o.request = req;
    const auto reply = generateReply(*e, c, o);
    std::cout << "  reply: " << completionName(reply.status) << ", " << reply.detail << "\n";
    AGR_CHECK(reply.sent && reply.status != Completion::BACKEND_ERROR && isComplete(reply.status) == reply.detail.empty() && c.config().context_tokens == 600);
}

/// Another program can take the GPU's memory at any time. That costs a moment, not the answer.
void testGpuOutOfMemory(const std::string& model) {
    std::cout << "--- GPU out of memory\n";
    auto e = started([] { return std::make_unique<HydroXLMetalEngineAdapter>(0); }, model, 600);
    if (!e) return;
    InferenceRequest req;
    req.prompt = "hello world hello world hello";
    req.max_new_tokens = 40;
    req.temperature = 1.0f;
    req.top_k = 0;
    req.top_p = 1.0f;
    InferenceResult whole;
    for (req.seed = 1; req.seed < 60 && whole.output_tokens < 40; ++req.seed) whole = e->run(req);
    --req.seed;
    AGR_CHECK(whole.success && whole.output_tokens == 40 && whole.transparency.gpu_memory_recoveries == 0);
    for (const uint32_t skip : {0u, 1u, 17u}) {
        MemoryTelemetry::setSimulatedGpuMemoryFailuresForTesting(skip, 1 + skip % 2);
        const auto r = e->run(req);
        MemoryTelemetry::setSimulatedGpuMemoryFailuresForTesting(0, 0);
        AGR_CHECK(r.success && r.output_token_ids == whole.output_token_ids && r.transparency.gpu_memory_recoveries == 1);
    }

    // The chat says so, once. If it never ends, the message is not answered, and it says why in plain words.
    ConversationManager c(detectModelChatProfile("", ""), {});
    c.addUserMessage("hello");
    ReplyOptions o;
    o.request = req;
    std::string notes;
    const ReplyEvents events{nullptr, nullptr, [&](const std::string& s) { notes += s + "\n"; }};
    MemoryTelemetry::setSimulatedGpuMemoryFailuresForTesting(0, 1);
    auto reply = generateReply(*e, c, o, events);
    AGR_CHECK(reply.status != Completion::BACKEND_ERROR && notes.find("ran out of memory") != std::string::npos);
    notes.clear();
    MemoryTelemetry::setSimulatedGpuMemoryFailuresForTesting(0, 1u << 30);
    reply = generateReply(*e, c, o, events);
    AGR_CHECK(reply.status == Completion::BACKEND_ERROR && reply.detail == kGpuOutOfMemory && reply.text.empty() && notes.empty());
    MemoryTelemetry::setSimulatedGpuMemoryFailuresForTesting(0, 0);
    reply = generateReply(*e, c, o, events);
    AGR_CHECK(reply.status != Completion::BACKEND_ERROR && e->run(req).output_token_ids == whole.output_token_ids);
}

// ---------------------------------------------------------------------------
int replyFromModel(int argc, char** argv) {
    const std::string path = argv[2], backend = argc > 4 ? argv[4] : "metal";
    hydroxl::GGUFLoader g;
    if (argc < 4 || !g.open(path)) return 2;
    std::unique_ptr<IInferenceEngine> e;
    if (backend == "metal") e = std::make_unique<HydroXLMetalEngineAdapter>(0);
    else if (backend == "cpu") e = std::make_unique<HydroXLCpuEngineAdapter>();
    else e = std::make_unique<LlamaCppEngineAdapter>(backend, backend == "llama-metal" ? "metal" : "cpu");
    e->set_context_size(argc > 5 ? std::atoi(argv[5]) : 8192);
    std::string err;
    if (!e->initialize(path, err)) { std::cerr << err << "\n"; return 2; }
    ConversationManager c(detectModelChatProfile(g.kvString("general.architecture"), g.kvString("tokenizer.chat_template")), {});
    c.addUserMessage(argv[3]);
    ReplyOptions o = untilDone();
    o.request.temperature = 0.6f;
    o.request.top_p = 0.9f;
    o.request.top_k = 20;
    if (argc > 6) o.request.seed = static_cast<uint32_t>(std::atoi(argv[6]));
    if (argc > 7) (void)parseTokenLimit(argv[7], o.request.max_new_tokens);
    Heard h;
    const auto r = generateReply(*e, c, o, {nullptr, [&](const std::string& s) { h.text += s; std::cout << s << std::flush; },
                                            [&](const std::string& s) { std::cout << "\n[" << s << "]\n"; }});
    std::cout << "\n=== " << completionName(r.status) << " " << r.detail << " | " << c.profile().format_name << " | " << r.result.output_tokens << " tokens, "
              << r.result.tokens_per_second << " tok/s | " << r.passes << " passes | left out " << r.passages_left_out << "+" << r.code_blocks_left_out
              << " | shown " << h.text.size() << " of " << r.result.output_text.size() << " bytes\n";
    return h.text == r.text && r.status != Completion::BACKEND_ERROR ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 2 && std::string(argv[1]) == "--reply") return replyFromModel(argc, argv);
    testStatus();
    testRepeatsLeftOut();
    testLegitimateRepetition();
    testLists();
    testReplies();
    testReasoning();
    testRecall();
    testEndings();
    testContext();

    const std::string model = "test_response_completion.gguf";
    fixture::TinyLlamaSpec spec;
    spec.n_ctx = 4096;
    spec.extra_words = 1200;
    fixture::writeTinyLlama(model, spec);
    testBackend("HydroXL CPU", [] { return std::make_unique<HydroXLCpuEngineAdapter>(); }, model);
    testBackend("llama.cpp CPU", [] { return std::make_unique<LlamaCppEngineAdapter>("llamacpp_cpu", "cpu"); }, model);
    auto& hw = HardwareDetector::instance();
    hw.detect();
    if (argc > 1 && HardwareDetector::metal_inference_compiled() && hw.has_metal()) {
        AGR_CHECK(patchU32(argv[1], "qwen3moe.context_length", 4096));
        testBackend("HydroXL Metal", [] { return std::make_unique<HydroXLMetalEngineAdapter>(0); }, argv[1]);
        testGpuOutOfMemory(argv[1]);
    } else {
        std::cout << "--- HydroXL Metal: not available here\n";
    }
    std::remove(model.c_str());
    AGR_TEST_MAIN_END()
}
