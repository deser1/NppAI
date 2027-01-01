#include "AIPromptPipeline.h"
#include <iostream>
#include <string>

namespace {
bool check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        return false;
    }
    return true;
}
}

int main() {
    bool ok = true;

    const std::string noContext = AIPromptPipeline::buildPrompt("write a loop", "");
    ok &= check(noContext == "[USER]: write a loop\n[AI]:\n",
                "prompt without context");

    const std::string withContext =
        AIPromptPipeline::buildPrompt("fix it", "int value = 1;");
    ok &= check(withContext ==
                    "[SYSTEM]: Kontekst poprzednich modyfikacji dla tego pliku:\n"
                    "int value = 1;\n\n[USER]: fix it\n[AI]:\n",
                "prompt with context");

    ok &= check(AIPromptPipeline::extractResponse(
                    noContext + "for (;;) {}", noContext) == "for (;;) {}",
                "generated prompt prefix removed");

    ok &= check(AIPromptPipeline::extractResponse(
                    "independent output", noContext) == "independent output",
                "independent output preserved");

    ok &= check(AIPromptPipeline::extractResponse(noContext, noContext).empty(),
                "prompt-only generation becomes empty response");

    const auto plain = AIPromptPipeline::prepare("write a loop", "");
    ok &= check(plain.error.empty() && plain.assistantPrefix.empty() && plain.inferencePrompt == noContext,
                "ordinary prompts retain their original generation path");
    const auto guided = AIPromptPipeline::prepare(
        "@python-signature fn_add_13(a,b)\r\nReturn the sum of a and b.", "project context");
    ok &= check(guided.error.empty() && guided.assistantPrefix == "def fn_add_13(a, b):\n    ",
                "explicit task signature is normalized with LF");
    ok &= check(guided.inferencePrompt == guided.basePrompt + guided.assistantPrefix &&
                guided.basePrompt.find("project context") != std::string::npos &&
                guided.basePrompt.find("@python-signature") == std::string::npos,
                "guided prompt retains RAG context but excludes directive syntax");
    ok &= check(AIPromptPipeline::extractResponse(guided.inferencePrompt + "return a + b\n", guided.basePrompt)
                == "def fn_add_13(a, b):\n    return a + b\n",
                "returned response includes the requested signature exactly once");
    for (const std::string& invalid : {
        "@python-signature f(x,x)\nTask", "@python-signature f(x=1)\nTask",
        "@python-signature f(for)\nTask", "@python-signature class(x)\nTask",
        "@python-signature f(g(x))\nTask", "@python-signature f(x) g(y)\nTask",
        "@python-signature f(x,)\nTask", "@python-signature f(x)",
        "@python-signaturef(x)\nTask"}) {
        const auto rejected = AIPromptPipeline::prepare(invalid, "");
        int callbacks = 0;
        AIPromptPipeline::streamPrefix(rejected, [&](char, bool) { ++callbacks; });
        ok &= check(!rejected.error.empty() && callbacks == 0,
                    "malformed signature is rejected without streaming");
    }

    for (const auto& language : {"python", "javascript", "cpp", "rust", "go", "csharp"}) {
        const auto program = AIPromptPipeline::prepare(std::string("@program ") + language + "\nRead input and print the sum.", "");
        ok &= check(program.error.empty() && program.wholeProgram && program.language == language && program.assistantPrefix.empty(),
                    "program mode has an explicit language and no function-only prefix");
        ok &= check(program.task.find(std::string("@language ") + language + "\nRead input") == 0 && program.task.find("entry point") != std::string::npos,
                    "complete-program task reaches the own backend");
    }
    ok &= check(AIPromptPipeline::prepare("@program c++\r\nPrint a result.", "").language == "cpp", "C++ alias is normalized");
    for (const auto& invalid : {"@program", "@program python", "@program python\n ", "@program ../cpp\nTask", "@programx cpp\nTask", "@program python extra\nTask"})
        ok &= check(!AIPromptPipeline::prepare(invalid, "").error.empty(), "malformed program directives fail before generation");

    if (!ok)
        return 1;

    std::cout << "AI prompt pipeline tests passed.\n";
    return 0;
}
