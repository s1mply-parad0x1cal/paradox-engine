// Offline verifier replay. JSONL input: source string, retrieval options,
// and (for copy mode) one raw model candidate per requested ID.
#include "../../csrc/server/retrieval.h"
#include <iostream>

int main() {
    using namespace pdx::server;
    retrieval::Plan plan;
    Json j(512);
    std::string line, answer, meta;
    while (std::getline(std::cin, line)) {
        j.parse(line.data(), line.size());
        retrieval::unique_keys(j, 0);
        plan.parse(j, j.field(0, "retrieval"), j.str(j.field(0, "source")));
        if (plan.copy) {
            int c = j.field(0, "candidates");
            demand(c >= 0 && j[c].type == '[' && j[c].end - c - 1 == plan.count, "expected copy candidates");
            for (int i = 0; i < plan.count; ++i)
                plan.verify(i, j.str(c + 1 + i));
        }
        plan.render(answer, meta);
        std::cout << meta << '\n';
    }
}
