// Host-only coverage for the same policy, record parser, extractor and copy
// verifier used by the HTTP and CLI entry points. No model or network needed.
#include "retrieval.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>

namespace {
using namespace pdx::server;
using retrieval::Plan;

constexpr View key = "KEY ALPHA = 012345abcdef";
constexpr View near = "KEY ALPHA1 = 111111111111";
constexpr View json = R"({"result":{"station":"NEWARK"},"id":"ALPHA"})";
constexpr View signature = "src/ALPHA.py | def read_alpha(value: str) -> str:";
constexpr View lookup = R"({"retrieval":{"ids":["ALPHA"]}})";
constexpr View copy = R"({"retrieval":{"mode":"copy","ids":["ALPHA"]}})";

// The request envelope (mutable for Json), raw source and model answer
// deliberately have separate backing stores, as in the worker.
struct Fixture {
    Json j{4096}, response{1024};
    Plan plan;
    std::string request;

    void parse(View policy, View source) {
        request.assign(policy);
        j.parse(request.data(), request.size());
        int field = j.field(0, "retrieval");
        demand(field >= 0, "no policy");
        plan.parse(j, field, source);
        assert(plan.count > 0 && plan.count <= 32);
    }

    void check(View policy, View source, View candidate) {
        parse(policy, source);
        std::string expected;
        int hits = 0;
        for (int i = 0; i < plan.count; ++i) {
            const auto &item = plan.items[i];
            if (plan.copy) {
                bool valid = item.status() == "unverified" &&
                    (candidate == item.record ||
                     (candidate.ends_with('\n') && candidate.substr(0, candidate.size() - 1) == item.record) ||
                     (candidate.ends_with("\r\n") && candidate.substr(0, candidate.size() - 2) == item.record));
                plan.verify(i, candidate);
                assert(item.verified() == valid);
            }
            assert(!item.id.empty() && item.id.size() <= 64 && !item.status().empty());
            if (item.verified()) {
                if (hits++)
                    expected += '\n';
                expected += item.id;
                expected += " = ";
                expected += item.value;
                assert(!item.value.empty());
                assert(source.substr(item.start, item.record.size()) == item.record);
            } else
                assert(item.value.empty());
        }
        // Emission must never include a value for an unverified copy. A
        // malformed response here is a bug even if the input was malformed.
        std::string answer, metadata;
        plan.render(answer, metadata);
        assert(answer == expected);
        try {
            response.parse(metadata.data(), metadata.size());
            assert(response.number(response.field(0, "verified"), -1) == hits);
            int rows = response.field(0, "items");
            assert(rows >= 0 && response[rows].type == '[');
            int at = rows + 1;
            for (int i = 0; i < plan.count; ++i) {
                const auto &item = plan.items[i];
                assert(at < response[rows].end);
                assert(response.str(response.field(at, "id")) == item.id);
                assert(response.str(response.field(at, "status")) == item.status());
                int value = response.field(at, "value");
                assert(item.verified() ? response.str(value) == item.value : value == -1);
                at = response[at].end;
            }
            assert(at == response[rows].end);
        } catch (const std::runtime_error &) {
            std::abort();
        }
    }
};

Fixture &fixture() {
    static Fixture f;
    return f;
}

void regression() {
    auto &f = fixture();
    for (View record : {key, json, signature}) {
        const std::string source = std::string(near) + "\n" + std::string(record) + "\n";
        f.check(lookup, source, {});
        const auto &item = f.plan.items[0];
        assert(item.verified());
        std::string value(item.value);
        if (record == key)
            assert(value == "012345abcdef");
        if (record == json)
            assert(value == "NEWARK");
        if (record == signature)
            assert(value == "def read_alpha(value: str) -> str:");
        f.check(copy, source, record);
        assert(item.verified() && item.value == value);
        // The first candidate occurs verbatim in the source for a different
        // ID. The others are fabricated, truncated or concatenate records.
        for (View bad : {near, View("KEY ALPHA = 111111111111"), record.substr(0, record.size() - 1),
                         View(source), View{}}) {
            f.check(copy, source, bad);
            assert(!item.verified());
        }
    }
    f.check(lookup, R"({"id":"ALPHA","result":{"station":"NEWARK"}})", {});
    assert(f.plan.items[0].verified() && f.plan.items[0].value == "NEWARK");
    f.check(lookup, R"({"id":"ALPHA","other":{"station":"NEWARK"}})", {});
    assert(!f.plan.items[0].verified());
    f.check(lookup, near, {});
    assert(!f.plan.items[0].verified());
    f.check(copy, "KEY ALPHA = 123\r\n", "KEY ALPHA = 123\r\n");
    assert(f.plan.items[0].verified());
    f.check(lookup, "KEY ALPHA = OK\nKEY ALPHA = BAD", {});
    assert(f.plan.items[0].status() == "ambiguous");
    f.check(R"({"retrieval":{"ids":["ALPHA"],"field":"metrics.rate"}})",
            R"({"metrics":{"rate":0.125},"id":"ALPHA"})", {});
    assert(f.plan.items[0].verified() && f.plan.items[0].value == "0.125");
    for (View policy : {R"({"retrieval":{"ids":[]}})", R"({"retrieval":{"ids":["A B"]}})",
                        R"({"retrieval":{"ids":[0]}})", R"({"retrieval":{"ids":["ALPHA"],"mode":"bad"}})"}) {
        bool rejected = false;
        try {
            f.parse(policy, key);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        assert(rejected);
    }
    std::puts("retrieval regression passed");
}
} // namespace

extern "C" int LLVMFuzzerInitialize(int *, char ***) {
    regression();
    return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!size)
        return 0;
    auto &f = fixture();
    const View raw(reinterpret_cast<const char *>(data + 1), size - 1);
    const size_t split = raw.find('\0');
    View head = raw.substr(0, split);
    View tail = split == View::npos ? View{} : raw.substr(split + 1);
    try {
        switch (*data % 5) {
        case 0:
            f.check(head, tail.empty() ? key : tail, tail);
            break;
        case 1:
            f.check(lookup, raw, {});
            break;
        case 2:
            f.check(copy, head, tail);
            break;
        case 3: {
            // There is exactly one eligible source line. An untrusted model
            // response alone can never redefine the verified value.
            f.check(copy, key, raw);
            const auto &item = f.plan.items[0];
            if (item.verified())
                assert(item.value == "012345abcdef");
            break;
        }
        default: {
            std::string record = R"({"id":"ALPHA","result":{"station":)";
            record.append(raw);
            record += "}}";
            f.check(copy, record, record);
        }
        }
    } catch (const std::runtime_error &) {
        // Rejection of malformed policies and source text is expected.
    }
    return 0;
}
