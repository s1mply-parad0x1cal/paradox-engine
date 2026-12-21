#include "../../csrc/common/json.h"
#include "../../csrc/server/chat_template.h"
#include "../../csrc/server/gemma_chat.h"
#include "../../csrc/server/http_parse.h"
#include "../../csrc/server/responses.h"
#include "../../csrc/server/tokenizer.h"
#include "../../csrc/server/tool_parse.h"

#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace pdx::server;

// Build a minimal, self-contained 248,320-slot compatible byte-level BPE tokenizer JSON
// (matching Tokenizer's exact GPT-2 byte table + special tokens + optional NFC normalizer)
// so fuzzing and CI work with zero external model dependencies.
std::string write_synthetic_tokenizer_json(bool with_nfc) {
    std::array<int, 256> byte_cp{};
    int extra = 256;
    for (int i = 0; i < 256; ++i) {
        if ((i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174)
            byte_cp[i] = i;
        else
            byte_cp[i] = extra++;
    }
    auto encode_gpt2_byte = [&](int b) {
        char buf[8]{};
        int n = utf8(buf, static_cast<uint32_t>(byte_cp[b]));
        return std::string(buf, size_t(n));
    };

    std::string j = "{";
    if (with_nfc)
        j += "\"normalizer\":{\"type\":\"NFC\"},";
    else
        j += "\"normalizer\":null,";
    j += "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":";
    quote(j, "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+");
    j += "}}]},\"model\":{\"type\":\"BPE\",\"vocab\":{";
    for (int i = 0; i < 256; ++i) {
        if (i > 0)
            j += ',';
        quote(j, encode_gpt2_byte(i));
        j += ':';
        j += std::to_string(i);
    }
    // Sample multi-byte merges ("in", "ing", "the", "tool")
    struct SampleMerge {
        const char *a;
        const char *b;
        const char *ab;
        int id;
    };
    const SampleMerge merges[] = {
        {"i", "n", "in", 256},
        {"in", "g", "ing", 257},
        {"t", "h", "th", 258},
        {"th", "e", "the", 259},
        {"<", "|", "<|", 260},
    };
    for (const auto &m : merges) {
        j += ',';
        quote(j, m.ab);
        j += ':';
        j += std::to_string(m.id);
    }
    j += "},\"merges\":[";
    for (size_t i = 0; i < std::size(merges); ++i) {
        if (i > 0)
            j += ',';
        std::string pair_s = std::string(merges[i].a) + " " + merges[i].b;
        quote(j, pair_s);
    }
    j += "]},\"added_tokens\":[";
    j += "{\"id\":248044,\"content\":\"<|endoftext|>\"},";
    j += "{\"id\":248045,\"content\":\"<|im_start|>\"},";
    j += "{\"id\":248046,\"content\":\"<|im_end|>\"},";
    j += "{\"id\":248047,\"content\":\"<tool_call>\"},";
    j += "{\"id\":248048,\"content\":\"</tool_call>\"},";
    j += "{\"id\":248049,\"content\":\"<tts_text_bos>\"},";
    j += "{\"id\":248050,\"content\":\"<tts_text_bos_single>\"},";
    j += "{\"id\":200000,\"content\":\"<|begin_of_text|>\"},";
    j += "{\"id\":200001,\"content\":\"<|end_of_text|>\"},";
    j += "{\"id\":200007,\"content\":\"<|eom|>\"},";
    j += "{\"id\":200008,\"content\":\"<|eot|>\"},";
    j += "{\"id\":200022,\"content\":\"<|start|>\"},";
    j += "{\"id\":200023,\"content\":\"<|message|>\"}";
    j += "]}";

    char tmpl[] = "/tmp/pdx-fuzz-tok-XXXXXX.json";
    int fd = mkstemps(tmpl, 5);
    assert(fd >= 0);
    ssize_t wr = ::write(fd, j.data(), j.size());
    assert(wr == static_cast<ssize_t>(j.size()));
    ::close(fd);
    return std::string(tmpl);
}

struct FuzzEnv {
    std::string nfc_path;
    std::string raw_path;
    std::unique_ptr<Tokenizer> tok_nfc;
    std::unique_ptr<Tokenizer> tok_raw;
    Json json{16384};
    Json chat{32768};
    ResponseStore responses;
    std::string prompt;
    std::string scratch;
    std::string normalized;
    std::vector<int> ids;

    FuzzEnv() {
        const char *ext_nfc = std::getenv("PDX_FUZZ_TOKENIZER_NFC");
        const char *ext_raw = std::getenv("PDX_FUZZ_TOKENIZER_RAW");
        if (ext_nfc && *ext_nfc)
            tok_nfc = std::make_unique<Tokenizer>(ext_nfc, 8192);
        else {
            nfc_path = write_synthetic_tokenizer_json(true);
            tok_nfc = std::make_unique<Tokenizer>(nfc_path.c_str(), 8192);
        }
        if (ext_raw && *ext_raw)
            tok_raw = std::make_unique<Tokenizer>(ext_raw, 8192);
        else {
            raw_path = write_synthetic_tokenizer_json(false);
            tok_raw = std::make_unique<Tokenizer>(raw_path.c_str(), 8192);
        }
        assert(tok_nfc->has_nfc_normalizer());
        assert(!tok_raw->has_nfc_normalizer());
    }

    ~FuzzEnv() {
        if (!nfc_path.empty())
            std::filesystem::remove(nfc_path);
        if (!raw_path.empty())
            std::filesystem::remove(raw_path);
    }
};

FuzzEnv &env() {
    static FuzzEnv instance;
    return instance;
}

// Each input sees the same chain, including under single-case crash replay.
bool normalize(FuzzEnv &e) {
    constexpr View id = "resp_test";
    constexpr View prior = R"({"role":"user","content":"first"},{"role":"assistant","content":"second"})";
    assert(e.responses.put(id, prior));
    bool ok = true;
    try {
        auto r = normalize_responses(e.json, e.responses, e.normalized);
        assert(r.length && r.start + r.length == e.normalized.size() - 2);
        if (e.json.field(0, "previous_response_id") >= 0 &&
            e.json[e.json.field(0, "previous_response_id")].type != 'n')
            assert(View(e.normalized).substr(r.start, r.length).starts_with(prior));
    } catch (const std::runtime_error &) {
        ok = false;
    }
    assert(e.responses.get(id) == prior);
    assert(e.responses.erase(id));
    if (ok) {
        // Rejected requests are expected. Invalid JSON from the adapter is not.
        e.chat.parse(e.normalized.data(), e.normalized.size());
        int ms = e.chat.field(0, "messages");
        assert(ms >= 0 && e.chat[ms].type == '[');
    }
    return ok;
}

void render(FuzzEnv &e, const Json &j) {
    for (bool wire : {false, true}) {
        try {
            bool thinking = true;
            render_chat_gemma4(j, j.field(0, "messages"), thinking, e.prompt, e.scratch, wire);
        } catch (const std::runtime_error &) {
        }
        try {
            bool thinking = true;
            render_chat(j, j.field(0, "messages"), thinking, e.prompt, e.scratch, wire);
            e.ids.clear();
            e.tok_nfc->encode(e.prompt, e.ids);
        } catch (const std::runtime_error &) {
        }
        try {
            bool thinking = true;
            render_chat_qwen4(j, j.field(0, "messages"), thinking, e.prompt, e.scratch, wire);
            e.ids.clear();
            e.tok_raw->encode(e.prompt, e.ids);
        } catch (const std::runtime_error &) {
        }
        try {
            render_chat_muse_atem(j, j.field(0, "messages"), e.prompt, e.scratch, wire);
            e.ids.clear();
            e.tok_raw->encode(e.prompt, e.ids);
        } catch (const std::runtime_error &) {
        }
    }
}

void exercise_input(const uint8_t *data, size_t size) {
    if (size > 65536)
        return;
    auto &e = env();
    View raw(reinterpret_cast<const char *>(data), size);

    // 1. HTTP/1.1 framing parser (single-shot + chunked arrival simulation)
    {
        std::vector<char> buf(raw.begin(), raw.end());
        size_t scan = 0, body_off = 0, clen = 0;
        View line;
        Request req{};
        bool ok_single = false;
        try {
            ok_single = try_parse_http_request(buf.data(), buf.size(), 65536, scan, body_off, clen, line, req);
            if (ok_single) {
                (void)req.header("X-Paradox-Client");
                (void)req.header("User-Agent");
                if (req.bytes)
                    raw = raw.substr(body_off, req.bytes);
            }
        } catch (const std::exception &) {
        }

        if (!buf.empty() && buf.size() <= 2048) {
            std::vector<char> cbuf(buf.size());
            size_t cscan = 0, cbody = 0, cclen = 0, used = 0;
            View cline;
            Request creq{};
            try {
                while (used < buf.size()) {
                    size_t step = std::min<size_t>(7, buf.size() - used);
                    std::memcpy(cbuf.data() + used, buf.data() + used, step);
                    used += step;
                    if (try_parse_http_request(cbuf.data(), used, 65536, cscan, cbody, cclen, cline, creq)) {
                        assert(!cline.empty());
                        assert(creq.bytes == cclen);
                        break;
                    }
                }
            } catch (const std::exception &) {
            }
        }
    }

    // 2. JSON parser + round-trip serializer + chat template renderers
    {
        std::vector<char> jbuf(raw.begin(), raw.end());
        bool parsed = false;
        try {
            e.json.parse(jbuf.data(), jbuf.size());
            parsed = true;
        } catch (const std::exception &) {
        }
        if (parsed) {
            // Invariant: any parsed JSON AST serialized via compact_json MUST re-parse cleanly as valid UTF-8 JSON.
            std::string serialized;
            compact_json(e.json, 0, serialized);
            e.chat.parse(serialized.data(), serialized.size());

            if (e.json[0].type == '{') {
                render(e, e.json);
                bool rewritten = false;
                try {
                    rewritten = wire::normalize_chat(e.json, e.normalized);
                } catch (const std::runtime_error &) {
                }
                if (rewritten) {
                    e.chat.parse(e.normalized.data(), e.normalized.size());
                    render(e, e.chat);
                }
                if (normalize(e))
                    render(e, e.chat);
            }
        }
    }

    // 3. Tool-call XML / JSON / ATEM parser invariant: never throws, accepted tool calls have valid JSON arguments
    {
        static const std::vector<ToolParamRule> rules = {
            {"bash", "command", "string"},
            {"bash", "timeout", "integer"},
            {"search", "case_sensitive", "boolean"},
            {"edit", "options", "object"},
        };
        ParsedToolCall tc{};
        bool ok = parse_tool_call_block(raw, rules, 1, 0, tc);
        if (ok) {
            assert(!tc.name.empty());
            std::string args_copy = tc.arguments;
            Json aj(4096);
            aj.parse(args_copy.data(), args_copy.size());
            assert(aj[0].type == '{');
        }
        std::vector<ParsedToolCall> atem_calls;
        if (parse_atem_tool_calls(raw, "bash", rules, 1, atem_calls)) {
            assert(!atem_calls.empty());
            for (const auto &atc : atem_calls) {
                assert(!atc.name.empty());
                std::string args_copy = atc.arguments;
                Json aj(4096);
                aj.parse(args_copy.data(), args_copy.size());
                assert(aj[0].type == '{');
            }
        }
    }

    // 4. Direct Tokenizer::encode (both NFC and raw null-normalizer) on arbitrary bytes
    for (Tokenizer *tok : {e.tok_nfc.get(), e.tok_raw.get()}) {
        try {
            e.ids.clear();
            tok->encode(raw, e.ids);
        } catch (const std::exception &) {
        }
    }
}

} // namespace

#ifdef PDX_LIBFUZZER
extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    exercise_input(data, size);
    return 0;
}
#endif

#ifdef PDX_REGRESSION_MAIN
static void expect_json_fail(std::string s) {
    Json j(256);
    bool threw = false;
    try {
        j.parse(s.data(), s.size());
    } catch (const std::exception &) {
        threw = true;
    }
    assert(threw && "expected malformed JSON/UTF-8 to be rejected");
}

static void expect_http_fail(std::string s) {
    size_t scan = 0, body = 0, clen = 0;
    View line;
    Request req{};
    bool threw = false;
    try {
        (void)try_parse_http_request(s.data(), s.size(), 65536, scan, body, clen, line, req);
    } catch (const std::exception &) {
        threw = true;
    }
    assert(threw && "expected malformed HTTP request to be rejected");
}

int main() {
    auto &e = env();
    {
        std::string follow = R"({"previous_response_id":"resp_test","input":"third"})";
        e.json.parse(follow.data(), follow.size());
        assert(normalize(e));
        const int messages = e.chat.field(0, "messages");
        int m = messages + 1;
        for (auto expected : {"first", "second", "third"}) {
            assert(e.chat.str(e.chat.field(m, "content")) == expected);
            m = e.chat[m].end;
        }
        assert(m == e.chat[messages].end);
        std::string chat = R"({"messages":[{"role":"tool","content":[{"type":"text","text":"OK"},{"type":"text","text":"!"}]}]})";
        exercise_input(reinterpret_cast<const uint8_t *>(chat.data()), chat.size());
        e.json.parse(chat.data(), chat.size());
        assert(wire::normalize_chat(e.json, e.normalized));
        e.chat.parse(e.normalized.data(), e.normalized.size());
        assert(e.chat.str(e.chat.field(e.chat.field(0, "messages") + 1, "content")) == "OK!");

        std::string missing = R"({"previous_response_id":"resp_gone","input":"third"})";
        e.json.parse(missing.data(), missing.size());
        assert(!normalize(e));
    }

    // 1. Verify raw invalid UTF-8 inside JSON strings is strictly rejected (Bug 3A regression)
    expect_json_fail(std::string("{\"msg\":\"hello\xffworld\"}"));
    expect_json_fail(std::string("{\"msg\":\"\xc0\xaf\"}"));               // 2-byte overlong '/'
    expect_json_fail(std::string("{\"msg\":\"\xe0\x80\xaf\"}"));           // 3-byte overlong
    expect_json_fail(std::string("{\"msg\":\"\xf0\x80\x80\xaf\"}"));       // 4-byte overlong
    expect_json_fail(std::string("{\"msg\":\"\xed\xa0\x80\"}"));           // raw UTF-16 high surrogate
    expect_json_fail(std::string("{\"msg\":\"\xf4\x90\x80\x80\"}"));       // > U+10FFFF
    expect_json_fail(std::string("{\"msg\":\"truncated\xe2\x82\"}"));      // truncated 3-byte before '"'
    expect_json_fail(std::string("{\"bad\x80key\":1}"));                   // invalid UTF-8 in object key

    // 2. Verify direct Tokenizer::encode rejects raw invalid UTF-8 on BOTH NFC and non-NFC (PCRE2_NO_UTF_CHECK guard)
    for (Tokenizer *tok : {e.tok_nfc.get(), e.tok_raw.get()}) {
        bool threw = false;
        try {
            e.ids.clear();
            std::string bad = "prefix \xfe\xff suffix";
            tok->encode(bad, e.ids);
        } catch (const std::exception &) {
            threw = true;
        }
        assert(threw);
    }

    // 3. Verify valid multi-byte UTF-8 + NFC canonical equivalence across run_len <= 32 and run_len > 32
    for (int run_len : {4, 16, 31, 32, 33, 64, 257}) {
        // 'a' followed by alternating U+0315 (cc=232, \xCC\x95) and U+0316 (cc=220, \xCC\x96)
        std::string unord = "a";
        std::string ord = "a";
        for (int i = 0; i < run_len; ++i)
            unord += (i % 2 == 0) ? "\xcc\x95" : "\xcc\x96";
        int n220 = run_len / 2;
        int n232 = run_len - n220;
        for (int i = 0; i < n220; ++i)
            ord += "\xcc\x96";
        for (int i = 0; i < n232; ++i)
            ord += "\xcc\x95";

        std::vector<int> ids_unord, ids_ord;
        e.tok_nfc->encode(unord, ids_unord);
        e.tok_nfc->encode(ord, ids_ord);
        assert(ids_unord == ids_ord && "NFC combining run sort mismatch across threshold!");
    }

    // 4. Adversarial 200,000-combining-mark DoS bomb (Bug 3B regression: O(N) vs O(N^2))
    {
        std::string bomb = "e";
        bomb.reserve(1 + 200000 * 2);
        for (int i = 0; i < 100000; ++i)
            bomb += "\xcc\x95"; // cc=232
        for (int i = 0; i < 100000; ++i)
            bomb += "\xcc\x96"; // cc=220
        auto t0 = std::chrono::steady_clock::now();
        Tokenizer large_nfc(e.nfc_path.empty() ? std::getenv("PDX_FUZZ_TOKENIZER_NFC") : e.nfc_path.c_str(), 524288);
        std::vector<int> bomb_ids;
        large_nfc.encode(bomb, bomb_ids);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        assert(!bomb_ids.empty());
        assert(ms < 1500.0 && "NFC 200k combining-mark input took too long");
        std::fprintf(stderr, "[regression] 200k combining-mark NFC bomb encoded in %.2f ms (%zu tokens)\n",
                     ms, bomb_ids.size());
    }

    // 5. HTTP/1.1 request framing smuggling & malformed header regressions
    expect_http_fail("POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n");
    expect_http_fail("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}");
    expect_http_fail("POST /v1/chat/completions HTTP/1.1\r\nContent-Length : 2\r\n\r\n{}"); // space before ':'
    expect_http_fail("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n{}");    // missing Content-Length on POST
    expect_http_fail("GET /health HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}");                // body on GET
    expect_http_fail("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: -1\r\n\r\n");
    expect_http_fail("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: +2\r\n\r\n{}");
    expect_http_fail(std::string("GET /health\x01 HTTP/1.1\r\n\r\n"));

    // Valid HTTP GET & POST
    {
        std::string ok_post = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n\r\n{}";
        size_t scan = 0, body = 0, clen = 0;
        View line;
        Request req{};
        assert(try_parse_http_request(ok_post.data(), ok_post.size(), 65536, scan, body, clen, line, req));
        assert(line == "POST /v1/chat/completions HTTP/1.1" && req.bytes == 2);
    }

    // 6. Malformed UTF-8 inside <tool_call> never throws
    {
        ParsedToolCall tc{};
        std::string bad_tc = "<function=bash>\n<parameter=command>\nls \xff\n</parameter>\n</function>";
        assert(!parse_tool_call_block(bad_tc, {{"bash", "command", "string"}}, 1, 0, tc));

        std::string good_tc = "<function=bash>\n<parameter=command>\necho café\n</parameter>\n<parameter=timeout>\n15\n</parameter>\n</function>";
        assert(parse_tool_call_block(good_tc, {{"bash", "command", "string"}, {"bash", "timeout", "integer"}}, 7, 2, tc));
        assert(tc.name == "bash");
        assert(tc.arguments == "{\"command\":\"echo café\",\"timeout\":15}");

        // ATEM tool parsing + template boundary regression
        std::vector<ParsedToolCall> atem_calls;
        std::string atem_raw = "<atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"command\">ls -la</atem:parameter>\n<atem:parameter name=\"timeout\">10</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        assert(parse_atem_tool_calls(atem_raw, "bash", {{"bash", "command", "string"}, {"bash", "timeout", "integer"}}, 3, atem_calls));
        assert(atem_calls.size() == 1 && atem_calls[0].name == "bash");
        assert(atem_calls[0].arguments == "{\"command\":\"ls -la\",\"timeout\":10}");

        std::string atem_bad = "<atem:function_calls><atem:invoke name=\"bash\"><atem:parameter name=\"command\">bad \xff</atem:parameter></atem:invoke></atem:function_calls>";
        std::vector<ParsedToolCall> bad_atem_calls;
        assert(!parse_atem_tool_calls(atem_bad, "bash", {{"bash", "command", "string"}}, 3, bad_atem_calls));

        // ATEM multimodal image framing regression (<|image_start|><|patch|><|image_end|>)
        {
            std::string mm_req = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AA==\"}},{\"type\":\"text\",\"text\":\"Inspect\"}]}]}";
            Json mm_json(1024);
            mm_json.parse(mm_req.data(), mm_req.size());
            std::string mm_prompt, mm_scratch;
            render_chat_muse_atem(mm_json, mm_json.field(0, "messages"), mm_prompt, mm_scratch, true);
            assert(mm_prompt.find("<|image_start|><|patch|><|image_end|>") != std::string::npos);
        }
    }

    std::fprintf(stderr, "[regression] ALL SERVER PARSER & TOKENIZER HARDENING CHECKS PASSED\n");
    return 0;
}
#endif
