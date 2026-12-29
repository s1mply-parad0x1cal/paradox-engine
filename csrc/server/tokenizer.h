#pragma once
#include "json.h"
#include "../common/sha256.h"
#include <algorithm>
#include <array>
#include <fstream>
#include <unordered_map>
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
namespace pdx::server {
#include "unicode.inc"
template <class T, class K> auto lookup(const T &table, K key) {
    auto it =
        std::lower_bound(std::begin(table), std::end(table), key, [](auto &row, K k) { return row.key < k; });
    return it != std::end(table) && it->key == key ? it : nullptr;
}

class Tokenizer {
    const size_t context_limit;
    std::vector<std::string> pieces;
    std::vector<int> special;
    // A single rendered Qwen prefix, owned by this tokenizer. Splitting at
    // an actual special token keeps NFC, regex and BPE runs independent.
    bool role_boundary_safe = false;
    std::string role_prefix;
    std::vector<int> role_ids;
    std::array<int, 256> byte_id{};
    std::vector<int> scalar_id;
    struct Merge {
        int rank, id;
    };
    std::unordered_map<uint64_t, Merge> pairs;
    struct Link {
        int id, prev, next;
    };
    struct Edge {
        int rank, pos, next, id, left, right;
    };
    std::vector<Link> links;
    std::vector<Edge> heap;
    std::vector<unsigned> cps;
    std::string normalized;
    bool use_nfc = false;
    bool gemma4 = false;
    pcre2_code *regex = nullptr;
    pcre2_match_data *match = nullptr;
    static uint64_t pair(int a, int b) { return uint64_t(unsigned(a)) << 32 | unsigned(b); }
    static bool later(const Edge &a, const Edge &b) {
        return a.rank > b.rank || (a.rank == b.rank && a.pos > b.pos);
    }
    void offer(int p) {
        if (p < 0)
            return;
        int n = links[p].next;
        if (n < 0)
            return;
        auto it = pairs.find(pair(links[p].id, links[n].id));
        if (it == pairs.end())
            return;
        heap.push_back({it->second.rank, p, n, it->second.id, links[p].id, links[n].id});
        std::push_heap(heap.begin(), heap.end(), later);
    }
    void merge(std::vector<int> &out) {
        if (links.empty())
            return;
        heap.clear();
        links.back().next = -1;
        for (int i = 0; i < int(links.size()); ++i)
            offer(i);
        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), later);
            auto e = heap.back();
            heap.pop_back();
            auto &l = links[e.pos], &r = links[e.next];
            if (l.id != e.left || l.next != e.next || r.id != e.right)
                continue;
            l.id = e.id;
            l.next = r.next;
            r.id = -1;
            if (l.next >= 0)
                links[l.next].prev = e.pos;
            offer(l.prev);
            offer(e.pos);
        }
        for (int i = 0; i >= 0; i = links[i].next) {
            demand(out.size() < context_limit, "context limit");
            out.push_back(links[i].id);
        }
    }
    void symbol(int id) {
        int i = links.size();
        links.push_back({id, i - 1, i + 1});
    }
    void bpe(View v, std::vector<int> &out) {
        links.clear();
        for (unsigned char c : v)
            symbol(byte_id[c]);
        merge(out);
    }
    // Pinned Gemma tokenizer: map spaces to U+2581 before the split on
    // literal spaces. There is no NFC pass or regex word boundary here.
    void gemma_text(View raw, std::vector<int> &out) {
        demand(raw.size() <= links.capacity(), "encoder byte limit");
        links.clear();
        for (size_t p = 0; p < raw.size();) {
            size_t start = p;
            unsigned cp = codepoint(raw, p);
            int id = scalar_id[cp == ' ' ? 0x2581 : cp];
            if (id >= 0)
                symbol(id);
            else
                for (size_t j = start; j < p; ++j)
                    symbol(byte_id[static_cast<unsigned char>(raw[j])]);
        }
        merge(out);
    }
    void load_gemma(std::string &data) {
        auto pin = Sha256::hex(Sha256::hash(data.data(), data.size()));
        const View expected = gemma4 ? "9788bdb6a021b3170357cd3587b5d622b1177561ad3c5bf43d73728fd71aeacb"
                                     : "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4";
        demand(View(pin.data(), pin.size()) == expected, "Gemma tokenizer SHA-256 mismatch");
        Json json(1900000);
        json.parse(data.data(), data.size());
        int model = json.field(0, "model");
        int vocab = json.field(model, "vocab"), merges = json.field(model, "merges");
        std::unordered_map<View, int> ids;
        ids.reserve(262144);
        scalar_id.assign(0x110000, -1);
        for (int i = vocab + 1; i < json[vocab].end; i = json[i].end) {
            int id = json.number(i, -1);
            View token = json[i].key;
            ids.emplace(token, id);
            if (gemma4) {
                // The pinned decoder replaces every metaspace before byte fallback.
                auto &piece = pieces.at(id);
                for (size_t i = 0; i < token.size();) {
                    size_t start = i;
                    if (codepoint(token, i) == 0x2581)
                        piece += ' ';
                    else
                        piece += token.substr(start, i - start);
                }
            }
            size_t p = 0;
            unsigned cp = codepoint(token, p);
            if (p == token.size())
                scalar_id[cp] = id;
        }
        for (int i = 0; i < 256; ++i) {
            char key[8];
            std::snprintf(key, sizeof(key), "<0x%02X>", i);
            byte_id[i] = ids.at(key);
            if (gemma4)
                pieces.at(byte_id[i]).assign(1, char(i));
        }
        pairs.reserve(515000);
        std::string joined;
        for (int i = merges + 1; i < json[merges].end; i = json[i].end) {
            auto a = json.str(i + 1), b = json.str(i + 2);
            joined.assign(a).append(b);
            pairs.emplace(pair(ids.at(a), ids.at(b)), Merge{i, ids.at(joined)});
        }
        int added = json.field(0, "added_tokens");
        for (int i = added + 1; i < json[added].end; i = json[i].end) {
            int id = json.number(json.field(i, "id"), -1);
            pieces.at(id) = json.str(json.field(i, "content"));
            special.push_back(id);
        }
        std::sort(special.begin(), special.end(), [&](int a, int b) {
            return pieces[a].size() > pieces[b].size();
        });
        prefault(links, gemma4 ? max_input_bytes : 1 << 20);
        prefault(heap, gemma4 ? 2 * max_input_bytes : 3 << 20);
    }
    static unsigned cc(unsigned c) {
        auto p = lookup(classes, c);
        return p ? p->value : 0;
    }
    void append_cp(unsigned c) {
        if (c >= 0xac00 && c < 0xd7a4) {
            auto s = c - 0xac00;
            append_cp(0x1100 + s / 588);
            append_cp(0x1161 + s % 588 / 28);
            if (s % 28)
                append_cp(0x11a7 + s % 28);
            return;
        }
        if (auto d = lookup(decomp, c)) {
            append_cp(d->first);
            if (d->second)
                append_cp(d->second);
            return;
        }
        cps.push_back(c);
    }
    void sort_combining_run(size_t run_start, size_t run_end) {
        const size_t len = run_end - run_start;
        if (len <= 1)
            return;
        if (len <= 32) {
            for (size_t i = run_start + 1; i < run_end; ++i) {
                unsigned val = cps[i];
                unsigned cl = cc(val);
                size_t j = i;
                while (j > run_start && cc(cps[j - 1]) > cl) {
                    cps[j] = cps[j - 1];
                    --j;
                }
                cps[j] = val;
            }
            return;
        }
        const size_t scratch_cap = (links.capacity() * sizeof(Link)) / sizeof(unsigned);
        if (len <= scratch_cap && links.data() != nullptr) {
            size_t counts[256]{};
            for (size_t i = run_start; i < run_end; ++i)
                ++counts[cc(cps[i]) & 0xFFu];
            size_t offsets[256]{};
            size_t acc = 0;
            for (int k = 0; k < 256; ++k) {
                offsets[k] = acc;
                acc += counts[k];
            }
            auto *tmp = reinterpret_cast<unsigned *>(links.data());
            for (size_t i = run_start; i < run_end; ++i) {
                unsigned val = cps[i];
                tmp[offsets[cc(val) & 0xFFu]++] = val;
            }
            std::copy_n(tmp, len, cps.data() + run_start);
        } else {
            std::stable_sort(cps.begin() + run_start, cps.begin() + run_end,
                             [](unsigned a, unsigned b) { return cc(a) < cc(b); });
        }
    }
    static unsigned composition(unsigned a, unsigned b) {
        if (a >= 0x1100 && a <= 0x1112 && b >= 0x1161 && b <= 0x1175)
            return 0xac00 + (a - 0x1100) * 588 + (b - 0x1161) * 28;
        if (a >= 0xac00 && a < 0xd7a4 && (a - 0xac00) % 28 == 0 && b > 0x11a7 && b <= 0x11c2)
            return a + b - 0x11a7;
        auto p = lookup(compose, uint64_t(a) << 21 | b);
        return p ? p->value : 0;
    }
    View nfc(View v) {
        if (std::all_of(v.begin(), v.end(), [](unsigned char c) { return c < 128; }))
            return v;
        cps.clear();
        for (size_t i = 0; i < v.size();)
            append_cp(codepoint(v, i));
        for (size_t i = 0; i < cps.size();) {
            if (cc(cps[i]) == 0) {
                ++i;
                continue;
            }
            size_t j = i + 1;
            while (j < cps.size() && cc(cps[j]) != 0)
                ++j;
            sort_combining_run(i, j);
            i = j;
        }
        unsigned previous = 0;
        size_t starter = 0, n = 0;
        for (unsigned c : cps) {
            unsigned cl = cc(c), merged = 0;
            if (n && (previous == 0 || previous < cl))
                merged = composition(cps[starter], c);
            if (merged)
                cps[starter] = merged;
            else {
                if (!cl)
                    starter = n;
                cps[n++] = c;
                previous = cl;
            }
        }
        normalized.clear();
        for (size_t i = 0; i < n; ++i) {
            char bytes[4];
            normalized.append(bytes, utf8(bytes, cps[i]));
        }
        return normalized;
    }
    void ordinary(View raw, std::vector<int> &out) {
        if (!scalar_id.empty())
            return gemma_text(raw, out);
        if (!use_nfc) {
            for (size_t i = 0; i < raw.size();) {
                if (static_cast<unsigned char>(raw[i]) < 128)
                    ++i;
                else
                    (void)codepoint(raw, i);
            }
        }
        View v = use_nfc ? nfc(raw) : raw;
        size_t pos = 0;
        while (pos < v.size()) {
            int rc = pcre2_match(regex, (PCRE2_SPTR)v.data(), v.size(), pos,
                                 PCRE2_ANCHORED | PCRE2_NO_UTF_CHECK, match, nullptr);
            demand(rc > 0, "pretokenizer failed");
            auto end = pcre2_get_ovector_pointer(match)[1];
            demand(end > pos, "empty tokenizer match");
            bpe(v.substr(pos, end - pos), out);
            pos = end;
            demand(out.size() <= context_limit, "context limit");
        }
    }

  public:
    enum class Family { Qwen, EmbeddingGemma, Muse, Gemma4 };
    explicit Tokenizer(const char *path, size_t context = 32768, Family family = Family::Qwen)
        : context_limit(context), pieces(family == Family::EmbeddingGemma ? 262144 : 248320) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        auto sz = f.tellg();
        demand(sz > 0 && sz < (48 << 20), "invalid tokenizer file");
        std::string data(sz, 0);
        f.seekg(0);
        f.read(data.data(), sz);
        // --render-chat auto has no descriptor. Only the pinned Gemma 4
        // tokenizer can enter this decoder (load_gemma checks its digest).
        gemma4 = family == Family::Gemma4 ||
                 (family == Family::Qwen && data.find("\"<|think|>\"") != std::string::npos &&
                  data.find("\"<|channel>\"") != std::string::npos);
        if (family == Family::EmbeddingGemma || gemma4) {
            pieces.resize(262144);
            load_gemma(data);
            return;
        }
        const size_t json_cap = (family == Family::Muse || sz > (15 << 20)) ? 2600000u : 600000u;
        Json j(json_cap);
        j.parse(data.data(), data.size());
        int model = j.field(0, "model"), vocab = j.field(model, "vocab"), merges = j.field(model, "merges");
        demand(vocab >= 0 && merges >= 0, "expected BPE tokenizer");
        std::array<int, 512> bytes;
        bytes.fill(-1);
        int extra = 256;
        for (int i = 0; i < 256; ++i)
            bytes[(i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174 ? i : extra++] = i;
        std::unordered_map<View, int> ids;
        ids.reserve(250000);
        for (int i = vocab + 1; i < j[vocab].end; i = j[i].end) {
            int id = j.number(i, -1);
            demand(id >= 0 && id < int(pieces.size()), "invalid vocab ID");
            ids.emplace(j[i].key, id);
            View key = j[i].key;
            auto &piece = pieces[id];
            for (size_t p = 0; p < key.size();) {
                unsigned c = codepoint(key, p);
                demand(c < bytes.size() && bytes[c] >= 0, "invalid byte-level vocabulary");
                piece += char(bytes[c]);
            }
            if (piece.size() == 1)
                byte_id[(unsigned char)piece[0]] = id;
        }
        pairs.reserve(family == Family::Muse ? 500000 : 250000);
        std::string joined;
        for (int i = merges + 1; i < j[merges].end; i = j[i].end) {
            View a, b;
            if (j[i].type == '[') {
                a = j.str(i + 1);
                b = j.str(i + 2);
            } else {
                View s = j.str(i);
                size_t cut = s.find(' ');
                demand(cut != View::npos, "invalid merge");
                a = s.substr(0, cut);
                b = s.substr(cut + 1);
            }
            joined.assign(a);
            joined.append(b);
            pairs.emplace(pair(ids.at(a), ids.at(b)), Merge{i, ids.at(joined)});
        }
        int added = j.field(0, "added_tokens");
        for (int i = added + 1; i < j[added].end; i = j[i].end) {
            int id = j.number(j.field(i, "id"), -1);
            pieces.at(id) = j.str(j.field(i, "content"));
            special.push_back(id);
        }
        std::sort(special.begin(), special.end(), [&](int a, int b) {
            return pieces[a].size() != pieces[b].size() ? pieces[a].size() > pieces[b].size() : a < b;
        });
        constexpr View role = "<|im_start|>";
        role_boundary_safe = pieces[248045] == role &&
            std::none_of(special.begin(), special.end(), [&](int id) {
                View piece = pieces[id];
                return piece.find('<', 1) != View::npos || (id != 248045 && piece.starts_with(role));
            });
        int norm = j.field(0, "normalizer");
        if (norm >= 0 && j[norm].type == '{') {
            int nt = j.field(norm, "type");
            use_nfc = (nt >= 0 && j[nt].type == '"' && j[nt].text == "NFC");
        }
        auto seq = j.field(j.field(0, "pre_tokenizer"), "pretokenizers");
        View pattern = j.str(j.field(j.field(seq + 1, "pattern"), "Regex"));
        int err;
        size_t off;
        regex = pcre2_compile((PCRE2_SPTR)pattern.data(), pattern.size(), PCRE2_UTF | PCRE2_UCP, &err, &off,
                              nullptr);
        demand(regex, "invalid tokenizer pattern");
        match = pcre2_match_data_create_from_pattern(regex, nullptr);
        prefault(links, max_input_bytes);
        prefault(heap, 2 * max_input_bytes);
        prefault(cps, max_input_bytes);
        prefault(normalized, 3 * max_input_bytes);
    }
    ~Tokenizer() {
        pcre2_match_data_free(match);
        pcre2_code_free(regex);
    }
    void encode(View s, std::vector<int> &out, bool reuse_roles = false) {
        demand(s.size() <= max_input_bytes, "prompt byte limit");
        reuse_roles = reuse_roles && role_boundary_safe && out.empty();
        if (!scalar_id.empty() && !gemma4) {
            demand(out.size() < context_limit, "context limit");
            out.push_back(2);
        }
        size_t p = 0, plain = 0;
        size_t prefix_bytes = 0, prefix_tokens = 0;
        if (reuse_roles && !role_prefix.empty() && s.starts_with(role_prefix)) {
            out = role_ids;
            p = plain = role_prefix.size();
        }
        while ((p = s.find('<', p)) != View::npos) {
            int selected = -1;
            for (int id : special)
                if (s.substr(p).starts_with(pieces[id])) {
                    selected = id;
                    break;
                }
            if (selected < 0) {
                ++p;
                continue;
            }
            ordinary(s.substr(plain, p - plain), out);
            demand(out.size() < context_limit, "context limit");
            out.push_back(selected);
            p += pieces[selected].size();
            plain = p;
            if (reuse_roles && selected == 248045) {
                prefix_bytes = p;
                prefix_tokens = out.size();
            }
        }
        ordinary(s.substr(plain), out);
        if (!scalar_id.empty() && !gemma4) {
            demand(out.size() < context_limit, "context limit");
            out.push_back(1);
        }
        demand(out.size() <= context_limit, "context limit");
        if (prefix_bytes) {
            // Invalidate the key before changing the value, including on allocation failure.
            role_prefix.clear();
            role_ids.assign(out.begin(), out.begin() + prefix_tokens);
            role_prefix.assign(s.substr(0, prefix_bytes));
        }
    }
    View piece(int id) const { return pieces.at(id); }
    bool is_gemma4() const { return gemma4; }
    bool has_nfc_normalizer() const { return use_nfc; }
};
} // namespace pdx::server
