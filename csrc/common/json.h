#pragma once
#include <charconv>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
namespace pdx::server {
using View = std::string_view;
inline void demand(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}
inline int utf8(char *dst, uint32_t c) {
    if (c < 128) {
        dst[0] = char(c);
        return 1;
    }
    if (c < 2048) {
        dst[0] = char(192 | (c >> 6));
        dst[1] = char(128 | (c & 63));
        return 2;
    }
    if (c < 65536) {
        dst[0] = char(224 | (c >> 12));
        dst[1] = char(128 | ((c >> 6) & 63));
        dst[2] = char(128 | (c & 63));
        return 3;
    }
    dst[0] = char(240 | (c >> 18));
    dst[1] = char(128 | ((c >> 12) & 63));
    dst[2] = char(128 | ((c >> 6) & 63));
    dst[3] = char(128 | (c & 63));
    return 4;
}
inline uint32_t codepoint(View v, size_t &i) {
    unsigned a = (unsigned char)v[i++];
    if (a < 128)
        return a;
    int n = a < 224 ? 1 : a < 240 ? 2 : 3;
    demand(a >= 194 && a <= 244 && i + n <= v.size(), "invalid UTF-8");
    uint32_t c = a & ((1u << (6 - n)) - 1);
    for (int j = 0; j < n; ++j) {
        unsigned b = (unsigned char)v[i++];
        demand((b & 192) == 128, "invalid UTF-8");
        c = (c << 6) | (b & 63);
    }
    demand(!(c >= 0xd800 && c <= 0xdfff) && c <= 0x10ffff && (n < 2 || c >= 2048) && (n < 3 || c >= 65536),
           "invalid UTF-8");
    return c;
}
constexpr int max_input_bytes = 4 << 20;
inline bool whitespace(uint32_t c) {
    return (c >= 9 && c <= 13) || (c >= 28 && c <= 32) || c == 0x85 || c == 0xa0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f ||
           c == 0x3000;
}
inline View trim(View s) {
    size_t start = 0, end = s.size();
    while (start < end) {
        size_t next = start;
        if (!whitespace(codepoint(s, next)))
            break;
        start = next;
    }
    while (start < end) {
        size_t last = end - 1;
        while (last > start && ((unsigned char)s[last] & 192) == 128)
            --last;
        size_t next = last;
        if (!whitespace(codepoint(s, next)))
            break;
        end = last;
    }
    return s.substr(start, end - start);
}
template <class Vec> inline void prefault(Vec &v, size_t n) {
    v.resize(n);
    auto *p = reinterpret_cast<volatile unsigned char *>(v.data());
    size_t bytes = n * sizeof(typename Vec::value_type);
    for (size_t i = 0; i < bytes; i += 4096)
        p[i] = 0;
    v.clear();
}
struct Node {
    View key, text;
    char type = 0;
    int end = 0;
};
class Json {
    std::vector<Node> nodes;
    char *at = nullptr, *limit = nullptr;
    void space() {
        while (at < limit && (*at == ' ' || *at == '\t' || *at == '\r' || *at == '\n'))
            ++at;
    }
    char take() {
        demand(at != limit, "truncated JSON");
        return *at++;
    }
    unsigned hex4() {
        unsigned c = 0;
        for (int i = 0; i < 4; ++i) {
            int b = take();
            int n = b >= '0' && b <= '9' ? b - '0' : (b | 32) - 'a' + 10;
            demand((b >= '0' && b <= '9') || ((b | 32) >= 'a' && (b | 32) <= 'f'), "invalid unicode escape");
            c = c * 16 + n;
        }
        return c;
    }
    View string() {
        demand(take() == '"', "expected string");
        char *start = at, *dst = at;
        while (at < limit) {
            char c = take();
            if (c == '"')
                return {start, size_t(dst - start)};
            unsigned char uc = static_cast<unsigned char>(c);
            demand(uc >= 32, "control byte in string");
            if (uc >= 128) {
                size_t idx = 0;
                View rem(at - 1, size_t(limit - (at - 1)));
                (void)codepoint(rem, idx);
                for (size_t k = 0; k < idx; ++k)
                    dst[k] = rem[k];
                dst += idx;
                at = (at - 1) + idx;
                continue;
            }
            if (c != '\\') {
                *dst++ = c;
                continue;
            }
            switch (c = take()) {
            case '"':
            case '/':
            case '\\':
                *dst++ = c;
                break;
            case 'b':
                *dst++ = '\b';
                break;
            case 'f':
                *dst++ = '\f';
                break;
            case 'n':
                *dst++ = '\n';
                break;
            case 'r':
                *dst++ = '\r';
                break;
            case 't':
                *dst++ = '\t';
                break;
            case 'u': {
                unsigned u = hex4();
                if (u >= 0xd800 && u <= 0xdbff) {
                    demand(take() == '\\' && take() == 'u', "missing low surrogate");
                    unsigned l = hex4();
                    demand(l >= 0xdc00 && l <= 0xdfff, "invalid low surrogate");
                    u = 0x10000 + ((u - 0xd800) << 10) + (l - 0xdc00);
                }
                demand(u < 0xd800 || u > 0xdfff, "unpaired surrogate");
                dst += utf8(dst, u);
                break;
            }
            default:
                throw std::runtime_error("invalid escape");
            }
        }
        throw std::runtime_error("unterminated string");
    }
    int value(View key, int depth) {
        space();
        demand(at < limit && depth <= 48 && nodes.size() < nodes.capacity(), "JSON exceeds limit");
        int i = nodes.size();
        char t = *at;
        nodes.push_back({key, {}, t, 0});
        if (t == '{' || t == '[') {
            ++at;
            space();
            char close = t == '{' ? '}' : ']';
            if (at == limit || *at != close)
                for (;;) {
                    space();
                    View k;
                    if (t == '{') {
                        k = string();
                        space();
                        demand(take() == ':', "expected colon");
                    }
                    value(k, depth + 1);
                    space();
                    if (at != limit && *at == close)
                        break;
                    demand(take() == ',', "expected comma");
                }
            demand(take() == close, "invalid container");
        } else if (t == '"')
            nodes[i].text = string();
        else {
            char *start = at;
            while (at < limit && *at != ',' && *at != ']' && *at != '}' && (unsigned char)*at > 32)
                ++at;
            View s(start, at - start);
            demand(!s.empty(), "missing value");
            if (s != "true" && s != "false" && s != "null") {
                size_t p = s[0] == '-';
                auto digit = [&] { return p < s.size() && s[p] >= '0' && s[p] <= '9'; };
                demand(digit(), "invalid JSON number");
                if (s[p] == '0')
                    ++p;
                else
                    while (digit())
                        ++p;
                if (p < s.size() && s[p] == '.') {
                    ++p;
                    demand(digit(), "missing fraction");
                    while (digit())
                        ++p;
                }
                if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
                    ++p;
                    if (p < s.size() && (s[p] == '+' || s[p] == '-'))
                        ++p;
                    demand(digit(), "missing exponent");
                    while (digit())
                        ++p;
                }
                demand(p == s.size(), "invalid JSON number");
                double n;
                auto [e, ec] = std::from_chars(start, at, n);
                demand(ec == std::errc{} && e == at && std::isfinite(n) &&
                           (t == '-' || (t >= '0' && t <= '9')),
                       "invalid JSON number");
            }
            nodes[i].text = s;
        }
        nodes[i].end = nodes.size();
        return i;
    }

  public:
    explicit Json(size_t max_nodes) { prefault(nodes, max_nodes); }
    void parse(char *data, size_t bytes) {
        nodes.clear();
        at = data;
        limit = data + bytes;
        value({}, 0);
        space();
        demand(at == limit, "trailing JSON");
    }
    const Node &operator[](int i) const { return nodes.at(i); }
    int field(int i, View name) const {
        if (i < 0 || nodes[i].type != '{')
            return -1;
        for (int j = i + 1; j < nodes[i].end; j = nodes[j].end)
            if (nodes[j].key == name)
                return j;
        return -1;
    }
    View str(int i) const {
        demand(i >= 0 && nodes[i].type == '"', "expected JSON string");
        return nodes[i].text;
    }
    template <class T> T number(int i, T fallback) const {
        if (i < 0)
            return fallback;
        demand(nodes[i].type == '-' || (nodes[i].type >= '0' && nodes[i].type <= '9'),
               "expected JSON number");
        View v = nodes[i].text;
        T n{};
        auto [e, ec] = std::from_chars(v.data(), v.data() + v.size(), n);
        demand(nodes[i].type != '"' && ec == std::errc{} && e == v.end(), "invalid number");
        return n;
    }
    bool boolean(int i, bool fallback) const {
        if (i < 0)
            return fallback;
        demand(nodes[i].type == 't' || nodes[i].type == 'f', "expected boolean");
        return nodes[i].type == 't';
    }
};
inline void quote(std::string &s, View v) {
    s += '"';
    const char *h = "0123456789abcdef";
    for (unsigned char c : v) {
        if (c == '"' || c == '\\') {
            s += '\\';
            s += char(c);
        } else if (c == '\n')
            s += "\\n";
        else if (c == '\t')
            s += "\\t";
        else if (c == '\r')
            s += "\\r";
        else if (c == '\f')
            s += "\\f";
        else if (c == '\b')
            s += "\\b";
        else if (c < 32) {
            s += "\\u00";
            s += h[c >> 4];
            s += h[c & 15];
        } else
            s += char(c);
    }
    s += '"';
}
} // namespace pdx::server

namespace pdx {
using server::Json;
using server::Node;
using server::View;
using server::demand;
using server::quote;
} // namespace pdx
