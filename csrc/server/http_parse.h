#pragma once
#include "../common/json.h"
#include <cstring>
#include <strings.h>

namespace pdx::server {

struct Request {
    View line;
    char *body = nullptr;
    size_t bytes = 0;
};

inline int parse_http_int(View v) {
    int n = 0;
    auto [p, ec] = std::from_chars(v.data(), v.data() + v.size(), n);
    demand(ec == std::errc{} && p == v.end(), "invalid integer");
    return n;
}

// Incremental HTTP/1.1 framing parser over [buf .. buf + used) with total capacity cap.
// Returns true once a complete request (headers + Content-Length body) is parsed into out;
// returns false if more socket bytes are needed; throws std::runtime_error on malformed input.
inline bool try_parse_http_request(char *buf, size_t used, size_t cap, size_t &scan_start,
                                   size_t &body_off, size_t &content_len, View &req_line, Request &out) {
    View data(buf, used);
    if (!body_off) {
        auto stop = data.find("\r\n\r\n", scan_start);
        scan_start = used > 3 ? used - 3 : 0;
        if (stop == View::npos) {
            demand(used < 16384, "headers too large");
            return false;
        }
        demand(stop <= 16384, "headers too large");
        body_off = stop + 4;
        auto first = data.find("\r\n");
        req_line = data.substr(0, first);
        demand(!req_line.empty(), "empty request line");
        for (unsigned char ch : req_line)
            demand(ch >= 32 && ch != 127, "control byte in request line");

        size_t at = first + 2;
        bool seen_len = false;
        while (at < stop) {
            auto end = data.find("\r\n", at);
            auto h = data.substr(at, end - at);
            auto colon = h.find(':');
            demand(colon != View::npos && colon > 0, "invalid header");
            auto k = h.substr(0, colon);
            for (unsigned char ch : k)
                demand(ch > 32 && ch != 127, "invalid header name");
            auto eq = [&](View key) {
                return k.size() == key.size() && !strncasecmp(k.data(), key.data(), k.size());
            };
            demand(!eq("Transfer-Encoding"), "unsupported transfer encoding");
            if (eq("Content-Length")) {
                demand(!seen_len, "duplicate length");
                seen_len = true;
                View val = trim(h.substr(colon + 1));
                demand(!val.empty() && val[0] >= '0' && val[0] <= '9', "invalid content length");
                int amount = parse_http_int(val);
                demand(amount >= 0 && size_t(amount) <= cap - body_off, "invalid content length");
                content_len = size_t(amount);
            }
            at = end + 2;
        }
        if (req_line.starts_with("POST "))
            demand(seen_len, "missing content length");
        if (req_line.starts_with("GET "))
            demand(content_len == 0, "unexpected GET body");
    }
    if (used >= body_off + content_len) {
        out = {req_line, buf + body_off, content_len};
        return true;
    }
    demand(used < cap, "request too large");
    return false;
}

} // namespace pdx::server
