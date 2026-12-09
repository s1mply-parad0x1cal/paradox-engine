#pragma once
#include "../common/json.h"
#include <string>
#include <vector>

namespace pdx::server {

inline void compact_json(const Json &j, int i, std::string &s) {
    const auto &node = j[i];
    if (node.type == '[' || node.type == '{') {
        s += node.type;
        for (int n = i + 1; n < node.end; n = j[n].end) {
            if (n != i + 1)
                s += ',';
            if (node.type == '{') {
                quote(s, j[n].key);
                s += ':';
            }
            compact_json(j, n, s);
        }
        s += node.type == '{' ? '}' : ']';
    } else if (node.type == '"') {
        quote(s, node.text);
    } else {
        s += node.text;
    }
}

struct ToolParamRule {
    std::string func;
    std::string param;
    std::string type;
};

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments;
};

inline View lookup_param_type(const std::vector<ToolParamRule> &rules, View func, View param) {
    for (const auto &r : rules) {
        if (r.func == func && r.param == param)
            return r.type;
    }
    return {};
}

inline void coerce_param_value(View raw_val, View expected_type, std::string &out) {
    if (expected_type == "string") {
        quote(out, raw_val);
        return;
    }
    View tv;
    try {
        tv = trim(raw_val);
    } catch (...) {
        quote(out, raw_val);
        return;
    }
    if (!tv.empty()) {
        std::string cand(tv);
        if (cand == "True")
            cand = "true";
        else if (cand == "False")
            cand = "false";
        else if (cand == "None")
            cand = "null";
        try {
            std::string parse_buf = cand;
            Json sub(2048);
            sub.parse(parse_buf.data(), parse_buf.size());
            char rt = sub[0].type;
            bool ok = false;
            if (expected_type == "boolean")
                ok = (rt == 't' || rt == 'f' || rt == 'n');
            else if (expected_type == "integer" || expected_type == "number")
                ok = (rt == '-' || (rt >= '0' && rt <= '9') || rt == 'n');
            else if (expected_type == "object")
                ok = (rt == '{' || rt == 'n');
            else if (expected_type == "array")
                ok = (rt == '[' || rt == 'n');
            else
                ok = (rt == '{' || rt == '[' || rt == 't' || rt == 'f' || rt == 'n' || rt == '-' ||
                      (rt >= '0' && rt <= '9') || rt == '"');
            if (ok) {
                compact_json(sub, 0, out);
                return;
            }
        } catch (...) {
        }
    }
    quote(out, raw_val);
}

inline bool parse_tool_call_block(View raw_inner, const std::vector<ToolParamRule> &rules, uint64_t turn,
                                  int call_idx, ParsedToolCall &out) {
    try {
        // Validate UTF-8 across the tool_call block so generated arguments are always valid UTF-8 JSON.
        for (size_t i = 0; i < raw_inner.size();) {
            if (static_cast<unsigned char>(raw_inner[i]) < 128)
                ++i;
            else
                (void)codepoint(raw_inner, i);
        }
        View inner = trim(raw_inner);
        auto fn_pos = inner.find("<function=");
        if (fn_pos != View::npos) {
            size_t name_start = fn_pos + 10;
            auto name_end = inner.find('>', name_start);
            if (name_end == View::npos)
                return false;
            View fname = trim(inner.substr(name_start, name_end - name_start));
            if (fname.empty())
                return false;
            auto fn_close = inner.rfind("</function>");
            View body = inner.substr(name_end + 1,
                                     (fn_close != View::npos && fn_close > name_end) ? (fn_close - (name_end + 1))
                                                                                      : View::npos);
            std::string args_json = "{";
            bool first = true;
            size_t cur = 0;
            while (cur < body.size()) {
                auto p_open = body.find("<parameter=", cur);
                if (p_open == View::npos)
                    break;
                size_t pk_start = p_open + 11;
                auto pk_end = body.find('>', pk_start);
                if (pk_end == View::npos)
                    break;
                View pname = trim(body.substr(pk_start, pk_end - pk_start));
                size_t val_start = pk_end + 1;
                auto p_close = body.find("</parameter>", val_start);
                size_t val_end = (p_close != View::npos) ? p_close : body.size();
                View pval = body.substr(val_start, val_end - val_start);
                if (pval.starts_with("\r\n"))
                    pval.remove_prefix(2);
                else if (pval.starts_with('\n'))
                    pval.remove_prefix(1);
                if (pval.ends_with("\r\n"))
                    pval.remove_suffix(2);
                else if (pval.ends_with('\n'))
                    pval.remove_suffix(1);
                if (!pname.empty()) {
                    if (!first)
                        args_json += ',';
                    first = false;
                    quote(args_json, pname);
                    args_json += ':';
                    coerce_param_value(pval, lookup_param_type(rules, fname, pname), args_json);
                }
                cur = (p_close != View::npos) ? (p_close + 12) : body.size();
            }
            args_json += '}';
            out.id = "call_" + std::to_string(turn) + "_" + std::to_string(call_idx);
            out.name = std::string(fname);
            out.arguments = std::move(args_json);
            return true;
        }
        if (!inner.empty() && inner.front() == '{') {
            std::string buf(inner);
            Json tj(4096);
            tj.parse(buf.data(), buf.size());
            if (tj[0].type != '{')
                return false;
            int fn = tj.field(0, "function");
            int src = (fn >= 0 && tj[fn].type == '{') ? fn : 0;
            int nm = tj.field(src, "name");
            if (nm < 0 || tj[nm].type != '"')
                return false;
            View fname = trim(tj[nm].text);
            if (fname.empty())
                return false;
            std::string args_json = "{}";
            int af = tj.field(src, "arguments");
            if (af >= 0 && tj[af].type == '{') {
                args_json.clear();
                compact_json(tj, af, args_json);
            } else if (af >= 0 && tj[af].type == '"') {
                std::string abuf(trim(tj[af].text));
                if (!abuf.empty()) {
                    Json aj(2048);
                    aj.parse(abuf.data(), abuf.size());
                    if (aj[0].type == '{') {
                        args_json.clear();
                        compact_json(aj, 0, args_json);
                    }
                }
            }
            out.id = "call_" + std::to_string(turn) + "_" + std::to_string(call_idx);
            out.name = std::string(fname);
            out.arguments = std::move(args_json);
            return true;
        }
    } catch (...) {
        return false;
    }
    return false;
}

} // namespace pdx::server
