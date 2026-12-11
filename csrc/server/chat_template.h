#pragma once
#include "json.h"
#include <algorithm>
namespace pdx::server {
inline constexpr char tool_instructions[] = R"PDX(
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>)PDX";
// White-space and escaping used by the upstream Jinja tojson filter.
inline void template_json(const Json &j, int i, std::string &s) {
    auto &node = j[i];
    if (node.type == '[' || node.type == '{') {
        s += node.type;
        for (int n = i + 1; n < node.end; n = j[n].end) {
            if (n != i + 1)
                s += ", ";
            if (node.type == '{') {
                quote(s, j[n].key);
                s += ": ";
            }
            template_json(j, n, s);
        }
        s += node.type == '{' ? '}' : ']';
    } else if (node.type == '"')
        quote(s, node.text);
    else
        s += node.text;
}
inline void render_chat(const Json &j, int messages, bool thinking, std::string &prompt,
                        std::string &buffer, bool openai_wire = false) {
    demand(messages >= 0 && j[messages].type == '[' && j[messages].end > messages + 1,
           "messages must be a nonempty array");
    auto role = [&](int i) -> View {
        View r = j.str(j.field(i, "role"));
        return (openai_wire && r == "developer") ? View("system") : r;
    };
    auto content = [&](int i) -> View {
        int c = j.field(i, "content");
        if (c < 0 || j[c].type == 'n')
            return {};
        if (j[c].type == '"')
            return trim(j[c].text);
        demand(j[c].type == '[', "unsupported message content");
        buffer.clear();
        for (int a = c + 1; a < j[c].end; a = j[a].end)
            buffer += j.str(j.field(a, "text"));
        return trim(buffer);
    };
    int last_user = -1;
    for (int i = messages + 1; i < j[messages].end; i = j[i].end)
        if (role(i) == "user") {
            View text = content(i);
            if (!(text.starts_with("<tool_response>") && text.ends_with("</tool_response>")))
                last_user = i;
        }
    demand(last_user >= 0, "no user query");
    int tools = j.field(0, "tools");
    prompt.clear();
    bool definitions = tools >= 0 && j[tools].type == '[' && j[tools].end > tools + 1;
    if (definitions) {
        prompt = "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>";
        for (int t = tools + 1; t < j[tools].end; t = j[t].end) {
            prompt += '\n';
            template_json(j, t, prompt);
        }
        prompt += tool_instructions;
        if (role(messages + 1) == "system") {
            View text = content(messages + 1);
            if (!text.empty()) {
                prompt += "\n\n";
                prompt += text;
            }
        }
        prompt += "<|im_end|>\n";
    }
    View prev;
    for (int i = messages + 1; i < j[messages].end; i = j[i].end) {
        View type = role(i), text = content(i);
        if (type == "system") {
            if (!openai_wire)
                demand(i == messages + 1, "system message must come first");
            if (definitions && i == messages + 1)
                continue;
        }
        if (type == "tool") {
            if (prev != "tool")
                prompt += "<|im_start|>user";
            prompt += "\n<tool_response>\n";
            prompt += text;
            prompt += "\n</tool_response>";
            if (j[i].end == j[messages].end || role(j[i].end) != "tool")
                prompt += "<|im_end|>\n";
            prev = type;
            continue;
        }
        demand(type == "user" || type == "assistant" || type == "system", "unsupported message role");
        prompt += "<|im_start|>";
        prompt += type;
        prompt += '\n';
        if (type == "assistant") {
            View reason;
            int rn = j.field(i, "reasoning_content");
            if (rn >= 0 && j[rn].type == '"')
                reason = trim(j[rn].text);
            else if (auto end = text.find("</think>"); end != View::npos) {
                reason = text.substr(0, end);
                auto opening = reason.rfind("<think>");
                if (opening != View::npos)
                    reason.remove_prefix(opening + 7);
                reason = trim(reason);
                text.remove_prefix(text.rfind("</think>") + 8);
                while (text.starts_with('\n'))
                    text.remove_prefix(1);
            }
            if (i > last_user) {
                prompt += "<think>\n";
                prompt += reason;
                prompt += "\n</think>\n\n";
            }
            prompt += text;
            int calls = j.field(i, "tool_calls");
            if (calls >= 0 && j[calls].type == '[')
                for (int a = calls + 1; a < j[calls].end; a = j[a].end) {
                    int f = j.field(a, "function");
                    if (f < 0)
                        f = a;
                    if (a == calls + 1 && !trim(text).empty())
                        prompt += "\n\n";
                    else if (a != calls + 1)
                        prompt += '\n';
                    prompt += "<tool_call>\n<function=";
                    prompt += j.str(j.field(f, "name"));
                    prompt += ">\n";
                    int args = j.field(f, "arguments");
                    auto emit_q35_args = [&](const Json &aj, int obj) {
                        for (int k = obj + 1; k < aj[obj].end; k = aj[k].end) {
                            prompt += "<parameter=";
                            prompt += aj[k].key;
                            prompt += ">\n";
                            if (aj[k].type == '"')
                                prompt += aj[k].text;
                            else if (aj[k].type == 't')
                                prompt += "True";
                            else if (aj[k].type == 'f')
                                prompt += "False";
                            else if (aj[k].type == 'n')
                                prompt += "None";
                            else
                                template_json(aj, k, prompt);
                            prompt += "\n</parameter>\n";
                        }
                    };
                    if (args >= 0 && !(openai_wire && j[args].type == 'n')) {
                        if (j[args].type == '{') {
                            emit_q35_args(j, args);
                        } else if (openai_wire && j[args].type == '"') {
                            View raw = trim(j[args].text);
                            if (!raw.empty()) {
                                std::string copy(raw);
                                Json sub(4096);
                                sub.parse(copy.data(), copy.size());
                                demand(sub[0].type == '{', "function arguments must be an object");
                                emit_q35_args(sub, 0);
                            }
                        } else {
                            demand(false, "function arguments must be an object");
                        }
                    }
                    prompt += "</function>\n</tool_call>";
                }
        } else
            prompt += text;
        prompt += "<|im_end|>\n";
        prev = type;
        demand(prompt.size() < max_input_bytes, "prompt byte limit");
    }
    prompt += "<|im_start|>assistant\n<think>\n";
    if (!thinking)
        prompt += "\n</think>\n\n";
}

inline void render_chat_qwen4(const Json &j, int messages, bool &thinking, std::string &prompt,
                              std::string &buffer, bool openai_wire = false) {
    demand(messages >= 0 && j[messages].type == '[' && j[messages].end > messages + 1,
           "messages must be a nonempty array");

    int kwargs = j.field(0, "chat_template_kwargs");
    auto kwarg = [&](View name) {
        int idx = j.field(0, name);
        if (idx < 0 && kwargs >= 0 && j[kwargs].type == '{')
            idx = j.field(kwargs, name);
        return idx;
    };

    int et_idx = kwarg("enable_thinking");
    if (et_idx >= 0 && j[et_idx].type != 'n')
        demand(j[et_idx].type == 't' || j[et_idx].type == 'f',
               "Unexpected enable_thinking. Expected true, false or none.");

    int re_idx = kwarg("reasoning_effort");
    bool has_re = false;
    View re;
    if (re_idx >= 0 && j[re_idx].type != 'n') {
        demand(j[re_idx].type == '"', "Unexpected reasoning_effort. Expected string or null.");
        re = j[re_idx].text;
        if (openai_wire) {
            if (re == "max")
                re = "xhigh";
            else if (re == "medium")
                re = "high";
            else if (re == "minimal")
                re = "low";
            else if (re == "none")
                re = "off";
        }
        demand(re == "xhigh" || re == "high" || re == "low" || re == "off",
               "Unexpected reasoning effort. Supported efforts are xhigh, high, low and off.");
        has_re = true;
    }

    View effort = "high";
    if (et_idx < 0 || j[et_idx].type == 'n') {
        effort = has_re ? re : View("high");
    } else if (j[et_idx].type == 't') {
        demand(!has_re || re != "off",
               "Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.");
        effort = has_re ? re : View("high");
    } else {
        demand(!has_re || re == "off",
               "Conflicting thinking settings: enable_thinking=false with reasoning_effort.");
        effort = "off";
    }
    thinking = (effort != "off");

    int pt_idx = kwarg("preserve_thinking");
    bool preserve = true;
    if (pt_idx >= 0 && j[pt_idx].type != 'n') {
        demand(j[pt_idx].type == 't' || j[pt_idx].type == 'f',
               "Unexpected preserve_thinking. Expected true, false or none.");
        preserve = (j[pt_idx].type == 't');
    }

    prompt = "<|im_start|>system\nReasoning effort is set to ";
    prompt += effort;
    prompt += '.';

    int tools = j.field(0, "tools");
    if (tools >= 0 && j[tools].type != 'n') {
        demand(j[tools].type == '[', "tools must be an array");
        if (j[tools].end > tools + 1) {
            prompt += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                      "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
            for (int t = tools + 1; t < j[tools].end; t = j[t].end) {
                demand(j[t].type == '{', "Unexpected tool spec. Expected a function schema dict.");
                int tp = j.field(t, "type");
                int fn = j.field(t, "function");
                if (tp >= 0 && j[tp].type == '"' && j[tp].text == "function" && fn >= 0) {
                    template_json(j, t, prompt);
                } else if (fn >= 0) {
                    prompt += "{\"type\": \"function\", \"function\": ";
                    template_json(j, fn, prompt);
                    prompt += '}';
                } else {
                    prompt += "{\"type\": \"function\", \"function\": ";
                    template_json(j, t, prompt);
                    prompt += '}';
                }
                prompt += '\n';
            }
            prompt += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                      "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
                      "{parameter-value}\n</parameter>\n</function>\n</tool_call>";
        }
    }
    prompt += "<|im_end|>\n";

    auto append_text_default = [&](int txt, std::string &dst) {
        if (txt < 0 || j[txt].type == 'n' || j[txt].type == 'f')
            return;
        char t = j[txt].type;
        if (t == '"') {
            dst += j[txt].text;
        } else if (t == '[' || t == '{') {
            if (j[txt].end > txt + 1)
                template_json(j, txt, dst);
        } else if (t == 't') {
            dst += "true";
        } else if (j[txt].text != "0" && j[txt].text != "0.0") {
            template_json(j, txt, dst);
        }
    };

    auto render_content = [&](int c, std::string &dst) {
        if (c < 0 || j[c].type == 'n')
            return;
        if (j[c].type == '"') {
            dst += j[c].text;
        } else if (j[c].type == '[') {
            for (int a = c + 1; a < j[c].end; a = j[a].end) {
                if (j[a].type == '"') {
                    dst += j[a].text;
                    continue;
                }
                demand(j[a].type == '{', "unsupported content part");
                int tp = j.field(a, "type");
                View pt = (tp >= 0 && j[tp].type == '"') ? j[tp].text : View{};
                if (pt == "text") {
                    append_text_default(j.field(a, "text"), dst);
                } else if (pt == "image" || pt == "image_url") {
                    dst += "<|vision_start|><|image_pad|><|vision_end|>";
                } else if (pt == "video" || pt == "video_url") {
                    dst += "<|vision_start|><|video_pad|><|vision_end|>";
                } else if (pt == "audio" || pt == "audio_url") {
                    dst += "<|audio_start|><|audio_pad|><|audio_end|>";
                } else {
                    demand(false, "Unexpected content part type. Supported types are text, image, image_url, "
                                  "video, video_url, audio and audio_url.");
                }
            }
        } else {
            template_json(j, c, dst);
        }
    };

    auto render_reasoning = [&](int r, std::string &dst) {
        if (r < 0 || j[r].type == 'n')
            return;
        if (j[r].type == '"') {
            dst += j[r].text;
        } else if (j[r].type == '[') {
            for (int a = r + 1; a < j[r].end; a = j[a].end) {
                if (j[a].type == '"') {
                    dst += j[a].text;
                    continue;
                }
                if (j[a].type == '{') {
                    int tp = j.field(a, "type");
                    if (tp < 0 || j[tp].type == 'n' || (j[tp].type == '"' && j[tp].text == "text")) {
                        append_text_default(j.field(a, "text"), dst);
                        continue;
                    }
                }
                template_json(j, a, dst);
            }
        } else {
            template_json(j, r, dst);
        }
    };

    struct PendingTool {
        int pos = 0;
        int msg = 0;
    };
    std::vector<int> ordered;
    std::vector<std::string> call_ids;
    std::vector<PendingTool> pending;
    bool unresolved = false;

    auto flush_tools = [&]() {
        if (!unresolved) {
            std::stable_sort(pending.begin(), pending.end(),
                             [](const PendingTool &a, const PendingTool &b) { return a.pos < b.pos; });
        }
        for (const auto &pt : pending)
            ordered.push_back(pt.msg);
        pending.clear();
        unresolved = false;
    };

    for (int i = messages + 1; i < j[messages].end; i = j[i].end) {
        demand(j[i].type == '{', "message must be an object");
        int rf = j.field(i, "role");
        View r = (rf >= 0 && j[rf].type == '"') ? j[rf].text : View{};
        if (r != "tool") {
            flush_tools();
            if (r == "assistant") {
                call_ids.clear();
                int tc = j.field(i, "tool_calls");
                if (tc >= 0 && j[tc].type != 'n') {
                    demand(j[tc].type == '[', "tool_calls must be an array");
                    for (int a = tc + 1; a < j[tc].end; a = j[a].end) {
                        if (j[a].type == '{') {
                            int idf = j.field(a, "id");
                            if (idf >= 0 && j[idf].type != 'n') {
                                if (j[idf].type == '"') {
                                    call_ids.emplace_back(j[idf].text);
                                } else {
                                    std::string s;
                                    template_json(j, idf, s);
                                    call_ids.push_back(std::move(s));
                                }
                            }
                        }
                    }
                }
            }
            ordered.push_back(i);
        } else {
            int cf = j.field(i, "content");
            if (cf >= 0 && j[cf].type == '[') {
                for (int a = cf + 1; a < j[cf].end; a = j[a].end) {
                    if (j[a].type == '"')
                        continue;
                    if (j[a].type != '{') {
                        unresolved = true;
                        continue;
                    }
                    int tp = j.field(a, "type");
                    if (tp < 0 || j[tp].type != '"' || j[tp].text != "text")
                        unresolved = true;
                }
            } else if (cf >= 0 && j[cf].type != 'n' && j[cf].type != '"') {
                unresolved = true;
            }
            int cid_pos = -1;
            int cidf = j.field(i, "tool_call_id");
            if (cidf >= 0 && j[cidf].type != 'n') {
                std::string cid_str;
                View cid_view;
                if (j[cidf].type == '"') {
                    cid_view = j[cidf].text;
                } else {
                    template_json(j, cidf, cid_str);
                    cid_view = cid_str;
                }
                for (size_t idx = 0; idx < call_ids.size(); ++idx) {
                    if (call_ids[idx] == cid_view) {
                        cid_pos = int(idx);
                        break;
                    }
                }
            }
            if (cid_pos < 0)
                unresolved = true;
            pending.push_back({cid_pos, i});
        }
    }
    flush_tools();

    int last_user = -1;
    if (!preserve) {
        for (int idx = 0; idx < int(ordered.size()); ++idx) {
            int rf = j.field(ordered[idx], "role");
            if (rf >= 0 && j[rf].type == '"' && j[rf].text == "user")
                last_user = idx;
        }
    }

    for (int idx = 0; idx < int(ordered.size()); ++idx) {
        int m = ordered[idx];
        View raw_role = j.str(j.field(m, "role"));
        View role = (raw_role == "developer") ? View("system") : raw_role;
        int cf = j.field(m, "content");
        if (role == "system" || role == "user") {
            prompt += "<|im_start|>";
            prompt += role;
            prompt += '\n';
            render_content(cf, prompt);
            prompt += "<|im_end|>\n";
        } else if (role == "assistant") {
            buffer.clear();
            if (preserve || idx >= last_user) {
                int rcf = j.field(m, "reasoning_content");
                int rf = j.field(m, "reasoning");
                if (rcf >= 0)
                    render_reasoning(rcf, buffer);
                else if (rf >= 0)
                    render_reasoning(rf, buffer);
            }
            View reason = trim(buffer);
            std::string content_buf;
            render_content(cf, content_buf);
            View content = trim(content_buf);

            prompt += "<|im_start|>assistant\n<think>";
            if (!(effort == "off" && reason.empty()))
                prompt += reason;
            prompt += "</think>";
            prompt += content;

            int calls = j.field(m, "tool_calls");
            if (calls >= 0 && j[calls].type != 'n') {
                demand(j[calls].type == '[', "tool_calls must be an array");
                for (int a = calls + 1; a < j[calls].end; a = j[a].end) {
                    demand(j[a].type == '{', "tool_call must be an object");
                    int f = j.field(a, "function");
                    int src = (f >= 0 && j[f].type == '{') ? f : a;
                    int nm = j.field(src, "name");
                    View fname = (nm >= 0 && j[nm].type == '"') ? j[nm].text : View{};
                    prompt += "<tool_call>\n<function=";
                    prompt += fname;
                    prompt += ">\n";
                    int args = j.field(src, "arguments");
                    auto emit_q4_args = [&](const Json &aj, int obj) {
                        for (int k = obj + 1; k < aj[obj].end; k = aj[k].end) {
                            prompt += "<parameter=";
                            prompt += aj[k].key;
                            prompt += ">\n";
                            if (aj[k].type == '"')
                                prompt += aj[k].text;
                            else
                                template_json(aj, k, prompt);
                            prompt += "\n</parameter>\n";
                        }
                    };
                    if (args >= 0 && j[args].type != 'n') {
                        if (j[args].type == '{') {
                            emit_q4_args(j, args);
                        } else if (openai_wire && j[args].type == '"') {
                            View raw = trim(j[args].text);
                            if (!raw.empty()) {
                                std::string copy(raw);
                                Json sub(4096);
                                sub.parse(copy.data(), copy.size());
                                demand(sub[0].type == '{', "Unexpected argument types. Expected dict.");
                                emit_q4_args(sub, 0);
                            }
                        } else {
                            demand(j[args].type == '"' && trim(j[args].text).empty(),
                                   "Unexpected argument types. Expected dict.");
                        }
                    }
                    prompt += "</function>\n</tool_call>";
                }
            }
            prompt += "<|im_end|>\n";
        } else if (role == "tool") {
            prompt += "<|im_start|>tool\n";
            render_content(cf, prompt);
            prompt += "\n<|im_end|>\n";
        } else {
            demand(false, "Unexpected message role. Supported roles are system, developer, user, assistant and tool.");
        }
        demand(prompt.size() < max_input_bytes, "prompt byte limit");
    }

    prompt += "<|im_start|>assistant\n<think>";
    if (effort == "off")
        prompt += "</think>";
}
} // namespace pdx::server
