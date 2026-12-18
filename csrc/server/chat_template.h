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
        for (int a = c + 1; a < j[c].end; a = j[a].end) {
            if (j[a].type == '"') {
                buffer += j[a].text;
                continue;
            }
            demand(j[a].type == '{', "unsupported content part");
            int tp = j.field(a, "type");
            View pt = (tp >= 0 && j[tp].type == '"') ? j[tp].text : View{};
            if (pt == "text") {
                int tf = j.field(a, "text");
                if (tf >= 0 && j[tf].type == '"')
                    buffer += j[tf].text;
            } else if (pt == "image" || pt == "image_url") {
                buffer += "<|vision_start|><|image_pad|><|vision_end|>";
            } else if (!openai_wire && (pt == "video" || pt == "video_url")) {
                buffer += "<|vision_start|><|video_pad|><|vision_end|>";
            } else if (!openai_wire && (pt == "audio" || pt == "audio_url")) {
                buffer += "<|audio_start|><|audio_pad|><|audio_end|>";
            } else {
                demand(false, "unsupported content part type");
            }
        }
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
                } else if (!openai_wire && (pt == "video" || pt == "video_url")) {
                    dst += "<|vision_start|><|video_pad|><|vision_end|>";
                } else if (!openai_wire && (pt == "audio" || pt == "audio_url")) {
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

inline void render_chat_muse_atem(const Json &j, int messages, std::string &prompt, std::string &buffer,
                                  bool openai_wire = false) {
    demand(messages >= 0 && j[messages].type == '[' && j[messages].end > messages + 1,
           "messages must be a nonempty array");

    int kwargs = j.field(0, "chat_template_kwargs");
    auto kwarg = [&](View name) {
        int idx = j.field(0, name);
        if (idx < 0 && kwargs >= 0 && j[kwargs].type == '{')
            idx = j.field(kwargs, name);
        return idx;
    };

    std::string reasoning_strength = "high";
    int rs_idx = kwarg("reasoning_strength");
    int re_idx = kwarg("reasoning_effort");
    int et_idx = kwarg("enable_thinking");
    if (rs_idx >= 0 && j[rs_idx].type == '"' && !j[rs_idx].text.empty()) {
        reasoning_strength.assign(j[rs_idx].text);
    } else if (re_idx >= 0 && j[re_idx].type == '"' && !j[re_idx].text.empty()) {
        View re = j[re_idx].text;
        if (re == "max")
            re = "xhigh";
        else if (openai_wire && (re == "off" || re == "none" || re == "minimal"))
            re = "low";
        reasoning_strength.assign(re);
    } else if (et_idx >= 0 && j[et_idx].type == 'f') {
        reasoning_strength = "low";
    }
    demand(reasoning_strength == "low" || reasoning_strength == "medium" ||
               reasoning_strength == "high" || reasoning_strength == "xhigh",
           "Unexpected reasoning_strength. Expected low, medium, high or xhigh.");

    std::string knowledge_cutoff = "2026-01-04";
    if (int kc = kwarg("knowledge_cutoff"); kc >= 0 && j[kc].type == '"' && !j[kc].text.empty())
        knowledge_cutoff.assign(j[kc].text);
    std::string current_date;
    if (int cd = kwarg("current_date"); cd >= 0 && j[cd].type == '"' && !j[cd].text.empty())
        current_date.assign(j[cd].text);

    auto append_render_content = [&](int c, std::string &dst) {
        if (c < 0 || j[c].type == 'n')
            return;
        if (j[c].type == '"') {
            dst += j[c].text;
            return;
        }
        demand(j[c].type == '[', "unsupported message content");
        for (int a = c + 1; a < j[c].end; a = j[a].end) {
            if (j[a].type == '"') {
                dst += j[a].text;
                continue;
            }
            demand(j[a].type == '{', "unsupported content part");
            View pt = j.str(j.field(a, "type"));
            if (pt == "text") {
                int tf = j.field(a, "text");
                if (tf >= 0 && j[tf].type == '"')
                    dst += j[tf].text;
            } else if (pt == "image" || pt == "image_url") {
                dst += "<|image_start|><|patch|><|image_end|>";
            } else if (!openai_wire && (pt == "video" || pt == "video_url")) {
                dst += "<|video|>";
            } else {
                demand(false, "unsupported ATEM content part type");
            }
        }
    };

    int tools = j.field(0, "tools");
    const bool has_tools = (tools >= 0 && j[tools].type == '[' && j[tools].end > tools + 1);
    std::vector<std::string> tool_namespaces;
    if (has_tools) {
        for (int t = tools + 1; t < j[tools].end; t = j[t].end) {
            int f = j.field(t, "function");
            int src = (f >= 0 && j[f].type == '{') ? f : t;
            View nm = j.str(j.field(src, "name"));
            auto dot = nm.find('.');
            View ns = (dot == View::npos) ? nm : nm.substr(0, dot);
            if (std::find(tool_namespaces.begin(), tool_namespaces.end(), ns) == tool_namespaces.end())
                tool_namespaces.emplace_back(ns);
        }
    }

    auto append_response_format = [&](std::string &dst) {
        int rf = j.field(0, "response_format");
        if (rf < 0 || j[rf].type != '{')
            return;
        int tp = j.field(rf, "type");
        if (tp >= 0 && j[tp].type == '"' && j[tp].text == "json_schema") {
            int js = j.field(rf, "json_schema");
            int sc = (js >= 0 && j[js].type == '{') ? j.field(js, "schema") : -1;
            if (sc >= 0) {
                dst += "\n\nIn your final response to the user's latest message the output must adhere to the following json schema: ";
                template_json(j, sc, dst);
            }
        }
    };

    auto append_tool_defs = [&](std::string &dst) {
        if (!has_tools)
            return;
        dst += "\n\nIn this environment you have access to a set of tools you can use to answer the user's question.\n\n"
               "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
               "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
               "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n"
               "</atem:invoke>\n</atem:function_calls>\n\n"
               "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
               "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
               "Here are the functions available in JSONSchema format:\n// Tool metadata\n";
        int nd = kwarg("tool_namespace_descriptions");
        for (const auto &tns : tool_namespaces) {
            dst += "{\"name\": ";
            quote(dst, tns);
            dst += ", \"description\": ";
            std::string desc_str;
            if (nd >= 0 && j[nd].type == '{') {
                int f = j.field(nd, tns);
                if (f >= 0 && j[f].type == '"')
                    desc_str.assign(j[f].text);
            }
            quote(dst, desc_str);
            dst += "}\n";
        }
        dst += "// Function schemas";
        for (int t = tools + 1; t < j[tools].end; t = j[t].end) {
            int f = j.field(t, "function");
            int src = (f >= 0 && j[f].type == '{') ? f : t;
            View nm = j.str(j.field(src, "name"));
            int df = j.field(src, "description");
            View desc = (df >= 0 && j[df].type == '"') ? j[df].text : View{};
            int pf = j.field(src, "parameters");
            dst += "\n{\"name\": ";
            quote(dst, nm);
            dst += ", \"description\": ";
            quote(dst, desc);
            dst += ", \"parameters\": ";
            if (pf >= 0)
                template_json(j, pf, dst);
            else
                dst += "{}";
            dst += "}";
        }
        dst += "\n\nHere's an example of how to call a function in the tool set:\n"
               "(If the tool namespace is not specified, invoke the function directly as `example_function_name` rather than `example_tool_name.example_function_name`)\n\n"
               "to=example_tool_name.example_function_name\n\n"
               "<atem:function_calls>\n<atem:invoke name=\"example_tool_name.example_function_name\">\n"
               "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
               "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n"
               "that can span\n\"multiple\" lines\n</atem:parameter>\n"
               "</atem:invoke>\n</atem:function_calls>";
    };

    auto append_valid_recipients = [&](std::string &dst) {
        dst += "\n\n# Valid recipients: \"self\"";
        for (const auto &tns : tool_namespaces) {
            dst += ", \"";
            dst += tns;
            dst += ".*\"";
        }
        dst += ", \"user\".";
    };

    auto role_of = [&](int idx) -> View {
        View r = j.str(j.field(idx, "role"));
        return (openai_wire && r == "developer") ? View("system") : r;
    };

    bool has_system = false;
    for (int i = messages + 1; i < j[messages].end; i = j[i].end) {
        if (role_of(i) == "system") {
            has_system = true;
            break;
        }
    }

    prompt = "<|begin_of_text|>";
    if (!has_system) {
        prompt += "<|start|>system<|message|>You are a helpful AI assistant.\nKnowledge cutoff: ";
        prompt += knowledge_cutoff;
        prompt += ".";
        if (!current_date.empty()) {
            prompt += "\nCurrent date: ";
            prompt += current_date;
            prompt += ".";
        }
        prompt += "\n\nReasoning strength: ";
        prompt += reasoning_strength;
        prompt += ".";
        append_response_format(prompt);
        append_tool_defs(prompt);
        append_valid_recipients(prompt);
        prompt += "<|eot|>";
    }

    for (int i = messages + 1; i < j[messages].end; i = j[i].end) {
        View role = role_of(i);
        const int next_i = j[i].end;
        const bool is_last = (next_i >= j[messages].end);
        const char *end_tok = (!is_last && role_of(next_i) == role) ? "<|eom|>" : "<|eot|>";
        if (role == "system") {
            buffer.clear();
            append_render_content(j.field(i, "content"), buffer);
            auto replace_all = [&](std::string &s, std::string_view from, std::string_view to) {
                size_t p = 0;
                while ((p = s.find(from, p)) != std::string::npos) {
                    s.replace(p, from.size(), to);
                    p += to.size();
                }
            };
            replace_all(buffer, "Reasoning effort", "Reasoning strength");
            replace_all(buffer, "Reasoning Effort", "Reasoning Strength");
            replace_all(buffer, "reasoning effort", "reasoning strength");
            replace_all(buffer, "REASONING EFFORT", "REASONING STRENGTH");
            std::string low = buffer;
            for (char &ch : low)
                if (ch >= 'A' && ch <= 'Z')
                    ch = char(ch - 'A' + 'a');
            prompt += "<|start|>system<|message|>";
            prompt += buffer;
            if (low.find("reasoning strength") == std::string::npos) {
                prompt += "\n\nReasoning strength: ";
                prompt += reasoning_strength;
                prompt += ".";
            }
            append_response_format(prompt);
            append_tool_defs(prompt);
            append_valid_recipients(prompt);
            prompt += "<|eot|>";
        } else if (role == "user") {
            prompt += "<|start|>user<|message|>";
            append_render_content(j.field(i, "content"), prompt);
            prompt += "<|eot|>";
        } else if (role == "tool") {
            std::string tname;
            int nf = j.field(i, "name");
            if (nf >= 0 && j[nf].type == '"') {
                tname.assign(j[nf].text);
            } else {
                int cid_f = j.field(i, "tool_call_id");
                if (cid_f >= 0 && j[cid_f].type == '"') {
                    View tcid = j[cid_f].text;
                    tname.assign(tcid);
                    for (int m = messages + 1; m < j[messages].end; m = j[m].end) {
                        int tcs = j.field(m, "tool_calls");
                        if (tcs >= 0 && j[tcs].type == '[') {
                            for (int a = tcs + 1; a < j[tcs].end; a = j[a].end) {
                                int idf = j.field(a, "id");
                                if (idf >= 0 && j[idf].type == '"' && j[idf].text == tcid) {
                                    int ff = j.field(a, "function");
                                    int src = (ff >= 0 && j[ff].type == '{') ? ff : a;
                                    int fn = j.field(src, "name");
                                    if (fn >= 0 && j[fn].type == '"')
                                        tname.assign(j[fn].text);
                                }
                            }
                        }
                    }
                }
            }
            prompt += "<|start|>tool ";
            prompt += tname;
            prompt += "<|message|><tool_output name=\"";
            prompt += tname;
            prompt += "\">\n";
            append_render_content(j.field(i, "content"), prompt);
            prompt += "\n</tool_output><|eot|>";
        } else if (role == "assistant") {
            int rcf = j.field(i, "reasoning_content");
            if (rcf >= 0 && j[rcf].type == '"' && !j[rcf].text.empty()) {
                prompt += "<|start|>assistant to=self<|message|>";
                prompt += j[rcf].text;
                prompt += "<|eom|>";
            }
            int calls = j.field(i, "tool_calls");
            if (calls >= 0 && j[calls].type == '[' && j[calls].end > calls + 1) {
                for (int a = calls + 1; a < j[calls].end; a = j[a].end) {
                    int f = j.field(a, "function");
                    int src = (f >= 0 && j[f].type == '{') ? f : a;
                    View fname = j.str(j.field(src, "name"));
                    prompt += "<|start|>assistant to=";
                    prompt += fname;
                    prompt += "<|message|><atem:function_calls>\n<atem:invoke name=\"";
                    prompt += fname;
                    prompt += "\">\n";
                    int args = j.field(src, "arguments");
                    auto emit_atem_args = [&](const Json &aj, int obj) {
                        for (int k = obj + 1; k < aj[obj].end; k = aj[k].end) {
                            prompt += "<atem:parameter name=\"";
                            prompt += aj[k].key;
                            prompt += "\">";
                            if (aj[k].type == '"')
                                prompt += aj[k].text;
                            else
                                template_json(aj, k, prompt);
                            prompt += "</atem:parameter>\n";
                        }
                    };
                    if (args >= 0 && j[args].type == '{') {
                        emit_atem_args(j, args);
                    } else if (openai_wire && args >= 0 && j[args].type == '"') {
                        View raw = trim(j[args].text);
                        if (!raw.empty()) {
                            std::string copy(raw);
                            Json sub(4096);
                            sub.parse(copy.data(), copy.size());
                            demand(sub[0].type == '{', "ATEM arguments must be object");
                            emit_atem_args(sub, 0);
                        }
                    } else if (args >= 0 && j[args].type != 'n') {
                        demand(false, "ATEM tool_call arguments must be object");
                    }
                    prompt += "</atem:invoke>\n</atem:function_calls>";
                    prompt += (j[a].end >= j[calls].end) ? end_tok : "<|eom|>";
                }
            } else {
                View recipient = "user";
                int rec_f = j.field(i, "recipient");
                if (rec_f >= 0 && j[rec_f].type == '"' && !j[rec_f].text.empty())
                    recipient = j[rec_f].text;
                bool end_turn = (recipient == "user");
                if (int etf = j.field(i, "end_turn"); etf >= 0 && (j[etf].type == 't' || j[etf].type == 'f'))
                    end_turn = (j[etf].type == 't');
                prompt += "<|start|>assistant";
                if (!recipient.empty()) {
                    prompt += " to=";
                    prompt += recipient;
                }
                prompt += "<|message|>";
                append_render_content(j.field(i, "content"), prompt);
                prompt += (end_turn ? "<|eot|>" : "<|eom|>");
            }
        } else {
            demand(false, "unsupported message role for ATEM");
        }
        demand(prompt.size() < max_input_bytes, "prompt byte limit");
    }
    prompt += "<|start|>assistant";
}
} // namespace pdx::server
