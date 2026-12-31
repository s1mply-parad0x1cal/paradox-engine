#pragma once
#include "transport.h"
#include "image_io.h"
#include "paradox_tap.h"
#include "response_events.h"
#include "retrieval.h"
#include "tokenizer.h"
#include <chrono>

namespace pdx::server {

// Owned exclusively by the inference worker. Request views borrow the active
// queue slot or wire buffer until execute_turn returns. Scratch and history
// stay on this worker across turns, including retrieval and Responses requests.
class Handler {
  public:
    Handler(Engine &e, const Options &o, ParadoxEventRing &r, GpuPowerReader &pw,
            GpuPowerReader &vpw, bool vis_offload);
    void execute_turn(int fd, char *body, size_t bytes, bool detached, uint64_t assigned_turn_id,
                      uint64_t pre_start_seq, bool &started, ClientTag client, WireSurface surface);
    void delete_response(int fd, View id);
    void turn_error(int fd, bool started, View message);

  private:
    using Time = std::chrono::steady_clock;
    Engine &engine;
    Tokenizer tokenizer;
    int context;
    Json json{131072};
    std::string wire;
    std::string prompt, content, reasoning, pending, packet, response, tap_buf, step_text, draft_text, tool_capture,
        preview_tmp;
    std::vector<int> tokens, raw_tokens;
    std::vector<uint8_t> encoded_img_buf;
    std::vector<pdx::image::RgbImage> decoded_images;
    size_t decoded_images_used = 0;
    std::array<std::vector<uint8_t>, 16> decoded_wav;
    std::vector<MultimodalImageInput> req_images;
    std::array<View, 32> stops{};
    std::array<int, 32> stop_ids{};
    int ns = 0, ni = 0;
    int default_spec_k = 6;
    bool auto_depth = false;
    std::string chat_family;
    bool is_dflash_model = false;
    ResponseStore store;
    ResponseEvents events{send_all};
    retrieval::Plan lookup;
    std::string retrieval_metadata;
    std::string history;
    int reasoning_tokens = 0;
    ParadoxEventRing &ring;
    GpuPowerReader &power;
    GpuPowerReader &vision_power;
    bool vision_offload = false;
    ParadoxEventRing::TurnReceipt tr{};
    uint64_t turn = 0;

    struct PrefillTapCtx {
        Handler *self;
        uint64_t turn_id;
        Time::time_point last_tp;
        double *joules_acc;
    };

    struct ChatRequest {
        sampling::Params cfg;
        int k, maximum, boundary;
        bool adaptive, stream, include_usage, has_tools, thinking;
        std::vector<ToolParamRule> tool_rules;
        double image_decode_ms;
    };

    void read_stops();
    ChatRequest prepare_chat(bool detached);
    void decode(int fd, bool detached, bool &started, const ChatRequest &request, Time::time_point request_start,
                const MultimodalBeginStats &mm, TurnObserverGuard &observer_guard, double &total_joules);
    void envelope(std::string &s, bool stream);
    bool event(int fd, View key, View value, const char *finish = nullptr, View metadata = {});
    bool tool_call_event(int fd, int idx, const ParsedToolCall &tc);
    bool usage_event(int fd, size_t prompt_toks, int generated, int cached);
    bool finish_chat(int fd, const ChatRequest &request, const char *finish, int generated, int cached,
                     const std::vector<ParsedToolCall> &calls);

    void prepare_response(int fd);
    void persist(View answer, View thought, const std::vector<ParsedToolCall> &calls);
    bool finish_response(int fd, bool stream, bool aborted, bool stopped, const std::vector<ParsedToolCall> &calls);

    View retrieval_source() const;
    void copy_suffix(View id);
    void run_copies(int maximum, int shared, PrefillTapCtx &ctx, TurnObserverGuard &observer);
    void execute_retrieval(int fd, int index, uint64_t assigned, bool &started, ClientTag client, WireSurface surface);

    static void copy_preview(char *dst, size_t cap, std::string_view src);
    static void on_prefill_chunk(void *vctx, int pos, int chunk_len, int total);
    void extract_last_user_preview(char *dst, size_t cap);

    static constexpr View stream_header =
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
};

} // namespace pdx::server
