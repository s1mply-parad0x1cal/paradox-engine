#pragma once
#include <csignal>
#include <span>
#include <string_view>
#include <cstdint>
#include "sampling.h"
namespace pdx::server {
extern volatile sig_atomic_t quitting;
bool interrupted();
struct Engine {
    virtual int begin(std::span<const int> prompt, int checkpoint, sampling::Params config, int k) = 0;
    virtual int next(int *ids) = 0;
    virtual std::string_view model_id() const = 0;
    virtual int max_context() const = 0;
    virtual std::string_view chat_template_family() const { return "qwen35"; }
    virtual int default_speculative_k() const { return 6; }
    virtual ~Engine() = default;
};
struct Options {
    const char *image = nullptr, *tokenizer = nullptr, *profile = nullptr, *pdxe = nullptr;
    const char *pdxe_mode = "host";
    const char *render_chat_override = nullptr;
    int port = 0, context = 32768, device = -1;
    int default_spec_k = -1;
    size_t vram_reserve_mib = 0;
    bool coexist = false;
    int prefill_chunk = 0;
    int yield_budget_ms = 0;
    int coexist_yield_us = 0;
};
Options options(int argc, char **argv);
int listen_local(int port);
void serve(int fd, const Options &opts, Engine *(*load)(const Options &));
int render_chat_cli(const char *mode, const char *tokenizer_path, const char *image_path = nullptr);
} // namespace pdx::server
