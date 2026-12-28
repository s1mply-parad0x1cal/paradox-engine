#pragma once
#include "../backends/backend.h"
#include "../common/image_io.h"
#include "../common/profile.h"
#include <chrono>
#include <csignal>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef PDX_SERVER
#include "../server/server.h"
#endif

namespace pdx::runtime {

using std::string;
using Clock = std::chrono::steady_clock;

#define CU(expr) PDX_CHECK(expr)

inline void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

#ifdef PDX_SERVER
using pdx::server::quitting;
#else
inline volatile sig_atomic_t quitting = 0;
#endif

inline void check_stop() {
    if (quitting)
        throw std::runtime_error("request interrupted");
}

// Opt-in for correctness replays only. Never pace timed queries here.
inline void panel_cooldown(const char *sensor) {
    if (!sensor)
        return;
    auto deadline = Clock::now() + std::chrono::seconds(60);
    for (int threshold = 88000;; threshold = 70000) {
        check_stop();
        int junction = 0;
        require(bool(std::ifstream(sensor) >> junction) && junction > 0, "missing panel junction sensor");
        require(junction < 100000 && Clock::now() < deadline, "panel junction stop");
        if (junction <= threshold)
            return;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

inline void write_inventory_receipt(const string &json, const char *out_path) {
    std::cerr << json << "\n" << std::flush;
    if (out_path != nullptr && out_path[0] != '\0') {
        std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
        if (out)
            out << json << "\n";
    }
}

struct PreflightFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline ArchProfile validate_preflight(const char *profile_path, const char *inventory_out,
                                      DeviceInventory &out_inv, bool emit_on_ok,
                                      int requested_device = -1, size_t min_host_ram_bytes = 0,
                                      long long simulate_avail_mib = -1) {
    out_inv = pdx::backend::query_device_inventory(requested_device);
    out_inv.host_mem_available_bytes = pdx::query_host_mem_available_bytes(simulate_avail_mib);
    out_inv.host_mem_required_bytes = min_host_ram_bytes;
    ArchProfile profile;
    try {
        profile = profile_path ? load_and_validate_profile(profile_path) : default_compiled_profile();
    } catch (const std::exception &e) {
        string receipt = format_l0_inventory_json(out_inv, nullptr, "invalid_profile", e.what());
        write_inventory_receipt(receipt, inventory_out);
        throw PreflightFailure(e.what());
    }
    string status, reason;
    validate_profile_and_device(profile, out_inv, status, reason);
    if (status == "ok" && min_host_ram_bytes > 0 && out_inv.host_mem_available_bytes < min_host_ram_bytes) {
        status = "unsupported_host_ram";
        const double avail_gib = double(out_inv.host_mem_available_bytes) / double(1ull << 30);
        const double req_gib = double(min_host_ram_bytes) / double(1ull << 30);
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "insufficient host MemAvailable for .pdxe sidecar: available=%.2f GiB, required=%.2f GiB",
                 avail_gib, req_gib);
        reason = msg;
    }
    if (status != "ok") {
        string receipt = format_l0_inventory_json(out_inv, &profile, status, reason);
        write_inventory_receipt(receipt, inventory_out);
        throw PreflightFailure(reason);
    }
    if (emit_on_ok) {
        string receipt = format_l0_inventory_json(out_inv, &profile, "ok", "");
        if (inventory_out != nullptr && inventory_out[0] != '\0') {
            std::ofstream out(inventory_out, std::ios::binary | std::ios::trunc);
            if (out)
                out << receipt << "\n";
        }
        std::cout << receipt << "\n" << std::flush;
    }
    return profile;
}

inline pdx::image::RgbImage load_image_or_raw(const string &spec) {
    if (spec.rfind("raw:", 0) == 0) {
        size_t p1 = spec.find(':', 4);
        size_t p2 = (p1 != string::npos) ? spec.find(':', p1 + 1) : string::npos;
        require(p1 != string::npos && p2 != string::npos, "invalid raw:W:H:PATH image spec");
        int w = std::stoi(spec.substr(4, p1 - 4));
        int h = std::stoi(spec.substr(p1 + 1, p2 - p1 - 1));
        string path = spec.substr(p2 + 1);
        std::ifstream in(path, std::ios::binary);
        require(bool(in), "cannot open raw RGB image");
        pdx::image::RgbImage img{w, h, std::vector<uint8_t>(size_t(w) * size_t(h) * 3)};
        require(bool(in.read(reinterpret_cast<char *>(img.rgb.data()), img.rgb.size())), "truncated raw RGB image");
        return img;
    }
    if (spec.rfind("data:image/", 0) == 0) {
        auto bytes = pdx::image::decode_data_image_uri(spec);
        return pdx::image::decode_image_rgb(bytes.data(), bytes.size());
    }
    std::ifstream in(spec, std::ios::binary | std::ios::ate);
    require(bool(in), "cannot open image file");
    size_t sz = size_t(in.tellg());
    in.seekg(0);
    std::vector<uint8_t> raw(sz);
    require(bool(in.read(reinterpret_cast<char *>(raw.data()), sz)), "cannot read image file");
    return pdx::image::decode_image_rgb(raw.data(), raw.size());
}

} // namespace pdx::runtime
