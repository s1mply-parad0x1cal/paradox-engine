#pragma once
#include <hip/hip_runtime.h>
#include <openssl/sha.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>

namespace pdx::host {
inline void hip_check(hipError_t status, const char *operation) {
    if (status != hipSuccess)
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
}

__global__ void initialize_dispatch_queue() {}

struct DiskHeader {
    char magic[8];
    uint32_t version, directory_bytes;
    uint64_t file_bytes, arena_bytes;
    std::array<uint8_t, SHA256_DIGEST_LENGTH> directory_sha;
};
static_assert(sizeof(DiskHeader) == 64);

struct MappedImage {
    const uint8_t *data = nullptr;
    size_t size = 0;
    DiskHeader header{};

    MappedImage(const MappedImage &) = delete;
    MappedImage(const char *path, std::string_view pinned_sha, size_t arena_ceiling) {
        int fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("open PDX image");
        struct stat st{};
        bool valid = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) &&
                     st.st_size >= 4096 && uint64_t(st.st_size) <= arena_ceiling;
        void *mapping = valid ? mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
        close(fd);
        if (mapping == MAP_FAILED) throw std::runtime_error("invalid or unmappable PDX image");
        size = st.st_size;
        data = static_cast<const uint8_t *>(mapping);
        std::memcpy(&header, data, sizeof(header));
        uint8_t digest[SHA256_DIGEST_LENGTH];
        if (std::memcmp(header.magic, "PDXIDP1\0", 8) || header.version != 1 ||
            header.file_bytes != size || header.arena_bytes < size || header.arena_bytes > arena_ceiling ||
            !header.directory_bytes || header.directory_bytes > size - 4096 ||
            std::memcmp(SHA256(data + 4096, header.directory_bytes, digest),
                        header.directory_sha.data(), sizeof(digest))) {
            munmap(mapping, size);
            throw std::runtime_error("PDX header or directory digest mismatch");
        }
        SHA256(data, size, digest);
        constexpr char digits[] = "0123456789abcdef";
        std::array<char, 64> hex;
        for (size_t i = 0; i < sizeof(digest); ++i) {
            hex[2*i] = digits[digest[i] >> 4];
            hex[2*i+1] = digits[digest[i] & 15];
        }
        if (std::string_view(hex.data(), hex.size()) != pinned_sha) {
            munmap(mapping, size);
            throw std::runtime_error("PDX image SHA-256 mismatch");
        }
    }
    ~MappedImage() { munmap(const_cast<uint8_t *>(data), size); }
};

class StaticArena {
public:
    uint8_t *base = nullptr;
    const size_t size;
    StaticArena(const StaticArena &) = delete;
    explicit StaticArena(size_t bytes) : size(bytes) {
        hip_check(hipMalloc(&base, size), "static hipMalloc");
    }
    void load(const MappedImage &image) {
        if (image.header.arena_bytes != size) throw std::runtime_error("PDX arena size mismatch");
        // Bound the driver's pageable upload staging while preserving every physical image offset.
        constexpr size_t chunk = 4 * 1024 * 1024;
        for (size_t offset = 0; offset < image.size; offset += chunk)
            hip_check(hipMemcpy(base + offset, image.data + offset, std::min(chunk, image.size - offset),
                                hipMemcpyHostToDevice), "upload PDX");
        hip_check(hipMemset(base + image.size, 0, size - image.size), "initialize state and scratch");
        hip_check(hipDeviceSynchronize(), "complete cold load");
    }
    ~StaticArena() { if (base) (void)hipFree(base); }
};
}  // namespace pdx::host
