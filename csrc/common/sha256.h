#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace pdx {

// SHA-256 as specified in FIPS 180-4, for byte-aligned messages.
class Sha256 {
public:
    using Digest = std::array<std::uint8_t, 32>;

    void update(const void *data, std::size_t len) {
        constexpr auto max_bytes = std::numeric_limits<std::uint64_t>::max() / 8;
        if (len > max_bytes - total_bytes)
            throw std::length_error("SHA-256 message exceeds the 64-bit bit length");
        if (len == 0)
            return;

        auto *input = static_cast<const std::uint8_t *>(data);
        std::size_t used = total_bytes % block_bytes;
        total_bytes += len;
        if (used != 0) {
            const std::size_t room = block_bytes - used;
            if (len < room) {
                std::memcpy(block.data() + used, input, len);
                return;
            }
            std::memcpy(block.data() + used, input, room);
            compress(block.data());
            input += room;
            len -= room;
        }
        while (len >= block_bytes) {
            compress(input);
            input += block_bytes;
            len -= block_bytes;
        }
        if (len != 0)
            std::memcpy(block.data(), input, len);
    }

    [[nodiscard]] Digest finalize() const noexcept {
        Sha256 padded = *this;
        std::size_t used = total_bytes % block_bytes;
        padded.block[used++] = 0x80;
        if (used > length_offset) {
            std::memset(padded.block.data() + used, 0, block_bytes - used);
            padded.compress(padded.block.data());
            used = 0;
        }
        std::memset(padded.block.data() + used, 0, length_offset - used);
        const std::uint64_t bit_count = total_bytes << 3;
        for (std::size_t i = 0; i < 8; ++i)
            padded.block[length_offset + i] = static_cast<std::uint8_t>(bit_count >> (56 - 8 * i));
        padded.compress(padded.block.data());

        Digest digest{};
        for (std::size_t i = 0; i < padded.state.size(); ++i)
            for (std::size_t j = 0; j < 4; ++j)
                digest[4 * i + j] = static_cast<std::uint8_t>(padded.state[i] >> (24 - 8 * j));
        return digest;
    }

    [[nodiscard]] static Digest hash(const void *data, std::size_t len) {
        Sha256 sha;
        sha.update(data, len);
        return sha.finalize();
    }

    [[nodiscard]] static std::array<char, 64> hex(const Digest &digest) noexcept {
        constexpr char digits[] = "0123456789abcdef";
        std::array<char, 64> result{};
        for (std::size_t i = 0; i < digest.size(); ++i) {
            result[2 * i] = digits[digest[i] >> 4];
            result[2 * i + 1] = digits[digest[i] & 15];
        }
        return result;
    }

private:
    static constexpr std::size_t block_bytes = 64;
    static constexpr std::size_t length_offset = block_bytes - 8;
    static constexpr std::array<std::uint32_t, 64> constants{
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    };

    std::array<std::uint32_t, 8> state{
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    };
    std::array<std::uint8_t, block_bytes> block{};
    std::uint64_t total_bytes = 0;

    void compress(const std::uint8_t *input) noexcept {
        std::array<std::uint32_t, 64> words;
        for (std::size_t i = 0; i < 16; ++i) {
            const auto *bytes = input + 4 * i;
            words[i] = (std::uint32_t(bytes[0]) << 24) | (std::uint32_t(bytes[1]) << 16)
                     | (std::uint32_t(bytes[2]) << 8) | bytes[3];
        }
        for (std::size_t i = 16; i < words.size(); ++i) {
            const auto x = words[i - 15], y = words[i - 2];
            const auto sigma0 = std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3);
            const auto sigma1 = std::rotr(y, 17) ^ std::rotr(y, 19) ^ (y >> 10);
            words[i] = words[i - 16] + sigma0 + words[i - 7] + sigma1;
        }

        auto [a, b, c, d, e, f, g, h] = state;
        for (std::size_t i = 0; i < words.size(); ++i) {
            const auto sum1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
            const auto choose = (e & f) ^ (~e & g);
            const auto t1 = h + sum1 + choose + constants[i] + words[i];
            const auto sum0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
            const auto majority = (a & b) ^ (a & c) ^ (b & c);
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + sum0 + majority;
        }
        const std::array result{a, b, c, d, e, f, g, h};
        for (std::size_t i = 0; i < state.size(); ++i)
            state[i] += result[i];
    }
};

} // namespace pdx
