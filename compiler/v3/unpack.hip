#include <hip/hip_runtime.h>
#include "../../csrc/include/idp_trellis_common.h"

template<int R, int Q>
__device__ void write_quads(const uint32_t (&words)[R], int32_t *output) {
    if constexpr (R == 24) output[Q] = pdx::decode_q6_quad<Q>(words);
    else output[Q] = pdx::decode_quad_i8x4<R, Q>(words);
    if constexpr (Q < 31) write_quads<R, Q + 1>(words, output);
}

template<int R>
__global__ void decode(const uint32_t *input, int32_t *output) {
    const int tile = blockIdx.x;
    const int lane = threadIdx.x;
    uint32_t words[R];
    #pragma unroll
    for (int i = 0; i < R; ++i) words[i] = input[(tile * R + i) * 32 + lane];
    write_quads<R, 0>(words, output + (tile * 32 + lane) * 32);
}

template<int R>
static int launch(int rate, int tiles, const uint32_t *input, int32_t *output, hipStream_t stream) {
    if (rate == R) {
        decode<R><<<tiles, 32, 0, stream>>>(input, output);
        return hipGetLastError();
    }
    if constexpr (R < 16) return launch<R + 1>(rate, tiles, input, output, stream);
    if (rate == 24) {
        decode<24><<<tiles, 32, 0, stream>>>(input, output);
        return hipGetLastError();
    }
    return hipErrorInvalidValue;
}

extern "C" int pdx_train_unpack(int rate, int tiles, const uint32_t *input, int32_t *output, hipStream_t stream) {
    return launch<10>(rate, tiles, input, output, stream);
}

// The qualification path takes an unmodified PDX record, including its scale trailer.
template<int R>
__global__ void audit_record(const uint32_t *record, int k_blocks, int n_warps,
                             int first, int32_t *codes, float *scales) {
    const int physical_tile = first + blockIdx.x;
    const int kb = physical_tile / n_warps;
    const int nw = physical_tile % n_warps;
    const int lane = threadIdx.x;
    const uint32_t *words_base = record + ((kb * n_warps + nw) * R) * 32;
    uint32_t words[R];
    #pragma unroll
    for (int index = 0; index < R; ++index)
        words[index] = words_base[index * 32 + lane];
    write_quads<R, 0>(words, codes + (blockIdx.x * 32 + lane) * 32);
    const auto *scale_base = reinterpret_cast<const _Float16 *>(record + k_blocks * n_warps * R * 32);
    scales[blockIdx.x * 32 + lane] = static_cast<float>(scale_base[(kb * n_warps + nw) * 32 + lane]);
}

template<int R>
static int audit_rate(int rate, int kb, int nw, int first, int tiles, const uint32_t *record,
                      int32_t *codes, float *scales, hipStream_t stream) {
    if (rate == R) {
        audit_record<R><<<tiles, 32, 0, stream>>>(record, kb, nw, first, codes, scales);
        return hipGetLastError();
    }
    if constexpr (R < 16) return audit_rate<R + 1>(rate, kb, nw, first, tiles, record, codes, scales, stream);
    if (rate == 24) {
        audit_record<24><<<tiles, 32, 0, stream>>>(record, kb, nw, first, codes, scales);
        return hipGetLastError();
    }
    return hipErrorInvalidValue;
}

extern "C" int pdx_audit_record(int rate, int kb, int nw, int first, int tiles, const uint32_t *record,
                                int32_t *codes, float *scales, hipStream_t stream) {
    return audit_rate<10>(rate, kb, nw, first, tiles, record, codes, scales, stream);
}

__global__ void read_diagonal(const float *inverse, int width, float *signed_inverse) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= width) return;
    const auto *bits = reinterpret_cast<const uint8_t *>(inverse + width);
    const bool negative = (bits[column / 8] >> (column % 8)) & 1;
    signed_inverse[column] = negative ? -inverse[column] : inverse[column];
}

extern "C" int pdx_audit_diagonal(const float *record, int width, float *out, hipStream_t stream) {
    read_diagonal<<<(width + 127) / 128, 128, 0, stream>>>(record, width, out);
    return hipGetLastError();
}
