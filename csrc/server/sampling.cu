#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#include <rocprim/device/device_radix_sort.hpp>
using PdxHipOnesweepConfig = rocprim::radix_sort_onesweep_config<
    rocprim::kernel_config<1024, 4>,
    rocprim::kernel_config<1024, 4>,
    8,
    rocprim::block_radix_rank_algorithm::match>;
using PdxHipRadixSortConfig = rocprim::radix_sort_config<
    rocprim::default_config,
    rocprim::default_config,
    PdxHipOnesweepConfig>;
#else
#include <cuda_runtime.h>
#include <cub/cub.cuh>
namespace radix = cub;
#endif

#include "../common/pdx_descriptors.h"
#include "../common/pdx_math.h"
#include "sampling.h"

#include <bit>
#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace pdx::sampling {

namespace {

PDX_DEVICE uint32_t float_to_order_key(float f) {
    if (isnan(f))
        return 0u;
    if (f == 0.0f)
        f = 0.0f;
    union {
        float flt;
        uint32_t bits;
    } cvt{f};
    uint32_t u = cvt.bits;
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

PDX_DEVICE double warp_sum_d(double v) {
    for (int d = 16; d > 0; d >>= 1) {
#if defined(__CUDACC__)
        uint32_t lo = __shfl_xor_sync(0xFFFFFFFFu, __double2loint(v), d);
        uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, __double2hiint(v), d);
        v += __hiloint2double(int(hi), int(lo));
#else
        v += __shfl_xor(v, d, 32);
#endif
    }
    return v;
}

PDX_DEVICE float warp_max_f(float v) {
    for (int d = 16; d > 0; d >>= 1) {
#if defined(__CUDACC__)
        float other = __shfl_xor_sync(0xFFFFFFFFu, v, d);
#else
        float other = __shfl_xor(v, d, 32);
#endif
        v = fmaxf(v, other);
    }
    return v;
}

PDX_DEVICE uint32_t block_inclusive_scan_u32(uint32_t val, uint32_t *sh) {
    int tid = threadIdx.x;
    sh[tid] = val;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        uint32_t add = (tid >= off) ? sh[tid - off] : 0u;
        __syncthreads();
        sh[tid] += add;
        __syncthreads();
    }
    return sh[tid];
}

PDX_DEVICE double block_inclusive_scan_d(double val, double *sh) {
    int tid = threadIdx.x;
    sh[tid] = val;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        double add = (tid >= off) ? sh[tid - off] : 0.0;
        __syncthreads();
        sh[tid] += add;
        __syncthreads();
    }
    return sh[tid];
}

PDX_DEVICE void block_scan_2d(double v0, double v1, double *sh0, double *sh1) {
    int tid = threadIdx.x;
    sh0[tid] = v0;
    sh1[tid] = v1;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        double a0 = (tid >= off) ? sh0[tid - off] : 0.0;
        double a1 = (tid >= off) ? sh1[tid - off] : 0.0;
        __syncthreads();
        sh0[tid] += a0;
        sh1[tid] += a1;
        __syncthreads();
    }
}

// ---------------- Candidate & Workspace Structures ----------------

struct alignas(8) Cand {
    float logit;
    int id;
    int phys;
};

struct alignas(16) FastCtrl {
    uint32_t hist[2048];
    uint32_t prefix_val;
    uint32_t prefix_mask;
    uint32_t rem_k;
    uint32_t eq_count;
    uint32_t eq_need;
    uint32_t tie_val;
    uint32_t tie_mask;
    uint32_t tie_rem;
    uint32_t cand_count;
    uint32_t top_k;
    uint32_t pad[2];
    Cand cands[256];
};

constexpr int kReductionBlocks = 256;

static inline void check_cuda_hip(int err, const char *msg) {
    if (err != 0)
        throw std::runtime_error(msg);
}

} // namespace

// ---------------- Existing Tally & Penalty Adjust ----------------

__global__ void tally(int *hist, const int *ids, int n, const int *accepted) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (accepted ? *accepted : n))
        atomicAdd(hist + ids[i], 1);
}

void count(int *hist, const int *ids, int n, const int *accepted, SamplingStream stream) {
    tally<<<(n + 255) / 256, 256, 0, stream>>>(hist, ids, n, accepted);
}

__global__ void penalize(float *values, int rows, const int *map, const int *hist, const int *inputs, int offset,
                         const Params *params) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= rows)
        return;
    int id = map ? map[j] : j, row = blockIdx.y, n = hist[id];
    for (int i = 0; i <= offset + row; ++i)
        n += inputs[i] == id;
    if (n) {
        float &v = values[row * rows + j];
        v = (v < 0 ? v * params->repetition : v / params->repetition) - params->presence - n * params->frequency;
    }
}

void adjust(float *values, int rows, int m, const int *map, const int *hist, const int *inputs, int offset,
            const Params *params, SamplingStream stream) {
    penalize<<<dim3((rows + 255) / 256, m), 256, 0, stream>>>(values, rows, map, hist, inputs, offset, params);
}

// ---------------- Regime 0: Pure Softmax ----------------

__global__ void k_pure_max(const float *logits, int rows, float *block_max) {
    __shared__ float wmax[8];
    int row = blockIdx.y;
    int tid = threadIdx.x;
    int start = (blockIdx.x * rows) / gridDim.x;
    int end = ((blockIdx.x + 1) * rows) / gridDim.x;
    const float *in = logits + size_t(row) * rows;
    float mx = -INFINITY;
    for (int j = start + tid; j < end; j += 256)
        mx = fmaxf(mx, in[j]);
    mx = warp_max_f(mx);
    if ((tid & 31) == 0)
        wmax[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? wmax[tid] : -INFINITY;
        v = warp_max_f(v);
        if (tid == 0)
            block_max[row * kReductionBlocks + blockIdx.x] = v;
    }
}

__global__ void k_pure_row_max_and_expsum(const float *logits, int rows, const Params *params, const float *block_max,
                                          float *row_max, double *row_sum_ws) {
    __shared__ float smax[256];
    __shared__ double ssum[8];
    int row = blockIdx.y;
    int tid = threadIdx.x;
    float my_m = block_max[row * kReductionBlocks + tid];
    smax[tid] = my_m;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off)
            smax[tid] = fmaxf(smax[tid], smax[tid + off]);
        __syncthreads();
    }
    float rmax = smax[0];
    if (tid == 0 && blockIdx.x == 0)
        row_max[row] = rmax;

    int start = (blockIdx.x * rows) / gridDim.x;
    int end = ((blockIdx.x + 1) * rows) / gridDim.x;
    const float *in = logits + size_t(row) * rows;
    double inv_t = 1.0 / double(params->temperature);
    double sum = 0.0;
    for (int j = start + tid; j < end; j += 256)
        sum += exp((double(in[j]) - double(rmax)) * inv_t);
    sum = warp_sum_d(sum);
    if ((tid & 31) == 0)
        ssum[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        double v = (tid < 8) ? ssum[tid] : 0.0;
        v = warp_sum_d(v);
        if (tid == 0)
            row_sum_ws[row * kReductionBlocks + blockIdx.x] = v;
    }
}

__global__ void k_pure_normalize(const float *logits, float *probs_out, int rows, const Params *params,
                                 const float *row_max, const double *row_sum_ws) {
    __shared__ double ssum[256];
    int row = blockIdx.y;
    int tid = threadIdx.x;
    ssum[tid] = row_sum_ws[row * kReductionBlocks + tid];
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off)
            ssum[tid] += ssum[tid + off];
        __syncthreads();
    }
    double inv_sum = 1.0 / ssum[0];
    double rmax = double(row_max[row]);
    double inv_t = 1.0 / double(params->temperature);

    const float *in = logits + size_t(row) * rows;
    float *out = probs_out + size_t(row) * rows;
    int idx = blockIdx.x * 256 + tid;
    int stride = gridDim.x * 256;
    for (int j = idx; j < rows; j += stride)
        out[j] = float(exp((double(in[j]) - rmax) * inv_t) * inv_sum);
}

// ---------------- Regime 1: Fast Top-K (<= 256) ----------------

__global__ void k_fast_init(FastCtrl *ctrls, const Params *params, int rows) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    FastCtrl &c = ctrls[row];
    for (int b = tid; b < 2048; b += 256)
        c.hist[b] = 0u;
    if (tid == 0) {
        int tk = params->top_k;
        int eff_k = (tk > 0 && tk < rows) ? tk : rows;
        if (eff_k > 256)
            eff_k = 256;
        c.prefix_val = 0u;
        c.prefix_mask = 0u;
        c.rem_k = uint32_t(eff_k);
        c.eq_count = 0u;
        c.eq_need = 0u;
        c.tie_val = 0u;
        c.tie_mask = 0u;
        c.tie_rem = 0u;
        c.cand_count = 0u;
        c.top_k = uint32_t(eff_k);
    }
}

__global__ void k_fast_hist(const float *logits, int rows, FastCtrl *ctrls, int shift, uint32_t bmask, int nbins) {
    __shared__ uint32_t sh[2048];
    int row = blockIdx.y;
    int tid = threadIdx.x;
    for (int b = tid; b < nbins; b += 256)
        sh[b] = 0u;
    __syncthreads();

    FastCtrl &c = ctrls[row];
    uint32_t pmask = c.prefix_mask;
    uint32_t pval = c.prefix_val;
    const float *in = logits + size_t(row) * rows;
    int start = (blockIdx.x * rows) / gridDim.x;
    int end = ((blockIdx.x + 1) * rows) / gridDim.x;
    for (int j = start + tid; j < end; j += 256) {
        uint32_t k = float_to_order_key(in[j]);
        if ((k & pmask) == pval)
            atomicAdd(&sh[(k >> shift) & bmask], 1u);
    }
    __syncthreads();
    for (int b = tid; b < nbins; b += 256) {
        uint32_t v = sh[b];
        if (v)
            atomicAdd(&c.hist[b], v);
    }
}

__global__ void k_fast_step(FastCtrl *ctrls, int shift, uint32_t bmask, int nbins) {
    __shared__ uint32_t sh[256];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    FastCtrl &c = ctrls[row];
    int per = nbins / 256; // 8 (2048) or 4 (1024)
    uint32_t local_sum = 0u;
    for (int r = 0; r < per; ++r) {
        int rb = tid * per + r;
        int orig_b = (nbins - 1) - rb;
        local_sum += c.hist[orig_b];
    }
    // Snapshot the rank before the scan barrier. The winning lane updates it.
    const uint32_t target = c.rem_k;
    uint32_t incl = block_inclusive_scan_u32(local_sum, sh);
    uint32_t running = incl - local_sum;
    for (int r = 0; r < per; ++r) {
        int rb = tid * per + r;
        int orig_b = (nbins - 1) - rb;
        uint32_t cnt = c.hist[orig_b];
        uint32_t nxt = running + cnt;
        if (running < target && nxt >= target) {
            c.prefix_val |= (uint32_t(orig_b) << shift);
            c.prefix_mask |= (bmask << shift);
            c.rem_k = target - running;
            break;
        }
        running = nxt;
    }
    __syncthreads();
    for (int b = tid; b < nbins; b += 256)
        c.hist[b] = 0u;
}

__global__ void k_fast_count_eq(const float *logits, int rows, FastCtrl *ctrls) {
    __shared__ uint32_t sh[256];
    int row = blockIdx.y;
    int tid = threadIdx.x;
    FastCtrl &c = ctrls[row];
    uint32_t piv = c.prefix_val;
    const float *in = logits + size_t(row) * rows;
    int start = (blockIdx.x * rows) / gridDim.x;
    int end = ((blockIdx.x + 1) * rows) / gridDim.x;
    uint32_t eq = 0u;
    for (int j = start + tid; j < end; j += 256) {
        if (float_to_order_key(in[j]) == piv)
            ++eq;
    }
    uint32_t tot = block_inclusive_scan_u32(eq, sh);
    if (tid == 255 && tot)
        atomicAdd(&c.eq_count, tot);
}

__global__ void k_fast_tie_init(FastCtrl *ctrls) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    FastCtrl &c = ctrls[row];
    if (tid == 0) {
        c.eq_need = c.rem_k;
        c.tie_rem = c.rem_k;
        c.tie_val = 0u;
        c.tie_mask = 0u;
    }
    for (int b = tid; b < 512; b += 256)
        c.hist[b] = 0u;
}

__global__ void k_fast_tie_hist(const float *logits, int rows, const int *map, FastCtrl *ctrls, int shift) {
    __shared__ uint32_t sh[512];
    int row = blockIdx.y;
    FastCtrl &c = ctrls[row];
    if (c.eq_count <= c.eq_need)
        return;
    int tid = threadIdx.x;
    for (int b = tid; b < 512; b += 256)
        sh[b] = 0u;
    __syncthreads();

    uint32_t piv = c.prefix_val;
    uint32_t tmask = c.tie_mask;
    uint32_t tval = c.tie_val;
    const float *in = logits + size_t(row) * rows;
    int start = (blockIdx.x * rows) / gridDim.x;
    int end = ((blockIdx.x + 1) * rows) / gridDim.x;
    for (int j = start + tid; j < end; j += 256) {
        if (float_to_order_key(in[j]) == piv) {
            uint32_t id = uint32_t(map ? map[j] : j);
            if ((id & tmask) == tval)
                atomicAdd(&sh[(id >> shift) & 0x1FFu], 1u);
        }
    }
    __syncthreads();
    for (int b = tid; b < 512; b += 256) {
        uint32_t v = sh[b];
        if (v)
            atomicAdd(&c.hist[b], v);
    }
}

__global__ void k_fast_tie_step(FastCtrl *ctrls, int shift) {
    __shared__ uint32_t sh[256];
    int row = blockIdx.x;
    FastCtrl &c = ctrls[row];
    if (c.eq_count <= c.eq_need)
        return;
    int tid = threadIdx.x;
    int b0 = tid * 2, b1 = b0 + 1;
    uint32_t c0 = c.hist[b0], c1 = c.hist[b1];
    // Snapshot the rank before the scan barrier. The winning lane updates it.
    const uint32_t target = c.tie_rem;
    uint32_t incl = block_inclusive_scan_u32(c0 + c1, sh);
    uint32_t run = incl - (c0 + c1);
    if (run < target && run + c0 >= target) {
        c.tie_val |= (uint32_t(b0) << shift);
        c.tie_mask |= (0x1FFu << shift);
        c.tie_rem = target - run;
    } else if (run + c0 < target && run + c0 + c1 >= target) {
        c.tie_val |= (uint32_t(b1) << shift);
        c.tie_mask |= (0x1FFu << shift);
        c.tie_rem = target - (run + c0);
    }
    __syncthreads();
    for (int b = tid; b < 512; b += 256)
        c.hist[b] = 0u;
}

__global__ void k_fast_emit(const float *logits, int rows, const int *map, FastCtrl *ctrls) {
    int row = blockIdx.y;
    int tid = threadIdx.x;
    FastCtrl &c = ctrls[row];
    uint32_t piv = c.prefix_val;
    bool all_eq = (c.eq_count <= c.eq_need);
    uint32_t tie_cut = c.tie_val;
    const float *in = logits + size_t(row) * rows;
    int start = (blockIdx.x * rows) / gridDim.x;
    int end = ((blockIdx.x + 1) * rows) / gridDim.x;
    for (int j = start + tid; j < end; j += 256) {
        uint32_t k = float_to_order_key(in[j]);
        if (k > piv) {
            uint32_t pos = atomicAdd(&c.cand_count, 1u);
            if (pos < 256u)
                c.cands[pos] = {in[j], map ? map[j] : j, j};
        } else if (k == piv) {
            int id = map ? map[j] : j;
            if (all_eq || uint32_t(id) <= tie_cut) {
                uint32_t pos = atomicAdd(&c.cand_count, 1u);
                if (pos < 256u)
                    c.cands[pos] = {in[j], id, j};
            }
        }
    }
}

PDX_DEVICE bool cand_better(const Cand &a, const Cand &b) {
    if (a.phys < 0)
        return false;
    if (b.phys < 0)
        return true;
    return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
}

__global__ void k_fast_sort_and_topp(float *probs_out, int rows, const Params *params, FastCtrl *ctrls) {
    __shared__ Cand sh[256];
    __shared__ double sw[256];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    FastCtrl &c = ctrls[row];
    int n = int(c.cand_count < 256u ? c.cand_count : 256u);
    if (n == 0)
        return;

    sh[tid] = (tid < n) ? c.cands[tid] : Cand{-INFINITY, INT_MAX, -1};
    __syncthreads();

    for (int size = 2; size <= 256; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int ixj = tid ^ stride;
            if (ixj > tid) {
                bool asc = ((tid & size) == 0);
                bool a_better = cand_better(sh[tid], sh[ixj]);
                if (asc ? !a_better : a_better) {
                    Cand tmp = sh[tid];
                    sh[tid] = sh[ixj];
                    sh[ixj] = tmp;
                }
            }
            __syncthreads();
        }
    }

    int eff_n = (n < int(c.top_k)) ? n : int(c.top_k);
    double max_l = double(sh[0].logit);
    double inv_t = 1.0 / double(params->temperature);
    double w = (tid < eff_n && sh[tid].phys >= 0) ? exp((double(sh[tid].logit) - max_l) * inv_t) : 0.0;
    double pref = block_inclusive_scan_d(w, sw);
    double total = sw[eff_n - 1];
    double cut = double(params->top_p) * total;

    __shared__ int s_end;
    __shared__ double s_ret;
    if (tid == 0) {
        int end = eff_n;
        double ret = total;
        for (int i = 0; i < eff_n; ++i) {
            if (sw[i] >= cut) {
                end = i + 1;
                ret = sw[i];
                break;
            }
        }
        s_end = end;
        s_ret = (ret > 0.0) ? ret : 1.0;
    }
    __syncthreads();

    if (tid < s_end && sh[tid].phys >= 0) {
        probs_out[size_t(row) * rows + sh[tid].phys] = float(w / s_ret);
    }
}

// ---------------- Regime 2: Full Sort (arbitrary top_k / top_p) ----------------

__global__ void k_full_clear(float *keys, int *phys, int total_vocab) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < total_vocab) {
        keys[id] = -INFINITY;
        phys[id] = -1;
    }
}

__global__ void k_full_scatter_canonical(const float *logits, int rows, const int *map, float *keys, int *phys) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < rows) {
        int id = map ? map[j] : j;
        float v = logits[j];
        if (v == 0.0f)
            v = 0.0f;
        keys[id] = v;
        phys[id] = j;
    }
}

__global__ void k_full_exp_blocks(const float *sorted_keys, int rows, const Params *params, double *exp_buf,
                                  double *block_sums) {
    __shared__ double ssum[8];
    int tid = threadIdx.x;
    int tk = params->top_k;
    int n_keep = (tk > 0 && tk < rows) ? tk : rows;
    float max_f = sorted_keys[0];
    double inv_t = 1.0 / double(params->temperature);
    int start = (blockIdx.x * n_keep) / gridDim.x;
    int end = ((blockIdx.x + 1) * n_keep) / gridDim.x;
    double local = 0.0;
    for (int i = start + tid; i < end; i += 256) {
        double e = exp((double(sorted_keys[i]) - double(max_f)) * inv_t);
        exp_buf[i] = e;
        local += e;
    }
    local = warp_sum_d(local);
    if ((tid & 31) == 0)
        ssum[tid >> 5] = local;
    __syncthreads();
    if (tid < 32) {
        double v = (tid < 8) ? ssum[tid] : 0.0;
        v = warp_sum_d(v);
        if (tid == 0)
            block_sums[blockIdx.x] = v;
    }
}

__global__ void k_full_find_cutoff(const double *exp_buf, int rows, const Params *params, double *block_sums,
                                   int *out_end, double *out_ret) {
    __shared__ double bs[256];
    __shared__ double chunk_s[256];
    int tid = threadIdx.x;
    int tk = params->top_k;
    int n_keep = (tk > 0 && tk < rows) ? tk : rows;
    double my_bs = block_sums[tid];
    block_inclusive_scan_d(my_bs, bs);
    double total = bs[255];
    double cut = double(params->top_p) * total;

    __shared__ int win_b;
    __shared__ double before_b;
    if (tid == 0) {
        int wb = 255;
        for (int b = 0; b < 256; ++b) {
            if (bs[b] >= cut) {
                wb = b;
                break;
            }
        }
        win_b = wb;
        before_b = (wb > 0) ? bs[wb - 1] : 0.0;
        *out_end = n_keep;
        *out_ret = total;
    }
    __syncthreads();

    int b_start = (win_b * n_keep) / 256;
    int b_end = ((win_b + 1) * n_keep) / 256;
    double rem_target = cut - before_b;
    double cum = 0.0;
    for (int base = b_start; base < b_end; base += 256) {
        int cnt = min(256, b_end - base);
        double w = (tid < cnt) ? exp_buf[base + tid] : 0.0;
        block_inclusive_scan_d(w, chunk_s);
        if (tid == 0) {
            if (cum + chunk_s[cnt - 1] >= rem_target || base + cnt >= b_end) {
                for (int i = 0; i < cnt; ++i) {
                    if (cum + chunk_s[i] >= rem_target || (base + i + 1 == n_keep)) {
                        *out_end = base + i + 1;
                        *out_ret = before_b + cum + chunk_s[i];
                        break;
                    }
                }
            }
            cum += chunk_s[cnt - 1];
        }
        __syncthreads();
        if (*out_end < n_keep && base + cnt >= *out_end)
            break;
    }
}

__global__ void k_zero_f32(float *dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = size_t(gridDim.x) * blockDim.x;
    for (; i < n; i += stride)
        dst[i] = 0.0f;
}

__global__ void k_mc_totals(const float *draft_probs, int draft_rows, const float *target_probs, int target_rows,
                            double *out_totals) {
    __shared__ double sq[8], sp[8], sr[8];
    int tid = threadIdx.x;
    int start = (blockIdx.x * target_rows) / gridDim.x;
    int end = ((blockIdx.x + 1) * target_rows) / gridDim.x;
    double lq = 0.0, lp = 0.0, lr = 0.0;
    for (int j = start + tid; j < end; j += 256) {
        double p = double(target_probs[j]);
        double q = (j < draft_rows) ? double(draft_probs[j]) : 0.0;
        lp += p;
        lq += q;
        if (p > q)
            lr += (p - q);
    }
    lq = warp_sum_d(lq);
    lp = warp_sum_d(lp);
    lr = warp_sum_d(lr);
    if ((tid & 31) == 0) {
        sq[tid >> 5] = lq;
        sp[tid >> 5] = lp;
        sr[tid >> 5] = lr;
    }
    __syncthreads();
    if (tid < 32) {
        double vq = warp_sum_d((tid < 8) ? sq[tid] : 0.0);
        double vp = warp_sum_d((tid < 8) ? sp[tid] : 0.0);
        double vr = warp_sum_d((tid < 8) ? sr[tid] : 0.0);
        if (tid == 0) {
            out_totals[blockIdx.x] = vq;
            out_totals[256 + blockIdx.x] = vp;
            out_totals[512 + blockIdx.x] = vr;
        }
    }
}

__global__ void k_mc_reduce_totals(double *out_totals) {
    __shared__ double s[256];
    int tid = threadIdx.x;
    for (int k = 0; k < 3; ++k) {
        double val = out_totals[k * 256 + tid];
        block_inclusive_scan_d(val, s);
        if (tid == 0)
            out_totals[768 + k] = s[255];
        __syncthreads();
    }
}

__global__ void k_mc_draws(const float *draft_probs, int draft_rows, const float *target_probs, int target_rows,
                           const int *map, uint64_t seed, int num_draws, const double *totals, int *out_tokens,
                           int *out_accepted) {
    __shared__ float sq[256];
    __shared__ float sp[256];
    int d = blockIdx.x * 256 + threadIdx.x;
    int tid = threadIdx.x;
    bool active = (d < num_draws);

    double tot_q = totals[768];
    double tot_p = totals[769];
    double tot_res = totals[770];
    bool use_p = (tot_res <= 1e-12);

    double t_draft = active ? philox_uniform(seed, uint64_t(d), 10u, 0u) * tot_q : 0.0;
    double u_rej = active ? philox_uniform(seed, uint64_t(d), 11u, 0u) : 0.0;
    double t_res = active ? philox_uniform(seed, uint64_t(d), 12u, 0u) * (use_p ? tot_p : tot_res) : 0.0;

    double cum_q = 0.0, cum_r = 0.0;
    int draft_j = -1, draft_last = 0;
    double draft_q_val = 0.0, draft_p_val = 0.0;
    int res_j = -1, res_last = 0;

    for (int base = 0; base < target_rows; base += 256) {
        int cnt = min(256, target_rows - base);
        __syncthreads();
        sq[tid] = (tid < cnt && base + tid < draft_rows) ? draft_probs[base + tid] : 0.0f;
        sp[tid] = (tid < cnt) ? target_probs[base + tid] : 0.0f;
        __syncthreads();

        if (active) {
            for (int i = 0; i < cnt; ++i) {
                double qv = double(sq[i]);
                double pv = double(sp[i]);
                if (qv > 0.0) {
                    draft_last = base + i;
                    cum_q += qv;
                    if (draft_j < 0 && cum_q >= t_draft) {
                        draft_j = base + i;
                        draft_q_val = qv;
                        draft_p_val = pv;
                    }
                }
                double rw = use_p ? pv : ((pv > qv) ? (pv - qv) : 0.0);
                if (rw > 0.0) {
                    res_last = base + i;
                    cum_r += rw;
                    if (res_j < 0 && cum_r >= t_res)
                        res_j = base + i;
                }
            }
        }
    }

    if (active) {
        if (draft_j < 0) {
            draft_j = draft_last;
            draft_q_val = (draft_j < draft_rows) ? double(draft_probs[draft_j]) : 0.0;
            draft_p_val = double(target_probs[draft_j]);
        }
        if (res_j < 0)
            res_j = res_last;
        bool acc = (draft_q_val > 0.0 && u_rej * draft_q_val < draft_p_val);
        int chosen = acc ? draft_j : res_j;
        out_tokens[d] = map ? map[chosen] : chosen;
        out_accepted[d] = acc ? 1 : 0;
    }
}

__global__ void k_full_scatter(const double *exp_buf, const int *sorted_phys, float *probs_out, const int *out_end,
                               const double *out_ret) {
    int end = *out_end;
    double inv_ret = (*out_ret > 0.0) ? (1.0 / *out_ret) : 1.0;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < end && sorted_phys[i] >= 0) {
        probs_out[sorted_phys[i]] = float(exp_buf[i] * inv_ret);
    }
}

// ---------------- Parallel 2-Level Inverse-CDF Sampler ----------------

__global__ void k_cdf_blocks(const float *probs, int rows, double *block_sums) {
    __shared__ double ssum[8];
    int tid = threadIdx.x;
    int start = (blockIdx.x * rows) / kReductionBlocks;
    int end = ((blockIdx.x + 1) * rows) / kReductionBlocks;
    double local = 0.0;
    for (int j = start + tid; j < end; j += 256)
        local += double(probs[j]);
    local = warp_sum_d(local);
    if ((tid & 31) == 0)
        ssum[tid >> 5] = local;
    __syncthreads();
    if (tid < 32) {
        double v = (tid < 8) ? ssum[tid] : 0.0;
        v = warp_sum_d(v);
        if (tid == 0)
            block_sums[blockIdx.x] = v;
    }
}

__global__ void k_cdf_pick(const float *probs, int rows, const int *map, const Params *params, const int *position,
                         uint32_t step_tag, uint32_t sub_tag, const double *block_sums, int *out_token,
                         int *out_phys) {
    __shared__ double bs[256];
    __shared__ double cs[256];
    int tid = threadIdx.x;
    double my_bs = block_sums[tid];
    block_inclusive_scan_d(my_bs, bs);

    __shared__ int win_b;
    __shared__ double target_in_blk;
    __shared__ int chosen_j;
    __shared__ int fallback_j;
    if (tid == 0) {
        double total = bs[255];
        double u = philox_uniform(params->seed, uint64_t(*position), step_tag, sub_tag);
        double ticket = u * total;
        int wb = 255;
        int last_nz = 0;
        for (int b = 0; b < 256; ++b) {
            double prev = b ? bs[b - 1] : 0.0;
            if (bs[b] > prev)
                last_nz = b;
            if (bs[b] >= ticket) {
                wb = b;
                break;
            }
        }
        if (bs[wb] == (wb ? bs[wb - 1] : 0.0))
            wb = last_nz;
        win_b = wb;
        target_in_blk = ticket - (wb ? bs[wb - 1] : 0.0);
        chosen_j = -1;
        fallback_j = (wb * rows) / kReductionBlocks;
    }
    __syncthreads();

    int b_start = (win_b * rows) / kReductionBlocks;
    int b_end = ((win_b + 1) * rows) / kReductionBlocks;
    double cum = 0.0;
    for (int base = b_start; base < b_end; base += 256) {
        int cnt = min(256, b_end - base);
        double w = (tid < cnt) ? double(probs[base + tid]) : 0.0;
        block_inclusive_scan_d(w, cs);
        if (tid == 0) {
            for (int i = 0; i < cnt; ++i) {
                double wi = (i == 0) ? cs[0] : (cs[i] - cs[i - 1]);
                if (wi > 0.0)
                    fallback_j = base + i;
                if (chosen_j < 0 && cum + cs[i] >= target_in_blk && wi > 0.0) {
                    chosen_j = base + i;
                    break;
                }
            }
            // Consume this tile before other waves reuse cs for the next one.
            cum += cs[cnt - 1];
        }
        __syncthreads();
        if (chosen_j >= 0)
            break;
    }
    if (tid == 0) {
        int j = (chosen_j >= 0) ? chosen_j : fallback_j;
        if (out_phys)
            *out_phys = j;
        if (out_token)
            *out_token = map ? map[j] : j;
    }
}

// ---------------- Stochastic Speculative Rejection & Residual/Bonus ----------------

__global__ void k_verify_accept_n(const int *draft_ids, const int *draft_phys, const float *draft_probs,
                                  int draft_rows, const float *target_probs, int target_rows, int k,
                                  const Params *params, const int *position, int *out_count, int *out_ids,
                                  pdx::Cursor *cur) {
    int a = 0;
    uint64_t base_pos = uint64_t(*position);
    uint64_t seed = params->seed;
    while (a < k) {
        int jp = draft_phys[a];
        double q = (jp >= 0 && jp < draft_rows) ? double(draft_probs[size_t(a) * draft_rows + jp]) : 0.0;
        double p = (jp >= 0 && jp < target_rows) ? double(target_probs[size_t(a) * target_rows + jp]) : 0.0;
        double u = philox_uniform(seed, base_pos + uint64_t(a), 2u, uint32_t(a));
        if (q > 0.0 && u * q < p) {
            out_ids[a] = draft_ids[a + 1];
            ++a;
        } else {
            break;
        }
    }
    *out_count = a + 1;
    cur->count = a + 1;
}

__global__ void k_verify_sums_n(const float *draft_probs, int draft_rows, const float *target_probs, int target_rows,
                                int k, const pdx::Cursor *cur, double *ws_res_sums, double *ws_p_sums) {
    __shared__ double sr[8];
    __shared__ double sp[8];
    int tid = threadIdx.x;
    int a = cur->count - 1;
    bool is_bonus = (a >= k);
    const float *p_row = target_probs + size_t(a) * target_rows;
    const float *q_row = is_bonus ? nullptr : (draft_probs + size_t(a) * draft_rows);

    int start = (blockIdx.x * target_rows) / kReductionBlocks;
    int end = ((blockIdx.x + 1) * target_rows) / kReductionBlocks;
    double l_res = 0.0, l_p = 0.0;
    for (int j = start + tid; j < end; j += 256) {
        double p = double(p_row[j]);
        l_p += p;
        if (!is_bonus) {
            double q = (j < draft_rows) ? double(q_row[j]) : 0.0;
            double r = p - q;
            if (r > 0.0)
                l_res += r;
        }
    }
    l_res = warp_sum_d(l_res);
    l_p = warp_sum_d(l_p);
    if ((tid & 31) == 0) {
        sr[tid >> 5] = l_res;
        sp[tid >> 5] = l_p;
    }
    __syncthreads();
    if (tid < 32) {
        double vr = (tid < 8) ? sr[tid] : 0.0;
        double vp = (tid < 8) ? sp[tid] : 0.0;
        vr = warp_sum_d(vr);
        vp = warp_sum_d(vp);
        if (tid == 0) {
            ws_res_sums[blockIdx.x] = vr;
            ws_p_sums[blockIdx.x] = vp;
        }
    }
}

__global__ void k_verify_pick_n(const float *draft_probs, int draft_rows, const float *target_probs, int target_rows,
                                int k, const int *map, const Params *params, const int *position,
                                const double *ws_res_sums, const double *ws_p_sums, int *out_ids,
                                const pdx::Cursor *cur) {
    __shared__ double br[256];
    __shared__ double bp[256];
    __shared__ double cs[256];
    int tid = threadIdx.x;
    int a = cur->count - 1;
    bool is_bonus = (a >= k);
    const float *p_row = target_probs + size_t(a) * target_rows;
    const float *q_row = is_bonus ? nullptr : (draft_probs + size_t(a) * draft_rows);

    block_scan_2d(ws_res_sums[tid], ws_p_sums[tid], br, bp);
    double tot_res = br[255];
    double tot_p = bp[255];
    bool use_p = is_bonus || (tot_res <= 1e-12);
    const double *bs = use_p ? bp : br;
    double total = use_p ? tot_p : tot_res;

    __shared__ int win_b;
    __shared__ double target_in_blk;
    __shared__ int chosen_j;
    __shared__ int fallback_j;
    if (tid == 0) {
        double u = philox_uniform(params->seed, uint64_t(*position) + uint64_t(a), is_bonus ? 4u : 3u, uint32_t(a));
        double ticket = u * total;
        int wb = 255, last_nz = 0;
        for (int b = 0; b < 256; ++b) {
            double prev = b ? bs[b - 1] : 0.0;
            if (bs[b] > prev)
                last_nz = b;
            if (bs[b] >= ticket) {
                wb = b;
                break;
            }
        }
        if (bs[wb] == (wb ? bs[wb - 1] : 0.0))
            wb = last_nz;
        win_b = wb;
        target_in_blk = ticket - (wb ? bs[wb - 1] : 0.0);
        chosen_j = -1;
        fallback_j = (wb * target_rows) / kReductionBlocks;
    }
    __syncthreads();

    int b_start = (win_b * target_rows) / kReductionBlocks;
    int b_end = ((win_b + 1) * target_rows) / kReductionBlocks;
    double cum = 0.0;
    for (int base = b_start; base < b_end; base += 256) {
        int cnt = min(256, b_end - base);
        double w = 0.0;
        if (tid < cnt) {
            int j = base + tid;
            double p = double(p_row[j]);
            if (use_p) {
                w = p;
            } else {
                double q = (j < draft_rows) ? double(q_row[j]) : 0.0;
                double r = p - q;
                w = (r > 0.0) ? r : 0.0;
            }
        }
        block_inclusive_scan_d(w, cs);
        if (tid == 0) {
            for (int i = 0; i < cnt; ++i) {
                double wi = (i == 0) ? cs[0] : (cs[i] - cs[i - 1]);
                if (wi > 0.0)
                    fallback_j = base + i;
                if (chosen_j < 0 && cum + cs[i] >= target_in_blk && wi > 0.0) {
                    chosen_j = base + i;
                    break;
                }
            }
            // Consume this tile before other waves reuse cs for the next one.
            cum += cs[cnt - 1];
        }
        __syncthreads();
        if (chosen_j >= 0)
            break;
    }
    if (tid == 0) {
        int j = (chosen_j >= 0) ? chosen_j : fallback_j;
        out_ids[a] = map ? map[j] : j;
    }
}

// ---------------- Host Entry Points ----------------

size_t sort_bytes(SamplingStream stream, int total_vocab) {
    size_t n = 0;
    const float *ko = nullptr;
    float *kd = nullptr;
    const int *vi = nullptr;
    int *vd = nullptr;
#ifdef __HIPCC__
    check_cuda_hip(
        rocprim::radix_sort_pairs_desc<PdxHipRadixSortConfig>(nullptr, n, ko, kd, vi, vd, total_vocab, 0, 32, stream),
        "radix workspace query failed");
#else
    check_cuda_hip(radix::DeviceRadixSort::SortPairsDescending(nullptr, n, ko, kd, vi, vd, total_vocab, 0, 32, stream),
                   "radix workspace query failed");
#endif
    return (4ull << 20) + n;
}

void finalize_probs(const float *logits, float *probs_out, int rows, int m, const int *map, const Params *params,
                    void *workspace, size_t bytes, Regime regime, SamplingStream stream, int total_vocab) {
    if (m <= 0)
        return;

    int nb = (rows + 255) / 256;
    if (nb > kReductionBlocks)
        nb = kReductionBlocks;
    size_t zero_blocks = (size_t(m) * rows + 255) / 256;
    if (zero_blocks > 2048)
        zero_blocks = 2048;

    if (regime == Regime::PureSoftmax) {
        float *bmax = static_cast<float *>(workspace);
        double *rsum = reinterpret_cast<double *>(bmax + kReductionBlocks * 16);
        // Keep block maxima immutable until every block finishes the reduction.
        float *row_max = reinterpret_cast<float *>(rsum + kReductionBlocks * m);
        k_pure_max<<<dim3(kReductionBlocks, m), 256, 0, stream>>>(logits, rows, bmax);
        k_pure_row_max_and_expsum<<<dim3(kReductionBlocks, m), 256, 0, stream>>>(logits, rows, params, bmax, row_max, rsum);
        int g = (rows + 255) / 256;
        if (g > 512)
            g = 512;
        k_pure_normalize<<<dim3(g, m), 256, 0, stream>>>(logits, probs_out, rows, params, row_max, rsum);
        return;
    }

    if (regime == Regime::FastTopK) {
        FastCtrl *ctrls = static_cast<FastCtrl *>(workspace);
        k_fast_init<<<m, 256, 0, stream>>>(ctrls, params, rows);
        k_fast_hist<<<dim3(nb, m), 256, 0, stream>>>(logits, rows, ctrls, 21, 0x7FFu, 2048);
        k_fast_step<<<m, 256, 0, stream>>>(ctrls, 21, 0x7FFu, 2048);
        k_fast_hist<<<dim3(nb, m), 256, 0, stream>>>(logits, rows, ctrls, 10, 0x7FFu, 2048);
        k_fast_step<<<m, 256, 0, stream>>>(ctrls, 10, 0x7FFu, 2048);
        k_fast_hist<<<dim3(nb, m), 256, 0, stream>>>(logits, rows, ctrls, 0, 0x3FFu, 1024);
        k_fast_step<<<m, 256, 0, stream>>>(ctrls, 0, 0x3FFu, 1024);
        k_fast_count_eq<<<dim3(nb, m), 256, 0, stream>>>(logits, rows, ctrls);
        k_fast_tie_init<<<m, 256, 0, stream>>>(ctrls);
        k_fast_tie_hist<<<dim3(nb, m), 256, 0, stream>>>(logits, rows, map, ctrls, 9);
        k_fast_tie_step<<<m, 256, 0, stream>>>(ctrls, 9);
        k_fast_tie_hist<<<dim3(nb, m), 256, 0, stream>>>(logits, rows, map, ctrls, 0);
        k_fast_tie_step<<<m, 256, 0, stream>>>(ctrls, 0);
        k_fast_emit<<<dim3(nb, m), 256, 0, stream>>>(logits, rows, map, ctrls);
        k_zero_f32<<<int(zero_blocks), 256, 0, stream>>>(probs_out, size_t(m) * rows);
        k_fast_sort_and_topp<<<m, 256, 0, stream>>>(probs_out, rows, params, ctrls);
        return;
    }

    // Regime::FullSort: exact 32-bit descending sort + top_k + top_p per row inside 14 MiB workspace
    char *ws = static_cast<char *>(workspace);
    int *phys_out = reinterpret_cast<int *>(ws);
    float *keys_out = reinterpret_cast<float *>(ws + (1ull << 20));
    float *keys_in = reinterpret_cast<float *>(ws + (2ull << 20));
    int *phys_in = reinterpret_cast<int *>(ws + (3ull << 20));
    void *cub_tmp = ws + (4ull << 20);
    size_t cub_bytes = bytes - (4ull << 20);

    // Dead aliases after SortPairsDescending completes (phys_out at 0 MiB, keys_out at 1 MiB stay valid):
    double *exp_buf = reinterpret_cast<double *>(ws + (2ull << 20));
    double *block_sums = reinterpret_cast<double *>(ws + (4ull << 20));
    int *out_end = reinterpret_cast<int *>(block_sums + 256);
    double *out_ret = reinterpret_cast<double *>(out_end + 8);

    for (int r = 0; r < m; ++r) {
        const float *in_r = logits + size_t(r) * rows;
        float *out_r = probs_out + size_t(r) * rows;
        if (rows < total_vocab)
            k_full_clear<<<(total_vocab + 255) / 256, 256, 0, stream>>>(keys_in, phys_in, total_vocab);
        k_full_scatter_canonical<<<(rows + 255) / 256, 256, 0, stream>>>(in_r, rows, map, keys_in, phys_in);
        size_t tmp_sz = cub_bytes;
#ifdef __HIPCC__
        check_cuda_hip(rocprim::radix_sort_pairs_desc<PdxHipRadixSortConfig>(
                           cub_tmp, tmp_sz, keys_in, keys_out, phys_in, phys_out, total_vocab, 0, 32, stream),
                       "device logit sort failed");
#else
        check_cuda_hip(radix::DeviceRadixSort::SortPairsDescending(cub_tmp, tmp_sz, keys_in, keys_out, phys_in,
                                                                  phys_out, total_vocab, 0, 32, stream),
                       "device logit sort failed");
#endif
        k_full_exp_blocks<<<kReductionBlocks, 256, 0, stream>>>(keys_out, rows, params, exp_buf, block_sums);
        k_full_find_cutoff<<<1, 256, 0, stream>>>(exp_buf, rows, params, block_sums, out_end, out_ret);
        k_zero_f32<<<int((rows + 255) / 256), 256, 0, stream>>>(out_r, size_t(rows));
        k_full_scatter<<<(rows + 255) / 256, 256, 0, stream>>>(exp_buf, phys_out, out_r, out_end, out_ret);
    }
}

void sample_from_probs(const float *probs, int rows, const int *map, const Params *params, const int *position,
                       uint32_t step_tag, uint32_t sub_tag, int *out_token, int *out_phys, void *workspace,
                       size_t bytes, SamplingStream stream) {
    (void)bytes;
    double *block_sums = static_cast<double *>(workspace);
    k_cdf_blocks<<<kReductionBlocks, 256, 0, stream>>>(probs, rows, block_sums);
    k_cdf_pick<<<1, 256, 0, stream>>>(probs, rows, map, params, position, step_tag, sub_tag, block_sums, out_token,
                                      out_phys);
}

void verify_stochastic_n(const int *draft_ids, const int *draft_phys, const float *draft_probs, int draft_rows,
                         const float *target_probs, int target_rows, int k, const int *map, const Params *params,
                         const int *position, int *out_count, int *out_ids, void *cursor_ptr, void *workspace,
                         size_t bytes, SamplingStream stream) {
    (void)bytes;
    auto *cur = static_cast<pdx::Cursor *>(cursor_ptr);
    double *ws_res = static_cast<double *>(workspace);
    double *ws_p = ws_res + kReductionBlocks;
    k_verify_accept_n<<<1, 1, 0, stream>>>(draft_ids, draft_phys, draft_probs, draft_rows, target_probs, target_rows, k,
                                           params, position, out_count, out_ids, cur);
    k_verify_sums_n<<<kReductionBlocks, 256, 0, stream>>>(draft_probs, draft_rows, target_probs, target_rows, k, cur,
                                                         ws_res, ws_p);
    k_verify_pick_n<<<1, 256, 0, stream>>>(draft_probs, draft_rows, target_probs, target_rows, k, map, params, position,
                                           ws_res, ws_p, out_ids, cur);
}

void verify_stochastic(const int *draft_ids, const int *draft_phys, const float *draft_probs, int draft_rows,
                       const float *target_probs, int k, const int *map, const Params *params, const int *position,
                       void *verdict_ptr, void *cursor_ptr, void *workspace, size_t bytes, SamplingStream stream) {
    auto *verdict = static_cast<pdx::Verdict *>(verdict_ptr);
    verify_stochastic_n(draft_ids, draft_phys, draft_probs, draft_rows, target_probs, vocabulary, k, map, params,
                        position, &verdict->count, verdict->ids, cursor_ptr, workspace, bytes, stream);
}

void sample(float *logits, const int *map, const Params *params, const int *position, int *output, void *workspace,
            size_t bytes, SamplingStream stream) {
    // Backwards-compatible K=0 entrypoint using PureSoftmax/FastTopK/FullSort + Philox PRNG.
    // Note: workspace stores FastCtrl (<= 102 KiB) or SortPairs buffers during finalize_probs, and only
    // 2 KiB of block_sums during sample_from_probs; logits itself holds the output probs buffer safely.
    // Detect FastTopK / PureSoftmax / FullSort cleanly via FullSort when params is device-only, OR better:
    // keep K=0 exact by always routing through FullSort unless called via runner with Regime.
    finalize_probs(logits, logits, vocabulary, 1, map, params, workspace, bytes, Regime::FullSort, stream);
    sample_from_probs(logits, vocabulary, map, params, position, 0u, 0u, output, nullptr, workspace, bytes, stream);
}

void run_mc_rejection_draws(const float *draft_probs, int draft_rows, const float *target_probs, int target_rows,
                            const int *map, uint64_t seed, int num_draws, int *out_tokens, int *out_accepted_flag,
                            SamplingStream stream) {
    // Small totals workspace sits in stack/device temp? Use caller-provided or stack? Wait: no allocs allowed in hot path!
    // Wait: out_accepted_flag is length num_draws; reserve no extra allocs if called inside primitives test -> allocate 8 KiB
    // Wait: out_totals can live at tail of scratch? No, test allocates a dedicated 1024-double buf, OR run 1-block totals:
    // Better yet: use fixed static device helper OR pass workspace? Keep signature clean by storing 771 doubles?
    // Wait: inside primitives test, cudaMalloc/hipMalloc once before timing is completely fine, or even simpler: 1-kernel reduction
    // inside k_mc_draws? No, totals need 256+3 doubles. Let's allocate/free inside this host test helper (not called during inference).
    double *d_totals = nullptr;
#ifdef __HIPCC__
    check_cuda_hip(hipMalloc(&d_totals, 1024 * sizeof(double)), "mc totals alloc failed");
#else
    check_cuda_hip(cudaMalloc(&d_totals, 1024 * sizeof(double)), "mc totals alloc failed");
#endif
    k_mc_totals<<<kReductionBlocks, 256, 0, stream>>>(draft_probs, draft_rows, target_probs, target_rows, d_totals);
    k_mc_reduce_totals<<<1, 256, 0, stream>>>(d_totals);
    int blocks = (num_draws + 255) / 256;
    k_mc_draws<<<blocks, 256, 0, stream>>>(draft_probs, draft_rows, target_probs, target_rows, map, seed, num_draws,
                                           d_totals, out_tokens, out_accepted_flag);
#ifdef __HIPCC__
    check_cuda_hip(hipStreamSynchronize(stream), "mc sync failed");
    (void)hipFree(d_totals);
#else
    check_cuda_hip(cudaStreamSynchronize(stream), "mc sync failed");
    (void)cudaFree(d_totals);
#endif
}

} // namespace pdx::sampling
