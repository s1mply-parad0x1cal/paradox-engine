// Exact binary16 scale search. An interval lower bound excludes scales that
// cannot improve the incumbent squared error. Each workgroup owns one row.
#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace {
constexpr int lanes = 128, bin = 32, last = 0x7bff;
__device__ float half_value(int bits) {
  return float(__builtin_bit_cast(_Float16, uint16_t(bits)));
}
__device__ int half_index(double value) {
  auto rounded = static_cast<_Float16>(fmin(value, 65504.0));
  return max(1, int(__builtin_bit_cast(uint16_t, rounded)));
}
__device__ int quantize(double w, double d) {
  return int(fmin(31., fmax(-32., nearbyint(w / d))));
}

__global__ void fit(const float *input, int8_t *codes, uint16_t *scales) {
  const int row = blockIdx.x, i = threadIdx.x;
  __shared__ double w[lanes], limits[lanes], work[lanes], upper;
  __shared__ int choices[lanes], candidates[1 + last / bin], count, first, end;
  double x = input[row * lanes + i], m = fabs(x), bound = x < 0 ? 32. : 31.;
  w[i] = x;
  limits[i] = bound;
  work[i] = m / bound;
  __syncthreads();
  for (int stride = 64; stride; stride >>= 1) {
    if (i < stride)
      work[i] = fmax(work[i], work[i + stride]);
    __syncthreads();
  }
  double peak_scale = work[0];
  if (peak_scale == 0) {
    codes[row * lanes + i] = 0;
    if (i == 0)
      scales[row] = 0;
    return;
  }
  int initial = half_index(peak_scale);
  double d = half_value(initial);
  double diff = x - d * quantize(x, d);
  __syncthreads();
  work[i] = diff * diff;
  __syncthreads();
  for (int stride = 64; stride; stride >>= 1) {
    if (i < stride)
      work[i] += work[i + stride];
    __syncthreads();
  }
  if (i == 0) {
    upper = work[0];
    // A smaller scale already loses to this incumbent on the saturated peak.
    // Above twice the maximum magnitude every weight rounds to zero.
    first = max(1, half_index(fmax(0., peak_scale - sqrt(upper) / 31.)) - 1);
    end = min(last, half_index(64. * peak_scale) + 1);
    count = 0;
  }
  __syncthreads();
  for (int start = first + i * bin; start <= end; start += lanes * bin) {
    double lo = half_value(start), hi = half_value(min(end, start + bin - 1));
    double inv = 1. / hi, lower = 0.;
    for (int k = 0; k < lanes && lower <= upper * (1. + 1.e-12); ++k) {
      double a = fabs(w[k]), limit = limits[k], q = fmin(limit, floor(a * inv));
      // The two closest intervals either cover a or straddle it.
      double gap = a - q * hi;
      if (q < limit)
        gap = fmin(gap, (q + 1.) * lo - a);
      gap = fmax(0., gap);
      lower += gap * gap;
    }
    if (lower <= upper * (1. + 1.e-12))
      candidates[atomicAdd(&count, 1)] = start;
  }
  __syncthreads();
  double best = INFINITY;
  int selected = initial;
  for (int j = i; j < count * bin; j += lanes) {
    int h = candidates[j / bin] + j % bin;
    if (h > end)
      continue;
    double step = half_value(h), inv = 1. / step, loss = 0.;
    for (int k = 0; k < lanes; ++k) {
      double q = fmin(limits[k], nearbyint(fabs(w[k]) * inv));
      double e = fabs(w[k]) - q * step;
      loss += e * e;
    }
    if (loss < best || (loss == best && h < selected)) {
      best = loss;
      selected = h;
    }
  }
  work[i] = best;
  choices[i] = selected;
  __syncthreads();
  for (int stride = 64; stride; stride >>= 1) {
    if (i < stride &&
        (work[i + stride] < work[i] ||
         (work[i + stride] == work[i] && choices[i + stride] < choices[i]))) {
      work[i] = work[i + stride];
      choices[i] = choices[i + stride];
    }
    __syncthreads();
  }
  int h = choices[0];
  codes[row * lanes + i] = int8_t(quantize(x, half_value(h)));
  if (i == 0)
    scales[row] = uint16_t(h);
}
} // namespace
extern "C" int pdx_q6_fit(const float *input, int rows, int8_t *codes,
                          uint16_t *scales, hipStream_t stream) {
  if (rows <= 0 || !input || !codes || !scales)
    return -1;
  fit<<<rows, lanes, 0, stream>>>(input, codes, scales);
  return hipGetLastError();
}
