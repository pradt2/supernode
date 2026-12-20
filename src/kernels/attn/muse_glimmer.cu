#include "kernels/attn/muse_glimmer.h"

#include "core/cuda/check.h"
#include "core/host/check.h"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn {
namespace {

constexpr int k_dim = 128;
constexpr int k_norm_threads = 64;
constexpr int k_q_group = 4;
constexpr int k_split_max = 128;

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
    return __float2bfloat16_rn(v);
}

__global__ void muse_prepare_qkv_kernel(__nv_bfloat16* __restrict__ qkvg, int tokens,
                                        int row_stride, int q_heads, int kv_heads,
                                        int head_dim, int q_dim, int kv_dim, int gate_offset,
                                        const float* __restrict__ q_norm,
                                        const float* __restrict__ k_norm, float eps,
                                        float rope_theta, const int* __restrict__ pos_dev,
                                        __nv_bfloat16* __restrict__ k_cache,
                                        __nv_bfloat16* __restrict__ v_cache, int cache_capacity,
                                        bool commit_current_kv) {
    const int pos0 = *pos_dev;
    const int item = static_cast<int>(blockIdx.x);
    const int heads_total = q_heads + kv_heads;
    const int token = item / heads_total;
    const int local_head = item - token * heads_total;
    if (token >= tokens) return;

    const bool is_q = local_head < q_heads;
    const int head = is_q ? local_head : local_head - q_heads;
    const int row_off = token * row_stride;
    const int base = row_off + (is_q ? head * head_dim : q_dim + head * head_dim);
    const float* norm_w = is_q ? q_norm : k_norm;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const __nv_bfloat16* src = qkvg + base;
    const int d0 = tid * 2;
    const int d1 = d0 + 1;
    const float x0 = bf16_to_f32(src[d0]);
    const float x1 = bf16_to_f32(src[d1]);
    float sum = x0 * x0 + x1 * x1;
    for (int d = 16; d > 0; d >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, d);
    }

    __shared__ float warp_sum[2];
    __shared__ float inv_rms;
    if (lane == 0) warp_sum[warp] = sum;
    __syncthreads();
    if (tid == 0) inv_rms = rsqrtf((warp_sum[0] + warp_sum[1]) / 128.0f + eps);
    __syncthreads();

    float a = x0 * inv_rms * norm_w[d0];
    float b = x1 * inv_rms * norm_w[d1];
    const float theta = rope_theta;
    const float freq0 = expf((-2.0f * static_cast<float>(tid) / static_cast<float>(head_dim)) * logf(theta));
    // Muse Glimmer uses adjacent-dimension RoPE pairs, matching llama.cpp's normal mode.
    const float angle = static_cast<float>(pos0 + token) * freq0;
    const float c = cosf(angle);
    const float s = sinf(angle);
    const float lo = a;
    a = lo * c - b * s;
    b = lo * s + b * c;
    qkvg[base + d0] = f32_to_bf16(a);
    qkvg[base + d1] = f32_to_bf16(b);
    if (commit_current_kv && !is_q) {
        const int slot = (pos0 + token) % cache_capacity;
        const std::size_t cache_base =
            (static_cast<std::size_t>(slot) * kv_heads + head) * head_dim;
        k_cache[cache_base + d0] = f32_to_bf16(a);
        k_cache[cache_base + d1] = f32_to_bf16(b);
        const int v_base = row_off + q_dim + kv_dim + head * head_dim;
        v_cache[cache_base + d0] = qkvg[v_base + d0];
        v_cache[cache_base + d1] = qkvg[v_base + d1];
    }

    // Current-batch K/V remain in qkvg until attention has consumed them. Committing
    // them afterward prevents a local ring write from evicting history needed by an
    // earlier query in the same prefill chunk.
    (void)gate_offset;
    (void)k_cache;
    (void)v_cache;
    (void)cache_capacity;
}


__global__ void muse_commit_kv_kernel(const __nv_bfloat16* __restrict__ qkvg, int tokens,
                                      int row_stride, int q_heads, int kv_heads, int head_dim,
                                      int q_dim, int kv_dim, const int* __restrict__ pos_dev,
                                      __nv_bfloat16* __restrict__ k_cache,
                                      __nv_bfloat16* __restrict__ v_cache, int cache_capacity) {
    const int pos0 = *pos_dev;
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    const int total = tokens * kv_heads * head_dim;
    if (idx >= total) return;
    const int d = idx % head_dim;
    const int kv_head = (idx / head_dim) % kv_heads;
    const int token = idx / (head_dim * kv_heads);
    const int64_t pos = pos0 + token;
    const int slot = static_cast<int>(pos % cache_capacity);
    const std::size_t dst = (static_cast<std::size_t>(slot) * kv_heads + kv_head) * head_dim + d;
    const std::size_t row = static_cast<std::size_t>(token) * row_stride;
    k_cache[dst] = qkvg[row + q_dim + kv_head * head_dim + d];
    v_cache[dst] = qkvg[row + q_dim + kv_dim + kv_head * head_dim + d];
    (void)q_heads;
}

__global__ void muse_attention_partial_kernel(const __nv_bfloat16* __restrict__ qkvg,
                                               int row_stride, int q_dim, int kv_dim,
                                               int gate_offset, int tokens, const int* __restrict__ pos_dev,
                                               int kv_heads, int q_heads, int head_dim,
                                               int window,
                                               const __nv_bfloat16* __restrict__ k_cache,
                                               const __nv_bfloat16* __restrict__ v_cache,
                                               int cache_capacity, int splits,
                                               float* __restrict__ partial) {
    const int pos0 = *pos_dev;
    const int q_group = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int split = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (row >= tokens || q_group * k_q_group >= q_heads) return;

    const int64_t query_pos = pos0 + row;
    const int64_t end = query_pos + 1;
    const int64_t start = (window > 0 && end > window) ? end - window : 0;
    const int64_t len = end - start;
    const int64_t chunk = (len + splits - 1) / splits;
    const int64_t key_begin = start + static_cast<int64_t>(split) * chunk;
    const int64_t key_end = min(end, key_begin + chunk);

    const int qhead0 = q_group * k_q_group;
    const int kv_head = qhead0 / (q_heads / kv_heads);
    const int d0 = tid;
    const int d1 = tid + 64;
    const int qrow = row * row_stride;
    const float q0 = bf16_to_f32(qkvg[qrow + (qhead0 + 0) * head_dim + d0]);
    const float q1 = bf16_to_f32(qkvg[qrow + (qhead0 + 0) * head_dim + d1]);
    const float q2 = bf16_to_f32(qkvg[qrow + (qhead0 + 1) * head_dim + d0]);
    const float q3 = bf16_to_f32(qkvg[qrow + (qhead0 + 1) * head_dim + d1]);
    const float q4 = bf16_to_f32(qkvg[qrow + (qhead0 + 2) * head_dim + d0]);
    const float q5 = bf16_to_f32(qkvg[qrow + (qhead0 + 2) * head_dim + d1]);
    const float q6 = bf16_to_f32(qkvg[qrow + (qhead0 + 3) * head_dim + d0]);
    const float q7 = bf16_to_f32(qkvg[qrow + (qhead0 + 3) * head_dim + d1]);
    float acc_lo[4]{};
    float acc_hi[4]{};

    __shared__ float dot_part[4][2];
    __shared__ float m[4];
    __shared__ float l[4];
    __shared__ float alpha[4];
    __shared__ float prob[4];
    if (tid == 0) {
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            m[h] = -CUDART_INF_F;
            l[h] = 0.0f;
        }
    }
    __syncthreads();

    const float scale = rsqrtf(static_cast<float>(head_dim));
    for (int64_t key = key_begin; key < key_end; ++key) {
        float k0, k1, v0, v1;
        if (key >= pos0) {
            const int batch_row = static_cast<int>(key - pos0);
            const std::size_t kv_off = static_cast<std::size_t>(batch_row) * row_stride +
                                       q_dim + kv_head * head_dim;
            const std::size_t v_off = kv_off + kv_dim;
            k0 = bf16_to_f32(qkvg[kv_off + d0]);
            k1 = bf16_to_f32(qkvg[kv_off + d1]);
            v0 = bf16_to_f32(qkvg[v_off + d0]);
            v1 = bf16_to_f32(qkvg[v_off + d1]);
        } else {
            const int slot = static_cast<int>(key % cache_capacity);
            const std::size_t kv_base =
                (static_cast<std::size_t>(slot) * kv_heads + kv_head) * head_dim;
            k0 = bf16_to_f32(k_cache[kv_base + d0]);
            k1 = bf16_to_f32(k_cache[kv_base + d1]);
            v0 = bf16_to_f32(v_cache[kv_base + d0]);
            v1 = bf16_to_f32(v_cache[kv_base + d1]);
        }
        float dscore[4] = {q0 * k0 + q1 * k1, q2 * k0 + q3 * k1,
                           q4 * k0 + q5 * k1, q6 * k0 + q7 * k1};
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                dscore[h] += __shfl_down_sync(0xffffffffu, dscore[h], off);
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int h = 0; h < 4; ++h) dot_part[h][warp] = dscore[h];
        }
        __syncthreads();
        if (tid == 0) {
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float score = (dot_part[h][0] + dot_part[h][1]) * scale;
                const float mn = fmaxf(m[h], score);
                alpha[h] = isinf(m[h]) ? 0.0f : __expf(m[h] - mn);
                prob[h] = __expf(score - mn);
                l[h] = l[h] * alpha[h] + prob[h];
                m[h] = mn;
            }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            acc_lo[h] = acc_lo[h] * alpha[h] + prob[h] * v0;
            acc_hi[h] = acc_hi[h] * alpha[h] + prob[h] * v1;
        }
    }

    const int stride = head_dim + 2;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const int qhead = qhead0 + h;
        const std::size_t off =
            (((static_cast<std::size_t>(row) * splits + split) * q_heads + qhead) * stride);
        partial[off + 2 + d0] = acc_lo[h];
        partial[off + 2 + d1] = acc_hi[h];
        if (tid == 0) {
            partial[off] = m[h];
            partial[off + 1] = l[h];
        }
    }
    (void)q_dim;
    (void)kv_dim;
}

// Reuse each shared K/V row across four adjacent queries. This is used for
// prefill and verification batches; one-query decode keeps its split kernel.
__global__ void muse_attention_batch4_kernel(
    const __nv_bfloat16* __restrict__ qkvg, int row_stride, int q_dim, int kv_dim,
    int gate_offset, int tokens, const int* __restrict__ pos_dev, int kv_heads, int q_heads,
    int head_dim, int window, const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache, int cache_capacity,
    float* __restrict__ partial) {
    constexpr int k_rows = 4;
    const int pos0 = *pos_dev;
    const int q_group = static_cast<int>(blockIdx.x);
    const int row0 = static_cast<int>(blockIdx.y) * k_rows;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (q_group * k_q_group >= q_heads || row0 >= tokens) return;

    const int qhead0 = q_group * k_q_group;
    const int kv_head = qhead0 / (q_heads / kv_heads);
    const int d0 = tid;
    const int d1 = tid + 64;
    float q0[k_rows][k_q_group];
    float q1[k_rows][k_q_group];
    float acc0[k_rows][k_q_group]{};
    float acc1[k_rows][k_q_group]{};
    const int64_t row_start_pos = static_cast<int64_t>(pos0) + row0;
    const int64_t first_start =
        (window > 0 && row_start_pos + 1 > window) ? row_start_pos + 1 - window : 0;
    const int last_row = min(tokens, row0 + k_rows) - 1;
    const int64_t end = static_cast<int64_t>(pos0) + last_row + 1;

#pragma unroll
    for (int r = 0; r < k_rows; ++r) {
        const int row = row0 + r;
#pragma unroll
        for (int h = 0; h < k_q_group; ++h) {
            const std::size_t base = static_cast<std::size_t>(row) * row_stride +
                                     static_cast<std::size_t>(qhead0 + h) * head_dim;
            q0[r][h] = row < tokens ? bf16_to_f32(qkvg[base + d0]) : 0.0f;
            q1[r][h] = row < tokens ? bf16_to_f32(qkvg[base + d1]) : 0.0f;
        }
    }

    __shared__ float dot_part[k_rows][k_q_group][2];
    __shared__ float m[k_rows][k_q_group];
    __shared__ float l[k_rows][k_q_group];
    __shared__ float alpha[k_rows][k_q_group];
    __shared__ float prob[k_rows][k_q_group];
    if (tid == 0) {
#pragma unroll
        for (int r = 0; r < k_rows; ++r) {
#pragma unroll
            for (int h = 0; h < k_q_group; ++h) {
                m[r][h] = -CUDART_INF_F;
                l[r][h] = 0.0f;
            }
        }
    }
    __syncthreads();

    const float scale = rsqrtf(static_cast<float>(head_dim));
    for (int64_t key = first_start; key < end; ++key) {
        float k0, k1, v0, v1;
        if (key >= pos0) {
            const int batch_row = static_cast<int>(key - pos0);
            const std::size_t kv_off = static_cast<std::size_t>(batch_row) * row_stride +
                                       q_dim + kv_head * head_dim;
            const std::size_t v_off = kv_off + kv_dim;
            k0 = bf16_to_f32(qkvg[kv_off + d0]);
            k1 = bf16_to_f32(qkvg[kv_off + d1]);
            v0 = bf16_to_f32(qkvg[v_off + d0]);
            v1 = bf16_to_f32(qkvg[v_off + d1]);
        } else {
            const int slot = static_cast<int>(key % cache_capacity);
            const std::size_t kv_base =
                (static_cast<std::size_t>(slot) * kv_heads + kv_head) * head_dim;
            k0 = bf16_to_f32(k_cache[kv_base + d0]);
            k1 = bf16_to_f32(k_cache[kv_base + d1]);
            v0 = bf16_to_f32(v_cache[kv_base + d0]);
            v1 = bf16_to_f32(v_cache[kv_base + d1]);
        }

#pragma unroll
        for (int r = 0; r < k_rows; ++r) {
            const int row = row0 + r;
            const int64_t query_end = static_cast<int64_t>(pos0) + row + 1;
            const int64_t query_start =
                (window > 0 && query_end > window) ? query_end - window : 0;
            const bool active = row < tokens && key >= query_start && key < query_end;
#pragma unroll
            for (int h = 0; h < k_q_group; ++h) {
                float score = active ? q0[r][h] * k0 + q1[r][h] * k1 : 0.0f;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    score += __shfl_down_sync(0xffffffffu, score, off);
                }
                if (lane == 0) dot_part[r][h][warp] = score;
            }
        }
        __syncthreads();
        if (tid == 0) {
#pragma unroll
            for (int r = 0; r < k_rows; ++r) {
                const int row = row0 + r;
                const int64_t query_end = static_cast<int64_t>(pos0) + row + 1;
                const int64_t query_start =
                    (window > 0 && query_end > window) ? query_end - window : 0;
                const bool active = row < tokens && key >= query_start && key < query_end;
#pragma unroll
                for (int h = 0; h < k_q_group; ++h) {
                    if (!active) {
                        alpha[r][h] = 1.0f;
                        prob[r][h] = 0.0f;
                        continue;
                    }
                    const float score =
                        (dot_part[r][h][0] + dot_part[r][h][1]) * scale;
                    const float mn = fmaxf(m[r][h], score);
                    alpha[r][h] = isinf(m[r][h]) ? 0.0f : __expf(m[r][h] - mn);
                    prob[r][h] = __expf(score - mn);
                    l[r][h] = l[r][h] * alpha[r][h] + prob[r][h];
                    m[r][h] = mn;
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < k_rows; ++r) {
#pragma unroll
            for (int h = 0; h < k_q_group; ++h) {
                acc0[r][h] = acc0[r][h] * alpha[r][h] + prob[r][h] * v0;
                acc1[r][h] = acc1[r][h] * alpha[r][h] + prob[r][h] * v1;
            }
        }
    }

    const int partial_stride = head_dim + 2;
#pragma unroll
    for (int r = 0; r < k_rows; ++r) {
        const int row = row0 + r;
        if (row >= tokens) continue;
#pragma unroll
        for (int h = 0; h < k_q_group; ++h) {
            const int qhead = qhead0 + h;
            const std::size_t off =
                (static_cast<std::size_t>(row) * q_heads + qhead) * partial_stride;
            partial[off + 2 + d0] = acc0[r][h];
            partial[off + 2 + d1] = acc1[r][h];
            if (tid == 0) {
                partial[off] = m[r][h];
                partial[off + 1] = l[r][h];
            }
        }
    }
}

__global__ void muse_attention_decode_partial_kernel(
    const __nv_bfloat16* __restrict__ qkvg, int row_stride, int q_dim, int kv_dim,
    int gate_offset, const int* __restrict__ pos_dev, int kv_heads, int q_heads,
    int head_dim, int window, const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache, int cache_capacity, int splits,
    float* __restrict__ partial) {
    const int pos0 = *pos_dev;
    const int q_group = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.z);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (q_group * k_q_group >= q_heads || warp >= k_q_group) return;

    const int qhead = q_group * k_q_group + warp;
    const int kv_head = qhead / (q_heads / kv_heads);
    const int64_t end = static_cast<int64_t>(pos0) + 1;
    const int64_t start = (window > 0 && end > window) ? end - window : 0;
    const int64_t len = end - start;
    const int64_t chunk = (len + splits - 1) / splits;
    const int64_t key_begin = start + static_cast<int64_t>(split) * chunk;
    const int64_t key_end = min(end, key_begin + chunk);
    const int qbase = qhead * head_dim;
    const int d0 = lane;
    const int d1 = lane + 32;
    const int d2 = lane + 64;
    const int d3 = lane + 96;
    const int qrow = 0;
    const float q0 = bf16_to_f32(qkvg[qrow + qbase + d0]);
    const float q1 = bf16_to_f32(qkvg[qrow + qbase + d1]);
    const float q2 = bf16_to_f32(qkvg[qrow + qbase + d2]);
    const float q3 = bf16_to_f32(qkvg[qrow + qbase + d3]);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float m = -CUDART_INF_F;
    float l = 0.0f;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    for (int64_t key = key_begin; key < key_end; ++key) {
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if (key >= pos0) {
            const int kv_off = q_dim + kv_head * head_dim;
            const int v_off = kv_off + kv_dim;
            k0 = bf16_to_f32(qkvg[kv_off + d0]);
            k1 = bf16_to_f32(qkvg[kv_off + d1]);
            k2 = bf16_to_f32(qkvg[kv_off + d2]);
            k3 = bf16_to_f32(qkvg[kv_off + d3]);
            v0 = bf16_to_f32(qkvg[v_off + d0]);
            v1 = bf16_to_f32(qkvg[v_off + d1]);
            v2 = bf16_to_f32(qkvg[v_off + d2]);
            v3 = bf16_to_f32(qkvg[v_off + d3]);
        } else {
            const int slot = static_cast<int>(key % cache_capacity);
            const std::size_t kv_base =
                (static_cast<std::size_t>(slot) * kv_heads + kv_head) * head_dim;
            k0 = bf16_to_f32(k_cache[kv_base + d0]);
            k1 = bf16_to_f32(k_cache[kv_base + d1]);
            k2 = bf16_to_f32(k_cache[kv_base + d2]);
            k3 = bf16_to_f32(k_cache[kv_base + d3]);
            v0 = bf16_to_f32(v_cache[kv_base + d0]);
            v1 = bf16_to_f32(v_cache[kv_base + d1]);
            v2 = bf16_to_f32(v_cache[kv_base + d2]);
            v3 = bf16_to_f32(v_cache[kv_base + d3]);
        }
        float score = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            score += __shfl_down_sync(0xFFFFFFFFu, score, offset);
        }
        score = __shfl_sync(0xFFFFFFFFu, score, 0) * scale;
        const float mn = fmaxf(m, score);
        const float alpha = isinf(m) ? 0.0f : __expf(m - mn);
        const float prob = __expf(score - mn);
        l = l * alpha + prob;
        m = mn;
        acc0 = acc0 * alpha + prob * v0;
        acc1 = acc1 * alpha + prob * v1;
        acc2 = acc2 * alpha + prob * v2;
        acc3 = acc3 * alpha + prob * v3;
    }

    const int stride = head_dim + 2;
    const std::size_t off =
        (static_cast<std::size_t>(split) * q_heads + qhead) * stride;
    partial[off + 2 + d0] = acc0;
    partial[off + 2 + d1] = acc1;
    partial[off + 2 + d2] = acc2;
    partial[off + 2 + d3] = acc3;
    if (lane == 0) {
        partial[off] = m;
        partial[off + 1] = l;
    }
    (void)row_stride;
    (void)gate_offset;
}

__global__ void muse_attention_merge_kernel(const __nv_bfloat16* __restrict__ qkvg,
                                             int row_stride, int gate_offset, int tokens,
                                             int q_heads, int head_dim, int splits,
                                             const float* __restrict__ partial,
                                             __nv_bfloat16* __restrict__ out) {
    const int qhead = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (qhead >= q_heads || row >= tokens || d >= head_dim) return;
    const int stride = head_dim + 2;
    const std::size_t row_head =
        (static_cast<std::size_t>(row) * splits * q_heads + qhead) * stride;
    float max_m = -CUDART_INF_F;
    for (int r = 0; r < splits; ++r) {
        const float m = partial[row_head + static_cast<std::size_t>(r) * q_heads * stride];
        if (partial[row_head + static_cast<std::size_t>(r) * q_heads * stride + 1] > 0.0f) {
            max_m = fmaxf(max_m, m);
        }
    }
    float denom = 0.0f;
    float value = 0.0f;
    if (!isinf(max_m)) {
        for (int r = 0; r < splits; ++r) {
            const std::size_t off =
                row_head + static_cast<std::size_t>(r) * q_heads * stride;
            const float m = partial[off];
            const float l = partial[off + 1];
            if (l <= 0.0f) continue;
            const float w = __expf(m - max_m);
            denom += w * l;
            value += w * partial[off + 2 + d];
        }
    }
    const int gate_idx = row * row_stride + gate_offset + qhead * head_dim + d;
    const float gate = bf16_to_f32(qkvg[gate_idx]);
    const float gated = value / fmaxf(denom, 1e-30f) * (1.0f / (1.0f + __expf(-gate)));
    out[static_cast<std::size_t>(row) * q_heads * head_dim + qhead * head_dim + d] =
        f32_to_bf16(gated);
}

__global__ void muse_swiglu_kernel(const __nv_bfloat16* __restrict__ gate_up, int rows,
                                   int inter_size, __nv_bfloat16* __restrict__ out, int n) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (i >= n) return;
    const int row = i / inter_size;
    const int col = i - row * inter_size;
    const std::size_t base = static_cast<std::size_t>(row) * 2 * inter_size;
    const float gate = bf16_to_f32(gate_up[base + col]);
    const float up = bf16_to_f32(gate_up[base + inter_size + col]);
    const float silu = gate / (1.0f + __expf(-gate));
    out[i] = f32_to_bf16(silu * up);
    (void)rows;
}

__global__ void muse_finish_logits_kernel(float* logits, int count, float output_scale,
                                          float softcap) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (i >= count) return;
    float x = logits[i] * output_scale;
    if (softcap > 0.0f) x = softcap * tanhf(x / softcap);
    logits[i] = x;
}

}  // namespace

void muse_prepare_qkv(__nv_bfloat16* qkvg, int tokens, int row_stride, int q_heads, int kv_heads,
                      int head_dim, int q_dim, int kv_dim, int gate_offset, const float* q_norm,
                      const float* k_norm, float eps, float rope_theta, const int* pos_dev,
                      __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, int cache_capacity,
                      cudaStream_t stream) {
    SEPPIA_CHECK(qkvg && q_norm && k_norm && k_cache && v_cache && tokens > 0 &&
                     head_dim == k_dim && q_heads > 0 && kv_heads > 0 && cache_capacity > 0 &&
                     row_stride >= gate_offset + q_heads * head_dim,
                 "muse_prepare_qkv: invalid arguments");
    const unsigned blocks = static_cast<unsigned>(tokens * (q_heads + kv_heads));
    muse_prepare_qkv_kernel<<<blocks, k_norm_threads, 0, stream>>>(
        qkvg, tokens, row_stride, q_heads, kv_heads, head_dim, q_dim, kv_dim, gate_offset,
        q_norm, k_norm, eps, rope_theta, pos_dev, k_cache, v_cache, cache_capacity, tokens == 1);
    CUDA_CHECK(cudaGetLastError());
}

void muse_commit_kv(const __nv_bfloat16* qkvg, int tokens, int row_stride, int q_heads,
                    int kv_heads, int head_dim, int q_dim, int kv_dim, const int* pos_dev,
                    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, int cache_capacity,
                    cudaStream_t stream) {
    const int total = tokens * kv_heads * head_dim;
    muse_commit_kv_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        qkvg, tokens, row_stride, q_heads, kv_heads, head_dim, q_dim, kv_dim, pos_dev,
        k_cache, v_cache, cache_capacity);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t muse_attention_scratch_bytes(int tokens, int splits, int q_heads,
                                         int head_dim) noexcept {
    if (tokens <= 0 || splits <= 0 || q_heads <= 0 || head_dim <= 0) return 0;
    return static_cast<std::size_t>(tokens) * splits * q_heads *
           static_cast<std::size_t>(head_dim + 2) * sizeof(float);
}

void muse_attention(const __nv_bfloat16* qkvg, int row_stride, int q_dim, int kv_dim,
                    int gate_offset, int tokens, const int* pos_dev, int kv_heads, int q_heads,
                    int head_dim, int window, const __nv_bfloat16* k_cache,
                    const __nv_bfloat16* v_cache, int cache_capacity, int splits,
                    void* scratch, std::size_t scratch_bytes, __nv_bfloat16* out,
                    cudaStream_t stream) {
    SEPPIA_CHECK(qkvg && k_cache && v_cache && out && scratch && tokens > 0 &&
                     kv_heads > 0 && q_heads > 0 && q_heads % kv_heads == 0 &&
                     q_heads % k_q_group == 0 && head_dim == k_dim &&
                     splits >= 1 && splits <= k_split_max && cache_capacity > 0,
                 "muse_attention: invalid arguments");
    const std::size_t need = muse_attention_scratch_bytes(tokens, splits, q_heads, head_dim);
    SEPPIA_CHECK(scratch_bytes >= need, "muse_attention: scratch too small");
    const int q_groups = q_heads / k_q_group;
    if (tokens == 1) {
        const dim3 grid(static_cast<unsigned>(q_groups), 1u, static_cast<unsigned>(splits));
        muse_attention_decode_partial_kernel<<<grid, 128, 0, stream>>>(
            qkvg, row_stride, q_dim, kv_dim, gate_offset, pos_dev, kv_heads, q_heads,
            head_dim, window, k_cache, v_cache, cache_capacity, splits,
            static_cast<float*>(scratch));
    } else if (splits == 1) {
        const dim3 grid(static_cast<unsigned>(q_groups),
                        static_cast<unsigned>((tokens + 3) / 4), 1u);
        muse_attention_batch4_kernel<<<grid, k_norm_threads, 0, stream>>>(
            qkvg, row_stride, q_dim, kv_dim, gate_offset, tokens, pos_dev, kv_heads,
            q_heads, head_dim, window, k_cache, v_cache, cache_capacity,
            static_cast<float*>(scratch));
    } else {
        const dim3 grid(static_cast<unsigned>(q_groups), static_cast<unsigned>(tokens),
                        static_cast<unsigned>(splits));
        muse_attention_partial_kernel<<<grid, k_norm_threads, 0, stream>>>(
            qkvg, row_stride, q_dim, kv_dim, gate_offset, tokens, pos_dev, kv_heads, q_heads,
            head_dim, window, k_cache, v_cache, cache_capacity, splits,
            static_cast<float*>(scratch));
    }
    CUDA_CHECK(cudaGetLastError());
    const dim3 mgrid(static_cast<unsigned>(q_heads), static_cast<unsigned>(tokens));
    muse_attention_merge_kernel<<<mgrid, 128, 0, stream>>>(
        qkvg, row_stride, gate_offset, tokens, q_heads, head_dim, splits,
        static_cast<const float*>(scratch), out);
    CUDA_CHECK(cudaGetLastError());
}

void muse_swiglu(const __nv_bfloat16* gate_up, int rows, int inter_size, __nv_bfloat16* out,
                 cudaStream_t stream) {
    SEPPIA_CHECK(gate_up && out && rows > 0 && inter_size > 0,
                 "muse_swiglu: invalid arguments");
    const int n = rows * inter_size;
    muse_swiglu_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(
        gate_up, rows, inter_size, out, n);
    CUDA_CHECK(cudaGetLastError());
}

void muse_finish_logits(float* logits, int count, float output_scale, float softcap,
                        cudaStream_t stream) {
    if (count <= 0) return;
    SEPPIA_CHECK(logits != nullptr, "muse_finish_logits: null logits");
    muse_finish_logits_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
        logits, count, output_scale, softcap);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::attn

