#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>

namespace seppia::kernels::attn {

void muse_prepare_qkv(__nv_bfloat16* qkvg, int tokens, int row_stride, int q_heads, int kv_heads,
                      int head_dim, int q_dim, int kv_dim, int gate_offset, const float* q_norm,
                      const float* k_norm, float eps, float rope_theta, const int* pos_dev,
                      __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, int cache_capacity,
                      cudaStream_t stream);

std::size_t muse_attention_scratch_bytes(int tokens, int splits, int q_heads,
                                         int head_dim) noexcept;

void muse_commit_kv(const __nv_bfloat16* qkvg, int tokens, int row_stride, int q_heads,
                    int kv_heads, int head_dim, int q_dim, int kv_dim, const int* pos_dev,
                    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, int cache_capacity,
                    cudaStream_t stream);

void muse_attention(const __nv_bfloat16* qkvg, int row_stride, int q_dim, int kv_dim,
                    int gate_offset, int tokens, const int* pos_dev, int kv_heads, int q_heads,
                    int head_dim, int window, const __nv_bfloat16* k_cache,
                    const __nv_bfloat16* v_cache, int cache_capacity, int splits,
                    void* scratch, std::size_t scratch_bytes, __nv_bfloat16* out,
                    cudaStream_t stream);

void muse_swiglu(const __nv_bfloat16* gate_up, int rows, int inter_size,
                 __nv_bfloat16* out, cudaStream_t stream);

void muse_finish_logits(float* logits, int count, float output_scale, float softcap,
                        cudaStream_t stream);

}  // namespace seppia::kernels::attn

