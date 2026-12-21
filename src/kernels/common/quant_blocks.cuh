#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#include <cuda_fp16.h>
#define SEPPIA_HD __host__ __device__ __forceinline__
#else
#define SEPPIA_HD inline
#endif

namespace seppia::kernels {

inline constexpr int k_qk_q4_0 = 32;
inline constexpr int k_qk_q5_0 = 32;
inline constexpr int k_qk_q8_0 = 32;
inline constexpr int k_qk_q2_0 = 64;
inline constexpr int k_qk_q3_k = 256;
inline constexpr int k_qk_q4_k = 256;
inline constexpr int k_qk_q5_k = 256;
inline constexpr int k_qk_q6_k = 256;
inline constexpr int k_qk_iq4_nl = 32;
inline constexpr int k_qk_iq4_xs = 256;
inline constexpr int k_qk_mxfp4 = 32;

struct BlockQ4_0 {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18);

struct BlockQ2_0 {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ2_0) == 18);

struct BlockQ2_K {
    uint8_t scales[16];
    uint8_t qs[64];
    uint16_t d;
    uint16_t dmin;
};
static_assert(sizeof(BlockQ2_K) == 84);

struct BlockIQ2_S {
    uint16_t d;
    uint8_t qs[64];
    uint8_t qh[8];
    uint8_t scales[8];
};
static_assert(sizeof(BlockIQ2_S) == 82);

struct BlockQ5_0 {
    uint16_t d;
    uint8_t qh[4];
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ5_0) == 22);

struct BlockQ5_1 {
    uint16_t d;
    uint16_t m;
    uint8_t qh[4];
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ5_1) == 24);

struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34);

struct BlockQ3_K {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    uint16_t d;
};
static_assert(sizeof(BlockQ3_K) == 110);

struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ4_K) == 144);

struct BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ5_K) == 176);

struct BlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
static_assert(sizeof(BlockQ6_K) == 210);

struct BlockIQ4_NL {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(BlockIQ4_NL) == 18);

struct BlockIQ4_XS {
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
static_assert(sizeof(BlockIQ4_XS) == 136);

struct BlockMXFP4 {
    uint8_t e;
    uint8_t qs[16];
};
static_assert(sizeof(BlockMXFP4) == 17);

SEPPIA_HD uint16_t load_u16_unaligned(const void* ptr) {
    const auto* p = static_cast<const uint8_t*>(ptr);
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

SEPPIA_HD uint32_t load_u32_unaligned(const void* ptr) {
    const auto* p = static_cast<const uint8_t*>(ptr);
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

template <class BlockT>
SEPPIA_HD BlockT load_block_unaligned(const void* base, std::size_t block_idx) {
    BlockT blk{};
    std::memcpy(&blk, static_cast<const uint8_t*>(base) + block_idx * sizeof(BlockT), sizeof(BlockT));
    return blk;
}

SEPPIA_HD float bits_to_f32(uint32_t bits) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

SEPPIA_HD float quant_f16_to_f32(uint16_t bits) {
#ifdef __CUDA_ARCH__
    return __half2float(__ushort_as_half(bits));
#else
    const uint32_t sign = static_cast<uint32_t>(bits >> 15) << 31;
    const uint32_t exp = (bits >> 10) & 0x1Fu;
    const uint32_t mant = bits & 0x3FFu;
    if (exp == 0) {
        if (mant == 0) return bits_to_f32(sign);
        const float v = static_cast<float>(mant) * (1.0f / 16777216.0f);
        return sign ? -v : v;
    }
    if (exp == 31) return bits_to_f32(sign | 0x7F800000u | (mant << 13));
    return bits_to_f32(sign | ((exp + 112u) << 23) | (mant << 13));
#endif
}

SEPPIA_HD float quant_e8m0_to_f32_half(uint8_t bits) {
    const uint32_t f32 = (bits < 2u) ? (0x00200000u << bits) : (static_cast<uint32_t>(bits - 1u) << 23);
    return bits_to_f32(f32);
}

SEPPIA_HD int8_t iq4nl_value(uint8_t idx) {
    constexpr uint64_t k_lo = 0xF6EADDCFBFAD9881ULL;
    constexpr uint64_t k_hi = 0x7159453526190D01ULL;
    const uint8_t u = idx & 0x0Fu;
    const uint64_t w = (u & 8u) ? k_hi : k_lo;
    return static_cast<int8_t>((w >> (8u * (u & 7u))) & 0xFFu);
}

#ifdef __CUDACC__
// 4 packed 4-bit selectors -> 4 signed int8 kvalues_iq4nl via two prmt LUTs + high-bit blend.
__device__ __forceinline__ uint32_t iq4nl_sel_to_s8x4(uint32_t sel) {
    constexpr uint32_t k_lut0 = 0xBFAD9881u;
    constexpr uint32_t k_lut1 = 0xF6EADDCFu;
    constexpr uint32_t k_lut2 = 0x26190D01u;
    constexpr uint32_t k_lut3 = 0x71594535u;
    const uint32_t sel7 = sel & 0x7777u;
    const uint32_t lo8 = __byte_perm(k_lut0, k_lut1, sel7);
    const uint32_t hi8 = __byte_perm(k_lut2, k_lut3, sel7);
    const uint32_t hi_mask = __byte_perm(0x0000FF00u, 0u, (sel >> 3) & 0x1111u);
    return (lo8 & ~hi_mask) | (hi8 & hi_mask);
}

__device__ __forceinline__ int32_t iq4nl_decode4_nibbles(uint32_t nibs) {
    const uint32_t sel = __byte_perm(nibs | (nibs >> 4), 0u, 0x4420u);
    return static_cast<int32_t>(iq4nl_sel_to_s8x4(sel));
}
#endif

SEPPIA_HD int8_t mxfp4_value(uint8_t idx) {
    constexpr uint64_t k_mag = 0x0C08060403020100ULL;
    const uint8_t u = idx & 0x0Fu;
    const int8_t m = static_cast<int8_t>((k_mag >> (8u * (u & 7u))) & 0xFFu);
    return (u & 8u) ? static_cast<int8_t>(-m) : m;
}

SEPPIA_HD void decode_k4_scale_min(int j, const uint8_t* scales, uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = scales[j] & 63u;
        m = scales[j + 4] & 63u;
    } else {
        sc = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

SEPPIA_HD int q3_k_scale(const uint8_t* scales, int idx) {
    if (idx < 4) return (scales[idx] & 0x0Fu) | ((scales[idx + 8] & 0x03u) << 4);
    if (idx < 8) return (scales[idx] & 0x0Fu) | (((scales[idx + 4] >> 2) & 0x03u) << 4);
    if (idx < 12) return (scales[idx - 8] >> 4) | (((scales[idx] >> 4) & 0x03u) << 4);
    return (scales[idx - 8] >> 4) | (((scales[idx - 4] >> 6) & 0x03u) << 4);
}

SEPPIA_HD void dequant_block(const BlockQ4_0& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    for (int j = 0; j < 16; ++j) {
        out[j] = static_cast<float>(static_cast<int>(blk.qs[j] & 0x0Fu) - 8) * d;
        out[j + 16] = static_cast<float>(static_cast<int>(blk.qs[j] >> 4) - 8) * d;
    }
}

SEPPIA_HD void dequant_block(const BlockQ2_0& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    for (int j = 0; j < 64; ++j) {
        const uint8_t q = static_cast<uint8_t>((blk.qs[j / 4] >> ((j % 4) * 2)) & 0x03u);
        out[j] = static_cast<float>(static_cast<int>(q) - 1) * d;
    }
}

SEPPIA_HD void dequant_block(const BlockQ2_K& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    const float dmin = quant_f16_to_f32(blk.dmin);
    const uint8_t* q = blk.qs;
    int scale_idx = 0;
    for (int base = 0; base < 256; base += 128) {
        for (int shift = 0; shift < 8; shift += 2) {
            const uint8_t sc0 = blk.scales[scale_idx++];
            const float dl0 = d * static_cast<float>(sc0 & 0x0Fu);
            const float ml0 = dmin * static_cast<float>(sc0 >> 4);
            for (int i = 0; i < 16; ++i) {
                out[base + (shift / 2) * 32 + i] =
                    dl0 * static_cast<float>((q[i] >> shift) & 3u) - ml0;
            }
            const uint8_t sc1 = blk.scales[scale_idx++];
            const float dl1 = d * static_cast<float>(sc1 & 0x0Fu);
            const float ml1 = dmin * static_cast<float>(sc1 >> 4);
            for (int i = 0; i < 16; ++i) {
                out[base + (shift / 2) * 32 + 16 + i] =
                    dl1 * static_cast<float>((q[i + 16] >> shift) & 3u) - ml1;
            }
        }
        q += 32;
    }
}

SEPPIA_HD void dequant_block(const BlockQ5_0& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    const uint32_t qh = load_u32_unaligned(blk.qh);
    for (int j = 0; j < 16; ++j) {
        const uint8_t xh0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
        const uint8_t xh1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
        out[j] = static_cast<float>(static_cast<int>((blk.qs[j] & 0x0Fu) | xh0) - 16) * d;
        out[j + 16] = static_cast<float>(static_cast<int>((blk.qs[j] >> 4) | xh1) - 16) * d;
    }
}

SEPPIA_HD void dequant_block(const BlockQ5_1& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    const float m = quant_f16_to_f32(blk.m);
    const uint32_t qh = load_u32_unaligned(blk.qh);
    for (int j = 0; j < 16; ++j) {
        const uint8_t xh0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
        const uint8_t xh1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
        out[j] = static_cast<float>((blk.qs[j] & 0x0Fu) | xh0) * d + m;
        out[j + 16] = static_cast<float>((blk.qs[j] >> 4) | xh1) * d + m;
    }
}

SEPPIA_HD void dequant_block(const BlockQ8_0& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    for (int j = 0; j < 32; ++j) out[j] = static_cast<float>(blk.qs[j]) * d;
}

SEPPIA_HD void dequant_block(const BlockQ3_K& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    for (int i = 0; i < k_qk_q3_k; ++i) {
        const int half = i / 128;
        const int group = (i % 128) / 32;
        const int lane = i % 32;
        const int scale_idx = 8 * half + 2 * group + lane / 16;
        const int scale = q3_k_scale(blk.scales, scale_idx);
        const int low = (blk.qs[32 * half + lane] >> (2 * group)) & 0x03u;
        const uint8_t mask = static_cast<uint8_t>(1u << (4 * half + group));
        const int q = low - ((blk.hmask[lane] & mask) ? 0 : 4);
        out[i] = d * static_cast<float>(scale - 32) * static_cast<float>(q);
    }
}

SEPPIA_HD void dequant_block(const BlockIQ4_NL& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    for (int j = 0; j < 16; ++j) {
        out[j] = d * static_cast<float>(iq4nl_value(blk.qs[j] & 0x0Fu));
        out[j + 16] = d * static_cast<float>(iq4nl_value(blk.qs[j] >> 4));
    }
}

SEPPIA_HD void dequant_block(const BlockMXFP4& blk, float* out) {
    const float d = quant_e8m0_to_f32_half(blk.e);
    for (int j = 0; j < 16; ++j) {
        out[j] = static_cast<float>(mxfp4_value(blk.qs[j] & 0x0Fu)) * d;
        out[j + 16] = static_cast<float>(mxfp4_value(blk.qs[j] >> 4)) * d;
    }
}

}  // namespace seppia::kernels

#undef SEPPIA_HD
