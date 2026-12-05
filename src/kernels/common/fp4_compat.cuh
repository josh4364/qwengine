#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <math.h>

namespace qwengine::kernels::compat {

// Branchless register-only E2M1x2 -> BF16x2 via two byte-permutes (zero memory loads).
__device__ __forceinline__ std::uint32_t bf16x2_from_e2m1x2(std::uint32_t byte_val) {
    const std::uint32_t idx0 = byte_val & 7u;
    const std::uint32_t idx1 = (byte_val >> 4) & 7u;
    const std::uint32_t lo_pair =
        __byte_perm(0xc0800000u, 0xc0804000u, idx0 | (idx1 << 8));
    const std::uint32_t hi_pair =
        __byte_perm(0x3f3f3f00u, 0x40404040u, (idx0 << 4) | (idx1 << 12));
    const std::uint32_t signs = ((byte_val & 0x08u) << 12) | ((byte_val & 0x80u) << 24);
    return lo_pair | hi_pair | signs;
}

__device__ __forceinline__ std::uint8_t e2m1_from_f32(float x) {
    const float ax = fabsf(x);
    if (!(ax >= 0.0f)) return 0u;
    const std::uint32_t bits = __float_as_uint(x);
    const std::uint32_t sign = (bits >> 28) & 8u;
    const std::uint32_t mag  = static_cast<std::uint32_t>(ax > 0.25f) +
                              static_cast<std::uint32_t>(ax >= 0.75f) +
                              static_cast<std::uint32_t>(ax > 1.25f) +
                              static_cast<std::uint32_t>(ax >= 1.75f) +
                              static_cast<std::uint32_t>(ax > 2.5f) +
                              static_cast<std::uint32_t>(ax >= 3.5f) +
                              static_cast<std::uint32_t>(ax > 5.0f);
    return static_cast<std::uint8_t>(sign | mag);
}

__device__ __forceinline__ std::uint8_t e2m1x2_from_f32(float lo, float hi) {
    return static_cast<std::uint8_t>(e2m1_from_f32(lo) | (e2m1_from_f32(hi) << 4));
}

// Fast register-only E4M3FN -> FP32 (handles normals, subnormals, +/-0, and NaN).
__device__ __forceinline__ float f32_from_e4m3(std::uint32_t u) {
    const std::uint32_t sign  = (u & 0x80u) << 24;
    const std::uint32_t abs_u = u & 0x7fu;
    const float norm          = __uint_as_float(sign | ((abs_u + 960u) << 20));
    const float sub           = __uint_as_float(sign | 0x3b000000u) * __int2float_rn(static_cast<int>(abs_u));
    const float val           = (abs_u >= 8u) ? norm : sub;
    return (abs_u == 0x7fu) ? __uint_as_float(sign | 0x7fc00000u) : val;
}

__device__ __forceinline__ float2 f32x2_from_e4m3x2(std::uint16_t storage) {
    return make_float2(f32_from_e4m3(storage & 0xffu), f32_from_e4m3(storage >> 8));
}

__device__ __forceinline__ std::uint32_t bf16_bits_from_e4m3(std::uint32_t u) {
    const std::uint32_t sign  = (u & 0x80u) << 8;
    const std::uint32_t abs_u = u & 0x7fu;
    if (abs_u >= 8u) {
        return (abs_u == 0x7fu) ? (sign | 0x7fc0u) : (sign | ((abs_u + 960u) << 4));
    }
    const std::uint32_t lo_sub = __byte_perm(0xc0800000u, 0x60402000u, abs_u);
    const std::uint32_t hi_sub = __byte_perm(0x3b3b3b00u, 0x3c3c3c3cu, abs_u);
    return sign | (lo_sub & 0xffu) | ((hi_sub & 0xffu) << 8);
}

__device__ __forceinline__ std::uint32_t bf16x2_from_e4m3x2(std::uint16_t storage) {
    const std::uint32_t lo = bf16_bits_from_e4m3(storage & 0xffu);
    const std::uint32_t hi = bf16_bits_from_e4m3(storage >> 8);
    return lo | (hi << 16);
}

__device__ __forceinline__ std::uint32_t f16_bits_from_e4m3(std::uint32_t u) {
    const std::uint32_t sign  = (u & 0x80u) << 8;
    const std::uint32_t abs_u = u & 0x7fu;
    const std::uint32_t norm  = (abs_u == 0x7fu) ? 0x7e00u : ((abs_u + 64u) << 7);
    const std::uint32_t sub   = (__byte_perm(0x1e1c1800u, 0x23222120u, abs_u) & 0xffu) << 8;
    return sign | ((abs_u >= 8u) ? norm : sub);
}

__device__ __forceinline__ std::uint32_t f16x2_from_e4m3x2(std::uint16_t v) {
#if defined(QWENGINE_SM86)
    const std::uint32_t lo = f16_bits_from_e4m3(v & 0xffu);
    const std::uint32_t hi = f16_bits_from_e4m3(v >> 8);
    return lo | (hi << 16);
#else
    const __half2_raw h =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v), __NV_E4M3);
    return static_cast<std::uint32_t>(h.x) | (static_cast<std::uint32_t>(h.y) << 16);
#endif
}

} // namespace qwengine::kernels::compat
