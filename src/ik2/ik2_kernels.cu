// src/ik2/ik2_kernels.cu - maya-ik2's kernels (the interface and the conventions: ik2_kernels.cuh).
#include "ik2_kernels.cuh"
#include "ik2_iq_tables.h"

#include <cuda_fp16.h>
#ifndef STRATA_USE_HIP
#include <cuda_fp8.h>   // (AMD: the FP8 conversions are the portable ones below)
#else
#include "strata/kernels/rdna_wmma.hpp"   // (AMD: the matrix cores - ik2_rdna.inc)

#include <string>
#include <type_traits>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ik2::k {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ik2::k::%s: launch failed: %s\n", what, cudaGetErrorString(e));
        std::abort();
    }
}

__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ uint16_t f2h(float f) { return __half_as_ushort(__float2half_rn(f)); }
__device__ __forceinline__ float2 u32_to_f2(uint32_t u) {
    const __half2 h2 = __halves2half2(__ushort_as_half((uint16_t) (u & 0xFFFFu)),
                                      __ushort_as_half((uint16_t) (u >> 16)));
    return __half22float2(h2);
}
__host__ __device__ __forceinline__ float bits_to_float(uint32_t u) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float f;
    std::memcpy(&f, &u, 4);
    return f;
#endif
}
__host__ __device__ __forceinline__ uint32_t float_to_bits(float f) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(f);
#else
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
#endif
}
__host__ __device__ inline float half_bits_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (m == 0) {
            u = sign;
        } else {   // subnormal
            int sh = 0;
            uint32_t mm = m;
            while (!(mm & 1024)) mm <<= 1, ++sh;
            u = sign | ((uint32_t) (113 - sh) << 23) | ((mm & 1023) << 13);
        }
    } else if (e == 31) {
        u = sign | 0x7f800000u | (m << 13);
    } else {
        u = sign | ((e + 112) << 23) | (m << 13);
    }
    return bits_to_float(u);
}
__host__ __device__ __forceinline__ uint8_t f32_to_e4m3fn(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return (uint8_t) __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
#else
    const uint32_t u = float_to_bits(v);
    const uint8_t sign = (uint8_t) ((u >> 24) & 0x80u);
    const uint32_t ax = u & 0x7FFFFFFFu;
    if (ax > 0x7F800000u) return sign | 0x7Fu;
    if (ax >= 0x43E00000u) return sign | 0x7Eu;
    if (ax < 0x3C800000u) {
#if defined(__CUDA_ARCH__)
        const uint32_t sub = float_to_bits(__fadd_rn(bits_to_float(ax), 16384.0f)) - 0x46800000u;
#else
        const uint32_t sub = float_to_bits(bits_to_float(ax) + 16384.0f) - 0x46800000u;
#endif
        return sign | (uint8_t) sub;
    }
    const uint32_t lsb = (ax >> 20) & 1u;
    return sign | (uint8_t) (((ax + 0x7FFFFu + lsb) >> 20) - (120u << 3));
#endif
}
__device__ __forceinline__ uint16_t f32x2_to_e4m3fnx2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
#else
    return (uint16_t) f32_to_e4m3fn(a) | ((uint16_t) f32_to_e4m3fn(b) << 8);
#endif
}
__host__ __device__ __forceinline__ uint16_t e4m3fn_to_f16(uint8_t q) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return __half_as_ushort(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) q, __NV_E4M3)));
#else
    const uint16_t sign = (uint16_t) (q & 0x80u) << 8;
    const uint32_t mag = q & 0x7Fu;
    if (mag == 0x7Fu) return sign | 0x7FFFu;
    if (mag < 8u) {
#if defined(__CUDA_ARCH__)
        return sign | (uint16_t) (__byte_perm(0x1E1C1800u, 0x23222120u, mag << 4) & 0xFF00u);
#else
        static constexpr uint16_t kSub[8] = {0x0000u, 0x1800u, 0x1C00u, 0x1E00u, 0x2000u, 0x2100u, 0x2200u, 0x2300u};
        return sign | kSub[mag];
#endif
    }
    return sign | (uint16_t) ((mag << 7) + 0x2000u);
#endif
}
__device__ __forceinline__ uint32_t e4m3fnx2_to_h2_u32(uint16_t p2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const __half2 h2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) p2, __NV_E4M3));
    return (uint32_t) __half_as_ushort(__low2half(h2)) | ((uint32_t) __half_as_ushort(__high2half(h2)) << 16);
#else
    return (uint32_t) e4m3fn_to_f16((uint8_t) (p2 & 0xFFu)) |
           ((uint32_t) e4m3fn_to_f16((uint8_t) (p2 >> 8)) << 16);
#endif
}
__host__ __device__ __forceinline__ float e4m3fn_to_f32(uint8_t q) {
#if defined(__CUDA_ARCH__)
    return h2f(e4m3fn_to_f16(q));
#else
    return half_bits_to_float(e4m3fn_to_f16(q));
#endif
}
__device__ __forceinline__ float2 e4m3fnx2_to_f2(uint16_t p2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) p2, __NV_E4M3)));
#else
    return u32_to_f2(e4m3fnx2_to_h2_u32(p2));
#endif
}

// the block's sum / max of v (blockDim.x a power of two, sh [blockDim.x]); every thread gets it
__device__ float bsum(float v, float* sh) {
    const int t = threadIdx.x;
    sh[t] = v;
    __syncthreads();
    for (int o = blockDim.x >> 1; o > 0; o >>= 1) {
        if (t < o) sh[t] += sh[t + o];
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}
__device__ float bmax(float v, float* sh) {
    const int t = threadIdx.x;
    sh[t] = v;
    __syncthreads();
    for (int o = blockDim.x >> 1; o > 0; o >>= 1) {
        if (t < o) sh[t] = fmaxf(sh[t], sh[t + o]);
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}

constexpr int kBlk = 256;

// two FP16 a register: a * b / a - b, each half rounded to nearest (as PTX's mul.rn / sub.rn.f16x2)
#ifdef STRATA_USE_HIP
typedef _Float16 ik2_h2v __attribute__((ext_vector_type(2)));
__device__ __forceinline__ uint32_t h2_mul(uint32_t a, uint32_t b) {
    return __builtin_bit_cast(uint32_t, __builtin_bit_cast(ik2_h2v, a) * __builtin_bit_cast(ik2_h2v, b));
}
__device__ __forceinline__ uint32_t h2_sub(uint32_t a, uint32_t b) {
    return __builtin_bit_cast(uint32_t, __builtin_bit_cast(ik2_h2v, a) - __builtin_bit_cast(ik2_h2v, b));
}
#else
__device__ __forceinline__ uint32_t h2_mul(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ uint32_t h2_sub(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
#endif
__device__ __forceinline__ uint32_t f2_to_u32(float a, float b) {
    const __half2 h2 = __float22half2_rn(make_float2(a, b));
    return (uint32_t) __half_as_ushort(__low2half(h2)) | ((uint32_t) __half_as_ushort(__high2half(h2)) << 16);
}

template <bool WRITE_F16, bool WRITE_F32>
__global__ void rms_impl_kernel(const float* x, const float* w, int D, float eps, uint16_t* y16, float* y32) {
    __shared__ float sh[kBlk];
    const float* xr = x + (size_t) blockIdx.x * D;
    uint16_t* y16r = WRITE_F16 ? y16 + (size_t) blockIdx.x * D : nullptr;
    float* y32r = WRITE_F32 ? y32 + (size_t) blockIdx.x * D : nullptr;
    const bool vec4 = (((uintptr_t) xr & 15) == 0) && (!w || ((uintptr_t) w & 15) == 0) &&
                      (!WRITE_F32 || ((uintptr_t) y32r & 15) == 0) &&
                      (!WRITE_F16 || ((uintptr_t) y16r & 7) == 0) && ((D & 3) == 0);
    float a = 0.0f;
    if (vec4) {
        const int n4 = D >> 2;
        const float4* x4 = (const float4*) xr;
        for (int d4 = threadIdx.x; d4 < n4; d4 += kBlk) {
            const float4 v = __ldg(x4 + d4);
            a += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float rs = rsqrtf(bsum(a, sh) / (float) D + eps);
        const float4* w4 = (const float4*) w;
        float4* y32_4 = (float4*) y32r;
        uint2* y16_4 = (uint2*) y16r;
        for (int d4 = threadIdx.x; d4 < n4; d4 += kBlk) {
            const float4 v = __ldg(x4 + d4);
            const float4 ww = w4 ? __ldg(w4 + d4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float r0 = v.x * rs * ww.x, r1 = v.y * rs * ww.y, r2 = v.z * rs * ww.z, r3 = v.w * rs * ww.w;
            if (WRITE_F32) y32_4[d4] = make_float4(r0, r1, r2, r3);
            if (WRITE_F16) y16_4[d4] = make_uint2(f2_to_u32(r0, r1), f2_to_u32(r2, r3));
        }
    } else {
        for (int d = threadIdx.x; d < D; d += kBlk) a += xr[d] * xr[d];
        const float rs = rsqrtf(bsum(a, sh) / (float) D + eps);
        for (int d = threadIdx.x; d < D; d += kBlk) {
            const float r = xr[d] * rs * (w ? w[d] : 1.0f);
            if (WRITE_F32) y32r[d] = r;
            if (WRITE_F16) y16r[d] = f2h(r);
        }
    }
}
// rms of up to three vectors, each with its own weights, in one launch (a block a vector; rms_impl_kernel's sums)
__global__ void rms_multi_kernel(RmsJobs jobs, int D, float eps) {
    __shared__ float sh[kBlk];
    const float* xr = jobs.x[blockIdx.x];
    const float* w = jobs.w[blockIdx.x];
    float* y32r = jobs.y[blockIdx.x];
    const bool vec4 = (((uintptr_t) xr & 15) == 0) && (!w || ((uintptr_t) w & 15) == 0) &&
                      (((uintptr_t) y32r & 15) == 0) && ((D & 3) == 0);
    float a = 0.0f;
    if (vec4) {
        const int n4 = D >> 2;
        const float4* x4 = (const float4*) xr;
        for (int d4 = threadIdx.x; d4 < n4; d4 += kBlk) {
            const float4 v = __ldg(x4 + d4);
            a += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float rs = rsqrtf(bsum(a, sh) / (float) D + eps);
        const float4* w4 = (const float4*) w;
        float4* y32_4 = (float4*) y32r;
        for (int d4 = threadIdx.x; d4 < n4; d4 += kBlk) {
            const float4 v = __ldg(x4 + d4);
            const float4 ww = w4 ? __ldg(w4 + d4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float r0 = v.x * rs * ww.x, r1 = v.y * rs * ww.y, r2 = v.z * rs * ww.z, r3 = v.w * rs * ww.w;
            y32_4[d4] = make_float4(r0, r1, r2, r3);
        }
    } else {
        for (int d = threadIdx.x; d < D; d += kBlk) a += xr[d] * xr[d];
        const float rs = rsqrtf(bsum(a, sh) / (float) D + eps);
        for (int d = threadIdx.x; d < D; d += kBlk) y32r[d] = xr[d] * rs * (w ? w[d] : 1.0f);
    }
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ void l2clip_warp(const float* src, const float* sc, float* dst32, uint16_t* dst16,
                                            int D, float th, float tau) {
    const int lane = threadIdx.x & 31;
    if (D == 128 && (((uintptr_t) src & 15) == 0) && (!sc || ((uintptr_t) sc & 15) == 0) &&
        (!dst32 || ((uintptr_t) dst32 & 15) == 0) && (!dst16 || ((uintptr_t) dst16 & 7) == 0)) {
        const float4 xv = ((const float4*) src)[lane];
        const float4 sv = sc ? __ldg((const float4*) sc + lane) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float v0 = xv.x * sv.x, v1 = xv.y * sv.y, v2 = xv.z * sv.z, v3 = xv.w * sv.w;
        const float nrm = sqrtf(wsum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3));
        const float f = fminf(1.0f, th / (nrm + 1e-6f)) * tau;
        const float o0 = v0 * f, o1 = v1 * f, o2 = v2 * f, o3 = v3 * f;
        if (dst32) ((float4*) dst32)[lane] = make_float4(o0, o1, o2, o3);
        if (dst16) ((uint2*) dst16)[lane] = make_uint2(f2_to_u32(o0, o1), f2_to_u32(o2, o3));
        return;
    }
    float a = 0.0f;
    for (int d = lane; d < D; d += 32) {
        const float v = src[d] * (sc ? sc[d] : 1.0f);
        a += v * v;
    }
    const float nrm = sqrtf(wsum(a));
    const float f = fminf(1.0f, th / (nrm + 1e-6f)) * tau;
    for (int d = lane; d < D; d += 32) {
        const float o = src[d] * (sc ? sc[d] : 1.0f) * f;
        if (dst32) dst32[d] = o;
        if (dst16) dst16[d] = f2h(o);
    }
}

__device__ __forceinline__ void rms_f16_warp(const float* src, uint16_t* dst16, int D, float eps) {
    const int lane = threadIdx.x & 31;
    if (D == 128 && (((uintptr_t) src & 15) == 0) && (((uintptr_t) dst16 & 7) == 0)) {
        const float4 xv = ((const float4*) src)[lane];
        const float rs = rsqrtf(wsum(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w) / (float) D + eps);
        ((uint2*) dst16)[lane] = make_uint2(f2_to_u32(xv.x * rs, xv.y * rs), f2_to_u32(xv.z * rs, xv.w * rs));
        return;
    }
    float a = 0.0f;
    for (int d = lane; d < D; d += 32) {
        const float v = src[d];
        a += v * v;
    }
    const float rs = rsqrtf(wsum(a) / (float) D + eps);
    for (int d = lane; d < D; d += 32) dst16[d] = f2h(src[d] * rs);
}

__device__ __forceinline__ void l2clip_fp8_warp(const float* src, uint8_t* dst8, int D, float th, float k_scale) {
    const int lane = threadIdx.x & 31;
    if (D == 128 && (((uintptr_t) src & 15) == 0) && (((uintptr_t) dst8 & 3) == 0)) {
        const float4 xv = ((const float4*) src)[lane];
        const float nrm = sqrtf(wsum(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w));
        const float f = fminf(1.0f, th / (nrm + 1e-6f)) * k_scale;
        const uint32_t p0 = f32x2_to_e4m3fnx2(xv.x * f, xv.y * f);
        const uint32_t p1 = f32x2_to_e4m3fnx2(xv.z * f, xv.w * f);
        ((uint32_t*) dst8)[lane] = p0 | (p1 << 16);
        return;
    }
    float a = 0.0f;
    for (int d = lane; d < D; d += 32) {
        const float v = src[d];
        a += v * v;
    }
    const float nrm = sqrtf(wsum(a));
    const float f = fminf(1.0f, th / (nrm + 1e-6f)) * k_scale;
    for (int d = lane; d < D; d += 32) dst8[d] = f32_to_e4m3fn(src[d] * f);
}

__device__ __forceinline__ void rms_fp8_warp(const float* src, uint8_t* dst8, int D, float eps, float v_scale) {
    const int lane = threadIdx.x & 31;
    if (D == 128 && (((uintptr_t) src & 15) == 0) && (((uintptr_t) dst8 & 3) == 0)) {
        const float4 xv = ((const float4*) src)[lane];
        const float rs = rsqrtf(wsum(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w) / (float) D + eps) *
                         v_scale;
        const uint32_t p0 = f32x2_to_e4m3fnx2(xv.x * rs, xv.y * rs);
        const uint32_t p1 = f32x2_to_e4m3fnx2(xv.z * rs, xv.w * rs);
        ((uint32_t*) dst8)[lane] = p0 | (p1 << 16);
        return;
    }
    float a = 0.0f;
    for (int d = lane; d < D; d += 32) {
        const float v = src[d];
        a += v * v;
    }
    const float rs = rsqrtf(wsum(a) / (float) D + eps) * v_scale;
    for (int d = lane; d < D; d += 32) dst8[d] = f32_to_e4m3fn(src[d] * rs);
}

__device__ __forceinline__ void store_k_warp(const float* kp, uint16_t* kdst, int D, float qk_clip, float) {
    l2clip_warp(kp, nullptr, nullptr, kdst, D, qk_clip, 1.0f);
}
__device__ __forceinline__ void store_k_warp(const float* kp, uint8_t* kdst, int D, float qk_clip, float k_scale) {
    l2clip_fp8_warp(kp, kdst, D, qk_clip, k_scale);
}
__device__ __forceinline__ void store_v_warp(const float* vp, uint16_t* vdst, int D, float eps, float) {
    rms_f16_warp(vp, vdst, D, eps);
}
__device__ __forceinline__ void store_v_warp(const float* vp, uint8_t* vdst, int D, float eps, float v_scale) {
    rms_fp8_warp(vp, vdst, D, eps, v_scale);
}

// (IK2_KVDUMP: one position's 4-bit row, printed from inside the attention kernel - the geometry check that the codec
//  selftests cannot make, because they never run the kernel's own slot/head arithmetic)
__constant__ int c_kv4_dump_pos = -1;
// (IK2_KV4STORE: the STORE's own report for one position - its staging row index and the four bytes it wrote.  Separate
//  from the dump position because the attention dump prints thousands of lines and overruns CUDA's printf buffer.)
__constant__ int c_kv4_store_pos = -1;
// 1 warp (32 threads) per group across all q, k, v, r groups of T tokens
template <class KV>
__global__ void prep_qkv_r_impl_kernel(float* q, const float* q_clip, const float* k_in, KV* kc, const float* v_in,
                                       KV* vc, float* r, const float* r_clip, int T, int H, int KVh, int D, int d_rel,
                                       float qk_clip, float rel_clip, float eps, const int* pos, float alpha,
                                       float n_floor, int pos0, int kv_cap, float k_scale, float v_scale,
                                       const int* pos0_d, uint16_t* q16, const uint16_t* sink_w, const float* sink_x,
                                       int sink_k, float* sink_y, int q_ld = 0, int r_ld = 0, int kv4 = 0, int kv4k = 0) {
    if (pos0_d) pos0 = *pos0_d;   // (a token of a replayed graph: its position read here)
    const int gid = blockIdx.x;
    const int per_tok = 2 * H + 2 * KVh;
    if (q_ld <= 0) q_ld = H * D;   // (q's and r's rows: a token's [H][D] and [H][d_rel] unless given)
    if (r_ld <= 0) r_ld = H * d_rel;
    if (gid >= T * per_tok) {
        // (the tokens' sinks, sink_y [T][H] = sink_w [H][sink_k] . sink_x [T][sink_k] - mv_f16_kernel's sums, a
        //  launch less)
        const int i = gid - T * per_tok, t = i / H, h = i % H, lane = threadIdx.x;
        if (!sink_w || t >= T) return;
        const uint16_t* w = sink_w + (size_t) h * sink_k;
        const float* sx = sink_x + (size_t) t * sink_k;
        float a = 0.0f;
        for (int j = lane; j < sink_k; j += 32) a += h2f(w[j]) * sx[j];
        a = wsum(a);
        if (lane == 0) sink_y[(size_t) t * H + h] = a;
        return;
    }
    const int t = gid / per_tok, rem = gid % per_tok;
    const float tau = pos ? (1.0f + alpha * logf(fmaxf(1.0f, ((float) pos[t] + 1.0f) / n_floor))) : 1.0f;
    if (rem < H) {
        const int h = rem;
        float* qp = q + (size_t) t * q_ld + (size_t) h * D;
        l2clip_warp(qp, q_clip ? q_clip + (size_t) h * D : nullptr, qp, q16 ? q16 + ((size_t) t * H + h) * D : nullptr, D,
                    qk_clip, tau);
    } else if (rem < H + KVh) {
        const int kv = rem - H;
        const int slot = kv_cap > 0 ? (pos0 + t) % kv_cap : (pos0 + t);
        const float* kp = k_in + ((size_t) t * KVh + kv) * D;
        KV* kdst = kc + (kv4k ? ((size_t) t * KVh + kv) : ((size_t) slot * KVh + kv)) * D;   // (IK2_KV4: staging, per token)
        store_k_warp(kp, kdst, D, qk_clip, k_scale);
        if (kv4k && c_kv4_store_pos >= 0 && (pos0 + t) == c_kv4_store_pos && kv < 2 && threadIdx.x == 0) {
            // (IK2_KVDUMP: what the STORE just wrote and where - the decode's staging index, printed by the kernel that
            //  computed it, so "the pack read the wrong row" and "the store wrote the wrong row" are distinguishable)
            __syncwarp();
            printf("kv4store k T=%d pos0=%d t=%d kv=%d idx=%zu kcap=%d b=%02x%02x%02x%02x\n", T, pos0, t, kv,
                   (size_t) (t * KVh + kv), kv_cap, kdst[0], kdst[1], kdst[2], kdst[3]);
        }
    } else if (rem < H + 2 * KVh) {
        const int kv = rem - H - KVh;
        const int slot = kv_cap > 0 ? (pos0 + t) % kv_cap : (pos0 + t);
        KV* vdst = vc + (kv4 ? ((size_t) t * KVh + kv) : ((size_t) slot * KVh + kv)) * D;   // (IK2_KV4: staging, per token)
        const float* vp = v_in + ((size_t) t * KVh + kv) * D;
        store_v_warp(vp, vdst, D, eps, v_scale);
    } else {
        const int h = rem - H - 2 * KVh;
        float* rp = r + (size_t) t * r_ld + (size_t) h * d_rel;
        l2clip_warp(rp, r_clip ? r_clip + (size_t) h * d_rel : nullptr, rp, nullptr, d_rel, rel_clip, tau);
    }
}

__global__ void l2clip_kernel(const float* x, const float* scale, int G, int D, float th, const int* pos, float alpha,
                              float n_floor, float* y) {
    __shared__ float sh[128];
    const int row = blockIdx.x / G, g = blockIdx.x % G;
    const float* xr = x + (size_t) blockIdx.x * D;
    float* yr = y + (size_t) blockIdx.x * D;
    const float* sc = scale ? scale + (size_t) g * D : nullptr;
    float a = 0.0f;
    for (int d = threadIdx.x; d < D; d += 128) {
        const float v = xr[d] * (sc ? sc[d] : 1.0f);
        a += v * v;
    }
    const float nrm = sqrtf(bsum(a, sh));
    float f = fminf(1.0f, th / (nrm + 1e-6f));
    if (pos) f *= 1.0f + alpha * logf(fmaxf(1.0f, ((float) pos[row] + 1.0f) / n_floor));
    for (int d = threadIdx.x; d < D; d += 128) yr[d] = xr[d] * (sc ? sc[d] : 1.0f) * f;
}

constexpr int kConvFusedMaxT = 16;
constexpr int kConvTileT = 16;

// Single-launch channel-mapped conv4 for small T (T <= kConvFusedMaxT): y must not alias x.
__global__ void conv4_fused_kernel(const float* x, float* hist, const float* w, const float* dyn, int heads, int T,
                                   int C, const float* residual, float* y) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float h0 = hist[c], h1 = hist[(size_t) C + c], h2 = hist[(size_t) 2 * C + c];
    const float* wc = w + (size_t) c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    const float* dc_base = nullptr;
    int d_stride = 0;
    if (dyn) {
        const int head = c / (C / heads);
        dc_base = dyn + (size_t) head * 4;
        d_stride = heads * 4;
    }
    for (int t = 0; t < T; ++t) {
        const size_t tc = (size_t) t * C + c;
        const float x_new = x[tc];
        float a = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x_new;
        if (dc_base) {
            const float* dc = dc_base + (size_t) t * d_stride;
            a += dc[0] * x_new + dc[1] * h2 + dc[2] * h1 + dc[3] * h0;
        }
        if (residual) a += residual[tc];
        y[tc] = a;
        h0 = h1;
        h1 = h2;
        h2 = x_new;
    }
    hist[c] = h0;
    hist[(size_t) C + c] = h1;
    hist[(size_t) 2 * C + c] = h2;
}

// Channel-mapped tiled conv4 for large T (prefill): reads w and head once per tile, no hist writes.
__global__ void conv4_tiled_kernel(const float* x, const float* hist, const float* w, const float* dyn, int heads,
                                   int T, int C, const float* residual, float* y) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int t0 = blockIdx.y * kConvTileT;
    const int t1 = min(T, t0 + kConvTileT);
    auto xp_at = [&](int r) -> float { return r < 3 ? hist[(size_t) r * C + c] : x[(size_t) (r - 3) * C + c]; };
    float h0 = xp_at(t0), h1 = xp_at(t0 + 1), h2 = xp_at(t0 + 2);
    const float* wc = w + (size_t) c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    const float* dc_base = nullptr;
    int d_stride = 0;
    if (dyn) {
        const int head = c / (C / heads);
        dc_base = dyn + (size_t) head * 4;
        d_stride = heads * 4;
    }
    for (int t = t0; t < t1; ++t) {
        const size_t tc = (size_t) t * C + c;
        const float x_new = x[tc];
        float a = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x_new;
        if (dc_base) {
            const float* dc = dc_base + (size_t) t * d_stride;
            a += dc[0] * x_new + dc[1] * h2 + dc[2] * h1 + dc[3] * h0;
        }
        if (residual) a += residual[tc];
        y[tc] = a;
        h0 = h1;
        h1 = h2;
        h2 = x_new;
    }
}

__global__ void conv4_hist_kernel(const float* x, float* hist, int T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    for (int j = 0; j < 3; ++j) {   // (row T + j of xp; in place: it reads rows past the ones written)
        const int r = T + j;
        hist[(size_t) j * C + c] = r < 3 ? hist[(size_t) r * C + c] : x[(size_t) (r - 3) * C + c];
    }
}

template <int NUM_WARPS>
__device__ __forceinline__ void attn_res_warp0_softmax(float sh_red[][kResMax * 4], float sc[3][kResMax], int n, int nq,
                                                       int C, float res_eps, int lane) {
    float ss = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
    if (lane < n) {
#pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            ss += sh_red[w][lane * 4 + 0];
            d0 += sh_red[w][lane * 4 + 1];
            d1 += sh_red[w][lane * 4 + 2];
            d2 += sh_red[w][lane * 4 + 3];
        }
    }
    const float r = (lane < n) ? rsqrtf(ss / (float) C + res_eps) : 0.0f;
    const float inv_sqrt_c = rsqrtf((float) C);
    const float raw[3] = {d0 * r * inv_sqrt_c, d1 * r * inv_sqrt_c, d2 * r * inv_sqrt_c};
#pragma unroll
    for (int qi = 0; qi < 3; ++qi) {
        if (qi >= nq) break;
        const float s_i = (lane < n) ? raw[qi] : -INFINITY;
        const float m = wmax(s_i);
        const float e_i = (lane < n) ? expf(s_i - m) : 0.0f;
        const float sum = wsum(e_i);
        if (lane < n) sc[qi][lane] = (e_i / sum) * r;
    }
}

constexpr int kResGroup = 4;
template <bool FUSED_RMS, int BLOCK_THREADS>
__global__ void attn_res_vec4_kernel(ResStates st, int n, const float* q, int nq, int T, int C, float res_eps,
                                     float rms_eps, float* out, RmsOuts outs, size_t q_step, size_t o_step) {
    q += blockIdx.y * q_step, out += blockIdx.y * o_step;   // (attn_res_jobs: a job a block of the launch)
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    __shared__ float sh_red[NUM_WARPS][kResMax * 4];
    __shared__ float sc[3][kResMax];
    __shared__ float rs_rms[3];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int c4 = C >> 2, d4_0 = tid, d4_1 = tid + BLOCK_THREADS;
    float4 q0[3] = {}, q1[3] = {};
    if (d4_0 < c4) {
        q0[0] = __ldg((const float4*) q + d4_0);
        if (nq > 1) q0[1] = __ldg((const float4*) (q + C) + d4_0);
        if (nq > 2) q0[2] = __ldg((const float4*) (q + 2 * C) + d4_0);
    }
    if (d4_1 < c4) {
        q1[0] = __ldg((const float4*) q + d4_1);
        if (nq > 1) q1[1] = __ldg((const float4*) (q + C) + d4_1);
        if (nq > 2) q1[2] = __ldg((const float4*) (q + 2 * C) + d4_1);
    }
    // (kResGroup states' values asked for at once, then used in the states' order: a thread waits for a load before
    //  it issues the next one's, and a token's launch is those waits - the sums are the one-by-one loop's, bit for bit)
    const bool in0 = d4_0 < c4, in1 = d4_1 < c4;
    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i0 = 0; i0 < n; i0 += kResGroup) {
        float4 xa[kResGroup], xb[kResGroup];
#pragma unroll
        for (int j = 0; j < kResGroup; ++j) {
            const float4* x4 = (const float4*) (st.st[min(i0 + j, n - 1)] + (size_t) t * C);
            xa[j] = in0 ? __ldg(x4 + d4_0) : zero4;
            xb[j] = in1 ? __ldg(x4 + d4_1) : zero4;
        }
#pragma unroll
        for (int j = 0; j < kResGroup; ++j) {
            const int i = i0 + j;
            if (i >= n) break;
            float sum_sq = 0.0f, qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f;
            if (in0) {
                const float4 xv0 = xa[j];
                sum_sq += xv0.x * xv0.x + xv0.y * xv0.y + xv0.z * xv0.z + xv0.w * xv0.w;
                qd0 += xv0.x * q0[0].x + xv0.y * q0[0].y + xv0.z * q0[0].z + xv0.w * q0[0].w;
                if (nq > 1) qd1 += xv0.x * q0[1].x + xv0.y * q0[1].y + xv0.z * q0[1].z + xv0.w * q0[1].w;
                if (nq > 2) qd2 += xv0.x * q0[2].x + xv0.y * q0[2].y + xv0.z * q0[2].z + xv0.w * q0[2].w;
            }
            if (in1) {
                const float4 xv1 = xb[j];
                sum_sq += xv1.x * xv1.x + xv1.y * xv1.y + xv1.z * xv1.z + xv1.w * xv1.w;
                qd0 += xv1.x * q1[0].x + xv1.y * q1[0].y + xv1.z * q1[0].z + xv1.w * q1[0].w;
                if (nq > 1) qd1 += xv1.x * q1[1].x + xv1.y * q1[1].y + xv1.z * q1[1].z + xv1.w * q1[1].w;
                if (nq > 2) qd2 += xv1.x * q1[2].x + xv1.y * q1[2].y + xv1.z * q1[2].z + xv1.w * q1[2].w;
            }
            sum_sq = wsum(sum_sq);
            qd0 = wsum(qd0);
            if (nq > 1) qd1 = wsum(qd1);
            if (nq > 2) qd2 = wsum(qd2);
            if (lane == 0) {
                sh_red[warp][i * 4 + 0] = sum_sq;
                sh_red[warp][i * 4 + 1] = qd0;
                sh_red[warp][i * 4 + 2] = qd1;
                sh_red[warp][i * 4 + 3] = qd2;
            }
        }
    }
    __syncthreads();
    if (warp == 0) attn_res_warp0_softmax<NUM_WARPS>(sh_red, sc, n, nq, C, res_eps, lane);
    __syncthreads();

    float4 o0[3] = {}, o1[3] = {};
    for (int i0 = 0; i0 < n; i0 += kResGroup) {
        float4 xa[kResGroup], xb[kResGroup];
#pragma unroll
        for (int j = 0; j < kResGroup; ++j) {
            const float4* x4 = (const float4*) (st.st[min(i0 + j, n - 1)] + (size_t) t * C);
            xa[j] = in0 ? __ldg(x4 + d4_0) : zero4;
            xb[j] = in1 ? __ldg(x4 + d4_1) : zero4;
        }
#pragma unroll
        for (int j = 0; j < kResGroup; ++j) {
            const int i = i0 + j;
            if (i >= n) break;
#pragma unroll
            for (int qi = 0; qi < 3; ++qi) {
                if (qi >= nq) break;
                const float w_qi = sc[qi][i];
                if (in0) {
                    o0[qi].x += w_qi * xa[j].x;
                    o0[qi].y += w_qi * xa[j].y;
                    o0[qi].z += w_qi * xa[j].z;
                    o0[qi].w += w_qi * xa[j].w;
                }
                if (in1) {
                    o1[qi].x += w_qi * xb[j].x;
                    o1[qi].y += w_qi * xb[j].y;
                    o1[qi].z += w_qi * xb[j].z;
                    o1[qi].w += w_qi * xb[j].w;
                }
            }
        }
    }
    if constexpr (!FUSED_RMS) {
#pragma unroll
        for (int qi = 0; qi < 3; ++qi) {
            if (qi >= nq) break;
            float4* y4 = (float4*) (out + ((size_t) qi * T + t) * C);
            if (d4_0 < c4) y4[d4_0] = o0[qi];
            if (d4_1 < c4) y4[d4_1] = o1[qi];
        }
    } else {
#pragma unroll
        for (int qi = 0; qi < 3; ++qi) {
            if (qi >= nq) break;
            float sq = 0.0f;
            if (d4_0 < c4) sq += o0[qi].x * o0[qi].x + o0[qi].y * o0[qi].y + o0[qi].z * o0[qi].z + o0[qi].w * o0[qi].w;
            if (d4_1 < c4) sq += o1[qi].x * o1[qi].x + o1[qi].y * o1[qi].y + o1[qi].z * o1[qi].z + o1[qi].w * o1[qi].w;
            sq = wsum(sq);
            if (lane == 0) sh_red[warp][qi] = sq;
        }
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int qi = 0; qi < 3; ++qi) {
                if (qi >= nq) break;
                float s_tot = (lane < NUM_WARPS) ? sh_red[lane][qi] : 0.0f;
                s_tot = wsum(s_tot);
                if (lane == 0) rs_rms[qi] = rsqrtf(s_tot / (float) C + rms_eps);
            }
        }
        __syncthreads();
#pragma unroll
        for (int qi = 0; qi < 3; ++qi) {
            if (qi >= nq) break;
            const float rs = rs_rms[qi];
            const float4* w4 = (const float4*) outs.w[qi];
            float4* y32_4 = (float4*) (outs.y32[qi] ? outs.y32[qi] + (size_t) t * C : nullptr);
            uint2* y16_4 = (uint2*) (outs.y16[qi] ? outs.y16[qi] + (size_t) t * C : nullptr);
            if (d4_0 < c4) {
                const float4 ww = w4 ? __ldg(w4 + d4_0) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                const float r0 = o0[qi].x * rs * ww.x, r1 = o0[qi].y * rs * ww.y;
                const float r2 = o0[qi].z * rs * ww.z, r3 = o0[qi].w * rs * ww.w;
                if (y32_4) y32_4[d4_0] = make_float4(r0, r1, r2, r3);
                if (y16_4) y16_4[d4_0] = make_uint2(f2_to_u32(r0, r1), f2_to_u32(r2, r3));
            }
            if (d4_1 < c4) {
                const float4 ww = w4 ? __ldg(w4 + d4_1) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                const float r0 = o1[qi].x * rs * ww.x, r1 = o1[qi].y * rs * ww.y;
                const float r2 = o1[qi].z * rs * ww.z, r3 = o1[qi].w * rs * ww.w;
                if (y32_4) y32_4[d4_1] = make_float4(r0, r1, r2, r3);
                if (y16_4) y16_4[d4_1] = make_uint2(f2_to_u32(r0, r1), f2_to_u32(r2, r3));
            }
        }
    }
}

template <bool FUSED_RMS>
__global__ void attn_res_scalar_kernel(ResStates st, int n, const float* q, int nq, int T, int C, float res_eps,
                                       float rms_eps, float* out, RmsOuts outs, size_t q_step, size_t o_step) {
    q += blockIdx.y * q_step, out += blockIdx.y * o_step;
    constexpr int NUM_WARPS = kBlk / 32;
    __shared__ float sh_red[NUM_WARPS][kResMax * 4];
    __shared__ float sc[3][kResMax];
    __shared__ float rs_rms[3];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = 0; i < n; ++i) {
        const float* x = st.st[i] + (size_t) t * C;
        float sum_sq = 0.0f, qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f;
        for (int d = tid; d < C; d += kBlk) {
            const float xv = x[d];
            sum_sq += xv * xv;
            qd0 += xv * q[d];
            if (nq > 1) qd1 += xv * q[C + d];
            if (nq > 2) qd2 += xv * q[2 * C + d];
        }
        sum_sq = wsum(sum_sq);
        qd0 = wsum(qd0);
        if (nq > 1) qd1 = wsum(qd1);
        if (nq > 2) qd2 = wsum(qd2);
        if (lane == 0) {
            sh_red[warp][i * 4 + 0] = sum_sq;
            sh_red[warp][i * 4 + 1] = qd0;
            sh_red[warp][i * 4 + 2] = qd1;
            sh_red[warp][i * 4 + 3] = qd2;
        }
    }
    __syncthreads();
    if (warp == 0) attn_res_warp0_softmax<NUM_WARPS>(sh_red, sc, n, nq, C, res_eps, lane);
    __syncthreads();
    if constexpr (!FUSED_RMS) {
        for (int qi = 0; qi < nq; ++qi) {
            float* o = out + ((size_t) qi * T + t) * C;
            for (int d = tid; d < C; d += kBlk) {
                float a = 0.0f;
                for (int i = 0; i < n; ++i) a += sc[qi][i] * st.st[i][(size_t) t * C + d];
                o[d] = a;
            }
        }
    } else {
        for (int qi = 0; qi < nq; ++qi) {
            float sq = 0.0f;
            for (int d = tid; d < C; d += kBlk) {
                float a = 0.0f;
                for (int i = 0; i < n; ++i) a += sc[qi][i] * st.st[i][(size_t) t * C + d];
                sq += a * a;
            }
            sq = wsum(sq);
            if (lane == 0) sh_red[warp][qi] = sq;
        }
        __syncthreads();
        if (warp == 0) {
            for (int qi = 0; qi < nq; ++qi) {
                float s_tot = (lane < NUM_WARPS) ? sh_red[lane][qi] : 0.0f;
                s_tot = wsum(s_tot);
                if (lane == 0) rs_rms[qi] = rsqrtf(s_tot / (float) C + rms_eps);
            }
        }
        __syncthreads();
        for (int qi = 0; qi < nq; ++qi) {
            const float rs = rs_rms[qi];
            const float* wq = outs.w[qi];
            uint16_t* y16 = outs.y16[qi] ? outs.y16[qi] + (size_t) t * C : nullptr;
            float* y32 = outs.y32[qi] ? outs.y32[qi] + (size_t) t * C : nullptr;
            for (int d = tid; d < C; d += kBlk) {
                float a = 0.0f;
                for (int i = 0; i < n; ++i) a += sc[qi][i] * st.st[i][(size_t) t * C + d];
                const float r = a * rs * (wq ? wq[d] : 1.0f);
                if (y32) y32[d] = r;
                if (y16) y16[d] = f2h(r);
            }
        }
    }
}

__global__ void attn_probs_kernel(float* lg, int nk, int qpos0, int kpos0, float qk_scale, const float* r, int r_ld,
                                  int d_rel, const float* proj, int extent, int window, const float* sink,
                                  int sink_ld) {
    __shared__ float sh[kBlk];
    const int i = blockIdx.x;
    float* row = lg + (size_t) i * nk;
    const float* ri = r + (size_t) i * r_ld;
    const int qp = qpos0 + i;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < nk; j += kBlk) {
        const int dist = qp - (kpos0 + j);
        float l = -INFINITY;
        if (dist >= 0 && dist < window) {
            l = row[j] * qk_scale;
            if (dist < extent) {
                const float* p = proj + (size_t) dist * d_rel;
                float b = 0.0f;
                for (int e = 0; e < d_rel; ++e) b += ri[e] * p[e];
                l += b;
            }
        }
        row[j] = l;
        mx = fmaxf(mx, l);
    }
    const float sk = sink[(size_t) i * sink_ld];
    const float m = fmaxf(bmax(mx, sh), sk);
    float a = 0.0f;
    for (int j = threadIdx.x; j < nk; j += kBlk) {
        const float e = expf(row[j] - m);   // (a masked key: exp(-inf) = 0)
        row[j] = e;
        a += e;
    }
    const float inv = 1.0f / (bsum(a, sh) + expf(sk - m));
    for (int j = threadIdx.x; j < nk; j += kBlk) row[j] *= inv;
}

// (IK2_SCFP16: the stored score - FP32 as it always was, or FP16 when the buffer is halved.  The kernels' own arithmetic
//  is FP32 either way: the load is the only thing that knows.)
__device__ __forceinline__ float sc_load(const float* p) { return __ldg(p); }
__device__ __forceinline__ float sc_load(const uint16_t* p) { return h2f(__ldg(p)); }

template <class SC>
__global__ void attn_probs_f16_kernel(const SC* lg, uint16_t* out16, int H, int Tq, int nk, int qpos0, int kpos0,
                                      float qk_scale, const float* r, int d_rel, const float* proj, int extent,
                                      int window, const float* sink) {
    __shared__ float sh[kBlk];
    __shared__ float rs[64];
    const int i = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const SC* row = lg + ((size_t) h * Tq + i) * nk;
    uint16_t* row_out = out16 + ((size_t) h * Tq + i) * nk;
    const float* ri_g = r + ((size_t) i * H + h) * d_rel;
    if (d_rel <= 64) {
        for (int e = tid; e < d_rel; e += kBlk) rs[e] = ri_g[e];
        __syncthreads();
    }
    const int qp = qpos0 + i;
    const int j_lo = min(nk, max(0, qp - kpos0 - window + 1));
    const int j_hi = max(j_lo, min(nk, qp - kpos0 + 1));
    float mx = -INFINITY, sum = 0.0f;
    for (int j = j_lo + tid; j < j_hi; j += kBlk) {
        const int dist = qp - (kpos0 + j);
        float l = sc_load(row + j) * qk_scale;
        if (dist < extent) {
            const float* p = proj + (size_t) dist * d_rel;
            float b = 0.0f;
            for (int e = 0; e < d_rel; ++e) b += (e < 64 ? rs[e] : ri_g[e]) * __ldg(p + e);
            l += b;
        }
        if (l > mx) {
            sum = (mx == -INFINITY ? 0.0f : sum * expf(mx - l)) + 1.0f;
            mx = l;
        } else {
            sum += expf(l - mx);
        }
    }
    const float sk = sink[(size_t) i * H + h];
    const float m = fmaxf(bmax(mx, sh), sk);
    const float s_scaled = (mx == -INFINITY) ? 0.0f : sum * expf(mx - m);
    const float inv = 1.0f / (bsum(s_scaled, sh) + expf(sk - m));
    for (int j = tid; j < j_lo; j += kBlk) row_out[j] = 0;
    for (int j = j_lo + tid; j < j_hi; j += kBlk) {
        const int dist = qp - (kpos0 + j);
        float l = sc_load(row + j) * qk_scale;
        if (dist < extent) {
            const float* p = proj + (size_t) dist * d_rel;
            float b = 0.0f;
            for (int e = 0; e < d_rel; ++e) b += (e < 64 ? rs[e] : ri_g[e]) * __ldg(p + e);
            l += b;
        }
        row_out[j] = f2h(expf(l - m) * inv);
    }
    for (int j = j_hi + tid; j < nk; j += kBlk) row_out[j] = 0;
}

// attn_probs_f16 with the relative bias already in a table: bias [Tq * H rows][extent] (row i * H + h, column the
// distance), so an element costs a load instead of a d_rel-long dot product (done twice) - the prefill's hot kernel.
template <class SC>
__global__ void attn_probs_bias_f16_kernel(const SC* lg, uint16_t* out16, int H, int Tq, int nk, int qpos0,
                                           int kpos0, float qk_scale, const float* bias, int extent, int window,
                                           const float* sink) {
    __shared__ float sh[kBlk];
    const int i = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const SC* row = lg + ((size_t) h * Tq + i) * nk;
    uint16_t* row_out = out16 + ((size_t) h * Tq + i) * nk;
    const float* brow = bias + ((size_t) i * H + h) * extent;
    const int qp = qpos0 + i;
    const int j_lo = min(nk, max(0, qp - kpos0 - window + 1));
    const int j_hi = max(j_lo, min(nk, qp - kpos0 + 1));
    const int j_b = max(j_lo, qp - kpos0 - extent + 1);   // from here on the distance is < extent
    float mx = -INFINITY, sum = 0.0f;
    for (int j = j_lo + tid; j < j_hi; j += kBlk) {
        float l = sc_load(row + j) * qk_scale;
        if (j >= j_b) l += __ldg(brow + (qp - kpos0 - j));
        if (l > mx) {
            sum = (mx == -INFINITY ? 0.0f : sum * __expf(mx - l)) + 1.0f;
            mx = l;
        } else {
            sum += __expf(l - mx);
        }
    }
    const float sk = sink[(size_t) i * H + h];
    const float m = fmaxf(bmax(mx, sh), sk);
    const float s_scaled = (mx == -INFINITY) ? 0.0f : sum * __expf(mx - m);
    const float inv = 1.0f / (bsum(s_scaled, sh) + __expf(sk - m));
    for (int j = tid; j < j_lo; j += kBlk) row_out[j] = 0;
    for (int j = j_lo + tid; j < j_hi; j += kBlk) {
        float l = sc_load(row + j) * qk_scale;
        if (j >= j_b) l += __ldg(brow + (qp - kpos0 - j));
        row_out[j] = f2h(__expf(l - m) * inv);
    }
    for (int j = j_hi + tid; j < nk; j += kBlk) row_out[j] = 0;
}

// Prefill attention in one pass (FlashAttention-2 style, tensor cores via mma.sync m16n8k16, FP16 in / F32
// accumulate): the logits never leave registers.  A block: 64 queries (4 warps x 16) of one head against one split of
// its keys, in tiles of 64; the online softmax in the log2 domain.  Each split writes its unnormalised output and its
// (max, sum); attn_flash_combine merges the splits and the sink.  The relative bias from the table [Tq * H][extent].
constexpr int kFaBN = 64, kFaD = 128, kFaLd = kFaD + 8;   // (row pad: conflict-free fragments/ldmatrix)
constexpr float kLog2e = 1.4426950408889634f;

#if defined(STRATA_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700)
// AMD (and Pascal and older, which has no tensor cores at all: sm_61's tensor-core path is mma884's emulation below,
// and these are what any kernel that still asks for m16n8k16 takes there): no mma.sync / ldmatrix / cp.async.  These keep their CUDA fragment layouts exactly (a lane's registers hold the
// same elements), so every kernel written for them runs as it is: the m16n8k16 product from the A rows and B columns
// gathered by shuffles (each product of two FP16 is exact in FP32; the sums in a fixed order, the same every run), an
// ldmatrix from the row addresses of the lanes that give them, a cp.async as a plain copy (the kernels wait for a
// copy before they read its buffer and never write one that is still read).  The hot paths have RDNA kernels of
// their own (ik2_rdna.inc); these are what every other path takes.
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int j = 0; j < 4; ++j) {   // (lane 4 g + j holds row g's / g + 8's k 2 j, 2 j + 1 and 2 j + 8, 2 j + 9)
        const float2 ra0 = u32_to_f2(__shfl_sync(0xffffffffu, a[0], 4 * g + j));
        const float2 ra1 = u32_to_f2(__shfl_sync(0xffffffffu, a[1], 4 * g + j));
        const float2 ra2 = u32_to_f2(__shfl_sync(0xffffffffu, a[2], 4 * g + j));
        const float2 ra3 = u32_to_f2(__shfl_sync(0xffffffffu, a[3], 4 * g + j));
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {   // (column 2 t + cc: lane 4 (2 t + cc) + j's b0 / b1)
            const int sb = 4 * (2 * t + cc) + j;
            const float2 rb0 = u32_to_f2(__shfl_sync(0xffffffffu, b0, sb));
            const float2 rb1 = u32_to_f2(__shfl_sync(0xffffffffu, b1, sb));
            c[cc] = fmaf(ra2.y, rb1.y, fmaf(ra2.x, rb1.x, fmaf(ra0.y, rb0.y, fmaf(ra0.x, rb0.x, c[cc]))));
            c[2 + cc] = fmaf(ra3.y, rb1.y, fmaf(ra3.x, rb1.x, fmaf(ra1.y, rb0.y, fmaf(ra1.x, rb0.x, c[2 + cc]))));
        }
    }
}
// (an LDS pointer's generic address: the aperture's high half, the same for every lane of a block, + the offset)
__device__ __forceinline__ const uint8_t* ldsm_row(const void* p, int src) {
    const uintptr_t u = (uintptr_t) p;
    const uint32_t lo = __shfl_sync(0xffffffffu, (uint32_t) u, src);
    return (const uint8_t*) ((u & ~(uintptr_t) 0xFFFFFFFFu) | lo);
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    const int lane = threadIdx.x & 31, rr = 2 * (lane & 3), cb = 2 * (lane >> 2);
    uint32_t r[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint16_t lo = *(const uint16_t*) (ldsm_row(p, 8 * i + rr) + cb);
        const uint16_t hi = *(const uint16_t*) (ldsm_row(p, 8 * i + rr + 1) + cb);
        r[i] = (uint32_t) lo | ((uint32_t) hi << 16);
    }
    r0 = r[0], r1 = r[1], r2 = r[2], r3 = r[3];
}
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    const int lane = threadIdx.x & 31;
    uint32_t r[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) r[i] = *(const uint32_t*) (ldsm_row(p, 8 * i + (lane >> 2)) + 4 * (lane & 3));
    r0 = r[0], r1 = r[1], r2 = r[2], r3 = r[3];
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
    *(uint4*) dst = valid ? *(const uint4*) src : make_uint4(0u, 0u, 0u, 0u);
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src, bool valid) {
    *(uint32_t*) dst = valid ? *(const uint32_t*) src : 0u;
}
__device__ __forceinline__ void cp_async_commit() {}
template <int N>
__device__ __forceinline__ void cp_async_wait() {}
#else
// The tensor-core helpers per architecture (docs/INKLING2.md 8): Ampere on as they were; Turing (sm_75) has mma.sync
// m16n8k8 and ldmatrix but not m16n8k16 or cp.async - m16n8k16 is two m16n8k8 there (the same fragments, k 0..7 then
// 8..15) and a cp.async a plain copy (the kernels that keep copies in flight, the prompt's fused attention, are not
// launched on Turing); Volta (sm_70) has neither - its own kernels (mma.m8n8k4, mma884 below), these never launched
// there (a launch anyway traps).
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(dst);
    const int n = valid ? 16 : 0;   // (0: the 16 bytes zero-filled)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(a), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src, bool valid) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(dst);
    const int n = valid ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(a), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
#elif __CUDA_ARCH__ >= 750
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
    *(uint4*) dst = valid ? *(const uint4*) src : make_uint4(0u, 0u, 0u, 0u);
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src, bool valid) {
    *(uint32_t*) dst = valid ? *(const uint32_t*) src : 0u;
}
__device__ __forceinline__ void cp_async_commit() {}
template <int N>
__device__ __forceinline__ void cp_async_wait() {}
#else
__device__ __forceinline__ void mma16816(float*, const uint32_t*, uint32_t, uint32_t) { __trap(); }
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void*) {
    r0 = r1 = r2 = r3 = 0u;
    __trap();
}
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void*) {
    r0 = r1 = r2 = r3 = 0u;
    __trap();
}
__device__ __forceinline__ void cp_async16(void*, const void*, bool) { __trap(); }
__device__ __forceinline__ void cp_async4(void*, const void*, bool) { __trap(); }
__device__ __forceinline__ void cp_async_commit() {}
template <int N>
__device__ __forceinline__ void cp_async_wait() {}
#endif
#endif   // STRATA_USE_HIP
// Volta's tensor cores (sm_70, and as an instruction every newer NVIDIA GPU has): mma.m8n8k4 - each quad pair of a
// warp (lanes 4 q .. 4 q + 3 and 4 q + 16 .. 4 q + 19) its own D [8][8] += A [8][4] B [4][8], FP16 in, F32 sums.
// Lane (j = lane & 3, hi = lane >> 4): c[i] is D [(j & 1) + 2 ((i >> 1) & 1) + 4 hi][(i & 1) + 2 (j >> 1) + 4 (i >> 2)];
// mma884 (A row-major): the lane's A row j + 4 hi, k 0 .. 3 (two FP16 a register), B's column j + 4 hi likewise;
// mma884_cc (A column-major): the lane's A values are rows 4 hi .. 4 hi + 3 of column (k) j.  (Checked on a V100.)
__device__ __forceinline__ void mma884(float* c, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__)
    // Pascal and older: the same D [8][8] += A [8][4] B [4][8] a quad pair from the lanes' registers, by shuffles (each
    // product of two FP16 is exact in FP32; the sums in a fixed order, the same every run).  The layout is the one the
    // comment above documents.  This lane's two A rows are held by the lane (j' = r, same hi, same quad pair) and its
    // four B columns by the lane (hi' = c >> 2, j' = c & 3, same quad pair).
    const uint32_t m = 0xffffffffu;
    const int lane = threadIdx.x & 31, j = lane & 3, hi = lane >> 4, q = (lane >> 2) & 3;
    float2 a[2][2];   // (this lane's rows (j & 1) + 4 hi and + 2: k 0, 1 and 2, 3)
#pragma unroll
    for (int i2 = 0; i2 < 2; ++i2) {
        const int sl = (hi << 4) | (q << 2) | ((j & 1) + 2 * i2);
        a[i2][0] = u32_to_f2(__shfl_sync(m, a0, sl));
        a[i2][1] = u32_to_f2(__shfl_sync(m, a1, sl));
    }
    float2 b[4][2];   // (the columns (i & 1) + 2 (j >> 1) + 4 (i >> 2), i = 0 .. 3: k 0, 1 and 2, 3)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int sl = (((i >> 1) & 1) << 4) | (q << 2) | ((i & 1) + 2 * (j >> 1));
        b[i][0] = u32_to_f2(__shfl_sync(m, b0, sl));
        b[i][1] = u32_to_f2(__shfl_sync(m, b1, sl));
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = (i >> 1) & 1, bc = (i & 1) + 2 * ((i >> 2) & 1);
        c[i] = fmaf(a[r][1].y, b[bc][1].y,
                    fmaf(a[r][1].x, b[bc][1].x, fmaf(a[r][0].y, b[bc][0].y, fmaf(a[r][0].x, b[bc][0].x, c[i]))));
    }
#else
    __trap();
#endif
}
__device__ __forceinline__ void mma884_cc(float* c, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("mma.sync.aligned.m8n8k4.col.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__)
    // (Pascal: A column-major - this lane's values are rows 4 hi .. 4 hi + 3 of column j, so its quad pair's A [8][4]
    //  comes from the four lanes j' = 0 .. 3 with the same hi, as the row-major form's does its two rows)
    const uint32_t m = 0xffffffffu;
    const int lane = threadIdx.x & 31, j = lane & 3, hi = lane >> 4, q = (lane >> 2) & 3;
    float aa[4][4];   // (the rows 4 hi + 0 .. 3, each k 0 .. 3)
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        const int sl = (hi << 4) | (q << 2) | kk;
        const float2 s0 = u32_to_f2(__shfl_sync(m, a0, sl)), s1 = u32_to_f2(__shfl_sync(m, a1, sl));
        aa[0][kk] = s0.x, aa[1][kk] = s0.y, aa[2][kk] = s1.x, aa[3][kk] = s1.y;
    }
    float2 b[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int sl = (((i >> 1) & 1) << 4) | (q << 2) | ((i & 1) + 2 * (j >> 1));
        b[i][0] = u32_to_f2(__shfl_sync(m, b0, sl));
        b[i][1] = u32_to_f2(__shfl_sync(m, b1, sl));
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = (j & 1) + 2 * ((i >> 1) & 1), bc = (i & 1) + 2 * ((i >> 2) & 1);
        c[i] = fmaf(aa[r][3], b[bc][1].y,
                    fmaf(aa[r][2], b[bc][1].x, fmaf(aa[r][1], b[bc][0].y, fmaf(aa[r][0], b[bc][0].x, c[i]))));
    }
#else
    __trap();
#endif
}

// one 64-key tile of K and V (rows kt .. kt+63; rows at or past k_end zero-filled) into smem, NT threads
template <int NT>
__device__ __forceinline__ void fa_load_tile(uint16_t* Ks, uint16_t* Vs, const uint16_t* kc, const uint16_t* vc,
                                             int kv_cap, int KD, int g, int kt, int k_end, int tid) {
#pragma unroll
    for (int it = 0; it < (kFaBN * kFaD / 8) / NT; ++it) {
        const int c = it * NT + tid, row = c >> 4, col = (c & 15) * 8;
        const int kp = kt + row;
        const bool ok = kp < k_end;
        const int pr = ok ? (kv_cap > 0 ? kp % kv_cap : kp) : 0;
        const size_t off = (size_t) pr * KD + (size_t) g * kFaD + col;
        cp_async16(Ks + row * kFaLd + col, kc + off, ok);
        cp_async16(Vs + row * kFaLd + col, vc + off, ok);
    }
}

// ... from an FP8 (E4M3) cache: the tile's bytes are copied as they are (cp.async, a tile ahead, as the FP16 tile)
// and turned into FP16 in shared memory once they have arrived.  (Turning them as they were loaded had every load
// wait for its bytes - a branch between it and the next - and the kernel ran at a sixth of the memory's speed.)
constexpr int kFaRaw = 2 * kFaBN * kFaD;   // the bytes of a tile: K's [kFaBN][kFaD], then V's
template <int NT>
__device__ __forceinline__ void fa_load_tile_raw(uint8_t* Rs, const uint8_t* kc, const uint8_t* vc, int kv_cap, int KD,
                                                 int g, int kt, int k_end, int tid) {
#pragma unroll
    for (int it = 0; it < (kFaBN * kFaD / 16) / NT; ++it) {
        const int c = it * NT + tid, row = c >> 3, col = (c & 7) * 16;
        const int kp = kt + row;
        const bool ok = kp < k_end;
        const int pr = ok ? (kv_cap > 0 ? kp % kv_cap : kp) : 0;
        const size_t off = (size_t) pr * KD + (size_t) g * kFaD + col;
        cp_async16(Rs + row * kFaD + col, kc + off, ok);
        cp_async16(Rs + kFaBN * kFaD + row * kFaD + col, vc + off, ok);
    }
}
// four E4M3 values as FP16: lo the first two (two halves a register), hi the other two.  A value is sign, 4 bits
// of exponent, 3 of mantissa, and as FP16 its magnitude is (mag << 7) + 0x2000: with a value the high byte of its
// half (x = sign 2^15 + mag 2^8) the FP16 is x - mag 2^7 + 0x2000.  A subnormal (exponent 0: under 1/64) is that
// less an amount by its mantissa, looked up for the four at once (a byte permutation) - no branch, the same cost
// whatever the values.  (0x7F, the NaN, comes out finite: f32_to_e4m3fn saturates, a cache has none.)
__device__ __forceinline__ void e4m3x4_h4(uint32_t w, uint32_t& lo, uint32_t& hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    lo = e4m3fnx2_to_h2_u32((uint16_t) w), hi = e4m3fnx2_to_h2_u32((uint16_t) (w >> 16));
#else
    const uint32_t t = w & 0x78787878u;
    uint32_t z = (t - 0x01010101u) & ~t & 0x80808080u;   // 0x80 a byte whose exponent is 0 ...
    z -= z >> 7;                                         // ... 0x7F there
    const uint32_t v = w & 0x07070707u, u = v | (v >> 4);
    // (the normal formula - the subnormal's FP16) / 0x80 by the mantissa: 64, 17, 10, 7, 4, 3, 2, 1
    const uint32_t dd = __byte_perm(0x070A1140u, 0x01020304u, __byte_perm(u, 0u, 0x4420u)) & z;
    const uint32_t x0 = __byte_perm(w, 0u, 0x1404u), x1 = __byte_perm(w, 0u, 0x3424u);
    const uint32_t y0 = __byte_perm(dd, 0u, 0x1404u), y1 = __byte_perm(dd, 0u, 0x3424u);
    lo = x0 - (((x0 & 0x7F007F00u) + y0) >> 1) + 0x20002000u;
    hi = x1 - (((x1 & 0x7F007F00u) + y1) >> 1) + 0x20002000u;
#endif
}
__device__ __forceinline__ uint4 e4m3x8_h8(uint2 p) {
    uint4 h;
    e4m3x4_h4(p.x, h.x, h.y);
    e4m3x4_h4(p.y, h.z, h.w);
    return h;
}
// the FP16 tile (Ks, Vs: [kFaBN][kFaLd]) of the bytes Rs, NT threads
template <int NT>
__device__ __forceinline__ void fa_tile_from_raw(uint16_t* Ks, uint16_t* Vs, const uint8_t* Rs, int tid) {
#pragma unroll
    for (int it = 0; it < (kFaBN * kFaD / 8) / NT; ++it) {
        const int c = it * NT + tid, row = c >> 4, col = (c & 15) * 8;
        const uint2 k8 = *(const uint2*) (Rs + row * kFaD + col);
        const uint2 v8 = *(const uint2*) (Rs + kFaBN * kFaD + row * kFaD + col);
        *(uint4*) (Ks + row * kFaLd + col) = e4m3x8_h8(k8);
        *(uint4*) (Vs + row * kFaLd + col) = e4m3x8_h8(v8);
    }
}

// The relative bias: a tile within the extent of a warp's queries has the warp copy its 16 rows x 64 distances of the
// table into shared memory (cp.async, coalesced, issued before the tile's Q K^T) - loading it element by element at
// the softmax cost ~3x the whole kernel in the sliding layers (every tile there is within the extent).
constexpr int kFaBld = 72;   // (a bias row in shared memory; 72: 2-way bank conflicts at most for the float2 reads)
constexpr int kFaNW = 4;     // warps a block (8: the same speed in a test, and past sm_89/sm_120's shared memory)
constexpr int kFaSmem = 4 * kFaBN * kFaLd * (int) sizeof(uint16_t) + kFaNW * 16 * kFaBld * (int) sizeof(float);
// Hopper (sm_90a) warpgroup MMA: the four warps of a 128-thread block as one warpgroup, 64 rows.
// D[64 x 64] (+)= A[64 x 16] (registers, the mma.m16n8k16 A fragments of each warp's 16 rows) x B (smem
// descriptor; tnsp: B stored N-major), F16 in, F32 accumulate; d[j * 4 + i] as mma's C fragment of n8 block j
template <int TNSP>
__device__ __forceinline__ void wgmma_m64n64k16_rs(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
        "{%32, %33, %34, %35}, %36, p, 1, 1, %38;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d), "n"(TNSP));
#else
    __trap();
#endif
}

// D[64 x 128] (+)= A[64 x 16] (registers, the mma.m16n8k16 A fragments of each warp's 16 rows) x B (smem
// descriptor; tnsp: B stored N-major), F16 in, F32 accumulate; d[j * 4 + i] as mma's C fragment of n8 block j
template <int TNSP>
__device__ __forceinline__ void wgmma_m64n128k16_rs(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, "
        "{%64, %65, %66, %67}, %68, p, 1, 1, %70;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d), "n"(TNSP));
#else
    __trap();
#endif
}

__device__ __forceinline__ void wg_fence() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_wait0() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#endif
}
// (keeps the compiler from moving an accumulator's use across the asynchronous MMA's issue or wait)
#ifdef STRATA_USE_HIP
__device__ __forceinline__ void wg_fence_operand(float&) {}   // (AMD: the warpgroup kernel is never built)
#else
__device__ __forceinline__ void wg_fence_operand(float& r) { asm volatile("" : "+f"(r)::"memory"); }
#endif
__device__ __forceinline__ void fence_proxy_async() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}
// shared-memory matrix descriptor with the 128-byte swizzle: start, leading / stride byte offsets
__device__ __forceinline__ uint64_t wg_desc(const void* p, uint32_t lbo, uint32_t sbo) {
#ifdef STRATA_USE_HIP
    const uint32_t a = (uint32_t) (uintptr_t) p;   // (AMD: never used - the warpgroup kernel is Hopper's)
#else
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(p);
#endif
    return (uint64_t) ((a & 0x3FFFF) >> 4) | ((uint64_t) ((lbo & 0x3FFFF) >> 4) << 16) |
           ((uint64_t) ((sbo & 0x3FFFF) >> 4) << 32) | ((uint64_t) 1 << 62);
}
// A 64 x 128 tile (rows: keys, columns: dims), 1024-byte aligned, in the 128-byte-swizzle layout: two atoms of
// 64 rows x 64 columns (128 bytes a row), the 16-byte chunks of row r XOR-permuted by r % 8. K is then B K-major
// (SBO 1024 B between 8-row groups; a k-step 32 bytes further in the atom), V B MN-major (transposed: LBO 8192 B
// between the atoms along the dims, SBO 1024 B between 8-key groups).
constexpr int kWgTile = kFaBN * kFaD;   // halves a tile
__device__ __forceinline__ int wg_tile_off(int r, int c) {
    return (c >> 6) * (kFaBN * 64) + r * 64 + ((((c >> 3) & 7) ^ (r & 7)) << 3);
}
template <int NT>
__device__ __forceinline__ void fa_load_tile_wg(uint16_t* Ks, uint16_t* Vs, const uint16_t* kc, const uint16_t* vc,
                                                int kv_cap, int KD, int g, int kt, int k_end, int tid) {
#pragma unroll
    for (int it = 0; it < (kFaBN * kFaD / 8) / NT; ++it) {
        const int c = it * NT + tid, row = c >> 4, col = (c & 15) * 8;
        const int kp = kt + row;
        const bool ok = kp < k_end;
        const int pr = ok ? (kv_cap > 0 ? kp % kv_cap : kp) : 0;
        const size_t off = (size_t) pr * KD + (size_t) g * kFaD + col;
        cp_async16(Ks + wg_tile_off(row, col), kc + off, ok);
        cp_async16(Vs + wg_tile_off(row, col), vc + off, ok);
    }
}

template <int NW, bool WG, class KVT = uint16_t>   // (KVT: the cache's values, FP16 or FP8 - an FP8 tile's bytes are
__global__ void __launch_bounds__(NW * 32, 2)        //  made FP16 in shared memory; the warpgroup path is FP16's)
attn_flash_f16_kernel(const uint16_t* __restrict__ q16, int q_ld, const KVT* __restrict__ kc,
                      const KVT* __restrict__ vc, int kv_cap, int H, int KV, int Tq, int qpos0, float qk_scale,
                      const float* __restrict__ bias, int extent, int window, int n_split, float* __restrict__ o_part,
                      float2* __restrict__ ml_part) {
    extern __shared__ __align__(16) uint16_t fa_sm[];
    constexpr bool F8 = sizeof(KVT) == 1;        // (FP8: one FP16 tile, and the bytes of two [2][kFaRaw] after it)
    uint16_t* Ks = fa_sm;                        // [2][kFaBN][kFaLd]
    uint16_t* Vs = fa_sm + (F8 ? 1 : 2) * kFaBN * kFaLd;   // [2][kFaBN][kFaLd]
    uint8_t* Rs = (uint8_t*) (fa_sm + 2 * kFaBN * kFaLd);
    constexpr int kTileLd = WG ? kWgTile : F8 ? 0 : kFaBN * kFaLd;   // (halves from one buffer to the other)
    float* Bw = (float*) (fa_sm + 4 * kFaBN * kFaLd) + (threadIdx.x >> 5) * 16 * kFaBld;   // this warp's [16][kFaBld]
    if constexpr (WG) {   // [2][kWgTile] each, 1024-byte aligned (the swizzle's atoms), inside the same 68 KB
        uint16_t* a = (uint16_t*) (((uintptr_t) fa_sm + 1023) & ~(uintptr_t) 1023);
        Ks = a, Vs = a + 2 * kWgTile;
    }
    constexpr int kFaBM = 16 * NW;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, tq = lane & 3;
    const int h = blockIdx.y, split = blockIdx.z, g = h / (H / KV), KD = KV * kFaD;
    const int i0 = blockIdx.x * kFaBM;                     // the block's first query (index in the launch)
    const int i_last = min(Tq, i0 + kFaBM) - 1;
    // the block's keys: [k_lo, k_hi), cut into tiles; this split's tiles [t0, t1)
    const int k_hi = qpos0 + i_last + 1;
    const int k_lo = max(0, qpos0 + i0 - window + 1);
    const int n_tiles = (k_hi - k_lo + kFaBN - 1) / kFaBN;
    const int per = (n_tiles + n_split - 1) / n_split;
    const int t0 = min(n_tiles, split * per), t1 = min(n_tiles, t0 + per);

    // this warp's 16 queries: rows r0 = gr, r1 = gr + 8
    const int wi = i0 + warp * 16;
    const int ia = wi + gr, ib = wi + gr + 8;
    const int qa = qpos0 + ia, qb = qpos0 + ib;
    uint32_t qf[kFaD / 16][4];
    {
        const uint16_t* qra = q16 + (size_t) ia * q_ld + (size_t) h * kFaD;
        const uint16_t* qrb = q16 + (size_t) ib * q_ld + (size_t) h * kFaD;
#pragma unroll
        for (int kk = 0; kk < kFaD / 16; ++kk) {
            const int d = kk * 16 + tq * 2;
            qf[kk][0] = ia < Tq ? *(const uint32_t*) (qra + d) : 0u;
            qf[kk][1] = ib < Tq ? *(const uint32_t*) (qrb + d) : 0u;
            qf[kk][2] = ia < Tq ? *(const uint32_t*) (qra + d + 8) : 0u;
            qf[kk][3] = ib < Tq ? *(const uint32_t*) (qrb + d + 8) : 0u;
        }
    }
    float o[kFaD / 8][4];
#pragma unroll
    for (int j = 0; j < kFaD / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float ma = -INFINITY, mb = -INFINITY, la = 0.0f, lb = 0.0f;
    const float sc = qk_scale * kLog2e;
    const int lo_a = qa - window + 1, lo_b = qb - window + 1;

    if (t0 < t1) {
        if constexpr (WG) fa_load_tile_wg<NW * 32>(Ks, Vs, kc, vc, kv_cap, KD, g, k_lo + t0 * kFaBN, k_hi, tid);
        else if constexpr (F8) fa_load_tile_raw<NW * 32>(Rs, kc, vc, kv_cap, KD, g, k_lo + t0 * kFaBN, k_hi, tid);
        else fa_load_tile<NW * 32>(Ks, Vs, kc, vc, kv_cap, KD, g, k_lo + t0 * kFaBN, k_hi, tid);
        cp_async_commit();
    }
    for (int t = t0; t < t1; ++t) {
        const int buf = (t - t0) & 1;
        const int kt = k_lo + t * kFaBN;
        // does this warp's rows see any key of the tile, and is any distance within the bias's extent?
        const bool any = !(kt > qpos0 + wi + 15 || kt + kFaBN - 1 < qpos0 + wi - window + 1) && wi < Tq;
        const bool near = qpos0 + wi - (kt + kFaBN - 1) < extent;
        // cp.async groups in flight here: K/V(t), then this tile's bias, then K/V(t+1) (empty groups keep the count)
        if (any && near) {
#pragma unroll 4
            for (int rr = 0; rr < 16; ++rr) {
                const int i = wi + rr, qp = qpos0 + i;
                const float* brow = bias + ((size_t) i * H + h) * extent;
#pragma unroll
                for (int hf = 0; hf < 2; ++hf) {
                    const int c = hf * 32 + lane, dist = qp - kt - c;
                    const bool ok = i < Tq && dist >= 0 && dist < extent;
                    cp_async4(Bw + rr * kFaBld + c, ok ? brow + dist : bias, ok);
                }
            }
        }
        cp_async_commit();
        if (t + 1 < t1) {
            if constexpr (WG)
                fa_load_tile_wg<NW * 32>(Ks + (buf ^ 1) * kTileLd, Vs + (buf ^ 1) * kTileLd, kc, vc, kv_cap,
                                         KD, g, k_lo + (t + 1) * kFaBN, k_hi, tid);
            else if constexpr (F8)
                fa_load_tile_raw<NW * 32>(Rs + (buf ^ 1) * kFaRaw, kc, vc, kv_cap, KD, g, k_lo + (t + 1) * kFaBN, k_hi,
                                          tid);
            else
                fa_load_tile<NW * 32>(Ks + (buf ^ 1) * kFaBN * kFaLd, Vs + (buf ^ 1) * kFaBN * kFaLd, kc, vc, kv_cap,
                                      KD, g, k_lo + (t + 1) * kFaBN, k_hi, tid);
        }
        cp_async_commit();
        cp_async_wait<2>();
        if constexpr (WG) fence_proxy_async();   // (the copies visible to the MMA's reads of shared memory)
        __syncthreads();
        if constexpr (F8) {   // (the tile's bytes are in: FP16 of them)
            fa_tile_from_raw<NW * 32>(Ks, Vs, Rs + buf * kFaRaw, tid);
            __syncthreads();
        }
        const uint16_t* K = Ks + buf * kTileLd;
        const uint16_t* V = Vs + buf * kTileLd;
        if (any || WG) {   // (the warpgroup's MMA takes all four warps)
            float s[kFaBN / 8][4];
            if constexpr (WG) {
#pragma unroll
                for (int j = 0; j < kFaBN / 8; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
#pragma unroll
                for (int j = 0; j < kFaBN / 8; ++j)
                    for (int e = 0; e < 4; ++e) wg_fence_operand(s[j][e]);
                wg_fence();
#pragma unroll
                for (int kk = 0; kk < kFaD / 16; ++kk)
                    wgmma_m64n64k16_rs<0>(&s[0][0], qf[kk], wg_desc(K + (kk >> 2) * (kFaBN * 64) + (kk & 3) * 16, 16, 1024), 1);
                wg_commit();
                wg_wait0();
#pragma unroll
                for (int j = 0; j < kFaBN / 8; ++j)
                    for (int e = 0; e < 4; ++e) wg_fence_operand(s[j][e]);
            } else
#pragma unroll
            for (int j = 0; j < kFaBN / 8; ++j) {
                s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
                const uint16_t* kr = K + (j * 8 + (lane & 7)) * kFaLd + (lane >> 3) * 8;   // (two k-steps an ldmatrix)
#pragma unroll
                for (int kk = 0; kk < kFaD / 16; kk += 2) {
                    uint32_t b0, b1, b2, b3;
                    ldsm_x4(b0, b1, b2, b3, kr + kk * 16);
                    mma16816(s[j], qf[kk], b0, b1);
                    mma16816(s[j], qf[kk + 1], b2, b3);
                }
            }
            // logits (log2 units): scale, bias, mask - a tile inside every row's keys and past the bias's extent
            // needs only the scale
            cp_async_wait<1>();   // (this tile's bias)
            __syncwarp();
            const bool full = !near && kt + kFaBN - 1 <= qpos0 + wi && kt >= qpos0 + wi + 15 - window + 1 &&
                              wi + 15 < Tq;
            float mxa = -INFINITY, mxb = -INFINITY;
            if (full) {
#pragma unroll
                for (int j = 0; j < kFaBN / 8; ++j) {
                    s[j][0] *= sc, s[j][1] *= sc, s[j][2] *= sc, s[j][3] *= sc;
                    mxa = fmaxf(mxa, fmaxf(s[j][0], s[j][1]));
                    mxb = fmaxf(mxb, fmaxf(s[j][2], s[j][3]));
                }
            } else
#pragma unroll
            for (int j = 0; j < kFaBN / 8; ++j) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int c = j * 8 + tq * 2 + e, kp = kt + c;
                    const int da = qa - kp, db = qb - kp;
                    float va = s[j][e] * sc, vb = s[j][2 + e] * sc;
                    if (near) {   // (zero where out of the extent)
                        va += Bw[gr * kFaBld + c] * kLog2e;
                        vb += Bw[(gr + 8) * kFaBld + c] * kLog2e;
                    }
                    va = (da < 0 || kp < lo_a || ia >= Tq) ? -INFINITY : va;
                    vb = (db < 0 || kp < lo_b || ib >= Tq) ? -INFINITY : vb;
                    s[j][e] = va, s[j][2 + e] = vb;
                    mxa = fmaxf(mxa, va), mxb = fmaxf(mxb, vb);
                }
            }
            mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 1));
            mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 2));
            mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 1));
            mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 2));
            const float mna = fmaxf(ma, mxa), mnb = fmaxf(mb, mxb);
            const float ca = mna == -INFINITY ? 1.0f : exp2f(ma - mna);   // (ma = -inf: exp2f(-inf) = 0)
            const float cb = mnb == -INFINITY ? 1.0f : exp2f(mb - mnb);
            const float ua = mna == -INFINITY ? 0.0f : mna, ub = mnb == -INFINITY ? 0.0f : mnb;
            ma = mna, mb = mnb;
            la *= ca, lb *= cb;
#pragma unroll
            for (int j = 0; j < kFaD / 8; ++j) o[j][0] *= ca, o[j][1] *= ca, o[j][2] *= cb, o[j][3] *= cb;
            // P (FP16) as the A fragments of P V, two 8-key tiles per 16-key step
            uint32_t pa[kFaBN / 16][4];
#pragma unroll
            for (int kk = 0; kk < kFaBN / 16; ++kk) {
                const float p00 = exp2f(s[2 * kk][0] - ua), p01 = exp2f(s[2 * kk][1] - ua);
                const float p02 = exp2f(s[2 * kk][2] - ub), p03 = exp2f(s[2 * kk][3] - ub);
                const float p10 = exp2f(s[2 * kk + 1][0] - ua), p11 = exp2f(s[2 * kk + 1][1] - ua);
                const float p12 = exp2f(s[2 * kk + 1][2] - ub), p13 = exp2f(s[2 * kk + 1][3] - ub);
                la += p00 + p01 + p10 + p11;
                lb += p02 + p03 + p12 + p13;
                pa[kk][0] = f2_to_u32(p00, p01);
                pa[kk][1] = f2_to_u32(p02, p03);
                pa[kk][2] = f2_to_u32(p10, p11);
                pa[kk][3] = f2_to_u32(p12, p13);
            }
            if constexpr (WG) {
#pragma unroll
                for (int j = 0; j < kFaD / 8; ++j)
                    for (int e = 0; e < 4; ++e) wg_fence_operand(o[j][e]);
                wg_fence();
#pragma unroll
                for (int kk = 0; kk < kFaBN / 16; ++kk)
                    wgmma_m64n128k16_rs<1>(&o[0][0], pa[kk], wg_desc(V + kk * 16 * 64, kFaBN * 128, 1024), 1);
                wg_commit();
                wg_wait0();
#pragma unroll
                for (int j = 0; j < kFaD / 8; ++j)
                    for (int e = 0; e < 4; ++e) wg_fence_operand(o[j][e]);
            } else {
#pragma unroll
                for (int kk = 0; kk < kFaBN / 16; ++kk) {
                    const uint16_t* vr = V + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * kFaLd + (lane >> 4) * 8;
#pragma unroll
                    for (int j = 0; j < kFaD / 8; j += 2) {
                        uint32_t b0, b1, b2, b3;
                        ldsm_x4_t(b0, b1, b2, b3, vr + j * 8);
                        mma16816(o[j], pa[kk], b0, b1);
                        mma16816(o[j + 1], pa[kk], b2, b3);
                    }
                }
            }
        }
        if constexpr (!F8) __syncthreads();   // (the buffer is refilled next iteration; FP8's FP16 tile is written
    }                                         //  past the next iteration's barrier)
    la += __shfl_xor_sync(0xffffffffu, la, 1);
    la += __shfl_xor_sync(0xffffffffu, la, 2);
    lb += __shfl_xor_sync(0xffffffffu, lb, 1);
    lb += __shfl_xor_sync(0xffffffffu, lb, 2);
    // the split's partials: o_part [split][Tq][H][D], ml_part [split][Tq][H] = (max in log2 units, sum)
    if (ia < Tq) {
        float* op = o_part + (((size_t) split * Tq + ia) * H + h) * kFaD + tq * 2;
#pragma unroll
        for (int j = 0; j < kFaD / 8; ++j) *(float2*) (op + j * 8) = make_float2(o[j][0], o[j][1]);
        if (tq == 0) ml_part[((size_t) split * Tq + ia) * H + h] = make_float2(ma, la);
    }
    if (ib < Tq) {
        float* op = o_part + (((size_t) split * Tq + ib) * H + h) * kFaD + tq * 2;
#pragma unroll
        for (int j = 0; j < kFaD / 8; ++j) *(float2*) (op + j * 8) = make_float2(o[j][2], o[j][3]);
        if (tq == 0) ml_part[((size_t) split * Tq + ib) * H + h] = make_float2(mb, lb);
    }
}

// the splits merged with the sink: out [Tq] rows of o_ld, head h at h * D; a block a (query, head), D threads
__global__ void attn_flash_combine_kernel(const float* __restrict__ o_part, const float2* __restrict__ ml_part,
                                          int n_split, int Tq, int H, const float* __restrict__ sink, float* out,
                                          int o_ld, float v_inv) {
    const int i = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    float m = sink[(size_t) i * H + h] * kLog2e;
    for (int s = 0; s < n_split; ++s) m = fmaxf(m, ml_part[((size_t) s * Tq + i) * H + h].x);
    float den = exp2f(sink[(size_t) i * H + h] * kLog2e - m), acc = 0.0f;
    for (int s = 0; s < n_split; ++s) {
        const float2 ml = ml_part[((size_t) s * Tq + i) * H + h];
        if (ml.x == -INFINITY) continue;
        const float c = exp2f(ml.x - m);
        den += ml.y * c;
        acc += o_part[(((size_t) s * Tq + i) * H + h) * kFaD + d] * c;
    }
    out[(size_t) i * o_ld + (size_t) h * kFaD + d] = acc / den * v_inv;   // (v_inv: an FP8 cache's V scale)
}

// ---- one token's attention on the tensor cores (long contexts: the scalar kernels are bound by their arithmetic)
// A warp at a time and straight from the cache into the registers: no shared memory, so a dozen and more warps an
// SM run it, and a warp's wait for its rows is another warp's arithmetic - the kernel reads at the memory's speed,
// an FP8 cache too (its bytes made FP16 in the registers).  (attn_flash's way - tiles in shared memory, one block
// of four warps an SM, one of them computing - read an FP16 cache at the memory's speed and an FP8 one at a third
// of it.)
// A block's warps share a K / V head; a warp takes a run of its keys, 16 a step, for the R = H / Hkv <= 8 heads of
// that K / V head - a key's K and V rows are read once for them all:
//   Q K^T   C [16 keys][8 heads] += A [16 keys][16 dims] B [16 dims][8 heads].  A is K as it lies in the cache: a
//           lane loads 4 consecutive values of two keys, and the 16 dims of a step are taken in the order that makes
//           those the lane's fragment; B is the heads' q in the same order.
//   P V     C [16 dims][8 heads] += A [16 dims][16 keys] B [16 keys][8 heads].  A pairs two keys' values of a dim:
//           a lane loads 16 consecutive values of four keys and interleaves them; B is P, shuffled from the lanes
//           that hold a (key, head) logit to the lanes of that head's fragment.
// The online softmax in the log2 domain: a lane has the logits of two heads (the columns 2 tq, 2 tq + 1 of both
// C's), keeps their (max, sum) and 16 dims of their output.  A warp writes its unnormalised output and (max, sum);
// attn_decode_mma_combine merges the warps and the sink (and takes the output through the layer's gate: one launch
// less).  The relative bias r . proj is taken where a step is within the extent of the token, by the lanes that hold
// the logits.

constexpr int kWaNW = 4;    // warps a block
constexpr int kWaMin = 1;   // steps a warp before the next warp has keys (1: a short context or a window is bound by
                            // a warp's latency, not by the partials to merge)
// the keys of a token at qpos: steps of 16 from k_lo; of nw warps, the ones that have keys
__device__ __forceinline__ int wa_active(int qpos, int window, int nw, int& k_lo, int& n_steps) {
    k_lo = window < (1 << 30) ? max(0, qpos - window + 1) : 0;
    n_steps = (qpos + 1 - k_lo + 15) >> 4;
    return min(nw, (n_steps + kWaMin - 1) / kWaMin);
}

template <class KVT>
__global__ void __launch_bounds__(kWaNW * 32, 4)
attn_decode_mma_kernel(const uint16_t* __restrict__ q16, const KVT* __restrict__ kc, const KVT* __restrict__ vc,
                       int kv_cap, int H, int Hkv, const int* pos_d, int qpos, float qk_scale,
                       const float* __restrict__ r, const float* __restrict__ proj, int d_rel, bool rel4, int extent,
                       int window, int n_split, float* __restrict__ o_part, float2* __restrict__ ml_part) {
    constexpr bool F8 = sizeof(KVT) == 1;
    if (pos_d) qpos = *pos_d;   // (a token of a replayed graph: its position read here)
    const int lane = threadIdx.x & 31, gr = lane >> 2, tq = lane & 3;
    const int g = blockIdx.x, R = H / Hkv, KD = Hkv * kFaD;
    const int w = blockIdx.y * kWaNW + (threadIdx.x >> 5);   // this warp of the K / V head's
    int k_lo, n_steps;
    const int n_act = wa_active(qpos, window, n_split * kWaNW, k_lo, n_steps);
    if (w >= n_act) return;
    const int per = (n_steps + n_act - 1) / n_act;
    const int st0 = min(n_steps, w * per), st1 = min(n_steps, st0 + per);
    // the lane's part: head gr's q and P (B's column gr), the logits and the output of the heads qa and qb
    const int qa = 2 * tq, qb = qa + 1;
    const bool q_ok = gr < R, a_ok = qa < R, b_ok = qb < R;
    uint32_t qf[kFaD / 16][2];
    {
        const uint2* qr = (const uint2*) (q16 + (size_t) (g * R + (q_ok ? gr : 0)) * kFaD);
#pragma unroll
        for (int kk = 0; kk < kFaD / 16; ++kk) {
            const uint2 v = qr[kk * 4 + tq];   // (the dims 16 kk + 4 tq .. + 3)
            qf[kk][0] = q_ok ? v.x : 0u, qf[kk][1] = q_ok ? v.y : 0u;
        }
    }
    float o[kFaD / 16][4];
#pragma unroll
    for (int j = 0; j < kFaD / 16; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float ma = -INFINITY, mb = -INFINITY, la = 0.0f, lb = 0.0f;
    const float sc = qk_scale * kLog2e;
    const KVT* kg = kc + (size_t) g * kFaD + tq * 4;    // the lane's values of a K row (+ 16 kk) ...
    const KVT* vg = vc + (size_t) g * kFaD + gr * 16;   // ... and of a V row
    const float* ra = r + (size_t) (g * R + (a_ok ? qa : 0)) * d_rel;   // (the bias: the heads' r)
    const float* rb = r + (size_t) (g * R + (b_ok ? qb : 0)) * d_rel;
    const int src = tq * 8 + (gr >> 1);   // the lane with head gr's logits of the key 2 tq (+ 4: of the key 2 tq + 1)
    const uint32_t psel = (gr & 1) ? 0x7632u : 0x5410u;

    for (int st = st0; st < st1; ++st) {
        const int kt = k_lo + st * 16, kmax = qpos - kt;
        const int row0 = kv_cap > 0 ? kt % kv_cap : kt;
        // a key's row in the cache (a key past the token's: the token's row, its logits masked below)
        auto row = [&](int key) {
            int rw = row0 + min(key, kmax);
            if (kv_cap > 0 && rw >= kv_cap) rw -= kv_cap;
            return (size_t) rw * KD;
        };
        // Q K^T: the keys gr and gr + 8
        float sa[4] = {0.0f, 0.0f, 0.0f, 0.0f}, sb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
            const KVT* p0 = kg + row(gr);
            const KVT* p1 = kg + row(gr + 8);
            uint32_t ka[kFaD / 16][4];
            if constexpr (F8) {
                uint32_t w0[kFaD / 16], w1[kFaD / 16];
#pragma unroll
                for (int kk = 0; kk < kFaD / 16; ++kk) {
                    w0[kk] = __ldg((const uint32_t*) (p0 + kk * 16));
                    w1[kk] = __ldg((const uint32_t*) (p1 + kk * 16));
                }
#pragma unroll
                for (int kk = 0; kk < kFaD / 16; ++kk) {
                    e4m3x4_h4(w0[kk], ka[kk][0], ka[kk][2]);
                    e4m3x4_h4(w1[kk], ka[kk][1], ka[kk][3]);
                }
            } else {
#pragma unroll
                for (int kk = 0; kk < kFaD / 16; ++kk) {
                    const uint2 v0 = __ldg((const uint2*) (p0 + kk * 16)), v1 = __ldg((const uint2*) (p1 + kk * 16));
                    ka[kk][0] = v0.x, ka[kk][2] = v0.y, ka[kk][1] = v1.x, ka[kk][3] = v1.y;
                }
            }
#pragma unroll
            for (int kk = 0; kk < kFaD / 16; ++kk) mma16816((kk & 1) ? sb : sa, ka[kk], qf[kk][0], qf[kk][1]);
        }
        // the logits (log2 units): scale, bias, mask
        const int k0 = kt + gr, k1 = k0 + 8;
        float c0 = (sa[0] + sb[0]) * sc, c1 = (sa[1] + sb[1]) * sc, c2 = (sa[2] + sb[2]) * sc, c3 = (sa[3] + sb[3]) * sc;
        if (qpos - (kt + 15) < extent) {   // (a step within the bias's extent of the token; zero past the extent)
            const int d0 = qpos - k0, d1 = qpos - k1;
            const bool e0 = d0 >= 0 && d0 < extent, e1 = d1 >= 0 && d1 < extent;
            const float* pj0 = proj + (size_t) (e0 ? d0 : 0) * d_rel;
            const float* pj1 = proj + (size_t) (e1 ? d1 : 0) * d_rel;
            float b0a = 0.0f, b0b = 0.0f, b1a = 0.0f, b1b = 0.0f;   // (key gr | gr + 8, head qa | qb)
            if (rel4) {
                for (int e = 0; e < d_rel; e += 4) {
                    const float4 x0 = __ldg((const float4*) (pj0 + e)), x1 = __ldg((const float4*) (pj1 + e));
                    const float4 ya = __ldg((const float4*) (ra + e)), yb = __ldg((const float4*) (rb + e));
                    b0a += x0.x * ya.x + x0.y * ya.y + x0.z * ya.z + x0.w * ya.w;
                    b0b += x0.x * yb.x + x0.y * yb.y + x0.z * yb.z + x0.w * yb.w;
                    b1a += x1.x * ya.x + x1.y * ya.y + x1.z * ya.z + x1.w * ya.w;
                    b1b += x1.x * yb.x + x1.y * yb.y + x1.z * yb.z + x1.w * yb.w;
                }
            } else {
                for (int e = 0; e < d_rel; ++e) {
                    const float x0 = pj0[e], x1 = pj1[e], ya = ra[e], yb = rb[e];
                    b0a += x0 * ya, b0b += x0 * yb, b1a += x1 * ya, b1b += x1 * yb;
                }
            }
            if (e0) c0 += b0a * kLog2e, c1 += b0b * kLog2e;
            if (e1) c2 += b1a * kLog2e, c3 += b1b * kLog2e;
        }
        c0 = (k0 > qpos || !a_ok) ? -INFINITY : c0;
        c1 = (k0 > qpos || !b_ok) ? -INFINITY : c1;
        c2 = (k1 > qpos || !a_ok) ? -INFINITY : c2;
        c3 = (k1 > qpos || !b_ok) ? -INFINITY : c3;
        float mxa = fmaxf(c0, c2), mxb = fmaxf(c1, c3);   // (over the lanes of the same heads: the same tq)
#pragma unroll
        for (int sh = 4; sh < 32; sh <<= 1) {
            mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, sh));
            mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, sh));
        }
        if (__ballot_sync(0xffffffffu, mxa > ma || mxb > mb)) {   // a new maximum (few steps have one): rescale
            const float mna = fmaxf(ma, mxa), mnb = fmaxf(mb, mxb);
            const float ca = mna == -INFINITY ? 1.0f : exp2f(ma - mna);   // (ma = -inf: exp2f(-inf) = 0)
            const float cb = mnb == -INFINITY ? 1.0f : exp2f(mb - mnb);
            ma = mna, mb = mnb;
            la *= ca, lb *= cb;
#pragma unroll
            for (int j = 0; j < kFaD / 16; ++j) o[j][0] *= ca, o[j][1] *= cb, o[j][2] *= ca, o[j][3] *= cb;
        }
        const float ua = ma == -INFINITY ? 0.0f : ma, ub = mb == -INFINITY ? 0.0f : mb;
        const float p0 = exp2f(c0 - ua), p1 = exp2f(c1 - ub), p2 = exp2f(c2 - ua), p3 = exp2f(c3 - ub);
        la += p0 + p2, lb += p1 + p3;
        // P (FP16) to the lanes of its fragment: head gr's of the keys 2 tq, 2 tq + 1 and 2 tq + 8, 2 tq + 9
        const uint32_t plo = f2_to_u32(p0, p1), phi = f2_to_u32(p2, p3);   // (key gr, key gr + 8: heads qa | qb)
        const uint32_t alo = __shfl_sync(0xffffffffu, plo, src), blo = __shfl_sync(0xffffffffu, plo, src + 4);
        const uint32_t ahi = __shfl_sync(0xffffffffu, phi, src), bhi = __shfl_sync(0xffffffffu, phi, src + 4);
        const uint32_t pb0 = q_ok ? __byte_perm(alo, blo, psel) : 0u, pb1 = q_ok ? __byte_perm(ahi, bhi, psel) : 0u;
        // P V: the dims 16 gr .. + 15 of the keys 2 tq, 2 tq + 1, 2 tq + 8, 2 tq + 9; o[j]: the dims 16 gr + 2 j, + 1
        {
            const KVT* v0 = vg + row(2 * tq);
            const KVT* v1 = vg + row(2 * tq + 1);
            const KVT* v8 = vg + row(2 * tq + 8);
            const KVT* v9 = vg + row(2 * tq + 9);
            if constexpr (F8) {
                const uint4 r0 = __ldg((const uint4*) v0), r1 = __ldg((const uint4*) v1);
                const uint4 r8 = __ldg((const uint4*) v8), r9 = __ldg((const uint4*) v9);
                const uint32_t x0[4] = {r0.x, r0.y, r0.z, r0.w}, x1[4] = {r1.x, r1.y, r1.z, r1.w};
                const uint32_t x8[4] = {r8.x, r8.y, r8.z, r8.w}, x9[4] = {r9.x, r9.y, r9.z, r9.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {   // (four bytes: two dims of two keys)
                    uint32_t a[4];
                    e4m3x4_h4(__byte_perm(x0[i], x1[i], 0x5140u), a[0], a[1]);
                    e4m3x4_h4(__byte_perm(x8[i], x9[i], 0x5140u), a[2], a[3]);
                    mma16816(o[2 * i], a, pb0, pb1);
                    e4m3x4_h4(__byte_perm(x0[i], x1[i], 0x7362u), a[0], a[1]);
                    e4m3x4_h4(__byte_perm(x8[i], x9[i], 0x7362u), a[2], a[3]);
                    mma16816(o[2 * i + 1], a, pb0, pb1);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint4 r0 = __ldg((const uint4*) v0 + i), r1 = __ldg((const uint4*) v1 + i);
                    const uint4 r8 = __ldg((const uint4*) v8 + i), r9 = __ldg((const uint4*) v9 + i);
                    const uint32_t x0[4] = {r0.x, r0.y, r0.z, r0.w}, x1[4] = {r1.x, r1.y, r1.z, r1.w};
                    const uint32_t x8[4] = {r8.x, r8.y, r8.z, r8.w}, x9[4] = {r9.x, r9.y, r9.z, r9.w};
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        const uint32_t a[4] = {__byte_perm(x0[jj], x1[jj], 0x5410u), __byte_perm(x0[jj], x1[jj], 0x7632u),
                                               __byte_perm(x8[jj], x9[jj], 0x5410u), __byte_perm(x8[jj], x9[jj], 0x7632u)};
                        mma16816(o[4 * i + jj], a, pb0, pb1);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int sh = 4; sh < 32; sh <<= 1) {
        la += __shfl_xor_sync(0xffffffffu, la, sh);
        lb += __shfl_xor_sync(0xffffffffu, lb, sh);
    }
    // the warp's partials: o_part [warp][H][D], ml_part [warp][H] = (max in log2 units, sum)
    if (a_ok) {
        float* op = o_part + ((size_t) w * H + g * R + qa) * kFaD + gr * 16;
#pragma unroll
        for (int j = 0; j < kFaD / 16; ++j) *(float2*) (op + 2 * j) = make_float2(o[j][0], o[j][2]);
        if (gr == 0) ml_part[(size_t) w * H + g * R + qa] = make_float2(ma, la);
    }
    if (b_ok) {
        float* op = o_part + ((size_t) w * H + g * R + qb) * kFaD + gr * 16;
#pragma unroll
        for (int j = 0; j < kFaD / 16; ++j) *(float2*) (op + 2 * j) = make_float2(o[j][1], o[j][3]);
        if (gr == 0) ml_part[(size_t) w * H + g * R + qb] = make_float2(mb, lb);
    }
}
// the warps merged with the sink: out [H][D] (times v_inv: an FP8 cache's V scale; times the sigmoid of gate [H][D]
// if given; out16: an FP16 copy); a block a head, D threads.  A warp's weight (the exp2 of its max less the overall
// one) is found once and kept in shared memory.
__global__ void attn_decode_mma_combine_kernel(const float* __restrict__ o_part, const float2* __restrict__ ml_part,
                                               int n_split, int H, const float* __restrict__ sink, float v_inv,
                                               const int* pos_d, int qpos, int window, const float* __restrict__ gate,
                                               float* out, uint16_t* out16) {
    extern __shared__ float cm_sm[];
    float* red = cm_sm;         // [kFaD] the block's reductions
    float* cw = cm_sm + kFaD;   // [n_split * kWaNW] the warps' weights
    if (pos_d) qpos = *pos_d;
    int k_lo, n_steps;
    const int n_act = wa_active(qpos, window, n_split * kWaNW, k_lo, n_steps);
    const int h = blockIdx.x, d = threadIdx.x;
    const float sk = sink[h] * kLog2e;
    float m = d == 0 ? sk : -INFINITY;
    for (int s = d; s < n_act; s += kFaD) m = fmaxf(m, ml_part[(size_t) s * H + h].x);
    m = bmax(m, red);
    float den = d == 0 ? exp2f(sk - m) : 0.0f;
    for (int s = d; s < n_act; s += kFaD) {
        const float2 ml = ml_part[(size_t) s * H + h];
        const float c = ml.x == -INFINITY ? 0.0f : exp2f(ml.x - m);
        cw[s] = c;
        den += ml.y * c;
    }
    den = bsum(den, red);   // (and its barriers: the weights are all there)
    float acc = 0.0f;
    for (int s = 0; s < n_act; ++s) acc += o_part[((size_t) s * H + h) * kFaD + d] * cw[s];
    float res = acc / den * v_inv;
    if (gate) res = res * (1.0f / (1.0f + expf(-gate[(size_t) h * kFaD + d])));
    out[(size_t) h * kFaD + d] = res;
    if (out16) out16[(size_t) h * kFaD + d] = f2h(res);
}

// four E4M3 values as FP16 times 2^-8, lo the first two, hi the other two: a byte's bits are the FP16's (the sign at
// bit 15, the rest from bit 7), and that FP16 times 2^8 is the E4M3 value, a subnormal too (4 operations for two
// values, against e4m3x4_h4's dozen - on Volta the attention's FP8 cache waits on these); 0x7F comes out finite
__device__ __forceinline__ void e4m3x4_h4_s8(uint32_t w, uint32_t& lo, uint32_t& hi) {
    const uint32_t t0 = __byte_perm(w, 0u, 0x1404u), t1 = __byte_perm(w, 0u, 0x3424u);   // (a byte its half's high one)
    lo = (t0 & 0x80008000u) | ((t0 >> 1) & 0x3F803F80u);
    hi = (t1 & 0x80008000u) | ((t1 >> 1) & 0x3F803F80u);
}

// ---- A2 (IK2_AT2=1): one token's attention as plain warp dots, without the m16n8k16 emulation --------------------
// The emulated m16n8k16 (the only path Pascal has) gives its 8 columns to query heads, and this model has R = 3 of
// them a K / V head: 5 columns in 8 are waste, and the emulation forms every product with a shuffle and an FP16 ->
// FP32 convert - 251 instructions a key a lane.  Here a key's R logits and its R * 128 output terms are simply dots:
//   16 lanes a key, 8 of the head's 128 dims a lane, so the K and V rows are read once (a uint2 a lane), converted
//   once (2 e4m3x4_h4 a lane) and used by all R heads; a 4-step shuffle tree reduces the R partials over the key's
//   lanes, and the relative bias's element rides that same tree (d_rel = 16: a lane its own element), so it costs
//   three FMAs a key.  A warp is two keys a step - its two halves keep their own (max, sum) and output and merge
//   once at the end.  The accumulation is FP32 over the same FP8 (or FP16) values the emulation multiplied: the
//   same logits and the same output, up to the order of the sums.  ~80 instructions a key a lane.
constexpr int kAt2Lanes = 16;               // the lanes of one key
constexpr int kAt2Dims = kFaD / kAt2Lanes;  // 8 dims a lane
constexpr int kAt2DRel = 16;                // (relative_length: a lane of the key its own element)

template <class KVT, int R>
__global__ void __launch_bounds__(kWaNW * 32, 4)
attn_decode_at2_kernel(const uint16_t* __restrict__ q16, const KVT* __restrict__ kc, const KVT* __restrict__ vc,
                       int kv_cap, int H, int Hkv, const int* pos_d, int qpos, float qk_scale,
                       const float* __restrict__ r, const float* __restrict__ proj, int extent, int window,
                       int n_split, float* __restrict__ o_part, float2* __restrict__ ml_part) {
    constexpr bool F8 = sizeof(KVT) == 1;
    if (pos_d) qpos = *pos_d;   // (a token of a replayed graph: its position read here)
    const int lane = threadIdx.x & 31, kb = lane >> 4, e = lane & (kAt2Lanes - 1);   // (the pair's key, the dims 8 e..)
    const int g = blockIdx.x, w = blockIdx.y * kWaNW + (threadIdx.x >> 5);
    const int KD = Hkv * kFaD;
    int k_lo, n_steps;
    const int n_act = wa_active(qpos, window, n_split * kWaNW, k_lo, n_steps);
    if (w >= n_act) return;
    const int nk = qpos + 1 - k_lo;                          // the token's keys
    const int per = nk / n_act, rem = nk % n_act;            // (the n_act warps share them; each has one)
    const int ka = w * per + min(w, rem), kend = ka + per + (w < rem ? 1 : 0);
    const float sc = qk_scale * kLog2e;
    const float rb_scale = 1.0f / qk_scale;   // (the bias joins the dot before its scale: its units are log2)
    float qh[R][kAt2Dims], rh[R];
#pragma unroll
    for (int h = 0; h < R; ++h) {
        const __half* qr = (const __half*) (q16 + (size_t) (g * R + h) * kFaD + e * kAt2Dims);
#pragma unroll
        for (int d = 0; d < kAt2Dims; ++d) qh[h][d] = __half2float(qr[d]);
        rh[h] = __ldg(r + (size_t) (g * R + h) * kAt2DRel + e) * rb_scale;
    }
    float o[R][kAt2Dims];
#pragma unroll
    for (int h = 0; h < R; ++h)
#pragma unroll
        for (int d = 0; d < kAt2Dims; ++d) o[h][d] = 0.0f;
    float m[R], l[R];
#pragma unroll
    for (int h = 0; h < R; ++h) m[h] = -INFINITY, l[h] = 0.0f;
    const int row0 = kv_cap > 0 ? k_lo % kv_cap : 0;   // (one modulo a warp, as the steps' rows were)
    const KVT* kg = kc + (size_t) g * kFaD + e * kAt2Dims;
    const KVT* vg = vc + (size_t) g * kFaD + e * kAt2Dims;
    // a lane's 8 values of a row (K's or V's): FP8 as its FP16 (the emulation's own e4m3x4_h4), or the FP16 cache
    auto ld8 = [&](const KVT* p, float* f) {
        if constexpr (F8) {
            const uint2 x = __ldg((const uint2*) p);
            uint32_t a0, a1, a2, a3;
            e4m3x4_h4(x.x, a0, a1);
            e4m3x4_h4(x.y, a2, a3);
            const float2 f0 = u32_to_f2(a0), f1 = u32_to_f2(a1), f2 = u32_to_f2(a2), f3 = u32_to_f2(a3);
            f[0] = f0.x, f[1] = f0.y, f[2] = f1.x, f[3] = f1.y;
            f[4] = f2.x, f[5] = f2.y, f[6] = f3.x, f[7] = f3.y;
        } else {
            const uint4 x = __ldg((const uint4*) p);
            const float2 f0 = u32_to_f2(x.x), f1 = u32_to_f2(x.y), f2 = u32_to_f2(x.z), f3 = u32_to_f2(x.w);
            f[0] = f0.x, f[1] = f0.y, f[2] = f1.x, f[3] = f1.y;
            f[4] = f2.x, f[5] = f2.y, f[6] = f3.x, f[7] = f3.y;
        }
    };
    for (int k0 = ka; k0 < kend; k0 += 2) {
        const int key = k0 + kb, kq = min(key, qpos);
        int rw = kv_cap > 0 ? row0 + (kq - k_lo) : kq;
        if (kv_cap > 0 && rw >= kv_cap) rw -= kv_cap;
        const size_t off = (size_t) rw * KD;
        // the bias's lane: proj[qpos - key] . r[h] (zero past the extent)
        const int dist = qpos - key;
        const bool inb = dist >= 0 && dist < extent;
        const float pj = __ldg(proj + (size_t) (inb ? dist : 0) * kAt2DRel + e);
        float c[R];
#pragma unroll
        for (int h = 0; h < R; ++h) c[h] = inb ? pj * rh[h] : 0.0f;
        // Q K^T: the lane's 8 dims of its key, for every head
        float kf[kAt2Dims];
        ld8(kg + off, kf);
#pragma unroll
        for (int h = 0; h < R; ++h)
#pragma unroll
            for (int d = 0; d < kAt2Dims; ++d) c[h] = fmaf(qh[h][d], kf[d], c[h]);
#pragma unroll
        for (int h = 0; h < R; ++h)
#pragma unroll
            for (int sh = kAt2Lanes / 2; sh >= 1; sh >>= 1) c[h] += __shfl_xor_sync(0xFFFFFFFFu, c[h], sh);
        // the logits (log2 units): the scale, the mask (a key past the token or past this warp's run)
        const bool ok = key < kend && key <= qpos;
#pragma unroll
        for (int h = 0; h < R; ++h) c[h] = ok ? c[h] * sc : -INFINITY;
        // the online softmax: a new maximum rescales this lane's 8 output dims of those heads
        bool need = false;
#pragma unroll
        for (int h = 0; h < R; ++h) need |= c[h] > m[h];
        if (__any_sync(0xFFFFFFFFu, need)) {
#pragma unroll
            for (int h = 0; h < R; ++h) {
                if (c[h] > m[h]) {
                    const float f = m[h] == -INFINITY ? 0.0f : exp2f(m[h] - c[h]);
                    l[h] *= f;
#pragma unroll
                    for (int d = 0; d < kAt2Dims; ++d) o[h][d] *= f;
                    m[h] = c[h];
                }
            }
        }
        float p[R];
#pragma unroll
        for (int h = 0; h < R; ++h) {
            const float u = m[h] == -INFINITY ? 0.0f : m[h];
            p[h] = exp2f(c[h] - u);
            l[h] += p[h];
        }
        // P V: this lane's 8 dims of its key's V row, for every head
        float vf[kAt2Dims];
        ld8(vg + off, vf);
#pragma unroll
        for (int h = 0; h < R; ++h)
#pragma unroll
            for (int d = 0; d < kAt2Dims; ++d) o[h][d] = fmaf(p[h], vf[d], o[h][d]);
    }
    // the warp's two key groups merge: their (max, sum) and their output
#pragma unroll
    for (int h = 0; h < R; ++h) {
        const float m1 = __shfl_xor_sync(0xFFFFFFFFu, m[h], kAt2Lanes);
        const float l1 = __shfl_xor_sync(0xFFFFFFFFu, l[h], kAt2Lanes);
        const float mm = fmaxf(m[h], m1);
        const float f0 = mm == -INFINITY ? 0.0f : exp2f(m[h] - mm);
        const float f1 = mm == -INFINITY ? 0.0f : exp2f(m1 - mm);
        l[h] = l[h] * f0 + l1 * f1;
        m[h] = mm;
#pragma unroll
        for (int d = 0; d < kAt2Dims; ++d) {
            const float o1 = __shfl_xor_sync(0xFFFFFFFFu, o[h][d], kAt2Lanes);
            o[h][d] = o[h][d] * f0 + o1 * f1;
        }
    }
    if (kb != 0) return;
    // this warp's partials: o_part [warp][H][D], ml_part [warp][H] = (max in log2 units, sum)
#pragma unroll
    for (int h = 0; h < R; ++h) {
        float* op = o_part + ((size_t) w * H + g * R + h) * kFaD + e * kAt2Dims;
        *(float4*) op = make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
        *(float4*) (op + 4) = make_float4(o[h][4], o[h][5], o[h][6], o[h][7]);
        if (e == 0) ml_part[(size_t) w * H + g * R + h] = make_float2(m[h], l[h]);
    }
}

// ---- Volta (sm_70): one token's attention on mma.m8n8k4 - attn_decode_mma_kernel's job, its partials and its combine.
// A warp takes 32 keys a step, a quad pair (mma884) 8 of them:
//   Q K^T  C [8 keys][8 heads] += A [8 keys][4 dims] B [4 dims][8 heads]: A a lane's key row straight from the cache,
//          B the K / V head's q from shared memory - 32 MMAs over the 128 dims;
//   P V    C [8 dims][8 heads] += A [8 dims][4 keys] B [4 keys][8 heads], a quad pair the dims 32 q .. 32 q + 31: A
//          column-major, a lane's key and 16 consecutive dims of its V row (4 a block of 8 dims), B the step's P from
//          the warp's shared memory - 8 chunks of 4 keys x 4 blocks.
// In both C's a lane's value i is the head (i & 1) + 2 (j >> 1) + 4 (i >> 2) (j = lane & 3), so the online softmax's
// (max, sum) of a head sit in the lanes that hold its outputs.  The relative bias: the step's 32 rows of the distance
// table and the heads' r staged in shared memory (one coalesced read a step - read row by row, a lane's dots waited
// on their loads one after the other).  Of attn_decode_mma_kernel's warps (wa_active) the ones that get a step
// (wa_used_v70) write partials; attn_decode_v70_combine merges them.
// the warps with keys: wa_active's, steps of 32 keys spread evenly (per a warp)
__device__ __forceinline__ int wa_used_v70(int qpos, int window, int nw, int& k_lo, int& n_steps, int& per) {
    int n16;
    const int n_act = wa_active(qpos, window, nw, k_lo, n16);
    n_steps = (qpos + 1 - k_lo + 31) >> 5;
    per = (n_steps + n_act - 1) / n_act;
    return (n_steps + per - 1) / per;
}
constexpr int kRelSm = 16;   // (the bias's rank staged in shared memory, padded with zeros: Inkling 2's is 16)
// (a rank past kRelSm: the dot from global memory - out of line, the kernel's code stays small: on Volta a kernel
//  that runs its code once a launch waits for its instructions as much as for its data)
__device__ __noinline__ float rel_dot_v70(const float* pj, const float* rh, int d_rel, bool rel4) {
    float bb = 0.0f;
    if (rel4) {
        for (int e = 0; e < d_rel; e += 4) {
            const float4 x = __ldg((const float4*) (pj + e)), y = __ldg((const float4*) (rh + e));
            bb += x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
        }
    } else {
        for (int e = 0; e < d_rel; ++e) bb += pj[e] * rh[e];
    }
    return bb;
}
template <class KVT>
__global__ void __launch_bounds__(kWaNW * 32, 2)   // (a step's loads at once in the registers)
attn_decode_v70_kernel(const uint16_t* __restrict__ q16, const KVT* __restrict__ kc, const KVT* __restrict__ vc,
                       int kv_cap, int H, int Hkv, const int* pos_d, int qpos, float qk_scale,
                       const float* __restrict__ r, const float* __restrict__ proj, int d_rel, bool rel4, int extent,
                       int window, int n_split, float* __restrict__ o_part, float2* __restrict__ ml_part) {
    constexpr bool F8 = sizeof(KVT) == 1;
    constexpr int kQl = kFaD + 8, kPl = 40;   // (row pads: the quad pairs' reads without bank conflicts)
    __shared__ __align__(16) uint16_t qs[8 * kQl];             // the heads' q, zero rows past R
    __shared__ __align__(16) uint16_t ps_all[kWaNW * 8 * kPl];   // a warp's P of a step: [head][32 keys]
    __shared__ __align__(16) float rs[8 * kRelSm];                // the heads' r (zeros past R and past d_rel)
    __shared__ __align__(16) float pj_all[kWaNW * 32 * kRelSm];   // a warp's distance-table rows of a step
    if (pos_d) qpos = *pos_d;
    const int lane = threadIdx.x & 31, j = lane & 3, hi = lane >> 4, qp = (lane >> 2) & 3, nl = j + 4 * hi;
    const int g = blockIdx.x, R = H / Hkv, KD = Hkv * kFaD;
    const bool rel_sm = d_rel <= kRelSm;
    for (int i = threadIdx.x; i < 8 * (kFaD / 8); i += blockDim.x) {
        const int n = i / (kFaD / 8), d = (i % (kFaD / 8)) * 8;
        *(uint4*) (qs + n * kQl + d) =
            n < R ? *(const uint4*) (q16 + (size_t) (g * R + n) * kFaD + d) : make_uint4(0u, 0u, 0u, 0u);
    }
    for (int i = threadIdx.x; i < 8 * kRelSm; i += blockDim.x) {
        const int n = i / kRelSm, e = i % kRelSm;
        rs[i] = rel_sm && n < R && e < d_rel ? r[(size_t) (g * R + n) * d_rel + e] : 0.0f;
    }
    __syncthreads();
    const int w = blockIdx.y * kWaNW + (threadIdx.x >> 5);
    int k_lo, n_steps, per;
    if (w >= wa_used_v70(qpos, window, n_split * kWaNW, k_lo, n_steps, per)) return;
    const int st0 = min(n_steps, w * per), st1 = min(n_steps, st0 + per);
    uint16_t* ps = ps_all + (threadIdx.x >> 5) * 8 * kPl;
    float* pj_w = pj_all + (threadIdx.x >> 5) * 32 * kRelSm;
    const uint16_t* qrow = qs + nl * kQl;
    // the lane's four heads (slot sl: the values i = (sl & 1) + 4 (sl >> 1) and i + 2, two keys)
    int hs[4];
    bool hok[4];
#pragma unroll
    for (int sl = 0; sl < 4; ++sl) hs[sl] = (sl & 1) + 2 * (j >> 1) + 4 * (sl >> 1), hok[sl] = hs[sl] < R;
    float o[4][8];
#pragma unroll
    for (int b = 0; b < 4; ++b)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[b][i] = 0.0f;
    float mx[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, ls[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float sc = qk_scale * kLog2e * (F8 ? 256.0f : 1.0f);   // (FP8: K as its FP16 times 2^-8 - e4m3x4_h4_s8)
    const KVT* kg = kc + (size_t) g * kFaD;
    const KVT* vg = vc + (size_t) g * kFaD + 32 * qp + 16 * hi;

    for (int st = st0; st < st1; ++st) {
        const int kt = k_lo + st * 32, kmax = qpos - kt;
        const int row0 = kv_cap > 0 ? kt % kv_cap : kt;
        auto row = [&](int key) {   // (a key past the token's: the token's row, its logits masked below)
            int rw = row0 + min(key, kmax);
            if (kv_cap > 0) {
                if (rw >= kv_cap) rw -= kv_cap;
                if (rw >= kv_cap) rw -= kv_cap;
            }
            return (size_t) rw * KD;
        };
        // the step's loads at once (a warp has a step or two: its time is the waits, one after the other otherwise):
        // the distance table's row of the key kt + lane, K's row of the lane's key 8 qp + nl and (FP8) V's rows of its
        // keys 4 c + j
        const bool near = qpos - (kt + 31) < extent;   // (a step within the bias's extent of the token)
        const bool pj_fast = near && rel_sm && rel4 && d_rel == kRelSm;
        float4 pjv[kRelSm / 4];
        {
            const int d = qpos - kt - lane;
            const bool ok = pj_fast && d >= 0 && d < extent;
            const float4* src = (const float4*) (proj + (size_t) (ok ? d : 0) * kRelSm);
#pragma unroll
            for (int q4 = 0; q4 < kRelSm / 4; ++q4) pjv[q4] = ok ? __ldg(src + q4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        // (FP8: 16 dims a uint4 - K 8 of them, V one a key; FP16: 8 dims - K 16, V two a key)
        constexpr int kNk = F8 ? 8 : 16, kNv = F8 ? 1 : 2;
        uint4 kr8[kNk], vr8[8 * kNv];
        {
            const uint4* p = (const uint4*) (kg + row(8 * qp + nl));
#pragma unroll
            for (int u = 0; u < kNk; ++u) kr8[u] = __ldg(p + u);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint4* pv = (const uint4*) (vg + row(4 * c + j));
#pragma unroll
                for (int t = 0; t < kNv; ++t) vr8[c * kNv + t] = __ldg(pv + t);
            }
        }
        if (near && rel_sm) {   // (lane u: the row of the key kt + u)
            float* pr = pj_w + lane * kRelSm;
            if (pj_fast) {
#pragma unroll
                for (int q4 = 0; q4 < kRelSm / 4; ++q4) ((float4*) pr)[q4] = pjv[q4];
            } else {
                const int d = qpos - kt - lane;
                const bool ok = d >= 0 && d < extent;
#pragma unroll 1
                for (int e = 0; e < kRelSm; ++e) pr[e] = ok && e < d_rel ? proj[(size_t) d * d_rel + e] : 0.0f;
            }
            __syncwarp();
        }
        // Q K^T: the lane's key 8 qp + nl, two sums (the even and odd 8-dim runs)
        float sa[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, sb[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        {
            if constexpr (F8) {
                const uint4* kr = kr8;
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const uint4 qa = *(const uint4*) (qrow + 16 * u), qb = *(const uint4*) (qrow + 16 * u + 8);
                    uint32_t a0, a1;
                    e4m3x4_h4_s8(kr[u].x, a0, a1);
                    mma884(sa, a0, a1, qa.x, qa.y);
                    e4m3x4_h4_s8(kr[u].y, a0, a1);
                    mma884(sa, a0, a1, qa.z, qa.w);
                    e4m3x4_h4_s8(kr[u].z, a0, a1);
                    mma884(sb, a0, a1, qb.x, qb.y);
                    e4m3x4_h4_s8(kr[u].w, a0, a1);
                    mma884(sb, a0, a1, qb.z, qb.w);
                }
            } else {
#pragma unroll
                for (int u = 0; u < 16; ++u) {   // (8 dims each)
                    const uint4 qv = *(const uint4*) (qrow + 8 * u);
                    mma884((u & 1) ? sb : sa, kr8[u].x, kr8[u].y, qv.x, qv.y);
                    mma884((u & 1) ? sb : sa, kr8[u].z, kr8[u].w, qv.z, qv.w);
                }
            }
        }
        // the logits (log2 units) of the lane's keys kb and kb + 2: scale, bias, mask
        const int kb = kt + 8 * qp + (j & 1) + 4 * hi;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = (sa[i] + sb[i]) * sc;
        if (near) {   // (zero past the extent)
#pragma unroll
            for (int e2 = 0; e2 < 2; ++e2) {
                const int d = qpos - (kb + 2 * e2);
                if (d < 0 || d >= extent) continue;
                const float* pj = proj + (size_t) d * d_rel;
                const float4* pjs = (const float4*) (pj_w + (kb + 2 * e2 - kt) * kRelSm);
#pragma unroll
                for (int sl = 0; sl < 4; ++sl) {
                    if (!hok[sl]) continue;
                    float bb = 0.0f;
                    if (rel_sm) {
                        const float4* rh = (const float4*) (rs + hs[sl] * kRelSm);
#pragma unroll
                        for (int q4 = 0; q4 < kRelSm / 4; ++q4) {
                            const float4 x = pjs[q4], y = rh[q4];
                            bb += x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
                        }
                    } else {
                        bb = rel_dot_v70(pj, r + (size_t) (g * R + hs[sl]) * d_rel, d_rel, rel4);
                    }
                    v[(sl & 1) + 4 * (sl >> 1) + 2 * e2] += bb * kLog2e;
                }
            }
        }
        float mt[4];
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
            const int i0 = (sl & 1) + 4 * (sl >> 1);
            if (kb > qpos || !hok[sl]) v[i0] = -INFINITY;
            if (kb + 2 > qpos || !hok[sl]) v[i0 + 2] = -INFINITY;
            mt[sl] = fmaxf(v[i0], v[i0 + 2]);
        }
#pragma unroll
        for (int sh = 1; sh < 32; sh <<= 1) {   // (over the lanes of the same heads: lane bits 0, 2, 3, 4)
            if (sh == 2) continue;
#pragma unroll
            for (int sl = 0; sl < 4; ++sl) mt[sl] = fmaxf(mt[sl], __shfl_xor_sync(0xffffffffu, mt[sl], sh));
        }
        if (__ballot_sync(0xffffffffu, mt[0] > mx[0] || mt[1] > mx[1] || mt[2] > mx[2] || mt[3] > mx[3])) {
#pragma unroll
            for (int sl = 0; sl < 4; ++sl) {   // a new maximum (few steps have one): rescale
                const int i0 = (sl & 1) + 4 * (sl >> 1);
                const float mn = fmaxf(mx[sl], mt[sl]);
                const float cf = mn == -INFINITY ? 1.0f : exp2f(mx[sl] - mn);   // (mx = -inf: exp2f(-inf) = 0)
                mx[sl] = mn, ls[sl] *= cf;
#pragma unroll
                for (int b = 0; b < 4; ++b) o[b][i0] *= cf, o[b][i0 + 2] *= cf;
            }
        }
        // P (FP16) into the warp's [head][key]: every (key, head) of the step is one lane's
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
            const int i0 = (sl & 1) + 4 * (sl >> 1);
            const float u = mx[sl] == -INFINITY ? 0.0f : mx[sl];
            const float p0 = exp2f(v[i0] - u), p1 = exp2f(v[i0 + 2] - u);
            ls[sl] += p0 + p1;
            ps[hs[sl] * kPl + (kb - kt)] = f2h(p0);
            ps[hs[sl] * kPl + (kb - kt) + 2] = f2h(p1);
        }
        __syncwarp();
        // P V: the lane's head nl's P of the 32 keys (B), the V rows of the keys 4 c + j (A)
        uint4 pv[4];
#pragma unroll
        for (int c4 = 0; c4 < 4; ++c4) pv[c4] = *(const uint4*) (ps + nl * kPl + 8 * c4);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint32_t b0 = (c & 1) ? pv[c >> 1].z : pv[c >> 1].x, b1 = (c & 1) ? pv[c >> 1].w : pv[c >> 1].y;
            if constexpr (F8) {
                const uint4 x = vr8[c];   // (16 dims)
                uint32_t a0, a1;
                e4m3x4_h4_s8(x.x, a0, a1);
                mma884_cc(o[0], a0, a1, b0, b1);
                e4m3x4_h4_s8(x.y, a0, a1);
                mma884_cc(o[1], a0, a1, b0, b1);
                e4m3x4_h4_s8(x.z, a0, a1);
                mma884_cc(o[2], a0, a1, b0, b1);
                e4m3x4_h4_s8(x.w, a0, a1);
                mma884_cc(o[3], a0, a1, b0, b1);
            } else {
                const uint4 x0 = vr8[2 * c], x1 = vr8[2 * c + 1];   // (8 dims each)
                mma884_cc(o[0], x0.x, x0.y, b0, b1);
                mma884_cc(o[1], x0.z, x0.w, b0, b1);
                mma884_cc(o[2], x1.x, x1.y, b0, b1);
                mma884_cc(o[3], x1.z, x1.w, b0, b1);
            }
        }
        __syncwarp();   // (the warp's P is written again next step)
    }
#pragma unroll
    for (int sh = 1; sh < 32; sh <<= 1) {
        if (sh == 2) continue;
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) ls[sl] += __shfl_xor_sync(0xffffffffu, ls[sl], sh);
    }
    // the warp's partials: o_part [warp][H][D], ml_part [warp][H] = (max in log2 units, sum); a lane's value i of
    // block b is the dim 32 qp + 16 hi + 4 b + (j & 1) + 2 ((i >> 1) & 1)
#pragma unroll
    for (int sl = 0; sl < 4; ++sl) {
        if (!hok[sl]) continue;
        const int i0 = (sl & 1) + 4 * (sl >> 1), h = g * R + hs[sl];
        float* op = o_part + ((size_t) w * H + h) * kFaD + 32 * qp + 16 * hi + (j & 1);
#pragma unroll
        for (int b = 0; b < 4; ++b) op[4 * b] = o[b][i0], op[4 * b + 2] = o[b][i0 + 2];
        if (qp == 0 && hi == 0 && (j & 1) == 0) ml_part[(size_t) w * H + h] = make_float2(mx[sl], ls[sl]);
    }
}
// attn_decode_mma_combine_kernel for attn_decode_v70's partials: the warps that had keys (wa_used_v70) only
__global__ void attn_decode_v70_combine_kernel(const float* __restrict__ o_part, const float2* __restrict__ ml_part,
                                               int n_split, int H, const float* __restrict__ sink, float v_inv,
                                               const int* pos_d, int qpos, int window, const float* __restrict__ gate,
                                               float* out, uint16_t* out16) {
    extern __shared__ float cm_sm[];
    float* red = cm_sm;         // [kFaD] the block's reductions
    float* cw = cm_sm + kFaD;   // [n_split * kWaNW] the warps' weights
    if (pos_d) qpos = *pos_d;
    int k_lo, n_steps, per;
    const int n_used = wa_used_v70(qpos, window, n_split * kWaNW, k_lo, n_steps, per);
    const int h = blockIdx.x, d = threadIdx.x;
    const float sk = sink[h] * kLog2e;
    float m = d == 0 ? sk : -INFINITY;
    for (int s = d; s < n_used; s += kFaD) m = fmaxf(m, ml_part[(size_t) s * H + h].x);
    m = bmax(m, red);
    float den = d == 0 ? exp2f(sk - m) : 0.0f;
    for (int s = d; s < n_used; s += kFaD) {
        const float2 ml = ml_part[(size_t) s * H + h];
        const float c = ml.x == -INFINITY ? 0.0f : exp2f(ml.x - m);
        cw[s] = c;
        den += ml.y * c;
    }
    den = bsum(den, red);   // (and its barriers: the weights are all there)
    float acc = 0.0f;
#pragma unroll 8
    for (int s = 0; s < n_used; ++s) acc += o_part[((size_t) s * H + h) * kFaD + d] * cw[s];
    float res = acc / den * v_inv;
    if (gate) res = res * (1.0f / (1.0f + expf(-gate[(size_t) h * kFaD + d])));
    out[(size_t) h * kFaD + d] = res;
    if (out16) out16[(size_t) h * kFaD + d] = f2h(res);
}

template <bool WRITE_F16, bool WRITE_F32>
__global__ void gate_mul_impl_kernel(float* o, const float* g, size_t n, uint16_t* o16) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (((uintptr_t) o & 15) == 0 && ((uintptr_t) g & 15) == 0 && (!WRITE_F16 || ((uintptr_t) o16 & 7) == 0)) {
        const size_t n4 = n >> 2;
        if (i < n4) {
            const float4 ov = ((const float4*) o)[i];
            const float4 gv = __ldg((const float4*) g + i);
            const float r0 = ov.x * (1.0f / (1.0f + expf(-gv.x)));
            const float r1 = ov.y * (1.0f / (1.0f + expf(-gv.y)));
            const float r2 = ov.z * (1.0f / (1.0f + expf(-gv.z)));
            const float r3 = ov.w * (1.0f / (1.0f + expf(-gv.w)));
            if (WRITE_F32) ((float4*) o)[i] = make_float4(r0, r1, r2, r3);
            if (WRITE_F16) ((uint2*) o16)[i] = make_uint2(f2_to_u32(r0, r1), f2_to_u32(r2, r3));
        }
        const size_t tail = (n4 << 2) + i;
        if (tail < n) {
            const float r = o[tail] * (1.0f / (1.0f + expf(-g[tail])));
            if (WRITE_F32) o[tail] = r;
            if (WRITE_F16) o16[tail] = f2h(r);
        }
        return;
    }
    if (i < n) {
        const float r = o[i] * (1.0f / (1.0f + expf(-g[i])));
        if (WRITE_F32) o[i] = r;
        if (WRITE_F16) o16[i] = f2h(r);
    }
}

constexpr int kRouteMax = 16;
// (IK2_TAIL_SKIP: a deep pick is left out only when it would add a fetch this batch does not otherwise make - see
//  tail_seed_kernel / tail_mark_kernel / tail_apply_kernel below.  The routers themselves are the plain ones: they
//  write the top-K by score and, when asked, each slot's rank (0 the best) for the tail pass to read.)
// Single-warp zero-barrier router for E <= 512: each lane holds <= 16 experts in registers.
__global__ void route_warp_kernel(const float* logits, const float* bias, int T, int E, int K, float scale, int* top,
                                  float* w, uint8_t* rank_out) {
    const int t = blockIdx.x, lane = threadIdx.x;   // 32 threads
    const float* l = logits + (size_t) t * E;
    float val[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        const int e = lane + m * 32;
        val[m] = (e < E) ? (1.0f / (1.0f + expf(-__ldg(l + e))) + __ldg(bias + e)) : -INFINITY;
    }
    int ch[kRouteMax];
    for (int k = 0; k < K; ++k) {
        float best = -INFINITY;
        int idx = 0x7fffffff;
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            const int e = lane + m * 32;
            if (val[m] > best || (val[m] == best && e < idx)) {
                best = val[m];
                idx = e;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (ob > best || (ob == best && oi < idx)) {
                best = ob;
                idx = oi;
            }
        }
        ch[k] = idx;
        if (idx < E && (idx & 31) == lane) val[idx >> 5] = -INFINITY;
    }
    if (lane == 0) {
        uint8_t rk[kRouteMax];
        for (int k = 0; k < K; ++k) rk[k] = (uint8_t) k;
        for (int a = 1; a < K; ++a) {   // ascending expert order, the ranks (and in the tail pass, the weights) along
            const int x = ch[a];
            const uint8_t rx = rk[a];
            int b = a - 1;
            for (; b >= 0 && ch[b] > x; --b) ch[b + 1] = ch[b], rk[b + 1] = rk[b];
            ch[b + 1] = x, rk[b + 1] = rx;
        }
        float sc[kRouteMax], sum = 0.0f;
        for (int k = 0; k < K; ++k) sum += (sc[k] = 1.0f / (1.0f + expf(-__ldg(l + ch[k]))));
        for (int k = 0; k < K; ++k) {
            top[(size_t) t * K + k] = ch[k];
            w[(size_t) t * K + k] = sc[k] / (sum + 1e-20f) * scale;
            if (rank_out) rank_out[(size_t) t * K + k] = rk[k];
        }
    }
}

// a block a token: the scores in shared memory, then K rounds of the block's argmax (ties: the lower expert)
__global__ void route_kernel(const float* logits, const float* bias, int T, int E, int K, float scale, int* top,
                             float* w, uint8_t* rank_out) {
    extern __shared__ float v[];   // [E]
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ int ch[kRouteMax];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const float* l = logits + (size_t) t * E;
    for (int e = tid; e < E; e += blockDim.x) v[e] = 1.0f / (1.0f + expf(-l[e])) + bias[e];
    __syncthreads();
    for (int k = 0; k < K; ++k) {
        float best = -INFINITY;
        int idx = 0x7fffffff;
        for (int e = tid; e < E; e += blockDim.x)
            if (v[e] > best || (v[e] == best && e < idx)) best = v[e], idx = e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (ob > best || (ob == best && oi < idx)) best = ob, idx = oi;
        }
        if (lane == 0) bv[warp] = best, bi[warp] = idx;
        __syncthreads();
        if (tid == 0) {
            float b = bv[0];
            int i = bi[0];
            for (int j = 1; j < nw; ++j)
                if (bv[j] > b || (bv[j] == b && bi[j] < i)) b = bv[j], i = bi[j];
            ch[k] = i;
            v[i] = -INFINITY;
        }
        __syncthreads();
    }
    if (tid == 0) {
        int c[kRouteMax];
        uint8_t rk[kRouteMax];
        for (int k = 0; k < K; ++k) c[k] = ch[k], rk[k] = (uint8_t) k;
        for (int a = 1; a < K; ++a) {   // ascending expert order, the ranks along
            const int x = c[a];
            const uint8_t rx = rk[a];
            int b = a - 1;
            for (; b >= 0 && c[b] > x; --b) c[b + 1] = c[b], rk[b + 1] = rk[b];
            c[b + 1] = x, rk[b + 1] = rx;
        }
        float sc[kRouteMax], sum = 0.0f;
        for (int k = 0; k < K; ++k) sum += (sc[k] = 1.0f / (1.0f + expf(-l[c[k]])));
        for (int k = 0; k < K; ++k) {
            top[(size_t) t * K + k] = c[k];
            w[(size_t) t * K + k] = sc[k] / (sum + 1e-20f) * scale;
            if (rank_out) rank_out[(size_t) t * K + k] = rk[k];
        }
    }
}

// (IK2_TAIL_SKIP, the batch's rule: a pick of rank `tail_n` or past it is left out only when its expert is in no
//  other slot of this routing's batch and not in the tier either - i.e. only when keeping it would add a fetch.  At
//  a decode's T = 1 that is the old rule exactly (the picks are distinct experts, so a deep pick is resident or
//  fetched for it alone); over a prompt's tokens it is what makes the knob honest: at 2,048 tokens nearly every
//  expert is fetched for some token anyway, so the old rule dropped picks for no copy saved.)
__global__ void tail_seed_kernel(int* need, const uint8_t* resid, const uint8_t* cheap, int E) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < E; e += blockDim.x * gridDim.x)
        need[e] = resid[e] | cheap[e];
}
// a deep pick's expert is needed by this batch when it is some token's rank < tail_n pick: that pick is always kept
__global__ void tail_mark_kernel(const int* top, const uint8_t* rank, int S, int tail_n, int* need) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < S; i += blockDim.x * gridDim.x)
        if (rank[i] < tail_n) atomicOr(&need[top[i]], 1);
}
// one thread a token: the kept picks (rank < tail_n or an expert the batch needs) rescaled to sum to `scale`; a
// left-out slot takes the lowest kept expert in the tier at weight 0 (the lowest kept one if the tier holds none of
// them), so nothing is fetched for it.  `need == nullptr` is the decode's T = 1 fast path: there the batch's need
// set is the tier's table and nothing else (a second pick of the same expert cannot exist within one token's K),
// so the seed and the mark are skipped and this one kernel is the whole pass.
__global__ void tail_apply_kernel(int* top, float* w, const uint8_t* rank, const int* need, const uint8_t* resid,
                                  const uint8_t* cheap, int K, int tail_n, float scale) {
    const int t = blockIdx.x;
    if (threadIdx.x) return;
    int* tp = top + (size_t) t * K;
    float* wq = w + (size_t) t * K;
    const uint8_t* rk = rank + (size_t) t * K;
    bool keep[kRouteMax];
    int nkeep = 0;
    for (int k = 0; k < K; ++k) {
        keep[k] = rk[k] < tail_n || (need ? need[tp[k]] : (resid[tp[k]] | cheap[tp[k]])) != 0;
        nkeep += keep[k] ? 1 : 0;
    }
    if (nkeep == K) return;   // (nothing left out: the router's own weights, to the bit)
    float sum = 0.0f;
    for (int k = 0; k < K; ++k)
        if (keep[k]) sum += wq[k];
    int low = -1, any = -1;
    for (int k = 0; k < K; ++k) {
        if (!keep[k]) continue;
        const int e = tp[k];
        if (any < 0 || e < any) any = e;
        if (resid[e] != 0 && (low < 0 || e < low)) low = e;
    }
    const int dup = low >= 0 ? low : any;
    for (int k = 0; k < K; ++k) {
        if (keep[k]) wq[k] = wq[k] / (sum + 1e-20f) * scale;
        else tp[k] = dup, wq[k] = 0.0f;
    }
    for (int a = 1; a < K; ++a) {   // ascending expert order, the weights along
        const int x = tp[a];
        const float wx = wq[a];
        int b = a - 1;
        for (; b >= 0 && tp[b] > x; --b) tp[b + 1] = tp[b], wq[b + 1] = wq[b];
        tp[b + 1] = x, wq[b + 1] = wx;
    }
}

__global__ void gather_f16_kernel(const float* x, const int* idx, int n, int C, uint16_t* y) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) n * C) return;
    y[i] = f2h(x[(size_t) idx[i / C] * C + i % C]);
}

__global__ void swiglu_cap_kernel(const uint16_t* gu, int n, int F, const float* sg, const float* su, float gcap,
                                  float ucap, uint16_t* h) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) n * F) return;
    const size_t r = i / F, c = i % F;
    const float g = h2f(gu[r * 2 * F + c]) * sg[r];
    const float u = h2f(gu[r * 2 * F + F + c]) * su[r];
    h[i] = f2h(gcap * tanhf(g / gcap) * (1.0f / (1.0f + expf(-g))) * ucap * tanhf(u / ucap));
}

__global__ void moe_combine_kernel(const uint16_t* y, const int* inv, const float* wt, int T, int K, int C, float* out,
                                   bool add) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) T * C) return;
    const size_t t = i / C, c = i % C;
    float a = 0.0f;
    for (int k = 0; k < K; ++k) a += wt[t * K + k] * h2f(y[(size_t) inv[t * K + k] * C + c]);
    out[i] = add ? out[i] + a : a;
}

__global__ void swiglu_cap_f32_kernel(const float* gu, int n, int F, const float* sg, const float* su, float gcap,
                                      float ucap, uint16_t* h) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) n * F) return;
    const size_t r = i / F, c = i % F;
    const float g = gu[r * 2 * F + c] * sg[r];
    const float u = gu[r * 2 * F + F + c] * su[r];
    h[i] = f2h(gcap * tanhf(g / gcap) * (1.0f / (1.0f + expf(-g))) * ucap * tanhf(u / ucap));
}

// one token's moe_combine_f32 and the conv4_res after it in one launch: out = conv(sum_k wt[k] y[inv[k]]) + res
__global__ void moe_combine_conv_kernel(const float* __restrict__ y, const int* __restrict__ inv,
                                        const float* __restrict__ wt, int K, int C, float* hist,
                                        const float* __restrict__ w, const float* res, float* out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float a = 0.0f;
    for (int k = 0; k < K; ++k) a += wt[k] * y[(size_t) inv[k] * C + c];
    const float h0 = hist[c], h1 = hist[(size_t) C + c], h2 = hist[(size_t) 2 * C + c];
    const float* wc = w + (size_t) c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float b = w0 * h0 + w1 * h1 + w2 * h2 + w3 * a;
    if (res) b += res[c];
    out[c] = b;
    hist[c] = h1;
    hist[(size_t) C + c] = h2;
    hist[(size_t) 2 * C + c] = a;
}
__global__ void moe_combine_f32_kernel(const float* y, const int* inv, const float* wt, int T, int K, int C, float* out,
                                       bool add) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) T * C) return;
    const size_t t = i / C, c = i % C;
    float a = 0.0f;
    for (int k = 0; k < K; ++k) a += wt[t * K + k] * y[(size_t) inv[t * K + k] * C + c];
    out[i] = add ? out[i] + a : a;
}

__global__ void add_kernel(const float* a, const float* b, size_t n, float* y) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}
__global__ void to_f16_kernel(const float* x, size_t n, uint16_t* y) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = f2h(x[i]);
}

__global__ void to_f16_limbs_kernel(const float* x, size_t n, uint16_t* y) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint16_t hi = f2h(x[i]);
    y[i] = hi, y[n + i] = f2h(x[i] - h2f(hi));
}
__global__ void softcap_kernel(float* x, size_t n, float cap) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}

// The loop's message gates, up to three (a layer's q, k and v inputs) in two launches that spread over the SMs.
// sc [n][T][2 R + 2]: per gate and token, the two halves of each g before the norms (D's x columns . x, its m columns
// . m), then the two sums of squares.
struct LoopGateArgs {
    const float *x[3], *m[3], *D[3], *F[3], *G[3];
    float* y[3];
};
constexpr int kLoopRankMax = 128;
// (1) a block a rank (128 threads): its two dots; rank 0's block also stores the sums of squares
__global__ void loop_gate_dots_kernel(LoopGateArgs a, int T, int C, int R, float* sc) {
    __shared__ float sh[4][4];
    const int r = blockIdx.x, j = blockIdx.y, t = blockIdx.z, tid = threadIdx.x, warp = tid >> 5;
    const float* xr = a.x[j] + (size_t) t * C;
    const float* mr = a.m[j] + (size_t) t * C;
    const float* dr = a.D[j] + (size_t) r * 2 * C;
    float ax = 0.0f, am = 0.0f, sx = 0.0f, sm = 0.0f;
    for (int c = tid; c < C; c += 128) {
        const float xv = xr[c], mv = mr[c];
        ax += dr[c] * xv, am += dr[C + c] * mv;
        sx += xv * xv, sm += mv * mv;
    }
    ax = wsum(ax), am = wsum(am), sx = wsum(sx), sm = wsum(sm);
    if ((tid & 31) == 0) sh[warp][0] = ax, sh[warp][1] = am, sh[warp][2] = sx, sh[warp][3] = sm;
    __syncthreads();
    if (tid == 0) {
        float* o = sc + ((size_t) j * T + t) * (2 * R + 2);
        o[2 * r] = sh[0][0] + sh[1][0] + sh[2][0] + sh[3][0];
        o[2 * r + 1] = sh[0][1] + sh[1][1] + sh[2][1] + sh[3][1];
        if (r == 0) {
            o[2 * R] = sh[0][2] + sh[1][2] + sh[2][2] + sh[3][2];
            o[2 * R + 1] = sh[0][3] + sh[1][3] + sh[2][3] + sh[3][3];
        }
    }
}
// (2) y = (1 - tanh(F g)) x + tanh(G g) m, F and G by rank ([R][C]).  A block is 32 channels of up to 8 tokens: its
// 8 warps copy the channels' R rows of F and G into shared memory (the rows spread over the warps, a warp's loads all
// issued at once - one thread a channel walking the rows itself left the loads in a chain on 27 blocks: 35 us a visit
// on a V100), then warp w takes token w, a thread a channel and its two sums over r in order: the same per-element
// math as before, so the same bits.  y may be x (x's sums were taken in (1)); a thread reads its own element first.
constexpr int kGateCh = 32, kGateWarps = 8, kGateRows = kLoopRankMax / kGateWarps;
__global__ void __launch_bounds__(kGateWarps * 32) loop_gate_apply_kernel(LoopGateArgs a, int T, int C, int R,
                                                                          float eps, const float* __restrict__ sc) {
    extern __shared__ float sh_lg[];
    float* sF = sh_lg;                          // [R][kGateCh]
    float* sG = sF + (size_t) R * kGateCh;      // [R][kGateCh]
    float* sg = sG + (size_t) R * kGateCh;      // [kGateWarps][R]: the tokens' g
    const int j = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int c = (int) blockIdx.x * kGateCh + lane, t0 = (int) blockIdx.z * kGateWarps;
    const int nt = min(kGateWarps, T - t0);
    {
        const float* F = a.F[j];
        const float* G = a.G[j];
        float vf[kGateRows], vg[kGateRows];
#pragma unroll
        for (int q = 0; q < kGateRows; ++q) {
            const int r = warp + q * kGateWarps;
            const bool in = r < R && c < C;
            vf[q] = in ? __ldg(F + (size_t) r * C + c) : 0.0f;
            vg[q] = in ? __ldg(G + (size_t) r * C + c) : 0.0f;
        }
#pragma unroll
        for (int q = 0; q < kGateRows; ++q) {
            const int r = warp + q * kGateWarps;
            if (r < R) sF[r * kGateCh + lane] = vf[q], sG[r * kGateCh + lane] = vg[q];
        }
    }
    for (int i = tid; i < nt * R; i += kGateWarps * 32) {
        const int tt = i / R, r = i - tt * R;
        const float* o = sc + ((size_t) j * T + t0 + tt) * (2 * R + 2);
        const float rx = rsqrtf(o[2 * R] / (float) C + eps), rm = rsqrtf(o[2 * R + 1] / (float) C + eps);
        sg[tt * R + r] = rx * o[2 * r] + rm * o[2 * r + 1];
    }
    __syncthreads();
    if (warp >= nt || c >= C) return;
    const float* g = sg + warp * R;
    float f = 0.0f, gn = 0.0f;
    for (int r = 0; r < R; ++r) {
        const float gv = g[r];
        f += sF[r * kGateCh + lane] * gv, gn += sG[r * kGateCh + lane] * gv;
    }
    const size_t i = (size_t) (t0 + warp) * C + c;
    a.y[j][i] = (1.0f - tanhf(f)) * a.x[j][i] + tanhf(gn) * a.m[j][i];
}
// ---- sampling: the largest logits found on the device - the host gets a thousand or two candidates and not the
// vocabulary (copying 200,000 logits out and sorting them was 0.8 ms a token).  A histogram of the values a block,
// the bin from which the bins hold K values at least, the values of those bins gathered.
constexpr int kCandBins = 1024;
__device__ __forceinline__ int cand_bin(float x, float lo, float inv_w) {
    return min(kCandBins - 1, max(0, (int) ((x - lo) * inv_w)));
}
__global__ void cand_hist_kernel(const float* __restrict__ x, int n, float lo, float inv_w, int per,
                                 int* __restrict__ part) {
    __shared__ int h[kCandBins];
    for (int j = threadIdx.x; j < kCandBins; j += blockDim.x) h[j] = 0;
    __syncthreads();
    const int i0 = blockIdx.x * per, i1 = min(n, i0 + per);
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) atomicAdd(&h[cand_bin(x[i], lo, inv_w)], 1);
    __syncthreads();
    for (int j = threadIdx.x; j < kCandBins; j += blockDim.x) part[(size_t) blockIdx.x * kCandBins + j] = h[j];
}
// a thread a bin (kCandBins threads): head[1] = the bin from which the bins hold K values (0 if they all hold
// fewer), head[0] = 0 (the gathered count starts there)
__global__ void cand_threshold_kernel(const int* __restrict__ part, int n_part, int K, int* head) {
    __shared__ int cnt[kCandBins];
    __shared__ int wcnt[kCandBins / 32];
    const int j = threadIdx.x, lane = j & 31, warp = j >> 5;
    int c = 0;
    for (int b = 0; b < n_part; ++b) c += part[(size_t) b * kCandBins + j];
    cnt[j] = c;
    int ws = c;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, o);
    if (lane == 0) wcnt[warp] = ws;
    __syncthreads();
    int above = 0;   // the values of the bins over this one
    for (int w = warp + 1; w < kCandBins / 32; ++w) above += wcnt[w];
    for (int i = j + 1; i < (warp + 1) * 32; ++i) above += cnt[i];
    if (above < K && above + c >= K) head[1] = j;
    if (j == 0) {
        head[0] = 0;
        if (above + c < K) head[1] = 0;
    }
}
__global__ void cand_gather_kernel(const float* __restrict__ x, int n, float lo, float inv_w, int cap, int* head,
                                   int* idx, float* val) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    if (cand_bin(v, lo, inv_w) < head[1]) return;
    const int at = atomicAdd(head, 1);
    if (at < cap) idx[at] = i, val[at] = v;
}

// The gates of a chunk of tokens: their two products (g = D [rms(x); rms(m)], then F g and G g) are matrix products
// taken outside, and these are what is left.  (1) g [T][R] = a1 / rms(x) + a2 / rms(m), a1 = x D_x^T and
// a2 = m D_m^T; a block a token.
__global__ void loop_gate_mix_kernel(const float* __restrict__ x, const float* __restrict__ m,
                                     const float* __restrict__ a1, const float* __restrict__ a2, int C, int R, float eps,
                                     float* __restrict__ g) {
    __shared__ float sh[kBlk];
    const int t = blockIdx.x, tid = threadIdx.x;
    const float* xr = x + (size_t) t * C;
    const float* mr = m + (size_t) t * C;
    float sx = 0.0f, sm = 0.0f;
    for (int c = tid; c < C; c += kBlk) {
        const float xv = xr[c], mv = mr[c];
        sx += xv * xv, sm += mv * mv;
    }
    sx = bsum(sx, sh), sm = bsum(sm, sh);
    if (tid < R) {
        const float rx = rsqrtf(sx / (float) C + eps), rm = rsqrtf(sm / (float) C + eps);
        g[(size_t) t * R + tid] = rx * a1[(size_t) t * R + tid] + rm * a2[(size_t) t * R + tid];
    }
}
// (2) y = (1 - tanh f) x + tanh(gn) m, f = g F and gn = g G; y may be x
__global__ void loop_gate_blend_kernel(const float* x, const float* m, const float* __restrict__ f,
                                       const float* __restrict__ gn, size_t n, float* y) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = (1.0f - tanhf(f[i])) * x[i] + tanhf(gn[i]) * m[i];
}

// ---- the decodes: value v of a run of blocks, ggml's dequantize_row_* arithmetic

__host__ __device__ __forceinline__ float ue4m3(uint8_t x) {   // ggml_ue4m3_to_fp32 (branchless bit-ops)
    const uint32_t e = (x >> 3) & 0xFu;
    const uint32_t m = x & 7u;
    const float norm_f = bits_to_float(((e + 119u) << 23) | (m << 20));
    const float sub_f = (float) m * 0x1.0p-10f;
    const float v = (e == 0u) ? sub_f : norm_f;
    return (x == 0x7Fu) ? 0.0f : v;
}
// (IK2_E4LUT: the same 256 values in the constant bank, so a sub-block's scale is one uniform load instead of five
//  integer ops and a branch.  Filled from ue4m3() itself (set_e4lut below), so the table cannot drift from the decode;
//  the kernel test asserts all 256 entries equal, which is what makes IK2_E4LUT=1 byte-identical by construction.)
__constant__ float c_e4m3[256];
__constant__ int g_e4lut = 0;
__device__ __forceinline__ float ue4m3x(uint8_t x) { return g_e4lut ? c_e4m3[x] : ue4m3(x); }
__global__ void e4lut_probe_kernel(unsigned* out) {   // (the 256 values the dot would read, as bits: the test's check)
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 256) out[i] = __float_as_uint(ue4m3x((uint8_t) i));
}

// IQ3_XXS / IQ4_XS tables: ggml's (ik2_iq_tables.h), the device copy read with __ldg, the host copy on the host.
__host__ __device__ __forceinline__ uint32_t iq3xxs_grid_at(int i) {
#ifdef __CUDA_ARCH__
    return __ldg(ik2_iq::dev::iq3xxs_grid + i);
#else
    return ik2_iq::host::iq3xxs_grid[i];
#endif
}
__host__ __device__ __forceinline__ int iq4nl_at(int i) {
#ifdef __CUDA_ARCH__
    return ik2_iq::dev::kvalues_iq4nl[i];
#else
    return ik2_iq::host::kvalues_iq4nl[i];
#endif
}
// IQ2_XXS / IQ2_XS / IQ2_S / IQ3_S grids: 8 values a uint64 (IQ3_S: 4 a uint32), ggml's own tables
__host__ __device__ __forceinline__ uint64_t iq2xxs_grid_at(int i) {
#ifdef __CUDA_ARCH__
    return __ldg(ik2_iq::dev::iq2xxs_grid + i);
#else
    return ik2_iq::host::iq2xxs_grid[i];
#endif
}
__host__ __device__ __forceinline__ uint64_t iq2xs_grid_at(int i) {
#ifdef __CUDA_ARCH__
    return __ldg(ik2_iq::dev::iq2xs_grid + i);
#else
    return ik2_iq::host::iq2xs_grid[i];
#endif
}
__host__ __device__ __forceinline__ uint64_t iq2s_grid_at(int i) {
#ifdef __CUDA_ARCH__
    return __ldg(ik2_iq::dev::iq2s_grid + i);
#else
    return ik2_iq::host::iq2s_grid[i];
#endif
}
__host__ __device__ __forceinline__ uint32_t iq3s_grid_at(int i) {
#ifdef __CUDA_ARCH__
    return __ldg(ik2_iq::dev::iq3s_grid + i);
#else
    return ik2_iq::host::iq3s_grid[i];
#endif
}
// Q3_K's 6-bit scales (ggml's dequantize_row_q3_K's unpacked aux[]): is 0..15, -32 kept
__host__ __device__ __forceinline__ int q3k_scale(const uint8_t* sc, int is) {
    const int lo = is < 8 ? sc[is] & 15 : sc[is - 8] >> 4;
    const int hi = (sc[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}
// Q4_K / Q5_K's packaged 6-bit scale and min j (ggml's get_scale_min_k4), q: the block's scales [12]
__host__ __device__ __forceinline__ void q4k_scale(const uint8_t* q, int j, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// ggml's ksigns_iq2xs[s]: the 7 sign bits plus an 8th that makes the count of set bits even
__host__ __device__ __forceinline__ uint32_t iq_signs8(uint32_t s7) {
#ifdef __CUDA_ARCH__
    return s7 | ((uint32_t) (__popc(s7) & 1) << 7);
#else
    uint32_t p = s7 ^ (s7 >> 4);   // (the parity by folding: no GNU builtin, no C++20 <bit> - MSVC builds this too)
    p ^= p >> 2;
    p ^= p >> 1;
    return s7 | (p & 1) << 7;
#endif
}

__host__ __device__ inline float decode_value(int type, const uint8_t* blocks, size_t v) {
    if (type == kNVFP4) {
        const int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        const uint8_t* b = blocks + (v / 64) * 36;
        const int i = (int) (v % 64), sb = i / 16, j = i % 16;
        const uint8_t byte = b[4 + sb * 8 + (j & 7)];
        return (float) kv[j < 8 ? (byte & 0xF) : (byte >> 4)] * ue4m3(b[sb]);
    }
    if (type == kQ8_0) {
        const uint8_t* b = blocks + (v / 32) * 34;
        const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
        return d * (float) (int8_t) b[2 + v % 32];
    }
    if (type == kQ6_K) {   // ql [128], qh [64], scales int8 [16], d
        const uint8_t* b = blocks + (v / 256) * 210;
        const int i = (int) (v % 256), n = i / 128, lq = i % 128, qd = lq / 32, l = lq % 32;
        const uint8_t* ql = b + n * 64;
        const uint8_t* qh = b + 128 + n * 32;
        const int8_t* sc = (const int8_t*) b + 192 + n * 8;
        const float d = half_bits_to_float((uint16_t) (b[208] | (b[209] << 8)));
        const uint8_t lo = ql[l + ((qd & 1) ? 32 : 0)];
        const int nib = qd >= 2 ? (lo >> 4) : (lo & 0xF);
        const int q = (int8_t) (nib | (((qh[l] >> (2 * qd)) & 3) << 4)) - 32;
        return d * (float) sc[l / 16 + 2 * qd] * (float) q;
    }
    if (type == kIQ3_XXS) {   // d, qs [64] grid indices, [8] u32 scale (top 4 bits) + 4 x 7 sign bits
        const uint8_t* b = blocks + (v / 256) * 98;
        const int i = (int) (v % 256), ib32 = i / 32, l = (i % 32) / 8, j = i % 8;
        const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
        const uint8_t* q = b + 2 + 64 + 4 * ib32;
        const uint32_t aux = (uint32_t) q[0] | ((uint32_t) q[1] << 8) | ((uint32_t) q[2] << 16) | ((uint32_t) q[3] << 24);
        const float db = d * (0.5f + (float) (aux >> 28)) * 0.5f;
        const uint32_t signs = iq_signs8((aux >> (7 * l)) & 127u);
        const uint32_t g = iq3xxs_grid_at(b[2 + 8 * ib32 + 2 * l + (j >> 2)]);
        const float w = (float) ((g >> (8 * (j & 3))) & 0xFFu);
        return db * w * ((signs >> j) & 1u ? -1.0f : 1.0f);
    }
    if (type == kIQ4_XS) {   // d, scales_h, scales_l [4], qs [128]
        const uint8_t* b = blocks + (v / 256) * 136;
        const int i = (int) (v % 256), ib = i / 32, j = i % 32;
        const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
        const uint32_t sh = (uint32_t) b[2] | ((uint32_t) b[3] << 8);
        const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (int) (((sh >> (2 * ib)) & 3u) << 4);
        const uint8_t q = b[8 + 16 * ib + (j & 15)];
        return d * (float) (ls - 32) * (float) iq4nl_at(j < 16 ? (q & 0xF) : (q >> 4));
    }
    if (type == kQ5_K) {   // d, dmin, scales [12], qh [32], qs [128]
        const uint8_t* b = blocks + (v / 256) * 176;
        const int i = (int) (v % 256), j64 = i / 64, half = (i % 64) / 32, l = i % 32;
        const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
        const float mn = half_bits_to_float((uint16_t) (b[2] | (b[3] << 8)));
        const uint8_t* q = b + 4;
        const int is = 2 * j64 + half;
        int sc, m;
        if (is < 4) {
            sc = q[is] & 63, m = q[is + 4] & 63;
        } else {
            sc = (q[is + 4] & 0xF) | ((q[is - 4] >> 6) << 4), m = (q[is + 4] >> 4) | ((q[is] >> 6) << 4);
        }
        const uint8_t lo = b[48 + 32 * j64 + l];
        const int hb = (b[16 + l] >> (2 * j64 + half)) & 1;
        const int val = (half ? (lo >> 4) : (lo & 0xF)) + (hb ? 16 : 0);
        return d * (float) sc * (float) val - mn * (float) m;
    }
    if (type == kQ5_0) {   // d, qh [4] (value j < 16 its bit j, value j + 16 its bit j + 16), qs [16] (nibbles)
        const uint8_t* b = blocks + (v / 32) * 22;
        const int i = (int) (v % 32), j = i % 16, hi = i / 16;
        const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
        const uint32_t qh = (uint32_t) b[2] | ((uint32_t) b[3] << 8) | ((uint32_t) b[4] << 16) | ((uint32_t) b[5] << 24);
        const uint8_t q = b[6 + j];
        const int x = (hi ? (int) (q >> 4) : (int) (q & 0xF)) | (int) (((qh >> (hi ? j + 16 : j)) & 1u) << 4);
        return d * (float) (x - 16);
    }
    if (type == kQ3_K) {   // hmask [32] (the 3rd bit), qs [64] (2 bits), scales [12] (6 bits), d
        const uint8_t* b = blocks + (v / 256) * 110;
        const int i = (int) (v % 256), n = i / 128, j = (i % 128) / 32, l = i % 32;
        const float d = half_bits_to_float((uint16_t) (b[108] | (b[109] << 8)));
        const int sc = q3k_scale(b + 96, 8 * n + 2 * j + (l < 16 ? 0 : 1));
        const int q = (b[32 + 32 * n + l] >> (2 * j)) & 3;
        return d * (float) sc * (float) ((b[l] >> (4 * n + j)) & 1 ? q : q - 4);
    }
    if (type == kQ4_K) {   // d, dmin, scales [12] (6 bits), qs [128] (nibbles)
        const uint8_t* b = blocks + (v / 256) * 144;
        const int i = (int) (v % 256), j64 = i / 64, half = (i % 64) / 32, l = i % 32;
        const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
        const float mn = half_bits_to_float((uint16_t) (b[2] | (b[3] << 8)));
        int sc, m;
        q4k_scale(b + 4, 2 * j64 + half, sc, m);
        const uint8_t lo = b[16 + 32 * j64 + l];
        const int val = half ? (lo >> 4) : (lo & 0xF);
        return d * (float) sc * (float) val - mn * (float) m;
    }
    if (type == kIQ2_XXS) {   // d, qs [64]: 4 x (a grid byte, then 3 sign bytes + a 4-bit scale in the top nibble)
        const uint8_t* b = blocks + (v / 256) * 66;
        const int i = (int) (v % 256), ib = i / 32, l = (i % 32) / 8, j = i % 8;
        const uint8_t* q = b + 2 + 8 * ib;
        const uint32_t aux = (uint32_t) q[4] | ((uint32_t) q[5] << 8) | ((uint32_t) q[6] << 16) |
                             ((uint32_t) q[7] << 24);
        const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
        const float db = d * (0.5f + (float) (aux >> 28)) * 0.25f;
        const uint32_t sg = iq_signs8((aux >> (7 * l)) & 127u);
        const uint64_t g = iq2xxs_grid_at(q[l]);
        return db * (float) ((g >> (8 * j)) & 0xFFu) * ((sg >> j) & 1u ? -1.0f : 1.0f);
    }
    if (type == kIQ2_XS) {   // d, qs [64] (4 x 16-bit: a 9-bit grid index + 7 sign bits), scales [8] (a nibble a half)
        const uint8_t* b = blocks + (v / 256) * 74;
        const int i = (int) (v % 256), ib = i / 32, l = (i % 32) / 8, j = i % 8;
        const uint8_t* q = b + 2 + 8 * ib + 2 * l;
        const uint32_t q16 = (uint32_t) q[0] | ((uint32_t) q[1] << 8);
        const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
        const float db = d * (0.5f + (float) ((b[66 + ib] >> (l < 2 ? 0 : 4)) & 0xF)) * 0.25f;
        const uint32_t sg = iq_signs8(q16 >> 9);
        const uint64_t g = iq2xs_grid_at((int) (q16 & 511u));
        return db * (float) ((g >> (8 * j)) & 0xFFu) * ((sg >> j) & 1u ? -1.0f : 1.0f);
    }
    if (type == kIQ2_S) {   // d, qs [64] (a grid index a byte), qh [8] (its 2 top bits), scales [8] (a nibble a half)
        const uint8_t* b = blocks + (v / 256) * 82;
        const int i = (int) (v % 256), ib = i / 32, l = (i % 32) / 8, j = i % 8;
        const int idx = (int) b[2 + 4 * ib + l] | (int) (((uint32_t) b[66 + ib] << (8 - 2 * l)) & 0x300u);
        const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
        const float db = d * (0.5f + (float) ((b[74 + ib] >> (l < 2 ? 0 : 4)) & 0xF)) * 0.25f;
        const uint32_t sg = b[34 + 4 * ib + l];
        const uint64_t g = iq2s_grid_at(idx);
        return db * (float) ((g >> (8 * j)) & 0xFFu) * ((sg >> j) & 1u ? -1.0f : 1.0f);
    }
    if (type == kIQ3_S) {   // d, qs [64], qh [8] (the 9th index bit), signs [32], scales [4] (a nibble a 32-value half)
        const uint8_t* b = blocks + (v / 256) * 110;
        const int i = (int) (v % 256), ib = i / 32, il = (i % 32) / 8, jj = i % 8;
        const uint32_t h = b[66 + ib];
        const int i1 = (int) b[2 + 8 * ib + 2 * il] | (int) ((h << (8 - 2 * il)) & 256u);
        const int i2 = (int) b[2 + 8 * ib + 2 * il + 1] | (int) ((h << (7 - 2 * il)) & 256u);
        const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
        const float dl = d * (float) (1 + 2 * ((b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF));
        const uint32_t g = iq3s_grid_at(jj < 4 ? i1 : i2);
        const uint32_t sg = b[74 + 4 * ib + il];
        return dl * (float) ((g >> (8 * (jj & 3))) & 0xFFu) * ((sg >> jj) & 1u ? -1.0f : 1.0f);
    }
    if (type == kIQ4_NL) {   // d, qs [16]: value j < 16 the low nibble of byte j, value j + 16 its high one
        const uint8_t* b = blocks + (v / 32) * 18;
        const int i = (int) (v % 32), j = i % 16;
        const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
        const uint8_t q = b[2 + j];
        return d * (float) iq4nl_at(i < 16 ? (int) (q & 0xF) : (int) (q >> 4));
    }
    return 0.0f;
}

// The input vector in shared memory, padded: value i at xp(i) = (i >> 5) * 36 + (i & 31), so every 16-float
// NVFP4 sub-block and 32-float Q8_0 block is 16-byte (float4 / LDS.128) aligned with 0 bank conflicts.
__device__ __forceinline__ int xp(int i) { return (i >> 5) * 36 + (i & 31); }
__host__ __device__ constexpr size_t xp_floats(int K) {
    return K <= 0 ? 0 : (size_t) ((K - 1) >> 5) * 36 + ((K - 1) & 31) + 1;
}

// (IK2_TUNE: the dequantised dots as fused multiply-adds.  The dots below are written as sums of products - a*x + b*y +
//  ... - which keeps every product's rounding separate and costs an add a term.  A term fused into the next (fmaf)
//  drops that add and keeps the product's own 24-bit value, so a dot of hundreds of terms lands a few ulp from the
//  engine's sum: the answers move, the formats do not.  Off (the default) the engine's own expressions run, to the
//  bit.  Set once from the host (set_tune_fma); a __constant__ read the compiler hoists out of the loops.)
__constant__ int g_tune_fma = 0;
__device__ __forceinline__ bool tune_fma() { return g_tune_fma != 0; }

// Fast register E2M1 pair decode via FP16 high-byte LUT in __byte_perm -> __half22float2:
// FP16 representations of {0, 1, 2, 3, 4, 6, 8, 12} all have low byte 0x00 and high bytes {0x00, 0x3c, 0x40, 0x42, 0x44, 0x46, 0x48, 0x4a}.
__device__ __forceinline__ float2 e2m1_pair_lo(uint32_t s) {
    const uint32_t sel = (s << 4) & 0x7070u;
    const uint32_t sgn = ((s & 8u) << 12) | ((s & 0x800u) << 20);
    return u32_to_f2(__byte_perm(0x42403c00u, 0x4a484644u, sel) | sgn);
}
__device__ __forceinline__ float2 e2m1_pair_hi(uint32_t s) {
    const uint32_t sel = s & 0x7070u;
    const uint32_t sgn = ((s & 0x80u) << 8) | ((s & 0x8000u) << 16);
    return u32_to_f2(__byte_perm(0x42403c00u, 0x4a484644u, sel) | sgn);
}

__device__ __forceinline__ float nvfp4_sub_dot_fma(uint32_t q0, uint32_t q1, float4 x0, float4 x1, float4 x2,
                                                   float4 x3) {
    const float2 w01 = e2m1_pair_lo(q0), w23 = e2m1_pair_lo(q0 >> 16);
    const float2 w45 = e2m1_pair_lo(q1), w67 = e2m1_pair_lo(q1 >> 16);
    const float2 w89 = e2m1_pair_hi(q0), wAB = e2m1_pair_hi(q0 >> 16);
    const float2 wCD = e2m1_pair_hi(q1), wEF = e2m1_pair_hi(q1 >> 16);
    // (four chains of four, one multiply to start each: the same products, each sum fused into its term)
    const float a = fmaf(w23.y, x0.w, fmaf(w23.x, x0.z, fmaf(w01.y, x0.y, w01.x * x0.x)));
    const float b = fmaf(w67.y, x1.w, fmaf(w67.x, x1.z, fmaf(w45.y, x1.y, w45.x * x1.x)));
    const float c = fmaf(wAB.y, x2.w, fmaf(wAB.x, x2.z, fmaf(w89.y, x2.y, w89.x * x2.x)));
    const float d = fmaf(wEF.y, x3.w, fmaf(wEF.x, x3.z, fmaf(wCD.y, x3.y, wCD.x * x3.x)));
    return (a + b) + (c + d);
}
__device__ __forceinline__ float nvfp4_sub_dot(uint32_t q0, uint32_t q1, float4 x0, float4 x1, float4 x2, float4 x3) {
    if (tune_fma()) return nvfp4_sub_dot_fma(q0, q1, x0, x1, x2, x3);
    const float2 w01 = e2m1_pair_lo(q0), w23 = e2m1_pair_lo(q0 >> 16);
    const float2 w45 = e2m1_pair_lo(q1), w67 = e2m1_pair_lo(q1 >> 16);
    const float2 w89 = e2m1_pair_hi(q0), wAB = e2m1_pair_hi(q0 >> 16);
    const float2 wCD = e2m1_pair_hi(q1), wEF = e2m1_pair_hi(q1 >> 16);
    return (w01.x * x0.x + w01.y * x0.y + w23.x * x0.z + w23.y * x0.w) +
           (w45.x * x1.x + w45.y * x1.y + w67.x * x1.z + w67.y * x1.w) +
           (w89.x * x2.x + w89.y * x2.y + wAB.x * x2.z + wAB.y * x2.w) +
           (wCD.x * x3.x + wCD.y * x3.y + wEF.x * x3.z + wEF.y * x3.w);
}

__device__ __forceinline__ float dot_u32_f4_fma(uint32_t q4, float4 f) {
    return fmaf((float) (int8_t) (q4 >> 24), f.w,
                fmaf((float) (int8_t) ((q4 >> 16) & 0xFFu), f.z,
                     fmaf((float) (int8_t) ((q4 >> 8) & 0xFFu), f.y, (float) (int8_t) (q4 & 0xFFu) * f.x)));
}
// (IK2_XGLOBAL: an NVFP4 gate/up row pair with the input read through global memory - L1/L2 - instead of the block's
//  staged copy in shared memory.  The fork measured this faster on a 3090 (a 128 KB staging write and barrier a block);
//  on sm_86 the balance is unknown, so it is a toggle for the bench and not a default.  The 16 values of a sub-block are
//  the same and in the same order as the staged layout (a 32-value group is identity-mapped by xp()), so the products,
//  their order and the sums are the staged path's: byte-identical by construction, only the loads move.)
__constant__ int g_xglobal = 0;
// (IK2_KV4MSE: the pack's scale by least squared error over the 128 candidate bytes, instead of amax/12)
__constant__ int g_kv4_mse = 0;
__device__ __forceinline__ void nvfp4_pair_g(const uint8_t* wg, const uint8_t* wu, const float* x, int K, float& og,
                                             float& ou) {
    const int lane = threadIdx.x & 31;
    float ag = 0.0f, au = 0.0f;
    const int nsub = K / 16;
    for (int sb = lane; sb < nsub; sb += 32) {
        const float* xp16 = x + (size_t) sb * 16;
        const float4 x0 = *(const float4*) (xp16 + 0), x1 = *(const float4*) (xp16 + 4);
        const float4 x2 = *(const float4*) (xp16 + 8), x3 = *(const float4*) (xp16 + 12);
        const size_t blk = (size_t) (sb >> 2) * 36;
        const int sub = sb & 3;
        const uint8_t* bg = wg + blk;
        const float dg = ue4m3x((uint8_t) (__ldg((const uint32_t*) bg) >> (8 * sub)));
        ag += dg * nvfp4_sub_dot(__ldg((const uint32_t*) (bg + 4 + sub * 8)),
                                 __ldg((const uint32_t*) (bg + 8 + sub * 8)), x0, x1, x2, x3);
        const uint8_t* bu = wu + blk;
        const float du = ue4m3x((uint8_t) (__ldg((const uint32_t*) bu) >> (8 * sub)));
        au += du * nvfp4_sub_dot(__ldg((const uint32_t*) (bu + 4 + sub * 8)),
                                 __ldg((const uint32_t*) (bu + 8 + sub * 8)), x0, x1, x2, x3);
    }
    og = wsum(ag), ou = wsum(au);
}
__device__ __forceinline__ bool tune_xglobal() { return g_xglobal != 0; }

// ---- IK2_KV4's codec (phase 1: INERT - nothing in the KV cache reads or writes this yet; it is the format's primitive,
//  its round-trip selftest, and the row-bytes maths the 4-bit cache will use once the windowed decode is in).
//
// The block is the NVFP4 one this tree already decodes (36 bytes / 64 values): four ue4m3 scales, one a 16-value
// sub-block, then 32 bytes of E2M1 nibbles (value i: sub-block (i >> 4) & 3, byte 4 + sub*8 + ((i & 15) >> 1), the low
// nibble for even i).  4.5 bits a value: a KV row of KD values is (KD/64)*36 bytes and stays a whole number of blocks, so
// lending - which slices and copies whole rows - needs no format tag: main.cu's g_lend.row_bytes becomes this.
__host__ __device__ __forceinline__ float kv4_code_mag(int c) {   // E2M1's magnitudes, {0,1,2,3,4,6,8,12}
    const int m = c & 7;
    return (float) (m < 5 ? m : (m == 5 ? 6 : (m == 6 ? 8 : 12)));
}
__host__ __device__ __forceinline__ float kv4_ue4m3_enc(float v) {   // round-to-nearest ue4m3 (3-bit mantissa, max 240)
    if (!(v > 0.0f)) return 0.0f;
    if (v >= 240.0f) return 240.0f;
    if (v < 0x1p-9f) return 0.0f;
    int e = 0;
    float m = frexpf(v, &e);           // v = m * 2^e, m in [0.5, 1)
    int exp = e + 6;
    int mant = (int) lroundf((m * 2.0f - 1.0f) * 8.0f);
    if (mant >= 8) mant = 0, ++exp;
    if (exp <= 0) return lroundf(v * 512.0f) / 512.0f;   // (sub-normal)
    return ldexpf(1.0f, exp - 7) * (1.0f + (float) mant / 8.0f);
}
__host__ __device__ __forceinline__ uint8_t kv4_scale_byte(float v) {   // the code whose decode is nearest v
    int best = 0;
    float bd = 1e30f;
    for (int c = 1; c < 128; ++c) {
        const float d = fabsf(ue4m3((uint8_t) c) - v);
        if (d < bd) bd = d, best = c;
    }
    return (uint8_t) best;
}
// 64 values -> 36 bytes (host and device: the same code, so the test's host pack and the cache's device pack agree)
// (an E4M3FN byte as a float, from its bits - bias 7, sub-normal m*2^-9, sign - with no library call, so the device and
//  the host cannot disagree.  The pack decodes its fp8 staging with this: e4m3fn_to_f16's device and host paths were
//  what put the device's amax at twice the host's (a 2x scale on every sub-block).)
__host__ __device__ __forceinline__ float kv4_e4m3fn(uint8_t q) {
    const int e = (q >> 3) & 0xF, m = q & 7;
    float mag;
    if (e) {   // (normal: 2^(e-7) * (1 + m/8), assembled from the float's own bits - no library call either side)
        union { uint32_t u; float f; } bits;
        bits.u = (uint32_t) ((e + 120) << 23) | ((uint32_t) m << 20);
        mag = bits.f;
    } else {
        mag = (float) m * (1.0f / 512.0f);   // (sub-normal: m * 2^-9, an exact division by a power of two)
    }
    return (q & 0x80) ? -mag : mag;
}
// (the exact ±1 Hadamard rotation, 16 points, 4 butterfly stages of pure add/sub - the same integer-ordered operations on
//  the host and the device, so the two cannot round differently.  Rotating a sub-block before quantising spreads an
//  outlier over all 16 values, which is what a single ue4m3 scale per 16 needs; the inverse is the same butterfly, and
//  the ÷16 is folded into the sub-block's scale.)
__host__ __device__ __forceinline__ void kv4_hadamard(float* v) {
#pragma unroll
    for (int h = 1; h < 16; h <<= 1)
#pragma unroll
        for (int i = 0; i < 16; i += h << 1)
#pragma unroll
            for (int j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b, v[j + h] = a - b;
            }
}
// (one 16-value sub-block: its scale byte at blk[sub] and its 8 nibble bytes at blk[4+sub*8 .. +7].  Sub-blocks touch
//  disjoint bytes, so a kernel can pack all four in parallel - which is what the write path does.)
__host__ __device__ __forceinline__ void kv4_pack_subblock(const float* xs, uint8_t* blk, int sub) {
    // (IK2_KV4's rotation: the sub-block is quantised in the Hadamard domain - `r` holds the rotated values, and amax and
    //  the codes come from them.  The reader undoes it in kv4_unpack_subblock, so both sides see the same numbers.)
    float r[16];
    for (int i = 0; i < 16; ++i) r[i] = xs[i];
    kv4_hadamard(r);
    float amax = 0.0f;
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(r[i]));
    // (the scale: with IK2_KV4MSE the one of the 128 representable ue4m3 codes whose quantisation of these 16 values has
    //  the least squared error; otherwise the amax/12 heuristic (the largest code reproduces amax exactly).  Both are
    //  integer/exponent-safe comparisons through kv4_e4m3fn and kv4_code_mag, so host and device agree bit for bit.)
    if (g_kv4_mse) {
        int bestc = 1;
        float best = 1e30f;
        for (int c = 1; c < 128; ++c) {
            const float sc = kv4_e4m3fn((uint8_t) c);
            if (!(sc > 0.0f)) continue;
            float e2 = 0.0f;
            for (int i = 0; i < 16; ++i) {
                const float q = fabsf(r[i]) / sc;
                int b2 = 0;
                float bd2 = 1e30f;
                for (int m = 0; m < 8; ++m) {
                    const float d2 = fabsf(q - kv4_code_mag(m));
                    if (d2 < bd2) bd2 = d2, b2 = m;
                }
                const float got = kv4_code_mag(b2) * sc * (r[i] < 0.0f ? -1.0f : 1.0f);
                const float e0 = got - r[i];
                e2 += e0 * e0;
            }
            if (e2 < best) best = e2, bestc = c;
        }
        blk[sub] = (uint8_t) bestc;
    } else {
        blk[sub] = kv4_scale_byte(amax / 12.0f);
    }
    const float scq = ue4m3(blk[sub]);   // (the decode the READER uses: ue4m3, the same table on both sides)
    for (int i = 0; i < 16; ++i) {
        const float q = scq > 0.0f ? fabsf(r[i]) / scq : 0.0f;  // (the ROTATED values, abs for the unsigned mag table)
        int best = 0;
        float bd = 1e30f;
        for (int c = 0; c < 8; ++c) {
            const float d = fabsf(q - kv4_code_mag(c));
            if (d < bd) bd = d, best = c;
        }
        const int code = best | (r[i] < 0.0f ? 8 : 0);
        uint8_t& by = blk[4 + sub * 8 + (i >> 1)];
        if ((i & 1) == 0) by = (uint8_t) (code & 0xF);
        else by = (uint8_t) ((by & 0x0Fu) | ((code & 0xF) << 4));
    }
}
__host__ __device__ __forceinline__ void kv4_pack_block(const float* x, uint8_t* blk) {
    for (int sub = 0; sub < 4; ++sub) kv4_pack_subblock(x + sub * 16, blk, sub);
}
// (one 16-value sub-block decoded: the codes times the sub-block's scale, then the Hadamard undone by the same butterfly -
//  the /16 folded into the scale.  Both readers (kv4_lane4 and the prefill's unpack kernel) come through here, so they
//  cannot drift from each other or from the pack.)
__host__ __device__ __forceinline__ void kv4_unpack_subblock(const uint8_t* blk, int sub, float* out16) {
    const float sc = ue4m3(blk[sub]) * (1.0f / 16.0f);
    const uint8_t* by = blk + 4 + sub * 8;
    for (int i = 0; i < 16; ++i) {
        const uint8_t b = by[i >> 1];
        const int c = (i & 1) ? (b >> 4) : (b & 0xF);
        out16[i] = kv4_code_mag(c & 7) * ((c & 8) ? -1.0f : 1.0f) * sc;
    }
    kv4_hadamard(out16);
}
__host__ __device__ __forceinline__ float kv4_unpack_value(const uint8_t* blk, int i) {
    float v16[16];
    kv4_unpack_subblock(blk, (i >> 4) & 3, v16);
    return v16[i & 15];
}
// (the kernel-side addressing: the decode kernel reads a head's 128 values as `lane*4 .. +3` from the head's
// block-aligned base.  This is that read, exactly - one function so the test can prove it equals the flat decode for
// every lane, and so the kernels have one place to call.  Well-defined because (lane*4) mod 16 is 0, 4, 8 or 12: four
// consecutive values never straddle a 16-value sub-block, so one scale byte and two nibble bytes cover them.
__host__ __device__ __forceinline__ float4 kv4_lane4(const uint8_t* row, int lane) {
    const int i = lane * 4;
    const uint8_t* blk = row + (size_t) (i >> 6) * 36;
    // (the four lanes of a sub-block share ONE 16-value inverse - lanes 0-3 read sub-block 0, 4-7 sub-block 1, and so on,
    //  so a warp's 32 lanes cover 8 sub-blocks of the head row.  The group's leader decodes it and each lane takes its own
    //  float4 by shuffle: the same numbers to the bit (the leader's registers), four decodes a group become one.)
    const int grp = lane & 3, lead = lane & ~3;
    (void) grp, (void) lead;
    // (the whole sub-block per lane: the inverse butterfly needs all 16, and a lane-shared decode (leader + __shfl_sync)
    //  measured slower and NOT bit-identical on the real kernel - the warp there is not guaranteed fully converged - so
    //  the redundant 4x decode stays; it is the safe form.)
    float v16[16];
    kv4_unpack_subblock(blk, (i >> 4) & 3, v16);
    return make_float4(v16[i & 15], v16[(i + 1) & 15], v16[(i + 2) & 15], v16[(i + 3) & 15]);
}

__global__ void kv4_unpack_kernel(const uint8_t* in, float* x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = kv4_unpack_value(in + (size_t) (i >> 6) * 36, i & 63);
}
// (the write path: a chunk's rows sit in an E4M3 staging buffer [T][KVh][D] - the existing store kernels put them there -
//  and this packs each row into the packed store.  A thread is one 16-value sub-block; the four of a block write disjoint
//  bytes, so nothing is ordered between them.)
__global__ void kv4_pack_rows_kernel(const uint8_t* __restrict__ src8, uint8_t* __restrict__ dst4, int T, int KVh, int D,
                                     int kv_cap, int pos0, int row4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int per_row = D / 16;
    if (i >= T * KVh * per_row) return;
    const int sub = i % per_row, g = (i / per_row) % KVh, t = i / (per_row * KVh);
    const int d0 = sub * 16;
    const uint8_t* srow = src8 + ((size_t) t * KVh + g) * D + d0;
    float v[16];
    for (int k = 0; k < 16; ++k) v[k] = kv4_e4m3fn(srow[k]);   // (the staging's values: the same scaled ones)
    const int slot = kv_cap > 0 ? (pos0 + t) % kv_cap : pos0 + t;
    uint8_t* blk = dst4 + (size_t) slot * row4 + (size_t) (g * D / 64) * 36;   // (the head's block base in the row)
    // (a head's D values are D/16 sub-blocks; four of them share a 36-byte block, so sub-block `sub` lives in block
    //  sub/4 at index sub%4 - the block offset is what the first draft of this line dropped)
    kv4_pack_subblock(v, blk + (size_t) (sub >> 2) * 36, sub & 3);
}
// (the prefill reader: nk rows from the packed store into the f16 window the chunked GEMM path takes, exactly as
//  unpack_kv_fp8_to_f16 does for fp8 - the scales come out in the values, so k_inv / v_inv apply as they do there)
__global__ void unpack_kv4_to_f16_kernel(const uint8_t* __restrict__ kc4, const uint8_t* __restrict__ vc4, int kv_cap,
                                         int k0, int nk, int KD, int row4, float k_inv, float v_inv,
                                         uint16_t* __restrict__ k16, uint16_t* __restrict__ v16, int kv4k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // (a (row, sub-block): the inverse butterfly needs all 16)
    const int nsub = KD / 16;
    if (i >= nk * nsub) return;
    const int r = i / nsub, sub = i % nsub;
    const int slot = kv_cap > 0 ? (k0 + r) % kv_cap : k0 + r;
    const uint8_t* kr = kc4 + (size_t) slot * (kv4k ? row4 : KD);   // (K8V4: K keeps its fp8 row)
    const uint8_t* vr = vc4 + (size_t) slot * row4;
    const size_t boff = (size_t) ((sub * 16) >> 6) * 36;
    float k16v[16], v16v[16];
    if (kv4k)
        kv4_unpack_subblock(kr + boff, sub & 3, k16v);
    else
        for (int j = 0; j < 16; ++j) k16v[j] = e4m3fn_to_f32(kr[(size_t) sub * 16 + j]);   // (the fp8 row, as it was)
    kv4_unpack_subblock(vr + boff, sub & 3, v16v);
    for (int j = 0; j < 16; ++j) {
        const size_t o = (size_t) r * KD + (size_t) sub * 16 + j;
        k16[o] = f2h(k16v[j] * k_inv);
        v16[o] = f2h(v16v[j] * v_inv);
    }
}// (the row maths the 4-bit cache will use: whole blocks a row, so a row stays individually addressable and lendable.
//  KD not a multiple of 64: the row pads up to (ceil(KD/64)*64) values and the reader ignores the pad - lending copies
//  whole rows either way, so nothing downstream needs to know.)



__device__ __forceinline__ float dot_u32_f4(uint32_t q4, float4 f) {
    if (tune_fma()) return dot_u32_f4_fma(q4, f);
    return (float) (int8_t) (q4 & 0xFFu) * f.x +
           (float) (int8_t) ((q4 >> 8) & 0xFFu) * f.y +
           (float) (int8_t) ((q4 >> 16) & 0xFFu) * f.z +
           (float) (int8_t) (q4 >> 24) * f.w;
}

__device__ __forceinline__ float q8_blk0_dot(const uint32_t* p, float4 f0, float4 f1, float4 f2, float4 f3,
                                             float4 f4, float4 f5, float4 f6, float4 f7, float& d1_out) {
    const uint32_t u0 = __ldg(p + 0), u1 = __ldg(p + 1), u2 = __ldg(p + 2), u3 = __ldg(p + 3), u4 = __ldg(p + 4);
    const uint32_t u5 = __ldg(p + 5), u6 = __ldg(p + 6), u7 = __ldg(p + 7), u8 = __ldg(p + 8);
    const float d0 = half_bits_to_float((uint16_t) (u0 & 0xFFFFu));
    float a0 = (float) (int8_t) ((u0 >> 16) & 0xFFu) * f0.x + (float) (int8_t) (u0 >> 24) * f0.y;
    a0 += dot_u32_f4(u1, make_float4(f0.z, f0.w, f1.x, f1.y));
    a0 += dot_u32_f4(u2, make_float4(f1.z, f1.w, f2.x, f2.y));
    a0 += dot_u32_f4(u3, make_float4(f2.z, f2.w, f3.x, f3.y));
    a0 += dot_u32_f4(u4, make_float4(f3.z, f3.w, f4.x, f4.y));
    a0 += dot_u32_f4(u5, make_float4(f4.z, f4.w, f5.x, f5.y));
    a0 += dot_u32_f4(u6, make_float4(f5.z, f5.w, f6.x, f6.y));
    a0 += dot_u32_f4(u7, make_float4(f6.z, f6.w, f7.x, f7.y));
    a0 += (float) (int8_t) (u8 & 0xFFu) * f7.z + (float) (int8_t) ((u8 >> 8) & 0xFFu) * f7.w;
    d1_out = half_bits_to_float((uint16_t) (u8 >> 16));
    return d0 * a0;
}

__device__ __forceinline__ float q8_blk1_dot(const uint32_t* p, float d1, float4 g0, float4 g1, float4 g2, float4 g3,
                                             float4 g4, float4 g5, float4 g6, float4 g7) {
    return d1 * (dot_u32_f4(__ldg(p + 9), g0) + dot_u32_f4(__ldg(p + 10), g1) + dot_u32_f4(__ldg(p + 11), g2) +
                 dot_u32_f4(__ldg(p + 12), g3) + dot_u32_f4(__ldg(p + 13), g4) + dot_u32_f4(__ldg(p + 14), g5) +
                 dot_u32_f4(__ldg(p + 15), g6) + dot_u32_f4(__ldg(p + 16), g7));
}


// ---- IQ3_XXS / IQ4_XS: one 32-value sub-block against 32 inputs (xv: 8 float4, the padded xs of that sub-block)

__device__ __forceinline__ float sdot4_u8_fma(uint32_t g, uint32_t s, float4 x) {
    const float w0 = __int_as_float(__float_as_int((float) (g & 0xFFu)) ^ ((s & 1u) << 31));
    const float w1 = __int_as_float(__float_as_int((float) ((g >> 8) & 0xFFu)) ^ (((s >> 1) & 1u) << 31));
    const float w2 = __int_as_float(__float_as_int((float) ((g >> 16) & 0xFFu)) ^ (((s >> 2) & 1u) << 31));
    const float w3 = __int_as_float(__float_as_int((float) (g >> 24)) ^ (((s >> 3) & 1u) << 31));
    return fmaf(w3, x.w, fmaf(w2, x.z, fmaf(w1, x.y, w0 * x.x)));
}
__device__ __forceinline__ float sdot4_u8(uint32_t g, uint32_t s, float4 x) {   // bytes of g, sign bit k of s
    if (tune_fma()) return sdot4_u8_fma(g, s, x);
    return __int_as_float(__float_as_int((float) (g & 0xFFu) * x.x) ^ ((s & 1u) << 31)) +
           __int_as_float(__float_as_int((float) ((g >> 8) & 0xFFu) * x.y) ^ (((s >> 1) & 1u) << 31)) +
           __int_as_float(__float_as_int((float) ((g >> 16) & 0xFFu) * x.z) ^ (((s >> 2) & 1u) << 31)) +
           __int_as_float(__float_as_int((float) (g >> 24) * x.w) ^ (((s >> 3) & 1u) << 31));
}
// block b (98 bytes, 2-aligned), sub-block ib32
__device__ __forceinline__ float iq3xxs_sub_dot(const uint8_t* b, int ib32, const float4 (&xv)[8]) {
    const float d = half_bits_to_float(__ldg((const uint16_t*) b));
    const uint16_t* qs = (const uint16_t*) (b + 2 + 8 * ib32);
    const uint16_t* sp = (const uint16_t*) (b + 66 + 4 * ib32);
    const uint32_t aux = (uint32_t) __ldg(sp) | ((uint32_t) __ldg(sp + 1) << 16);
    float a = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t qq = __ldg(qs + l);
        const uint32_t g1 = __ldg(ik2_iq::dev::iq3xxs_grid + (qq & 0xFFu));
        const uint32_t g2 = __ldg(ik2_iq::dev::iq3xxs_grid + (qq >> 8));
        const uint32_t sg = iq_signs8((aux >> (7 * l)) & 127u);
        a += sdot4_u8(g1, sg, xv[2 * l]) + sdot4_u8(g2, sg >> 4, xv[2 * l + 1]);
    }
    return d * (0.5f + (float) (aux >> 28)) * 0.5f * a;
}
// IQ4_NL values of the 4 low (hi = false) or high nibbles of the bytes of w, as 4 int8 in a u32
__device__ __forceinline__ uint32_t iq4nl_lut4(uint32_t w, bool hi) {
    const uint32_t t = (hi ? (w >> 4) : w) & 0x0F0F0F0Fu;
    const uint32_t x = t | (t >> 4);
    const uint32_t sel = (x & 0xFFu) | ((x >> 8) & 0xFF00u);
    const uint32_t T0 = 0xBFAD9881u, T1 = 0xF6EADDCFu, T2 = 0x26190D01u, T3 = 0x71594535u;
    const uint32_t lo = __byte_perm(T0, T1, sel & 0x7777u), hv = __byte_perm(T2, T3, sel & 0x7777u);
    const uint32_t m = ((t >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~m) | (hv & m);
}
// block b (136 bytes, 4-aligned), sub-block ib
__device__ __forceinline__ float iq4xs_sub_dot(const uint8_t* b, int ib, const float4 (&xv)[8]) {
    const uint32_t h = __ldg((const uint32_t*) b), sl = __ldg((const uint32_t*) (b + 4));
    const float d = half_bits_to_float((uint16_t) (h & 0xFFFFu));
    const int ls = (int) ((sl >> (4 * ib)) & 0xFu) | (int) (((h >> (16 + 2 * ib)) & 3u) << 4);
    const uint32_t* q = (const uint32_t*) (b + 8 + 16 * ib);
    float a = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t w = __ldg(q + k);
        a += dot_u32_f4(iq4nl_lut4(w, false), xv[k]) + dot_u32_f4(iq4nl_lut4(w, true), xv[4 + k]);
    }
    return d * (float) (ls - 32) * a;
}
__device__ __forceinline__ void load_xv8(const float* x, float4 (&xv)[8]) {
#pragma unroll
    for (int k = 0; k < 8; ++k) xv[k] = *(const float4*) (x + 4 * k);
}
// ... from a row of unknown alignment (row_dot_multi's dense inputs)
__device__ __forceinline__ void load_xv8_any(const float* x, float4 (&xv)[8]) {
    if (((uintptr_t) x & 15) == 0) {
        load_xv8(x, xv);
        return;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) xv[k] = make_float4(x[4 * k], x[4 * k + 1], x[4 * k + 2], x[4 * k + 3]);
}
__device__ __forceinline__ void load_xv8_any(const uint16_t* x, float4 (&xv)[8]) {
#pragma unroll
    for (int k = 0; k < 8; ++k)
        xv[k] = make_float4(h2f(__ldg(x + 4 * k)), h2f(__ldg(x + 4 * k + 1)), h2f(__ldg(x + 4 * k + 2)),
                            h2f(__ldg(x + 4 * k + 3)));
}
// a uint32 of four bytes (the odd block sizes - 18, 22, 66, 74, 82, 110 - leave rows at any alignment)
__device__ __forceinline__ uint32_t ld4u(const uint8_t* p) {
    if (((uintptr_t) p & 3) == 0) return __ldg((const uint32_t*) p);
    return (uint32_t) __ldg(p) | ((uint32_t) __ldg(p + 1) << 8) | ((uint32_t) __ldg(p + 2) << 16) |
           ((uint32_t) __ldg(p + 3) << 24);
}
__device__ __forceinline__ float sum_f4x8(const float4 (&xv)[8]) {
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) s += xv[k].x + xv[k].y + xv[k].z + xv[k].w;
    return s;
}
// the types whose 32-value sub-blocks the two helpers below read (a Q5_0 / IQ4_NL block: one them)
__device__ __host__ __forceinline__ bool sub32_type(int type) {
    return type == kQ5_0 || type == kIQ4_NL || type == kQ3_K || type == kQ4_K || type == kIQ2_XXS ||
           type == kIQ2_XS || type == kIQ2_S || type == kIQ3_S;
}
// One 32-value sub-block (sb: its index in the row) of `type` from w against those 32 inputs (xv: 8 float4): the sum of
// the products.  Block layouts (raw bytes, ggml's): Q5_0: d, qh [4], qs [16]; IQ4_NL: d, qs [16]; Q3_K: hmask [32],
// qs [64], scales [12], d; Q4_K: d, dmin, scales [12], qs [128]; IQ2_XXS: d, qs [64]; IQ2_XS: d, qs [64], scales [8];
// IQ2_S: d, qs [64], qh [8], scales [8]; IQ3_S: d, qs [64], qh [8], signs [32], scales [4].
__device__ __forceinline__ float sub32_dot(int type, const uint8_t* w, int sb, const float4 (&xv)[8]) {
    if (type == kQ5_0) {   // value j < 16 the low nibble of byte j (its 5th bit qh's bit j), j + 16 the high one (bit j + 16)
        const uint8_t* b = w + (size_t) sb * 22;
        const float d = half_bits_to_float((uint16_t) (__ldg(b) | (__ldg(b + 1) << 8)));
        const uint32_t qh = ld4u(b + 2);
        float aq = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q4 = ld4u(b + 6 + 4 * k);
            const uint32_t tl = (qh >> (4 * k)) & 0xFu, th = (qh >> (16 + 4 * k)) & 0xFu;
            // (4 consecutive 5th bits -> bit 4 of each of the 4 bytes)
            const uint32_t hl = ((tl & 1u) | ((tl & 2u) << 7) | ((tl & 4u) << 14) | ((tl & 8u) << 21)) << 4;
            const uint32_t hh = ((th & 1u) | ((th & 2u) << 7) | ((th & 4u) << 14) | ((th & 8u) << 21)) << 4;
            const uint32_t lo = (q4 & 0x0F0F0F0Fu) | hl;
            const uint32_t hi = ((q4 >> 4) & 0x0F0F0F0Fu) | hh;
            aq += dot_u32_f4(lo, xv[k]) + dot_u32_f4(hi, xv[4 + k]);
        }
        return d * (aq - 16.0f * sum_f4x8(xv));
    }
    if (type == kIQ4_NL) {   // as IQ4_XS's sub-block, a block of its own
        const uint8_t* b = w + (size_t) sb * 18;
        const float d = half_bits_to_float((uint16_t) (__ldg(b) | (__ldg(b + 1) << 8)));
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q4 = ld4u(b + 2 + 4 * k);
            a += dot_u32_f4(iq4nl_lut4(q4, false), xv[k]) + dot_u32_f4(iq4nl_lut4(q4, true), xv[4 + k]);
        }
        return d * a;
    }
    if (type == kQ3_K) {   // sub-block ib32: n = ib32 >> 2, j = ib32 & 3 (the 2-bit shift); the min its hmask bit
        const uint8_t* b = w + (size_t) (sb >> 3) * 110;
        const int ib32 = sb & 7, n = ib32 >> 2, j = ib32 & 3, bit = 4 * n + j;
        const float d = half_bits_to_float((uint16_t) (b[108] | (b[109] << 8)));
        const float dl0 = d * (float) q3k_scale(b + 96, 8 * n + 2 * j);
        const float dl1 = d * (float) q3k_scale(b + 96, 8 * n + 2 * j + 1);
        const uint8_t* q = b + 32 + 32 * n;
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t q4 = ld4u(q + 4 * k);
            const uint32_t neg = ((~ld4u(b + 4 * k)) >> bit) & 0x01010101u;   // (the hmask bit clear: -4)
            const uint32_t v = ((q4 >> (2 * j)) & 0x03030303u) | (neg * 0xFCu);
            (k < 4 ? a0 : a1) += dot_u32_f4(v, xv[k]);
        }
        return dl0 * a0 + dl1 * a1;
    }
    if (type == kQ4_K) {   // sub-block ib: its 32 bytes' low (even ib) or high nibbles at b + 16 + 32 (ib >> 1)
        const uint8_t* b = w + (size_t) (sb >> 3) * 144;
        const int ib = sb & 7;
        const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
        const float mn = half_bits_to_float((uint16_t) (b[2] | (b[3] << 8)));
        int sc, m;
        q4k_scale(b + 4, ib, sc, m);
        const int sh = 4 * (ib & 1);
        const uint8_t* q = b + 16 + 32 * (ib >> 1);
        float aq = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) aq += dot_u32_f4((ld4u(q + 4 * k) >> sh) & 0x0F0F0F0Fu, xv[k]);
        return d * (float) sc * aq - mn * (float) m * sum_f4x8(xv);
    }
    if (type == kIQ2_XXS) {   // sub-block ib32: 4 grid bytes, then 3 sign bytes + the scale in the top nibble
        const uint8_t* b = w + (size_t) (sb >> 3) * 66;
        const uint8_t* q = b + 2 + 8 * (sb & 7);
        const uint32_t aux = ld4u(q + 4);
        const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
        float a = 0.0f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = iq2xxs_grid_at(q[l]);
            const uint32_t sg = iq_signs8((aux >> (7 * l)) & 127u);
            a += sdot4_u8((uint32_t) g, sg, xv[2 * l]) + sdot4_u8((uint32_t) (g >> 32), sg >> 4, xv[2 * l + 1]);
        }
        return d * (0.5f + (float) (aux >> 28)) * 0.25f * a;
    }
    if (type == kIQ2_XS || type == kIQ2_S) {   // (a 4-bit scale a half: l < 2 the low nibble)
        const bool xs = type == kIQ2_XS;
        const uint8_t* b = w + (size_t) (sb >> 3) * (xs ? 74 : 82);
        const int ib = sb & 7;
        const uint8_t* q = b + 2 + (xs ? 8 * ib : 4 * ib);
        const uint32_t sc = b[xs ? 66 + ib : 74 + ib];
        const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint64_t g;
            uint32_t sg;
            if (xs) {   // a 16-bit entry: a 9-bit grid index + 7 sign bits
                const uint32_t q16 = (uint32_t) q[2 * l] | ((uint32_t) q[2 * l + 1] << 8);
                g = iq2xs_grid_at((int) (q16 & 511u));
                sg = iq_signs8(q16 >> 9);
            } else {   // a grid byte + its 2 top bits in qh, the signs a byte
                g = iq2s_grid_at((int) q[l] | (int) (((uint32_t) b[66 + ib] << (8 - 2 * l)) & 0x300u));
                sg = b[34 + 4 * ib + l];
            }
            const float v = sdot4_u8((uint32_t) g, sg, xv[2 * l]) + sdot4_u8((uint32_t) (g >> 32), sg >> 4, xv[2 * l + 1]);
            (l < 2 ? a0 : a1) += v;
        }
        return d * 0.25f * ((0.5f + (float) (sc & 15)) * a0 + (0.5f + (float) (sc >> 4)) * a1);
    }
    {   // IQ3_S: 4 grid bytes + the 9th index bits in qh, 4 sign bytes, the scale 1 + 2 s a 32-value half
        const uint8_t* b = w + (size_t) (sb >> 3) * 110;
        const int ib = sb & 7;
        const uint8_t* q = b + 2 + 8 * ib;
        const uint32_t h = b[66 + ib];
        const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
        const float dl = d * (float) (1 + 2 * ((b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF));
        float a = 0.0f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = iq3s_grid_at((int) q[2 * l] | (int) ((h << (8 - 2 * l)) & 256u));
            const uint32_t g2 = iq3s_grid_at((int) q[2 * l + 1] | (int) ((h << (7 - 2 * l)) & 256u));
            const uint32_t sg = b[74 + 4 * ib + l];
            a += sdot4_u8(g1, sg, xv[2 * l]) + sdot4_u8(g2, sg >> 4, xv[2 * l + 1]);
        }
        return dl * a;
    }
}
// ... and the same sub-block's 32 values in y (the decodes' fast paths)
__device__ __forceinline__ void sub32_values(int type, const uint8_t* w, int sb, float* y) {
    if (type == kQ5_0) {
        const uint8_t* b = w + (size_t) sb * 22;
        const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
        const uint32_t qh = ld4u(b + 2);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int lo = (b[6 + j] & 0xF) | (int) (((qh >> j) & 1u) << 4);
            const int hi = (b[6 + j] >> 4) | (int) (((qh >> (16 + j)) & 1u) << 4);
            y[j] = d * (float) (lo - 16), y[16 + j] = d * (float) (hi - 16);
        }
    } else if (type == kIQ4_NL) {
        const uint8_t* b = w + (size_t) sb * 18;
        const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = b[2 + j];
            y[j] = d * (float) iq4nl_at(q & 0xF), y[16 + j] = d * (float) iq4nl_at(q >> 4);
        }
    } else if (type == kQ3_K) {
        const uint8_t* b = w + (size_t) (sb >> 3) * 110;
        const int ib32 = sb & 7, n = ib32 >> 2, j = ib32 & 3, bit = 4 * n + j;
        const float d = half_bits_to_float((uint16_t) (b[108] | (b[109] << 8)));
        const float dl[2] = {d * (float) q3k_scale(b + 96, 8 * n + 2 * j),
                             d * (float) q3k_scale(b + 96, 8 * n + 2 * j + 1)};
        const uint8_t* q = b + 32 + 32 * n;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int v = (q[l] >> (2 * j)) & 3;
            y[l] = dl[l / 16] * (float) ((b[l] >> bit) & 1 ? v : v - 4);
        }
    } else if (type == kQ4_K) {
        const uint8_t* b = w + (size_t) (sb >> 3) * 144;
        const int ib = sb & 7;
        const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
        const float mn = half_bits_to_float((uint16_t) (b[2] | (b[3] << 8)));
        int sc, m;
        q4k_scale(b + 4, ib, sc, m);
        const float dsc = d * (float) sc, mnm = mn * (float) m;
        const uint8_t* q = b + 16 + 32 * (ib >> 1);
#pragma unroll
        for (int l = 0; l < 32; ++l)
            y[l] = dsc * (float) ((ib & 1) ? (q[l] >> 4) : (q[l] & 0xF)) - mnm;
    } else if (type == kIQ2_XXS) {
        const uint8_t* b = w + (size_t) (sb >> 3) * 66;
        const uint8_t* q = b + 2 + 8 * (sb & 7);
        const uint32_t aux = ld4u(q + 4);
        const float db = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8))) * (0.5f + (float) (aux >> 28)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t sg = iq_signs8((aux >> (7 * l)) & 127u);
            const uint64_t g = iq2xxs_grid_at(q[l]);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                y[8 * l + j] = db * (float) ((g >> (8 * j)) & 0xFFu) * ((sg >> j) & 1u ? -1.0f : 1.0f);
        }
    } else if (type == kIQ2_XS || type == kIQ2_S) {
        const bool xs = type == kIQ2_XS;
        const uint8_t* b = w + (size_t) (sb >> 3) * (xs ? 74 : 82);
        const int ib = sb & 7;
        const uint8_t* q = b + 2 + (xs ? 8 * ib : 4 * ib);
        const uint32_t sc = b[xs ? 66 + ib : 74 + ib];
        const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
        const float db[2] = {d * (0.5f + (float) (sc & 15)) * 0.25f, d * (0.5f + (float) (sc >> 4)) * 0.25f};
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint64_t g;
            uint32_t sg;
            if (xs) {
                const uint32_t q16 = (uint32_t) q[2 * l] | ((uint32_t) q[2 * l + 1] << 8);
                g = iq2xs_grid_at((int) (q16 & 511u));
                sg = iq_signs8(q16 >> 9);
            } else {
                g = iq2s_grid_at((int) q[l] | (int) (((uint32_t) b[66 + ib] << (8 - 2 * l)) & 0x300u));
                sg = b[34 + 4 * ib + l];
            }
#pragma unroll
            for (int j = 0; j < 8; ++j)
                y[8 * l + j] = db[l / 2] * (float) ((g >> (8 * j)) & 0xFFu) * ((sg >> j) & 1u ? -1.0f : 1.0f);
        }
    } else {   // IQ3_S
        const uint8_t* b = w + (size_t) (sb >> 3) * 110;
        const int ib = sb & 7;
        const uint8_t* q = b + 2 + 8 * ib;
        const uint32_t h = b[66 + ib];
        const float dl = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8))) *
                         (float) (1 + 2 * ((b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = iq3s_grid_at((int) q[2 * l] | (int) ((h << (8 - 2 * l)) & 256u));
            const uint32_t g2 = iq3s_grid_at((int) q[2 * l + 1] | (int) ((h << (7 - 2 * l)) & 256u));
            const uint32_t sg = b[74 + 4 * ib + l];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                y[8 * l + j] = dl * (float) ((g1 >> (8 * j)) & 0xFFu) * ((sg >> j) & 1u ? -1.0f : 1.0f);
                y[8 * l + 4 + j] = dl * (float) ((g2 >> (8 * j)) & 0xFFu) * ((sg >> (4 + j)) & 1u ? -1.0f : 1.0f);
            }
        }
    }
}

// a warp's dot of one row of K values (blocks of `type` from w) with xs (shared, padded: xp), every lane gets it
__device__ float row_dot(int type, const uint8_t* w, const float* xs, int K) {
    const int lane = threadIdx.x & 31;
    float acc = 0.0f;
    if (type == kNVFP4) {
        const int nsub = K / 16;
        for (int sb = lane; sb < nsub; sb += 32) {
            const uint8_t* b = w + (size_t) (sb >> 2) * 36;
            const int sub = sb & 3;
            const float d = ue4m3x((uint8_t) (__ldg((const uint32_t*) b) >> (8 * sub)));
            const uint32_t q0 = __ldg((const uint32_t*) (b + 4 + sub * 8));
            const uint32_t q1 = __ldg((const uint32_t*) (b + 8 + sub * 8));
            const float* x = xs + (sb >> 1) * 36 + (sb & 1) * 16;
            const float4 x0 = *(const float4*) (x + 0), x1 = *(const float4*) (x + 4);
            const float4 x2 = *(const float4*) (x + 8), x3 = *(const float4*) (x + 12);
            acc += d * nvfp4_sub_dot(q0, q1, x0, x1, x2, x3);
        }
    } else if (type == kQ8_0) {
        const int nb = K / 32;
        if (((uintptr_t) w & 3) == 0) {
            for (int bi = 2 * lane; bi + 1 < nb; bi += 64) {
                const uint32_t* p = (const uint32_t*) (w + (size_t) bi * 34);
                const float* x0 = xs + bi * 36;
                const float4 f0 = *(const float4*) (x0 + 0), f1 = *(const float4*) (x0 + 4);
                const float4 f2 = *(const float4*) (x0 + 8), f3 = *(const float4*) (x0 + 12);
                const float4 f4 = *(const float4*) (x0 + 16), f5 = *(const float4*) (x0 + 20);
                const float4 f6 = *(const float4*) (x0 + 24), f7 = *(const float4*) (x0 + 28);
                float d1;
                acc += q8_blk0_dot(p, f0, f1, f2, f3, f4, f5, f6, f7, d1);
                const float4 g0 = *(const float4*) (x0 + 36), g1 = *(const float4*) (x0 + 40);
                const float4 g2 = *(const float4*) (x0 + 44), g3 = *(const float4*) (x0 + 48);
                const float4 g4 = *(const float4*) (x0 + 52), g5 = *(const float4*) (x0 + 56);
                const float4 g6 = *(const float4*) (x0 + 60), g7 = *(const float4*) (x0 + 64);
                acc += q8_blk1_dot(p, d1, g0, g1, g2, g3, g4, g5, g6, g7);
            }
            if (nb & 1) {
                const int bi = nb - 1;
                const uint8_t* b = w + (size_t) bi * 34;
                const float d = half_bits_to_float((uint16_t) (__ldg(b) | (__ldg(b + 1) << 8)));
                acc += d * (float) (int8_t) __ldg(b + 2 + lane) * xs[xp(bi * 32 + lane)];
            }
        } else {
            for (int bi = lane; bi < nb; bi += 32) {
                const uint8_t* b = w + (size_t) bi * 34;
                const float d = half_bits_to_float((uint16_t) (__ldg(b) | (__ldg(b + 1) << 8)));
                const float* x0 = xs + bi * 36;
                float a = 0.0f;
#pragma unroll 8
                for (int j = 0; j < 32; ++j) a += (float) (int8_t) __ldg(b + 2 + j) * x0[j];
                acc += d * a;
            }
        }
    } else if (type == kQ6_K) {
        const int nb = K / 256;
        for (int bi = 0; bi < nb; ++bi) {
            const uint8_t* b = w + (size_t) bi * 210;
            const float d = half_bits_to_float((uint16_t) (__ldg(b + 208) | (__ldg(b + 209) << 8)));
            const int8_t* sc = (const int8_t*) (b + 192);
            const int x0 = bi * 256;
            float a = 0.0f;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const uint8_t* ql = b + n * 64;
                const uint8_t qh = __ldg(b + 128 + n * 32 + lane);
                const uint8_t l0 = __ldg(ql + lane), l1 = __ldg(ql + lane + 32);
                const int is = n * 8 + (lane >> 4);
                const int xn = x0 + n * 128 + lane;
                a += (float) __ldg(sc + is + 0) * (float) ((int) ((l0 & 0xF) | (((qh >> 0) & 3) << 4)) - 32) * xs[xp(xn)];
                a += (float) __ldg(sc + is + 2) * (float) ((int) ((l1 & 0xF) | (((qh >> 2) & 3) << 4)) - 32) * xs[xp(xn + 32)];
                a += (float) __ldg(sc + is + 4) * (float) ((int) ((l0 >> 4) | (((qh >> 4) & 3) << 4)) - 32) * xs[xp(xn + 64)];
                a += (float) __ldg(sc + is + 6) * (float) ((int) ((l1 >> 4) | (((qh >> 6) & 3) << 4)) - 32) * xs[xp(xn + 96)];
            }
            acc += d * a;
        }
    } else if (type == kQ5_K) {
        const int nb = K / 256;
        const bool hdr4 = (((uintptr_t) w & 3) == 0);
        for (int bi = 0; bi < nb; ++bi) {
            const uint8_t* b = w + (size_t) bi * 176;
            float d, mn;
            if (hdr4) {
                const uint32_t dm = __ldg((const uint32_t*) b);
                d = half_bits_to_float((uint16_t) (dm & 0xFFFFu));
                mn = half_bits_to_float((uint16_t) (dm >> 16));
            } else {
                d = half_bits_to_float((uint16_t) (__ldg(b) | (__ldg(b + 1) << 8)));
                mn = half_bits_to_float((uint16_t) (__ldg(b + 2) | (__ldg(b + 3) << 8)));
            }
            const uint8_t* q = b + 4;
            const uint8_t qh = __ldg(b + 16 + lane);
            const int x0 = bi * 256 + lane;
            float a = 0.0f;
#pragma unroll
            for (int j64 = 0; j64 < 4; ++j64) {
                const uint8_t lo = __ldg(b + 48 + 32 * j64 + lane);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int is = 2 * j64 + half;
                    int sc, m;
                    if (is < 4) {
                        sc = __ldg(q + is) & 63, m = __ldg(q + is + 4) & 63;
                    } else {
                        const uint8_t q_hi = __ldg(q + is + 4);
                        sc = (q_hi & 0xF) | ((__ldg(q + is - 4) >> 6) << 4);
                        m = (q_hi >> 4) | ((__ldg(q + is) >> 6) << 4);
                    }
                    const int val = (half ? (lo >> 4) : (lo & 0xF)) + (((qh >> is) & 1) ? 16 : 0);
                    a += (d * (float) sc * (float) val - mn * (float) m) * xs[xp(x0 + 64 * j64 + 32 * half)];
                }
            }
            acc += a;
        }
    } else if (type == kIQ3_XXS || type == kIQ4_XS) {
        const bool iq3 = type == kIQ3_XXS;
        for (int sb = lane; sb < K / 32; sb += 32) {
            float4 xv[8];
            load_xv8(xs + sb * 36, xv);
            acc += iq3 ? iq3xxs_sub_dot(w + (size_t) (sb >> 3) * 98, sb & 7, xv)
                       : iq4xs_sub_dot(w + (size_t) (sb >> 3) * 136, sb & 7, xv);
        }
    } else if (sub32_type(type)) {
        for (int sb = lane; sb < K / 32; sb += 32) {
            float4 xv[8];
            load_xv8(xs + sb * 36, xv);
            acc += sub32_dot(type, w, sb, xv);
        }
    } else {
        for (int i = lane; i < K; i += 32) acc += decode_value(type, w, (size_t) i) * xs[xp(i)];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    return acc;
}

// Single-pass dot of two weight rows (w0, w1) of the same quant type against xs (reading xs once for both rows).
__device__ void row_dot_2(int type, const uint8_t* wg, const uint8_t* wu, const float* xs, int K, float& og, float& ou) {
    const int lane = threadIdx.x & 31;
    float ag = 0.0f, au = 0.0f;
    if (type == kNVFP4) {
        const int nsub = K / 16;
        for (int sb = lane; sb < nsub; sb += 32) {
            const float* x = xs + (sb >> 1) * 36 + (sb & 1) * 16;
            const float4 x0 = *(const float4*) (x + 0), x1 = *(const float4*) (x + 4);
            const float4 x2 = *(const float4*) (x + 8), x3 = *(const float4*) (x + 12);
            const size_t blk_off = (size_t) (sb >> 2) * 36;
            const int sub = sb & 3;
            const uint8_t* bg = wg + blk_off;
            const float dg = ue4m3x((uint8_t) (__ldg((const uint32_t*) bg) >> (8 * sub)));
            const uint32_t gq0 = __ldg((const uint32_t*) (bg + 4 + sub * 8));
            const uint32_t gq1 = __ldg((const uint32_t*) (bg + 8 + sub * 8));
            ag += dg * nvfp4_sub_dot(gq0, gq1, x0, x1, x2, x3);

            const uint8_t* bu = wu + blk_off;
            const float du = ue4m3x((uint8_t) (__ldg((const uint32_t*) bu) >> (8 * sub)));
            const uint32_t uq0 = __ldg((const uint32_t*) (bu + 4 + sub * 8));
            const uint32_t uq1 = __ldg((const uint32_t*) (bu + 8 + sub * 8));
            au += du * nvfp4_sub_dot(uq0, uq1, x0, x1, x2, x3);
        }
    } else if (type == kQ8_0) {
        const int nb = K / 32;
        if (((uintptr_t) wg & 3) == 0 && ((uintptr_t) wu & 3) == 0) {
            for (int bi = 2 * lane; bi + 1 < nb; bi += 64) {
                const float* x0 = xs + bi * 36;
                const float4 f0 = *(const float4*) (x0 + 0), f1 = *(const float4*) (x0 + 4);
                const float4 f2 = *(const float4*) (x0 + 8), f3 = *(const float4*) (x0 + 12);
                const float4 f4 = *(const float4*) (x0 + 16), f5 = *(const float4*) (x0 + 20);
                const float4 f6 = *(const float4*) (x0 + 24), f7 = *(const float4*) (x0 + 28);
                const uint32_t* pg = (const uint32_t*) (wg + (size_t) bi * 34);
                const uint32_t* pu = (const uint32_t*) (wu + (size_t) bi * 34);
                float dg1, du1;
                ag += q8_blk0_dot(pg, f0, f1, f2, f3, f4, f5, f6, f7, dg1);
                au += q8_blk0_dot(pu, f0, f1, f2, f3, f4, f5, f6, f7, du1);
                const float4 g0 = *(const float4*) (x0 + 36), g1 = *(const float4*) (x0 + 40);
                const float4 g2 = *(const float4*) (x0 + 44), g3 = *(const float4*) (x0 + 48);
                const float4 g4 = *(const float4*) (x0 + 52), g5 = *(const float4*) (x0 + 56);
                const float4 g6 = *(const float4*) (x0 + 60), g7 = *(const float4*) (x0 + 64);
                ag += q8_blk1_dot(pg, dg1, g0, g1, g2, g3, g4, g5, g6, g7);
                au += q8_blk1_dot(pu, du1, g0, g1, g2, g3, g4, g5, g6, g7);
            }
            if (nb & 1) {
                const int bi = nb - 1;
                const float xv = xs[xp(bi * 32 + lane)];
                const uint8_t* bg = wg + (size_t) bi * 34;
                const uint8_t* bu = wu + (size_t) bi * 34;
                ag += half_bits_to_float((uint16_t) (__ldg(bg) | (__ldg(bg + 1) << 8))) *
                      (float) (int8_t) __ldg(bg + 2 + lane) * xv;
                au += half_bits_to_float((uint16_t) (__ldg(bu) | (__ldg(bu + 1) << 8))) *
                      (float) (int8_t) __ldg(bu + 2 + lane) * xv;
            }
        } else {
            for (int bi = lane; bi < nb; bi += 32) {
                const float* x0 = xs + bi * 36;
                const uint8_t* bg = wg + (size_t) bi * 34;
                const uint8_t* bu = wu + (size_t) bi * 34;
                const float dg = half_bits_to_float((uint16_t) (__ldg(bg) | (__ldg(bg + 1) << 8)));
                const float du = half_bits_to_float((uint16_t) (__ldg(bu) | (__ldg(bu + 1) << 8)));
                float sg = 0.0f, su = 0.0f;
#pragma unroll 8
                for (int j = 0; j < 32; ++j) {
                    const float xv = x0[j];
                    sg += (float) (int8_t) __ldg(bg + 2 + j) * xv;
                    su += (float) (int8_t) __ldg(bu + 2 + j) * xv;
                }
                ag += dg * sg;
                au += du * su;
            }
        }
    } else if (type == kQ6_K) {
        const int nb = K / 256;
        for (int bi = 0; bi < nb; ++bi) {
            const uint8_t* bg = wg + (size_t) bi * 210;
            const uint8_t* bu = wu + (size_t) bi * 210;
            const float dg = half_bits_to_float((uint16_t) (__ldg(bg + 208) | (__ldg(bg + 209) << 8)));
            const float du = half_bits_to_float((uint16_t) (__ldg(bu + 208) | (__ldg(bu + 209) << 8)));
            const int8_t* scg = (const int8_t*) (bg + 192);
            const int8_t* scu = (const int8_t*) (bu + 192);
            const int x0 = bi * 256;
            float sg = 0.0f, su = 0.0f;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int xn = x0 + n * 128 + lane;
                const float xv0 = xs[xp(xn)], xv1 = xs[xp(xn + 32)], xv2 = xs[xp(xn + 64)], xv3 = xs[xp(xn + 96)];
                const int is = n * 8 + (lane >> 4);

                const uint8_t* qlg = bg + n * 64;
                const uint8_t qhg = __ldg(bg + 128 + n * 32 + lane);
                const uint8_t lg0 = __ldg(qlg + lane), lg1 = __ldg(qlg + lane + 32);
                sg += (float) __ldg(scg + is + 0) * (float) ((int) ((lg0 & 0xF) | (((qhg >> 0) & 3) << 4)) - 32) * xv0;
                sg += (float) __ldg(scg + is + 2) * (float) ((int) ((lg1 & 0xF) | (((qhg >> 2) & 3) << 4)) - 32) * xv1;
                sg += (float) __ldg(scg + is + 4) * (float) ((int) ((lg0 >> 4) | (((qhg >> 4) & 3) << 4)) - 32) * xv2;
                sg += (float) __ldg(scg + is + 6) * (float) ((int) ((lg1 >> 4) | (((qhg >> 6) & 3) << 4)) - 32) * xv3;

                const uint8_t* qlu = bu + n * 64;
                const uint8_t qhu = __ldg(bu + 128 + n * 32 + lane);
                const uint8_t lu0 = __ldg(qlu + lane), lu1 = __ldg(qlu + lane + 32);
                su += (float) __ldg(scu + is + 0) * (float) ((int) ((lu0 & 0xF) | (((qhu >> 0) & 3) << 4)) - 32) * xv0;
                su += (float) __ldg(scu + is + 2) * (float) ((int) ((lu1 & 0xF) | (((qhu >> 2) & 3) << 4)) - 32) * xv1;
                su += (float) __ldg(scu + is + 4) * (float) ((int) ((lu0 >> 4) | (((qhu >> 4) & 3) << 4)) - 32) * xv2;
                su += (float) __ldg(scu + is + 6) * (float) ((int) ((lu1 >> 4) | (((qhu >> 6) & 3) << 4)) - 32) * xv3;
            }
            ag += dg * sg;
            au += du * su;
        }
    } else if (type == kQ5_K) {
        const int nb = K / 256;
        const bool hdr4 = (((uintptr_t) wg & 3) == 0) && (((uintptr_t) wu & 3) == 0);
        for (int bi = 0; bi < nb; ++bi) {
            const uint8_t* bg = wg + (size_t) bi * 176;
            const uint8_t* bu = wu + (size_t) bi * 176;
            float dg, mng, du, mnu;
            if (hdr4) {
                const uint32_t dmg = __ldg((const uint32_t*) bg);
                const uint32_t dmu = __ldg((const uint32_t*) bu);
                dg = half_bits_to_float((uint16_t) (dmg & 0xFFFFu));
                mng = half_bits_to_float((uint16_t) (dmg >> 16));
                du = half_bits_to_float((uint16_t) (dmu & 0xFFFFu));
                mnu = half_bits_to_float((uint16_t) (dmu >> 16));
            } else {
                dg = half_bits_to_float((uint16_t) (__ldg(bg) | (__ldg(bg + 1) << 8)));
                mng = half_bits_to_float((uint16_t) (__ldg(bg + 2) | (__ldg(bg + 3) << 8)));
                du = half_bits_to_float((uint16_t) (__ldg(bu) | (__ldg(bu + 1) << 8)));
                mnu = half_bits_to_float((uint16_t) (__ldg(bu + 2) | (__ldg(bu + 3) << 8)));
            }
            const uint8_t* qg = bg + 4;
            const uint8_t* qu = bu + 4;
            const uint8_t qhg = __ldg(bg + 16 + lane), qhu = __ldg(bu + 16 + lane);
            const int x0 = bi * 256 + lane;
#pragma unroll
            for (int j64 = 0; j64 < 4; ++j64) {
                const uint8_t log_ = __ldg(bg + 48 + 32 * j64 + lane);
                const uint8_t lou = __ldg(bu + 48 + 32 * j64 + lane);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int is = 2 * j64 + half;
                    const float xv = xs[xp(x0 + 64 * j64 + 32 * half)];
                    int scg, mg, scu, mu;
                    if (is < 4) {
                        scg = __ldg(qg + is) & 63, mg = __ldg(qg + is + 4) & 63;
                        scu = __ldg(qu + is) & 63, mu = __ldg(qu + is + 4) & 63;
                    } else {
                        const uint8_t qgh = __ldg(qg + is + 4), quh = __ldg(qu + is + 4);
                        scg = (qgh & 0xF) | ((__ldg(qg + is - 4) >> 6) << 4), mg = (qgh >> 4) | ((__ldg(qg + is) >> 6) << 4);
                        scu = (quh & 0xF) | ((__ldg(qu + is - 4) >> 6) << 4), mu = (quh >> 4) | ((__ldg(qu + is) >> 6) << 4);
                    }
                    const int vg = (half ? (log_ >> 4) : (log_ & 0xF)) + (((qhg >> is) & 1) ? 16 : 0);
                    const int vu = (half ? (lou >> 4) : (lou & 0xF)) + (((qhu >> is) & 1) ? 16 : 0);
                    ag += (dg * (float) scg * (float) vg - mng * (float) mg) * xv;
                    au += (du * (float) scu * (float) vu - mnu * (float) mu) * xv;
                }
            }
        }
    } else if (type == kIQ3_XXS || type == kIQ4_XS) {
        const bool iq3 = type == kIQ3_XXS;
        const size_t bb = iq3 ? 98 : 136;
        for (int sb = lane; sb < K / 32; sb += 32) {
            float4 xv[8];
            load_xv8(xs + sb * 36, xv);
            const size_t off = (size_t) (sb >> 3) * bb;
            ag += iq3 ? iq3xxs_sub_dot(wg + off, sb & 7, xv) : iq4xs_sub_dot(wg + off, sb & 7, xv);
            au += iq3 ? iq3xxs_sub_dot(wu + off, sb & 7, xv) : iq4xs_sub_dot(wu + off, sb & 7, xv);
        }
    } else if (sub32_type(type)) {
        for (int sb = lane; sb < K / 32; sb += 32) {
            float4 xv[8];
            load_xv8(xs + sb * 36, xv);
            ag += sub32_dot(type, wg, sb, xv);
            au += sub32_dot(type, wu, sb, xv);
        }
    } else {
        for (int i = lane; i < K; i += 32) {
            const float xv = xs[xp(i)];
            ag += decode_value(type, wg, (size_t) i) * xv;
            au += decode_value(type, wu, (size_t) i) * xv;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ag += __shfl_xor_sync(0xffffffffu, ag, o);
        au += __shfl_xor_sync(0xffffffffu, au, o);
    }
    og = ag;
    ou = au;
}
__device__ __forceinline__ void row_dot_pair(int type, const uint8_t* wg, const uint8_t* wu, const float* xs, int K,
                                             float& og, float& ou) {
    row_dot_2(type, wg, wu, xs, K, og, ou);
}

__device__ __forceinline__ void load_xs_f32(const float* x, int K, float* xs) {
    if (((uintptr_t) x & 15) == 0 && (K & 3) == 0) {
        const int n4 = K >> 2;
        const float4* x4 = (const float4*) x;
        for (int i4 = threadIdx.x; i4 < n4; i4 += blockDim.x)
            *(float4*) (xs + xp(i4 << 2)) = __ldg(x4 + i4);
    } else {
        for (int i = threadIdx.x; i < K; i += blockDim.x) xs[xp(i)] = x[i];
    }
}

__device__ __forceinline__ void load_xs_f16(const uint16_t* h, int K, float* xs) {
    if (((uintptr_t) h & 7) == 0 && (K & 3) == 0) {
        const int n4 = K >> 2;
        const uint2* h4 = (const uint2*) h;
        for (int i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
            const uint2 u = __ldg(h4 + i4);
            const float2 f0 = u32_to_f2(u.x), f1 = u32_to_f2(u.y);
            *(float4*) (xs + xp(i4 << 2)) = make_float4(f0.x, f0.y, f1.x, f1.y);
        }
    } else {
        for (int i = threadIdx.x; i < K; i += blockDim.x) xs[xp(i)] = h2f(h[i]);
    }
}

size_t mv_row_bytes(int type, int K) {
    return (size_t) (K / block_values(type)) * block_bytes(type);
}

// ---- one token's NVFP4 experts through the tensor cores, straight from their blocks into the registers.
// A warp is 16 rows (gate / up: 8 gate rows and the same 8 of up, so that SwiGLU is a lane's; down: 16 rows) over
// the whole K, no shared memory.  Lane (g, t): sub-block t of rows g and g + 8 of each 64-value block - four MMA a
// block, MMA m the sub-block's bytes 2 m and 2 m + 1 (low nibbles values 2 m, 2 m + 1 in k slots 2 t, 2 t + 1; high
// nibbles values 2 m + 8, 2 m + 9 in slots 2 t + 8, 2 t + 9).  B: the input in FP16 where it is, the same in all
// eight columns.  A code times its sub-block's scale is exact in FP16 (a code is at most 12, ue4m3 at most 240 and
// at least 2^-10); the sum is the tensor cores' FP32.
__device__ __forceinline__ uint32_t ue4m3_h2(uint32_t x) {   // FP16 bits of ue4m3(x) in both halves
    const uint32_t e = (x >> 3) & 15u, m = x & 7u;
    const uint32_t sub = __byte_perm(0x1a181400u, 0x1f1e1d1cu, m) << 8;   // m 2^-10
    uint32_t h = e ? (((e + 7u) << 10) | (m << 7)) : sub;
    h = (x == 0x7Fu) ? 0u : h;
    return h | (h << 16);
}
__device__ __forceinline__ uint32_t nv_pair_h2(uint32_t s, uint32_t scale) {   // bytes 0 and 1's low nibbles
    const uint32_t mag = __byte_perm(0x42403c00u, 0x4a484644u, (s & 0x0707u) << 4);
    const uint32_t sign = ((s & 0x0808u) * 0x101000u) & 0x80008000u;
    return h2_mul(mag | sign, scale);
}
struct NvStep {   // a lane's part of a 64-value block of its two rows: the sub-block's scales and codes
    uint32_t sa, sb, wa0, wa1, wb0, wb1;
};
__device__ __forceinline__ NvStep nv_step_load(const uint8_t* a, const uint8_t* b, int k, int t) {
    const uint32_t* ap = (const uint32_t*) (a + (size_t) k * 36);
    const uint32_t* bp = (const uint32_t*) (b + (size_t) k * 36);
    NvStep r;
    r.sa = __ldg(ap), r.sb = __ldg(bp);
    r.wa0 = __ldg(ap + 1 + 2 * t), r.wa1 = __ldg(ap + 2 + 2 * t);
    r.wb0 = __ldg(bp + 1 + 2 * t), r.wb1 = __ldg(bp + 2 + 2 * t);
    return r;
}
// A block is a group of 16 rows, its SPLIT warps each a stride of the K blocks (more rows of weights in flight than
// a warp alone keeps: a warp waits for a block's bytes before it asks for more than the next one's).
template <bool Gate, int SPLIT>
__global__ void __launch_bounds__(SPLIT * 32)
experts_mma_kernel(const uint8_t* const* __restrict__ blob, size_t off, int C, int F, const uint16_t* __restrict__ x16,
                   int x_ld, uint16_t* hidden, float* y, const float* sg, const float* su, float gcap, float ucap) {
    __shared__ float2 part[SPLIT][8];
    const int lane = threadIdx.x & 31, split = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, slot = blockIdx.y;
    const int K = Gate ? C : F;
    const int r = blockIdx.x * (Gate ? 8 : 16) + g;
    const size_t rb = (size_t) (K / 64) * 36;
    const uint8_t* a = blob[slot] + (Gate ? 0 : off) + (size_t) r * rb;
    const uint8_t* b = Gate ? a + off : a + 8 * rb;
    // (gate / up: the input as two FP16 limbs, x = hi + lo, [2][C] - column 0 takes hi, column 1 lo, and a row's
    //  two columns add up to the product with the FP32 input; down: h is FP16 itself, every column the same)
    const uint4* xp = (const uint4*) (x16 + (Gate ? (g == 1 ? (size_t) C : 0) : (size_t) slot * x_ld)) + 2 * t;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int nk = K / 64;
    NvStep cur = nv_step_load(a, b, split, t);
    for (int k = split; k < nk; k += SPLIT) {
        NvStep nxt = cur;
        if (k + SPLIT < nk) nxt = nv_step_load(a, b, k + SPLIT, t);
        const uint32_t sa = ue4m3_h2((cur.sa >> (8 * t)) & 0xFFu), sb = ue4m3_h2((cur.sb >> (8 * t)) & 0xFFu);
        const uint32_t wa[2] = {cur.wa0, cur.wa1}, wb[2] = {cur.wb0, cur.wb1};
        const uint4 x0 = __ldg(xp + k * 8), x1 = __ldg(xp + k * 8 + 1);
        const uint32_t xx[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const uint32_t qa = wa[m >> 1] >> (16 * (m & 1)), qb = wb[m >> 1] >> (16 * (m & 1));
            const uint32_t af[4] = {nv_pair_h2(qa, sa), nv_pair_h2(qb, sb), nv_pair_h2(qa >> 4, sa),
                                    nv_pair_h2(qb >> 4, sb)};
            mma16816(v, af, xx[m], xx[4 + m]);
        }
        cur = nxt;
    }
    if (t == 0) part[split][g] = Gate ? make_float2(v[0] + v[1], v[2] + v[3]) : make_float2(v[0], v[2]);
    __syncthreads();
    if (split || t) return;
    float2 tot = part[0][g];
#pragma unroll
    for (int i = 1; i < SPLIT; ++i) tot.x += part[i][g].x, tot.y += part[i][g].y;
    if (Gate) {
        const float gg = tot.x * (sg ? sg[slot] : 1.0f), u = tot.y * (su ? su[slot] : 1.0f);
        hidden[(size_t) slot * F + r] =
            f2h(gcap * tanhf(gg / gcap) * (1.0f / (1.0f + expf(-gg))) * ucap * tanhf(u / ucap));
    } else {
        y[(size_t) slot * C + r] = tot.x;
        y[(size_t) slot * C + r + 8] = tot.y;
    }
}

// nv_pair_h2 of a code word's four pairs at once (the same bits): l01 / l23 the low nibbles of bytes 0, 1 / 2, 3, h01
// / h23 their high nibbles; the signs by byte permutes that copy a byte's top bit (a word's low nibbles' sign bits
// moved up first) - Volta's experts wait on these instructions.
__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}
__device__ __forceinline__ void nv_word_h2(uint32_t w, uint32_t scale, uint32_t& l01, uint32_t& l23, uint32_t& h01,
                                           uint32_t& h23) {
    constexpr uint32_t kT0 = 0x42403c00u, kT1 = 0x4a484644u;
    const uint32_t ls = w << 4;   // (a low nibble's sign bit at its byte's top)
    const uint32_t m[4] = {__byte_perm(kT0, kT1, (w << 4) & 0x7070u), __byte_perm(kT0, kT1, (w >> 12) & 0x7070u),
                           __byte_perm(kT0, kT1, w & 0x7070u), __byte_perm(kT0, kT1, (w >> 16) & 0x7070u)};
    const uint32_t sg[4] = {prmt_b32(ls, 0u, 0x9484u), prmt_b32(ls, 0u, 0xB4A4u), prmt_b32(w, 0u, 0x9484u),
                            prmt_b32(w, 0u, 0xB4A4u)};
    uint32_t r[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t v = m[i] | (sg[i] & 0x80008000u);
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r[i]) : "r"(v), "r"(scale));
    }
    l01 = r[0], l23 = r[1], h01 = r[2], h23 = r[3];
}

// ... and on Volta (sm_70): experts_mma_kernel's rows and splits on mma.m8n8k4 (mma884).  A quad pair takes the
// sub-block q of every 64-value block, a lane (j, hi) the row j + 4 hi of the block's 8 (gate / up: the gate's and the
// up's of those rows, two MMAs a step; down: rows r and r + 8): four steps a block, a step 4 values of the sub-block -
// the low nibbles of its two words (values 0..3, 4..7), then their high ones (8..11, 12..15).  B: the input's same 4
// values in every column (gate / up: column 1 the low limb, the others the high one).  The quad pairs' sums meet in
// two shuffles, the splits' in shared memory.
template <bool Gate, int SPLIT>
__global__ void __launch_bounds__(SPLIT * 32)
experts_v70_kernel(const uint8_t* const* __restrict__ blob, size_t off, int C, int F, const uint16_t* __restrict__ x16,
                   int x_ld, uint16_t* hidden, float* y, const float* sg, const float* su, float gcap, float ucap) {
    __shared__ float2 part[SPLIT][8];
    const int lane = threadIdx.x & 31, split = threadIdx.x >> 5, j = lane & 3, hi = lane >> 4, qp = (lane >> 2) & 3;
    const int rr = j + 4 * hi, slot = blockIdx.y;
    const int K = Gate ? C : F;
    const int r0 = blockIdx.x * (Gate ? 8 : 16);
    const size_t rb = (size_t) (K / 64) * 36;
    const uint8_t* a = blob[slot] + (Gate ? 0 : off) + (size_t) (r0 + rr) * rb;
    const uint8_t* b = Gate ? a + off : a + 8 * rb;
    const uint16_t* xr = x16 + (Gate ? (rr == 1 ? (size_t) C : 0) : (size_t) slot * x_ld) + 16 * qp;
    const bool x_col = rr < (Gate ? 2 : 1);   // (the columns whose sums are read: the others' B is zero)
    float ca[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, cb[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int nk = K / 64;
    // a block's words: the scales, the sub-block's two code words (A's row, B's row) and the input's 16 values; the
    // next block's are asked for before this one's MMAs (a warp's wait for its bytes is the step's cost)
    struct Step {
        uint32_t sa, sb, wa0, wa1, wb0, wb1;
        uint4 xa, xb;
    };
    auto load = [&](int k) {
        const uint32_t* ap = (const uint32_t*) (a + (size_t) k * 36);
        const uint32_t* bp = (const uint32_t*) (b + (size_t) k * 36);
        Step t;
        t.sa = __ldg(ap), t.sb = __ldg(bp);
        t.wa0 = __ldg(ap + 1 + 2 * qp), t.wa1 = __ldg(ap + 2 + 2 * qp);
        t.wb0 = __ldg(bp + 1 + 2 * qp), t.wb1 = __ldg(bp + 2 + 2 * qp);
        t.xa = t.xb = make_uint4(0u, 0u, 0u, 0u);
        if (x_col) t.xa = __ldg((const uint4*) (xr + 64 * (size_t) k)), t.xb = __ldg((const uint4*) (xr + 64 * (size_t) k + 8));
        return t;
    };
    Step nx = load(min(split, nk - 1));
    for (int k = split; k < nk; k += SPLIT) {
        const Step cur = nx;
        if (k + SPLIT < nk) nx = load(k + SPLIT);
        const uint32_t sa = ue4m3_h2((cur.sa >> (8 * qp)) & 0xFFu), sb = ue4m3_h2((cur.sb >> (8 * qp)) & 0xFFu);
        const uint4 xa = cur.xa, xb = cur.xb;
        uint32_t a[4][4];   // (a word's values 0..3 | 4..7 of its bytes' low nibbles, then 8..11 | 12..15)
        nv_word_h2(cur.wa0, sa, a[0][0], a[0][1], a[2][0], a[2][1]);
        nv_word_h2(cur.wa1, sa, a[1][0], a[1][1], a[3][0], a[3][1]);
        nv_word_h2(cur.wb0, sb, a[0][2], a[0][3], a[2][2], a[2][3]);
        nv_word_h2(cur.wb1, sb, a[1][2], a[1][3], a[3][2], a[3][3]);
        mma884(ca, a[0][0], a[0][1], xa.x, xa.y);
        mma884(cb, a[0][2], a[0][3], xa.x, xa.y);
        mma884(ca, a[1][0], a[1][1], xa.z, xa.w);
        mma884(cb, a[1][2], a[1][3], xa.z, xa.w);
        mma884(ca, a[2][0], a[2][1], xb.x, xb.y);
        mma884(cb, a[2][2], a[2][3], xb.x, xb.y);
        mma884(ca, a[3][0], a[3][1], xb.z, xb.w);
        mma884(cb, a[3][2], a[3][3], xb.z, xb.w);
    }
    // lanes j < 2 hold the rows (j & 1) + 4 hi (values 0, 1: columns 0, 1) and + 2 (values 2, 3)
    float a0 = Gate ? ca[0] + ca[1] : ca[0], a1 = Gate ? ca[2] + ca[3] : ca[2];
    float b0 = Gate ? cb[0] + cb[1] : cb[0], b1 = Gate ? cb[2] + cb[3] : cb[2];
#pragma unroll
    for (int sh = 4; sh <= 8; sh <<= 1) {   // (the quad pairs: the sub-blocks)
        a0 += __shfl_xor_sync(0xffffffffu, a0, sh), a1 += __shfl_xor_sync(0xffffffffu, a1, sh);
        b0 += __shfl_xor_sync(0xffffffffu, b0, sh), b1 += __shfl_xor_sync(0xffffffffu, b1, sh);
    }
    if (qp == 0 && j < 2) {
        const int m0 = j + 4 * hi;
        part[split][m0] = make_float2(a0, b0);
        part[split][m0 + 2] = make_float2(a1, b1);
    }
    __syncthreads();
    if (split || lane >= 8) return;
    float2 tot = part[0][lane];
#pragma unroll
    for (int i = 1; i < SPLIT; ++i) tot.x += part[i][lane].x, tot.y += part[i][lane].y;
    const int r = r0 + lane;
    if (Gate) {
        const float gg = tot.x * (sg ? sg[slot] : 1.0f), u = tot.y * (su ? su[slot] : 1.0f);
        hidden[(size_t) slot * F + r] =
            f2h(gcap * tanhf(gg / gcap) * (1.0f / (1.0f + expf(-gg))) * ucap * tanhf(u / ucap));
    } else {
        y[(size_t) slot * C + r] = tot.x;
        y[(size_t) slot * C + r + 8] = tot.y;
    }
}

template <int WARPS, int ROWS>
__global__ void experts_gate_up_kernel(const uint8_t* const* blob, const int* tok, int ty_gate, int ty_up, size_t eb0,
                                       const float* x, int C, int F, size_t rb_gate, size_t rb_up, float* gu) {
    extern __shared__ float xs[];
    const int s = blockIdx.y;
    load_xs_f32(x + (size_t) tok[s] * C, C, xs);
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const uint8_t* bl = blob[s];
    for (int j = 0; j < ROWS; ++j) {
        const int row = (blockIdx.x * WARPS + warp) * ROWS + j;   // of 2 F: gate's then up's
        if (row >= 2 * F) break;
        const bool up = row >= F;
        const int r = up ? row - F : row;
        const float v = row_dot(up ? ty_up : ty_gate, bl + (up ? eb0 + r * rb_up : r * rb_gate), xs, C);
        if ((threadIdx.x & 31) == 0) gu[(size_t) s * 2 * F + row] = v;
    }
}

template <int WARPS, int ROWS>
__global__ void experts_gate_up_swiglu_kernel(const uint8_t* const* blob, const int* tok, int ty_gate, int ty_up,
                                              size_t eb0, const float* x, int C, int F, size_t rb_gate, size_t rb_up,
                                              const float* sg, const float* su, float gcap, float ucap, uint16_t* h,
                                              const int* orow, int h_ld) {
    extern __shared__ float xs[];
    const int s = blockIdx.y;
    // (IK2_XGLOBAL: an NVFP4 pair reads the input where it is - no staged copy, no barrier - see nvfp4_pair_g)
    const bool xg = tune_xglobal() && ty_gate == kNVFP4 && ty_up == kNVFP4;
    if (!xg) {
        load_xs_f32(x + (size_t) tok[s] * C, C, xs);
        __syncthreads();
    }
    const int warp = threadIdx.x >> 5;
    const uint8_t* bl = blob[s];
    const float sgs = sg ? sg[s] : 1.0f;
    const float sus = su ? su[s] : 1.0f;
    for (int j = 0; j < ROWS; ++j) {
        const int r = (blockIdx.x * WARPS + warp) * ROWS + j;
        if (r >= F) break;
        float vg, vu;
        if (xg) {
            nvfp4_pair_g(bl + (size_t) r * rb_gate, bl + eb0 + (size_t) r * rb_up, x + (size_t) tok[s] * C, C, vg, vu);
        } else if (ty_gate == ty_up) {
            row_dot_pair(ty_gate, bl + (size_t) r * rb_gate, bl + eb0 + (size_t) r * rb_up, xs, C, vg, vu);
        } else {
            vg = row_dot(ty_gate, bl + (size_t) r * rb_gate, xs, C);
            vu = row_dot(ty_up, bl + eb0 + (size_t) r * rb_up, xs, C);
        }
        if ((threadIdx.x & 31) == 0) {
            const float g = vg * sgs, u = vu * sus;
            h[(size_t) (orow ? orow[s] : s) * h_ld + r] =
                f2h(gcap * tanhf(g / gcap) * (1.0f / (1.0f + expf(-g))) * ucap * tanhf(u / ucap));
        }
    }
}

// (IK2_DOWNREG: the generic down kernel's rows as a device function, so two kernels can share them: the one the engine
//  has always launched and, beside it, the same rows under __launch_bounds__(threads, 4).  ptxas fits that one in 115
//  registers (from 168), so four blocks hold an SM where 168 put three.  Same expressions, same order: the pass only
//  changes how many blocks run.)
template <int WARPS, int ROWS>
__device__ __forceinline__ void experts_down_rows(const uint8_t* const* blob, int ty_down, size_t off_down,
                                                  const uint16_t* h, int C, int F, size_t rb_down, float* y) {
    extern __shared__ float xs[];
    const int s = blockIdx.y;
    load_xs_f16(h + (size_t) s * F, F, xs);
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const uint8_t* w = blob[s] + off_down;
    for (int j = 0; j < ROWS;) {
        const int row = (blockIdx.x * WARPS + warp) * ROWS + j;
        if (row >= C) break;
        if (j + 1 < ROWS && row + 1 < C) {
            float v0, v1;
            row_dot_2(ty_down, w + (size_t) row * rb_down, w + (size_t) (row + 1) * rb_down, xs, F, v0, v1);
            if ((threadIdx.x & 31) == 0) {
                y[(size_t) s * C + row] = v0;
                y[(size_t) s * C + row + 1] = v1;
            }
            j += 2;
        } else {
            const float v = row_dot(ty_down, w + (size_t) row * rb_down, xs, F);
            if ((threadIdx.x & 31) == 0) y[(size_t) s * C + row] = v;
            j += 1;
        }
    }
}

template <int WARPS, int ROWS>
__global__ void experts_down_kernel(const uint8_t* const* blob, int ty_down, size_t off_down, const uint16_t* h,
                                    int C, int F, size_t rb_down, float* y) {
    experts_down_rows<WARPS, ROWS>(blob, ty_down, off_down, h, C, F, rb_down, y);
}

// (IK2_DOWNREG=1: the same rows, four blocks to an SM instead of three - 115 registers, no stack added)
template <int WARPS, int ROWS>
__global__ void __launch_bounds__(WARPS * 32, 4)
experts_down_kernel_lb4(const uint8_t* const* blob, int ty_down, size_t off_down, const uint16_t* h, int C, int F,
                        size_t rb_down, float* y) {
    experts_down_rows<WARPS, ROWS>(blob, ty_down, off_down, h, C, F, rb_down, y);
}


// (IK2_EXPA: the decode's (T = 1) expert GEMVs, specialised for NVFP4 - the format 20 of the 24 down tensors and 12 of
//  the 24 gate/up tensors use.  The sums are the generic kernels' to the bit (the same nvfp4_sub_dot calls in the same
//  order, the same wsum); what changes is the shape: __launch_bounds__(128, 4) for 4 blocks an SM where the generic
//  template had 2 (8 warps of 64), no shared staging of the input, and the next 16-value sub-block's scale and code
//  words fetched before this one's dot runs - four independent chains (gate, up, this sub-block's loads, the next's)
//  where the generic kernel had one serial 16-FMA chain a lane.  Unset: the generic path, unchanged.)
constexpr int kExpaWarps = 4;
constexpr int kExpaRowsGu = 2, kExpaRowsDown = 4;

__device__ __forceinline__ void expa_nv_words(const uint8_t* b, int sub, uint32_t& sc, uint32_t& q0, uint32_t& q1) {
    sc = __ldg((const uint32_t*) b);
    q0 = __ldg((const uint32_t*) (b + 4 + sub * 8));
    q1 = __ldg((const uint32_t*) (b + 8 + sub * 8));
}

template <int ROWS>
__global__ __launch_bounds__(kExpaWarps * 32, 4) void experts_gate_up_swiglu_nvfp4_kernel(
        const uint8_t* const* blob, const int* tok, size_t eb0, const float* x, int C, int F, size_t rb_gate,
        size_t rb_up, const float* sg, const float* su, float gcap, float ucap, uint16_t* h) {
    const int s = blockIdx.y;
    const uint8_t* bl = blob[s];
    const float* xs = x + (size_t) tok[s] * C;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const float sgs = sg ? sg[s] : 1.0f, sus = su ? su[s] : 1.0f;
    const int nsub = C / 16;
    for (int j = 0; j < ROWS; ++j) {
        const int r = (blockIdx.x * kExpaWarps + warp) * ROWS + j;
        if (r >= F) break;
        const uint8_t* wg = bl + (size_t) r * rb_gate;
        const uint8_t* wu = bl + eb0 + (size_t) r * rb_up;
        float ag = 0.0f, au = 0.0f;
        int sb = lane;
        uint32_t gsc = 0, gq0 = 0, gq1 = 0, usc = 0, uq0 = 0, uq1 = 0;
        if (sb < nsub) {
            expa_nv_words(wg + (size_t) (sb >> 2) * 36, sb & 3, gsc, gq0, gq1);
            expa_nv_words(wu + (size_t) (sb >> 2) * 36, sb & 3, usc, uq0, uq1);
        }
        while (sb < nsub) {   // (the next sub-block's words are in flight while this one's dots run)
            const int nx = sb + 32;
            uint32_t gsc2 = 0, gq02 = 0, gq12 = 0, usc2 = 0, uq02 = 0, uq12 = 0;
            if (nx < nsub) {
                expa_nv_words(wg + (size_t) (nx >> 2) * 36, nx & 3, gsc2, gq02, gq12);
                expa_nv_words(wu + (size_t) (nx >> 2) * 36, nx & 3, usc2, uq02, uq12);
            }
            const int sub = sb & 3;
            const float dg = ue4m3x((uint8_t) (gsc >> (8 * sub)));
            const float du = ue4m3x((uint8_t) (usc >> (8 * sub)));
            const float* x16 = xs + (size_t) sb * 16;
            const float4 x0 = *(const float4*) (x16 + 0), x1 = *(const float4*) (x16 + 4);
            const float4 x2 = *(const float4*) (x16 + 8), x3 = *(const float4*) (x16 + 12);
            ag += dg * nvfp4_sub_dot(gq0, gq1, x0, x1, x2, x3);
            au += du * nvfp4_sub_dot(uq0, uq1, x0, x1, x2, x3);
            gsc = gsc2, gq0 = gq02, gq1 = gq12, usc = usc2, uq0 = uq02, uq1 = uq12;
            sb = nx;
        }
        const float vg = wsum(ag), vu = wsum(au);
        if (lane == 0) {
            const float g = vg * sgs, u = vu * sus;
            h[(size_t) s * F + r] =
                f2h(gcap * tanhf(g / gcap) * (1.0f / (1.0f + expf(-g))) * ucap * tanhf(u / ucap));
        }
    }
}

template <int ROWS>
__global__ __launch_bounds__(kExpaWarps * 32, 4) void experts_down_nvfp4_kernel(
        const uint8_t* const* blob, size_t off_down, const uint16_t* h, int C, int F, size_t rb_down, float* y) {
    const int s = blockIdx.y;
    const uint8_t* w = blob[s] + off_down;
    const uint16_t* hs = h + (size_t) s * F;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nsub = F / 16;
    for (int j = 0; j < ROWS; ++j) {
        const int row = (blockIdx.x * kExpaWarps + warp) * ROWS + j;
        if (row >= C) break;
        const uint8_t* wr = w + (size_t) row * rb_down;
        float acc = 0.0f;
        int sb = lane;
        uint32_t sc = 0, q0 = 0, q1 = 0;
        if (sb < nsub) expa_nv_words(wr + (size_t) (sb >> 2) * 36, sb & 3, sc, q0, q1);
        while (sb < nsub) {
            const int nx = sb + 32;
            uint32_t sc2 = 0, q02 = 0, q12 = 0;
            if (nx < nsub) expa_nv_words(wr + (size_t) (nx >> 2) * 36, nx & 3, sc2, q02, q12);
            const int sub = sb & 3;
            const float d = ue4m3x((uint8_t) (sc >> (8 * sub)));
            const uint16_t* hp = hs + (size_t) sb * 16;
            const uint4 u0 = __ldg((const uint4*) hp), u1 = __ldg((const uint4*) (hp + 8));
            const float2 f0 = u32_to_f2(u0.x), f1 = u32_to_f2(u0.y), f2 = u32_to_f2(u0.z), f3 = u32_to_f2(u0.w);
            const float2 f4 = u32_to_f2(u1.x), f5 = u32_to_f2(u1.y), f6 = u32_to_f2(u1.z), f7 = u32_to_f2(u1.w);
            acc += d * nvfp4_sub_dot(q0, q1, make_float4(f0.x, f0.y, f1.x, f1.y), make_float4(f2.x, f2.y, f3.x, f3.y),
                                     make_float4(f4.x, f4.y, f5.x, f5.y), make_float4(f6.x, f6.y, f7.x, f7.y));
            sc = sc2, q0 = q02, q1 = q12;
            sb = nx;
        }
        const float v = wsum(acc);
        if (lane == 0) y[(size_t) s * C + row] = v;
    }
}

// ---- grouped: an expert's rows read once for every token that picked it (a verify window's few tokens)

// a warp's dots of one row (blocks of `type`) with n <= N_CAP inputs (each K values, F32 or FP16 rows in global memory)
template <class X>
__device__ __forceinline__ float xval(const X* p, int i);
template <>
__device__ __forceinline__ float xval<float>(const float* p, int i) { return __ldg(p + i); }
template <>
__device__ __forceinline__ float xval<uint16_t>(const uint16_t* p, int i) { return h2f(__ldg(p + i)); }

template <class X>
__device__ __forceinline__ float dot16_vec(const X* p, const float* wv);

template <>
__device__ __forceinline__ float dot16_vec<float>(const float* p, const float* wv) {
    if (((uintptr_t) p & 15) == 0) {
        const float4* p4 = (const float4*) p;
        const float4 v0 = __ldg(p4 + 0), v1 = __ldg(p4 + 1), v2 = __ldg(p4 + 2), v3 = __ldg(p4 + 3);
        return wv[0] * v0.x + wv[1] * v0.y + wv[2] * v0.z + wv[3] * v0.w +
               wv[4] * v1.x + wv[5] * v1.y + wv[6] * v1.z + wv[7] * v1.w +
               wv[8] * v2.x + wv[9] * v2.y + wv[10] * v2.z + wv[11] * v2.w +
               wv[12] * v3.x + wv[13] * v3.y + wv[14] * v3.z + wv[15] * v3.w;
    }
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) a += wv[i] * __ldg(p + i);
    return a;
}

template <>
__device__ __forceinline__ float dot16_vec<uint16_t>(const uint16_t* p, const float* wv) {
    if (((uintptr_t) p & 15) == 0) {
        const uint4* p4 = (const uint4*) p;
        const uint4 u0 = __ldg(p4 + 0), u1 = __ldg(p4 + 1);
        const float2 f0 = u32_to_f2(u0.x), f1 = u32_to_f2(u0.y), f2 = u32_to_f2(u0.z), f3 = u32_to_f2(u0.w);
        const float2 f4 = u32_to_f2(u1.x), f5 = u32_to_f2(u1.y), f6 = u32_to_f2(u1.z), f7 = u32_to_f2(u1.w);
        return wv[0] * f0.x + wv[1] * f0.y + wv[2] * f1.x + wv[3] * f1.y +
               wv[4] * f2.x + wv[5] * f2.y + wv[6] * f3.x + wv[7] * f3.y +
               wv[8] * f4.x + wv[9] * f4.y + wv[10] * f5.x + wv[11] * f5.y +
               wv[12] * f6.x + wv[13] * f6.y + wv[14] * f7.x + wv[15] * f7.y;
    }
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) a += wv[i] * h2f(__ldg(p + i));
    return a;
}

__device__ __forceinline__ void decode_nvfp4_wv(uint32_t q0, uint32_t q1, float* wv) {
    const float2 w01 = e2m1_pair_lo(q0), w23 = e2m1_pair_lo(q0 >> 16);
    const float2 w45 = e2m1_pair_lo(q1), w67 = e2m1_pair_lo(q1 >> 16);
    const float2 w89 = e2m1_pair_hi(q0), wAB = e2m1_pair_hi(q0 >> 16);
    const float2 wCD = e2m1_pair_hi(q1), wEF = e2m1_pair_hi(q1 >> 16);
    wv[0] = w01.x, wv[1] = w01.y, wv[2] = w23.x, wv[3] = w23.y;
    wv[4] = w45.x, wv[5] = w45.y, wv[6] = w67.x, wv[7] = w67.y;
    wv[8] = w89.x, wv[9] = w89.y, wv[10] = wAB.x, wv[11] = wAB.y;
    wv[12] = wCD.x, wv[13] = wCD.y, wv[14] = wEF.x, wv[15] = wEF.y;
}

__device__ __forceinline__ void unpack_u32_i8(uint32_t q4, float* wv) {
    wv[0] = (float) (int8_t) (q4 & 0xFFu);
    wv[1] = (float) (int8_t) ((q4 >> 8) & 0xFFu);
    wv[2] = (float) (int8_t) ((q4 >> 16) & 0xFFu);
    wv[3] = (float) (int8_t) (q4 >> 24);
}

template <class X, int N_CAP>
__device__ void row_dot_multi(int type, const uint8_t* w, const X* const* xs, int n, int K, float* out) {
    const int lane = threadIdx.x & 31;
    float acc[N_CAP];
#pragma unroll
    for (int t = 0; t < N_CAP; ++t) acc[t] = 0.0f;
    if (type == kNVFP4) {
        const int nsub = K / 16;
        for (int sb = lane; sb < nsub; sb += 32) {
            const uint8_t* b = w + (size_t) (sb >> 2) * 36;
            const int sub = sb & 3;
            const float d = ue4m3x((uint8_t) (*(const uint32_t*) b >> (8 * sub)));
            const uint32_t q0 = *(const uint32_t*) (b + 4 + sub * 8), q1 = *(const uint32_t*) (b + 8 + sub * 8);
            float wv[16];
            decode_nvfp4_wv(q0, q1, wv);
#pragma unroll
            for (int t = 0; t < N_CAP; ++t) {
                if (t >= n) break;
                acc[t] += d * dot16_vec(xs[t] + sb * 16, wv);
            }
        }
    } else if (type == kQ8_0) {
        const int nb = K / 32;
        if (((uintptr_t) w & 3) == 0) {
            for (int bi = 2 * lane; bi + 1 < nb; bi += 64) {
                const uint32_t* p = (const uint32_t*) (w + (size_t) bi * 34);
                const uint32_t u0 = p[0], u1 = p[1], u2 = p[2], u3 = p[3], u4 = p[4];
                const uint32_t u5 = p[5], u6 = p[6], u7 = p[7], u8 = p[8];
                const float d0 = half_bits_to_float((uint16_t) (u0 & 0xFFFFu));
                float a0[N_CAP];
#pragma unroll
                for (int t = 0; t < N_CAP; ++t) a0[t] = 0.0f;
                {
                    float wv[16];
                    wv[0] = (float) (int8_t) ((u0 >> 16) & 0xFFu);
                    wv[1] = (float) (int8_t) (u0 >> 24);
                    unpack_u32_i8(u1, wv + 2);
                    unpack_u32_i8(u2, wv + 6);
                    unpack_u32_i8(u3, wv + 10);
                    wv[14] = (float) (int8_t) (u4 & 0xFFu);
                    wv[15] = (float) (int8_t) ((u4 >> 8) & 0xFFu);
#pragma unroll
                    for (int t = 0; t < N_CAP; ++t) {
                        if (t >= n) break;
                        a0[t] += dot16_vec(xs[t] + bi * 32, wv);
                    }
                    wv[0] = (float) (int8_t) ((u4 >> 16) & 0xFFu);
                    wv[1] = (float) (int8_t) (u4 >> 24);
                    unpack_u32_i8(u5, wv + 2);
                    unpack_u32_i8(u6, wv + 6);
                    unpack_u32_i8(u7, wv + 10);
                    wv[14] = (float) (int8_t) (u8 & 0xFFu);
                    wv[15] = (float) (int8_t) ((u8 >> 8) & 0xFFu);
#pragma unroll
                    for (int t = 0; t < N_CAP; ++t) {
                        if (t >= n) break;
                        a0[t] += dot16_vec(xs[t] + bi * 32 + 16, wv);
                        acc[t] += d0 * a0[t];
                    }
                }
                const float d1 = half_bits_to_float((uint16_t) (u8 >> 16));
                const uint32_t v0 = p[9], v1 = p[10], v2 = p[11], v3 = p[12];
                const uint32_t v4 = p[13], v5 = p[14], v6 = p[15], v7 = p[16];
                float a1[N_CAP];
#pragma unroll
                for (int t = 0; t < N_CAP; ++t) a1[t] = 0.0f;
                {
                    float wv[16];
                    unpack_u32_i8(v0, wv);
                    unpack_u32_i8(v1, wv + 4);
                    unpack_u32_i8(v2, wv + 8);
                    unpack_u32_i8(v3, wv + 12);
#pragma unroll
                    for (int t = 0; t < N_CAP; ++t) {
                        if (t >= n) break;
                        a1[t] += dot16_vec(xs[t] + bi * 32 + 32, wv);
                    }
                    unpack_u32_i8(v4, wv);
                    unpack_u32_i8(v5, wv + 4);
                    unpack_u32_i8(v6, wv + 8);
                    unpack_u32_i8(v7, wv + 12);
#pragma unroll
                    for (int t = 0; t < N_CAP; ++t) {
                        if (t >= n) break;
                        a1[t] += dot16_vec(xs[t] + bi * 32 + 48, wv);
                        acc[t] += d1 * a1[t];
                    }
                }
            }
            if (nb & 1) {
                const int bi = nb - 1;
                const uint8_t* b = w + (size_t) bi * 34;
                const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
                const float wv = d * (float) (int8_t) b[2 + lane];
                const int off = bi * 32 + lane;
#pragma unroll
                for (int t = 0; t < N_CAP; ++t) {
                    if (t >= n) break;
                    acc[t] += wv * xval(xs[t], off);
                }
            }
        } else {
            for (int bi = lane; bi < nb; bi += 32) {
                const uint8_t* b = w + (size_t) bi * 34;
                const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
                for (int h = 0; h < 2; ++h) {
                    float wv[16];
#pragma unroll
                    for (int j = 0; j < 16; ++j) wv[j] = (float) (int8_t) b[2 + h * 16 + j];
#pragma unroll
                    for (int t = 0; t < N_CAP; ++t) {
                        if (t >= n) break;
                        acc[t] += d * dot16_vec(xs[t] + bi * 32 + h * 16, wv);
                    }
                }
            }
        }
    } else if (type == kQ6_K) {
        const int nb = K / 256;
        for (int bi = 0; bi < nb; ++bi) {
            const uint8_t* b = w + (size_t) bi * 210;
            const float d = half_bits_to_float((uint16_t) (b[208] | (b[209] << 8)));
            const int8_t* sc = (const int8_t*) (b + 192);
            const int x0 = bi * 256;
            float a[N_CAP];
#pragma unroll
            for (int t = 0; t < N_CAP; ++t) a[t] = 0.0f;
#pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                const uint8_t* ql = b + nn * 64;
                const uint8_t qh = b[128 + nn * 32 + lane];
                const uint8_t l0 = ql[lane], l1 = ql[lane + 32];
                const int is = nn * 8 + (lane >> 4);
                const float w0 = (float) sc[is + 0] * (float) ((int) ((l0 & 0xF) | (((qh >> 0) & 3) << 4)) - 32);
                const float w1 = (float) sc[is + 2] * (float) ((int) ((l1 & 0xF) | (((qh >> 2) & 3) << 4)) - 32);
                const float w2 = (float) sc[is + 4] * (float) ((int) ((l0 >> 4) | (((qh >> 4) & 3) << 4)) - 32);
                const float w3 = (float) sc[is + 6] * (float) ((int) ((l1 >> 4) | (((qh >> 6) & 3) << 4)) - 32);
                const int xn = x0 + nn * 128 + lane;
#pragma unroll
                for (int t = 0; t < N_CAP; ++t) {
                    if (t >= n) break;
                    a[t] += w0 * xval(xs[t], xn) + w1 * xval(xs[t], xn + 32) +
                            w2 * xval(xs[t], xn + 64) + w3 * xval(xs[t], xn + 96);
                }
            }
#pragma unroll
            for (int t = 0; t < N_CAP; ++t) {
                if (t >= n) break;
                acc[t] += d * a[t];
            }
        }
    } else if (type == kQ5_K) {
        const int nb = K / 256;
        for (int bi = 0; bi < nb; ++bi) {
            const uint8_t* b = w + (size_t) bi * 176;
            const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
            const float mn = half_bits_to_float((uint16_t) (b[2] | (b[3] << 8)));
            const uint8_t* q = b + 4;
            const uint8_t qh = b[16 + lane];
            const int x0 = bi * 256 + lane;
#pragma unroll
            for (int j64 = 0; j64 < 4; ++j64) {
                const uint8_t lo = b[48 + 32 * j64 + lane];
                const int is0 = 2 * j64, is1 = is0 + 1;
                int sc0, m0, sc1, m1;
                if (is0 < 4) {
                    sc0 = q[is0] & 63, m0 = q[is0 + 4] & 63;
                    sc1 = q[is1] & 63, m1 = q[is1 + 4] & 63;
                } else {
                    sc0 = (q[is0 + 4] & 0xF) | ((q[is0 - 4] >> 6) << 4), m0 = (q[is0 + 4] >> 4) | ((q[is0] >> 6) << 4);
                    sc1 = (q[is1 + 4] & 0xF) | ((q[is1 - 4] >> 6) << 4), m1 = (q[is1 + 4] >> 4) | ((q[is1] >> 6) << 4);
                }
                const float w0 = d * (float) sc0 * (float) ((lo & 0xF) + (((qh >> is0) & 1) ? 16 : 0)) - mn * (float) m0;
                const float w1 = d * (float) sc1 * (float) ((lo >> 4) + (((qh >> is1) & 1) ? 16 : 0)) - mn * (float) m1;
                const int xp0 = x0 + 64 * j64;
#pragma unroll
                for (int t = 0; t < N_CAP; ++t) {
                    if (t >= n) break;
                    acc[t] += w0 * xval(xs[t], xp0) + w1 * xval(xs[t], xp0 + 32);
                }
            }
        }
    } else if (sub32_type(type)) {
        float4 xv[8];
        for (int sb = lane; sb < K / 32; sb += 32) {
#pragma unroll
            for (int t = 0; t < N_CAP; ++t) {
                if (t >= n) break;
                load_xv8_any(xs[t] + sb * 32, xv);
                acc[t] += sub32_dot(type, w, sb, xv);
            }
        }
    } else {
        for (int i = lane; i < K; i += 32) {
            const float wv = decode_value(type, w, (size_t) i);
#pragma unroll
            for (int t = 0; t < N_CAP; ++t) {
                if (t >= n) break;
                acc[t] += wv * xval(xs[t], i);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < N_CAP; ++t) {
        float a = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        out[t] = a;
    }
}

// Single-pass grouped (gate, up) dot of the same quant type against xs[0..n-1] (reading each xs[t] once)
template <int N_CAP>
__device__ void row_dot_pair_multi(int type, const uint8_t* wg, const uint8_t* wu, const float* const* xs, int n,
                                   int K, float* og, float* ou) {
    const int lane = threadIdx.x & 31;
    float ag[N_CAP], au[N_CAP];
#pragma unroll
    for (int t = 0; t < N_CAP; ++t) ag[t] = 0.0f, au[t] = 0.0f;
    if (type == kNVFP4) {
        const int nsub = K / 16;
        for (int sb = lane; sb < nsub; sb += 32) {
            const size_t blk_off = (size_t) (sb >> 2) * 36;
            const int sub = sb & 3;
            const uint8_t* bg = wg + blk_off;
            const uint8_t* bu = wu + blk_off;
            const float dg = ue4m3x((uint8_t) (*(const uint32_t*) bg >> (8 * sub)));
            const float du = ue4m3x((uint8_t) (*(const uint32_t*) bu >> (8 * sub)));
            float wvg[16], wvu[16];
            decode_nvfp4_wv(*(const uint32_t*) (bg + 4 + sub * 8), *(const uint32_t*) (bg + 8 + sub * 8), wvg);
            decode_nvfp4_wv(*(const uint32_t*) (bu + 4 + sub * 8), *(const uint32_t*) (bu + 8 + sub * 8), wvu);
#pragma unroll
            for (int t = 0; t < N_CAP; ++t) {
                if (t >= n) break;
                const float* xp_t = xs[t] + sb * 16;
                if (((uintptr_t) xp_t & 15) == 0) {
                    const float4* p4 = (const float4*) xp_t;
                    const float4 v0 = __ldg(p4 + 0), v1 = __ldg(p4 + 1), v2 = __ldg(p4 + 2), v3 = __ldg(p4 + 3);
                    ag[t] += dg * (wvg[0] * v0.x + wvg[1] * v0.y + wvg[2] * v0.z + wvg[3] * v0.w +
                                   wvg[4] * v1.x + wvg[5] * v1.y + wvg[6] * v1.z + wvg[7] * v1.w +
                                   wvg[8] * v2.x + wvg[9] * v2.y + wvg[10] * v2.z + wvg[11] * v2.w +
                                   wvg[12] * v3.x + wvg[13] * v3.y + wvg[14] * v3.z + wvg[15] * v3.w);
                    au[t] += du * (wvu[0] * v0.x + wvu[1] * v0.y + wvu[2] * v0.z + wvu[3] * v0.w +
                                   wvu[4] * v1.x + wvu[5] * v1.y + wvu[6] * v1.z + wvu[7] * v1.w +
                                   wvu[8] * v2.x + wvu[9] * v2.y + wvu[10] * v2.z + wvu[11] * v2.w +
                                   wvu[12] * v3.x + wvu[13] * v3.y + wvu[14] * v3.z + wvu[15] * v3.w);
                } else {
                    float sg = 0.0f, su = 0.0f;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const float xv = __ldg(xp_t + i);
                        sg += wvg[i] * xv;
                        su += wvu[i] * xv;
                    }
                    ag[t] += dg * sg;
                    au[t] += du * su;
                }
            }
        }
    } else if (type == kQ6_K) {
        const int nb = K / 256;
        for (int bi = 0; bi < nb; ++bi) {
            const uint8_t* bg = wg + (size_t) bi * 210;
            const uint8_t* bu = wu + (size_t) bi * 210;
            const float dg = half_bits_to_float((uint16_t) (bg[208] | (bg[209] << 8)));
            const float du = half_bits_to_float((uint16_t) (bu[208] | (bu[209] << 8)));
            const int8_t* scg = (const int8_t*) (bg + 192);
            const int8_t* scu = (const int8_t*) (bu + 192);
            const int x0 = bi * 256;
            float sg[N_CAP], su[N_CAP];
#pragma unroll
            for (int t = 0; t < N_CAP; ++t) sg[t] = 0.0f, su[t] = 0.0f;
#pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                const int is = nn * 8 + (lane >> 4);
                const uint8_t* qlg = bg + nn * 64;
                const uint8_t qhg = bg[128 + nn * 32 + lane];
                const uint8_t lg0 = qlg[lane], lg1 = qlg[lane + 32];
                const float wg0 = (float) scg[is + 0] * (float) ((int) ((lg0 & 0xF) | (((qhg >> 0) & 3) << 4)) - 32);
                const float wg1 = (float) scg[is + 2] * (float) ((int) ((lg1 & 0xF) | (((qhg >> 2) & 3) << 4)) - 32);
                const float wg2 = (float) scg[is + 4] * (float) ((int) ((lg0 >> 4) | (((qhg >> 4) & 3) << 4)) - 32);
                const float wg3 = (float) scg[is + 6] * (float) ((int) ((lg1 >> 4) | (((qhg >> 6) & 3) << 4)) - 32);

                const uint8_t* qlu = bu + nn * 64;
                const uint8_t qhu = bu[128 + nn * 32 + lane];
                const uint8_t lu0 = qlu[lane], lu1 = qlu[lane + 32];
                const float wu0 = (float) scu[is + 0] * (float) ((int) ((lu0 & 0xF) | (((qhu >> 0) & 3) << 4)) - 32);
                const float wu1 = (float) scu[is + 2] * (float) ((int) ((lu1 & 0xF) | (((qhu >> 2) & 3) << 4)) - 32);
                const float wu2 = (float) scu[is + 4] * (float) ((int) ((lu0 >> 4) | (((qhu >> 4) & 3) << 4)) - 32);
                const float wu3 = (float) scu[is + 6] * (float) ((int) ((lu1 >> 4) | (((qhu >> 6) & 3) << 4)) - 32);

                const int xn = x0 + nn * 128 + lane;
#pragma unroll
                for (int t = 0; t < N_CAP; ++t) {
                    if (t >= n) break;
                    const float xv0 = __ldg(xs[t] + xn), xv1 = __ldg(xs[t] + xn + 32);
                    const float xv2 = __ldg(xs[t] + xn + 64), xv3 = __ldg(xs[t] + xn + 96);
                    sg[t] += wg0 * xv0 + wg1 * xv1 + wg2 * xv2 + wg3 * xv3;
                    su[t] += wu0 * xv0 + wu1 * xv1 + wu2 * xv2 + wu3 * xv3;
                }
            }
#pragma unroll
            for (int t = 0; t < N_CAP; ++t) {
                if (t >= n) break;
                ag[t] += dg * sg[t];
                au[t] += du * su[t];
            }
        }
    } else if (type == kQ5_K) {
        const int nb = K / 256;
        for (int bi = 0; bi < nb; ++bi) {
            const uint8_t* bg = wg + (size_t) bi * 176;
            const uint8_t* bu = wu + (size_t) bi * 176;
            const float dg = half_bits_to_float((uint16_t) (bg[0] | (bg[1] << 8)));
            const float mng = half_bits_to_float((uint16_t) (bg[2] | (bg[3] << 8)));
            const float du = half_bits_to_float((uint16_t) (bu[0] | (bu[1] << 8)));
            const float mnu = half_bits_to_float((uint16_t) (bu[2] | (bu[3] << 8)));
            const uint8_t* qg = bg + 4;
            const uint8_t* qu = bu + 4;
            const uint8_t qhg = bg[16 + lane], qhu = bu[16 + lane];
            const int x0 = bi * 256 + lane;
#pragma unroll
            for (int j64 = 0; j64 < 4; ++j64) {
                const uint8_t log_ = bg[48 + 32 * j64 + lane], lou = bu[48 + 32 * j64 + lane];
                const int is0 = 2 * j64, is1 = is0 + 1;
                int scg0, mg0, scg1, mg1, scu0, mu0, scu1, mu1;
                if (is0 < 4) {
                    scg0 = qg[is0] & 63, mg0 = qg[is0 + 4] & 63, scg1 = qg[is1] & 63, mg1 = qg[is1 + 4] & 63;
                    scu0 = qu[is0] & 63, mu0 = qu[is0 + 4] & 63, scu1 = qu[is1] & 63, mu1 = qu[is1 + 4] & 63;
                } else {
                    scg0 = (qg[is0 + 4] & 0xF) | ((qg[is0 - 4] >> 6) << 4), mg0 = (qg[is0 + 4] >> 4) | ((qg[is0] >> 6) << 4);
                    scg1 = (qg[is1 + 4] & 0xF) | ((qg[is1 - 4] >> 6) << 4), mg1 = (qg[is1 + 4] >> 4) | ((qg[is1] >> 6) << 4);
                    scu0 = (qu[is0 + 4] & 0xF) | ((qu[is0 - 4] >> 6) << 4), mu0 = (qu[is0 + 4] >> 4) | ((qu[is0] >> 6) << 4);
                    scu1 = (qu[is1 + 4] & 0xF) | ((qu[is1 - 4] >> 6) << 4), mu1 = (qu[is1 + 4] >> 4) | ((qu[is1] >> 6) << 4);
                }
                const float wg0 = dg * (float) scg0 * (float) ((log_ & 0xF) + (((qhg >> is0) & 1) ? 16 : 0)) - mng * (float) mg0;
                const float wg1 = dg * (float) scg1 * (float) ((log_ >> 4) + (((qhg >> is1) & 1) ? 16 : 0)) - mng * (float) mg1;
                const float wu0 = du * (float) scu0 * (float) ((lou & 0xF) + (((qhu >> is0) & 1) ? 16 : 0)) - mnu * (float) mu0;
                const float wu1 = du * (float) scu1 * (float) ((lou >> 4) + (((qhu >> is1) & 1) ? 16 : 0)) - mnu * (float) mu1;
                const int xp0 = x0 + 64 * j64;
#pragma unroll
                for (int t = 0; t < N_CAP; ++t) {
                    if (t >= n) break;
                    const float xv0 = __ldg(xs[t] + xp0), xv1 = __ldg(xs[t] + xp0 + 32);
                    ag[t] += wg0 * xv0 + wg1 * xv1;
                    au[t] += wu0 * xv0 + wu1 * xv1;
                }
            }
        }
    } else {
        row_dot_multi<float, N_CAP>(type, wg, xs, n, K, og);
        row_dot_multi<float, N_CAP>(type, wu, xs, n, K, ou);
        return;
    }
#pragma unroll
    for (int t = 0; t < N_CAP; ++t) {
        float g_a = ag[t], u_a = au[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            g_a += __shfl_xor_sync(0xffffffffu, g_a, o);
            u_a += __shfl_xor_sync(0xffffffffu, u_a, o);
        }
        og[t] = g_a;
        ou[t] = u_a;
    }
}

constexpr int kGroupWarps = 4, kGroupRows = 4, kGroupSwigluRows = 2;

template <int N_CAP>
__device__ __forceinline__ void experts_gate_up_g_run(const uint8_t* bl, const int* tok_g, const int* orow_g,
                                                      int ng, int ty_gate, int ty_up, size_t eb0, const float* x,
                                                      int C, int F, size_t rb_gate, size_t rb_up, float* gu) {
    const float* xs[N_CAP];
#pragma unroll
    for (int t = 0; t < N_CAP; ++t) xs[t] = x + (size_t) tok_g[t < ng ? t : 0] * C;
    const int warp = threadIdx.x >> 5;
    float out[N_CAP];
    for (int j = 0; j < kGroupRows; ++j) {
        const int row = (blockIdx.x * kGroupWarps + warp) * kGroupRows + j;
        if (row >= 2 * F) break;
        const bool up = row >= F;
        const int r = up ? row - F : row;
        row_dot_multi<float, N_CAP>(up ? ty_up : ty_gate, bl + (up ? eb0 + r * rb_up : r * rb_gate), xs, ng, C, out);
        if ((threadIdx.x & 31) == 0)
            for (int t = 0; t < ng; ++t) gu[(size_t) orow_g[t] * 2 * F + row] = out[t];
    }
}

template <int N_CAP>
__device__ __forceinline__ void experts_gate_up_swiglu_g_run(const uint8_t* bl, const int* tok_g, const int* orow_g,
                                                             int ng, int ty_gate, int ty_up, size_t eb0,
                                                             const float* x, int C, int F, size_t rb_gate,
                                                             size_t rb_up, const float* sg, const float* su,
                                                             float gcap, float ucap, uint16_t* h) {
    const float* xs[N_CAP];
#pragma unroll
    for (int t = 0; t < N_CAP; ++t) xs[t] = x + (size_t) tok_g[t < ng ? t : 0] * C;
    const int warp = threadIdx.x >> 5;
    float og[N_CAP], ou[N_CAP];
    for (int j = 0; j < kGroupSwigluRows; ++j) {
        const int r = (blockIdx.x * kGroupWarps + warp) * kGroupSwigluRows + j;
        if (r >= F) break;
        if (ty_gate == ty_up) {
            row_dot_pair_multi<N_CAP>(ty_gate, bl + (size_t) r * rb_gate, bl + eb0 + (size_t) r * rb_up, xs, ng, C,
                                      og, ou);
        } else {
            row_dot_multi<float, N_CAP>(ty_gate, bl + (size_t) r * rb_gate, xs, ng, C, og);
            row_dot_multi<float, N_CAP>(ty_up, bl + eb0 + (size_t) r * rb_up, xs, ng, C, ou);
        }
        if ((threadIdx.x & 31) == 0) {
            for (int t = 0; t < ng; ++t) {
                const int ro = orow_g[t];
                const float g = og[t] * (sg ? sg[ro] : 1.0f);
                const float u = ou[t] * (su ? su[ro] : 1.0f);
                h[(size_t) ro * F + r] = f2h(gcap * tanhf(g / gcap) * (1.0f / (1.0f + expf(-g))) * ucap * tanhf(u / ucap));
            }
        }
    }
}

template <int N_CAP>
__device__ __forceinline__ void experts_down_g_run(const uint8_t* w, const int* orow_g, int ng, int ty_down,
                                                   const uint16_t* h, int C, int F, size_t rb_down, float* y) {
    const uint16_t* xs[N_CAP];
#pragma unroll
    for (int t = 0; t < N_CAP; ++t) xs[t] = h + (size_t) orow_g[t < ng ? t : 0] * F;
    const int warp = threadIdx.x >> 5;
    float out[N_CAP];
    for (int j = 0; j < kGroupRows; ++j) {
        const int row = (blockIdx.x * kGroupWarps + warp) * kGroupRows + j;
        if (row >= C) break;
        row_dot_multi<uint16_t, N_CAP>(ty_down, w + row * rb_down, xs, ng, F, out);
        if ((threadIdx.x & 31) == 0)
            for (int t = 0; t < ng; ++t) y[(size_t) orow_g[t] * C + row] = out[t];
    }
}

// group g: blob[g], n[g] tokens, their rows of x tok[g][j] and their output rows row[g][j]
__global__ void experts_gate_up_g_kernel(const uint8_t* const* blob, const int* n, const int* tok, const int* orow,
                                         int ty_gate, int ty_up, size_t eb0, const float* x, int C, int F,
                                         size_t rb_gate, size_t rb_up, float* gu) {
    const int g = blockIdx.y, ng = n[g];
    if (ng <= 0) return;
    const uint8_t* bl = blob[g];
    const int* tok_g = tok + g * kGroupMax;
    const int* orow_g = orow + g * kGroupMax;
    if (ng == 1)
        experts_gate_up_g_run<1>(bl, tok_g, orow_g, ng, ty_gate, ty_up, eb0, x, C, F, rb_gate, rb_up, gu);
    else if (ng == 2)
        experts_gate_up_g_run<2>(bl, tok_g, orow_g, ng, ty_gate, ty_up, eb0, x, C, F, rb_gate, rb_up, gu);
    else if (ng <= 4)
        experts_gate_up_g_run<4>(bl, tok_g, orow_g, ng, ty_gate, ty_up, eb0, x, C, F, rb_gate, rb_up, gu);
    else
        experts_gate_up_g_run<kGroupMax>(bl, tok_g, orow_g, ng, ty_gate, ty_up, eb0, x, C, F, rb_gate, rb_up, gu);
}

__global__ void experts_gate_up_swiglu_g_kernel(const uint8_t* const* blob, const int* n, const int* tok,
                                                const int* orow, int ty_gate, int ty_up, size_t eb0, const float* x,
                                                int C, int F, size_t rb_gate, size_t rb_up, const float* sg,
                                                const float* su, float gcap, float ucap, uint16_t* h) {
    const int g = blockIdx.y, ng = n[g];
    if (ng <= 0) return;
    const uint8_t* bl = blob[g];
    const int* tok_g = tok + g * kGroupMax;
    const int* orow_g = orow + g * kGroupMax;
    if (ng == 1)
        experts_gate_up_swiglu_g_run<1>(bl, tok_g, orow_g, ng, ty_gate, ty_up, eb0, x, C, F, rb_gate, rb_up, sg, su,
                                        gcap, ucap, h);
    else if (ng == 2)
        experts_gate_up_swiglu_g_run<2>(bl, tok_g, orow_g, ng, ty_gate, ty_up, eb0, x, C, F, rb_gate, rb_up, sg, su,
                                        gcap, ucap, h);
    else if (ng <= 4)
        experts_gate_up_swiglu_g_run<4>(bl, tok_g, orow_g, ng, ty_gate, ty_up, eb0, x, C, F, rb_gate, rb_up, sg, su,
                                        gcap, ucap, h);
    else
        experts_gate_up_swiglu_g_run<kGroupMax>(bl, tok_g, orow_g, ng, ty_gate, ty_up, eb0, x, C, F, rb_gate, rb_up,
                                                sg, su, gcap, ucap, h);
}

__global__ void experts_down_g_kernel(const uint8_t* const* blob, const int* n, const int* orow, int ty_down,
                                      size_t off_down, const uint16_t* h, int C, int F, size_t rb_down, float* y) {
    const int g = blockIdx.y, ng = n[g];
    if (ng <= 0) return;
    const uint8_t* w = blob[g] + off_down;
    const int* orow_g = orow + g * kGroupMax;
    if (ng == 1)
        experts_down_g_run<1>(w, orow_g, ng, ty_down, h, C, F, rb_down, y);
    else if (ng == 2)
        experts_down_g_run<2>(w, orow_g, ng, ty_down, h, C, F, rb_down, y);
    else if (ng <= 4)
        experts_down_g_run<4>(w, orow_g, ng, ty_down, h, C, F, rb_down, y);
    else
        experts_down_g_run<kGroupMax>(w, orow_g, ng, ty_down, h, C, F, rb_down, y);
}

// ---- attention decode & multi-query decode (F32, FP16, or FP8 KV cache, optional kv_cap ring buffer)

template <class KV>
__device__ __forceinline__ float4 v_load4(const KV* vr, int lane);
template <>
__device__ __forceinline__ float4 v_load4<float>(const float* vr, int lane) {
    const int o = lane * 4;
    if (((uintptr_t) vr & 15) == 0) return __ldg((const float4*) (vr + o));
    return make_float4(vr[o], vr[o + 1], vr[o + 2], vr[o + 3]);
}
template <>
__device__ __forceinline__ float4 v_load4<uint16_t>(const uint16_t* vr, int lane) {
    const int o = lane * 4;
    if (((uintptr_t) vr & 7) == 0) {
        const uint2 v4 = __ldg((const uint2*) (vr + o));
        const float2 f0 = u32_to_f2(v4.x), f1 = u32_to_f2(v4.y);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    return make_float4(h2f(vr[o]), h2f(vr[o + 1]), h2f(vr[o + 2]), h2f(vr[o + 3]));
}
template <>
__device__ __forceinline__ float4 v_load4<uint8_t>(const uint8_t* vr, int lane) {
    const int o = lane * 4;
    if (((uintptr_t) vr & 3) == 0) {
        const uint32_t v4 = __ldg((const uint32_t*) (vr + o));
        const float2 f0 = e4m3fnx2_to_f2((uint16_t) (v4 & 0xFFFFu));
        const float2 f1 = e4m3fnx2_to_f2((uint16_t) (v4 >> 16));
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    return make_float4(e4m3fn_to_f32(vr[o]), e4m3fn_to_f32(vr[o + 1]), e4m3fn_to_f32(vr[o + 2]),
                       e4m3fn_to_f32(vr[o + 3]));
}

template <class KV>
__device__ __forceinline__ void attn_flash_range(const float* qh, const float* rh, const KV* kc, const KV* vc,
                                                 int KD, int g, int kv_cap, int k0, int j0, int j1, int qpos,
                                                 float qk_scale, const float* proj, int d_rel, int extent, int window,
                                                 float* sm_m, float* sm_s, float sm_o[][128], int kv4 = 0,
                                                 int row4 = 0, int kv4k = 0) {
    // (IK2_KV4 / IK2_KV4V: the 4-bit store's rows are `row4` bytes - whole 36-byte blocks of 64 values - and a head's
    //  128 values are two of them, so its base is (g*128/64)*36 into the row.  The read is kv4_lane4: the same lane*4
    //  span the fp8 path takes, decoded from nibbles and the sub-block's own ue4m3 scale rather than one global scale.
    //  The two sides are INDEPENDENT: `kv4` packs V, `kv4k` packs K (IK2_KV4V is K fp8 + V 4-bit), so each side has
    //  its own base and its own reader while the other keeps the fp8 row.)
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int o = lane * 4;
    const float4 q4 = (((uintptr_t) qh & 15) == 0) ? __ldg((const float4*) (qh + o))
                                                    : make_float4(qh[o], qh[o + 1], qh[o + 2], qh[o + 3]);
    const float r_lane = (lane < d_rel) ? __ldg(rh + lane) : 0.0f;
    float m_w = -INFINITY, s_w = 0.0f;
    float4 o_w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int j = j0 + warp; j < j1; j += 4) {
        const int pos = k0 + j;
        const int dist = qpos - pos;
        if (dist < 0 || dist >= window) continue;
        const int slot = kv_cap > 0 ? pos % kv_cap : pos;
        const size_t k_off = kv4k ? (size_t) slot * row4 + (size_t) (g * 128 / 64) * 36
                                  : (size_t) slot * KD + (size_t) g * 128;
        const size_t v_off = kv4 ? (size_t) slot * row4 + (size_t) (g * 128 / 64) * 36
                                 : (size_t) slot * KD + (size_t) g * 128;
        const float4 k4 = kv4k ? kv4_lane4((const uint8_t*) kc + k_off, lane) : v_load4(kc + k_off, lane);
        // (IK2_KVDUMP: the row the kernel actually reads, for one position - the geometry's proof.  c_kv4_dump_pos is
        //  set from the host; lane 0 of warp 0 prints, so one line a head.)
        if (kv4k && c_kv4_dump_pos >= 0 && pos == c_kv4_dump_pos && lane == 0 && warp == 0) {
            const uint8_t* r = (const uint8_t*) kc + k_off;
            // (the VALUE datum the byte dump could not give: what kv4_lane4 returns here, beside the bytes and the slot)
            printf("kv4attn k g=%d slot=%d off=%llu row=%02x%02x%02x%02x %02x%02x%02x%02x %02x k4=(%g %g %g %g)\n", g,
                   slot, (unsigned long long) k_off, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], k4.x, k4.y,
                   k4.z, k4.w);
        }
        float a = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
        float l = wsum(a) * qk_scale;
        if (dist < extent) {
            const float b = (lane < d_rel) ? r_lane * __ldg(proj + (size_t) dist * d_rel + lane) : 0.0f;
            l += wsum(b);
        }
        if (l > -INFINITY) {
            const float4 v4 = kv4 ? kv4_lane4((const uint8_t*) vc + v_off, lane) : v_load4(vc + v_off, lane);
            if (kv4 && c_kv4_dump_pos >= 0 && pos == c_kv4_dump_pos && lane == 0 && warp == 0) {
                const uint8_t* vr = (const uint8_t*) vc + v_off;
                printf("kv4attn v g=%d slot=%d vrow=%02x%02x%02x%02x v4=(%g %g %g %g)\n", g, slot, vr[0], vr[1], vr[2],
                       vr[3], v4.x, v4.y, v4.z, v4.w);
            }
            const float m_new = fmaxf(m_w, l);
            const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
            const float beta = expf(l - m_new);
            m_w = m_new;
            s_w = s_w * alpha + beta;
            o_w.x = o_w.x * alpha + v4.x * beta;
            o_w.y = o_w.y * alpha + v4.y * beta;
            o_w.z = o_w.z * alpha + v4.z * beta;
            o_w.w = o_w.w * alpha + v4.w * beta;
        }
    }
    if (lane == 0) {
        sm_m[warp] = m_w;
        sm_s[warp] = s_w;
    }
    *(float4*) (&sm_o[warp][o]) = o_w;
    __syncthreads();
}

// Unified split kernel for both attn_decode (gridDim.z = 1) and attn_multi (gridDim.z = nq).
template <class KV>
__global__ void attn_split_kernel(const float* q, const float* r, const KV* kc, const KV* vc, int kv_cap, int H,
                                  int Hkv, int k0, int nk, int qpos0, float qk_scale, const float* proj, int d_rel,
                                  int extent, int window, float* part, const int* pos_d, int kv4 = 0, int row4 = 0,
                                  int kv4k = 0) {
    if (pos_d) {   // (tokens of a replayed graph: the first's position read here, the keys they may see from it)
        qpos0 = *pos_d;
        k0 = window < (1 << 30) ? max(0, qpos0 - window + 1) : 0;
        nk = qpos0 + (int) gridDim.z - k0;
    }
    __shared__ float sm_m[4], sm_s[4];
    __shared__ __align__(16) float sm_o[4][128];
    const int h = blockIdx.x, p = blockIdx.y, P = gridDim.y, qi = blockIdx.z, g = h / (H / Hkv), tid = threadIdx.x;
    const int KD = Hkv * 128, qpos = qpos0 + qi;
    const int len = (nk + P - 1) / P, j0 = p * len, j1 = min(nk, j0 + len);
    const float* qh = q + ((size_t) qi * H + h) * 128;
    const float* rh = r + ((size_t) qi * H + h) * d_rel;
    attn_flash_range(qh, rh, kc, vc, KD, g, kv_cap, k0, j0, j1, qpos, qk_scale, proj, d_rel, extent, window, sm_m,
                     sm_s, sm_o, kv4, row4, kv4k);
    const float M = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float sum = 0.0f, o = 0.0f;
    if (M > -INFINITY) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_m[w] == -INFINITY) continue;
            const float f = expf(sm_m[w] - M);
            sum += sm_s[w] * f;
            o += sm_o[w][tid] * f;
        }
    }
    float* pp = part + (((size_t) qi * H + h) * P + p) * 130;
    if (tid == 0) pp[0] = M, pp[1] = sum;
    pp[2 + tid] = o;
}

__global__ void attn_combine_kernel(const float* sink, const float* part, int H, int P, float v_inv_scale, float* out) {
    const int h = blockIdx.x, qi = blockIdx.y, tid = threadIdx.x;
    const float* pp = part + ((size_t) qi * H + h) * P * 130;
    const float sk = sink[(size_t) qi * H + h];
    float M = sk;
    for (int p = 0; p < P; ++p) M = fmaxf(M, pp[(size_t) p * 130]);
    float den = expf(sk - M), o = 0.0f;
    for (int p = 0; p < P; ++p) {
        const float mp = pp[(size_t) p * 130];
        if (mp == -INFINITY) continue;
        const float f = expf(mp - M);
        den += pp[(size_t) p * 130 + 1] * f;
        o += pp[(size_t) p * 130 + 2 + tid] * f;
    }
    out[((size_t) qi * H + h) * 128 + tid] = (o / den) * v_inv_scale;
}

// ---- AT2S (IK2_AT2S=1): attn_split_kernel's keys, a block a K / V head --------------------------------------------
// attn_split_kernel gives a block one query head, so the R = H / Hkv heads of a K / V head each load the same K and
// V row and convert it again - R times the bytes and R times the conversion for the same arithmetic.  Here a block
// takes the K / V head.  A warp still takes one key a step with the same lane's 4 dims (lane * 4) and the same 32-lane
// butterfly, so every head's arithmetic is the old kernel's own, bit for bit - the same trees, the same order, the
// same FP32 accumulations over the same stored values; what is now shared is the row: one load of K and one of V a
// key, converted once, used by all R heads.  The partials stay attn_split_kernel's ([p][head][130] = max, sum,
// o[128]), so attn_combine_kernel merges them unchanged.
constexpr int kSpHeadMax = 4;   // the R this kernel is written for (else attn_split_kernel's own)
constexpr int kSpDRelMax = 32;  // (the bias's rank: a lane its element, as attn_split_kernel's)

template <class KVT, int R>
__global__ void __launch_bounds__(128, 4)
attn_split_at2_kernel(const float* __restrict__ q, const float* __restrict__ r, const KVT* __restrict__ kc,
                      const KVT* __restrict__ vc, int kv_cap, int H, int Hkv, int k0, int nk, int qpos0,
                      float qk_scale, const float* __restrict__ proj, int d_rel, int extent, int window,
                      float* __restrict__ part, const int* pos_d) {
    if (pos_d) {   // (tokens of a replayed graph: the first's position read here, the keys they may see from it)
        qpos0 = *pos_d;
        k0 = window < (1 << 30) ? max(0, qpos0 - window + 1) : 0;
        nk = qpos0 + (int) gridDim.z - k0;
    }
    __shared__ float sm_m[4 * kSpHeadMax], sm_s[4 * kSpHeadMax];   // [warp][head]
    __shared__ __align__(16) float sm_o[kSpHeadMax * 4 * 128];     // [head][warp][dim]
    const int g = blockIdx.x, p = blockIdx.y, P = gridDim.y, qi = blockIdx.z;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int o4 = lane * 4;   // (the lane's 4 dims: attn_split_kernel's own)
    const int qpos = qpos0 + qi, KD = Hkv * 128;
    const int len = (nk + P - 1) / P, j0 = p * len, j1 = min(nk, j0 + len);
    // the lane's 4 dims of each head's q, and its element of the bias's r
    float qh[R][4], r_lane[R];
#pragma unroll
    for (int h = 0; h < R; ++h) {
        const float* qrow = q + ((size_t) qi * H + g * R + h) * 128 + o4;
        const float4 qv = (((uintptr_t) qrow & 15) == 0) ? __ldg((const float4*) qrow)
                                                        : make_float4(qrow[0], qrow[1], qrow[2], qrow[3]);
        qh[h][0] = qv.x, qh[h][1] = qv.y, qh[h][2] = qv.z, qh[h][3] = qv.w;
        r_lane[h] = (lane < d_rel) ? __ldg(r + ((size_t) qi * H + g * R + h) * d_rel + lane) : 0.0f;
    }
    float o_w[R][4], m_w[R], s_w[R];
#pragma unroll
    for (int h = 0; h < R; ++h) {
        o_w[h][0] = o_w[h][1] = o_w[h][2] = o_w[h][3] = 0.0f;
        m_w[h] = -INFINITY, s_w[h] = 0.0f;
    }
    for (int j = j0 + warp; j < j1; j += 4) {
        const int pos = k0 + j, dist = qpos - pos;
        if (dist < 0 || dist >= window) continue;
        const int slot = kv_cap > 0 ? pos % kv_cap : pos;
        const size_t off = (size_t) slot * KD + (size_t) g * 128;
        const float4 k4 = v_load4(kc + off, lane);
        const float4 v4 = v_load4(vc + off, lane);   // (K's and V's rows lie at the same offset)
        const bool inb = dist < extent;
        const float b = (inb && lane < d_rel) ? __ldg(proj + (size_t) dist * d_rel + lane) : 0.0f;
#pragma unroll
        for (int h = 0; h < R; ++h) {
            const float a = qh[h][0] * k4.x + qh[h][1] * k4.y + qh[h][2] * k4.z + qh[h][3] * k4.w;
            float l = wsum(a) * qk_scale;
            if (inb) l += wsum(r_lane[h] * b);
            if (l > -INFINITY) {
                const float m_new = fmaxf(m_w[h], l);
                const float alpha = (m_w[h] == -INFINITY) ? 0.0f : expf(m_w[h] - m_new);
                const float beta = expf(l - m_new);
                m_w[h] = m_new;
                s_w[h] = s_w[h] * alpha + beta;
                o_w[h][0] = o_w[h][0] * alpha + v4.x * beta;
                o_w[h][1] = o_w[h][1] * alpha + v4.y * beta;
                o_w[h][2] = o_w[h][2] * alpha + v4.z * beta;
                o_w[h][3] = o_w[h][3] * alpha + v4.w * beta;
            }
        }
    }
    if (lane == 0)
#pragma unroll
        for (int h = 0; h < R; ++h) sm_m[warp * kSpHeadMax + h] = m_w[h], sm_s[warp * kSpHeadMax + h] = s_w[h];
#pragma unroll
    for (int h = 0; h < R; ++h)
        *(float4*) (&sm_o[(h * 4 + warp) * 128 + o4]) = make_float4(o_w[h][0], o_w[h][1], o_w[h][2], o_w[h][3]);
    __syncthreads();
    const int tid = threadIdx.x;
#pragma unroll
    for (int h = 0; h < R; ++h) {
        const float M = fmaxf(fmaxf(sm_m[h], sm_m[kSpHeadMax + h]),
                              fmaxf(sm_m[2 * kSpHeadMax + h], sm_m[3 * kSpHeadMax + h]));
        float sum = 0.0f, acc = 0.0f;
        if (M > -INFINITY) {
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float mw = sm_m[w * kSpHeadMax + h];
                if (mw == -INFINITY) continue;
                const float f = expf(mw - M);
                sum += sm_s[w * kSpHeadMax + h] * f;
                acc += sm_o[(h * 4 + w) * 128 + tid] * f;
            }
        }
        float* pp = part + (((size_t) qi * H + g * R + h) * P + p) * 130;
        if (tid == 0) pp[0] = M, pp[1] = sum;
        pp[2 + tid] = acc;
    }
}

// (IK2_AT4=1: the FULL layers' decode attention, a lane a key.  Phase A: the lane's own key, all 128 dims, no
//  cross-lane reduce in the key loop; Phase B: one max and one sum a head per 32 keys; Phase C: the PV back on
//  lane-owns-dims with the group's alpha/beta merged into the running state once.  The partials are attn_split_kernel's
//  own ([p][head][130] = max, sum, o[128]), so attn_combine_kernel is untouched.  The online softmax's grouping moves,
//  so this is not bit-exact to attn_split_at2_kernel; the stored fp8/f16 values and the fp32 sums are the same.)
static int at4_p_override(int P, int nk, int window) {
    static const int v = [] {
        const char* e = std::getenv("IK2_AT4_P");
        const int n = e ? std::atoi(e) : 0;
        return n > 0 ? std::clamp(n, 1, 128) : 0;
    }();
    if (!v) return P;
    const int use = std::min(v, P);   // (never above the caller's own: the partials' scratch is sized for it)
    static int said = 0;
    if (said < 8) {
        ++said;
        std::printf("AT4 split count: %d a head (IK2_AT4_P %d, engine %d; nk %d, %s layer)\n", use, v, P, nk,
                    window < (1 << 30) ? "sliding" : "full");
        std::fflush(stdout);
    }
    return use;
}
static bool at4_on() {
    const char* e = std::getenv("IK2_AT4");
    return e && std::atoi(e) != 0;
}

template <class KVT, int R>
__global__ void __launch_bounds__(128, 4)
attn_split_at4_kernel(const float* __restrict__ q, const float* __restrict__ r, const KVT* __restrict__ kc,
                      const KVT* __restrict__ vc, int kv_cap, int H, int Hkv, int k0, int nk, int qpos0,
                      float qk_scale, const float* __restrict__ proj, int d_rel, int extent, int window,
                      float* __restrict__ part, const int* pos_d) {
    if (pos_d) {   // (tokens of a replayed graph: the first's position read here, the keys they may see from it)
        qpos0 = *pos_d;
        k0 = window < (1 << 30) ? max(0, qpos0 - window + 1) : 0;
        nk = qpos0 + (int) gridDim.z - k0;
    }
    __shared__ float sm_q[R * 128];                 // the block's R heads: q's 128 dims, once
    __shared__ float sm_rr[R * 32];                 // ... and their bias r (d_rel <= 32)
    __shared__ float sm_m[4 * kSpHeadMax], sm_s[4 * kSpHeadMax];
    __shared__ __align__(16) float sm_o[kSpHeadMax * 4 * 128];
    const int g = blockIdx.x, p = blockIdx.y, P = gridDim.y, qi = blockIdx.z;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qpos = qpos0 + qi, KD = Hkv * 128;
    const int len = (nk + P - 1) / P, j0 = p * len, j1 = min(nk, j0 + len);
    for (int i = threadIdx.x; i < R * 128; i += blockDim.x)
        sm_q[i] = q[((size_t) qi * H + g * R + (i >> 7)) * 128 + (i & 127)];
    for (int i = threadIdx.x; i < R * 32; i += blockDim.x) {
        const int h = i >> 5, kk = i & 31;
        sm_rr[i] = (kk < d_rel) ? r[((size_t) qi * H + g * R + h) * d_rel + kk] : 0.0f;
    }
    __syncthreads();
    float o_w[R][4], m_w[R], s_w[R];
#pragma unroll
    for (int h = 0; h < R; ++h) {
        o_w[h][0] = o_w[h][1] = o_w[h][2] = o_w[h][3] = 0.0f;
        m_w[h] = -INFINITY, s_w[h] = 0.0f;
    }
    // 32 consecutive keys a warp (a lane a key), striding 128
    for (int jb = j0 + warp * 32; jb < j1; jb += 128) {
        const int j = jb + lane;
        const bool ok = j < j1;
        const int pos = k0 + (ok ? j : 0), dist = qpos - pos;
        const bool vis = ok && dist >= 0 && dist < window;
        const size_t off = (size_t) (kv_cap > 0 ? pos % kv_cap : pos) * KD + (size_t) g * 128;
        float acc[R];
#pragma unroll
        for (int h = 0; h < R; ++h) acc[h] = 0.0f;
        if (vis) {   // Phase A: the lane's key, whole row, q from shared - no shuffle here
            for (int c = 0; c < 32; ++c) {
                const float4 k4 = v_load4(kc + off, c);
                const int d4 = c * 4;
#pragma unroll
                for (int h = 0; h < R; ++h) {
                    const float* qh = sm_q + h * 128 + d4;
                    acc[h] = fmaf(k4.x, qh[0], fmaf(k4.y, qh[1], fmaf(k4.z, qh[2], fmaf(k4.w, qh[3], acc[h]))));
                }
            }
        }
#pragma unroll
        for (int h = 0; h < R; ++h) {   // the relative bias as attn_split_at2 does it, a lane-local dot
            float l = acc[h] * qk_scale;
            if (vis && dist < extent) {
                float b = 0.0f;
                const float* pr = proj + (size_t) dist * d_rel;
                for (int e = 0; e < d_rel; ++e) b = fmaf(sm_rr[h * 32 + e], __ldg(pr + e), b);
                l += b;
            }
            acc[h] = vis ? l : -INFINITY;
        }
        float mg[R], pv[R], sg[R], bsc[R];
#pragma unroll
        for (int h = 0; h < R; ++h) {   // Phase B: one max a head, for the 32 keys
            float m = acc[h];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            mg[h] = m;
        }
#pragma unroll
        for (int h = 0; h < R; ++h) {   // ... the p's, and one sum a head
            pv[h] = (acc[h] == -INFINITY) ? 0.0f : expf(acc[h] - mg[h]);
            float t = pv[h];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
            sg[h] = t;
        }
#pragma unroll
        for (int h = 0; h < R; ++h) {   // the group merged into the warp's running state, once
            bsc[h] = 0.0f;
            if (mg[h] == -INFINITY) continue;
            const float mn = fmaxf(m_w[h], mg[h]);
            const float alpha = (m_w[h] == -INFINITY) ? 0.0f : expf(m_w[h] - mn);
            bsc[h] = expf(mg[h] - mn);
            s_w[h] = s_w[h] * alpha + sg[h] * bsc[h];
            m_w[h] = mn;
#pragma unroll
            for (int i = 0; i < 4; ++i) o_w[h][i] *= alpha;
        }
        for (int t = 0; t < 32; ++t) {   // Phase C: lane owns dims, the keys' p broadcast
            const int jt = jb + t;
            if (jt >= j1) break;
            const int post = k0 + jt, dt = qpos - post;
            if (dt < 0 || dt >= window) continue;
            const size_t offt = (size_t) (kv_cap > 0 ? post % kv_cap : post) * KD + (size_t) g * 128;
            const float4 v4 = v_load4(vc + offt, lane);
#pragma unroll
            for (int h = 0; h < R; ++h) {
                const float wgt = __shfl_sync(0xffffffffu, pv[h], t) * bsc[h];
                o_w[h][0] = fmaf(wgt, v4.x, o_w[h][0]);
                o_w[h][1] = fmaf(wgt, v4.y, o_w[h][1]);
                o_w[h][2] = fmaf(wgt, v4.z, o_w[h][2]);
                o_w[h][3] = fmaf(wgt, v4.w, o_w[h][3]);
            }
        }
    }
    const int tid = threadIdx.x;
    if (lane == 0)
#pragma unroll
        for (int h = 0; h < R; ++h) sm_m[warp * kSpHeadMax + h] = m_w[h], sm_s[warp * kSpHeadMax + h] = s_w[h];
#pragma unroll
    for (int h = 0; h < R; ++h)
        *(float4*) (&sm_o[(h * 4 + warp) * 128 + lane * 4]) = make_float4(o_w[h][0], o_w[h][1], o_w[h][2], o_w[h][3]);
    __syncthreads();
#pragma unroll
    for (int h = 0; h < R; ++h) {   // attn_split_at2_kernel's merge and partials, unchanged
        const float M = fmaxf(fmaxf(sm_m[h], sm_m[kSpHeadMax + h]),
                              fmaxf(sm_m[2 * kSpHeadMax + h], sm_m[3 * kSpHeadMax + h]));
        float sum = 0.0f, acc = 0.0f;
        if (M > -INFINITY) {
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float mw = sm_m[w * kSpHeadMax + h];
                if (mw == -INFINITY) continue;
                const float f = expf(mw - M);
                sum += sm_s[w * kSpHeadMax + h] * f;
                acc += sm_o[(h * 4 + w) * 128 + tid] * f;
            }
        }
        float* pp = part + (((size_t) qi * H + g * R + h) * P + p) * 130;
        if (tid == 0) pp[0] = M, pp[1] = sum;
        pp[2 + tid] = acc;
    }
}

template <int WARPS, int ROWS>
__global__ void mv_blocks_kernel(int type, const uint8_t* W, int N, int K, size_t rb, const float* x, float* y) {
    extern __shared__ float xs[];
    load_xs_f32(x, K, xs);
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    for (int j = 0; j < ROWS; ++j) {
        const int row = (blockIdx.x * WARPS + warp) * ROWS + j;
        if (row >= N) break;
        const float v = row_dot(type, W + (size_t) row * rb, xs, K);
        if ((threadIdx.x & 31) == 0) y[row] = v;
    }
}

// one block a head, 4 warps: register Flash-Decode online softmax per warp, 1 SMEM combine
template <class KV>
__global__ void attn_decode_kernel(const float* q, const float* r, const float* sink, const KV* kc, const KV* vc,
                                   int kv_cap, int H, int Hkv, int k0, int nk, int qpos, float qk_scale,
                                   float v_inv_scale, const float* proj, int d_rel, int extent, int window, float* out,
                                   int kv4 = 0, int row4 = 0, int kv4k = 0) {
    __shared__ float sm_m[4], sm_s[4];
    __shared__ __align__(16) float sm_o[4][128];
    const int h = blockIdx.x, g = h / (H / Hkv), tid = threadIdx.x;
    const int KD = Hkv * 128;
    const float* qh = q + (size_t) h * 128;
    const float* rh = r + (size_t) h * d_rel;
    attn_flash_range(qh, rh, kc, vc, KD, g, kv_cap, k0, 0, nk, qpos, qk_scale, proj, d_rel, extent, window, sm_m, sm_s,
                     sm_o, kv4, row4, kv4k);
    const float sk = sink[h];
    const float M = fmaxf(sk, fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3])));
    float den = expf(sk - M), o = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm_m[w] == -INFINITY) continue;
        const float f = expf(sm_m[w] - M);
        den += sm_s[w] * f;
        o += sm_o[w][tid] * f;
    }
    out[(size_t) h * 128 + tid] = (o / den) * v_inv_scale;
}

__global__ void unpack_kv_fp8_to_f16_vec4_kernel(const uint8_t* kc, const uint8_t* vc, int kv_cap, int k0, int nk,
                                                 int KD, float k_inv_scale, float v_inv_scale, uint16_t* k_out16,
                                                 uint16_t* v_out16) {
    const int kd4 = KD >> 2;
    const int d4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (d4 >= kd4) return;
    for (int j = blockIdx.y; j < nk; j += gridDim.y) {
        const int slot = kv_cap > 0 ? (k0 + j) % kv_cap : (k0 + j);
        const size_t src_off = (size_t) slot * KD;
        const size_t dst_off = (size_t) j * KD;
        if (k_out16) {
            const uint32_t k4 = __ldg((const uint32_t*) (kc + src_off) + d4);
            const float2 f0 = e4m3fnx2_to_f2((uint16_t) (k4 & 0xFFFFu));
            const float2 f1 = e4m3fnx2_to_f2((uint16_t) (k4 >> 16));
            ((uint2*) (k_out16 + dst_off))[d4] = make_uint2(f2_to_u32(f0.x * k_inv_scale, f0.y * k_inv_scale),
                                                            f2_to_u32(f1.x * k_inv_scale, f1.y * k_inv_scale));
        }
        if (v_out16) {
            const uint32_t v4 = __ldg((const uint32_t*) (vc + src_off) + d4);
            const float2 f0 = e4m3fnx2_to_f2((uint16_t) (v4 & 0xFFFFu));
            const float2 f1 = e4m3fnx2_to_f2((uint16_t) (v4 >> 16));
            ((uint2*) (v_out16 + dst_off))[d4] = make_uint2(f2_to_u32(f0.x * v_inv_scale, f0.y * v_inv_scale),
                                                            f2_to_u32(f1.x * v_inv_scale, f1.y * v_inv_scale));
        }
    }
}

__global__ void unpack_kv_fp8_to_f16_kernel(const uint8_t* kc, const uint8_t* vc, int kv_cap, int k0, int nk, int KD,
                                            float k_inv_scale, float v_inv_scale, uint16_t* k_out16,
                                            uint16_t* v_out16) {
    const size_t total = (size_t) nk * KD;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t) gridDim.x * blockDim.x) {
        const int j = (int) (idx / (size_t) KD);
        const int d = (int) (idx % (size_t) KD);
        const int slot = kv_cap > 0 ? (k0 + j) % kv_cap : (k0 + j);
        const size_t src = (size_t) slot * KD + d;
        if (k_out16) k_out16[idx] = f2h(e4m3fn_to_f32(kc[src]) * k_inv_scale);
        if (v_out16) v_out16[idx] = f2h(e4m3fn_to_f32(vc[src]) * v_inv_scale);
    }
}

// ---- the resident token path: every expert in VRAM and nothing of a token on the host

// y [N] = W [N][K] FP16 . x [K]: a warp a row (the small dense matrices kept in FP16: sinks, dynamic taps, the router)
template <int WARPS>
__global__ void mv_f16_kernel(const uint16_t* __restrict__ W, int N, int K, const float* __restrict__ x,
                              float* __restrict__ y) {
    const int row = blockIdx.x * WARPS + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= N) return;
    const uint16_t* w = W + (size_t) row * K;
    float a = 0.0f;
    for (int i = lane; i < K; i += 32) a += h2f(w[i]) * x[i];
    a = wsum(a);
    if (lane == 0) y[row] = a;
}

// a product's row through its short conv (conv4_fused_kernel's arithmetic for one token): false if the row has none
__device__ __forceinline__ bool mv_conv_row(const MvConv& cv, int row, float x_new) {
    const int c = row - cv.r0;
    if (c < 0 || c >= cv.n) return false;
    const float h0 = cv.hist[c], h1 = cv.hist[(size_t) cv.n + c], h2 = cv.hist[(size_t) 2 * cv.n + c];
    const float* wc = cv.w + (size_t) c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float a = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x_new;
    if (cv.dyn) {
        const float* dc = cv.dyn + (size_t) (c / (cv.n / cv.heads)) * 4;
        a += dc[0] * x_new + dc[1] * h2 + dc[2] * h1 + dc[3] * h0;
    }
    if (cv.res) a += cv.res[c];
    cv.y[c] = a;
    cv.hist[c] = h1;
    cv.hist[(size_t) cv.n + c] = h2;
    cv.hist[(size_t) 2 * cv.n + c] = x_new;
    return true;
}

// y [N] = W . x for a Q8_0 matrix kept planar - its values q [N][K] int8 and its blocks' scales d [N][K / 32] FP16 -
// so that a warp reads 128 values an instruction; x where it is.  A warp a row; a row of c0's or c1's goes through
// its short conv instead of to y (a launch less a conv: a token's launches each cost 2 us and more).
template <int WARPS>
__global__ void mv_q8p_kernel(const int8_t* __restrict__ q, const uint16_t* __restrict__ d, int N, int K,
                              const float* __restrict__ x, float* y, MvConv c0, MvConv c1, MvAlt a0, MvAlt a1) {
    const int row = blockIdx.x * WARPS + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= N) return;
    const uint32_t* qr = (const uint32_t*) (q + (size_t) row * K);
    const uint16_t* dr = d + (size_t) row * (K >> 5);
    // (a0's and a1's rows have an input of their own: several products of a layer's fused matrix in one launch)
    const float4* x4 = (const float4*) ((unsigned) (row - a0.r0) < (unsigned) a0.n   ? a0.x
                                        : (unsigned) (row - a1.r0) < (unsigned) a1.n ? a1.x
                                                                                     : x);
    float acc = 0.0f;
#ifdef STRATA_USE_HIP
    if ((K & 255) == 0) {   // (AMD: 8 values a lane a step - a wave reads 256 bytes an instruction, three steps ahead)
        const uint2* q2 = (const uint2*) qr;
#pragma unroll 3
        for (int it = 0, n_it = K >> 8; it < n_it; ++it) {
            const uint2 w = __ldg(q2 + it * 32 + lane);
            const float4 xa = __ldg(x4 + (it * 32 + lane) * 2), xb = __ldg(x4 + (it * 32 + lane) * 2 + 1);
            const float dv = h2f(__ldg(dr + it * 8 + (lane >> 2)));
            acc += dv * ((float) (int8_t) (w.x & 0xFFu) * xa.x + (float) (int8_t) ((w.x >> 8) & 0xFFu) * xa.y +
                         (float) (int8_t) ((w.x >> 16) & 0xFFu) * xa.z + (float) (int8_t) (w.x >> 24) * xa.w +
                         (float) (int8_t) (w.y & 0xFFu) * xb.x + (float) (int8_t) ((w.y >> 8) & 0xFFu) * xb.y +
                         (float) (int8_t) ((w.y >> 16) & 0xFFu) * xb.z + (float) (int8_t) (w.y >> 24) * xb.w);
        }
    } else
#endif
    for (int it = 0, n_it = K >> 7; it < n_it; ++it) {
        const uint32_t w = __ldg(qr + it * 32 + lane);
        const float4 xv = __ldg(x4 + it * 32 + lane);
        const float dv = h2f(__ldg(dr + it * 4 + (lane >> 3)));
        if (tune_fma()) {   // (IK2_TUNE: the four products as one chain, the block's scale fused into the sum)
            acc = fmaf(dv, fmaf((float) (int8_t) (w >> 24), xv.w,
                                fmaf((float) (int8_t) ((w >> 16) & 0xFFu), xv.z,
                                     fmaf((float) (int8_t) ((w >> 8) & 0xFFu), xv.y,
                                          (float) (int8_t) (w & 0xFFu) * xv.x))),
                       acc);
        } else {
            acc += dv * ((float) (int8_t) (w & 0xFFu) * xv.x + (float) (int8_t) ((w >> 8) & 0xFFu) * xv.y +
                         (float) (int8_t) ((w >> 16) & 0xFFu) * xv.z + (float) (int8_t) (w >> 24) * xv.w);
        }
    }
    acc = wsum(acc);
    if (lane == 0 && !mv_conv_row(c0, row, acc) && !mv_conv_row(c1, row, acc)) y[row] = acc;
}
__global__ void decode_q8p_f16_kernel(const int8_t* __restrict__ q, const uint16_t* __restrict__ d, size_t n,
                                      uint16_t* __restrict__ out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2h(h2f(d[i >> 5]) * (float) q[i]);
}

// the routed slots' tables from the picks, on the device: slot i's expert e = top[i] - its blocks, its token, its
// scales; wt = the route weight times down's scale
__global__ void route_gather_kernel(const int* __restrict__ top, const float* __restrict__ w,
                                    const uint8_t* const* __restrict__ tab, const float* __restrict__ sg_t,
                                    const float* __restrict__ su_t, const float* __restrict__ sd_t, int S, int K,
                                    const uint8_t** blob, int* tok, int* inv, float* sg, float* su, float* wt) {
    const int i = threadIdx.x;
    if (i >= S) return;
    const int e = top[i];
    blob[i] = tab[e];
    tok[i] = i / K;
    inv[i] = i;
    sg[i] = sg_t ? sg_t[e] : 1.0f;
    su[i] = su_t ? su_t[e] : 1.0f;
    wt[i] = w[i] * (sd_t ? sd_t[e] : 1.0f);
}
// One token's routing in one launch: route's picks and weights and route_gather's tables, the same values.  A
// thread an expert: its rank is the count of the experts ahead of it (larger sigmoid + bias; a tie: the lower
// expert), the K of rank under K are the picks, and a pick's place among them - ascending experts - is the count of
// picks under it.  (route_warp_kernel finds them by K rounds of one warp's argmax: 10 us of a lone warp's latency.)
__global__ void route_token_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int E, int K,
                                   float scale, const uint8_t* const* __restrict__ tab, const float* __restrict__ sg_t,
                                   const float* __restrict__ su_t, const float* __restrict__ sd_t, int* top, float* w,
                                   const uint8_t** blob, int* tok, int* inv, float* sg, float* su, float* wt,
                                   const float* x, int width, uint16_t* x_limbs, const uint8_t* resid, int tail_n,
                                   const uint8_t* cheap) {
    if (blockIdx.x) {   // (the blocks after the first: x = hi + lo in FP16, [2][width] - experts_gate_up_swiglu_mma's input)
        const int i = (blockIdx.x - 1) * blockDim.x + threadIdx.x;
        if (i < width) {
            const uint16_t hi = f2h(x[i]);
            x_limbs[i] = hi, x_limbs[width + i] = f2h(x[i] - h2f(hi));
        }
        return;
    }
    extern __shared__ float rt_sm[];
    float* val = rt_sm;                                       // [E] sigmoid + bias
    uint32_t* picked = (uint32_t*) (rt_sm + E);               // [warps] a warp's picks, a bit a lane
    float* sig = (float*) (picked + (blockDim.x >> 5));       // [K] the picks' sigmoids in order, [K]: their sum
    int* rks = (int*) (sig + K + 1);                          // [K] the picks' ranks (IK2_TAIL_SKIP)
    const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
    const float sl = e < E ? 1.0f / (1.0f + expf(-__ldg(logits + e))) : 0.0f;
    const float v = e < E ? sl + __ldg(bias + e) : -INFINITY;
    if (e < E) val[e] = v;
    __syncthreads();
    int rank = 0;
    for (int j = 0; j < E; ++j) {
        const float o = val[j];
        rank += (o > v || (o == v && j < e)) ? 1 : 0;
    }
    const bool pick = e < E && rank < K;
    const uint32_t mine = __ballot_sync(0xffffffffu, pick);
    if (lane == 0) picked[warp] = mine;
    __syncthreads();
    int pos = __popc(mine & ((1u << lane) - 1u));
    for (int ww = 0; ww < warp; ++ww) pos += __popc(picked[ww]);
    if (pick) sig[pos] = sl, rks[pos] = rank;
    __syncthreads();
    if (e == 0) {   // (the sum in route's order: the same weights to the bit)
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) sum += sig[k];
        sig[K] = sum;
    }
    __syncthreads();
    if (pick) {
        const float wk = sl / (sig[K] + 1e-20f) * scale;
        top[pos] = e;
        w[pos] = wk;
        blob[pos] = tab[e];
        tok[pos] = 0;
        inv[pos] = pos;
        sg[pos] = sg_t ? sg_t[e] : 1.0f;
        su[pos] = su_t ? su_t[e] : 1.0f;
        wt[pos] = wk * (sd_t ? sd_t[e] : 1.0f);
    }
    if (tail_n > 0 && resid && cheap) {   // (IK2_TAIL_SKIP: the deep picks neither resident nor lane-served, out)
        __syncthreads();
        if (e == 0) {
            bool keep[kRouteMax];
            float sum = 0.0f;
            int low = -1, any = -1;   // (as route_warp_kernel's: the lowest kept expert in VRAM, else the lowest kept)
            for (int k = 0; k < K; ++k) {
                keep[k] = rks[k] < tail_n || (resid[top[k]] | cheap[top[k]]) != 0;
                if (keep[k]) sum += sig[k];
            }
            for (int k = 0; k < K; ++k) {
                if (!keep[k]) continue;
                if (any < 0 || top[k] < any) any = top[k];
                if (resid[top[k]] != 0 && (low < 0 || top[k] < low)) low = top[k];
            }
            const int dup = low >= 0 ? low : any;
            for (int k = 0; k < K; ++k) {
                const int en = keep[k] ? top[k] : dup;   // (a left-out slot: a resident pick's expert, at weight 0)
                const float wk = keep[k] ? sig[k] / (sum + 1e-20f) * scale : 0.0f;
                top[k] = en, w[k] = wk, wt[k] = wk * (sd_t ? sd_t[en] : 1.0f);
                blob[k] = tab[en];
                sg[k] = sg_t ? sg_t[en] : 1.0f;
                su[k] = su_t ? su_t[en] : 1.0f;
            }
        }
    }
}

// ---- speculative decoding

__global__ void conv_hist_after_kernel(const float* old, const float* x, int T, int C, float* hist) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int j = 0; j < 3; ++j) {
        const int r = T + j;   // row r of [old; x]
        v[j] = r < 3 ? old[(size_t) r * C + c] : x[(size_t) (r - 3) * C + c];
    }
    for (int j = 0; j < 3; ++j) hist[(size_t) j * C + c] = v[j];
}

__device__ __forceinline__ uint16_t f2bf_rn(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;   // NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

__global__ void to_bf16_kernel(const float* x, size_t n, uint16_t* y) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = f2bf_rn(x[i]);
}

__global__ void mix_rms_kernel(const float* x, int n_tap, size_t tap_stride, int C, const float* alpha, const float* w,
                               float eps, float* out) {
    __shared__ float sh[kBlk];
    const int row = blockIdx.x;
    float a = 0.0f;
    for (int c = threadIdx.x; c < C; c += kBlk) {
        float m = 0.0f;
        for (int t = 0; t < n_tap; ++t) m += alpha[t] * x[(size_t) t * tap_stride + (size_t) row * C + c];
        out[(size_t) row * C + c] = m;
        a += m * m;
    }
    const float r = rsqrtf(bsum(a, sh) / (float) C + eps);
    for (int c = threadIdx.x; c < C; c += kBlk) out[(size_t) row * C + c] *= r * w[c];
}

__global__ void rope_neox_kernel(float* x, int heads, const int* pos, float theta) {
    const int row = blockIdx.x, h = blockIdx.y, i = threadIdx.x;   // i < 64
    const float inv = 1.0f / powf(theta, (float) (2 * i) / 128.0f);
    const float ang = (float) pos[row] * inv;
    float sn, cs;
    sincosf(ang, &sn, &cs);
    float* p = x + ((size_t) row * heads + h) * 128;
    const float a = p[i], b = p[i + 64];
    p[i] = a * cs - b * sn;
    p[i + 64] = b * cs + a * sn;
}

// a block a (head, query): the logits a key a warp, softmax, the values
// the drafter's attention, flash-decoding style: a block a (head, key chunk) for all the block's queries (nq <= 8) -
// a key's K and V rows read once for them - its unnormalised output and (max, sum) a query, then merged.  Keys: the
// context [k_lo, k_hi) (rows of a ring of cap: (k_lo + j) % cap) and the block's own nq (kb, vb).
constexpr int kDraftQ = 8;
__device__ __forceinline__ float ld_f(const float* p) { return *p; }
__device__ __forceinline__ float ld_f(const uint16_t* p) { return h2f(*p); }
template <class KVT>
__global__ void draft_attn_part_kernel(const float* q, const KVT* kc, const KVT* vc, int k_lo, int k_hi,
                                       const float* kb, const float* vb, int nq, int H, int Hkv, float scale, int per,
                                       float* lgs, float* part_o, float2* part_ml, int cap) {
    __shared__ float sh[128];
    __shared__ float qs[kDraftQ][128];
    __shared__ float mrow[kDraftQ];
    const int h = blockIdx.x, sp = blockIdx.y, S = gridDim.y, g = h / (H / Hkv), tid = threadIdx.x, lane = tid & 31,
              warp = tid >> 5;
    const int KD = Hkv * 128, nc = k_hi - k_lo, nk = nc + nq;
    const int j0 = min(nk, sp * per), j1 = min(nk, j0 + per), n = j1 - j0;
    for (int qi = 0; qi < nq; ++qi) qs[qi][tid] = q[((size_t) qi * H + h) * 128 + tid];
    __syncthreads();
    float* lg = lgs + ((size_t) h * S + sp) * kDraftQ * per;   // [nq][per]
    float mx[kDraftQ];
#pragma unroll
    for (int qi = 0; qi < kDraftQ; ++qi) mx[qi] = -INFINITY;
    for (int jj = warp; jj < n; jj += 4) {
        const int j = j0 + jj;
        float k0, k1, k2, k3;
        if (j < nc) {
            const KVT* kr = kc + (size_t) ((k_lo + j) % cap) * KD + (size_t) g * 128;
            k0 = ld_f(kr + lane), k1 = ld_f(kr + lane + 32), k2 = ld_f(kr + lane + 64), k3 = ld_f(kr + lane + 96);
        } else {
            const float* kr = kb + (size_t) (j - nc) * KD + (size_t) g * 128;
            k0 = kr[lane], k1 = kr[lane + 32], k2 = kr[lane + 64], k3 = kr[lane + 96];
        }
#pragma unroll
        for (int qi = 0; qi < kDraftQ; ++qi) {
            if (qi >= nq) break;
            float a = qs[qi][lane] * k0 + qs[qi][lane + 32] * k1 + qs[qi][lane + 64] * k2 + qs[qi][lane + 96] * k3;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            a *= scale;
            if (lane == 0) lg[(size_t) qi * per + jj] = a;
            mx[qi] = fmaxf(mx[qi], a);
        }
    }
    __syncthreads();
    for (int qi = 0; qi < nq; ++qi) {
        const float m = bmax(mx[qi], sh);
        float a = 0.0f;
        for (int jj = tid; jj < n; jj += 128) {
            const float e = m == -INFINITY ? 0.0f : expf(lg[(size_t) qi * per + jj] - m);
            lg[(size_t) qi * per + jj] = e;
            a += e;
        }
        const float l = bsum(a, sh);
        if (tid == 0) mrow[qi] = m, part_ml[((size_t) sp * H + h) * kDraftQ + qi] = make_float2(m, l);
    }
    __syncthreads();
    float o[kDraftQ];
#pragma unroll
    for (int qi = 0; qi < kDraftQ; ++qi) o[qi] = 0.0f;
    for (int jj = 0; jj < n; ++jj) {
        const int j = j0 + jj;
        const float v = j < nc ? ld_f(vc + (size_t) ((k_lo + j) % cap) * KD + (size_t) g * 128 + tid)
                               : vb[(size_t) (j - nc) * KD + (size_t) g * 128 + tid];
#pragma unroll
        for (int qi = 0; qi < kDraftQ; ++qi)
            if (qi < nq) o[qi] += lg[(size_t) qi * per + jj] * v;
    }
    for (int qi = 0; qi < nq; ++qi) part_o[(((size_t) sp * H + h) * kDraftQ + qi) * 128 + tid] = o[qi];
}
__global__ void draft_attn_merge_kernel(const float* part_o, const float2* part_ml, int S, int H, float* out) {
    const int h = blockIdx.x, qi = blockIdx.y, tid = threadIdx.x;
    float m = -INFINITY;
    for (int sp = 0; sp < S; ++sp) m = fmaxf(m, part_ml[((size_t) sp * H + h) * kDraftQ + qi].x);
    float den = 0.0f, acc = 0.0f;
    for (int sp = 0; sp < S; ++sp) {
        const float2 ml = part_ml[((size_t) sp * H + h) * kDraftQ + qi];
        const float c = ml.x == -INFINITY ? 0.0f : expf(ml.x - m);
        den += ml.y * c;
        acc += part_o[(((size_t) sp * H + h) * kDraftQ + qi) * 128 + tid] * c;
    }
    out[((size_t) qi * H + h) * 128 + tid] = acc / den;
}

__global__ void silu_mul_bf16_kernel(const float* gu, int T, int F, uint16_t* out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) T * F) return;
    const size_t t = i / F, f = i % F;
    const float g = gu[t * 2 * F + f], u = gu[t * 2 * F + F + f];
    out[i] = f2bf_rn(g / (1.0f + expf(-g)) * u);
}

__global__ void rnn_inputs_kernel(const float* state, const uint16_t* emb, const int* prev, const float* hidden,
                                  const float* f, int R, int C, uint16_t* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int W = 2 * R + 2 * C;
    if (i >= W) return;
    float v;
    if (i < R) v = state[i];
    else if (i < 2 * R) v = bf2f(emb[(size_t) (*prev) * R + (i - R)]);
    else if (i < 2 * R + C) v = hidden[i - 2 * R];
    else v = f[i - 2 * R - C];
    out[i] = f2bf_rn(v);
}

__global__ void rnn_gates_kernel(const float* proj, const float* bias, int R, float* state, float* latent) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R) return;
    const float gr = proj[i] + bias[i], cr = proj[R + i] + bias[R + i], orw = proj[2 * R + i] + bias[2 * R + i];
    const float gate = 1.0f / (1.0f + expf(-gr));
    state[i] = gate * state[i] + (1.0f - gate) * tanhf(cr);
    latent[i] = tanhf(orw);
}

constexpr int kArgmaxMaxPartials = 1024;
__device__ float g_argmax_v[kArgmaxMaxPartials];
__device__ int g_argmax_i[kArgmaxMaxPartials];

__device__ __forceinline__ void argmax_better(float v, int i, float& best, int& idx) {
    if (v > best || (v == best && i < idx)) best = v, idx = i;
}

__device__ __forceinline__ void argmax_block_reduce(float& best, int& idx) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
        argmax_better(ob, oi, best, idx);
    }
    __shared__ float bv[32];
    __shared__ int bi[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (lane == 0) bv[warp] = best, bi[warp] = idx;
    __syncthreads();
    if (warp == 0) {
        best = (lane < nw) ? bv[lane] : -INFINITY;
        idx = (lane < nw) ? bi[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            argmax_better(ob, oi, best, idx);
        }
    }
}

template <bool SINGLE_BLOCK>
__global__ void argmax_sum_part_kernel(const float* a, const float* b, const float* c, int n, int* out) {
    const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    const int gstride = gridDim.x * blockDim.x;
    float best = -INFINITY;
    int idx = 0x7fffffff;
    const bool vec4 = (((uintptr_t) a & 15) == 0) && (!b || ((uintptr_t) b & 15) == 0) && (!c || ((uintptr_t) c & 15) == 0);
    if (vec4) {
        const int n4 = n >> 2;
        const float4* a4 = (const float4*) a;
        const float4* b4 = (const float4*) b;
        const float4* c4 = (const float4*) c;
        for (int v4 = gtid; v4 < n4; v4 += gstride) {
            const float4 va = __ldg(a4 + v4);
            const float4 vb = b4 ? __ldg(b4 + v4) : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 vc = c4 ? __ldg(c4 + v4) : make_float4(0.f, 0.f, 0.f, 0.f);
            const int base = v4 << 2;
            argmax_better(va.x + vb.x + vc.x, base + 0, best, idx);
            argmax_better(va.y + vb.y + vc.y, base + 1, best, idx);
            argmax_better(va.z + vb.z + vc.z, base + 2, best, idx);
            argmax_better(va.w + vb.w + vc.w, base + 3, best, idx);
        }
        for (int v = (n4 << 2) + gtid; v < n; v += gstride)
            argmax_better(__ldg(a + v) + (b ? __ldg(b + v) : 0.0f) + (c ? __ldg(c + v) : 0.0f), v, best, idx);
    } else {
        for (int v = gtid; v < n; v += gstride)
            argmax_better(__ldg(a + v) + (b ? __ldg(b + v) : 0.0f) + (c ? __ldg(c + v) : 0.0f), v, best, idx);
    }
    argmax_block_reduce(best, idx);
    if (threadIdx.x == 0) {
        if (SINGLE_BLOCK) *out = idx;
        else g_argmax_v[blockIdx.x] = best, g_argmax_i[blockIdx.x] = idx;
    }
}

template <bool SINGLE_BLOCK>
__global__ void argmax_rows_part_kernel(const float* x, int ld, int n_cols, int* out) {
    const int r = blockIdx.y;
    const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    const int gstride = gridDim.x * blockDim.x;
    const float* row = x + (size_t) r * ld;
    float best = -INFINITY;
    int idx = 0x7fffffff;
    if (((uintptr_t) row & 15) == 0) {
        const int n4 = n_cols >> 2;
        const float4* r4 = (const float4*) row;
        for (int v4 = gtid; v4 < n4; v4 += gstride) {
            const float4 f = __ldg(r4 + v4);
            const int base = v4 << 2;
            argmax_better(f.x, base + 0, best, idx);
            argmax_better(f.y, base + 1, best, idx);
            argmax_better(f.z, base + 2, best, idx);
            argmax_better(f.w, base + 3, best, idx);
        }
        for (int v = (n4 << 2) + gtid; v < n_cols; v += gstride) argmax_better(__ldg(row + v), v, best, idx);
    } else {
        for (int v = gtid; v < n_cols; v += gstride) argmax_better(__ldg(row + v), v, best, idx);
    }
    argmax_block_reduce(best, idx);
    if (threadIdx.x == 0) {
        if (SINGLE_BLOCK) out[r] = idx;
        else g_argmax_v[r * gridDim.x + blockIdx.x] = best, g_argmax_i[r * gridDim.x + blockIdx.x] = idx;
    }
}

template <bool SINGLE_BLOCK>
__global__ void argmax_gemv_f16_part_kernel(const uint16_t* W, int ld, const float* x, const float* base,
                                            const uint16_t* bias_f16, int R, int n, bool use_smem, int* out) {
    extern __shared__ float sx[];
    if (use_smem) {
        for (int r = threadIdx.x; r < R; r += blockDim.x) sx[r] = x[r];
        __syncthreads();
    }
    const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    const int gstride = gridDim.x * blockDim.x;
    float best = -INFINITY;
    int idx = 0x7fffffff;
    const bool vec4 = (((uintptr_t) W & 7) == 0) && ((ld & 3) == 0) &&
                      (!base || ((uintptr_t) base & 15) == 0) && (!bias_f16 || ((uintptr_t) bias_f16 & 7) == 0);
    if (vec4) {
        const int n4 = n >> 2;
        for (int v4 = gtid; v4 < n4; v4 += gstride) {
            const int v = v4 << 2;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const uint16_t* wr = W + v;
            for (int r = 0; r < R; ++r, wr += ld) {
                const float xr = use_smem ? sx[r] : __ldg(x + r);
                const uint2 w4 = __ldg((const uint2*) wr);
                const float2 f0 = u32_to_f2(w4.x), f1 = u32_to_f2(w4.y);
                d0 = fmaf(f0.x, xr, d0);
                d1 = fmaf(f0.y, xr, d1);
                d2 = fmaf(f1.x, xr, d2);
                d3 = fmaf(f1.y, xr, d3);
            }
            if (base) {
                const float4 bs = __ldg((const float4*) (base + v));
                d0 += bs.x, d1 += bs.y, d2 += bs.z, d3 += bs.w;
            }
            if (bias_f16) {
                const uint2 b4 = __ldg((const uint2*) (bias_f16 + v));
                const float2 f0 = u32_to_f2(b4.x), f1 = u32_to_f2(b4.y);
                d0 += f0.x, d1 += f0.y, d2 += f1.x, d3 += f1.y;
            }
            argmax_better(d0, v + 0, best, idx);
            argmax_better(d1, v + 1, best, idx);
            argmax_better(d2, v + 2, best, idx);
            argmax_better(d3, v + 3, best, idx);
        }
        for (int v = (n4 << 2) + gtid; v < n; v += gstride) {
            float d = 0.0f;
            const uint16_t* wr = W + v;
            for (int r = 0; r < R; ++r, wr += ld)
                d = fmaf(h2f(__ldg(wr)), use_smem ? sx[r] : __ldg(x + r), d);
            if (base) d += __ldg(base + v);
            if (bias_f16) d += h2f(__ldg(bias_f16 + v));
            argmax_better(d, v, best, idx);
        }
    } else {
        for (int v = gtid; v < n; v += gstride) {
            float d = 0.0f;
            const uint16_t* wr = W + v;
            for (int r = 0; r < R; ++r, wr += ld)
                d = fmaf(h2f(__ldg(wr)), use_smem ? sx[r] : __ldg(x + r), d);
            if (base) d += __ldg(base + v);
            if (bias_f16) d += h2f(__ldg(bias_f16 + v));
            argmax_better(d, v, best, idx);
        }
    }
    argmax_block_reduce(best, idx);
    if (threadIdx.x == 0) {
        if (SINGLE_BLOCK) *out = idx;
        else g_argmax_v[blockIdx.x] = best, g_argmax_i[blockIdx.x] = idx;
    }
}

__global__ void argmax_final_kernel(int n_partials, int stride_partials, int* out) {
    const int r = blockIdx.x;
    float best = -INFINITY;
    int idx = 0x7fffffff;
    for (int j = threadIdx.x; j < n_partials; j += blockDim.x)
        argmax_better(g_argmax_v[r * stride_partials + j], g_argmax_i[r * stride_partials + j], best, idx);
    argmax_block_reduce(best, idx);
    if (threadIdx.x == 0) out[r] = idx;
}

// fast FP16 decodes: NVFP4 a thread a 16-value sub-block (__byte_perm + uint4 stores); Q8_0 8 threads a 32-value block
// (uint2 stores); Q5_K / Q6_K a warp a 256-value block (4 values/lane with coalesced uint2 stores)
__global__ void decode_f16_nvfp4_kernel(const uint8_t* blocks, size_t nsub, uint16_t* out) {
    const size_t sb = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (sb >= nsub) return;
    const uint8_t* b = blocks + (sb >> 2) * 36;
    const int sub = (int) (sb & 3);
    const float d = ue4m3x((uint8_t) (*(const uint32_t*) b >> (8 * sub)));
    const uint32_t q0 = *(const uint32_t*) (b + 4 + sub * 8), q1 = *(const uint32_t*) (b + 8 + sub * 8);
    const float2 w01 = e2m1_pair_lo(q0), w23 = e2m1_pair_lo(q0 >> 16);
    const float2 w45 = e2m1_pair_lo(q1), w67 = e2m1_pair_lo(q1 >> 16);
    const float2 w89 = e2m1_pair_hi(q0), wAB = e2m1_pair_hi(q0 >> 16);
    const float2 wCD = e2m1_pair_hi(q1), wEF = e2m1_pair_hi(q1 >> 16);
    const uint4 o0 = make_uint4(f2_to_u32(w01.x * d, w01.y * d), f2_to_u32(w23.x * d, w23.y * d),
                                f2_to_u32(w45.x * d, w45.y * d), f2_to_u32(w67.x * d, w67.y * d));
    const uint4 o1 = make_uint4(f2_to_u32(w89.x * d, w89.y * d), f2_to_u32(wAB.x * d, wAB.y * d),
                                f2_to_u32(wCD.x * d, wCD.y * d), f2_to_u32(wEF.x * d, wEF.y * d));
    uint4* o = (uint4*) (out + sb * 16);
    o[0] = o0;
    o[1] = o1;
}

__global__ void decode_f16_q8_kernel(const uint8_t* blocks, size_t nblk, uint16_t* out) {
    const size_t tid_g = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t bi = tid_g >> 3;
    if (bi >= nblk) return;
    const int sub = (int) (tid_g & 7);
    const uint8_t* b = blocks + bi * 34;
    const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
    const uint8_t* qp = b + 2 + sub * 4;
    int8_t q0, q1, q2, q3;
    if (((uintptr_t) qp & 3) == 0) {
        const uint32_t q4 = *(const uint32_t*) qp;
        q0 = (int8_t) (q4 & 0xFFu);
        q1 = (int8_t) ((q4 >> 8) & 0xFFu);
        q2 = (int8_t) ((q4 >> 16) & 0xFFu);
        q3 = (int8_t) (q4 >> 24);
    } else {
        q0 = (int8_t) qp[0], q1 = (int8_t) qp[1], q2 = (int8_t) qp[2], q3 = (int8_t) qp[3];
    }
    uint16_t* dst = out + bi * 32 + sub * 4;
    if (((uintptr_t) dst & 7) == 0) {
        *(uint2*) dst = make_uint2(f2_to_u32(d * (float) q0, d * (float) q1),
                                   f2_to_u32(d * (float) q2, d * (float) q3));
    } else {
        dst[0] = f2h(d * (float) q0), dst[1] = f2h(d * (float) q1);
        dst[2] = f2h(d * (float) q2), dst[3] = f2h(d * (float) q3);
    }
}

__device__ __forceinline__ void store_f16x4(uint16_t* dst, float v0, float v1, float v2, float v3) {
    if (((uintptr_t) dst & 7) == 0) {
        *(uint2*) dst = make_uint2(f2_to_u32(v0, v1), f2_to_u32(v2, v3));
    } else {
        dst[0] = f2h(v0), dst[1] = f2h(v1), dst[2] = f2h(v2), dst[3] = f2h(v3);
    }
}

// one thread per 32-value sub-block of IQ3_XXS / IQ4_XS -> 32 FP16 (ggml's dequantize_row_iq3_xxs / iq4_xs values)
__global__ void decode_f16_iq_kernel(int type, const uint8_t* blocks, size_t nsub, uint16_t* out) {
    const size_t sb = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (sb >= nsub) return;
    const int ib = (int) (sb & 7);
    float y[32];
    if (type == kIQ3_XXS) {
        const uint8_t* b = blocks + (sb >> 3) * 98;
        const float d = half_bits_to_float(__ldg((const uint16_t*) b));
        const uint16_t* qs = (const uint16_t*) (b + 2 + 8 * ib);
        const uint16_t* sp = (const uint16_t*) (b + 66 + 4 * ib);
        const uint32_t aux = (uint32_t) __ldg(sp) | ((uint32_t) __ldg(sp + 1) << 16);
        const float db = d * (0.5f + (float) (aux >> 28)) * 0.5f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qq = __ldg(qs + l);
            const uint32_t g1 = __ldg(ik2_iq::dev::iq3xxs_grid + (qq & 0xFFu));
            const uint32_t g2 = __ldg(ik2_iq::dev::iq3xxs_grid + (qq >> 8));
            const uint32_t sg = iq_signs8((aux >> (7 * l)) & 127u);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                y[8 * l + j] = db * (float) ((g1 >> (8 * j)) & 0xFFu) * ((sg >> j) & 1u ? -1.0f : 1.0f);
                y[8 * l + 4 + j] = db * (float) ((g2 >> (8 * j)) & 0xFFu) * ((sg >> (4 + j)) & 1u ? -1.0f : 1.0f);
            }
        }
    } else {
        const uint8_t* b = blocks + (sb >> 3) * 136;
        const uint32_t h = __ldg((const uint32_t*) b), sl = __ldg((const uint32_t*) (b + 4));
        const float d = half_bits_to_float((uint16_t) (h & 0xFFFFu));
        const int ls = (int) ((sl >> (4 * ib)) & 0xFu) | (int) (((h >> (16 + 2 * ib)) & 3u) << 4);
        const float dl = d * (float) (ls - 32);
        const uint8_t* q = b + 8 + 16 * ib;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t v = __ldg(q + j);
            y[j] = dl * (float) ik2_iq::dev::kvalues_iq4nl[v & 0xF];
            y[16 + j] = dl * (float) ik2_iq::dev::kvalues_iq4nl[v >> 4];
        }
    }
    uint32_t* o = (uint32_t*) (out + sb * 32);
#pragma unroll
    for (int j = 0; j < 16; ++j) o[j] = (uint32_t) f2h(y[2 * j]) | ((uint32_t) f2h(y[2 * j + 1]) << 16);
}

__global__ void decode_f16_k_kernel(int type, const uint8_t* blocks, size_t nblk, uint16_t* out) {
    const size_t bi = (size_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (bi >= nblk) return;
    const int lane = threadIdx.x & 31;
    const int gr = lane >> 3, l0 = (lane & 7) * 4;
    uint16_t* y = out + bi * 256;
    if (type == kQ6_K) {
        const uint8_t* b = blocks + bi * 210;
        const float d = half_bits_to_float((uint16_t) (b[208] | (b[209] << 8)));
        const int8_t* sc = (const int8_t*) (b + 192);
        const int qd = gr;
        const int sh = 2 * qd;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const float d_sc = d * (float) sc[n * 8 + (l0 >> 4) + 2 * qd];
            const uint8_t* qlp = b + n * 64 + ((qd & 1) ? 32 : 0) + l0;
            const uint8_t* qhp = b + 128 + n * 32 + l0;
            uint8_t lo[4], qh[4];
            if (((uintptr_t) qlp & 1) == 0) {
                const uint16_t lo0 = *(const uint16_t*) qlp, lo1 = *(const uint16_t*) (qlp + 2);
                const uint16_t qh0 = *(const uint16_t*) qhp, qh1 = *(const uint16_t*) (qhp + 2);
                lo[0] = (uint8_t) lo0, lo[1] = (uint8_t) (lo0 >> 8);
                lo[2] = (uint8_t) lo1, lo[3] = (uint8_t) (lo1 >> 8);
                qh[0] = (uint8_t) qh0, qh[1] = (uint8_t) (qh0 >> 8);
                qh[2] = (uint8_t) qh1, qh[3] = (uint8_t) (qh1 >> 8);
            } else {
                for (int k = 0; k < 4; ++k) lo[k] = qlp[k], qh[k] = qhp[k];
            }
            float f[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int nib = qd >= 2 ? (lo[k] >> 4) : (lo[k] & 0xF);
                const int q = (int) (nib | (((qh[k] >> sh) & 3) << 4)) - 32;
                f[k] = d_sc * (float) q;
            }
            store_f16x4(y + n * 128 + qd * 32 + l0, f[0], f[1], f[2], f[3]);
        }
    } else {   // Q5_K
        const uint8_t* b = blocks + bi * 176;
        const float d = half_bits_to_float((uint16_t) (b[0] | (b[1] << 8)));
        const float mn = half_bits_to_float((uint16_t) (b[2] | (b[3] << 8)));
        const uint8_t* q = b + 4;
        const uint8_t* qhp = b + 16 + l0;
        const uint32_t qh4 = (((uintptr_t) qhp & 3) == 0)
                                 ? *(const uint32_t*) qhp
                                 : ((uint32_t) qhp[0] | ((uint32_t) qhp[1] << 8) | ((uint32_t) qhp[2] << 16) |
                                    ((uint32_t) qhp[3] << 24));
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int is = pass * 4 + gr, j64 = is >> 1, half = is & 1;
            int sc, m;
            if (is < 4) {
                sc = q[is] & 63, m = q[is + 4] & 63;
            } else {
                sc = (q[is + 4] & 0xF) | ((q[is - 4] >> 6) << 4), m = (q[is + 4] >> 4) | ((q[is] >> 6) << 4);
            }
            const float dsc = d * (float) sc, mnm = mn * (float) m;
            const uint8_t* lop = b + 48 + 32 * j64 + l0;
            const uint32_t lo4 = (((uintptr_t) lop & 3) == 0)
                                     ? *(const uint32_t*) lop
                                     : ((uint32_t) lop[0] | ((uint32_t) lop[1] << 8) | ((uint32_t) lop[2] << 16) |
                                        ((uint32_t) lop[3] << 24));
            float f[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t lo_k = (lo4 >> (8 * k)) & 0xFFu;
                const uint32_t qh_k = (qh4 >> (8 * k)) & 0xFFu;
                const int val = (half ? (lo_k >> 4) : (lo_k & 0xF)) + (((qh_k >> is) & 1) ? 16 : 0);
                f[k] = dsc * (float) val - mnm;
            }
            store_f16x4(y + is * 32 + l0, f[0], f[1], f[2], f[3]);
        }
    }
}

__global__ void decode_f16_kernel(int type, const uint8_t* blocks, size_t n, uint16_t* out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2h(decode_value(type, blocks, i));
}
// one thread per 32-value sub-block of the types sub32_values reads -> 32 FP16
__global__ void decode_f16_sub32_kernel(int type, const uint8_t* blocks, size_t nsub, uint16_t* out) {
    const size_t sb = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (sb >= nsub) return;
    float y[32];
    sub32_values(type, blocks, (int) sb, y);
    uint16_t* o = out + sb * 32;
#pragma unroll
    for (int j = 0; j < 8; ++j) store_f16x4(o + 4 * j, y[4 * j], y[4 * j + 1], y[4 * j + 2], y[4 * j + 3]);
}
__global__ void decode_f32_kernel(int type, const uint8_t* blocks, size_t n, float* out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = decode_value(type, blocks, i);
}

unsigned grid(size_t n, int b = kBlk) { return (unsigned) ((n + b - 1) / b); }


// the int8 pairs of Q8_0 blocks as FP16 (exact), and those times a block scale
__device__ __forceinline__ uint32_t q8_pair(uint32_t w) {
    const uint32_t u = __byte_perm(w ^ 0x80808080u, 0x64646464u, 0x4140);
    return h2_sub(u, 0x64806480u);
}
__device__ __forceinline__ uint32_t q8_h2(uint32_t w, uint32_t scale) { return h2_mul(q8_pair(w), scale); }

// Quantized planar Q8 GEMM for the small verify/prefill tiles. One scale covers
// both 16-wide MMA instructions. Packing the signed bytes via 1024+u is exact
// for all 256 inputs; the product rounds to half as in decode_q8p_f16_kernel.
template <int Splits>
__global__ void q8_mma_tile(const int8_t* q, const uint16_t* scales, int N, int K, const uint16_t* x, int T, float* out,
                            int ldy) {
    const int lane = threadIdx.x % 32, split = threadIdx.x / 32, g = lane / 4, t = lane % 4;
    const int row = 16 * blockIdx.x + g, token = 8 * blockIdx.y + g;
    const int row0 = min(row, N - 1), row1 = min(row + 8, N - 1);
    const int blocks = K / 32;
    float acc[4] = {};
    for (int i = split; i < blocks; i += Splits) {
        const int col = i * 32 + t * 8;
        const uint2 a0 = *(const uint2*)(q + (size_t)row0 * K + col);
        const uint2 a1 = *(const uint2*)(q + (size_t)row1 * K + col);
        uint32_t s0 = scales[(size_t)row0 * blocks + i], s1 = scales[(size_t)row1 * blocks + i];
        s0 |= s0 << 16;
        s1 |= s1 << 16;
        const uint4 v = *(const uint4*)(x + (size_t)min(token, T - 1) * K + col);
        uint32_t a[4] = {q8_h2(a0.x, s0), q8_h2(a1.x, s1), q8_h2(a0.y, s0), q8_h2(a1.y, s1)};
        mma16816(acc, a, v.x, v.z);
        a[0] = q8_h2(a0.x >> 16, s0);
        a[1] = q8_h2(a1.x >> 16, s1);
        a[2] = q8_h2(a0.y >> 16, s0);
        a[3] = q8_h2(a1.y >> 16, s1);
        mma16816(acc, a, v.y, v.w);
    }
    __shared__ float4 part[Splits][32];
    part[split][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncthreads();
    if (split) return;
    float4 v = part[0][lane];
#pragma unroll
    for (int i = 1; i < Splits; ++i) {
        const float4 z = part[i][lane];
        v.x += z.x;
        v.y += z.y;
        v.z += z.z;
        v.w += z.w;
    }
    const int token0 = blockIdx.y * 8 + 2 * t;
    if (token0 < T) {
        if (row < N) out[(size_t)token0 * ldy + row] = v.x;
        if (row + 8 < N) out[(size_t)token0 * ldy + row + 8] = v.z;
    }
    if (token0 + 1 < T) {
        if (row < N) out[(size_t)(token0 + 1) * ldy + row] = v.y;
        if (row + 8 < N) out[(size_t)(token0 + 1) * ldy + row + 8] = v.w;
    }
}


// ---- the block path: a few tokens at once (2 .. 8, a speculative step's verify window) on the resident path

// the keys of a window of T tokens at pos0 .. pos0 + T - 1: steps of 16 from the first token's k_lo to the last token
__device__ __forceinline__ int wa_active_block(int pos0, int T, int window, int nw, int& k_lo, int& n_steps) {
    k_lo = window < (1 << 30) ? max(0, pos0 - window + 1) : 0;
    n_steps = (pos0 + T - k_lo + 15) >> 4;
    return min(nw, (n_steps + kWaMin - 1) / kWaMin);
}

// attn_decode_mma_kernel for the T tokens of a window: the B columns are (token, head) pairs of the K / V head -
// column c is token c / R, head g R + c % R - so that the tokens' queries read a key's K and V rows once; NT tiles of
// 8 columns (T R <= 8 NT).  A column's keys: its token's (causal, its own window); the bias by its own distance.
template <class KVT, int NT>
__global__ void __launch_bounds__(kWaNW * 32, NT == 1 ? 4 : 2)
attn_block_mma_kernel(const uint16_t* __restrict__ q16, const KVT* __restrict__ kc, const KVT* __restrict__ vc,
                      int kv_cap, int H, int Hkv, const int* __restrict__ pos_d, int T, float qk_scale,
                      const float* __restrict__ r, int r_ld, const float* __restrict__ proj, int d_rel, bool rel4,
                      int extent, int window, int n_split, float* __restrict__ o_part, float2* __restrict__ ml_part) {
    constexpr bool F8 = sizeof(KVT) == 1;
    const int pos0 = *pos_d;
    const int lane = threadIdx.x & 31, gr = lane >> 2, tq = lane & 3;
    const int g = blockIdx.x, R = H / Hkv, KD = Hkv * kFaD, NC = T * R;
    const int w = blockIdx.y * kWaNW + (threadIdx.x >> 5);
    int k_lo, n_steps;
    const int n_act = wa_active_block(pos0, T, window, n_split * kWaNW, k_lo, n_steps);
    if (w >= n_act) return;
    const int per = (n_steps + n_act - 1) / n_act;
    const int st0 = min(n_steps, w * per), st1 = min(n_steps, st0 + per);
    const int qlast = pos0 + T - 1;
    uint32_t qf[NT][kFaD / 16][2];
    int qpa[NT], qpb[NT];             // the positions of the lane's columns a = 2 tq, b = 2 tq + 1 (-1: none)
    const float* ra[NT];
    const float* rb[NT];
    bool q_ok[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const int cq = j * 8 + gr, ca = j * 8 + 2 * tq, cb = ca + 1;
        q_ok[j] = cq < NC;
        const int tqq = q_ok[j] ? cq / R : 0, hq = q_ok[j] ? cq % R : 0;
        const uint2* qr = (const uint2*) (q16 + ((size_t) tqq * H + g * R + hq) * kFaD);
#pragma unroll
        for (int kk = 0; kk < kFaD / 16; ++kk) {
            const uint2 v = qr[kk * 4 + tq];
            qf[j][kk][0] = q_ok[j] ? v.x : 0u, qf[j][kk][1] = q_ok[j] ? v.y : 0u;
        }
        const bool a_ok = ca < NC, b_ok = cb < NC;
        qpa[j] = a_ok ? pos0 + ca / R : -1;
        qpb[j] = b_ok ? pos0 + cb / R : -1;
        ra[j] = r + (size_t) (a_ok ? ca / R : 0) * r_ld + (size_t) (g * R + (a_ok ? ca % R : 0)) * d_rel;
        rb[j] = r + (size_t) (b_ok ? cb / R : 0) * r_ld + (size_t) (g * R + (b_ok ? cb % R : 0)) * d_rel;
    }
    float o[NT][kFaD / 16][4];
    float ma[NT], mb[NT], la[NT], lb[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        ma[j] = mb[j] = -INFINITY, la[j] = lb[j] = 0.0f;
#pragma unroll
        for (int jj = 0; jj < kFaD / 16; ++jj) o[j][jj][0] = o[j][jj][1] = o[j][jj][2] = o[j][jj][3] = 0.0f;
    }
    const float sc = qk_scale * kLog2e;
    const KVT* kg = kc + (size_t) g * kFaD + tq * 4;
    const KVT* vg = vc + (size_t) g * kFaD + gr * 16;
    const int src = tq * 8 + (gr >> 1);
    const uint32_t psel = (gr & 1) ? 0x7632u : 0x5410u;
    const bool windowed = window < (1 << 30);

    for (int st = st0; st < st1; ++st) {
        const int kt = k_lo + st * 16, kmax = qlast - kt;
        const int row0 = kv_cap > 0 ? kt % kv_cap : kt;
        auto row = [&](int key) {
            int rw = row0 + min(key, kmax);
            if (kv_cap > 0 && rw >= kv_cap) rw -= kv_cap;
            return (size_t) rw * KD;
        };
        uint32_t ka[kFaD / 16][4];
        {
            const KVT* p0 = kg + row(gr);
            const KVT* p1 = kg + row(gr + 8);
            if constexpr (F8) {
                uint32_t w0[kFaD / 16], w1[kFaD / 16];
#pragma unroll
                for (int kk = 0; kk < kFaD / 16; ++kk) {
                    w0[kk] = __ldg((const uint32_t*) (p0 + kk * 16));
                    w1[kk] = __ldg((const uint32_t*) (p1 + kk * 16));
                }
#pragma unroll
                for (int kk = 0; kk < kFaD / 16; ++kk) {
                    e4m3x4_h4(w0[kk], ka[kk][0], ka[kk][2]);
                    e4m3x4_h4(w1[kk], ka[kk][1], ka[kk][3]);
                }
            } else {
#pragma unroll
                for (int kk = 0; kk < kFaD / 16; ++kk) {
                    const uint2 v0 = __ldg((const uint2*) (p0 + kk * 16)), v1 = __ldg((const uint2*) (p1 + kk * 16));
                    ka[kk][0] = v0.x, ka[kk][2] = v0.y, ka[kk][1] = v1.x, ka[kk][3] = v1.y;
                }
            }
        }
        const int k0 = kt + gr, k1 = k0 + 8;
        const bool near = qlast - (kt + 15) < extent;
        uint32_t pb0[NT], pb1[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            float sa[4] = {0.0f, 0.0f, 0.0f, 0.0f}, sb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int kk = 0; kk < kFaD / 16; ++kk) mma16816((kk & 1) ? sb : sa, ka[kk], qf[j][kk][0], qf[j][kk][1]);
            float c0 = (sa[0] + sb[0]) * sc, c1 = (sa[1] + sb[1]) * sc, c2 = (sa[2] + sb[2]) * sc,
                  c3 = (sa[3] + sb[3]) * sc;
            const int pa = qpa[j], pb = qpb[j];
            if (near) {
                const int da0 = pa - k0, da1 = pa - k1, db0 = pb - k0, db1 = pb - k1;
                const bool ea0 = pa >= 0 && da0 >= 0 && da0 < extent, ea1 = pa >= 0 && da1 >= 0 && da1 < extent;
                const bool eb0 = pb >= 0 && db0 >= 0 && db0 < extent, eb1 = pb >= 0 && db1 >= 0 && db1 < extent;
                const float* pa0 = proj + (size_t) (ea0 ? da0 : 0) * d_rel;
                const float* pa1 = proj + (size_t) (ea1 ? da1 : 0) * d_rel;
                const float* pb0p = proj + (size_t) (eb0 ? db0 : 0) * d_rel;
                const float* pb1p = proj + (size_t) (eb1 ? db1 : 0) * d_rel;
                float b0a = 0.0f, b1a = 0.0f, b0b = 0.0f, b1b = 0.0f;
                if (rel4) {
                    for (int e = 0; e < d_rel; e += 4) {
                        const float4 ya = __ldg((const float4*) (ra[j] + e)), yb = __ldg((const float4*) (rb[j] + e));
                        const float4 x0 = __ldg((const float4*) (pa0 + e)), x1 = __ldg((const float4*) (pa1 + e));
                        const float4 z0 = __ldg((const float4*) (pb0p + e)), z1 = __ldg((const float4*) (pb1p + e));
                        b0a += x0.x * ya.x + x0.y * ya.y + x0.z * ya.z + x0.w * ya.w;
                        b1a += x1.x * ya.x + x1.y * ya.y + x1.z * ya.z + x1.w * ya.w;
                        b0b += z0.x * yb.x + z0.y * yb.y + z0.z * yb.z + z0.w * yb.w;
                        b1b += z1.x * yb.x + z1.y * yb.y + z1.z * yb.z + z1.w * yb.w;
                    }
                } else {
                    for (int e = 0; e < d_rel; ++e) {
                        b0a += pa0[e] * ra[j][e], b1a += pa1[e] * ra[j][e];
                        b0b += pb0p[e] * rb[j][e], b1b += pb1p[e] * rb[j][e];
                    }
                }
                if (ea0) c0 += b0a * kLog2e;
                if (eb0) c1 += b0b * kLog2e;
                if (ea1) c2 += b1a * kLog2e;
                if (eb1) c3 += b1b * kLog2e;
            }
            // (causal and windowed by the column's own token)
            const bool va0 = pa >= 0 && k0 <= pa && (!windowed || k0 > pa - window);
            const bool vb0 = pb >= 0 && k0 <= pb && (!windowed || k0 > pb - window);
            const bool va1 = pa >= 0 && k1 <= pa && (!windowed || k1 > pa - window);
            const bool vb1 = pb >= 0 && k1 <= pb && (!windowed || k1 > pb - window);
            c0 = va0 ? c0 : -INFINITY, c1 = vb0 ? c1 : -INFINITY, c2 = va1 ? c2 : -INFINITY, c3 = vb1 ? c3 : -INFINITY;
            float mxa = fmaxf(c0, c2), mxb = fmaxf(c1, c3);
#pragma unroll
            for (int sh = 4; sh < 32; sh <<= 1) {
                mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, sh));
                mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, sh));
            }
            if (__ballot_sync(0xffffffffu, mxa > ma[j] || mxb > mb[j])) {
                const float mna = fmaxf(ma[j], mxa), mnb = fmaxf(mb[j], mxb);
                const float ca = mna == -INFINITY ? 1.0f : exp2f(ma[j] - mna);
                const float cb = mnb == -INFINITY ? 1.0f : exp2f(mb[j] - mnb);
                ma[j] = mna, mb[j] = mnb;
                la[j] *= ca, lb[j] *= cb;
#pragma unroll
                for (int jj = 0; jj < kFaD / 16; ++jj) o[j][jj][0] *= ca, o[j][jj][1] *= cb, o[j][jj][2] *= ca, o[j][jj][3] *= cb;
            }
            const float ua = ma[j] == -INFINITY ? 0.0f : ma[j], ub = mb[j] == -INFINITY ? 0.0f : mb[j];
            const float p0 = exp2f(c0 - ua), p1 = exp2f(c1 - ub), p2 = exp2f(c2 - ua), p3 = exp2f(c3 - ub);
            la[j] += p0 + p2, lb[j] += p1 + p3;
            const uint32_t plo = f2_to_u32(p0, p1), phi = f2_to_u32(p2, p3);
            const uint32_t alo = __shfl_sync(0xffffffffu, plo, src), blo = __shfl_sync(0xffffffffu, plo, src + 4);
            const uint32_t ahi = __shfl_sync(0xffffffffu, phi, src), bhi = __shfl_sync(0xffffffffu, phi, src + 4);
            pb0[j] = q_ok[j] ? __byte_perm(alo, blo, psel) : 0u, pb1[j] = q_ok[j] ? __byte_perm(ahi, bhi, psel) : 0u;
        }
        {
            const KVT* v0 = vg + row(2 * tq);
            const KVT* v1 = vg + row(2 * tq + 1);
            const KVT* v8 = vg + row(2 * tq + 8);
            const KVT* v9 = vg + row(2 * tq + 9);
            if constexpr (F8) {
                const uint4 r0 = __ldg((const uint4*) v0), r1 = __ldg((const uint4*) v1);
                const uint4 r8 = __ldg((const uint4*) v8), r9 = __ldg((const uint4*) v9);
                const uint32_t x0[4] = {r0.x, r0.y, r0.z, r0.w}, x1[4] = {r1.x, r1.y, r1.z, r1.w};
                const uint32_t x8[4] = {r8.x, r8.y, r8.z, r8.w}, x9[4] = {r9.x, r9.y, r9.z, r9.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t a[4];
                    e4m3x4_h4(__byte_perm(x0[i], x1[i], 0x5140u), a[0], a[1]);
                    e4m3x4_h4(__byte_perm(x8[i], x9[i], 0x5140u), a[2], a[3]);
#pragma unroll
                    for (int j = 0; j < NT; ++j) mma16816(o[j][2 * i], a, pb0[j], pb1[j]);
                    e4m3x4_h4(__byte_perm(x0[i], x1[i], 0x7362u), a[0], a[1]);
                    e4m3x4_h4(__byte_perm(x8[i], x9[i], 0x7362u), a[2], a[3]);
#pragma unroll
                    for (int j = 0; j < NT; ++j) mma16816(o[j][2 * i + 1], a, pb0[j], pb1[j]);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint4 r0 = __ldg((const uint4*) v0 + i), r1 = __ldg((const uint4*) v1 + i);
                    const uint4 r8 = __ldg((const uint4*) v8 + i), r9 = __ldg((const uint4*) v9 + i);
                    const uint32_t x0[4] = {r0.x, r0.y, r0.z, r0.w}, x1[4] = {r1.x, r1.y, r1.z, r1.w};
                    const uint32_t x8[4] = {r8.x, r8.y, r8.z, r8.w}, x9[4] = {r9.x, r9.y, r9.z, r9.w};
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        const uint32_t a[4] = {__byte_perm(x0[jj], x1[jj], 0x5410u), __byte_perm(x0[jj], x1[jj], 0x7632u),
                                               __byte_perm(x8[jj], x9[jj], 0x5410u), __byte_perm(x8[jj], x9[jj], 0x7632u)};
#pragma unroll
                        for (int j = 0; j < NT; ++j) mma16816(o[j][4 * i + jj], a, pb0[j], pb1[j]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int sh = 4; sh < 32; sh <<= 1) {
            la[j] += __shfl_xor_sync(0xffffffffu, la[j], sh);
            lb[j] += __shfl_xor_sync(0xffffffffu, lb[j], sh);
        }
        const int ca = j * 8 + 2 * tq, cb = ca + 1;
        // the warp's partials: o_part [warp][T][H][D], ml_part [warp][T][H]
        if (ca < NC) {
            const size_t ix = (size_t) w * T * H + (size_t) (ca / R) * H + g * R + ca % R;
            float* op = o_part + ix * kFaD + gr * 16;
#pragma unroll
            for (int jj = 0; jj < kFaD / 16; ++jj) *(float2*) (op + 2 * jj) = make_float2(o[j][jj][0], o[j][jj][2]);
            if (gr == 0) ml_part[ix] = make_float2(ma[j], la[j]);
        }
        if (cb < NC) {
            const size_t ix = (size_t) w * T * H + (size_t) (cb / R) * H + g * R + cb % R;
            float* op = o_part + ix * kFaD + gr * 16;
#pragma unroll
            for (int jj = 0; jj < kFaD / 16; ++jj) *(float2*) (op + 2 * jj) = make_float2(o[j][jj][1], o[j][jj][3]);
            if (gr == 0) ml_part[ix] = make_float2(mb[j], lb[j]);
        }
    }
}
// attn_decode_mma_combine_kernel for a window: a block a (head, token); sink [T][H]; gate rows gate_ld apart;
// out, out16 [T][H][D]
__global__ void attn_block_combine_kernel(const float* __restrict__ o_part, const float2* __restrict__ ml_part,
                                          int n_split, int H, int T, const float* __restrict__ sink, float v_inv,
                                          const int* pos_d, int window, const float* __restrict__ gate, int gate_ld,
                                          float* out, uint16_t* out16) {
    extern __shared__ float cm_sm[];
    float* red = cm_sm;
    float* cw = cm_sm + kFaD;
    int k_lo, n_steps;
    const int n_act = wa_active_block(*pos_d, T, window, n_split * kWaNW, k_lo, n_steps);
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, TH = T * H, ix = t * H + h;
    const float sk = sink[ix] * kLog2e;
    float m = d == 0 ? sk : -INFINITY;
    for (int s = d; s < n_act; s += kFaD) m = fmaxf(m, ml_part[(size_t) s * TH + ix].x);
    m = bmax(m, red);
    float den = d == 0 ? exp2f(sk - m) : 0.0f;
    for (int s = d; s < n_act; s += kFaD) {
        const float2 ml = ml_part[(size_t) s * TH + ix];
        const float c = ml.x == -INFINITY ? 0.0f : exp2f(ml.x - m);
        cw[s] = c;
        den += ml.y * c;
    }
    den = bsum(den, red);
    float acc = 0.0f;
    for (int s = 0; s < n_act; ++s) acc += o_part[((size_t) s * TH + ix) * kFaD + d] * cw[s];
    float res = acc / den * v_inv;
    if (gate) res = res * (1.0f / (1.0f + expf(-gate[(size_t) t * gate_ld + (size_t) h * kFaD + d])));
    out[(size_t) ix * kFaD + d] = res;
    if (out16) out16[(size_t) ix * kFaD + d] = f2h(res);
}

// a few tokens' short conv (conv4_fused_kernel's arithmetic) with row strides; the history before and the inputs
// kept for a rollback (rec_old [3][C], rec_x [T][C]: conv_hist_after's) when given
__global__ void conv_block_kernel(const float* __restrict__ x, int x_ld, float* hist, const float* __restrict__ w,
                                  const float* __restrict__ dyn, int d_ld, int heads, int T, int C,
                                  const float* __restrict__ res, int res_ld, float* y, int y_ld, float* rec_old,
                                  float* rec_x) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float h0 = hist[c], h1 = hist[(size_t) C + c], h2 = hist[(size_t) 2 * C + c];
    if (rec_old) rec_old[c] = h0, rec_old[(size_t) C + c] = h1, rec_old[(size_t) 2 * C + c] = h2;
    const float* wc = w + (size_t) c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    const float* dc_base = dyn ? dyn + (size_t) (c / (C / heads)) * 4 : nullptr;
    for (int t = 0; t < T; ++t) {
        const float xn = x[(size_t) t * x_ld + c];
        if (rec_x) rec_x[(size_t) t * C + c] = xn;
        float a = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xn;
        if (dc_base) {
            const float* dc = dc_base + (size_t) t * d_ld;
            a += dc[0] * xn + dc[1] * h2 + dc[2] * h1 + dc[3] * h0;
        }
        if (res) a += res[(size_t) t * res_ld + c];
        y[(size_t) t * y_ld + c] = a;
        h0 = h1, h1 = h2, h2 = xn;
    }
    hist[c] = h0, hist[(size_t) C + c] = h1, hist[(size_t) 2 * C + c] = h2;
}

// every short conv's history as after the first n of a window's tokens, all the layers' convs in one launch
__global__ void rollback_block_kernel(const ConvRec* __restrict__ recs, int n) {
    const ConvRec rc = recs[blockIdx.y];
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < rc.C; c += gridDim.x * blockDim.x) {
        float v[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int r = n + j;
            v[j] = r < 3 ? rc.old[(size_t) r * rc.C + c] : rc.x[(size_t) (r - 3) * rc.C + c];
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) rc.hist[(size_t) j * rc.C + c] = v[j];
    }
}

// y [T][N] = W [N][K] (FP16) . x [T][K]: mv_f16_kernel a token a grid row
template <int WARPS>
__global__ void mv_f16_rows_kernel(const uint16_t* __restrict__ W, int N, int K, const float* __restrict__ x, int x_ld,
                                   float* __restrict__ y, int y_ld) {
    const int row = blockIdx.x * WARPS + (threadIdx.x >> 5), lane = threadIdx.x & 31, t = blockIdx.y;
    if (row >= N) return;
    const uint16_t* w = W + (size_t) row * K;
    const float* xt = x + (size_t) t * x_ld;
    float a = 0.0f;
    for (int i = lane; i < K; i += 32) a += h2f(w[i]) * xt[i];
    a = wsum(a);
    if (lane == 0) y[(size_t) t * y_ld + row] = a;
}

// x [T][C] as two FP16 limbs a token, out [T][2][C] (hi, lo; x = hi + lo)
__global__ void f16_limbs_rows_kernel(const float* __restrict__ x, int T, int C, uint16_t* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * C) return;
    const int t = i / C, c = i % C;
    const uint16_t hi = f2h(x[i]);
    out[(size_t) t * 2 * C + c] = hi, out[(size_t) t * 2 * C + C + c] = f2h(x[i] - h2f(hi));
}

// a window's picks grouped by expert on the device (one block of S = T K <= 64 threads): top / w [S] (route()'s)
// -> for each expert picked, group g (in the order of its first pick): blob[g] = tab[e], n[g] its tokens (<= T),
// tok / row [g][kGroupMax] (the token, and the slot t K + k: the row of h16 / y32); for each slot sg, su, wt (w with
// down's scale) and inv (the slot itself) - the arrays experts_*_g, experts_block_* and moe_combine_f32 take.
// Groups past the last have n = 0.
__global__ void group_route_kernel(const int* __restrict__ top, const float* __restrict__ w, int S, int K,
                                   const uint8_t* const* __restrict__ tab, const float* sg_t, const float* su_t,
                                   const float* sd_t, const uint8_t** blob, int* n, int* tok, int* row, float* sg,
                                   float* su, float* wt, int* inv) {
    __shared__ int ex[64], lead[64], gid[64];
    const int i = threadIdx.x;
    const int e = i < S ? top[i] : -1;
    ex[i] = e;
    if (i < S) n[i] = 0;
    __syncthreads();
    int first = i, m = 0, cnt = 0;
    if (i < S) {
        for (int j = 0; j < S; ++j)
            if (ex[j] == e) {
                if (j < first) first = j;
                if (j < i) ++m;
                ++cnt;
            }
    }
    lead[i] = i < S && first == i;
    __syncthreads();
    if (lead[i]) {
        int gx = 0;
        for (int j = 0; j < i; ++j) gx += lead[j];
        gid[i] = gx;
    }
    __syncthreads();
    if (i >= S) return;
    const int g = gid[first];
    tok[g * kGroupMax + m] = i / K, row[g * kGroupMax + m] = i;
    if (first == i) blob[g] = tab[e], n[g] = cnt;
    sg[i] = sg_t ? sg_t[e] : 1.0f, su[i] = su_t ? su_t[e] : 1.0f;
    wt[i] = w[i] * (sd_t ? sd_t[e] : 1.0f);
    inv[i] = i;
}

// A group's NVFP4 experts on the tensor cores (experts_mma_kernel for the tokens of a group): gate | up, a block 8
// gate rows and the same 8 of up, SPLIT warps each a stride of the 64-value blocks; the B columns are (member,
// limb) pairs - column c the member c / 2's limb c % 2 of its input (limbs [T][2][C]) - NT tiles of 8 (members <=
// 4 NT), so that the members' products read the expert's rows once.  h [slot][F] = SwiGLU of the member's rows.
template <int SPLIT, int NT>
__global__ void __launch_bounds__(SPLIT * 32)
experts_block_gu_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g, const int* __restrict__ tok_g,
                        const int* __restrict__ row_g, size_t off_up, int C, int F, const uint16_t* __restrict__ limbs,
                        const float* __restrict__ sg, const float* __restrict__ su, float gcap, float ucap, uint16_t* h) {
    // (a warp's sums as experts_mma_kernel's: hi + lo of the gate and of the up row first, then the warps' sums in
    //  order - so that a member's h is the one-token kernel's to the bit with the same SPLIT)
    __shared__ float2 part[SPLIT][NT][32];
    const int grp = blockIdx.y, n = n_g[grp];
    if (n <= 0) return;
    const int lane = threadIdx.x & 31, split = threadIdx.x >> 5, gr = lane >> 2, t = lane & 3;
    const int r = blockIdx.x * 8 + gr;
    const size_t rb = (size_t) (C / 64) * 36;
    const uint8_t* a = blob[grp] + (size_t) r * rb;
    const uint8_t* b = a + off_up;
    const uint4* xp[NT];
    bool x_ok[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const int mem = (j * 8 + gr) >> 1, limb = gr & 1;
        x_ok[j] = mem < n;
        const int tk = x_ok[j] ? tok_g[grp * kGroupMax + mem] : 0;
        xp[j] = (const uint4*) (limbs + ((size_t) tk * 2 + limb) * C) + 2 * t;
    }
    float v[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) v[j][0] = v[j][1] = v[j][2] = v[j][3] = 0.0f;
    const int nk = C / 64;
    NvStep cur = nv_step_load(a, b, split, t);
    for (int k = split; k < nk; k += SPLIT) {
        NvStep nxt = cur;
        if (k + SPLIT < nk) nxt = nv_step_load(a, b, k + SPLIT, t);
        const uint32_t sa = ue4m3_h2((cur.sa >> (8 * t)) & 0xFFu), sb = ue4m3_h2((cur.sb >> (8 * t)) & 0xFFu);
        const uint32_t wa[2] = {cur.wa0, cur.wa1}, wb[2] = {cur.wb0, cur.wb1};
        uint32_t af[4][4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const uint32_t qa = wa[m >> 1] >> (16 * (m & 1)), qb = wb[m >> 1] >> (16 * (m & 1));
            af[m][0] = nv_pair_h2(qa, sa), af[m][1] = nv_pair_h2(qb, sb);
            af[m][2] = nv_pair_h2(qa >> 4, sa), af[m][3] = nv_pair_h2(qb >> 4, sb);
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            uint4 x0 = make_uint4(0, 0, 0, 0), x1 = x0;
            if (x_ok[j]) x0 = __ldg(xp[j] + k * 8), x1 = __ldg(xp[j] + k * 8 + 1);
            const uint32_t xx[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int m = 0; m < 4; ++m) mma16816(v[j], af[m], xx[m], xx[4 + m]);
        }
        cur = nxt;
    }
#pragma unroll
    for (int j = 0; j < NT; ++j) part[split][j][lane] = make_float2(v[j][0] + v[j][1], v[j][2] + v[j][3]);
    __syncthreads();
    if (split) return;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        float2 tot = part[0][j][lane];
#pragma unroll
        for (int s = 1; s < SPLIT; ++s) tot.x += part[s][j][lane].x, tot.y += part[s][j][lane].y;
        const int mem = j * 4 + t;   // (the lane's columns 2 t, 2 t + 1 of tile j: member 4 j + t's two limbs)
        if (mem < n) {
            const int slot = row_g[grp * kGroupMax + mem];
            const float gg = tot.x * (sg ? sg[slot] : 1.0f), u = tot.y * (su ? su[slot] : 1.0f);
            h[(size_t) slot * F + r] = f2h(gcap * tanhf(gg / gcap) * (1.0f / (1.0f + expf(-gg))) * ucap * tanhf(u / ucap));
        }
    }
}
// ... down: a block 16 rows, the B columns a group's members (<= 8, their FP16 h rows); y [slot][C]
template <int SPLIT>
__global__ void __launch_bounds__(SPLIT * 32)
experts_block_down_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g,
                          const int* __restrict__ row_g, size_t off_down, int C, int F, const uint16_t* __restrict__ h,
                          float* y) {
    __shared__ float4 part[SPLIT][32];
    const int grp = blockIdx.y, n = n_g[grp];
    if (n <= 0) return;
    const int lane = threadIdx.x & 31, split = threadIdx.x >> 5, gr = lane >> 2, t = lane & 3;
    const int r = blockIdx.x * 16 + gr;
    const size_t rb = (size_t) (F / 64) * 36;
    const uint8_t* a = blob[grp] + off_down + (size_t) r * rb;
    const uint8_t* b = a + 8 * rb;
    const bool x_ok = gr < n;
    const uint4* xp = (const uint4*) (h + (size_t) (x_ok ? row_g[grp * kGroupMax + gr] : 0) * F) + 2 * t;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int nk = F / 64;
    NvStep cur = nv_step_load(a, b, split, t);
    for (int k = split; k < nk; k += SPLIT) {
        NvStep nxt = cur;
        if (k + SPLIT < nk) nxt = nv_step_load(a, b, k + SPLIT, t);
        const uint32_t sa = ue4m3_h2((cur.sa >> (8 * t)) & 0xFFu), sb = ue4m3_h2((cur.sb >> (8 * t)) & 0xFFu);
        const uint32_t wa[2] = {cur.wa0, cur.wa1}, wb[2] = {cur.wb0, cur.wb1};
        uint4 x0 = make_uint4(0, 0, 0, 0), x1 = x0;
        if (x_ok) x0 = __ldg(xp + k * 8), x1 = __ldg(xp + k * 8 + 1);
        const uint32_t xx[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const uint32_t qa = wa[m >> 1] >> (16 * (m & 1)), qb = wb[m >> 1] >> (16 * (m & 1));
            const uint32_t af[4] = {nv_pair_h2(qa, sa), nv_pair_h2(qb, sb), nv_pair_h2(qa >> 4, sa),
                                    nv_pair_h2(qb >> 4, sb)};
            mma16816(v, af, xx[m], xx[4 + m]);
        }
        cur = nxt;
    }
    part[split][lane] = make_float4(v[0], v[1], v[2], v[3]);
    __syncthreads();
    if (split) return;
    float4 tot = part[0][lane];
#pragma unroll
    for (int s = 1; s < SPLIT; ++s) {
        const float4 z = part[s][lane];
        tot.x += z.x, tot.y += z.y, tot.z += z.z, tot.w += z.w;
    }
    // the lane's columns 2 t, 2 t + 1: members 2 t, 2 t + 1; rows r and r + 8
    if (2 * t < n) {
        const int slot = row_g[grp * kGroupMax + 2 * t];
        y[(size_t) slot * C + r] = tot.x, y[(size_t) slot * C + r + 8] = tot.z;
    }
    if (2 * t + 1 < n) {
        const int slot = row_g[grp * kGroupMax + 2 * t + 1];
        y[(size_t) slot * C + r] = tot.y, y[(size_t) slot * C + r + 8] = tot.w;
    }
}


// ---- the exact window: a verify window's products with the one-token path's arithmetic for every token (drafting
// on = drafting off, to the bit), the weights read once for the window

// y [T][N] = W . x [T][K] for a planar Q8_0 matrix: mv_q8p_kernel's sums for each token - a lane the same 4 values of
// each 128 (the same FMA order), the same warp sum - its R rows a warp sharing each x load, every token's sum in its
// own register.  TT: the most tokens (T <= TT).
template <int WARPS, int R, int TT>
__global__ void __launch_bounds__(WARPS * 32)
mv_q8p_cols_kernel(const int8_t* __restrict__ q, const uint16_t* __restrict__ d, int N, int K,
                   const float* __restrict__ x, int x_ld, int T, float* __restrict__ y, int y_ld) {
    const int row0 = (blockIdx.x * WARPS + (threadIdx.x >> 5)) * R, lane = threadIdx.x & 31;
    if (row0 >= N) return;
    const uint32_t* qr[R];
    const uint16_t* dr[R];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        const int row = min(row0 + i, N - 1);   // (past the last row: the last again, not written)
        qr[i] = (const uint32_t*) (q + (size_t) row * K), dr[i] = d + (size_t) row * (K >> 5);
    }
    float acc[R][TT];
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[i][t] = 0.0f;
#ifdef STRATA_USE_HIP
    if ((K & 255) == 0) {   // (AMD: mv_q8p_kernel's 8 values a lane a step, the same expression a token)
        for (int it = 0, n_it = K >> 8; it < n_it; ++it) {
            uint2 w[R];
            float dv[R];
#pragma unroll
            for (int i = 0; i < R; ++i)
                w[i] = __ldg((const uint2*) qr[i] + it * 32 + lane), dv[i] = h2f(__ldg(dr[i] + it * 8 + (lane >> 2)));
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                if (t >= T) break;
                const float4* x4 = (const float4*) (x + (size_t) t * x_ld);
                const float4 xa = __ldg(x4 + (it * 32 + lane) * 2), xb = __ldg(x4 + (it * 32 + lane) * 2 + 1);
#pragma unroll
                for (int i = 0; i < R; ++i)
                    acc[i][t] += dv[i] * ((float) (int8_t) (w[i].x & 0xFFu) * xa.x +
                                          (float) (int8_t) ((w[i].x >> 8) & 0xFFu) * xa.y +
                                          (float) (int8_t) ((w[i].x >> 16) & 0xFFu) * xa.z +
                                          (float) (int8_t) (w[i].x >> 24) * xa.w +
                                          (float) (int8_t) (w[i].y & 0xFFu) * xb.x +
                                          (float) (int8_t) ((w[i].y >> 8) & 0xFFu) * xb.y +
                                          (float) (int8_t) ((w[i].y >> 16) & 0xFFu) * xb.z +
                                          (float) (int8_t) (w[i].y >> 24) * xb.w);
            }
        }
    } else
#endif
    for (int it = 0, n_it = K >> 7; it < n_it; ++it) {
        uint32_t w[R];
        float dv[R];
#pragma unroll
        for (int i = 0; i < R; ++i)
            w[i] = __ldg(qr[i] + it * 32 + lane), dv[i] = h2f(__ldg(dr[i] + it * 4 + (lane >> 3)));
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= T) break;
            const float4 xv = __ldg((const float4*) (x + (size_t) t * x_ld) + it * 32 + lane);
#pragma unroll
            for (int i = 0; i < R; ++i)
                acc[i][t] += dv[i] * ((float) (int8_t) (w[i] & 0xFFu) * xv.x + (float) (int8_t) ((w[i] >> 8) & 0xFFu) * xv.y +
                                      (float) (int8_t) ((w[i] >> 16) & 0xFFu) * xv.z + (float) (int8_t) (w[i] >> 24) * xv.w);
        }
    }
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= T) break;
            const float a = wsum(acc[i][t]);
            if (lane == 0 && row0 + i < N) y[(size_t) t * y_ld + row0 + i] = a;
        }
}

// experts_gate_up_swiglu_kernel for group_route's groups: a block's rows for each member in turn (its x in shared
// memory, the rows' weights read again from the cache), with the one-token kernel's row dots - the same h to the bit
template <int WARPS, int ROWS>
__global__ void experts_gate_up_swiglu_mem_kernel(const uint8_t* const* blob, const int* n_g, const int* tok_g,
                                                  const int* row_g, int ty_gate, int ty_up, size_t eb0, const float* x,
                                                  int C, int F, size_t rb_gate, size_t rb_up, const float* sg,
                                                  const float* su, float gcap, float ucap, uint16_t* h) {
    extern __shared__ float xs[];
    const int grp = blockIdx.y, n = n_g[grp];
    if (n <= 0) return;
    const int warp = threadIdx.x >> 5;
    const uint8_t* bl = blob[grp];
    for (int m = 0; m < n; ++m) {
        const int slot = row_g[grp * kGroupMax + m];
        if (m) __syncthreads();
        load_xs_f32(x + (size_t) tok_g[grp * kGroupMax + m] * C, C, xs);
        __syncthreads();
        const float sgs = sg ? sg[slot] : 1.0f;
        const float sus = su ? su[slot] : 1.0f;
        for (int j = 0; j < ROWS; ++j) {
            const int r = (blockIdx.x * WARPS + warp) * ROWS + j;
            if (r >= F) break;
            float vg, vu;
            if (ty_gate == ty_up) {
                row_dot_pair(ty_gate, bl + (size_t) r * rb_gate, bl + eb0 + (size_t) r * rb_up, xs, C, vg, vu);
            } else {
                vg = row_dot(ty_gate, bl + (size_t) r * rb_gate, xs, C);
                vu = row_dot(ty_up, bl + eb0 + (size_t) r * rb_up, xs, C);
            }
            if ((threadIdx.x & 31) == 0) {
                const float g = vg * sgs, u = vu * sus;
                h[(size_t) slot * F + r] = f2h(gcap * tanhf(g / gcap) * (1.0f / (1.0f + expf(-g))) * ucap * tanhf(u / ucap));
            }
        }
    }
}
// ... experts_down_kernel's (its rows in pairs through row_dot_2: ROWS even)
template <int WARPS, int ROWS>
__global__ void experts_down_mem_kernel(const uint8_t* const* blob, const int* n_g, const int* row_g, int ty_down,
                                        size_t off_down, const uint16_t* h, int C, int F, size_t rb_down, float* y) {
    extern __shared__ float xs[];
    const int grp = blockIdx.y, n = n_g[grp];
    if (n <= 0) return;
    const int warp = threadIdx.x >> 5;
    const uint8_t* w = blob[grp] + off_down;
    for (int m = 0; m < n; ++m) {
        const int slot = row_g[grp * kGroupMax + m];
        if (m) __syncthreads();
        load_xs_f16(h + (size_t) slot * F, F, xs);
        __syncthreads();
        for (int j = 0; j < ROWS;) {
            const int row = (blockIdx.x * WARPS + warp) * ROWS + j;
            if (row >= C) break;
            if (j + 1 < ROWS && row + 1 < C) {
                float v0, v1;
                row_dot_2(ty_down, w + (size_t) row * rb_down, w + (size_t) (row + 1) * rb_down, xs, F, v0, v1);
                if ((threadIdx.x & 31) == 0) {
                    y[(size_t) slot * C + row] = v0;
                    y[(size_t) slot * C + row + 1] = v1;
                }
                j += 2;
            } else {
                const float v = row_dot(ty_down, w + (size_t) row * rb_down, xs, F);
                if ((threadIdx.x & 31) == 0) y[(size_t) slot * C + row] = v;
                j += 1;
            }
        }
    }
}

// route() for a window, a block of E threads a token (route_token_kernel's picks: the same weights to the bit)
__global__ void route_rows_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int E, int K,
                                  float scale, int* top, float* w, uint8_t* rank_out) {
    extern __shared__ float rr_sm[];
    float* val = rr_sm;
    uint32_t* picked = (uint32_t*) (rr_sm + E);
    float* sig = (float*) (picked + (blockDim.x >> 5));
    int* rks = (int*) (sig + K + 1);   // [K] the picks' ranks (IK2_TAIL_SKIP)
    const int t = blockIdx.x, e = threadIdx.x, lane = e & 31, warp = e >> 5;
    const float* lg = logits + (size_t) t * E;
    const float sl = e < E ? 1.0f / (1.0f + expf(-__ldg(lg + e))) : 0.0f;
    const float v = e < E ? sl + __ldg(bias + e) : -INFINITY;
    if (e < E) val[e] = v;
    __syncthreads();
    int rank = 0;
    for (int j = 0; j < E; ++j) {
        const float o = val[j];
        rank += (o > v || (o == v && j < e)) ? 1 : 0;
    }
    const bool pick = e < E && rank < K;
    const uint32_t mine = __ballot_sync(0xffffffffu, pick);
    if (lane == 0) picked[warp] = mine;
    __syncthreads();
    int pos = __popc(mine & ((1u << lane) - 1u));
    for (int ww = 0; ww < warp; ++ww) pos += __popc(picked[ww]);
    if (pick) sig[pos] = sl, rks[pos] = rank;
    __syncthreads();
    if (e == 0) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) sum += sig[k];
        sig[K] = sum;
    }
    __syncthreads();
    if (pick) top[(size_t) t * K + pos] = e, w[(size_t) t * K + pos] = sl / (sig[K] + 1e-20f) * scale;
    if (pick && rank_out) rank_out[(size_t) t * K + pos] = (uint8_t) rank;
}

// a lane's part of a Q8_0 block of its two rows (34 bytes: the FP16 scale, 32 int8): the scales, and the values
// 8 t .. 8 t + 7 as four pairs (2-byte loads: a block is 2-byte aligned)
struct Q8Step {
    uint32_t sa, sb;
    uint32_t a[4], b[4];
};
__device__ __forceinline__ Q8Step q8_step_load(const uint8_t* a, const uint8_t* b, int k, int t) {
    const uint16_t* ap = (const uint16_t*) (a + (size_t) k * 34);
    const uint16_t* bp = (const uint16_t*) (b + (size_t) k * 34);
    Q8Step r;
    r.sa = __ldg(ap), r.sb = __ldg(bp);
#pragma unroll
    for (int i = 0; i < 4; ++i) r.a[i] = __ldg(ap + 1 + 4 * t + i), r.b[i] = __ldg(bp + 1 + 4 * t + i);
    return r;
}
// experts_block_gu_kernel over Q8_0 blocks: a block's two MMA (values 8 t .. + 3, 8 t + 4 .. + 7 of the lane, B
// taken in the same order) into a sum of its own, scaled by the row's block scale in FP32 - the int8 values exact
// in FP16, nothing rounded but the input's limbs
template <int SPLIT, int NT>
__global__ void __launch_bounds__(SPLIT * 32)
experts_block_gu_q8_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g, const int* __restrict__ tok_g,
                           const int* __restrict__ row_g, size_t off_up, int C, int F, const uint16_t* __restrict__ limbs,
                           const float* __restrict__ sg, const float* __restrict__ su, float gcap, float ucap,
                           uint16_t* h) {
    __shared__ float4 part[SPLIT][NT][32];
    const int grp = blockIdx.y, n = n_g[grp];
    if (n <= 0) return;
    const int lane = threadIdx.x & 31, split = threadIdx.x >> 5, gr = lane >> 2, t = lane & 3;
    const int r = blockIdx.x * 8 + gr;
    const size_t rb = (size_t) (C / 32) * 34;
    const uint8_t* a = blob[grp] + (size_t) r * rb;
    const uint8_t* b = a + off_up;
    const uint4* xp[NT];
    bool x_ok[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const int mem = (j * 8 + gr) >> 1, limb = gr & 1;
        x_ok[j] = mem < n;
        const int tk = x_ok[j] ? tok_g[grp * kGroupMax + mem] : 0;
        xp[j] = (const uint4*) (limbs + ((size_t) tk * 2 + limb) * C) + t;
    }
    float v[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) v[j][0] = v[j][1] = v[j][2] = v[j][3] = 0.0f;
    const int nk = C / 32;
    Q8Step cur = q8_step_load(a, b, split, t);
    for (int k = split; k < nk; k += SPLIT) {
        Q8Step nxt = cur;
        if (k + SPLIT < nk) nxt = q8_step_load(a, b, k + SPLIT, t);
        const float sa = h2f((uint16_t) cur.sa), sb = h2f((uint16_t) cur.sb);
        const uint32_t af0[4] = {q8_pair(cur.a[0]), q8_pair(cur.b[0]), q8_pair(cur.a[1]), q8_pair(cur.b[1])};
        const uint32_t af1[4] = {q8_pair(cur.a[2]), q8_pair(cur.b[2]), q8_pair(cur.a[3]), q8_pair(cur.b[3])};
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            uint4 x = make_uint4(0, 0, 0, 0);
            if (x_ok[j]) x = __ldg(xp[j] + k * 4);
            float bs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma16816(bs, af0, x.x, x.y);
            mma16816(bs, af1, x.z, x.w);
            v[j][0] += sa * bs[0], v[j][1] += sa * bs[1], v[j][2] += sb * bs[2], v[j][3] += sb * bs[3];
        }
        cur = nxt;
    }
#pragma unroll
    for (int j = 0; j < NT; ++j) part[split][j][lane] = make_float4(v[j][0], v[j][1], v[j][2], v[j][3]);
    __syncthreads();
    if (split) return;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        float4 tot = part[0][j][lane];
#pragma unroll
        for (int s = 1; s < SPLIT; ++s) {
            const float4 z = part[s][j][lane];
            tot.x += z.x, tot.y += z.y, tot.z += z.z, tot.w += z.w;
        }
        const int mem = j * 4 + t;
        if (mem < n) {
            const int slot = row_g[grp * kGroupMax + mem];
            const float gg = (tot.x + tot.y) * (sg ? sg[slot] : 1.0f), u = (tot.z + tot.w) * (su ? su[slot] : 1.0f);
            h[(size_t) slot * F + r] = f2h(gcap * tanhf(gg / gcap) * (1.0f / (1.0f + expf(-gg))) * ucap * tanhf(u / ucap));
        }
    }
}
template <int SPLIT>
__global__ void __launch_bounds__(SPLIT * 32)
experts_block_down_q8_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g,
                             const int* __restrict__ row_g, size_t off_down, int C, int F,
                             const uint16_t* __restrict__ h, float* y) {
    __shared__ float4 part[SPLIT][32];
    const int grp = blockIdx.y, n = n_g[grp];
    if (n <= 0) return;
    const int lane = threadIdx.x & 31, split = threadIdx.x >> 5, gr = lane >> 2, t = lane & 3;
    const int r = blockIdx.x * 16 + gr;
    const size_t rb = (size_t) (F / 32) * 34;
    const uint8_t* a = blob[grp] + off_down + (size_t) r * rb;
    const uint8_t* b = a + 8 * rb;
    const bool x_ok = gr < n;
    const uint4* xp = (const uint4*) (h + (size_t) (x_ok ? row_g[grp * kGroupMax + gr] : 0) * F) + t;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int nk = F / 32;
    Q8Step cur = q8_step_load(a, b, split, t);
    for (int k = split; k < nk; k += SPLIT) {
        Q8Step nxt = cur;
        if (k + SPLIT < nk) nxt = q8_step_load(a, b, k + SPLIT, t);
        const float sa = h2f((uint16_t) cur.sa), sb = h2f((uint16_t) cur.sb);
        const uint32_t af0[4] = {q8_pair(cur.a[0]), q8_pair(cur.b[0]), q8_pair(cur.a[1]), q8_pair(cur.b[1])};
        const uint32_t af1[4] = {q8_pair(cur.a[2]), q8_pair(cur.b[2]), q8_pair(cur.a[3]), q8_pair(cur.b[3])};
        uint4 x = make_uint4(0, 0, 0, 0);
        if (x_ok) x = __ldg(xp + k * 4);
        float bs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma16816(bs, af0, x.x, x.y);
        mma16816(bs, af1, x.z, x.w);
        v[0] += sa * bs[0], v[1] += sa * bs[1], v[2] += sb * bs[2], v[3] += sb * bs[3];
        cur = nxt;
    }
    part[split][lane] = make_float4(v[0], v[1], v[2], v[3]);
    __syncthreads();
    if (split) return;
    float4 tot = part[0][lane];
#pragma unroll
    for (int s = 1; s < SPLIT; ++s) {
        const float4 z = part[s][lane];
        tot.x += z.x, tot.y += z.y, tot.z += z.z, tot.w += z.w;
    }
    if (2 * t < n) {
        const int slot = row_g[grp * kGroupMax + 2 * t];
        y[(size_t) slot * C + r] = tot.x, y[(size_t) slot * C + r + 8] = tot.z;
    }
    if (2 * t + 1 < n) {
        const int slot = row_g[grp * kGroupMax + 2 * t + 1];
        y[(size_t) slot * C + r] = tot.y, y[(size_t) slot * C + r + 8] = tot.w;
    }
}

}  // namespace

int arch_class() {
#ifdef STRATA_USE_HIP
    return 80;
#else
    static int cls[64] = {};
    int d = 0;
    cudaGetDevice(&d);
    if (d < 0 || d >= 64) d = 0;
    if (!cls[d]) {
        int ma = 0, mi = 0;
        cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, d);
        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, d);
        const int cc = ma * 10 + mi;
        int c = cc >= 80 ? 80 : cc >= 75 ? 75 : 70;
        if (const char* e = std::getenv("IK2_ARCH")) {   // (tests: an older class's kernels on a newer GPU)
            const int f = std::atoi(e);
            if (f == 70 || f == 75) c = std::min(c, f);
        }
        cls[d] = c;
    }
    return cls[d];
#endif
}
// (the kernels of Ampere's that a class below `cls` cannot run: the engine never launches them there - ik2_main's
//  arch gates - and a launch anyway stops with this line instead of a trap)
static void need_class(int cls, const char* what) {
    if (arch_class() >= cls) return;
    std::fprintf(stderr, "ik2::k::%s: not on this GPU (sm_%d class; the kernel needs sm_%d)\n", what, arch_class(), cls);
    std::abort();
}
#ifdef STRATA_USE_HIP
#include "ik2_rdna.inc"   // (AMD: the matrix-core kernels)
#endif

void rms(const float* x, const float* w, int rows, int D, float eps, float* y, cudaStream_t s) {
    if (rows <= 0) return;
    rms_impl_kernel<false, true><<<rows, kBlk, 0, s>>>(x, w, D, eps, nullptr, y);
    check("rms");
}
void rms_multi(const RmsJobs& jobs, int n, int D, float eps, cudaStream_t s) {
    if (n <= 0) return;
    if (n > 3) {
        std::fprintf(stderr, "ik2::k::rms_multi: %d vectors\n", n);
        std::abort();
    }
    rms_multi_kernel<<<(unsigned) n, kBlk, 0, s>>>(jobs, D, eps);
    check("rms_multi");
}
void rms_f16(const float* x, const float* w, int rows, int D, float eps, uint16_t* y16, float* y32, cudaStream_t s) {
    if (rows <= 0) return;
    if (y16 && y32) rms_impl_kernel<true, true><<<rows, kBlk, 0, s>>>(x, w, D, eps, y16, y32);
    else if (y16) rms_impl_kernel<true, false><<<rows, kBlk, 0, s>>>(x, w, D, eps, y16, nullptr);
    else if (y32) rms_impl_kernel<false, true><<<rows, kBlk, 0, s>>>(x, w, D, eps, nullptr, y32);
    check("rms_f16");
}

void l2clip(const float* x, const float* scale, int rows, int G, int D, float th, const int* pos, float alpha,
            float n_floor, float* y, cudaStream_t s) {
    if (rows <= 0) return;
    l2clip_kernel<<<rows * G, 128, 0, s>>>(x, scale, G, D, th, pos, alpha, n_floor, y);
    check("l2clip");
}

void conv4_res(const float* x, float* hist, const float* w, const float* dyn, int heads, int T, int C,
               const float* residual, float* y, cudaStream_t s) {
    if (T <= 0) return;
    if (T <= kConvFusedMaxT) {
        conv4_fused_kernel<<<(unsigned) ((C + 127) / 128), 128, 0, s>>>(x, hist, w, dyn, heads, T, C, residual, y);
        check("conv4_res");
        return;
    }
    const dim3 g((unsigned) ((C + 127) / 128), (unsigned) ((T + kConvTileT - 1) / kConvTileT));
    conv4_tiled_kernel<<<g, 128, 0, s>>>(x, hist, w, dyn, heads, T, C, residual, y);
    check("conv4_res");
    conv4_hist_kernel<<<grid(C), kBlk, 0, s>>>(x, hist, T, C);
    check("conv4_hist");
}

void conv4(const float* x, float* hist, const float* w, const float* dyn, int heads, int T, int C, float* y,
           cudaStream_t s) {
    conv4_res(x, hist, w, dyn, heads, T, C, nullptr, y, s);
}

template <bool FUSED_RMS>
void launch_attn_res(const ResStates& states, int n, const float* q, int nq, int T, int C, float res_eps, float rms_eps,
                     float* out, const RmsOuts& outs, cudaStream_t s, int jobs = 1) {
    if (T <= 0) return;
    const size_t q_step = (size_t) nq * C, o_step = (size_t) nq * T * C;   // (a job's queries, its outputs)
    const dim3 g((unsigned) T, (unsigned) jobs);
    if (n < 1 || n > kResMax || nq < 1 || nq > 3) {
        std::fprintf(stderr, "ik2::k::attn_res: n %d, nq %d\n", n, nq);
        std::abort();
    }
    bool vec4 = ((C & 3) == 0) && (((uintptr_t) q & 15) == 0);
    for (int i = 0; i < n && vec4; ++i) vec4 &= (((uintptr_t) states.st[i] & 15) == 0);
    if constexpr (!FUSED_RMS) {
        vec4 &= (((uintptr_t) out & 15) == 0);
    } else {
        for (int qi = 0; qi < nq && vec4; ++qi) {
            vec4 &= (!outs.w[qi] || (((uintptr_t) outs.w[qi] & 15) == 0)) &&
                    (!outs.y16[qi] || (((uintptr_t) outs.y16[qi] & 7) == 0)) &&
                    (!outs.y32[qi] || (((uintptr_t) outs.y32[qi] & 15) == 0));
        }
    }
    if (vec4 && C == 4608) {
        attn_res_vec4_kernel<FUSED_RMS, 576><<<g, 576, 0, s>>>(states, n, q, nq, T, C, res_eps, rms_eps, out, outs,
                                                               q_step, o_step);
    } else if (vec4 && C <= 4096) {
        attn_res_vec4_kernel<FUSED_RMS, 512><<<g, 512, 0, s>>>(states, n, q, nq, T, C, res_eps, rms_eps, out, outs,
                                                               q_step, o_step);
    } else {
        attn_res_scalar_kernel<FUSED_RMS><<<g, kBlk, 0, s>>>(states, n, q, nq, T, C, res_eps, rms_eps, out, outs,
                                                             q_step, o_step);
    }
    check(FUSED_RMS ? "attn_res_rms_f16" : "attn_res");
}

void attn_res(const ResStates& states, int n, const float* q, int nq, int T, int C, float eps, float* out,
              cudaStream_t s) {
    launch_attn_res<false>(states, n, q, nq, T, C, eps, 0.0f, out, RmsOuts{}, s);
}
void attn_res_jobs(const ResStates& states, int n, const float* q, int nq, int jobs, int C, float eps, float* out,
                   cudaStream_t s) {
    launch_attn_res<false>(states, n, q, nq, 1, C, eps, 0.0f, out, RmsOuts{}, s, jobs);
}

void attn_res_rms_f16(const ResStates& states, int n, const float* q, int nq, int T, int C, float res_eps,
                      float rms_eps, const RmsOuts& outs, cudaStream_t s) {
    launch_attn_res<true>(states, n, q, nq, T, C, res_eps, rms_eps, nullptr, outs, s);
}

void attn_probs(float* lg, int Tq, int nk, int qpos0, int kpos0, float qk_scale, const float* r, int r_ld, int d_rel,
                const float* proj, int extent, int window, const float* sink, int sink_ld, cudaStream_t s) {
    if (Tq <= 0 || nk <= 0) return;
    attn_probs_kernel<<<Tq, kBlk, 0, s>>>(lg, nk, qpos0, kpos0, qk_scale, r, r_ld, d_rel, proj, extent, window, sink,
                                           sink_ld);
    check("attn_probs");
}
void attn_probs_bias_f16(const float* lg, uint16_t* out16, int H, int Tq, int nk, int qpos0, int kpos0,
                         float qk_scale, const float* bias, int extent, int window, const float* sink, cudaStream_t s) {
    if (H <= 0 || Tq <= 0 || nk <= 0) return;
    attn_probs_bias_f16_kernel<float><<<dim3((unsigned) Tq, (unsigned) H), kBlk, 0, s>>>(lg, out16, H, Tq, nk, qpos0,
                                                                                         kpos0, qk_scale, bias, extent,
                                                                                         window, sink);
    check("attn_probs_bias_f16");
}
void attn_probs_bias_f16_h(const uint16_t* lg, uint16_t* out16, int H, int Tq, int nk, int qpos0, int kpos0,
                           float qk_scale, const float* bias, int extent, int window, const float* sink,
                           cudaStream_t s) {
    if (H <= 0 || Tq <= 0 || nk <= 0) return;
    attn_probs_bias_f16_kernel<uint16_t><<<dim3((unsigned) Tq, (unsigned) H), kBlk, 0, s>>>(lg, out16, H, Tq, nk, qpos0,
                                                                                            kpos0, qk_scale, bias,
                                                                                            extent, window, sink);
    check("attn_probs_bias_f16_h");
}
// the Hopper kernel (wgmma) on a 9.x GPU of a build with sm_90a; IK2_WGMMA=0: the mma.sync one everywhere
bool fa_wgmma() {
    static const int on = [] {
        if (getenv("IK2_WGMMA") && !std::atoi(getenv("IK2_WGMMA"))) return 0;
        int dev = 0, major = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        return major == 9 ? 1 : 0;
    }();
    return on != 0;
}
#ifdef STRATA_USE_HIP
// (AMD: the matrix-core kernel of ik2_rdna.inc on RDNA 3 / 3.5 / 4 - the CUDA kernel's 86 KB of shared memory is past
//  RDNA's 64 KB; IK2_RDNA_FLASH=0: off)
bool attn_flash_available() {
    static const bool on = !(std::getenv("IK2_RDNA_FLASH") && !std::atoi(std::getenv("IK2_RDNA_FLASH"))) && rdna_wmma_gpu();
    return on;
}
#else
bool attn_flash_available() { return true; }
#endif
template <int NW, bool WG, class KVT>
void attn_flash_launch(const uint16_t* q16, int q_ld, const KVT* kc, const KVT* vc, int kv_cap, int H, int KV,
                       int Tq, int qpos0, float qk_scale, const float* bias, int extent, int window, int n_split,
                       float* o_part, float2* ml_part, cudaStream_t s) {
#ifdef STRATA_USE_HIP
    attn_flash_rdna<KVT>(q16, q_ld, kc, vc, kv_cap, H, KV, Tq, qpos0, qk_scale, bias, extent, window, n_split, o_part,
                         ml_part, s);
    return;
#endif
    need_class(80, "attn_flash");   // (cp.async, and more shared memory than a Turing SM has)
    static bool attr[16] = {};   // (per device: the attribute is a device's, and the layer split runs on several)
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 16 && !attr[dev]) {
        cudaFuncSetAttribute(attn_flash_f16_kernel<NW, WG, KVT>, cudaFuncAttributeMaxDynamicSharedMemorySize, kFaSmem);
        check("attn_flash (shared memory)");
        attr[dev] = true;
    }
    const dim3 grid((unsigned) ((Tq + 16 * NW - 1) / (16 * NW)), (unsigned) H, (unsigned) n_split);
    attn_flash_f16_kernel<NW, WG, KVT><<<grid, NW * 32, kFaSmem, s>>>(q16, q_ld, kc, vc, kv_cap, H, KV, Tq, qpos0,
                                                                     qk_scale, bias, extent, window, n_split, o_part,
                                                                     ml_part);
    check("attn_flash");
}
void attn_flash_f16(const uint16_t* q16, int q_ld, const uint16_t* kc, const uint16_t* vc, int kv_cap, int H, int KV,
                    int D, int Tq, int qpos0, float qk_scale, const float* bias, int extent, int window,
                    const float* sink, float* out, int o_ld, float* scratch, size_t scratch_floats, int n_split,
                    cudaStream_t s) {
    if (Tq <= 0) return;
    if (D != kFaD) {
        std::fprintf(stderr, "ik2::k::attn_flash_f16: D = %d, not 128\n", D);
        std::abort();
    }
    const size_t per_split = (size_t) Tq * H * (kFaD + 2);
    n_split = std::max(1, std::min<int>(n_split, (int) (scratch_floats / per_split)));
    float* o_part = scratch;
    float2* ml_part = (float2*) (scratch + (size_t) n_split * Tq * H * kFaD);
    if (fa_wgmma())
        attn_flash_launch<kFaNW, true, uint16_t>(q16, q_ld, kc, vc, kv_cap, H, KV, Tq, qpos0, qk_scale, bias, extent,
                                                 window, n_split, o_part, ml_part, s);
    else
        attn_flash_launch<kFaNW, false, uint16_t>(q16, q_ld, kc, vc, kv_cap, H, KV, Tq, qpos0, qk_scale, bias, extent,
                                                  window, n_split, o_part, ml_part, s);
    attn_flash_combine_kernel<<<dim3((unsigned) Tq, (unsigned) H), kFaD, 0, s>>>(o_part, ml_part, n_split, Tq, H, sink,
                                                                                 out, o_ld, 1.0f);
    check("attn_flash_combine");
}

#ifndef STRATA_USE_HIP
#include <cublas_v2.h>
#endif

namespace {
// (IK2_PVSK: the prefill's PV GEMM - C[t][h][d] += sum_j P[h][t][j] V[j][h/KV][d] - split over K, because cuBLAS's grid
//  for this shape is set by M (= D = 128) and N (= Tq) alone: one launch is 3-24 blocks on a 15-SM card (13-24 warps of
//  the 64 an SM holds) and the GEMM measures 1,484 GFLOPS, 21.7 pct of peak, against QK's 3,833 for the same FLOPs.
//  A slice is a k-range of its own stream and its own fp32 partial; the S*KV (slice, KV group) launches run at once,
//  then one reducer sums the S partials into the output.  Nothing else about the GEMM changes: fp16 operands, fp32
//  sums, and the same cuBLAS kernel - only its grid is filled out.)
__global__ void pv_reduce_kernel(float* __restrict__ out, const float* __restrict__ part, long long stride, int S,
                                 long long n4, int accum) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < S; ++s) {
        const float4 t = *reinterpret_cast<const float4*>(part + (size_t) s * stride + i * 4);
        v.x += t.x, v.y += t.y, v.z += t.z, v.w += t.w;
    }
    float4* o = reinterpret_cast<float4*>(out) + i;
    if (accum) {
        const float4 t = *o;
        v.x += t.x, v.y += t.y, v.z += t.z, v.w += t.w;
    }
    *o = v;
}
}   // namespace

void pv_split(void* h_in, const uint16_t* p, long long p_head, int ld_p, const uint16_t* v, int ld_v,
              float* out, int ld_out, float* part, long long part_stride, int Tq, int nk, int H, int KV, int D,
              int S, bool accum, cudaStream_t s) {
#ifndef STRATA_USE_HIP
    if (Tq <= 0 || nk <= 0) return;
    const int gqa = H / KV;
    const float one = 1.0f, zero = 0.0f;
    cublasHandle_t h = (cublasHandle_t) h_in;
    bool own = false;
    if (!h) {
        cublasCreate(&h);
        own = true;
    }
    if (S <= 1) {   // (one slice: the output itself, added to what the caller's earlier k-chunks put there)
        cublasSetStream(h, s);
        for (int g = 0; g < KV; ++g) {
            const float beta = accum ? one : zero;
            cublasGemmStridedBatchedEx(h, CUBLAS_OP_N, CUBLAS_OP_N, D, Tq, nk, &one, v + (size_t) g * D, CUDA_R_16F,
                                       ld_v, 0, p + (long long) g * gqa * p_head, CUDA_R_16F, ld_p, p_head, &beta,
                                       out + (size_t) g * gqa * D, CUDA_R_32F, ld_out, (long long) D, gqa,
                                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        }
        check("pv_split_s1");
        if (own) cublasDestroy(h);
        return;
    }
    // (one stream and one event a (slice, KV group): S*KV launches in flight, each its own k-range into its own partial)
    int nst = S * KV;
    static cudaStream_t st[64];
    static cudaEvent_t ev[64], fork;
    static int made = 0;
    if (nst > 64) nst = 64;   // (S <= 8, KV <= 8)
    if (made < nst) {
        for (int i = made; i < nst; ++i) {
            (void) cudaStreamCreateWithFlags(&st[i], cudaStreamNonBlocking);
            (void) cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming);
        }
        if (!made) (void) cudaEventCreateWithFlags(&fork, cudaEventDisableTiming);
        made = nst;
    }
    (void) cudaEventRecord(fork, s);
    for (int i = 0; i < nst; ++i) (void) cudaStreamWaitEvent(st[i], fork, 0);
    for (int sl = 0; sl < S; ++sl) {
        const int ks = (int) ((long long) nk * sl / S), ke = (int) ((long long) nk * (sl + 1) / S);
        for (int g = 0; g < KV; ++g) {
            const int i = sl * KV + g;
            cublasSetStream(h, st[i]);
            cublasGemmStridedBatchedEx(h, CUBLAS_OP_N, CUBLAS_OP_N, D, Tq, ke - ks, &one,
                                       v + (size_t) g * D + (size_t) ks * ld_v, CUDA_R_16F, ld_v, 0,
                                       p + (long long) g * gqa * p_head + ks, CUDA_R_16F, ld_p, p_head, &zero,
                                       part + (size_t) sl * part_stride + (size_t) g * gqa * D, CUDA_R_32F, ld_out,
                                       (long long) D, gqa, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            (void) cudaEventRecord(ev[i], st[i]);
        }
    }
    cublasSetStream(h, s);
    for (int i = 0; i < nst; ++i) (void) cudaStreamWaitEvent(s, ev[i], 0);
    const long long n4 = (long long) Tq * ld_out / 4;
    pv_reduce_kernel<<<(unsigned) ((n4 + 255) / 256), 256, 0, s>>>(out, part, part_stride, S, n4, accum ? 1 : 0);
    check("pv_reduce");
    if (own) cublasDestroy(h);
#else
    (void) h_in, (void) p, (void) p_head, (void) ld_p, (void) v, (void) ld_v, (void) out, (void) ld_out, (void) part;
    (void) part_stride, (void) Tq, (void) nk, (void) H, (void) KV, (void) D, (void) S, (void) accum, (void) s;
    std::abort();   // (the split PV is CUDA-only for now)
#endif
}

void attn_flash_fp8(const uint16_t* q16, int q_ld, const uint8_t* kc, const uint8_t* vc, int kv_cap, int H, int KV,
                    int D, int Tq, int qpos0, float qk_scale, float v_inv_scale, const float* bias, int extent,
                    int window, const float* sink, float* out, int o_ld, float* scratch, size_t scratch_floats,
                    int n_split, cudaStream_t s) {
    if (Tq <= 0) return;
    if (D != kFaD) {
        std::fprintf(stderr, "ik2::k::attn_flash_fp8: D = %d, not 128\n", D);
        std::abort();
    }
    const size_t per_split = (size_t) Tq * H * (kFaD + 2);
    n_split = std::max(1, std::min<int>(n_split, (int) (scratch_floats / per_split)));
    float* o_part = scratch;
    float2* ml_part = (float2*) (scratch + (size_t) n_split * Tq * H * kFaD);
    attn_flash_launch<kFaNW, false, uint8_t>(q16, q_ld, kc, vc, kv_cap, H, KV, Tq, qpos0, qk_scale, bias, extent, window,
                                             n_split, o_part, ml_part, s);
    attn_flash_combine_kernel<<<dim3((unsigned) Tq, (unsigned) H), kFaD, 0, s>>>(o_part, ml_part, n_split, Tq, H, sink,
                                                                                 out, o_ld, v_inv_scale);
    check("attn_flash_combine");
}
int attn_flash_splits(int Tq, int H, int nk, int n_sm) {
    const int blocks = (Tq + 16 * kFaNW - 1) / (16 * kFaNW) * H;
    const int want = (6 * n_sm + blocks - 1) / blocks;   // (about three waves of two blocks an SM)
    const int most = std::max(1, (nk + 16 * kFaBN - 1) / (16 * kFaBN));   // (>= 1024 keys a split)
    return std::max(1, std::min({want, most, 16}));
}
void attn_probs_f16(const float* lg, uint16_t* out16, int H, int Tq, int nk, int qpos0, int kpos0, float qk_scale,
                    const float* r, int d_rel, const float* proj, int extent, int window, const float* sink,
                    cudaStream_t s) {
    if (H <= 0 || Tq <= 0 || nk <= 0) return;
    attn_probs_f16_kernel<float><<<dim3((unsigned) Tq, (unsigned) H), kBlk, 0, s>>>(lg, out16, H, Tq, nk, qpos0, kpos0,
                                                                                    qk_scale, r, d_rel, proj, extent,
                                                                                    window, sink);
    check("attn_probs_f16");
}
void attn_probs_f16_h(const uint16_t* lg, uint16_t* out16, int H, int Tq, int nk, int qpos0, int kpos0, float qk_scale,
                      const float* r, int d_rel, const float* proj, int extent, int window, const float* sink,
                      cudaStream_t s) {
    if (H <= 0 || Tq <= 0 || nk <= 0) return;
    attn_probs_f16_kernel<uint16_t><<<dim3((unsigned) Tq, (unsigned) H), kBlk, 0, s>>>(lg, out16, H, Tq, nk, qpos0,
                                                                                       kpos0, qk_scale, r, d_rel, proj,
                                                                                       extent, window, sink);
    check("attn_probs_f16_h");
}

void gate_mul(float* o, const float* g, size_t n, cudaStream_t s) {
    if (!n) return;
    const bool vec4 = (((uintptr_t) o & 15) == 0) && (((uintptr_t) g & 15) == 0);
    gate_mul_impl_kernel<false, true><<<vec4 ? grid((n + 3) >> 2) : grid(n), kBlk, 0, s>>>(o, g, n, nullptr);
    check("gate_mul");
}
void gate_mul_f16(float* o, const float* g, size_t n, uint16_t* o16, bool write_f32, cudaStream_t s) {
    if (!n) return;
    const bool vec4 = (((uintptr_t) o & 15) == 0) && (((uintptr_t) g & 15) == 0) &&
                      (!o16 || ((uintptr_t) o16 & 7) == 0);
    const unsigned nb = vec4 ? grid((n + 3) >> 2) : grid(n);
    if (o16 && write_f32) gate_mul_impl_kernel<true, true><<<nb, kBlk, 0, s>>>(o, g, n, o16);
    else if (o16) gate_mul_impl_kernel<true, false><<<nb, kBlk, 0, s>>>(o, g, n, o16);
    else if (write_f32) gate_mul_impl_kernel<false, true><<<nb, kBlk, 0, s>>>(o, g, n, nullptr);
    check("gate_mul_f16");
}

// (IK2_TAIL_SKIP's batch scratch: the tier's table OR'd with the deep picks' experts, and each slot's rank.  One
//  pair a device - a routing can run on either GPU of a pair.)
constexpr int kTailDevMax = 16;
int* g_tail_need[kTailDevMax] = {};
uint8_t* g_tail_rank[kTailDevMax] = {};
size_t g_tail_need_cap[kTailDevMax] = {}, g_tail_rank_cap[kTailDevMax] = {};
// the scratch for E and S, grown as a chunk asks for more
void tail_scratch(int E, size_t S, int** need, uint8_t** rank, cudaStream_t s) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= kTailDevMax) {
        std::fprintf(stderr, "ik2::k::route: tail scratch on device %d\n", dev);
        std::abort();
    }
    if ((size_t) E > g_tail_need_cap[dev]) {
        if (g_tail_need[dev]) cudaFree(g_tail_need[dev]);
        cudaMalloc(&g_tail_need[dev], (size_t) E * sizeof(int));
        check("tail scratch");
        g_tail_need_cap[dev] = (size_t) E;
    }
    if (S > g_tail_rank_cap[dev]) {
        if (g_tail_rank[dev]) cudaFree(g_tail_rank[dev]);
        cudaMalloc(&g_tail_rank[dev], S);
        check("tail scratch");
        g_tail_rank_cap[dev] = S;
    }
    *need = g_tail_need[dev], *rank = g_tail_rank[dev];
}
// the tail pass over a batch the router above has just written: need = the tier's residents, then every rank <
//  tail_n pick's expert, then the per-token apply
void tail_pass(int T, int E, int K, float scale, int* top, float* w, const uint8_t* resid, const uint8_t* cheap,
               int tail_n, cudaStream_t s) {
    int* need = nullptr;
    uint8_t* rank = nullptr;
    const int S = T * K;
    if (!cheap) cheap = resid;
    tail_scratch(E, (size_t) S, &need, &rank, s);
    if (T == 1) {   // (decode: need == the cheap table, so the seed and the mark would be pure cost - see the apply)
        tail_apply_kernel<<<1, 32, 0, s>>>(top, w, rank, nullptr, resid, cheap, K, tail_n, scale);
        check("tail_apply");
        return;
    }
    tail_seed_kernel<<<(unsigned) std::min((E + 255) / 256, 64), 256, 0, s>>>(need, resid, cheap, E);
    check("tail_seed");
    tail_mark_kernel<<<(unsigned) std::min((S + 255) / 256, 1024), 256, 0, s>>>(top, rank, S, tail_n, need);
    check("tail_mark");
    tail_apply_kernel<<<(unsigned) T, 32, 0, s>>>(top, w, rank, need, resid, cheap, K, tail_n, scale);
    check("tail_apply");
}
void route(const float* logits, const float* bias, int T, int E, int K, float scale, int* top, float* w,
           cudaStream_t s, const uint8_t* resid, int tail_n, const uint8_t* cheap) {
    if (T <= 0) return;
    if ((tail_n > 0) != (resid != nullptr)) tail_n = 0;   // (IK2_TAIL_SKIP needs the residency table)
    if (!cheap) cheap = resid;
    if (K < 1 || K > kRouteMax) {
        std::fprintf(stderr, "ik2::k::route: K %d\n", K);
        std::abort();
    }
    const bool tail = tail_n > 0 && resid != nullptr;
    uint8_t* rank = nullptr;
    if (tail) {   // (the table the tail pass reads; the router fills the ranks)
        int* need = nullptr;
        tail_scratch(E, (size_t) T * K, &need, &rank, s);
    }
    if (E <= 512) {
        route_warp_kernel<<<T, 32, 0, s>>>(logits, bias, T, E, K, scale, top, w, rank);
        check("route_warp");
    } else {
        route_kernel<<<T, 128, (size_t) E * 4, s>>>(logits, bias, T, E, K, scale, top, w, rank);
        check("route");
    }
    if (tail) tail_pass(T, E, K, scale, top, w, resid, cheap, tail_n, s);
}

// (IK2_CACHE_BIAS's measurement: a token's router scores (sigmoid + the bias table) - their sum and sum of squares,
//  and the top-8 cut's gap, the 8th largest minus the 9th: how far F must move an expert to cross the pick.  acc
//  [4]: sum, sum of squares, the tokens, the gaps; atomicAdd'd over the tokens and read once at the end.)
__global__ void route_stats_kernel(const float* logits, const float* bias, int T, int E, double* acc) {
    extern __shared__ float v[];
    const int t = blockIdx.x, tid = threadIdx.x;
    const float* l = logits + (size_t) t * E;
    __shared__ float rs[128];
    __shared__ int victim;
    float s = 0.0f, ss = 0.0f;
    for (int e = tid; e < E; e += blockDim.x) {
        const float x = 1.0f / (1.0f + expf(-__ldg(l + e))) + __ldg(bias + e);
        v[e] = x, s += x, ss += x * x;
    }
    rs[tid] = s;
    __syncthreads();
    for (int o = blockDim.x >> 1; o > 0; o >>= 1) {
        if (tid < o) rs[tid] += rs[tid + o];
        __syncthreads();
    }
    const float ssum = rs[0];
    rs[tid] = ss;
    __syncthreads();
    for (int o = blockDim.x >> 1; o > 0; o >>= 1) {
        if (tid < o) rs[tid] += rs[tid + o];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(&acc[0], (double) ssum), atomicAdd(&acc[1], (double) rs[0]), atomicAdd(&acc[2], 1.0);
    float v8 = 0.0f, v9 = 0.0f;
    for (int r = 0; r < 9; ++r) {
        float best = -INFINITY;
        for (int e = tid; e < E; e += blockDim.x) best = fmaxf(best, v[e]);
        rs[tid] = best;
        __syncthreads();
        for (int o = blockDim.x >> 1; o > 0; o >>= 1) {
            if (tid < o) rs[tid] = fmaxf(rs[tid], rs[tid + o]);
            __syncthreads();
        }
        const float m = rs[0];
        if (r == 7) v8 = m;
        if (r == 8) v9 = m;
        if (r < 8) {   // (one instance of the max out - the lowest element that holds it)
            if (tid == 0) victim = 0;
            __syncthreads();
            for (int e = tid; e < E; e += blockDim.x)
                if (v[e] == m && atomicExch(&victim, 1) == 0) {
                    v[e] = -INFINITY;
                    break;
                }
            __syncthreads();
        }
    }
    if (tid == 0) atomicAdd(&acc[3], (double) (v8 - v9)), atomicAdd(&acc[4], (double) v8);
}

void route_stats(const float* logits, const float* bias, int T, int E, double* acc, cudaStream_t s) {
    if (T <= 0 || E <= 0) return;
    route_stats_kernel<<<T, 128, (size_t) E * 4, s>>>(logits, bias, T, E, acc);
    check("route_stats");
}

void gather_f16(const float* x, const int* idx, int n, int C, uint16_t* y, cudaStream_t s) {    if (n <= 0) return;
    gather_f16_kernel<<<grid((size_t) n * C), kBlk, 0, s>>>(x, idx, n, C, y);
    check("gather_f16");
}

void swiglu_cap(const uint16_t* gu, int n, int F, const float* sg, const float* su, float gcap, float ucap,
                uint16_t* h, cudaStream_t s) {
    if (n <= 0) return;
    swiglu_cap_kernel<<<grid((size_t) n * F), kBlk, 0, s>>>(gu, n, F, sg, su, gcap, ucap, h);
    check("swiglu_cap");
}

void moe_combine(const uint16_t* y, const int* inv, const float* wt, int T, int K, int C, float* out, bool add,
                 cudaStream_t s) {
    if (T <= 0) return;
    moe_combine_kernel<<<grid((size_t) T * C), kBlk, 0, s>>>(y, inv, wt, T, K, C, out, add);
    check("moe_combine");
}

void swiglu_cap_f32(const float* gu, int n, int F, const float* sg, const float* su, float gcap, float ucap,
                    uint16_t* h, cudaStream_t s) {
    if (n <= 0) return;
    swiglu_cap_f32_kernel<<<grid((size_t) n * F), kBlk, 0, s>>>(gu, n, F, sg, su, gcap, ucap, h);
    check("swiglu_cap_f32");
}
void moe_combine_f32(const float* y, const int* inv, const float* wt, int T, int K, int C, float* out, bool add,
                     cudaStream_t s) {
    if (T <= 0) return;
    moe_combine_f32_kernel<<<grid((size_t) T * C), kBlk, 0, s>>>(y, inv, wt, T, K, C, out, add);
    check("moe_combine_f32");
}
void moe_combine_conv(const float* y, const int* inv, const float* wt, int K, int C, float* hist, const float* w,
                      const float* res, float* out, cudaStream_t s) {
    moe_combine_conv_kernel<<<(unsigned) ((C + 127) / 128), 128, 0, s>>>(y, inv, wt, K, C, hist, w, res, out);
    check("moe_combine_conv");
}
void add(const float* a, const float* b, size_t n, float* y, cudaStream_t s) {
    if (!n) return;
    add_kernel<<<grid(n), kBlk, 0, s>>>(a, b, n, y);
    check("add");
}
void to_f16(const float* x, size_t n, uint16_t* y, cudaStream_t s) {
    if (!n) return;
    to_f16_kernel<<<grid(n), kBlk, 0, s>>>(x, n, y);
    check("to_f16");
}

void to_f16_limbs(const float* x, size_t n, uint16_t* y, cudaStream_t s) {
    if (!n) return;
    to_f16_limbs_kernel<<<grid(n), kBlk, 0, s>>>(x, n, y);
    check("to_f16_limbs");
}
void softcap(float* x, size_t n, float cap, cudaStream_t s) {
    if (!n) return;
    softcap_kernel<<<grid(n), kBlk, 0, s>>>(x, n, cap);
    check("softcap");
}

void loop_gates(const LoopGate* gt, int n, int T, int C, int R, float eps, float* sc, cudaStream_t s) {
    if (T <= 0 || n <= 0) return;
    if (n > 3 || R > kLoopRankMax || T > 65535) {
        std::fprintf(stderr, "ik2::k::loop_gates: %d gates, rank %d, %d tokens\n", n, R, T);
        std::abort();
    }
    LoopGateArgs a{};
    for (int j = 0; j < n; ++j)
        a.x[j] = gt[j].x, a.m[j] = gt[j].m, a.D[j] = gt[j].D, a.F[j] = gt[j].F, a.G[j] = gt[j].G, a.y[j] = gt[j].y;
    loop_gate_dots_kernel<<<dim3((unsigned) R, (unsigned) n, (unsigned) T), 128, 0, s>>>(a, T, C, R, sc);
    check("loop_gates (dots)");
    loop_gate_apply_kernel<<<dim3((unsigned) ((C + kGateCh - 1) / kGateCh), (unsigned) n,
                                  (unsigned) ((T + kGateWarps - 1) / kGateWarps)),
                             kGateWarps * 32, (size_t) R * (2 * kGateCh + kGateWarps) * sizeof(float), s>>>(
        a, T, C, R, eps, sc);
    check("loop_gates (apply)");
}
void loop_gate(const float* x, const float* m, const float* D, const float* F, const float* G, int T, int C, int R,
               float eps, float* sc, float* y, cudaStream_t s) {
    const LoopGate g{x, m, D, F, G, y};
    loop_gates(&g, 1, T, C, R, eps, sc, s);
}
constexpr int kCandPer = 8192;   // values a block of the histogram
size_t cand_scratch(int n) { return (size_t) ((n + kCandPer - 1) / kCandPer) * kCandBins; }
void cand_topk(const float* x, int n, float lo, float hi, int K, int cap, int* scratch, int* out, cudaStream_t s) {
    if (n <= 0) return;
    const float inv_w = (float) kCandBins / (hi - lo);
    const int n_part = (n + kCandPer - 1) / kCandPer;
    cand_hist_kernel<<<(unsigned) n_part, kBlk, 0, s>>>(x, n, lo, inv_w, kCandPer, scratch);
    check("cand_topk (histogram)");
    cand_threshold_kernel<<<1, kCandBins, 0, s>>>(scratch, n_part, K, out);
    check("cand_topk (threshold)");
    cand_gather_kernel<<<grid((size_t) n), kBlk, 0, s>>>(x, n, lo, inv_w, cap, out, out + 2, (float*) (out + 2 + cap));
    check("cand_topk (gather)");
}
void loop_gate_mix(const float* x, const float* m, const float* a1, const float* a2, int T, int C, int R, float eps,
                   float* g, cudaStream_t s) {
    if (T <= 0) return;
    if (R > kBlk) {
        std::fprintf(stderr, "ik2::k::loop_gate_mix: rank %d\n", R);
        std::abort();
    }
    loop_gate_mix_kernel<<<(unsigned) T, kBlk, 0, s>>>(x, m, a1, a2, C, R, eps, g);
    check("loop_gate_mix");
}
void loop_gate_blend(const float* x, const float* m, const float* f, const float* gn, size_t n, float* y,
                     cudaStream_t s) {
    if (!n) return;
    loop_gate_blend_kernel<<<grid(n), kBlk, 0, s>>>(x, m, f, gn, n, y);
    check("loop_gate_blend");
}

void conv_hist_after(const float* old, const float* x, int T, int C, float* hist, cudaStream_t s) {
    conv_hist_after_kernel<<<grid(C), kBlk, 0, s>>>(old, x, T, C, hist);
    check("conv_hist_after");
}
void to_bf16(const float* x, size_t n, uint16_t* y, cudaStream_t s) {
    if (!n) return;
    to_bf16_kernel<<<grid(n), kBlk, 0, s>>>(x, n, y);
    check("to_bf16");
}
void mix_rms(const float* x, int n_tap, size_t tap_stride, int rows, int C, const float* alpha, const float* w,
             float eps, float* out, cudaStream_t s) {
    if (rows <= 0) return;
    mix_rms_kernel<<<rows, kBlk, 0, s>>>(x, n_tap, tap_stride, C, alpha, w, eps, out);
    check("mix_rms");
}
void rope_neox(float* x, int rows, int heads, const int* pos, float theta, cudaStream_t s) {
    if (rows <= 0) return;
    rope_neox_kernel<<<dim3(rows, heads), 64, 0, s>>>(x, heads, pos, theta);
    check("rope_neox");
}
template <class KVT>
static void draft_attn_impl(const float* q, const KVT* kc, const KVT* vc, int k_lo, int k_hi, const float* kb,
                            const float* vb, int nq, int H, int Hkv, float scale, float* scratch, float* out,
                            cudaStream_t s, int cap) {
    // scratch: the logits [H][S][8][per], the chunks' outputs [S][H][8][128] and (max, sum)
    if (nq > kDraftQ) {
        std::fprintf(stderr, "ik2::k::draft_attn: %d queries (at most %d)\n", nq, kDraftQ);
        std::abort();
    }
    const int nk = k_hi - k_lo + nq;
    const int S = std::max(1, std::min(64, (nk + 255) / 256)), per = (nk + S - 1) / S;
    float* lgs = scratch;
    float* part_o = lgs + (size_t) H * S * kDraftQ * per;
    float2* part_ml = (float2*) (part_o + (size_t) S * H * kDraftQ * 128);
    draft_attn_part_kernel<KVT><<<dim3((unsigned) H, (unsigned) S), 128, 0, s>>>(
        q, kc, vc, k_lo, k_hi, kb, vb, nq, H, Hkv, scale, per, lgs, part_o, part_ml, cap > 0 ? cap : (1 << 30));
    check("draft_attn (chunks)");
    draft_attn_merge_kernel<<<dim3((unsigned) H, (unsigned) nq), 128, 0, s>>>(part_o, part_ml, S, H, out);
    check("draft_attn (merge)");
}
void draft_attn(const float* q, const float* kc, const float* vc, int k_lo, int k_hi, const float* kb, const float* vb,
                int nq, int H, int Hkv, float scale, float* scratch, float* out, cudaStream_t s, int cap) {
    draft_attn_impl<float>(q, kc, vc, k_lo, k_hi, kb, vb, nq, H, Hkv, scale, scratch, out, s, cap);
}
void draft_attn_f16(const float* q, const uint16_t* kc, const uint16_t* vc, int k_lo, int k_hi, const float* kb,
                    const float* vb, int nq, int H, int Hkv, float scale, float* scratch, float* out, cudaStream_t s,
                    int cap) {
    draft_attn_impl<uint16_t>(q, kc, vc, k_lo, k_hi, kb, vb, nq, H, Hkv, scale, scratch, out, s, cap);
}
void silu_mul_bf16(const float* gu, int T, int F, uint16_t* out, cudaStream_t s) {
    silu_mul_bf16_kernel<<<grid((size_t) T * F), kBlk, 0, s>>>(gu, T, F, out);
    check("silu_mul_bf16");
}
void rnn_inputs(const float* state, const uint16_t* emb, const int* prev, const float* hidden, const float* f, int R,
                int C, uint16_t* out, cudaStream_t s) {
    rnn_inputs_kernel<<<grid((size_t) 2 * R + 2 * C), kBlk, 0, s>>>(state, emb, prev, hidden, f, R, C, out);
    check("rnn_inputs");
}
void rnn_gates(const float* proj, const float* bias, int R, float* state, float* latent, cudaStream_t s) {
    rnn_gates_kernel<<<grid(R), kBlk, 0, s>>>(proj, bias, R, state, latent);
    check("rnn_gates");
}
void argmax_sum(const float* a, const float* b, const float* c, int n, int* out, cudaStream_t s) {
    if (n <= 0) return;
    const int B = std::min(256, std::max(1, (n + 1023) / 1024));
    if (B == 1) {
        argmax_sum_part_kernel<true><<<1, 256, 0, s>>>(a, b, c, n, out);
        check("argmax_sum");
        return;
    }
    argmax_sum_part_kernel<false><<<B, 256, 0, s>>>(a, b, c, n, out);
    check("argmax_sum_part");
    argmax_final_kernel<<<1, 256, 0, s>>>(B, 1, out);
    check("argmax_sum_final");
}
void argmax_rows(const float* x, int ld, int n_rows, int n_cols, int* out, cudaStream_t s) {
    if (n_rows <= 0 || n_cols <= 0) return;
    const int max_b = std::max(1, kArgmaxMaxPartials / n_rows);
    const int B = std::min(max_b, std::min(256, std::max(1, (n_cols + 1023) / 1024)));
    if (B == 1) {
        argmax_rows_part_kernel<true><<<dim3(1, (unsigned) n_rows), 256, 0, s>>>(x, ld, n_cols, out);
        check("argmax_rows");
        return;
    }
    argmax_rows_part_kernel<false><<<dim3((unsigned) B, (unsigned) n_rows), 256, 0, s>>>(x, ld, n_cols, out);
    check("argmax_rows_part");
    argmax_final_kernel<<<(unsigned) n_rows, 256, 0, s>>>(B, B, out);
    check("argmax_rows_final");
}
void argmax_gemv_f16(const uint16_t* W, int ld, const float* x, const float* base, const uint16_t* bias_f16,
                     int R, int n, int* out, cudaStream_t s) {
    if (n <= 0) return;
    const int n4 = std::max(1, n >> 2);
    const int B = std::min(512, std::max(1, (n4 + 127) / 128));
    const bool use_smem = R <= 4096;
    const size_t smem = use_smem ? (size_t) R * sizeof(float) : 0;
    if (B == 1) {
        argmax_gemv_f16_part_kernel<true><<<1, 128, smem, s>>>(W, ld, x, base, bias_f16, R, n, use_smem, out);
        check("argmax_gemv_f16");
        return;
    }
    argmax_gemv_f16_part_kernel<false><<<B, 128, smem, s>>>(W, ld, x, base, bias_f16, R, n, use_smem, out);
    check("argmax_gemv_f16_part");
    argmax_final_kernel<<<1, 256, 0, s>>>(B, 1, out);
    check("argmax_gemv_f16_final");
}

int block_values(int type) {
    return type == kNVFP4 ? 64 : type == kQ8_0 || type == kQ5_0 || type == kIQ4_NL ? 32
         : type == kQ5_K || type == kQ6_K || type == kIQ3_XXS || type == kIQ4_XS || type == kQ3_K || type == kQ4_K ||
                   type == kIQ2_XXS || type == kIQ2_XS || type == kIQ2_S || type == kIQ3_S
             ? 256
             : 0;
}
size_t block_bytes(int type) {
    return type == kNVFP4 ? 36 : type == kQ8_0 ? 34 : type == kQ5_0 ? 22 : type == kIQ4_NL ? 18
         : type == kQ5_K ? 176 : type == kQ6_K ? 210 : type == kIQ3_XXS ? 98 : type == kIQ4_XS ? 136
         : type == kQ3_K || type == kIQ3_S ? 110 : type == kQ4_K ? 144 : type == kIQ2_XXS ? 66
         : type == kIQ2_XS ? 74 : type == kIQ2_S ? 82 : 0;
}

template <int WARPS, int ROWS>
void launch_experts_gate_up(const uint8_t* const* blob, const int* tok, int S, int ty_gate, int ty_up, size_t eb0,
                            const float* x, int C, int F, float* gu, cudaStream_t s) {
    const dim3 g((unsigned) ((2 * F + WARPS * ROWS - 1) / (WARPS * ROWS)), (unsigned) S);
    experts_gate_up_kernel<WARPS, ROWS><<<g, WARPS * 32, xp_floats(C) * 4, s>>>(
        blob, tok, ty_gate, ty_up, eb0, x, C, F, mv_row_bytes(ty_gate, C), mv_row_bytes(ty_up, C), gu);
}
// (IK2_DOWNREG: the four-block instance.  Off: the kernel the engine has always launched, unchanged.)
static bool downreg_on() {
    static const bool v = [] {
        const char* e = std::getenv("IK2_DOWNREG");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return v;
}
template <int WARPS, int ROWS>
void launch_experts_down(const uint8_t* const* blob, int S, int ty_down, size_t off_down, const uint16_t* h, int C,
                         int F, float* y, cudaStream_t s) {
    const dim3 g((unsigned) ((C + WARPS * ROWS - 1) / (WARPS * ROWS)), (unsigned) S);
    if (downreg_on())
        experts_down_kernel_lb4<WARPS, ROWS><<<g, WARPS * 32, xp_floats(F) * 4, s>>>(
            blob, ty_down, off_down, h, C, F, mv_row_bytes(ty_down, F), y);
    else
        experts_down_kernel<WARPS, ROWS><<<g, WARPS * 32, xp_floats(F) * 4, s>>>(
            blob, ty_down, off_down, h, C, F, mv_row_bytes(ty_down, F), y);
}

// (IK2_TUNE: the flag the dots read - a __constant__ set once from the host; the dots' read of it is a uniform,
//  cached load the compiler hoists out of their loops)
// (IK2_E4LUT: the scale table filled from the decode itself, then the flag that makes the dots read it)
void set_e4lut(int on) {
    float t[256];
    for (int i = 0; i < 256; ++i) t[i] = ue4m3((uint8_t) i);   // (the host build of the same inline: no second formula)
    cudaMemcpyToSymbol(c_e4m3, t, sizeof t);
    cudaMemcpyToSymbol(g_e4lut, &on, sizeof on);
    check("set_e4lut");
}
void e4lut_probe(unsigned* d_out) {
    e4lut_probe_kernel<<<(256 + 63) / 64, 64>>>(d_out);
    check("e4lut_probe");
}
// (IK2_XGLOBAL: the NVFP4 pair reads the input through global memory instead of the block's staged copy)
void set_xglobal(int on) {
    cudaMemcpyToSymbol(g_xglobal, &on, sizeof on);
    check("set_xglobal");
}
void set_kv4_dump(int pos) {
    cudaMemcpyToSymbol(c_kv4_dump_pos, &pos, sizeof pos);
    check("set_kv4_dump");
}
void set_kv4_store(int pos) {
    cudaMemcpyToSymbol(c_kv4_store_pos, &pos, sizeof pos);
    check("set_kv4_store");
}
void set_kv4_mse(int on) {
    cudaMemcpyToSymbol(g_kv4_mse, &on, sizeof on);
    check("set_kv4_mse");
}
// (IK2_KVAUDIT: the real-data error of the 4-bit pack - the staging rows an actual run produced (the fp8-form K/V the
//  pack consumes), decoded, quantised at amax/12 and at the MSE-optimal scale, and the per-value relative error
//  distribution of each.  This is what the codec selftests' synthetic randoms could not say.)
void kv4_stage_audit(const uint8_t* d8, int n) {
    std::vector<uint8_t> h((size_t) n);
    cudaMemcpy(h.data(), d8, (size_t) n, cudaMemcpyDeviceToHost);
    check("kv4_stage_audit copy");
    struct Acc {
        std::vector<float> rel;
        double se = 0;
        void add(float e) { rel.push_back(e), se += (double) e * e; }
    } heur, mse;
    int nsub = n / 16;
    for (int sb = 0; sb < nsub; ++sb) {
        float v[16], amax = 0.0f;
        for (int i = 0; i < 16; ++i) {
            v[i] = kv4_e4m3fn(h[(size_t) sb * 16 + i]);
            amax = std::max(amax, std::fabs(v[i]));
        }
        // amax/12
        {
            uint8_t blk = kv4_scale_byte(amax / 12.0f);
            const float sc = ue4m3(blk);
            for (int i = 0; i < 16; ++i) {
                const float q = sc > 0 ? std::fabs(v[i]) / sc : 0.0f;
                int b = 0;
                float bd = 1e30f;
                for (int m = 0; m < 8; ++m) {
                    const float d = std::fabs(q - kv4_code_mag(m));
                    if (d < bd) bd = d, b = m;
                }
                const float got = kv4_code_mag(b) * sc * (v[i] < 0 ? -1.0f : 1.0f);
                heur.add(amax > 0 ? std::fabs(got - v[i]) / amax : 0.0f);
            }
        }
        // MSE-optimal scale
        {
            int bestc = 1;
            float beste = 1e30f;
            for (int c = 1; c < 128; ++c) {
                const float sc = kv4_e4m3fn((uint8_t) c);
                if (!(sc > 0.0f)) continue;
                float e2 = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    const float q = std::fabs(v[i]) / sc;
                    int b = 0;
                    float bd = 1e30f;
                    for (int m = 0; m < 8; ++m) {
                        const float d = std::fabs(q - kv4_code_mag(m));
                        if (d < bd) bd = d, b = m;
                    }
                    const float got = kv4_code_mag(b) * sc * (v[i] < 0 ? -1.0f : 1.0f);
                    e2 += (got - v[i]) * (got - v[i]);
                }
                if (e2 < beste) beste = e2, bestc = c;
            }
            const float sc = ue4m3((uint8_t) bestc);
            for (int i = 0; i < 16; ++i) {
                const float q = sc > 0 ? std::fabs(v[i]) / sc : 0.0f;
                int b = 0;
                float bd = 1e30f;
                for (int m = 0; m < 8; ++m) {
                    const float d = std::fabs(q - kv4_code_mag(m));
                    if (d < bd) bd = d, b = m;
                }
                const float got = kv4_code_mag(b) * sc * (v[i] < 0 ? -1.0f : 1.0f);
                mse.add(amax > 0 ? std::fabs(got - v[i]) / amax : 0.0f);
            }
        }
    }
    auto line = [](const char* what, Acc& a, int nsub) {
        std::sort(a.rel.begin(), a.rel.end());
        const size_t n = a.rel.size();
        const double med = n ? a.rel[n / 2] : 0.0;
        size_t q25 = 0, q50 = 0;
        for (float e : a.rel) q25 += e > 0.25f, q50 += e > 0.50f;
        std::printf("kv4audit %-9s %zu values, median rel %.3f, p90 %.3f, >25%% %.1f%%, >50%% %.1f%%, rms %.4f\n", what, n,
                    med, n ? a.rel[(size_t) (0.9 * (double) n)] : 0.0, 100.0 * (double) q25 / (double) n,
                    100.0 * (double) q50 / (double) n, std::sqrt(a.se / (double) std::max<size_t>(1, n)));
        (void) nsub;
    };
    line("amax/12", heur, nsub);
    line("MSE", mse, nsub);
    std::fflush(stdout);
}
// (IK2_KV4's codec, phase 1: public entry points.  Inert - the cache does not use it yet; the selftest is its gate.)
size_t kv4_row_bytes(int KD) { return (size_t) ((KD + 63) / 64) * 36; }
void kv4_unpack_dev(const uint8_t* in, float* out, int n) {   // (phase 2's reader: the window decode)
    kv4_unpack_kernel<<<(n + 127) / 128, 128>>>(in, out, n);
    check("kv4_unpack");
}
void kv4_pack_host(const float* x, uint8_t* out, int n) {
    for (int b = 0; b < n / 64; ++b) kv4_pack_block(x + (size_t) b * 64, out + (size_t) b * 36);
}
// (the write path's entry: the chunk's E4M3 staging -> the packed store, the rows mapped to their slots)
void kv4_pack_rows(const uint8_t* src8, uint8_t* dst4, int T, int KVh, int D, int kv_cap, int pos0, int row4,
                   cudaStream_t s) {
    if (T <= 0 || D % 16 || D % 64) {
        std::fprintf(stderr, "ik2::k::kv4_pack_rows: D %d (needs a multiple of 64: the 4-bit block is 64 values)\n", D);
        std::abort();
    }
    const int n = T * KVh * (D / 16);
    kv4_pack_rows_kernel<<<(n + 127) / 128, 128, 0, s>>>(src8, dst4, T, KVh, D, kv_cap, pos0, row4);
    check("kv4_pack_rows");
}
// (the prefill's reader: nk rows of the packed store into the f16 window the chunked GEMM path already takes)
void unpack_kv4_to_f16(const uint8_t* kc4, const uint8_t* vc4, int kv_cap, int k0, int nk, int KD, int row4,
                       float k_inv, float v_inv, uint16_t* k16, uint16_t* v16, cudaStream_t s, int kv4k) {
    if (nk <= 0 || KD % 64) {
        std::fprintf(stderr, "ik2::k::unpack_kv4: nk %d, KD %d (needs KD a multiple of 64)\n", nk, KD);
        std::abort();
    }
    const int n = nk * (KD / 16);   // (a thread a sub-block: the inverse butterfly needs all 16 values)
    unpack_kv4_to_f16_kernel<<<(n + 255) / 256, 256, 0, s>>>(kc4, vc4, kv_cap, k0, nk, KD, row4, k_inv, v_inv, k16,
                                                            v16, kv4k);
    check("unpack_kv4_to_f16");
}
// (the write path's geometry, end to end: a staging row of KVh heads x D values -> kv4_pack_rows -> the packed row, then
//  every head read the way the decode kernel reads it (kv4_lane4 at that head's base) against the staging's own value.
//  This is the check that catches a block-offset or head-stride error - the two things that made the first end-to-end
//  run word-salad - and it reports the worst error as a fraction of the sub-block's scale.)
int kv4_rows_selftest(int KVh, int D, float* worst_rel) {
    const int KD = KVh * D;
    if (D % 64 || KD % 64) return -1;
    const size_t row4 = (size_t) ((KD + 63) / 64) * 36;
    std::vector<uint8_t> st((size_t) KD), pk((size_t) row4);
    uint64_t s = 4242;
    auto rnd = [&] {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (float) ((double) (s >> 11) / 9007199254740992.0);
    };
    for (int i = 0; i < KD; ++i) {   // (fp8 values as the staging holds them: E4M3 of +-0.02 .. 1.75)
        const float v = (rnd() * 2.0f - 1.0f) * (0.02f + 1.73f * rnd());
        uint8_t code = 0;
        float bd = 1e30f;
        for (int c = 1; c < 128; ++c) {
            const float d = std::fabs(kv4_e4m3fn((uint8_t) c) - std::fabs(v));   // (E4M3FN codes: the staging's own format)
            if (d < bd) bd = d, code = (uint8_t) c;
        }
        st[(size_t) i] = (uint8_t) (code | (v < 0 ? 0x80 : 0));
    }
    uint8_t *ds = nullptr, *dp = nullptr;
    cudaMalloc(&ds, (size_t) KD);
    cudaMalloc(&dp, row4);
    cudaMemcpy(ds, st.data(), (size_t) KD, cudaMemcpyHostToDevice);
    kv4_pack_rows(ds, dp, 1, KVh, D, 0, 0, (int) row4, 0);
    cudaDeviceSynchronize();   // (the read-back must follow the pack: an earlier version of this test read before it,
    check("kv4_rows pack");    //  saw cudaMalloc's zeros, and that was mistaken for the pack writing nothing)
    cudaMemcpy(pk.data(), dp, row4, cudaMemcpyDeviceToHost);
    check("kv4_rows read back");
    float worst = 0.0f;
    bool warned = false;
    double se = 0.0;
    size_t nval = 0;
    for (int g = 0; g < KVh; ++g)
        for (int sb = 0; sb < D / 16; ++sb) {
            // (one domain, honestly: the staging's own 16 values and their own max - the rotated codec's error is measured
            //  in the domain the pack was given, so the ratio means what it says)
            float submax = 0.0f;
            float want16[16];
            for (int j = 0; j < 16; ++j) {
                want16[j] = kv4_e4m3fn(st[(size_t) g * D + sb * 16 + j]);
                submax = std::max(submax, std::fabs(want16[j]));
            }
            if (submax <= 0.0f) continue;
            const uint8_t* blk = pk.data() + (size_t) g * (D / 64) * 36 + (size_t) (sb >> 2) * 36;
            float got16[16];
            kv4_unpack_subblock(blk, sb & 3, got16);   // (the full inverse: both sides in the staging's domain)
            for (int j = 0; j < 16; ++j) {
                const float rel = std::fabs(got16[j] - want16[j]) / submax;
                se += (double) rel * rel, ++nval;
                if (rel > worst) worst = rel;
                if (rel > 0.35f && !warned) {   // (the first value past a third of its sub-block's peak)
                    warned = true;
                    std::printf("  kv4_rows: g=%d sb=%d j=%d got=%.4f want=%.4f (rel %.2f)\n", g, sb, j, got16[j],
                                want16[j], rel);
                    std::fflush(stdout);
                }
            }
        }
    const double rms = std::sqrt(se / (double) std::max<size_t>(1, nval));
    if (worst_rel) *worst_rel = (float) rms;
    cudaFree(ds);
    cudaFree(dp);
    return 0;
}
int kv4_lane_align_selftest() {   // (the kernel's `lane*4` read against the flat decode: 0 mismatches is the gate)
    std::vector<uint8_t> row(2 * 36);   // (a head's 128 values: two blocks)
    uint64_t s = 999;
    auto rnd = [&] {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (float) ((double) (s >> 11) / 9007199254740992.0);
    };
    float vals[128];
    for (int i = 0; i < 128; ++i) vals[i] = (rnd() * 2.0f - 1.0f) * (0.01f + rnd());
    for (int b = 0; b < 2; ++b) kv4_pack_block(vals + b * 64, row.data() + b * 36);
    std::vector<float> flat(128);
    for (int i = 0; i < 128; ++i) flat[(size_t) i] = kv4_unpack_value(row.data() + (i >> 6) * 36, i & 63);
    int bad = 0;
    for (int lane = 0; lane < 32; ++lane) {
        const float4 v = kv4_lane4(row.data(), lane);
        const float fl[4] = {v.x, v.y, v.z, v.w};
        for (int k = 0; k < 4; ++k)
            if (fl[k] != flat[(size_t) (lane * 4 + k)]) ++bad;
    }
    return bad;
}
void kv4_selftest(float* max_abs4, float* max_abs8, int n) {    // synthetic KV values: a token's K rows span ~1e-2..1 with signs; the engine stores them at k_scale = 16.
    std::vector<float> x((size_t) n), u4((size_t) n), u8((size_t) n);
    uint64_t s = 12345;
    auto rnd = [&] {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (float) ((double) (s >> 11) / 9007199254740992.0);
    };
    for (int i = 0; i < n; ++i) x[(size_t) i] = (rnd() * 2.0f - 1.0f) * std::pow(10.0f, -2.0f * rnd());
    std::vector<uint8_t> p((size_t) (n / 64) * 36);
    kv4_pack_host(x.data(), p.data(), n);
    // (the decode runs on the device: its buffers must be device ones.  The first version of this test passed the host
    //  vectors and the kernel wrote to host memory - an illegal access that landed asynchronously and surfaced at the
    //  next CUDA call, which is how it came to be blamed on kv4_pack_rows.)
    float* d4dev = nullptr;
    uint8_t* dpdev = nullptr;
    cudaMalloc(&d4dev, (size_t) n * 4);
    cudaMalloc(&dpdev, p.size());
    cudaMemcpy(dpdev, p.data(), p.size(), cudaMemcpyHostToDevice);
    kv4_unpack_dev(dpdev, d4dev, n);
    cudaDeviceSynchronize();
    check("kv4_selftest decode");
    cudaMemcpy(u4.data(), d4dev, (size_t) n * 4, cudaMemcpyDeviceToHost);
    cudaFree(d4dev);
    cudaFree(dpdev);
    for (int i = 0; i < n; ++i)   // (fp8's own round trip, the reference this has to live beside)
        u8[(size_t) i] = ue4m3(kv4_scale_byte(x[(size_t) i] * 16.0f)) * (1.0f / 16.0f);
    float d4 = 0.0f, d8 = 0.0f;
    for (int i = 0; i < n; ++i) {
        d4 = std::max(d4, std::fabs(u4[(size_t) i] - x[(size_t) i]));
        d8 = std::max(d8, std::fabs(u8[(size_t) i] - x[(size_t) i]));
    }
    *max_abs4 = d4, *max_abs8 = d8;
}
void set_tune_fma(int on) {
    cudaMemcpyToSymbol(g_tune_fma, &on, sizeof on);
    check("set_tune_fma");
}
int tune_fma_on() {
    int v = 0;
    cudaMemcpyFromSymbol(&v, g_tune_fma, sizeof v);
    check("tune_fma_on");
    return v;
}

bool experts_mma_fits(int ty_gate, int ty_up, int ty_down, int C, int F) {
    return ty_gate == kNVFP4 && ty_up == kNVFP4 && ty_down == kNVFP4 && C % 64 == 0 && F % 64 == 0;
}
static int experts_mma_split(bool gate) {
    static const int wg = getenv("IK2_EXPERT_MMA_SPLIT") ? atoi(getenv("IK2_EXPERT_MMA_SPLIT")) : 8;
    static const int wd = getenv("IK2_EXPERT_MMA_SPLIT_DOWN") ? atoi(getenv("IK2_EXPERT_MMA_SPLIT_DOWN")) : 4;
    return gate ? wg : wd;
}
template <bool Gate>
static void launch_experts_mma(const uint8_t* const* blob, int S, size_t off, const uint16_t* x16, int x_ld, int C,
                               int F, const float* sg, const float* su, float gcap, float ucap, uint16_t* h, float* y,
                               cudaStream_t s) {
    const int w = experts_mma_split(Gate);
    const dim3 g((unsigned) (Gate ? F / 8 : C / 16), (unsigned) S);
    if (arch_class() == 70) {   // (Volta: mma.m8n8k4, the same rows and splits)
#define IK2_V70_LAUNCH(W) experts_v70_kernel<Gate, W><<<g, W * 32, 0, s>>>(blob, off, C, F, x16, x_ld, h, y, sg, su, gcap, ucap)
        if (w == 1) IK2_V70_LAUNCH(1);
        else if (w == 2) IK2_V70_LAUNCH(2);
        else if (w == 3) IK2_V70_LAUNCH(3);
        else if (w == 6) IK2_V70_LAUNCH(6);
        else if (w == 8) IK2_V70_LAUNCH(8);
        else IK2_V70_LAUNCH(4);
#undef IK2_V70_LAUNCH
        return;
    }
#define IK2_MMA_LAUNCH(W) experts_mma_kernel<Gate, W><<<g, W * 32, 0, s>>>(blob, off, C, F, x16, x_ld, h, y, sg, su, gcap, ucap)
    if (w == 1) IK2_MMA_LAUNCH(1);
    else if (w == 2) IK2_MMA_LAUNCH(2);
    else if (w == 3) IK2_MMA_LAUNCH(3);
    else if (w == 6) IK2_MMA_LAUNCH(6);
    else if (w == 8) IK2_MMA_LAUNCH(8);
    else IK2_MMA_LAUNCH(4);
#undef IK2_MMA_LAUNCH
}
void experts_gate_up_swiglu_mma(const uint8_t* const* blob, int S, size_t eb0, const uint16_t* x16, int C, int F,
                                const float* sg, const float* su, float gcap, float ucap, uint16_t* h,
                                cudaStream_t s) {
    if (S <= 0) return;
    launch_experts_mma<true>(blob, S, eb0, x16, 0, C, F, sg, su, gcap, ucap, h, nullptr, s);
    check("experts_gate_up_swiglu_mma");
}
void experts_down_mma(const uint8_t* const* blob, int S, size_t off_down, const uint16_t* h, int C, int F, float* y,
                      cudaStream_t s) {
    if (S <= 0) return;
    launch_experts_mma<false>(blob, S, off_down, h, F, C, F, nullptr, nullptr, 0.0f, 0.0f, nullptr, y, s);
    check("experts_down_mma");
}
void experts_gate_up(const uint8_t* const* blob, const int* tok, int S, int ty_gate, int ty_up, size_t eb0,
                     const float* x, int C, int F, float* gu, cudaStream_t s) {
    if (S <= 0) return;
    if (S <= 2) launch_experts_gate_up<4, 2>(blob, tok, S, ty_gate, ty_up, eb0, x, C, F, gu, s);
    else launch_experts_gate_up<4, 4>(blob, tok, S, ty_gate, ty_up, eb0, x, C, F, gu, s);
    check("experts_gate_up");
}
// (the tiling both expert launchers choose, measured twice and settled: 4 warps a block - the grid's rows split 2 a warp -
//  is the default on EVERY arch.  The 8-warp form (the same grid, 256 threads a block) was tried as a default and lost
//  on both: 16% on the lab's sm_61 1070, 7.7% on an sm_86 box (25.17 against 27.10 tok/s, medians of 12 runs), for the
//  same bytes.  The occupancy theory that suggested it - xp_floats(.) floats of shared input, so 4 blocks an SM, so 128
//  threads a block leaves the SM a quarter full and 256 fills it - is falsified for this workload on both architectures:
//  128-thread blocks win everywhere measured.  Either form writes the same bytes: a row's dot keeps its warp, its lanes
//  and their order.  IK2_KT_WARPS=4|8 pins one on any arch, for a bench.
//
//  TWO TRAPS, both of which cost a lab run:
//  * NOT arch_class(): that is a CAPABILITY class, and it upclasses anything under sm_75 to 70 (see its `c >= 80 ? 80 :
//    cc >= 75 ? 75 : 70` at ik2_kernels.cu:6165) for the Volta kernel routing - so on Pascal it answers 70 and any
//    `>= 70` test is true there.  Never use arch_class() as a real-capability test.
//  * NOT #ifdef MAYA_IK2_PASCAL either: CMakeLists.txt:995 defines it on the maya-ik2 target only, so this library
//    (ik2_kernels, and ik2_kernels_test with it) never sees it and a compile-time gate would silently do nothing.
static bool kt_wide_blocks() {
    static const bool wide = [] {
        int d = 0, ma = 0;
        // (the device's real major version, for the log's line only now: 6 Pascal, 7 Volta, 8 Ampere, 9 Hopper)
        const bool known = cudaGetDevice(&d) == cudaSuccess &&
                           cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess;
        const char* e = getenv("IK2_KT_WARPS");
        const int kw = e ? atoi(e) : 0;
        // (4 warps a block, universally - only the override selects the wide form)
        const bool w = kw == 8;
        if (getenv("IK2_KT_LOG"))   // (a line for a bench's log: which form, the silicon it read, and why)
            std::printf("kernel tiling: %d warps a block (device major %d%s)%s\n", w ? 8 : 4, known ? ma : -1,
                        known && ma < 7 ? ", Pascal" : "", kw ? ", IK2_KT_WARPS" : " - the measured default");
        return w;
    }();
    return wide;
}

void experts_down(const uint8_t* const* blob, int S, int ty_down, size_t off_down, const uint16_t* h, int C, int F,
                  float* y, cudaStream_t s) {
    if (S <= 0) return;
    if (S <= 4 && kt_wide_blocks()) launch_experts_down<8, 1>(blob, S, ty_down, off_down, h, C, F, y, s);
    else if (S <= 4) launch_experts_down<4, 2>(blob, S, ty_down, off_down, h, C, F, y, s);
    else launch_experts_down<4, 4>(blob, S, ty_down, off_down, h, C, F, y, s);
    check("experts_down");
}
void experts_gate_up_g(const uint8_t* const* blob, const int* n, const int* tok, const int* row, int G, int ty_gate,
                       int ty_up, size_t eb0, const float* x, int C, int F, float* gu, cudaStream_t s) {
    if (G <= 0) return;
    const dim3 g((unsigned) ((2 * F + kGroupWarps * kGroupRows - 1) / (kGroupWarps * kGroupRows)), (unsigned) G);
    experts_gate_up_g_kernel<<<g, kGroupWarps * 32, 0, s>>>(blob, n, tok, row, ty_gate, ty_up, eb0, x, C, F,
                                                            mv_row_bytes(ty_gate, C), mv_row_bytes(ty_up, C), gu);
    check("experts_gate_up_g");
}
void experts_down_g(const uint8_t* const* blob, const int* n, const int* row, int G, int ty_down, size_t off_down,
                    const uint16_t* h, int C, int F, float* y, cudaStream_t s) {
    if (G <= 0) return;
    const dim3 g((unsigned) ((C + kGroupWarps * kGroupRows - 1) / (kGroupWarps * kGroupRows)), (unsigned) G);
    experts_down_g_kernel<<<g, kGroupWarps * 32, 0, s>>>(blob, n, row, ty_down, off_down, h, C, F,
                                                         mv_row_bytes(ty_down, F), y);
    check("experts_down_g");
}


// (IK2_EXPB: Step B on the same two kernels - the instruction side.  The lanes, the block words and the products are
//  Step A's; what changes is that the rows of a warp are turned inside out (one 16-value input load and one decode of
//  its scale serve every row the warp has in flight, instead of each row re-loading and re-converting them), that the
//  dot is nvfp4_sub_dot_fma's - 16 FFMA and 3 adds instead of 16 multiplies and 15 adds, the same products with each
//  sum fused into its term - and that the prefetch's registers are gone (the rows' chains are the pipeline now).
//  FP32 throughout, no packed half math, no shared staging.  Not bit-exact: FMA's rounding and the rows' interleaving
//  differ from Step A's; the gate is the score.)
template <int ROWS>
__global__ __launch_bounds__(kExpaWarps * 32, 4) void experts_gate_up_swiglu_nvfp4b_kernel(
        const uint8_t* const* blob, const int* tok, size_t eb0, const float* x, int C, int F, size_t rb_gate,
        size_t rb_up, const float* sg, const float* su, float gcap, float ucap, uint16_t* h) {
    const int s = blockIdx.y;
    const uint8_t* bl = blob[s];
    const float* xs = x + (size_t) tok[s] * C;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float sgs = sg ? sg[s] : 1.0f, sus = su ? su[s] : 1.0f;
    const int nsub = C / 16;
    const int base = (blockIdx.x * kExpaWarps + warp) * ROWS;
    const uint8_t* wg[ROWS];
    const uint8_t* wu[ROWS];
    float ag[ROWS], au[ROWS];
#pragma unroll
    for (int j = 0; j < ROWS; ++j) {
        const int r = base + j;
        const int rr = r < F ? r : F - 1;
        wg[j] = bl + (size_t) rr * rb_gate;
        wu[j] = bl + eb0 + (size_t) rr * rb_up;
        ag[j] = au[j] = 0.0f;
    }
    for (int sb = lane; sb < nsub; sb += 32) {
        const int blk = sb >> 2, sub = sb & 3;
        const float* x16 = xs + (size_t) sb * 16;
        const float4 x0 = *(const float4*) (x16 + 0), x1 = *(const float4*) (x16 + 4);
        const float4 x2 = *(const float4*) (x16 + 8), x3 = *(const float4*) (x16 + 12);
#pragma unroll
        for (int j = 0; j < ROWS; ++j) {
            const uint8_t* bg = wg[j] + (size_t) blk * 36;
            const uint8_t* bu = wu[j] + (size_t) blk * 36;
            const float dg = ue4m3x((uint8_t) (*(const uint32_t*) bg >> (8 * sub)));
            const float du = ue4m3x((uint8_t) (*(const uint32_t*) bu >> (8 * sub)));
            ag[j] += dg * nvfp4_sub_dot_fma(*(const uint32_t*) (bg + 4 + sub * 8),
                                            *(const uint32_t*) (bg + 8 + sub * 8), x0, x1, x2, x3);
            au[j] += du * nvfp4_sub_dot_fma(*(const uint32_t*) (bu + 4 + sub * 8),
                                            *(const uint32_t*) (bu + 8 + sub * 8), x0, x1, x2, x3);
        }
    }
#pragma unroll
    for (int j = 0; j < ROWS; ++j) {
        const float vg = wsum(ag[j]), vu = wsum(au[j]);
        const int r = base + j;
        if (lane == 0 && r < F) {
            const float g = vg * sgs, u = vu * sus;
            h[(size_t) s * F + r] =
                f2h(gcap * tanhf(g / gcap) * (1.0f / (1.0f + expf(-g))) * ucap * tanhf(u / ucap));
        }
    }
}

template <int ROWS>
__global__ __launch_bounds__(kExpaWarps * 32, 4) void experts_down_nvfp4b_kernel(
        const uint8_t* const* blob, size_t off_down, const uint16_t* h, int C, int F, size_t rb_down, float* y) {
    const int s = blockIdx.y;
    const uint8_t* w = blob[s] + off_down;
    const uint16_t* hs = h + (size_t) s * F;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nsub = F / 16;
    const int base = (blockIdx.x * kExpaWarps + warp) * ROWS;
    const uint8_t* wr[ROWS];
    float acc[ROWS];
#pragma unroll
    for (int j = 0; j < ROWS; ++j) {
        const int row = base + j;
        wr[j] = w + (size_t) (row < C ? row : C - 1) * rb_down;
        acc[j] = 0.0f;
    }
    for (int sb = lane; sb < nsub; sb += 32) {
        const int blk = sb >> 2, sub = sb & 3;
        const uint16_t* hp = hs + (size_t) sb * 16;
        const uint4 u0 = __ldg((const uint4*) hp), u1 = __ldg((const uint4*) (hp + 8));
        const float2 f0 = u32_to_f2(u0.x), f1 = u32_to_f2(u0.y), f2 = u32_to_f2(u0.z), f3 = u32_to_f2(u0.w);
        const float2 f4 = u32_to_f2(u1.x), f5 = u32_to_f2(u1.y), f6 = u32_to_f2(u1.z), f7 = u32_to_f2(u1.w);
        const float4 x0 = make_float4(f0.x, f0.y, f1.x, f1.y), x1 = make_float4(f2.x, f2.y, f3.x, f3.y);
        const float4 x2 = make_float4(f4.x, f4.y, f5.x, f5.y), x3 = make_float4(f6.x, f6.y, f7.x, f7.y);
#pragma unroll
        for (int j = 0; j < ROWS; ++j) {
            const uint8_t* b = wr[j] + (size_t) blk * 36;
            const float d = ue4m3x((uint8_t) (*(const uint32_t*) b >> (8 * sub)));
            acc[j] += d * nvfp4_sub_dot_fma(*(const uint32_t*) (b + 4 + sub * 8),
                                            *(const uint32_t*) (b + 8 + sub * 8), x0, x1, x2, x3);
        }
    }
#pragma unroll
    for (int j = 0; j < ROWS; ++j) {
        const float v = wsum(acc[j]);
        const int row = base + j;
        if (lane == 0 && row < C) y[(size_t) s * C + row] = v;
    }
}

// (IK2_EXPA's dispatch: NVFP4 on both gate and up - or down - takes the specialised kernel, every other format the
//  generic path unchanged.  The gate is read once.)
// (IK2_EXPB: Step B of the NVFP4 expert pair - rows in flight over one shared x, FMA dots.  It changes only what
//  IK2_EXPA=1 selects, so it is inert without it; the banner says so.)
bool expb_on() {
    static const bool v = [] {
        const char* e = std::getenv("IK2_EXPB");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return v;
}

bool expa_on() {
    static const bool v = [] {
        const char* e = std::getenv("IK2_EXPA");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return v;
}

void experts_gate_up_swiglu_t1(const uint8_t* const* blob, const int* tok, int S, int ty_gate, int ty_up, size_t eb0,
                               const float* x, int C, int F, const float* sg, const float* su, float gcap,
                               float ucap, uint16_t* h, cudaStream_t s) {
    if (expa_on() && ty_gate == kNVFP4 && ty_up == kNVFP4) {
        const dim3 g((unsigned) ((F + kExpaWarps * kExpaRowsGu - 1) / (kExpaWarps * kExpaRowsGu)), (unsigned) S);
        if (expb_on())   // (IK2_EXPB: the same rows with the loop turned inside out and FMA dots)
            experts_gate_up_swiglu_nvfp4b_kernel<kExpaRowsGu><<<g, kExpaWarps * 32, 0, s>>>(
                blob, tok, eb0, x, C, F, mv_row_bytes(ty_gate, C), mv_row_bytes(ty_up, C), sg, su, gcap, ucap, h);
        else
            experts_gate_up_swiglu_nvfp4_kernel<kExpaRowsGu><<<g, kExpaWarps * 32, 0, s>>>(
                blob, tok, eb0, x, C, F, mv_row_bytes(ty_gate, C), mv_row_bytes(ty_up, C), sg, su, gcap, ucap, h);
        check("experts_gate_up_swiglu_t1");
        return;
    }
    experts_gate_up_swiglu(blob, tok, S, ty_gate, ty_up, eb0, x, C, F, sg, su, gcap, ucap, h, s);
}

void experts_down_t1(const uint8_t* const* blob, int S, int ty_down, size_t off_down, const uint16_t* h, int C, int F,
                     float* y, cudaStream_t s) {
    if (expa_on() && ty_down == kNVFP4) {
        const dim3 g((unsigned) ((C + kExpaWarps * kExpaRowsDown - 1) / (kExpaWarps * kExpaRowsDown)), (unsigned) S);
        if (expb_on())
            experts_down_nvfp4b_kernel<kExpaRowsDown><<<g, kExpaWarps * 32, 0, s>>>(blob, off_down, h, C, F,
                                                                                    mv_row_bytes(ty_down, F), y);
        else
            experts_down_nvfp4_kernel<kExpaRowsDown><<<g, kExpaWarps * 32, 0, s>>>(blob, off_down, h, C, F,
                                                                                  mv_row_bytes(ty_down, F), y);
        check("experts_down_t1");
        return;
    }
    experts_down(blob, S, ty_down, off_down, h, C, F, y, s);
}


template <int WARPS, int ROWS>
void launch_experts_gate_up_swiglu(const uint8_t* const* blob, const int* tok, int S, int ty_gate, int ty_up,
                                   size_t eb0, const float* x, int C, int F, const float* sg, const float* su,
                                   float gcap, float ucap, uint16_t* h, cudaStream_t s, const int* orow = nullptr,
                                   int h_ld = 0) {
    const dim3 g((unsigned) ((F + WARPS * ROWS - 1) / (WARPS * ROWS)), (unsigned) S);
    experts_gate_up_swiglu_kernel<WARPS, ROWS><<<g, WARPS * 32, xp_floats(C) * 4, s>>>(
        blob, tok, ty_gate, ty_up, eb0, x, C, F, mv_row_bytes(ty_gate, C), mv_row_bytes(ty_up, C), sg, su, gcap,
        ucap, h, orow, h_ld > 0 ? h_ld : F);
}

void experts_gate_up_swiglu_rows(const uint8_t* const* blob, const int* tok, int S, int ty_gate, int ty_up,
                                 size_t eb0, const float* x, int C, int F, const float* sg, const float* su, float gcap,
                                 float ucap, uint16_t* h, const int* orow, int h_ld, cudaStream_t s) {
    if (S <= 0) return;
    if (S <= 8) launch_experts_gate_up_swiglu<4, 2>(blob, tok, S, ty_gate, ty_up, eb0, x, C, F, sg, su, gcap, ucap, h, s, orow, h_ld);
    else launch_experts_gate_up_swiglu<4, 4>(blob, tok, S, ty_gate, ty_up, eb0, x, C, F, sg, su, gcap, ucap, h, s, orow, h_ld);
    check("experts_gate_up_swiglu_rows");
}
void experts_gate_up_swiglu(const uint8_t* const* blob, const int* tok, int S, int ty_gate, int ty_up, size_t eb0,
                            const float* x, int C, int F, const float* sg, const float* su, float gcap, float ucap,
                            uint16_t* h, cudaStream_t s) {
    if (S <= 0) return;
    if (S <= 8 && kt_wide_blocks()) launch_experts_gate_up_swiglu<8, 1>(blob, tok, S, ty_gate, ty_up, eb0, x, C, F,
                                                                       sg, su, gcap, ucap, h, s);
    else if (S <= 8) launch_experts_gate_up_swiglu<4, 2>(blob, tok, S, ty_gate, ty_up, eb0, x, C, F, sg, su, gcap,
                                                         ucap, h, s);
    else launch_experts_gate_up_swiglu<4, 4>(blob, tok, S, ty_gate, ty_up, eb0, x, C, F, sg, su, gcap, ucap, h, s);
    check("experts_gate_up_swiglu");
}

void experts_gate_up_swiglu_g(const uint8_t* const* blob, const int* n, const int* tok, const int* row, int G,
                              int ty_gate, int ty_up, size_t eb0, const float* x, int C, int F, const float* sg,
                              const float* su, float gcap, float ucap, uint16_t* h, cudaStream_t s) {
    if (G <= 0) return;
    const dim3 g((unsigned) ((F + kGroupWarps * kGroupSwigluRows - 1) / (kGroupWarps * kGroupSwigluRows)), (unsigned) G);
    experts_gate_up_swiglu_g_kernel<<<g, kGroupWarps * 32, 0, s>>>(blob, n, tok, row, ty_gate, ty_up, eb0, x, C, F,
                                                                   mv_row_bytes(ty_gate, C), mv_row_bytes(ty_up, C),
                                                                   sg, su, gcap, ucap, h);
    check("experts_gate_up_swiglu_g");
}

void prep_qkv_r_f16(float* q, const float* q_clip, const float* k_in, uint16_t* kc, const float* v_in, uint16_t* vc,
                    float* r, const float* r_clip, int T, int H, int KV, int D, int d_rel, float qk_clip,
                    float rel_clip, float eps, const int* pos, float alpha, float n_floor, int pos0, int kv_cap,
                    cudaStream_t s) {
    if (T <= 0) return;
    const int total = T * (2 * H + 2 * KV);
    prep_qkv_r_impl_kernel<uint16_t><<<(unsigned) total, 32, 0, s>>>(
        q, q_clip, k_in, kc, v_in, vc, r, r_clip, T, H, KV, D, d_rel, qk_clip, rel_clip, eps, pos, alpha, n_floor,
        pos0, kv_cap, 1.0f, 1.0f, nullptr, nullptr, nullptr, nullptr, 0, nullptr);
    check("prep_qkv_r_f16");
}

void prep_qkv_r_fp8(float* q, const float* q_clip, const float* k_in, uint8_t* kc, const float* v_in, uint8_t* vc,
                    float* r, const float* r_clip, int T, int H, int KV, int D, int d_rel, float qk_clip,
                    float rel_clip, float eps, const int* pos, float alpha, float n_floor, int pos0, int kv_cap,
                    float k_scale, float v_scale, cudaStream_t s, int kv4, int kv4k) {
    if (T <= 0) return;
    const int total = T * (2 * H + 2 * KV);
    prep_qkv_r_impl_kernel<uint8_t><<<(unsigned) total, 32, 0, s>>>(   // (IK2_KV4: kv4 writes the staging, per token)
        q, q_clip, k_in, kc, v_in, vc, r, r_clip, T, H, KV, D, d_rel, qk_clip, rel_clip, eps, pos, alpha, n_floor,
        pos0, kv_cap, k_scale, v_scale, nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0, 0, kv4, kv4k);
    //  ^ the trailing 0, 0, kv4: q_ld and r_ld take their defaults (H*D and H*d_rel) and kv4 goes where it is declared.
    //    It used to be passed one slot early, so the kernel saw kv4 = 0 and a q_ld of 1 - the store then wrote at the
    //    SLOT index (fine for a prompt, where slot == t, so every prefill dump looked perfect) and the Q rows of a
    //    multi-token chunk overwrote each other, while the decode's T=1 store landed at staging row pos instead of row 0
    //    and kv4_pack_rows packed uninitialised bytes into the 4-bit row.  That is the degenerate decode text.
    check("prep_qkv_r_fp8");
}

// (IK2_AT2S=1: the same keys through attn_split_at2_kernel, where its geometry holds - R <= kSpHeadMax, d_rel <=
//  kSpLanes, no 4-bit cache - and the kernel as it was otherwise, and by default.)
static bool at2s_on() {
    const char* e = std::getenv("IK2_AT2S");
    return e && std::atoi(e) != 0;
}
template <class KV>
static void attn_split_launch(const float* q, const float* r, const KV* kc, const KV* vc, int kv_cap, int H, int Hkv,
                              int k0, int nk, int qpos0, float qk_scale, const float* proj, int d_rel, int extent,
                              int window, float* part, const int* pos_d, int P, int nq, cudaStream_t s, int kv4 = 0,
                              int row4 = 0, int kv4k = 0) {
    const int R = H / Hkv;
    if (!kv4 && !kv4k && at4_on() && (H % Hkv) == 0 && R >= 1 && R <= kSpHeadMax && d_rel <= kSpDRelMax &&
        window >= (1 << 30) && nk >= 1024) {   // (IK2_AT4: the full layers only - a sliding visit passes its window)
        const dim3 gq((unsigned) Hkv, (unsigned) P, (unsigned) nq);
        switch (R) {
            case 1:
                attn_split_at4_kernel<KV, 1><<<gq, 128, 0, s>>>(q, r, kc, vc, kv_cap, H, Hkv, k0, nk, qpos0, qk_scale,
                                                                proj, d_rel, extent, window, part, pos_d);
                return;
            case 2:
                attn_split_at4_kernel<KV, 2><<<gq, 128, 0, s>>>(q, r, kc, vc, kv_cap, H, Hkv, k0, nk, qpos0, qk_scale,
                                                                proj, d_rel, extent, window, part, pos_d);
                return;
            case 3:
                attn_split_at4_kernel<KV, 3><<<gq, 128, 0, s>>>(q, r, kc, vc, kv_cap, H, Hkv, k0, nk, qpos0, qk_scale,
                                                                proj, d_rel, extent, window, part, pos_d);
                return;
            default:
                attn_split_at4_kernel<KV, 4><<<gq, 128, 0, s>>>(q, r, kc, vc, kv_cap, H, Hkv, k0, nk, qpos0, qk_scale,
                                                                proj, d_rel, extent, window, part, pos_d);
                return;
        }
    }
    if (!kv4 && !kv4k && at2s_on() && (H % Hkv) == 0 && R >= 1 && R <= kSpHeadMax && d_rel <= kSpDRelMax) {
        const dim3 gr((unsigned) Hkv, (unsigned) P, (unsigned) nq);
        switch (R) {
            case 1:
                attn_split_at2_kernel<KV, 1><<<gr, 128, 0, s>>>(q, r, kc, vc, kv_cap, H, Hkv, k0, nk, qpos0, qk_scale,
                                                                proj, d_rel, extent, window, part, pos_d);
                return;
            case 2:
                attn_split_at2_kernel<KV, 2><<<gr, 128, 0, s>>>(q, r, kc, vc, kv_cap, H, Hkv, k0, nk, qpos0, qk_scale,
                                                                proj, d_rel, extent, window, part, pos_d);
                return;
            case 3:
                attn_split_at2_kernel<KV, 3><<<gr, 128, 0, s>>>(q, r, kc, vc, kv_cap, H, Hkv, k0, nk, qpos0, qk_scale,
                                                                proj, d_rel, extent, window, part, pos_d);
                return;
            default:
                attn_split_at2_kernel<KV, 4><<<gr, 128, 0, s>>>(q, r, kc, vc, kv_cap, H, Hkv, k0, nk, qpos0, qk_scale,
                                                                proj, d_rel, extent, window, part, pos_d);
                return;
        }
    }
    attn_split_kernel<KV><<<dim3((unsigned) H, (unsigned) P, (unsigned) nq), 128, 0, s>>>(
        q, r, kc, vc, kv_cap, H, Hkv, k0, nk, qpos0, qk_scale, proj, d_rel, extent, window, part, pos_d, kv4, row4,
        kv4k);
}

template <class KV>
void attn_multi_impl(const float* q, const float* r, const float* sink, const KV* kc, const KV* vc, int kv_cap,
                     int nq, int H, int Hkv, int k0, int nk, int qpos0, float qk_scale, float v_inv_scale,
                     const float* proj, int d_rel, int extent, int window, float* scratch, float* out, cudaStream_t s) {
    if (d_rel > 32) {

        std::fprintf(stderr, "ik2::k::attn_multi: d_rel %d\n", d_rel);
        std::abort();
    }
    const int P = at4_p_override(std::min(128, std::max(1, (nk + 63) / 64)), nk, window);
    float* part = scratch;
    attn_split_launch<KV>(q, r, kc, vc, kv_cap, H, Hkv, k0, nk, qpos0, qk_scale, proj, d_rel, extent, window, part,
                          nullptr, P, nq, s);
    check("attn_multi_split");
    attn_combine_kernel<<<dim3(H, nq), 128, 0, s>>>(sink, part, H, P, v_inv_scale, out);
    check("attn_multi_combine");
}

void attn_multi(const float* q, const float* r, const float* sink, const float* kc, const float* vc, int nq, int H,
                int Hkv, int k0, int nk, int qpos0, float qk_scale, const float* proj, int d_rel, int extent, int window,
                float* scratch, float* out, cudaStream_t s) {
    attn_multi_impl(q, r, sink, kc, vc, 0, nq, H, Hkv, k0, nk, qpos0, qk_scale, 1.0f, proj, d_rel, extent, window,
                    scratch, out, s);
}

void attn_multi_f16(const float* q, const float* r, const float* sink, const uint16_t* kc, const uint16_t* vc,
                    int kv_cap, int nq, int H, int Hkv, int k0, int nk, int qpos0, float qk_scale, const float* proj,
                    int d_rel, int extent, int window, float* scratch, float* out, cudaStream_t s) {
    attn_multi_impl(q, r, sink, kc, vc, kv_cap, nq, H, Hkv, k0, nk, qpos0, qk_scale, 1.0f, proj, d_rel, extent, window,
                    scratch, out, s);
}

void attn_multi_fp8(const float* q, const float* r, const float* sink, const uint8_t* kc, const uint8_t* vc,
                    int kv_cap, int nq, int H, int Hkv, int k0, int nk, int qpos0, float qk_scale,
                    float v_inv_scale, const float* proj, int d_rel, int extent, int window, float* scratch,
                    float* out, cudaStream_t s) {
    attn_multi_impl(q, r, sink, kc, vc, kv_cap, nq, H, Hkv, k0, nk, qpos0, qk_scale, v_inv_scale, proj, d_rel, extent,
                    window, scratch, out, s);
}


// (IK2_HEADQ: the LM head's GEMV - a 201,024-row Q5_K matrix, 6.82 ms a token in mv_blocks_kernel<8,2> - four rows in
//  flight a warp, every lane live.  The lane's values are row_dot's Q5_K branch's own (value lane + 32 half + 64 j64
//  of each 256-value block, the is-scale/mins pair 2 j64 + half, the 5th bit qh's bit is), so the load pattern stays
//  the coalesced one and the arithmetic the same expressions; what changes is that a warp interleaves FOUR rows' 72
//  dependent load-decodes (the kernel is latency-bound: 3 blocks an SM, 24 of 64 warps, ~0.24 instructions a
//  lane-cycle) and that one shared x value serves ROWS rows.  Measured at ROWS = 2: 4.44 ms a token (from 6.82),
//  REG 62 / STACK 0, 4 blocks an SM; and the head's logits the canonical gate's to the bit - the identical score
//  payload and greedy stream - because each row's fp32 adds keep their values and order, only the rows interleave.)
template <int WARPS, int ROWS>
__global__ __launch_bounds__(WARPS * 32, 3) void mv_blocks_q5k_head_kernel(const uint8_t* __restrict__ W, int N, int K,
                                                                          size_t rb, const float* __restrict__ x,
                                                                          float* __restrict__ y) {
    extern __shared__ float xs[];
    load_xs_f32(x, K, xs);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = K / 256;
    const int r0 = (blockIdx.x * WARPS + warp) * ROWS;
    if (r0 >= N) return;
    const uint8_t* w[ROWS];
    float acc[ROWS];
#pragma unroll
    for (int rr = 0; rr < ROWS; ++rr) {
        const int row = r0 + rr;
        w[rr] = W + (size_t) (row < N ? row : N - 1) * rb;
        acc[rr] = 0.0f;
    }
    for (int bi = 0; bi < nb; ++bi) {
        float d[ROWS], mn[ROWS];
#pragma unroll
        for (int rr = 0; rr < ROWS; ++rr) {
            const uint8_t* b = w[rr] + (size_t) bi * 176;
            const uint32_t dm = __ldg((const uint32_t*) b);   // (b is 4-aligned: 176-byte blocks, rb a multiple of 4)
            d[rr] = half_bits_to_float((uint16_t) (dm & 0xFFFFu));
            mn[rr] = half_bits_to_float((uint16_t) (dm >> 16));
        }
        float p[ROWS];
#pragma unroll
        for (int rr = 0; rr < ROWS; ++rr) p[rr] = 0.0f;
#pragma unroll
        for (int j64 = 0; j64 < 4; ++j64) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int is = 2 * j64 + half;
                const float xv = xs[xp(bi * 256 + 64 * j64 + 32 * half + lane)];
#pragma unroll
                for (int rr = 0; rr < ROWS; ++rr) {
                    const uint8_t* b = w[rr] + (size_t) bi * 176;
                    const uint8_t* q = b + 4;
                    const uint8_t qh = __ldg(b + 16 + lane);
                    const uint8_t lo = __ldg(b + 48 + 32 * j64 + lane);
                    int sc, m;
                    if (is < 4) {
                        sc = __ldg(q + is) & 63, m = __ldg(q + is + 4) & 63;
                    } else {
                        const uint8_t qhi = __ldg(q + is + 4);
                        sc = (qhi & 0xF) | ((__ldg(q + is - 4) >> 6) << 4);
                        m = (qhi >> 4) | ((__ldg(q + is) >> 6) << 4);
                    }
                    const int val = (half ? (lo >> 4) : (lo & 0xF)) + (((qh >> is) & 1) ? 16 : 0);
                    p[rr] += (d[rr] * (float) sc * (float) val - mn[rr] * (float) m) * xv;
                }
            }
        }
#pragma unroll
        for (int rr = 0; rr < ROWS; ++rr) acc[rr] += p[rr];
    }
    float v[ROWS];
#pragma unroll
    for (int rr = 0; rr < ROWS; ++rr) v[rr] = wsum(acc[rr]);
    if (lane == 0) {
#pragma unroll
        for (int rr = 0; rr < ROWS; ++rr) {
            const int row = r0 + rr;
            if (row < N) y[row] = v[rr];
        }
    }
}


// (IK2_HEADGEMV: the LM head's GEMV - a vocabulary of ~200k rows - takes 32 rows a block instead of 16: half the
//  blocks and half the input stages for the same rows.  A tiling choice only: a row's dot, its lanes and their order
//  are untouched, so the logits are the same bytes.)
__constant__ int g_headgemv = 0;
void set_headgemv(int on) {
    cudaMemcpyToSymbol(g_headgemv, &on, sizeof on);
    check("set_headgemv");
}
// (IK2_HEADQ: the head's Q5_K GEMV through mv_blocks_q5k_head_kernel - coalesced loads, four rows a warp
//  in flight.  With both set, IK2_HEADQ wins for a Q5_K head and IK2_HEADGEMV keeps the others.)
int g_headq = 0;   // (a host flag: mv_blocks' dispatch is host code - a __constant__ read there is the module's, not the copy)
void set_headq(int on) {
    g_headq = on;
}

template <int WARPS, int ROWS>
void launch_mv_blocks(int type, const uint8_t* W, int N, int K, const float* x, float* y, cudaStream_t s) {
    mv_blocks_kernel<WARPS, ROWS><<<(unsigned) ((N + WARPS * ROWS - 1) / (WARPS * ROWS)), WARPS * 32,
                                    xp_floats(K) * 4, s>>>(type, W, N, K, mv_row_bytes(type, K), x, y);
}

void mv_blocks(int type, const uint8_t* W, int N, int K, const float* x, float* y, cudaStream_t s) {
    if (N <= 0) return;
    if (K > 8192 || !block_values(type) || K % block_values(type)) {
        std::fprintf(stderr, "ik2::k::mv_blocks: type %d, K %d\n", type, K);
        std::abort();
    }
    // (IK2_TUNE's tiling: the rows a warp takes are a tiling choice only - a row's dot, its lanes and their order are
    //  untouched, so every split is the same bytes.  A head's 150k rows (the 5-6 ms call in the profile) takes 16 rows a
    //  block: half the blocks' input loads, twice the warps an SM holds.  IK2_MVB_ROWS overrides for a bench.)
    static const int want = getenv("IK2_MVB_ROWS") ? std::atoi(getenv("IK2_MVB_ROWS")) : 0;
    if (want == 1) launch_mv_blocks<8, 1>(type, W, N, K, x, y, s);
    else if (want == 2) launch_mv_blocks<8, 2>(type, W, N, K, x, y, s);
    else if (want == 4) launch_mv_blocks<8, 4>(type, W, N, K, x, y, s);
    else if (N <= 512) launch_mv_blocks<2, 1>(type, W, N, K, x, y, s);
    else if (N <= 2048) launch_mv_blocks<4, 1>(type, W, N, K, x, y, s);
    else if (N <= 16384) launch_mv_blocks<4, 2>(type, W, N, K, x, y, s);
    else if (g_headq && type == kQ5_K) {   // (IK2_HEADQ: the head's Q5_K rows, 4 a warp, all lanes live)
        mv_blocks_q5k_head_kernel<8, 2><<<(unsigned) ((N + 15) / 16), 256, xp_floats(K) * 4, s>>>(
            W, N, K, mv_row_bytes(type, K), x, y);
        check("mv_blocks_q5k_head");
    }
    else if (g_headgemv) launch_mv_blocks<8, 4>(type, W, N, K, x, y, s);   // (IK2_HEADGEMV: the head's 200k rows)
    else launch_mv_blocks<8, 2>(type, W, N, K, x, y, s);
    check("mv_blocks");
}

template <class KV>
void attn_decode_impl(const float* q, const float* r, const float* sink, const KV* kc, const KV* vc, int kv_cap, int H,
                      int Hkv, int D, int k0, int nk, int qpos, float qk_scale, float v_inv_scale, const float* proj,
                      int d_rel, int extent, int window, float* scratch, float* out, cudaStream_t s, int kv4 = 0,
                      int row4 = 0, int kv4k = 0) {
    if (D != 128 || d_rel > 32) {
        std::fprintf(stderr, "ik2::k::attn_decode: D %d, d_rel %d\n", D, d_rel);
        std::abort();
    }
    // Flash-Decode splits over chunks of ~64 keys, up to 128 blocks per head (partials written directly to scratch)
    const int P = at4_p_override(std::min(128, std::max(1, (nk + 63) / 64)), nk, window);
    if (P == 1) {
        attn_decode_kernel<KV><<<H, 128, 0, s>>>(q, r, sink, kc, vc, kv_cap, H, Hkv, k0, nk, qpos, qk_scale,
                                                   v_inv_scale, proj, d_rel, extent, window, out, kv4, row4, kv4k);
        check("attn_decode");
        return;
    }
    float* part = scratch;
    attn_split_launch<KV>(q, r, kc, vc, kv_cap, H, Hkv, k0, nk, qpos, qk_scale, proj, d_rel, extent, window, part,
                          nullptr, P, 1, s, kv4, row4, kv4k);
    check("attn_decode_split");
    attn_combine_kernel<<<dim3(H, 1), 128, 0, s>>>(sink, part, H, P, v_inv_scale, out);
    check("attn_decode_combine");
}

void attn_decode(const float* q, const float* r, const float* sink, const float* kc, const float* vc, int H, int Hkv,
                 int D, int k0, int nk, int qpos, float qk_scale, const float* proj, int d_rel, int extent, int window,
                 float* scratch, float* out, cudaStream_t s) {
    attn_decode_impl(q, r, sink, kc, vc, 0, H, Hkv, D, k0, nk, qpos, qk_scale, 1.0f, proj, d_rel, extent, window,
                     scratch, out, s);
}

void attn_decode_f16(const float* q, const float* r, const float* sink, const uint16_t* kc, const uint16_t* vc,
                     int kv_cap, int H, int Hkv, int D, int k0, int nk, int qpos, float qk_scale, const float* proj,
                     int d_rel, int extent, int window, float* scratch, float* out, cudaStream_t s) {
    attn_decode_impl(q, r, sink, kc, vc, kv_cap, H, Hkv, D, k0, nk, qpos, qk_scale, 1.0f, proj, d_rel, extent, window,
                     scratch, out, s);
}

void attn_decode_fp8(const float* q, const float* r, const float* sink, const uint8_t* kc, const uint8_t* vc,
                     int kv_cap, int H, int Hkv, int D, int k0, int nk, int qpos, float qk_scale,
                     float v_inv_scale, const float* proj, int d_rel, int extent, int window, float* scratch,
                     float* out, cudaStream_t s, int kv4, int row4, int kv4k) {
    attn_decode_impl(q, r, sink, kc, vc, kv_cap, H, Hkv, D, k0, nk, qpos, qk_scale, v_inv_scale, proj, d_rel, extent,
                     window, scratch, out, s, kv4, row4, kv4k);
}

void mv_q8p_conv(const int8_t* q, const uint16_t* d, int N, int K, const float* x, float* y, const MvConv& c0,
                 const MvConv& c1, cudaStream_t s, const MvAlt& a0, const MvAlt& a1) {
    if (N <= 0) return;
    if (K % 128 || ((uintptr_t) q & 3) || (((uintptr_t) x | (uintptr_t) a0.x | (uintptr_t) a1.x) & 15)) {
        std::fprintf(stderr, "ik2::k::mv_q8p: K %d, or q / x not aligned\n", K);
        std::abort();
    }
    mv_q8p_kernel<4><<<(unsigned) ((N + 3) / 4), 128, 0, s>>>(q, d, N, K, x, y, c0, c1, a0, a1);
    check("mv_q8p");
}
void mv_q8p(const int8_t* q, const uint16_t* d, int N, int K, const float* x, float* y, cudaStream_t s) {
    mv_q8p_conv(q, d, N, K, x, y, MvConv{}, MvConv{}, s);
}
void decode_q8p_f16(const int8_t* q, const uint16_t* d, size_t n, uint16_t* out, cudaStream_t s) {
    if (!n) return;
    decode_q8p_f16_kernel<<<grid(n), kBlk, 0, s>>>(q, d, n, out);
    check("decode_q8p_f16");
}

void mv_f16(const uint16_t* W, int N, int K, const float* x, float* y, cudaStream_t s) {
    if (N <= 0) return;
    mv_f16_kernel<4><<<(unsigned) ((N + 3) / 4), 128, 0, s>>>(W, N, K, x, y);
    check("mv_f16");
}

void route_gather(const int* top, const float* w, const uint8_t* const* tab, const float* sg_t, const float* su_t,
                  const float* sd_t, int S, int K, const uint8_t** blob, int* tok, int* inv, float* sg, float* su,
                  float* wt, cudaStream_t s) {
    if (S <= 0) return;
    if (S > 1024) {
        std::fprintf(stderr, "ik2::k::route_gather: %d slots\n", S);
        std::abort();
    }
    route_gather_kernel<<<1, (unsigned) ((S + 31) / 32 * 32), 0, s>>>(top, w, tab, sg_t, su_t, sd_t, S, K, blob, tok, inv,
                                                                       sg, su, wt);
    check("route_gather");
}
void route_token(const float* logits, const float* bias, int E, int K, float scale, const uint8_t* const* tab,
                 const float* sg_t, const float* su_t, const float* sd_t, int* top, float* w, const uint8_t** blob,
                 int* tok, int* inv, float* sg, float* su, float* wt, cudaStream_t s, const float* x, int width,
                 uint16_t* x_limbs, const uint8_t* resid, int tail_n, const uint8_t* cheap) {
    if (!cheap) cheap = resid;
    if (E > 1024 || K > E) {   // (more experts than a block's threads: the two kernels)
        if (x_limbs) to_f16_limbs(x, (size_t) width, x_limbs, s);
        route(logits, bias, 1, E, K, scale, top, w, s, resid, tail_n, cheap);
        route_gather(top, w, tab, sg_t, su_t, sd_t, K, K, blob, tok, inv, sg, su, wt, s);
        return;
    }
    if ((tail_n > 0) != (resid != nullptr)) tail_n = 0;
    const unsigned nt = (unsigned) ((E + 31) / 32 * 32);
    const unsigned blocks = 1 + (x_limbs ? (width + nt - 1) / nt : 0);
    route_token_kernel<<<blocks, nt, (size_t) (E + nt / 32 + K + 1 + K) * sizeof(float), s>>>(
        logits, bias, E, K, scale, tab, sg_t, su_t, sd_t, top, w, blob, tok, inv, sg, su, wt, x, width, x_limbs, resid,
        tail_n, cheap);
    check("route_token");
}

void prep_qkv_r_f16_at(float* q, const float* q_clip, const float* k_in, uint16_t* kc, const float* v_in, uint16_t* vc,
                       float* r, const float* r_clip, int H, int KV, int D, int d_rel, float qk_clip, float rel_clip,
                       float eps, const int* pos, bool log_scale, float alpha, float n_floor, int kv_cap,
                       uint16_t* q16, cudaStream_t s, const uint16_t* sink_w, const float* sink_x, int sink_k,
                       float* sink_y) {
    prep_qkv_r_impl_kernel<uint16_t><<<(unsigned) (2 * H + 2 * KV + (sink_w ? H : 0)), 32, 0, s>>>(
        q, q_clip, k_in, kc, v_in, vc, r, r_clip, 1, H, KV, D, d_rel, qk_clip, rel_clip, eps, log_scale ? pos : nullptr,
        alpha, n_floor, 0, kv_cap, 1.0f, 1.0f, pos, q16, sink_w, sink_x, sink_k, sink_y);
    check("prep_qkv_r_f16_at");
}
void prep_qkv_r_fp8_at(float* q, const float* q_clip, const float* k_in, uint8_t* kc, const float* v_in, uint8_t* vc,
                       float* r, const float* r_clip, int H, int KV, int D, int d_rel, float qk_clip, float rel_clip,
                       float eps, const int* pos, bool log_scale, float alpha, float n_floor, int kv_cap,
                       float k_scale, float v_scale, uint16_t* q16, cudaStream_t s, const uint16_t* sink_w,
                       const float* sink_x, int sink_k, float* sink_y) {
    prep_qkv_r_impl_kernel<uint8_t><<<(unsigned) (2 * H + 2 * KV + (sink_w ? H : 0)), 32, 0, s>>>(
        q, q_clip, k_in, kc, v_in, vc, r, r_clip, 1, H, KV, D, d_rel, qk_clip, rel_clip, eps, log_scale ? pos : nullptr,
        alpha, n_floor, 0, kv_cap, k_scale, v_scale, pos, q16, sink_w, sink_x, sink_k, sink_y);
    check("prep_qkv_r_fp8_at");
}

void attn_decode_f16_at(const float* q, const float* r, const float* sink, const uint16_t* kc, const uint16_t* vc,
                        int kv_cap, int H, int Hkv, const int* pos, int P, float qk_scale, const float* proj,
                        int d_rel, int extent, int window, float* scratch, float* out, cudaStream_t s) {
    attn_split_launch<uint16_t>(q, r, kc, vc, kv_cap, H, Hkv, 0, 0, 0, qk_scale, proj, d_rel, extent, window, scratch,
                                pos, P, 1, s);
    check("attn_decode_f16_at (split)");
    attn_combine_kernel<<<dim3(H, 1), 128, 0, s>>>(sink, scratch, H, P, 1.0f, out);
    check("attn_decode_f16_at (combine)");
}
void attn_decode_fp8_at(const float* q, const float* r, const float* sink, const uint8_t* kc, const uint8_t* vc,
                        int kv_cap, int H, int Hkv, const int* pos, int P, float qk_scale, float v_inv_scale,
                        const float* proj, int d_rel, int extent, int window, float* scratch, float* out,
                        cudaStream_t s) {
    attn_split_launch<uint8_t>(q, r, kc, vc, kv_cap, H, Hkv, 0, 0, 0, qk_scale, proj, d_rel, extent, window, scratch,
                               pos, P, 1, s);
    check("attn_decode_fp8_at (split)");
    attn_combine_kernel<<<dim3(H, 1), 128, 0, s>>>(sink, scratch, H, P, v_inv_scale, out);
    check("attn_decode_fp8_at (combine)");
}

int attn_decode_mma_blocks(int Hkv) {
    int dev = 0, n_sm = 0, occ16 = 0, occ8 = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, dev);
    if (arch_class() == 70)   // (Volta's kernel: two blocks an SM's worth of splits - fewer partials; 8K deep 63 -> 54 us)
        return std::max(1, n_sm * 2 / std::max(1, Hkv));
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ16, attn_decode_mma_kernel<uint16_t>, kWaNW * 32, 0);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ8, attn_decode_mma_kernel<uint8_t>, kWaNW * 32, 0);
    check("attn_decode_mma (occupancy)");
    return std::max(1, n_sm * std::min(occ16, occ8) / std::max(1, Hkv));
}
size_t attn_decode_mma_scratch(int H, int n_split) { return (size_t) n_split * kWaNW * H * (kFaD + 2); }
template <class KV>
void attn_decode_mma_impl(const uint16_t* q16, const float* r, const float* sink, const KV* kc, const KV* vc, int kv_cap,
                          int H, int Hkv, const int* pos, int qpos, int n_split, float qk_scale, float v_inv,
                          const float* proj, int d_rel, int extent, int window, float* scratch, float* out,
                          const float* gate, uint16_t* out16, cudaStream_t s) {
    if (H % Hkv || H / Hkv > 8 || n_split < 1 || (kv_cap > 0 && kv_cap < 16)) {
        std::fprintf(stderr, "ik2::k::attn_decode_mma: %d heads on %d, %d splits, a cache of %d\n", H, Hkv, n_split,
                     kv_cap);
        std::abort();
    }
    float* o_part = scratch;
    float2* ml_part = (float2*) (o_part + (size_t) n_split * kWaNW * H * kFaD);
    const bool rel4 = d_rel % 4 == 0 && (((uintptr_t) r | (uintptr_t) proj) & 15) == 0;
    // (IK2_AT2=1: the plain warp-dot kernel, for the geometries it is written for - D 128, d_rel 16, R <= 4.  It is
    //  FFMA and shuffles, so the arch does not matter, and it writes the m16n8k16 kernel's partials, whose combine
    //  merges them.  Else, and by default, the emulated mma - attn_decode_v70_kernel on Volta and older.)
    static const bool at2 = getenv("IK2_AT2") && std::atoi(getenv("IK2_AT2")) != 0;
    const int R = H / Hkv;
    const bool at2_ok = at2 && R >= 1 && R <= 4 && d_rel == kAt2DRel;
    const dim3 grid_at2((unsigned) Hkv, (unsigned) n_split);
    if (at2_ok) {
        switch (R) {
            case 1:
                attn_decode_at2_kernel<KV, 1><<<grid_at2, kWaNW * 32, 0, s>>>(
                    q16, kc, vc, kv_cap, H, Hkv, pos, qpos, qk_scale, r, proj, extent, window, n_split, o_part, ml_part);
                break;
            case 2:
                attn_decode_at2_kernel<KV, 2><<<grid_at2, kWaNW * 32, 0, s>>>(
                    q16, kc, vc, kv_cap, H, Hkv, pos, qpos, qk_scale, r, proj, extent, window, n_split, o_part, ml_part);
                break;
            case 3:
                attn_decode_at2_kernel<KV, 3><<<grid_at2, kWaNW * 32, 0, s>>>(
                    q16, kc, vc, kv_cap, H, Hkv, pos, qpos, qk_scale, r, proj, extent, window, n_split, o_part, ml_part);
                break;
            default:
                attn_decode_at2_kernel<KV, 4><<<grid_at2, kWaNW * 32, 0, s>>>(
                    q16, kc, vc, kv_cap, H, Hkv, pos, qpos, qk_scale, r, proj, extent, window, n_split, o_part, ml_part);
                break;
        }
    } else if (arch_class() == 70)   // (Volta and older: mma.m8n8k4, the same partials)
        attn_decode_v70_kernel<KV><<<dim3((unsigned) Hkv, (unsigned) n_split), kWaNW * 32, 0, s>>>(
            q16, kc, vc, kv_cap, H, Hkv, pos, qpos, qk_scale, r, proj, d_rel, rel4, extent, window, n_split, o_part,
            ml_part);
    else
    attn_decode_mma_kernel<KV><<<dim3((unsigned) Hkv, (unsigned) n_split), kWaNW * 32, 0, s>>>(
        q16, kc, vc, kv_cap, H, Hkv, pos, qpos, qk_scale, r, proj, d_rel, rel4, extent, window, n_split, o_part,
        ml_part);
    check("attn_decode_mma");
    if (at2_ok)   // (the warp-dot kernel keeps V in its true units - no 2^-8 to undo, so no 256)
        attn_decode_mma_combine_kernel<<<(unsigned) H, kFaD, (size_t) (kFaD + n_split * kWaNW) * sizeof(float), s>>>(
            o_part, ml_part, n_split, H, sink, v_inv, pos, qpos, window, gate, out, out16);
    else if (arch_class() == 70)
        attn_decode_v70_combine_kernel<<<(unsigned) H, kFaD, (size_t) (kFaD + n_split * kWaNW) * sizeof(float), s>>>(
            o_part, ml_part, n_split, H, sink, v_inv * (sizeof(KV) == 1 ? 256.0f : 1.0f), pos, qpos, window, gate, out,
            out16);   // (FP8: its V as FP16 times 2^-8)
    else
    attn_decode_mma_combine_kernel<<<(unsigned) H, kFaD, (size_t) (kFaD + n_split * kWaNW) * sizeof(float), s>>>(
        o_part, ml_part, n_split, H, sink, v_inv, pos, qpos, window, gate, out, out16);
    check("attn_decode_mma (combine)");
}
void attn_decode_mma_f16(const uint16_t* q16, const float* r, const float* sink, const uint16_t* kc, const uint16_t* vc,
                         int kv_cap, int H, int Hkv, const int* pos, int qpos, int n_split, float qk_scale,
                         const float* proj, int d_rel, int extent, int window, float* scratch, float* out,
                         const float* gate, uint16_t* out16, cudaStream_t s) {
    attn_decode_mma_impl(q16, r, sink, kc, vc, kv_cap, H, Hkv, pos, qpos, n_split, qk_scale, 1.0f, proj, d_rel, extent,
                         window, scratch, out, gate, out16, s);
}
void attn_decode_mma_fp8(const uint16_t* q16, const float* r, const float* sink, const uint8_t* kc, const uint8_t* vc,
                         int kv_cap, int H, int Hkv, const int* pos, int qpos, int n_split, float qk_scale,
                         float v_inv_scale, const float* proj, int d_rel, int extent, int window, float* scratch,
                         float* out, const float* gate, uint16_t* out16, cudaStream_t s) {
    attn_decode_mma_impl(q16, r, sink, kc, vc, kv_cap, H, Hkv, pos, qpos, n_split, qk_scale, v_inv_scale, proj, d_rel,
                         extent, window, scratch, out, gate, out16, s);
}

void unpack_kv_fp8_to_f16(const uint8_t* kc, const uint8_t* vc, int kv_cap, int k0, int nk, int KD,
                          float k_inv_scale, float v_inv_scale, uint16_t* k_out16, uint16_t* v_out16,
                          cudaStream_t s) {
    if (nk <= 0 || KD <= 0) return;
    if ((KD & 3) == 0 && (!k_out16 || ((((uintptr_t) kc & 3) == 0) && (((uintptr_t) k_out16 & 7) == 0))) &&
        (!v_out16 || ((((uintptr_t) vc & 3) == 0) && (((uintptr_t) v_out16 & 7) == 0)))) {
        const int kd4 = KD >> 2;
        const int bx = std::min(256, kd4);
        const dim3 g((unsigned) ((kd4 + bx - 1) / bx), (unsigned) std::min(nk, 65535));
        unpack_kv_fp8_to_f16_vec4_kernel<<<g, (unsigned) bx, 0, s>>>(kc, vc, kv_cap, k0, nk, KD, k_inv_scale,
                                                                     v_inv_scale, k_out16, v_out16);
        check("unpack_kv_fp8_to_f16");
        return;
    }
    const size_t total = (size_t) nk * KD;
    const unsigned blocks = (unsigned) std::min<size_t>((total + kBlk - 1) / kBlk, 65535u);
    unpack_kv_fp8_to_f16_kernel<<<blocks, kBlk, 0, s>>>(kc, vc, kv_cap, k0, nk, KD, k_inv_scale, v_inv_scale, k_out16,
                                                        v_out16);
    check("unpack_kv_fp8_to_f16");
}

void decode_f16(int type, const uint8_t* blocks, size_t n, uint16_t* out, cudaStream_t s) {
    if (!n) return;
    if (type == kNVFP4 && n % 16 == 0 && (((uintptr_t) blocks & 3) == 0) && (((uintptr_t) out & 15) == 0)) {
        decode_f16_nvfp4_kernel<<<grid(n / 16), kBlk, 0, s>>>(blocks, n / 16, out);
        check("decode_f16_nvfp4");
        return;
    }
    if (type == kQ8_0 && n % 32 == 0) {
        decode_f16_q8_kernel<<<grid(n / 32, kBlk / 8), kBlk, 0, s>>>(blocks, n / 32, out);
        check("decode_f16_q8");
        return;
    }
    if ((type == kIQ3_XXS || type == kIQ4_XS) && n % 256 == 0 && (((uintptr_t) out & 3) == 0) &&
        (((uintptr_t) blocks & (type == kIQ4_XS ? 3 : 1)) == 0)) {
        decode_f16_iq_kernel<<<grid(n / 32), kBlk, 0, s>>>(type, blocks, n / 32, out);
        check("decode_f16_iq");
        return;
    }
    if ((type == kQ5_K || type == kQ6_K) && n % 256 == 0) {
        decode_f16_k_kernel<<<grid(n / 256, kBlk / 32), kBlk, 0, s>>>(type, blocks, n / 256, out);
        check("decode_f16_k");
        return;
    }
    if (sub32_type(type) && n % 32 == 0) {
        decode_f16_sub32_kernel<<<grid(n / 32), kBlk, 0, s>>>(type, blocks, n / 32, out);
        check("decode_f16_sub32");
        return;
    }
    decode_f16_kernel<<<grid(n), kBlk, 0, s>>>(type, blocks, n, out);
    check("decode_f16");
}
void decode_f32(int type, const uint8_t* blocks, size_t n, float* out, cudaStream_t s) {
    if (!n) return;
    decode_f32_kernel<<<grid(n), kBlk, 0, s>>>(type, blocks, n, out);
    check("decode_f32");
}
void decode_host(int type, const uint8_t* blocks, size_t n, float* out) {
    for (size_t i = 0; i < n; ++i) out[i] = decode_value(type, blocks, i);
}


void q8_tile(const int8_t* q, const uint16_t* d, int N, int K, const uint16_t* x, int T, float* y, int ldy,
             cudaStream_t s) {
    need_class(75, "q8_tile");
    q8_mma_tile<4><<<dim3((N + 15) / 16, (T + 7) / 8), 128, 0, s>>>(q, d, N, K, x, T, y, ldy);
    check("q8_mma_tile");
}


// ---- the block path's launchers

template <class KV, int NT>
static void attn_block_launch(const uint16_t* q16, const float* r, int r_ld, const float* sink, const KV* kc,
                              const KV* vc, int kv_cap, int H, int Hkv, const int* pos, int T, int n_split,
                              float qk_scale, float v_inv, const float* proj, int d_rel, int extent, int window,
                              float* scratch, float* out, const float* gate, int gate_ld, uint16_t* out16,
                              cudaStream_t s) {
    float* o_part = scratch;
    float2* ml_part = (float2*) (o_part + (size_t) n_split * kWaNW * T * H * kFaD);
    const bool rel4 = d_rel % 4 == 0 && r_ld % 4 == 0 && (((uintptr_t) r | (uintptr_t) proj) & 15) == 0;
    attn_block_mma_kernel<KV, NT><<<dim3((unsigned) Hkv, (unsigned) n_split), kWaNW * 32, 0, s>>>(
        q16, kc, vc, kv_cap, H, Hkv, pos, T, qk_scale, r, r_ld, proj, d_rel, rel4, extent, window, n_split, o_part,
        ml_part);
    check("attn_block_mma");
    attn_block_combine_kernel<<<dim3((unsigned) H, (unsigned) T), kFaD,
                                (size_t) (kFaD + n_split * kWaNW) * sizeof(float), s>>>(
        o_part, ml_part, n_split, H, T, sink, v_inv, pos, window, gate, gate_ld, out, out16);
    check("attn_block_mma (combine)");
}
template <class KV>
static void attn_block_impl(const uint16_t* q16, const float* r, int r_ld, const float* sink, const KV* kc,
                            const KV* vc, int kv_cap, int H, int Hkv, const int* pos, int T, int n_split,
                            float qk_scale, float v_inv, const float* proj, int d_rel, int extent, int window,
                            float* scratch, float* out, const float* gate, int gate_ld, uint16_t* out16,
                            cudaStream_t s) {
    need_class(75, "attn_block");
    const int R = H / Hkv, NC = T * R;
    if (H % Hkv || T < 1 || NC > 24 || n_split < 1 || (kv_cap > 0 && kv_cap < 16 + T)) {
        std::fprintf(stderr, "ik2::k::attn_block: %d heads on %d, %d tokens, %d splits, a cache of %d\n", H, Hkv, T,
                     n_split, kv_cap);
        std::abort();
    }
    if (NC <= 8)
        attn_block_launch<KV, 1>(q16, r, r_ld, sink, kc, vc, kv_cap, H, Hkv, pos, T, n_split, qk_scale, v_inv, proj,
                                 d_rel, extent, window, scratch, out, gate, gate_ld, out16, s);
    else if (NC <= 16)
        attn_block_launch<KV, 2>(q16, r, r_ld, sink, kc, vc, kv_cap, H, Hkv, pos, T, n_split, qk_scale, v_inv, proj,
                                 d_rel, extent, window, scratch, out, gate, gate_ld, out16, s);
    else
        attn_block_launch<KV, 3>(q16, r, r_ld, sink, kc, vc, kv_cap, H, Hkv, pos, T, n_split, qk_scale, v_inv, proj,
                                 d_rel, extent, window, scratch, out, gate, gate_ld, out16, s);
}
void attn_block_f16(const uint16_t* q16, const float* r, int r_ld, const float* sink, const uint16_t* kc,
                    const uint16_t* vc, int kv_cap, int H, int Hkv, const int* pos, int T, int n_split, float qk_scale,
                    const float* proj, int d_rel, int extent, int window, float* scratch, float* out,
                    const float* gate, int gate_ld, uint16_t* out16, cudaStream_t s) {
    attn_block_impl<uint16_t>(q16, r, r_ld, sink, kc, vc, kv_cap, H, Hkv, pos, T, n_split, qk_scale, 1.0f, proj,
                              d_rel, extent, window, scratch, out, gate, gate_ld, out16, s);
}
void attn_block_fp8(const uint16_t* q16, const float* r, int r_ld, const float* sink, const uint8_t* kc,
                    const uint8_t* vc, int kv_cap, int H, int Hkv, const int* pos, int T, int n_split, float qk_scale,
                    float v_inv_scale, const float* proj, int d_rel, int extent, int window, float* scratch,
                    float* out, const float* gate, int gate_ld, uint16_t* out16, cudaStream_t s) {
    attn_block_impl<uint8_t>(q16, r, r_ld, sink, kc, vc, kv_cap, H, Hkv, pos, T, n_split, qk_scale, v_inv_scale,
                             proj, d_rel, extent, window, scratch, out, gate, gate_ld, out16, s);
}
size_t attn_block_scratch(int H, int T, int n_split) { return (size_t) n_split * kWaNW * T * H * (kFaD + 2); }

void conv_block(const float* x, int x_ld, float* hist, const float* w, const float* dyn, int d_ld, int heads, int T,
                int C, const float* res, int res_ld, float* y, int y_ld, float* rec_old, float* rec_x,
                cudaStream_t s) {
    if (T <= 0) return;
    conv_block_kernel<<<(unsigned) ((C + 127) / 128), 128, 0, s>>>(x, x_ld, hist, w, dyn, d_ld, heads > 0 ? heads : 1,
                                                                   T, C, res, res_ld, y, y_ld, rec_old, rec_x);
    check("conv_block");
}
void rollback_block(const ConvRec* recs, int n_recs, int n, cudaStream_t s) {
    if (n_recs <= 0) return;
    rollback_block_kernel<<<dim3(8, (unsigned) n_recs), 256, 0, s>>>(recs, n);
    check("rollback_block");
}
void mv_f16_rows(const uint16_t* W, int N, int K, const float* x, int x_ld, int T, float* y, int y_ld,
                 cudaStream_t s) {
    if (N <= 0 || T <= 0) return;
    mv_f16_rows_kernel<4><<<dim3((unsigned) ((N + 3) / 4), (unsigned) T), 128, 0, s>>>(W, N, K, x, x_ld, y, y_ld);
    check("mv_f16_rows");
}
void f16_limbs_rows(const float* x, int T, int C, uint16_t* out, cudaStream_t s) {
    if (T <= 0) return;
    f16_limbs_rows_kernel<<<(unsigned) ((T * C + 255) / 256), 256, 0, s>>>(x, T, C, out);
    check("f16_limbs_rows");
}
void group_route(const int* top, const float* w, int S, int K, const uint8_t* const* tab, const float* sg_t,
                 const float* su_t, const float* sd_t, const uint8_t** blob, int* n, int* tok, int* row, float* sg,
                 float* su, float* wt, int* inv, cudaStream_t s) {
    if (S <= 0 || S > 64) {
        std::fprintf(stderr, "ik2::k::group_route: %d slots (1 .. 64)\n", S);
        std::abort();
    }
    group_route_kernel<<<1, 64, 0, s>>>(top, w, S, K, tab, sg_t, su_t, sd_t, blob, n, tok, row, sg, su, wt, inv);
    check("group_route");
}
void experts_block_gu(const uint8_t* const* blob, const int* n, const int* tok, const int* row, int G, int T,
                      size_t off_up, int C, int F, const uint16_t* limbs, const float* sg, const float* su, float gcap,
                      float ucap, uint16_t* h, cudaStream_t s) {
    if (G <= 0) return;
    need_class(75, "experts_block_gu");
    const dim3 g((unsigned) (F / 8), (unsigned) G);
    if (T <= 4) experts_block_gu_kernel<8, 1><<<g, 256, 0, s>>>(blob, n, tok, row, off_up, C, F, limbs, sg, su, gcap, ucap, h);
    else experts_block_gu_kernel<8, 2><<<g, 256, 0, s>>>(blob, n, tok, row, off_up, C, F, limbs, sg, su, gcap, ucap, h);
    check("experts_block_gu");
}
void experts_block_down(const uint8_t* const* blob, const int* n, const int* row, int G, size_t off_down, int C,
                        int F, const uint16_t* h, float* y, cudaStream_t s) {
    if (G <= 0) return;
    need_class(75, "experts_block_down");
    experts_block_down_kernel<4><<<dim3((unsigned) (C / 16), (unsigned) G), 128, 0, s>>>(blob, n, row, off_down, C, F,
                                                                                         h, y);
    check("experts_block_down");
}
void prep_qkv_r_fp8_block(float* q, int q_ld, const float* q_clip, const float* k_in, uint8_t* kc, const float* v_in,
                          uint8_t* vc, float* r, int r_ld, const float* r_clip, int T, int H, int KV, int D, int d_rel,
                          float qk_clip, float rel_clip, float eps, const int* pos, bool log_scale, float alpha,
                          float n_floor, int kv_cap, float k_scale, float v_scale, uint16_t* q16, cudaStream_t s,
                          const uint16_t* sink_w, const float* sink_x, int sink_k, float* sink_y) {
    prep_qkv_r_impl_kernel<uint8_t><<<(unsigned) (T * (2 * H + 2 * KV) + (sink_w ? T * H : 0)), 32, 0, s>>>(
        q, q_clip, k_in, kc, v_in, vc, r, r_clip, T, H, KV, D, d_rel, qk_clip, rel_clip, eps, log_scale ? pos : nullptr,
        alpha, n_floor, 0, kv_cap, k_scale, v_scale, pos, q16, sink_w, sink_x, sink_k, sink_y, q_ld, r_ld);
    check("prep_qkv_r_fp8_block");
}
void prep_qkv_r_f16_block(float* q, int q_ld, const float* q_clip, const float* k_in, uint16_t* kc, const float* v_in,
                          uint16_t* vc, float* r, int r_ld, const float* r_clip, int T, int H, int KV, int D, int d_rel,
                          float qk_clip, float rel_clip, float eps, const int* pos, bool log_scale, float alpha,
                          float n_floor, int kv_cap, uint16_t* q16, cudaStream_t s, const uint16_t* sink_w,
                          const float* sink_x, int sink_k, float* sink_y) {
    prep_qkv_r_impl_kernel<uint16_t><<<(unsigned) (T * (2 * H + 2 * KV) + (sink_w ? T * H : 0)), 32, 0, s>>>(
        q, q_clip, k_in, kc, v_in, vc, r, r_clip, T, H, KV, D, d_rel, qk_clip, rel_clip, eps, log_scale ? pos : nullptr,
        alpha, n_floor, 0, kv_cap, 1.0f, 1.0f, pos, q16, sink_w, sink_x, sink_k, sink_y, q_ld, r_ld);
    check("prep_qkv_r_f16_block");
}
void attn_res_jobs_block(const ResStates& states, int n, const float* q, int nq, int jobs, int T, int C, float eps,
                         float* out, cudaStream_t s) {
    launch_attn_res<false>(states, n, q, nq, T, C, eps, 0.0f, out, RmsOuts{}, s, jobs);
}

void route_rows(const float* logits, const float* bias, int T, int E, int K, float scale, int* top, float* w,
                cudaStream_t s, const uint8_t* resid, int tail_n, const uint8_t* cheap) {
    if (T <= 0) return;
    if (!cheap) cheap = resid;
    if (E > 1024 || K > E || K > kRouteMax) {
        route(logits, bias, T, E, K, scale, top, w, s, resid, tail_n, cheap);
        return;
    }
    if ((tail_n > 0) != (resid != nullptr)) tail_n = 0;
    const bool tail = tail_n > 0 && resid != nullptr;
    uint8_t* rank = nullptr;
    if (tail) {
        int* need = nullptr;
        tail_scratch(E, (size_t) T * K, &need, &rank, s);
    }
    const unsigned nt = (unsigned) ((E + 31) / 32 * 32);
    route_rows_kernel<<<(unsigned) T, nt, (size_t) (E + nt / 32 + K + 1 + K) * sizeof(float), s>>>(
        logits, bias, E, K, scale, top, w, rank);
    check("route_rows");
    if (tail) tail_pass(T, E, K, scale, top, w, resid, cheap, tail_n, s);
}
void experts_block_gu_q8(const uint8_t* const* blob, const int* n, const int* tok, const int* row, int G, int T,
                         size_t off_up, int C, int F, const uint16_t* limbs, const float* sg, const float* su,
                         float gcap, float ucap, uint16_t* h, cudaStream_t s) {
    if (G <= 0) return;
    need_class(75, "experts_block_gu_q8");
    const dim3 g((unsigned) (F / 8), (unsigned) G);
    if (T <= 4) experts_block_gu_q8_kernel<8, 1><<<g, 256, 0, s>>>(blob, n, tok, row, off_up, C, F, limbs, sg, su, gcap, ucap, h);
    else experts_block_gu_q8_kernel<8, 2><<<g, 256, 0, s>>>(blob, n, tok, row, off_up, C, F, limbs, sg, su, gcap, ucap, h);
    check("experts_block_gu_q8");
}
void experts_block_down_q8(const uint8_t* const* blob, const int* n, const int* row, int G, size_t off_down, int C,
                           int F, const uint16_t* h, float* y, cudaStream_t s) {
    if (G <= 0) return;
    need_class(75, "experts_block_down_q8");
    experts_block_down_q8_kernel<4><<<dim3((unsigned) (C / 16), (unsigned) G), 128, 0, s>>>(blob, n, row, off_down, C,
                                                                                            F, h, y);
    check("experts_block_down_q8");
}

void mv_q8p_cols(const int8_t* q, const uint16_t* d, int N, int K, const float* x, int x_ld, int T, float* y, int y_ld,
                 cudaStream_t s) {
    if (N <= 0 || T <= 0) return;
    if (K % 128 || ((uintptr_t) q & 3) || ((uintptr_t) x & 15) || (x_ld & 3) || T > 8) {
        std::fprintf(stderr, "ik2::k::mv_q8p_cols: K %d, x_ld %d, %d tokens, or q / x not aligned\n", K, x_ld, T);
        std::abort();
    }
    // (a warp's rows: more share each x load - the window's x is read once per R rows - fewer warps in flight)
    static const int rr = getenv("IK2_COLS_R") ? atoi(getenv("IK2_COLS_R")) : 0;
    const int R = rr == 2 || rr == 4 || rr == 8 ? rr : (T <= 2 ? 2 : 4);
    constexpr int WARPS = 4;
    const unsigned g = (unsigned) ((N + WARPS * R - 1) / (WARPS * R));
#define IK2_COLS(RR, TT) mv_q8p_cols_kernel<WARPS, RR, TT><<<g, WARPS * 32, 0, s>>>(q, d, N, K, x, x_ld, T, y, y_ld)
#define IK2_COLS_T(RR) \
    if (T <= 2) IK2_COLS(RR, 2); \
    else if (T <= 4) IK2_COLS(RR, 4); \
    else if (T <= 6) IK2_COLS(RR, 6); \
    else IK2_COLS(RR, 8)
    if (R == 2) { IK2_COLS_T(2); }
    else if (R == 4) { IK2_COLS_T(4); }
    else { IK2_COLS_T(8); }
#undef IK2_COLS_T
#undef IK2_COLS
    check("mv_q8p_cols");
}
void experts_gate_up_swiglu_mem(const uint8_t* const* blob, const int* n, const int* tok, const int* row, int G,
                                int ty_gate, int ty_up, size_t eb0, const float* x, int C, int F, const float* sg,
                                const float* su, float gcap, float ucap, uint16_t* h, cudaStream_t s) {
    if (G <= 0) return;
    constexpr int WARPS = 4, ROWS = 2;
    const dim3 g((unsigned) ((F + WARPS * ROWS - 1) / (WARPS * ROWS)), (unsigned) G);
    experts_gate_up_swiglu_mem_kernel<WARPS, ROWS><<<g, WARPS * 32, xp_floats(C) * 4, s>>>(
        blob, n, tok, row, ty_gate, ty_up, eb0, x, C, F, mv_row_bytes(ty_gate, C), mv_row_bytes(ty_up, C), sg, su,
        gcap, ucap, h);
    check("experts_gate_up_swiglu_mem");
}
void experts_down_mem(const uint8_t* const* blob, const int* n, const int* row, int G, int ty_down, size_t off_down,
                      const uint16_t* h, int C, int F, float* y, cudaStream_t s) {
    if (G <= 0) return;
    constexpr int WARPS = 4, ROWS = 2;
    const dim3 g((unsigned) ((C + WARPS * ROWS - 1) / (WARPS * ROWS)), (unsigned) G);
    experts_down_mem_kernel<WARPS, ROWS><<<g, WARPS * 32, xp_floats(F) * 4, s>>>(blob, n, row, ty_down, off_down, h, C,
                                                                                F, mv_row_bytes(ty_down, F), y);
    check("experts_down_mem");
}
bool experts_block_exact() { return experts_mma_split(true) == 8 && experts_mma_split(false) == 4; }

}  // namespace ik2::k

























