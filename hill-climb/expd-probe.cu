// STEP 0 probe, second cut: the expert read pattern, total bytes held constant, ILP swept.
//
// A lane owns a 16-value sub-block; four sub-blocks share a 36-byte block (4 ue4m3 scale bytes + 32 B of E2M1
// nibbles); a warp's 32 lanes therefore cover 8 consecutive blocks.  Each ILP unit is one block's three words
// (scale, two nibble words = the shipped shape) or the three uint4 of its enclosing 48-byte window (V1's shape).
// Bytes are identical across ILP levels: the grid stride absorbs the unroll.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::printf("CUDA %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e)); std::exit(1); } } while (0)

template <int ILP>
__global__ void narrow(const uint8_t* __restrict__ base, size_t nblk, float* sink) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int wid = blockIdx.x * (blockDim.x >> 5) + warp;
    const int nw = gridDim.x * (blockDim.x >> 5);
    const int sub = lane & 3;
    const size_t per = (size_t) nw * 32;   // blocks a warp-front covers in one step
    uint32_t acc = 0;
    for (size_t b0 = (size_t) (wid * 32 + lane); b0 + per * (ILP - 1) < nblk; b0 += per * ILP) {
        uint32_t v[ILP];
#pragma unroll
        for (int u = 0; u < ILP; ++u) {   // ILP independent blocks, issued before any is consumed
            const uint8_t* p = base + (b0 + (size_t) u * per) * 36;
            v[u] = __ldg((const uint32_t*) p) ^ __ldg((const uint32_t*) (p + 4 + sub * 8)) ^
                   __ldg((const uint32_t*) (p + 8 + sub * 8));
        }
#pragma unroll
        for (int u = 0; u < ILP; ++u) acc += v[u] & 0xffu;
    }
    if (acc == 0xdeadbeefu) sink[wid & 63] = (float) acc;
}

template <int ILP>
__global__ void wide(const uint8_t* __restrict__ base, size_t nblk, float* sink) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int wid = blockIdx.x * (blockDim.x >> 5) + warp;
    const int nw = gridDim.x * (blockDim.x >> 5);
    const size_t per = (size_t) nw * 32;
    uint32_t acc = 0;
    for (size_t b0 = (size_t) (wid * 32 + lane); b0 + per * (ILP - 1) < nblk; b0 += per * ILP) {
        uint4 v[ILP];
#pragma unroll
        for (int u = 0; u < ILP; ++u) {
            const uintptr_t q = ((uintptr_t) (base + (b0 + (size_t) u * per) * 36)) & ~(uintptr_t) 15;
            const uint4* p = (const uint4*) q;
            v[u] = __ldg(p);
            v[u].x ^= __ldg(p + 1).x ^ __ldg(p + 2).x;   // the 48 B window that encloses the block
        }
#pragma unroll
        for (int u = 0; u < ILP; ++u) acc += v[u].x & 0xffu;
    }
    if (acc == 0xdeadbeefu) sink[wid & 63] = (float) acc;
}

// reference: a dense coalesced stream at the same occupancy - what this many warps can do at all
__global__ void stream_ref(const float4* __restrict__ p, size_t n4, float* sink) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t s = (size_t) gridDim.x * blockDim.x;
    float4 a = make_float4(0, 0, 0, 0);
    for (size_t k = i; k < n4; k += s) { const float4 v = __ldg(p + k); a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w; }
    if (a.x + a.y + a.z + a.w == 1e30f) sink[i & 63] = a.x;
}

int main(int argc, char** argv) {
    cudaDeviceProp pr{};
    CK(cudaGetDeviceProperties(&pr, 0));
    const size_t MB = argc > 1 ? (size_t) atoi(argv[1]) : 512;
    const size_t nblk = (MB << 20) / 36;
    uint8_t* d = nullptr;
    CK(cudaMalloc(&d, nblk * 36));
    CK(cudaMemset(d, 0xa5, nblk * 36));
    float* sink = nullptr;
    CK(cudaMalloc(&sink, 64 * sizeof(float)));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    const int threads = 128;

    // dense reference
    for (int wpb : {4, 1}) {
        for (int blocks : {9, 2}) {
            const int grid = pr.multiProcessorCount * blocks;
            CK(cudaDeviceSynchronize()); CK(cudaEventRecord(e0));
            for (int r = 0; r < 3; ++r) stream_ref<<<grid, 128>>>((const float4*) d, nblk * 36 / 16, sink);
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
            std::printf("stream  warps/SM %-3d  %8.3f ms  %7.1f GB/s\n", blocks * wpb, ms / 3,
                        (double) (nblk * 36) / (ms / 3 * 1e6));
        }
    }
    std::printf("\n%-7s %-9s %-4s %9s %9s %8s %9s\n", "shape", "warps/SM", "ilp", "ms", "GB/s req", "GB/s peak", "traffic GB/s");
    std::printf("%-7s %-9s %-4s %9s %9s %8s %9s\n", "", "", "", "", "(36B/blk)", "", "(48B/blk wide)");
    for (int blocks : {9, 2}) {
        const int grid = pr.multiProcessorCount * blocks;
        for (int ilp = 1; ilp <= 8; ilp *= 2) {
            float ms;
            CK(cudaDeviceSynchronize());
            switch (ilp) {
                case 1: narrow<1><<<grid, threads>>>(d, nblk, sink); break;
                case 2: narrow<2><<<grid, threads>>>(d, nblk, sink); break;
                case 4: narrow<4><<<grid, threads>>>(d, nblk, sink); break;
                default: narrow<8><<<grid, threads>>>(d, nblk, sink); break;
            }
            CK(cudaDeviceSynchronize()); CK(cudaEventRecord(e0));
            for (int r = 0; r < 3; ++r) {
                switch (ilp) {
                    case 1: narrow<1><<<grid, threads>>>(d, nblk, sink); break;
                    case 2: narrow<2><<<grid, threads>>>(d, nblk, sink); break;
                    case 4: narrow<4><<<grid, threads>>>(d, nblk, sink); break;
                    default: narrow<8><<<grid, threads>>>(d, nblk, sink); break;
                }
            }
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            CK(cudaEventElapsedTime(&ms, e0, e1)); ms /= 3;
            std::printf("%-7s %-9d %-4d %9.3f %9.1f %7.1f%% %9.1f\n", "narrow", blocks * 4, ilp, ms,
                        (double) (nblk * 36) / (ms * 1e6), (double) (nblk * 36) / (ms * 1e6) / 4.48,
                        (double) (nblk * 36) / (ms * 1e6));
        }
        for (int ilp = 1; ilp <= 4; ilp *= 2) {
            float ms;
            CK(cudaDeviceSynchronize());
            if (ilp == 1) wide<1><<<grid, threads>>>(d, nblk, sink);
            else if (ilp == 2) wide<2><<<grid, threads>>>(d, nblk, sink);
            else wide<4><<<grid, threads>>>(d, nblk, sink);
            CK(cudaDeviceSynchronize()); CK(cudaEventRecord(e0));
            for (int r = 0; r < 3; ++r) {
                if (ilp == 1) wide<1><<<grid, threads>>>(d, nblk, sink);
                else if (ilp == 2) wide<2><<<grid, threads>>>(d, nblk, sink);
                else wide<4><<<grid, threads>>>(d, nblk, sink);
            }
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            CK(cudaEventElapsedTime(&ms, e0, e1)); ms /= 3;
            std::printf("%-7s %-9d %-4d %9.3f %9.1f %7.1f%% %9.1f\n", "wide", blocks * 4, ilp, ms,
                        (double) (nblk * 36) / (ms * 1e6), (double) (nblk * 36) / (ms * 1e6) / 4.48,
                        (double) (nblk * 48) / (ms * 1e6));
        }
    }
    CK(cudaFree(d)); CK(cudaFree(sink));
    return 0;
}
