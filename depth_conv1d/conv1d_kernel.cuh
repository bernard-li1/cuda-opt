#include <cuda_runtime.h>
#include "../cuda_error.cuh"

const int MAX_K = 5;

template <const int BL, const int BD, const int TL, const int TD>
// each thread block calculates BL entries. each thread calculates TL entries. 
__global__ void 
// __launch_bounds__((BL * BD) / (TL * TD), 1)
// can use const __restrict__ to automatically use read-only data cache (texture memory)
// __restrict__ tells compiler that any data written to through that pointer is not read by any other pointer with restrict property -> prevents pointer alias checking
conv1d_kernel(const float* __restrict__ u, const float* __restrict__ filter,
                              const float* __restrict__ bias, float* __restrict__ out,
                              int B, int L, int D, int K) {
    __shared__ float blockL[BD * (BL + MAX_K - 1)];
    __shared__ float blockFilter[BD * MAX_K];
    __shared__ float blockBias[BD];
    int input_seqLen = BL + K - 1; // each block outputs BL elements, requiring tileLen input sequence
    
    // TODO (Part 2.2): Implement!
    int block_L_start = blockIdx.x * BL; 
    int block_D_start = blockIdx.y * BD;
    int b = blockIdx.z; // batch num.

    //Note: blockDim.x = BL / TL; blockDim.y = BD / TD
    // each thread computes subtile of TL x TD
    int thread_L_start = threadIdx.x * TL; // note these are relative to block.
    int thread_D_start = threadIdx.y * TD;
    int linear_tid = threadIdx.y * blockDim.x + threadIdx.x; 

    int filter_radius = K / 2; // K is odd
    const int num_threads = blockDim.x * blockDim.y;

    float sum[TL * TD] = {0.0f};

    // int input_L_start = block_L_start - filter_radius; // actual start

    // load bias and filter
    for (int i = linear_tid; i < BD; i += num_threads) {
        float val = 0.0f;
        int global_d = block_D_start + i;
        if (global_d < D) {
            val = bias[global_d];
        }
        blockBias[i] = val;
    }
    for (int i = linear_tid; i < BD * K; i += num_threads) {
        int f_d = i / K;
        int f_k = i % K;
        int global_d = block_D_start + f_d;
        float val = 0.0f;
        if (global_d < D) {
            val = filter[global_d * K + f_k];
        }
        blockFilter[i] = val;
    }

    // each thread loads (input_seqLen * BD) / num_threads entries. 
    for (int i = linear_tid; i < input_seqLen * BD; i += num_threads) {
        int d_in_block = i / input_seqLen;
        int l_in_block = i % input_seqLen;
        int global_d = block_D_start + d_in_block;
        int global_l = block_L_start - filter_radius + l_in_block;
        float val = 0.0f;
        if (global_l >= 0 && global_l < L && global_d < D) {
            val = u[b*D*L + global_d*L + global_l];
        }
        blockL[i] = val;
    }
    __syncthreads();

    //compute TL x TD 1D convolutions
    // unroll filter loop since K,TL,TD are small
#pragma unroll // increases register usage. already a lot of threads running, so not unrolling TL and TD loops which are already small. avoid register spilling. 
    for (int k=0; k<K; k++) {
        for (int i=0; i < TL; i++) {
            int l_in_block = thread_L_start + i + k;
// #pragma unroll
            for (int j=0; j < TD; j++) {
                int d_in_block = thread_D_start + j;
                sum[i * TD + j] += blockL[d_in_block * input_seqLen + l_in_block] * blockFilter[d_in_block * K + k];
            }
        }
    }

    // dont need another syncthreads here bc not loading in data again
    
    // write results and add bias
#pragma unroll // TD and TL are known small constants
    for (int j = 0; j < TD; j++) {
        int global_d = block_D_start + thread_D_start + j;
// #pragma unroll. commented out for same reasoning as above code comment
        for (int i=0; i < TL; i ++) {
            int global_l = block_L_start + thread_L_start + i;
            if (global_d < D && global_l < L) {
                out[b*D*L + global_d*L + global_l] = sum[i*TD + j] + blockBias[thread_D_start + j];
            }
        }
    }


}

inline void launch_kernel(const float* u, const float* filter,
                          const float* bias, float* out,
                          uint B, uint L, uint D, uint K) {
    // TODO (Part 2.2): Set execution configuration parameters
    // const int blockSize = 128;
    const uint BL = 32; 
    const uint BD = 32; 
    const uint TL = 4; 
    const uint TD = 2;
    dim3 blockDims(BL / TL, BD / TD); 
    // grid dim: chunk the seq length, with 1 block per channel and 1 block per batch
    dim3 gridDims(ceil((float)L / (float)BL), ceil((float)D / (float)BD), B);

    cudaFuncSetCacheConfig(conv1d_kernel<BL, BD, TL, TD>, cudaFuncCachePreferL1);
    conv1d_kernel<BL, BD, TL, TD><<<gridDims, blockDims>>>(u, filter, bias, out, B, L, D, K);
    cudaCheckError(cudaPeekAtLastError());
}