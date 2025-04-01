#ifndef KERNELS
#define KERNELS

#include <stdio.h>

// Kernel implementations of SGEMM (Single precision GEneral Matrix Multiply)
// Performs the operation C = α*(A@B)+β*C for matrices A, B, C and scalars α, β
// where A is MxK, B is KxN, and C is MxN

// -------------------------------------------------------------------------------------
// Sequential implementations

void sgemm_sequential(int M, int K, int N, float alpha, const float *A,
                      const float *B, float beta, float *C) {
    // TODO (Part 1.0): Implement!
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = alpha * sum + beta * C[i * N + j];
        }
    }
}

// -------------------------------------------------------------------------------------
// Kernel 1 implementation

__global__ void sgemm_naive(int M, int K, int N, float alpha, const float *A,
                            const float *B, float beta, float *C) {
    // TODO (Part 1.1): Implement!
    // Note to self:
    // threads in a warp (consecutive values of threadIdx.x) working in non-contiguous rows b/c when accessing C[r*N + c]. 
    // threads within same warp differ by 1 in the row index, but this is not contiguous in C accesses
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;

    if (r < M && c < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            sum += A[r * K + k] * B[k * N + c];
        }
        C[r * N + c] = alpha * sum + beta * C[r * N + c];
    }
}

// -------------------------------------------------------------------------------------
// Kernel 2 implementation

__global__ void sgemm_global_coalescing(int M, int K, int N, float alpha, const float *A,
                                       const float *B, float beta, float *C) {
    // TODO (Part 1.2): Implement!
    // Note to self:
    // threads in warp (consecutive values of threadIdx.x) working in contiguous col b/c when accessing C[r*N + c].
    // threads within same warp differ by 1 in the col index, which IS contiguous in C accesses
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;

    if (c < N && r < M) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            sum += A[r * K + k] * B[k * N + c];
            // some threads in warp are accessing same row of A (same r), which is contiguous/same elements. in the naive kernel, all threads in warp accessing diff rows.
        }
        C[r * N + c] = alpha * sum + beta * C[r * N + c];
    }
}

// -------------------------------------------------------------------------------------
// Kernel 3 implementation

template <const int BLOCKDIM>
__global__ void sgemm_shared_mem_cache(int M, int K, int N, float alpha, const float *A,
                                       const float *B, float beta, float *C) {
    __shared__ float blockA[BLOCKDIM * BLOCKDIM];
    __shared__ float blockB[BLOCKDIM * BLOCKDIM];

    // TODO (Part 1.3): Implement!
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    float sum = 0.0f;

    //assumes K is a multiple of BLOCKDIM. need to add boundary checks for r and c 
    for (int t = 0; t < K / BLOCKDIM; t++) {
        // each thread load one entry into shared mem for each input matrix
        // threadIdx -> idx of thread in block
        // blockA: at the row, get the rest of K in BLOCKDIM chunks. at (r, t*BLOCKDIM), load 
        blockA[threadIdx.y * BLOCKDIM + threadIdx.x] = A[r * K + t * BLOCKDIM + threadIdx.x]; // at row r, partition K into BLOCKDIM chunks (32 x K piece of A)
        // blockB: get to a specific row after the existing loaded BLOCKDIM chunks. then get the column val in that row.
        blockB[threadIdx.y * BLOCKDIM + threadIdx.x] = B[c + (t * BLOCKDIM + threadIdx.y) * N]; // at column c, partition K into BLOCKDIM chunks (K x 32 piece of B)

        __syncthreads();

        for (int k = 0; k < BLOCKDIM; k++) {
            sum += blockA[threadIdx.y * BLOCKDIM + k] * blockB[k * BLOCKDIM + threadIdx.x];
        }

        __syncthreads();
    }
    if (r < M && c < N) {
        C[r * N + c] = alpha * sum + beta * C[r * N + c];
    }
}

// -------------------------------------------------------------------------------------
// Kernel 4 implementation

template <const int BM, const int BN, const int BK, const int TM>
__global__ void __launch_bounds__(1024, 1)
sgemm_1D_thread_tiling(int M, int N, int K, float alpha, const float *A, 
                      const float *B, float beta, float *C) {
    __shared__ float blockA[BM * BK];
    __shared__ float blockB[BK * BN];

    // TODO (Part 1.4): Implement!
}

// -------------------------------------------------------------------------------------
// Kernel 5 implementation

template <const int BM, const int BN, const int BK, const int TM, const int TN>
__global__ void __launch_bounds__(1024, 1)
sgemm_2D_thread_tiling(int M, int N, int K, float alpha, const float *A,
                      const float *B, float beta, float *C) {
    __shared__ float blockA[BM * BK];
    __shared__ float blockB[BK * BN];

    // TODO (Part 1.5): Implement!
}

// -------------------------------------------------------------------------------------
// Kernel launcher

inline void launch_kernel(long kernel_num, int M, int K, int N, float alpha, 
                          const float *d_A, const float *d_B, float beta, float *d_C) {
    if(kernel_num == 1) {
        // TODO (Part 1.1): Set execution configuration parameters
        dim3 thr_per_blk(32,32);
        dim3 blk_in_grid(ceil((float)M / (float)thr_per_blk.x), ceil((float)N / (float)thr_per_blk.y)); // row, col
        
        sgemm_naive<<<blk_in_grid, thr_per_blk>>>(M, K, N, alpha, d_A, d_B, beta, d_C);
    } else if(kernel_num == 2) {
        // TODO (Part 1.2): Set execution configuration parameters
        dim3 thr_per_blk(32,32);
        dim3 blk_in_grid(ceil((float)N / (float)thr_per_blk.x), ceil((float)M / (float)thr_per_blk.y));

        sgemm_global_coalescing<<<blk_in_grid, thr_per_blk>>>(M, K, N, alpha, d_A, d_B, beta, d_C);
    } else if(kernel_num == 3) {
        const uint BLOCKDIM = 32;

        // TODO (Part 1.3): Set execution configuration parameters
        dim3 thr_per_blk(BLOCKDIM, BLOCKDIM);
        dim3 blk_in_grid(ceil((float)N / (float)thr_per_blk.x), ceil((float)M / (float)thr_per_blk.y));

        sgemm_shared_mem_cache<BLOCKDIM><<<blk_in_grid, thr_per_blk>>>(M, K, N, alpha, d_A, d_B, beta, d_C);
    } else if(kernel_num == 4) {
        const uint BM = 64;
        const uint BN = 64;
        const uint BK = 8;
        const uint TM = 8;

        // TODO (Part 1.4): Set execution configuration parameters
        dim3 blk_in_grid;
        dim3 thr_per_blk;

        sgemm_1D_thread_tiling<BM, BN, BK, TM><<<blk_in_grid, thr_per_blk>>>(M, N, K, alpha, d_A, d_B, beta, d_C);
    } else if(kernel_num == 5) {
        const uint BM = 128;
        const uint BN = 128;
        const uint BK = 8;
        const uint TM = 8;
        const uint TN = 8;

        // TODO (Part 1.5): Set execution configuration parameters
        dim3 blk_in_grid;
        dim3 thr_per_blk;

        sgemm_2D_thread_tiling<BM, BN, BK, TM, TN><<<blk_in_grid, thr_per_blk>>>(M, N, K, alpha, d_A, d_B, beta, d_C);
    } else {
        fprintf(stderr, "Error: %lu is not a valid kernel number.\n", kernel_num);
        exit(1);
    }
}

#endif // KERNELS