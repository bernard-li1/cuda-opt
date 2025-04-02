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
    __shared__ float blockA[BLOCKDIM * BLOCKDIM]; // BLOCKDIM == 32
    __shared__ float blockB[BLOCKDIM * BLOCKDIM];

    // TODO (Part 1.3): Implement!
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    float sum = 0.0f;

    //CANNOT assume K is a multiple of BLOCKDIM
    for (int t = 0; t < ceil((float)K / (float)BLOCKDIM); t++) {
        // each thread load one entry into shared mem for each input matrix
        // threadIdx -> idx of thread in block
        // blockA: at the row, get the rest of K in BLOCKDIM chunks. at (r, t*BLOCKDIM), load 
        if (r < M && t * BLOCKDIM + threadIdx.x < K) {
            blockA[threadIdx.y * BLOCKDIM + threadIdx.x] = A[r * K + t * BLOCKDIM + threadIdx.x]; // at row r, partition K into BLOCKDIM chunks (32 x K piece of A)
        } else {
            blockA[threadIdx.y * BLOCKDIM + threadIdx.x] = 0.0f; 
        }
        // blockB: get to a specific row after the existing loaded BLOCKDIM chunks. then get the column val in that row.
        if (c < N && t * BLOCKDIM + threadIdx.y < K) {
            blockB[threadIdx.y * BLOCKDIM + threadIdx.x] = B[c + (t * BLOCKDIM + threadIdx.y) * N]; // at column c, partition K into BLOCKDIM chunks (K x 32 piece of B)
        } else {
            blockB[threadIdx.y * BLOCKDIM + threadIdx.x] = 0.0f; 
        }
        __syncthreads();

        for (int k = 0; k < BLOCKDIM; k++) { // don't accumulate unwanted extra values into partial sum
                sum += blockA[threadIdx.y * BLOCKDIM + k] * blockB[k * BLOCKDIM + threadIdx.x];
        }

        __syncthreads();
    }
    if (r < M && c < N) { // each thread responsible for one entry in C. to do so, must calculate partial dot product in chunks of BLOCKDIM along K.
        C[r * N + c] = alpha * sum + beta * C[r * N + c];
    }
}

// -------------------------------------------------------------------------------------
// Kernel 4 implementation

template <const int BM, const int BN, const int BK, const int TM>
__global__ void 
__launch_bounds__((BM * BN) / TM, 1)
sgemm_1D_thread_tiling(int M, int N, int K, float alpha, const float *A, 
                      const float *B, float beta, float *C) {
    __shared__ float blockA[BM * BK];
    __shared__ float blockB[BK * BN];

    // TODO (Part 1.4): Implement!
    int global_tile_row = blockIdx.y * BM; // starting row of tile in C
    int global_tile_col = blockIdx.x * BN; // starting col of tile in C

    // thread block computes BM x BN tile of C. thread computes TM entries down a column of C
    int col_in_tile = threadIdx.x % BN;
    int row_in_tile = (threadIdx.x / BN) * TM; //starting row in tile

    float sum[TM] = {0.0f}; // init all elem to 0.0f

    const int num_threads = (BM * BN) / TM;

    for (int t=0; t < ceil((float)K / (float)BK); t++) {
        // load A and B into shared mem. each thread loads (BM * BK)/(num_threads) entries for A
        for (int idx = threadIdx.x; idx < BM * BK; idx += num_threads) {
            int a_row = idx / BK;
            int a_col = idx % BK;
            // same logic as prev kernel + also incorporate which row in tile we are at
            // since we are loading more than 1 entry
            if (global_tile_row + a_row < M && t * BK + a_col < K) {
                blockA[idx] = A[(global_tile_row + a_row) * K + t * BK + a_col];
            } else {
                blockA[idx] = 0.0f; 
            }
        }
        for (int idx = threadIdx.x; idx < BK * BN; idx += num_threads) {
            int b_row = idx / BN;
            int b_col = idx % BN;
            if (global_tile_col + b_col < N && t * BK + b_row < K) {
                blockB[idx] = B[global_tile_col + b_col + (t * BK + b_row) * N];
            } else {
                blockB[idx] = 0.0f; 
            }
        }

        __syncthreads();

        // compute partial dot product -> each thread computes TM entries down column of C
        for (int k = 0; k < BK; k++) {
            float b_val = blockB[col_in_tile + k * BN];

            for (int i = 0; i < TM; i++) {
                float a_val = blockA[(row_in_tile + i) * BK + k];
                sum[i] += a_val * b_val;
            }
        }

        __syncthreads();
    }

    for (int i = 0; i < TM; i++) { 
        int r = global_tile_row + row_in_tile + i;
        int c = global_tile_col + col_in_tile;
        if (r < M && c < N) {
            C[r * N + c] = alpha * sum[i] + beta * C[r * N + c];
        }
    }
}

// -------------------------------------------------------------------------------------
// Kernel 5 implementation

template <const int BM, const int BN, const int BK, const int TM, const int TN>
__global__ void 
__launch_bounds__((BM * BN) / (TM * TN), 1)
sgemm_2D_thread_tiling(int M, int N, int K, float alpha, const float *A,
                      const float *B, float beta, float *C) {
    __shared__ float blockA[BM * BK];
    __shared__ float blockB[BK * BN];

    // TODO (Part 1.5): Implement!
    int global_tile_row = blockIdx.y * BM; // starting row of tile in C
    int global_tile_col = blockIdx.x * BN; // starting col of tile in C

    // thread block computes BM x BN tile of C. thread computes TM x TN entries of C
    // note: (BM / TM) threads in row and (BN / TN) threads in col
    // thread col group -> threadIdx.x % (BN / TN)
    int col_in_tile = (threadIdx.x % (BN / TN)) * TN;
    // thread row group -> threadIdx.x / (BN / TN)
    int row_in_tile = (threadIdx.x / (BN / TN)) * TM; //starting row in tile

    float sum[TM * TN] = {0.0f}; // init all elem to 0.0f

    const int num_threads = (BM * BN) / (TM * TN);

    for (int t=0; t < ceil((float)K / (float)BK); t++) {
        // load A and B into shared mem. each thread loads (BM * BK)/TM entries for A
        for (int idx = threadIdx.x; idx < BM * BK; idx += num_threads) {
            int a_row = idx / BK;
            int a_col = idx % BK;
            // same logic as prev kernel + also incorporate which row in tile we are at
            // since we are loading more than 1 entry
            if (global_tile_row + a_row < M && t * BK + a_col < K) {
                blockA[idx] = A[(global_tile_row + a_row) * K + t * BK + a_col];
            } else {
                blockA[idx] = 0.0f; 
            }
        }
        for (int idx = threadIdx.x; idx < BK * BN; idx += num_threads) {
            int b_row = idx / BN;
            int b_col = idx % BN;
            if (global_tile_col + b_col < N && t * BK + b_row < K) {
                blockB[idx] = B[global_tile_col + b_col + (t * BK + b_row) * N];
            } else {
                blockB[idx] = 0.0f; 
            }
        }

        __syncthreads();

        // compute partial dot product -> each thread computes TM x TN entries of C
        for (int k = 0; k < BK; k++) {
            for (int i = 0; i < TM; i++) {
                float a_val = blockA[(row_in_tile + i) * BK + k];

                for (int j = 0; j < TN; j++) {
                    float b_val = blockB[(col_in_tile + j) + k * BN];
                    sum[i * TN + j] += a_val * b_val;
                }
            }
        }

        __syncthreads();
    }

    for (int i = 0; i < TM; i++) {
        for (int j = 0; j < TN; j++) {
            int r = global_tile_row + row_in_tile + i;
            int c = global_tile_col + col_in_tile + j;
            if (r < M && c < N) {
                C[r * N + c] = alpha * sum[i * TN + j] + beta * C[r * N + c];
            }
        }
    }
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
        dim3 blk_in_grid(ceil((float)N / (float)BN), ceil((float)M / (float)BM)); // each block computes BM x BN tile of C
        dim3 thr_per_blk((BM * BN) / TM); // 1D

        sgemm_1D_thread_tiling<BM, BN, BK, TM><<<blk_in_grid, thr_per_blk>>>(M, N, K, alpha, d_A, d_B, beta, d_C);
    } else if(kernel_num == 5) {
        const uint BM = 128;
        const uint BN = 128;
        const uint BK = 8;
        const uint TM = 8;
        const uint TN = 8;

        // TODO (Part 1.5): Set execution configuration parameters
        dim3 blk_in_grid(ceil((float)N / (float)BN), ceil((float)M / (float)BM)); // each block computes BM x BN tile of C
        dim3 thr_per_blk((BM * BN) / (TM * TN)); // linear indexing

        sgemm_2D_thread_tiling<BM, BN, BK, TM, TN><<<blk_in_grid, thr_per_blk>>>(M, N, K, alpha, d_A, d_B, beta, d_C);
    } else {
        fprintf(stderr, "Error: %lu is not a valid kernel number.\n", kernel_num);
        exit(1);
    }
}

#endif // KERNELS