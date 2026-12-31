// Offline cuBLASLt search for the repeated H3 denoising shapes. This
// diagnostic deliberately runs outside the inference path so a short
// render never pays for experiments or retains their scratch space.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>

using B = __nv_bfloat16;
#define CHECK(call) do { auto status = (call); if (status != 0) { \
    fprintf(stderr, "%s failed (%d)\n", #call, int(status)); exit(1); } } while (0)

__global__ void fill(B *x, int size, unsigned seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        unsigned value = i * 2654435761u + seed;
        value = (value ^ (value >> 13)) * 16807;
        x[i] = B(float(int(value)) / 2147483648.f);
    }
}

__global__ void compare(const B *a, const B *b, int size, int *mismatch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool changed = i < size && __bfloat16_as_ushort(a[i]) != __bfloat16_as_ushort(b[i]);
    int count = __syncthreads_count(changed);
    if (threadIdx.x == 0 && count) atomicAdd(mismatch, count);
}

struct Shape { int rows, outputs, inputs; };

static void search(cublasHandle_t blas, cublasLtHandle_t lt, Shape shape) {
    const int m = shape.rows, n = shape.outputs, k = shape.inputs;
    B *x, *w, *reference, *candidate;
    int *mismatch;
    void *workspace;
    constexpr size_t limit = 32 << 20;
    CHECK(cudaMalloc(&x, m*k*sizeof(B)));
    CHECK(cudaMalloc(&w, n*k*sizeof(B)));
    CHECK(cudaMalloc(&reference, m*n*sizeof(B)));
    CHECK(cudaMalloc(&candidate, m*n*sizeof(B)));
    CHECK(cudaMalloc(&mismatch, sizeof(int)));
    CHECK(cudaMalloc(&workspace, limit));
    fill<<<(m*k+255)/256,256>>>(x, m*k, 42);
    fill<<<(n*k+255)/256,256>>>(w, n*k, 91);

    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t weights, input, output;
    cublasLtMatmulPreference_t pref;
    CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t trans = CUBLAS_OP_T;
    CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
    CHECK(cublasLtMatrixLayoutCreate(&weights, CUDA_R_16BF, k, n, k));
    CHECK(cublasLtMatrixLayoutCreate(&input, CUDA_R_16BF, k, m, k));
    CHECK(cublasLtMatrixLayoutCreate(&output, CUDA_R_16BF, n, m, n));
    CHECK(cublasLtMatmulPreferenceCreate(&pref));
    CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                              &limit, sizeof(limit)));
    cublasLtMatmulHeuristicResult_t algorithms[32];
    int available = 0;
    CHECK(cublasLtMatmulAlgoGetHeuristic(lt, op, weights, input, output, output,
                                        pref, 32, algorithms, &available));

    const float one = 1, zero = 0;
    auto run = [&](int i) {
        if (i < 0) {
            return cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &one,
                w, CUDA_R_16BF, k, x, CUDA_R_16BF, k, &zero, reference, CUDA_R_16BF, n,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        }
        return cublasLtMatmul(lt, op, &one, w, weights, x, input, &zero,
            candidate, output, candidate, output, &algorithms[i].algo, workspace, limit, nullptr);
    };
    cudaEvent_t start, finish;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&finish));
    auto measure = [&](int i) {
        CHECK(cudaEventRecord(start));
        CHECK(run(i));
        CHECK(cudaEventRecord(finish));
        CHECK(cudaEventSynchronize(finish));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, finish));
        return ms;
    };
    for (int i = 0; i < 6; ++i) CHECK(run(-1));
    float best = 1.f;
    int winner = -1;
    for (int i = 0; i < available; ++i) {
        auto &algo = algorithms[i];
        if (algo.state != CUBLAS_STATUS_SUCCESS || run(i) != CUBLAS_STATUS_SUCCESS) continue;
        std::array<float, 7> base, trial;
        for (int j = 0; j < 7; ++j) {
            // Alternate launch order to reduce clock and temperature bias.
            if (j % 2) trial[j] = measure(i);
            base[j] = measure(-1);
            if (!(j % 2)) trial[j] = measure(i);
        }
        std::sort(base.begin(), base.end());
        std::sort(trial.begin(), trial.end());
        CHECK(cudaMemset(mismatch, 0, sizeof(int)));
        compare<<<(m*n+255)/256,256>>>(reference, candidate, m*n, mismatch);
        int changed;
        CHECK(cudaMemcpy(&changed, mismatch, sizeof(int), cudaMemcpyDeviceToHost));
        int id, tile, split;
        auto field = [&](cublasLtMatmulAlgoConfigAttributes_t attr, int &value) {
            CHECK(cublasLtMatmulAlgoConfigGetAttribute(&algo.algo, attr, &value, sizeof(int), nullptr));
        };
        field(CUBLASLT_ALGO_CONFIG_ID, id);
        field(CUBLASLT_ALGO_CONFIG_TILE_ID, tile);
        field(CUBLASLT_ALGO_CONFIG_SPLITK_NUM, split);
        printf("%d,%d,%d,%d,%d,%d,%d,%zu,%.5f,%.5f,%d\n",
               m, n, k, i, id, tile, split, algo.workspaceSize, base[3], trial[3], changed);
        if (!changed && trial[3] / base[3] < best) {
            best = trial[3] / base[3];
            winner = i;
        }
    }
    fprintf(stderr, "%d x %d x %d   best matching index %d   time ratio %.3f\n", m,n,k,winner,best);
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(finish));
    CHECK(cublasLtMatmulPreferenceDestroy(pref));
    CHECK(cublasLtMatrixLayoutDestroy(output));
    CHECK(cublasLtMatrixLayoutDestroy(input));
    CHECK(cublasLtMatrixLayoutDestroy(weights));
    CHECK(cublasLtMatmulDescDestroy(op));
    CHECK(cudaFree(workspace));
    CHECK(cudaFree(mismatch));
    CHECK(cudaFree(candidate));
    CHECK(cudaFree(reference));
    CHECK(cudaFree(w));
    CHECK(cudaFree(x));
}

int main() {
    cublasHandle_t blas;
    cublasLtHandle_t lt;
    CHECK(cublasCreate(&blas));
    CHECK(cublasLtCreate(&lt));
    puts("rows,outputs,inputs,index,algorithm,tile,split_k,workspace_bytes,default_ms,lt_ms,changed_words");
    // 15,500 joint tokens. Q/K/V share a shape. FFN has two row tiles.
    const Shape shapes[] = {{15500,7168,5376}, {15500,5376,7168},
                        {8192,28672,5376}, {7308,28672,5376},
                        {8192,5376,14336}, {7308,5376,14336},
                        {15500,128,5376}, {8192,128,14336}};
    for (Shape shape : shapes) {
        search(blas, lt, shape);
    }
    CHECK(cublasLtDestroy(lt));
    CHECK(cublasDestroy(blas));
}
