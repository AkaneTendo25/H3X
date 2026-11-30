// SPDX-License-Identifier: Apache-2.0
#include <cublasLt.h>
#include <cuda_runtime_api.h>
#include <cstddef>
#include <string>
#include "xla/ffi/api/ffi.h"

static int project(const void* x, const void* weight, const void* bias,
                   int rows, int output_width, int input_width, void* output,
                   void* workspace, cudaStream_t stream, cudaDataType_t dtype) {
    cublasLtHandle_t handle{};
    cublasLtMatmulDesc_t operation{};
    cublasLtMatmulPreference_t preference{};
    cublasLtMatrixLayout_t a{}, b{}, out{};
    const size_t workspace_size = bias ? (1UL << 20) : (32UL << 20);
    auto execute = [&]() -> int {
#define CHECK(call) do { const int result = (call); if (result) return result; } while (false)
        CHECK(cublasLtCreate(&handle));
        CHECK(cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        const cublasOperation_t transpose = CUBLAS_OP_T;
        const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
        CHECK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)));
        if (bias) {
        CHECK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
        CHECK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
        }
        CHECK(cublasLtMatrixLayoutCreate(&a, dtype, input_width, output_width, input_width));
        CHECK(cublasLtMatrixLayoutCreate(&b, dtype, input_width, rows, input_width));
        CHECK(cublasLtMatrixLayoutCreate(&out, dtype, output_width, rows, output_width));
        CHECK(cublasLtMatmulPreferenceCreate(&preference));
        CHECK(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size)));
        cublasLtMatmulHeuristicResult_t candidate{};
        int count{};
        CHECK(cublasLtMatmulAlgoGetHeuristic(handle, operation, a, b, out, out, preference, 1, &candidate, &count));
        if (count != 1) return -1;
        const float alpha=1.0f, beta=0.0f;
        CHECK(cublasLtMatmul(handle, operation, &alpha, weight, a, x, b, &beta, output, out, output, out,
                             &candidate.algo, workspace, workspace_size, stream));
        return 0;
#undef CHECK
    };
    const int result=execute();
    if (out) cublasLtMatrixLayoutDestroy(out);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (preference) cublasLtMatmulPreferenceDestroy(preference);
    if (operation) cublasLtMatmulDescDestroy(operation);
    if (handle) cublasLtDestroy(handle);
    return result;
}
namespace ffi = xla::ffi;
template<ffi::DataType Type, cudaDataType_t CudaType>
static ffi::Error ProjectFfi(cudaStream_t stream,
    ffi::BufferR2<Type> x, ffi::BufferR2<Type> weight, ffi::BufferR1<Type> bias,
    ffi::ResultBufferR2<Type> out, ffi::ResultBufferR1<ffi::U8> workspace) {
    const auto rows = x.dimensions()[0];
    const auto k = x.dimensions()[1];
    const auto n = weight.dimensions()[0];
    if (k != weight.dimensions()[1] || (bias.dimensions()[0] != 0 && n != bias.dimensions()[0]) ||
        rows != out->dimensions()[0] || n != out->dimensions()[1] ||
        workspace->dimensions()[0] != (bias.dimensions()[0] ? (1 << 20) : (32 << 20))) {
        return ffi::Error::InvalidArgument("Invalid projection shape");
    }
    const int status = project(x.untyped_data(), weight.untyped_data(), bias.dimensions()[0] ? bias.untyped_data() : nullptr,
        rows, n, k, out->untyped_data(), workspace->untyped_data(), stream, CudaType);
    if (status != 0) return ffi::Error::Internal("cuBLASLt projection failed: " + std::to_string(status));
    return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(H3XProjectF32, (ProjectFfi<ffi::F32, CUDA_R_32F>),
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
    .Arg<ffi::BufferR2<ffi::F32>>().Arg<ffi::BufferR2<ffi::F32>>().Arg<ffi::BufferR1<ffi::F32>>()
    .Ret<ffi::BufferR2<ffi::F32>>().Ret<ffi::BufferR1<ffi::U8>>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(H3XProjectBF16, (ProjectFfi<ffi::BF16, CUDA_R_16BF>),
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
    .Arg<ffi::BufferR2<ffi::BF16>>().Arg<ffi::BufferR2<ffi::BF16>>().Arg<ffi::BufferR1<ffi::BF16>>()
    .Ret<ffi::BufferR2<ffi::BF16>>().Ret<ffi::BufferR1<ffi::U8>>());
