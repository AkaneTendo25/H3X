// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstddef>
#include <cuda_runtime_api.h>
#include "flash.h"
#include "flash_common.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using BF16 = ffi::BufferR4<ffi::BF16>;
using Lse = ffi::BufferR3<ffi::F32>;

// Supplied by FlashAttention-JAX's flash_common.cpp.
int num_splits_heuristic(int query_blocks, int available_ctas, int kv_blocks, int max_splits);

static ffi::Error Attention(cudaStream_t stream, BF16 q, BF16 k, BF16 v,
                            ffi::Result<BF16> out, ffi::Result<Lse> lse) {
    const auto shape = q.dimensions();
    const auto batch = shape[0], length = shape[1], heads = shape[2], width = shape[3];
    if (batch < 1 || length < 1 || heads < 1 || width != 128) {
        return ffi::Error::InvalidArgument("expected nonempty BF16 attention with head width 128");
    }
    for (int axis = 0; axis < 4; ++axis) {
        if (k.dimensions()[axis] != shape[axis] || v.dimensions()[axis] != shape[axis] ||
            out->dimensions()[axis] != shape[axis]) {
            return ffi::Error::InvalidArgument("Q, K, V and output shapes must match");
        }
    }
    const auto lse_shape = lse->dimensions();
    if (lse_shape[0] != batch || lse_shape[1] != heads || lse_shape[2] != length) {
        return ffi::Error::InvalidArgument("invalid log-sum-exp shape");
    }

    const auto kv_blocks = (length + 127) / 128;
    const auto rounded = kv_blocks * 128;
    flash::Flash_fwd_params params{};
    auto error = set_params_fprop(params, ffi::DataType::BF16, batch, length, length, rounded,
        rounded, heads, heads, width, width, q.untyped_data(), k.untyped_data(), v.untyped_data(),
        out->untyped_data(), nullptr, nullptr, nullptr, nullptr, lse->untyped_data(),
        0.0f, 1.0f / std::sqrt(static_cast<float>(width)), -1, -1);
    if (error.failure()) return error;

    int device, sm_count;
    auto status = cudaGetDevice(&device);
    if (status == cudaSuccess) {
        status = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
    }
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    params.num_splits = num_splits_heuristic(batch * heads * ((length + 63) / 64),
                                            2 * sm_count, kv_blocks, 128);
    if (params.num_splits <= 1) {
        flash::run_mha_fwd_<cutlass::bfloat16_t, 128, false>(params, stream);
        status = cudaGetLastError();
    } else {
        const std::size_t rows = static_cast<std::size_t>(params.num_splits) * batch * heads * length;
        void* workspace = nullptr;
        status = cudaMallocAsync(&workspace, rows * (width + 1) * sizeof(float), stream);
        if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
        params.oaccum_ptr = workspace;
        params.softmax_lseaccum_ptr = static_cast<float*>(workspace) + rows * width;
        flash::run_mha_fwd_splitkv_dispatch<cutlass::bfloat16_t, 128, false>(params, stream);
        status = cudaGetLastError();
        const auto release = cudaFreeAsync(workspace, stream);
        if (status == cudaSuccess) status = release;
    }
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(H3XFlash128, Attention,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<BF16>().Arg<BF16>().Arg<BF16>().Ret<BF16>().Ret<Lse>());
