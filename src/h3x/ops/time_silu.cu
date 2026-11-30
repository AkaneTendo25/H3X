// SPDX-License-Identifier: Apache-2.0
#include <cstddef>
#include <cuda_runtime.h>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using Tensor = ffi::Buffer<ffi::F32>;

__global__ void time_silu_kernel(const float* input, float* output, std::size_t count) {
    const auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const float value = input[index];
    output[index] = __fdiv_rn(value, 1.0f + expf(-value));
}

static ffi::Error TimeSilu(cudaStream_t stream, Tensor input, ffi::Result<Tensor> output) {
    const auto count = input.element_count();
    if (count != output->element_count()) return ffi::Error::InvalidArgument("SiLU size mismatch");
    if (count == 0) return ffi::Error::Success();
    time_silu_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
        input.typed_data(), output->typed_data(), count);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(H3XTimeSilu, TimeSilu,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<Tensor>().Ret<Tensor>());
