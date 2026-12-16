// SPDX-License-Identifier: Apache-2.0
// NVRTC: q38_verify_graph prepends graph.cu (Q38_COMPACT=1) and fuse.cu,
// exposing their single-row reductions as inline device functions. Keep
// blockIdx.x, gridDim.x and blockDim.x identical to one-token decode.

extern "C" __global__ void verify_rates(const float* x, const unsigned char* a,
                                         const unsigned char* b, float* alpha, float* beta) {
    const int row = blockIdx.y;
    rates_q8(x + row * 5120, a, b, alpha + row * 24, beta + row * 24);
}

extern "C" __global__ void verify_best(const float* logits, int stride, int active,
                                        int offset, Best* partial) {
    // Stored stride includes padding; even non-finite padding must be ignored.
    const int row = blockIdx.y;
    q38_best(logits + row * stride, active, offset, partial + row * gridDim.x);
}

extern "C" __global__ void verify_finish(const Best* partial, const uint2* state,
                                          int tiles, unsigned* result) {
    const int row = blockIdx.x;
    q38_finish(partial + row * blockDim.x, state, tiles, result + row * 3);
}
