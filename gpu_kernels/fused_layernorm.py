import torch
import triton
import triton.language as tl

"""
"""
@triton.jit
def layernorm_kernel(
    X_ptr,
    W_ptr,
    B_ptr,
    Y_ptr,
    stride_xm,
    stride_ym,
    N,
    eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) # this kernel loads the full row into one block, which is simple and fast, but not necessarily numerically identical to PyTorch's path
    cols = tl.arange(0, BLOCK)

    x_ptrs = X_ptr + row * stride_xm + cols
    mask = cols < N

    x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / N # The reduction order in Triton differs from PyTorch's internal impl, so variance can differ slightly
    x_centered = x - mean
    var = tl.sum(x_centered * x_centered, axis=0) / N # same as the above comment on mean = ...
    inv_std = tl.rsqrt(var + eps)

    w = tl.load(W_ptr + cols, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(B_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    y = x_centered * inv_std
    y = y * w + b

    y_ptrs = Y_ptr + row * stride_ym + cols
    tl.store(y_ptrs, y, mask=mask)


def fused_layernorm(x, weight, bias, eps=1e-5):
    assert x.is_cuda
    assert weight.is_cuda
    assert bias.is_cuda

    M, N = x.shape
    y = torch.empty_like(x)

    BLOCK = triton.next_power_of_2(N)
    BLOCK = min(BLOCK, 1024)

    grid = (M,)

    layernorm_kernel[grid](
        x,
        weight,
        bias,
        y,
        x.stride(0),
        y.stride(0),
        N,
        eps,
        BLOCK=BLOCK,
    )

    return y
