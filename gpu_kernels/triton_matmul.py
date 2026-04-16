# Fused Matmul + Bias + GELU using Triton
import torch
import triton
import triton.language as tl


# -----------------------------
# GELU function
# -----------------------------
@triton.jit
def gelu(x):
    return 0.5 * x * (1 + tl.extra.cuda.libdevice.tanh(0.79788456 * (x + 0.044715 * x * x * x)))


# -----------------------------
# Fused Matmul + Bias + GELU
# -----------------------------
@triton.jit
def fused_matmul_bias_gelu(
    A_ptr, B_ptr, bias_ptr, C_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK: tl.constexpr
):
    '''
    C matrix

    |----BLOCK----|----BLOCK----|
    |   tile 00   |   tile 01   |
    |-------------|-------------|
    |   tile 10   |   tile 11   |

    '''
    # which tile, within ooutput matrix C, this kernel computes
    pid_m = tl.program_id(0) # tile_row
    pid_n = tl.program_id(1) # tile col

    offs_m = pid_m * BLOCK + tl.arange(0, BLOCK) # row offsets of the tile of C 
    offs_n = pid_n * BLOCK + tl.arange(0, BLOCK) # column offsets of the tile of C
    offs_k = tl.arange(0, BLOCK)

    A_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak # BLOCK x BlOCK pointer matrix, a tile of A
    B_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn # 

    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32) # partial output tile

    # process K dimension in chunks
    for k in range(0, K, BLOCK):
        a = tl.load(A_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] + k < K), other=0.0)
        b = tl.load(B_ptrs, mask=(offs_k[:, None] + k < K) & (offs_n[None, :] < N), other=0.0)

        acc += tl.dot(a, b)

        A_ptrs += BLOCK * stride_ak
        B_ptrs += BLOCK * stride_bk

    bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0) # shpae N, each output row shares the same bias.

    acc += bias[None, :] # bias[None, :].shape = (1, BLOCK), acc.shape (BLOCK BLOCK). bias's Broadcasting rule: (1, BLOCK) => (BLOCK, BLOCK) repeating rows

    acc = gelu(acc)

    C_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn

    tl.store(C_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


# -----------------------------
# Python wrapper
# -----------------------------
def fused_matmul(A, B, bias):
    M, K = A.shape
    K, N = B.shape

    C = torch.empty((M, N), device=A.device, dtype=A.dtype)

    BLOCK = 32

    grid = (triton.cdiv(M, BLOCK), triton.cdiv(N, BLOCK))

    fused_matmul_bias_gelu[grid](
        A, B, bias, C,
        M, N, K,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(1),
        C.stride(0), C.stride(1),
        BLOCK=BLOCK
    )

    return C