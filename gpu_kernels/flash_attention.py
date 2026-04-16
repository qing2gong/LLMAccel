import torch
import triton
import triton.language as tl


@triton.jit
def flash_attention_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    stride_qm, stride_qk,
    stride_km, stride_kk,
    stride_vm, stride_vk,
    stride_om, stride_ok,
    SEQ_LEN, HEAD_DIM,
    scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = Q_ptr + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    q = tl.load(
        q_ptrs,
        mask=(offs_m[:, None] < SEQ_LEN) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    )

    # Running output and normalization terms
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)

    for start_n in range(0, SEQ_LEN, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k_ptrs = K_ptr + offs_n[:, None] * stride_km + offs_d[None, :] * stride_kk
        v_ptrs = V_ptr + offs_n[:, None] * stride_vm + offs_d[None, :] * stride_vk

        k = tl.load(
            k_ptrs,
            mask=(offs_n[:, None] < SEQ_LEN) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )
        v = tl.load(
            v_ptrs,
            mask=(offs_n[:, None] < SEQ_LEN) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        # [BLOCK_M, BLOCK_N]
        qk = tl.dot(q, tl.trans(k)) * scale

        # Numerically stable online softmax
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])

        alpha = tl.exp(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)

        m_i = m_ij

    acc = acc / l_i[:, None]

    o_ptrs = O_ptr + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok
    tl.store(
        o_ptrs,
        acc,
        mask=(offs_m[:, None] < SEQ_LEN) & (offs_d[None, :] < HEAD_DIM),
    )


def flash_attention(q, k, v):
    """
    q, k, v: [seq_len, head_dim]
    """
    assert q.is_cuda and k.is_cuda and v.is_cuda
    assert q.shape == k.shape == v.shape

    seq_len, head_dim = q.shape
    out = torch.empty_like(q)

    BLOCK_M = 32
    BLOCK_N = 32
    scale = 1.0 / (head_dim ** 0.5)

    grid = (triton.cdiv(seq_len, BLOCK_M),)

    flash_attention_kernel[grid](
        q, k, v, out,
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1),
        v.stride(0), v.stride(1),
        out.stride(0), out.stride(1),
        seq_len, head_dim,
        scale,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
    )

    return out
    