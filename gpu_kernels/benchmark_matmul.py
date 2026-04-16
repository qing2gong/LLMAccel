import torch
import time
from triton_matmul import fused_matmul


def torch_baseline(A, B, bias):
    return torch.nn.functional.gelu(A @ B + bias)


def benchmark(fn, A, B, bias, iters=100):

    torch.cuda.synchronize()
    start = time.time()

    for _ in range(iters):
        out = fn(A, B, bias)

    torch.cuda.synchronize()
    end = time.time()

    return out, (end - start) / iters


def main():

    device = "cuda"

    M = 1024
    K = 1024
    N = 1024

    A = torch.randn(M, K, device=device)
    B = torch.randn(K, N, device=device)
    bias = torch.randn(N, device=device)

    # warmup
    for _ in range(10):
        torch_baseline(A, B, bias)
        fused_matmul(A, B, bias)

    torch_out, torch_time = benchmark(torch_baseline, A, B, bias)
    triton_out, triton_time = benchmark(fused_matmul, A, B, bias)

    max_diff = (torch_out - triton_out).abs().max()
    print("max diff:", max_diff.item())

    print("Torch baseline:", torch_time)
    print("Triton fused:", triton_time)
    print("Speedup:", torch_time / triton_time)


if __name__ == "__main__":
    main()