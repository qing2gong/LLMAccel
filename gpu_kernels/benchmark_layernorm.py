import time
import torch
from fused_layernorm import fused_layernorm


def torch_baseline(x, weight, bias, eps=1e-5):
    return torch.nn.functional.layer_norm(
        x,
        normalized_shape=(x.shape[1],),
        weight=weight,
        bias=bias,
        eps=eps,
    )


def benchmark(fn, x, weight, bias, iters=100):
    torch.cuda.synchronize()
    start = time.time()

    for _ in range(iters):
        fn(x, weight, bias)

    torch.cuda.synchronize()
    end = time.time()

    return (end - start) / iters


def main():
    device = "cuda"

    M = 4096
    N = 768

    x = torch.randn(M, N, device=device, dtype=torch.float32)
    weight = torch.randn(N, device=device, dtype=torch.float32)
    bias = torch.randn(N, device=device, dtype=torch.float32)

    # warmup
    for _ in range(10):
        torch_baseline(x, weight, bias)
        fused_layernorm(x, weight, bias)

    torch_out = torch_baseline(x, weight, bias)
    triton_out = fused_layernorm(x, weight, bias)

    max_diff = (torch_out - triton_out).abs().max().item()
    mean_diff = (torch_out - triton_out).abs().mean().item()

    # if torch out values are, say, around 10-100, then 0.02 max error is tiny in relative terms.
    rel_diff = (torch_out - triton_out).abs() / (torch_out.abs() + 1e-6)
    print("max rel diff:", rel_diff.max().item())
    print("mean rel diff:", rel_diff.mean().item())

    torch_time = benchmark(torch_baseline, x, weight, bias)
    triton_time = benchmark(fused_layernorm, x, weight, bias)

    # print("max diff:", max_diff)
    # print("mean diff:", mean_diff)
    # print("Torch baseline:", torch_time)
    # print("Triton fused:", triton_time)
    # print("Speedup:", torch_time / triton_time)

    print(f"max diff: {max_diff}")
    print(f"mean diff: {mean_diff}")
    print(f"Torch baseline: {torch_time}")
    print(f"Triton fused: {triton_time}")
    print(f"Speedup: {torch_time / triton_time:.2f}x")


if __name__ == "__main__":
    main()
