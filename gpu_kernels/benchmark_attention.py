import time
import torch
from flash_attention import flash_attention


def torch_baseline(q, k, v):
    d = q.shape[-1]
    scores = (q @ k.T) / (d ** 0.5)
    probs = torch.softmax(scores, dim=-1)
    return probs @ v


def benchmark(fn, q, k, v, iters=100):
    torch.cuda.synchronize()
    start = time.time()

    for _ in range(iters):
        fn(q, k, v)

    torch.cuda.synchronize()
    end = time.time()

    return (end - start) / iters


def main():
    device = "cuda"

    SEQ_LEN = 512
    HEAD_DIM = 64

    q = torch.randn(SEQ_LEN, HEAD_DIM, device=device, dtype=torch.float32)
    k = torch.randn(SEQ_LEN, HEAD_DIM, device=device, dtype=torch.float32)
    v = torch.randn(SEQ_LEN, HEAD_DIM, device=device, dtype=torch.float32)

    # warmup
    for _ in range(10):
        torch_baseline(q, k, v)
        flash_attention(q, k, v)

    torch_out = torch_baseline(q, k, v)
    triton_out = flash_attention(q, k, v)

    max_diff = (torch_out - triton_out).abs().max().item()
    mean_diff = (torch_out - triton_out).abs().mean().item()

    torch_time = benchmark(torch_baseline, q, k, v)
    triton_time = benchmark(flash_attention, q, k, v)

    print(f"max diff: {max_diff}")
    print(f"mean diff: {mean_diff}")
    print(f"Torch baseline: {torch_time}")
    print(f"Triton flash-style: {triton_time}")
    print(f"Speedup: {torch_time / triton_time:.2f}x")


if __name__ == "__main__":
    main()