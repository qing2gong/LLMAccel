# Transformer Kernel Optimization

                Transformer Layer
                        │
                        ▼
                Kernel Opportunities
         ┌──────────────┼──────────────┐
         ▼              ▼              ▼
   Matmul + GELU    LayerNorm     Attention
         │              │              │
         ▼              ▼              ▼
  Fused Triton      Triton Kernel   Flash-style
     Kernel            Reduction     Attention
                                       Kernel
         │              │              │
         └──────────────┼──────────────┘
                        ▼
                     GPU SMs
                 (parallel tiles)


## Key ideas
* GPU execution
* kernel fusion
* tiling
* memory traffic
* transformer primitive acceleration

## CUDA Reduction Kernels:
    * parallel sum reduction
    * row-wise softmax reduction
**concepts demonstrated**:
        * shared memory
        * thread synchronization
        * tree reduction
        * numerical stability

## Triton Transformer Kernels
    * Triton fused matmul + bias + GELU
        * Compute-heavy
        * correct, slower than PyTorch, needs tuning

    * Triton fused layerNorm
        * memory bandwidth bound, reduction-heavy
        * correct, ~1.5x faster on tested shape

    * Triton simplified flash-style attention
        * A simplified FlashAttention-style Triton kernel
        * block-wise score computation
        * online softmax accumulation
        * prioritize algorithmic clarity over full production tuning
        * Correctness plausible, slower than PyTorch in first educational implementation

    * Future tuning
        * autotune Triton configs
        * test larger sequence lengths
        * add causal masking to flash attention
        * support batched multi-head attention
        * tune block sizes and warp counts
  

## Benchmark results
**Kernel 1:  Triton fused matmul + bias + GELU**
* kernel fusion
* tiling
* GPU memory traffic optimization
* transformer MLP acceleration

run 'python benchmark_matmul.py'

**Benchmark results**
----------------------
BLOCK=32 & 1024 x 1024
----------------------
Torch baseline: 0.0009056901931762695
Triton fused: 0.0017037749290466308
Speedup: 0.5315785422920034
----------------------
BLOCK=64 & 1024 x 1024
----------------------
max diff: 0.00052642822265625
Torch baseline: 0.0009063363075256347
Triton fused: 0.0011469078063964843
Speedup: 0.7902433852754819
----------------------
BLOCK=128 & 1024 x 1024, T4
----------------------   
OutOfResources: out of resource: shared memory, Required: 131072, Hardware limit: 65536
----------------------
BLOCK=64 & 2048 x 2048
----------------------
max diff: 0.0005922317504882812
Torch baseline: 0.005783102512359619
Triton fused: 0.008590068817138672
Speedup: 0.6732312203158757

Insights:
* PyTorch matmul is extremely optimized.
* The Triton version fused bias+GELU needs further tunning
    * increase BLOCK size
    * use autotuning @triton.autotune(...)
    * kernel launch overhead
    * coalesced loads, register usage, occupancy
    * how tl.dot() maps to hardware


**Kernel 2:  Triton fused layernorm**
* reduction pattern
* normalize per row
* load the full row into one block
* benchmark against PyTorch LayerNorm

Run 'python benchmark_layernorm.py'

Benchmark results
---------------------------------
max rel diff: 63.047237396240234
mean rel diff: 0.0006811072817072272
max diff: 0.01991558074951172
mean diff: 0.00013559925719164312
Torch baseline: 0.00017041921615600585
Triton fused: 0.0001101231575012207
Speedup: 1.55x

* Triton is faster: 0.11 ms vs 0.171 ms, speed up 1.55x
* mean diff is very small, suggesting the kernel is correct


**Kernel 3:  Triton fused layerNorm**
run 'python benchmark_attention.py'

Benchmark results
-------------------------------
SEQ_LEN=512 HEAD_DIM=64
max diff: 4.172325134277344e-07
mean diff: 2.4648700858165284e-08
Torch baseline: 8.619070053100586e-05
Triton flash-style: 0.00023633718490600586
Speedup: 0.36x, Triton is about 2.7x slower
--------------------------------
SEQ_LEN=1024 HEAD_DIM=64
max diff: 3.129243850708008e-07
mean diff: 2.4205551341083265e-08
Torch baseline: 0.0002481389045715332
Triton flash-style: 0.0006829047203063965
Speedup: 0.36x
--------------------------------
SEQ_LEN=2048 HEAD_DIM=64
max diff: 2.980232238769531e-07
mean diff: 2.3891328027048075e-08
Torch baseline: 0.0008269500732421875
Triton flash-style: 0.00196117639541626
Speedup: 0.42x
--------------------------------
SEQ_LEN=4096 HEAD_DIM=64
max diff: 3.3527612686157227e-07
mean diff: 2.2594363713324128e-08
Torch baseline: 0.0029625844955444335
Triton flash-style: 0.003744196891784668
Speedup: 0.79x



