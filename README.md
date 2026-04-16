     
# LLM System
          ┌───────────────────────────┐
          │      LLM Inference        │
          │        Engine             │
          │       (Project 1)         │
          └─────────────┬─────────────┘
                        │
                        ▼
          ┌───────────────────────────┐
          │   GPU Kernel Acceleration │
          │        (Project 2)        │
          └─────────────┬─────────────┘
                        │
                        ▼
          ┌───────────────────────────┐
          │     Runtime Profiling     │
          │        (Project 3)        │
          └───────────────────────────┘


This repository explores the architecture and performance optimization of
modern Large Language Model (LLM) infrastructure.

It contains three projects that correspond to key layers of the LLM systems stack:

1. **Inference Runtime**
2. **GPU Kernel Optimization**
3. **Runtime Profiling**

Together these components demonstrate how LLM systems execute, accelerate,
and analyze transformer workloads on GPU hardware.

