# LLM Inference Profiler and Bottleneck Analyzer

A lightweight profiler for a custom LLM inference engine that analyzes:
* decode-step latency
* batching behavior
* KV-cache memory usage
* request completion dynamics

The profiler reveals:
* whether batching remains full during decode
* whether KV memory is becoming constrained
* whether latency spikes occur at certain decode steps

                  Inference Runtime
                          │
                          ▼
                    Profiler Layer
                          │
                          ▼
             ┌─────────────────────────┐
             │ Metrics Collection      │
             │                         │
             │ • Prefill latency       │
             │ • Decode step latency   │
             │ • Batch size timeline   │
             │ • KV free block usage   │
             │ • Token throughput      │
             └─────────────────────────┘
                          │
                          ▼
                 Profiling Artifacts
           ┌──────────────┼──────────────┐
           ▼              ▼              ▼
       Summary        CSV Timeline       Plots
                       (step data)


Outputs
* timeline.csv         : per-step latency, batch size, KV free blocks
* latency_plot.png     : decode step latency over time
* batch_size_plot.png  : dynamic batching behavior over time
* free_blocks_plot.png : KV block pool pressure over time

