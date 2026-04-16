# Mini LLM Inference Engine with Continuous Batching and Paged KV Cache

## Architecture Diagram

            Client Requests
                  │
                  ▼
      Request Waiting Queue
                  │
                  ▼
               Scheduler
            (continuous batching)
                  │
                  ▼
            Inference Engine
          ┌─────────────────────┐
          │ Prefill Phase       │
          │ (prompt processing) │
          └─────────────────────┘
                  │
                  ▼
          ┌─────────────────────┐
          │ Decode Phase        │
          │ (token generation)  │
          └─────────────────────┘
                  │
                  ▼
                KV Cache
         (paged KV blocks + block tables)
                  │
                  ▼
              GPU / Model


## Key Design Ideas
* continuous token-level batching
* request queue and active batch management
* prefill vs decode split
* paged KV cache with fixed-size KV blocks
* block allocation and freeing on request completion
* no torch.cat() on every decode step
* each request has its own logical KV cache state
* physical KV memory is managed via shared fixed-size blocks


## How to Run
python simulation.py

## Example Metrics
* average batch size
* total generated tokens
* tokens/sec
* minimum free KV blocks

