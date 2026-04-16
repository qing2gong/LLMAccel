import torch
import random

from request import Request
from scheduler import Scheduler
from engine import InferenceEngine
from kv_block_manager import KVBlockManager
from paged_kv_cache import PagedKVCache
from dummy_model import DummyModel
from metrics import MetricsTracker


def print_request_state(req):
    print(f"Request {req.name}:")
    print(f"  tokens      = {req.tokens}")
    print(f"  generated   = {req.generated}")
    print(f"  seq_len     = {req.kv_cache.seq_len}")
    print(f"  block_table = {req.kv_cache.get_block_tables()}")


if __name__ == "__main__":
    torch.manual_seed(0)
    random.seed(0)

    num_layers = 2
    num_heads = 2
    head_dim = 4
    block_size = 4
    max_blocks = 20
    eos_token = 9

    block_manager = KVBlockManager(
        num_layers=num_layers,
        num_heads=num_heads,
        head_dim=head_dim,
        block_size=block_size,
        max_blocks=max_blocks,
    )

    model = DummyModel(
        num_layers=num_layers,
        vocab_size=10,
        num_heads=num_heads,
        head_dim=head_dim,
    )

    scheduler = Scheduler(max_batch_size=3)
    engine = InferenceEngine(model=model, eos_token=eos_token)
    metrics = MetricsTracker()

    requests = [
        Request(tokens=[0, 1], kv_cache=PagedKVCache(block_manager), name="A", max_new_tokens=5),
        Request(tokens=[1, 2], kv_cache=PagedKVCache(block_manager), name="B", max_new_tokens=4),
        Request(tokens=[2, 3], kv_cache=PagedKVCache(block_manager), name="C", max_new_tokens=6),
        Request(tokens=[3, 4], kv_cache=PagedKVCache(block_manager), name="D", max_new_tokens=3),
    ]

    for req in requests:
        scheduler.add_request(req)

    step_id = 0

    while scheduler.active_requests or scheduler.waiting_queue:
        step_id += 1
        print(f"\n=== Step {step_id} ===")

        scheduler.admit_requests()
        print("Active batch:", [req.name for req in scheduler.active_requests])

        for req in scheduler.active_requests:
            if not req.prefilled:
                engine.prefill(req, metrics)
                
        finished_now = engine.decode_step(
                           scheduler.active_requests,
                           free_blocks=block_manager.debug_free_block_count(),
                           metrics=metrics)

        for req in scheduler.active_requests:
            print_request_state(req)

        finished_removed = scheduler.remove_finished()

        for req in finished_removed:
            print(f"\nRequest {req.name} finished. Freeing its blocks...")
            req.kv_cache.free()

        if step_id == 3:
            req_e = Request(
                tokens=[random.randint(0, 3), random.randint(0, 3)],
                kv_cache=PagedKVCache(block_manager),
                name="E",
                max_new_tokens=5)
    
            print(f"\nNew request arrived: {req_e.name}")
            scheduler.add_request(req_e)

        print("Waiting queue:", [req.name for req in scheduler.waiting_queue])
        print("Free KV blocks:", block_manager.debug_free_block_count())

    print("\n=== Metrics Summary ===")
    print(metrics.summary())
