import time
import torch
import random

import sys
import os

sys.path.append(os.path.abspath(".."))

from profiler import InferenceProfiler
from report import print_report
from plot_metrics import plot_metrics

# Import your Project 1 components
from llm_inference_engine.request import Request
from llm_inference_engine.scheduler import Scheduler
from llm_inference_engine.engine import InferenceEngine
from llm_inference_engine.kv_block_manager import KVBlockManager
from llm_inference_engine.paged_kv_cache import PagedKVCache
from llm_inference_engine.dummy_model import DummyModel


def run():

    torch.manual_seed(0)
    random.seed(0)

    profiler = InferenceProfiler()

    num_layers = 2
    num_heads = 2
    head_dim = 4
    block_size = 4
    max_blocks = 20

    eos_token = 9

    block_manager = KVBlockManager(
        num_layers,
        num_heads,
        head_dim,
        block_size,
        max_blocks
    )

    model = DummyModel(
        num_layers=num_layers,
        vocab_size=10,
        num_heads=num_heads,
        head_dim=head_dim
    )

    engine = InferenceEngine(model, eos_token)
    scheduler = Scheduler(max_batch_size=3)

    requests = [
        Request([0,1], PagedKVCache(block_manager), name="A", max_new_tokens=5),
        Request([1,2], PagedKVCache(block_manager), name="B", max_new_tokens=6),
        Request([2,3], PagedKVCache(block_manager), name="C", max_new_tokens=4),
        Request([3,4], PagedKVCache(block_manager), name="D", max_new_tokens=7),
    ]

    for r in requests:
        scheduler.add_request(r)

    step = 0

    while scheduler.active_requests or scheduler.waiting_queue:

        scheduler.admit_requests()

        # PREFILL timing
        for req in scheduler.active_requests:
            if not req.prefilled:
                start = time.time()
                engine.prefill(req)
                duration = time.time() - start
                profiler.record_prefill(duration)

        # DECODE timing
        start = time.time()

        finished = engine.decode_step(scheduler.active_requests)

        duration = time.time() - start

        profiler.record_decode_step(
            duration,
            batch_size=len(scheduler.active_requests),
            free_blocks=block_manager.debug_free_block_count()
        )

        scheduler.remove_finished()

        for req in finished:
            req.kv_cache.free()

        step += 1

        if step == 3:
            new_req = Request(
                [random.randint(0,3), random.randint(0,3)],
                PagedKVCache(block_manager),
                name="E",
                max_new_tokens=5
            )
            scheduler.add_request(new_req)

    summary = profiler.summary()
    print_report(summary, profiler.timeline)

    profiler.export_csv("timeline.csv")
    plot_metrics("timeline.csv")

    print("Saved timeline.csv")
    print("Saved latency_plot.png")
    print("Saved batch_size_plot.png")
    print("Saved free_blocks_plot.png")


if __name__ == "__main__":
    run()
