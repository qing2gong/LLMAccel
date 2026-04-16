import time


class MetricsTracker:
    def __init__(self):
        self.start_time = time.time()

        self.prefill_tokens = 0
        self.decode_tokens = 0

        self.prefill_calls = 0
        self.decode_steps = 0

        self.batch_sizes = []
        self.free_block_counts = []

    def record_prefill(self, prompt_len):
        # prompt_len includes the full prompt; if you want only the KV-filled part,
        # you can pass prompt_len - 1 instead.
        self.prefill_calls += 1
        self.prefill_tokens += prompt_len

    def record_decode_step(self, batch_size, free_blocks):
        self.decode_steps += 1
        self.decode_tokens += batch_size
        self.batch_sizes.append(batch_size)
        self.free_block_counts.append(free_blocks)

    def summary(self):
        elapsed = time.time() - self.start_time

        total_tokens = self.prefill_tokens + self.decode_tokens
        total_tps = total_tokens / elapsed if elapsed > 0 else 0.0
        decode_tps = self.decode_tokens / elapsed if elapsed > 0 else 0.0
        prefill_tps = self.prefill_tokens / elapsed if elapsed > 0 else 0.0

        return {
            "elapsed_sec": round(elapsed, 4),
            "prefill_calls": self.prefill_calls,
            "decode_steps": self.decode_steps,
            "prefill_tokens": self.prefill_tokens,
            "decode_tokens": self.decode_tokens,
            "total_tokens": total_tokens,
            "prefill_tokens_per_sec": round(prefill_tps, 2),
            "decode_tokens_per_sec": round(decode_tps, 2),
            "total_tokens_per_sec": round(total_tps, 2),
            "avg_batch_size": round(sum(self.batch_sizes) / len(self.batch_sizes), 2) if self.batch_sizes else 0.0,
            "min_free_blocks": min(self.free_block_counts) if self.free_block_counts else None
        }