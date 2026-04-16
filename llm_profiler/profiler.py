import time
import math
import numpy as np
import csv

class InferenceProfiler:

    def __init__(self):
        self.prefill_time = 0.0
        self.decode_time = 0.0

        self.step_latencies = []
        self.batch_sizes = []
        self.free_blocks = []
        self.timeline = []

        self.generated_tokens = 0
        self.prefill_calls = 0
        self.decode_steps = 0

    def record_prefill(self, duration):
        self.prefill_time += duration
        self.prefill_calls += 1

    def record_decode_step(self, duration, batch_size, free_blocks):
        self.decode_time += duration
        self.decode_steps += 1

        self.step_latencies.append(duration)
        self.batch_sizes.append(batch_size)
        self.free_blocks.append(free_blocks)

        self.generated_tokens += batch_size

        self.timeline.append({
            "step": self.decode_steps,
            "latency_sec": duration,
            "batch_size": batch_size,
            "free_blocks": free_blocks,
            "tokens_generated": batch_size
        })

    def _percentile(self, values, p):
        if not values:
            return 0.0
        # vals = sorted(values)
        # idx = math.ceil((p / 100) * len(vals)) - 1
        # idx = max(0, min(idx, len(vals) - 1))
        # return vals[idx]
        arr = np.asarray(values, dtype=float)
        return float(np.percentile(arr, p, method="higher"))

    def export_csv(self, filepath):
        if not self.timeline:
            return

        fieldnames = [
            "step",
            "latency_sec",
            "batch_size",
            "free_blocks",
            "tokens_generated"
        ]

        with open(filepath, "w", newline="") as f:

            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames,
                extrasaction="ignore",
                restval=""
            )

            writer.writeheader()
            writer.writerows(self.timeline)

    def summary(self):

        total_time = self.prefill_time + self.decode_time

        avg_latency = sum(self.step_latencies) / len(self.step_latencies) if self.step_latencies else 0.0

        tokens_per_sec = self.generated_tokens / total_time if total_time > 0 else 0.0

        p50 = self._percentile(self.step_latencies, 50)
        p95 = self._percentile(self.step_latencies, 95)

        return {
            "prefill_calls": self.prefill_calls,
            "decode_steps": self.decode_steps,
            "total_generated_tokens": self.generated_tokens,
            "prefill_time_sec": round(self.prefill_time, 6),
            "decode_time_sec": round(self.decode_time, 6),
            "total_time_sec": round(total_time, 6),
            "avg_decode_step_latency_sec": round(avg_latency, 6),
            "p50_decode_step_latency_sec": round(p50, 6),
            "p95_decode_step_latency_sec": round(p95, 6),
            "tokens_per_sec": round(tokens_per_sec, 2),
            "avg_batch_size": round(sum(self.batch_sizes) / len(self.batch_sizes), 2) if self.batch_sizes else 0,
            "min_free_blocks": min(self.free_blocks) if self.free_blocks else None
        }

        def export_csv(self, filepath):
            with open(filepath, "w", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    filename=["step", "latency_sec", "batch_size", "free_blocks", "tokens_generated"]
                )
                writer.writeheader()
                writer.writerows(self.timeline)
    