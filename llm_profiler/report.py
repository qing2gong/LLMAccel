def print_report(summary, timeline=None):

    print("\n========== Inference Profiling Report ==========\n")

    for k, v in summary.items():
        print(f"{k:30s}: {v}")

    if timeline:
        print("\n---------- Step Timeline (first 10 steps) ----------\n")
        for row in timeline[:10]:
            print(
                f"step={row['step']:2d}  "
                f"latency={row['latency_sec']:.6f}s  "
                f"batch={row['batch_size']}  "
                f"free_blocks={row['free_blocks']}  "
                f"tokens={row['tokens_generated']}"
            )

    print("\n===============================================\n")