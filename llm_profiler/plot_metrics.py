import csv
import matplotlib.pyplot as plt


def load_timeline(csv_path):
    steps = []
    latencies = []
    batch_sizes = []
    free_blocks = []

    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            steps.append(int(row["step"]))
            latencies.append(float(row["latency_sec"]))
            batch_sizes.append(int(row["batch_size"]))
            free_blocks.append(int(row["free_blocks"]))

    return steps, latencies, batch_sizes, free_blocks


def plot_metrics(csv_path):
    steps, latencies, batch_sizes, free_blocks = load_timeline(csv_path)

    plt.figure()
    plt.plot(steps, latencies)
    plt.xlabel("Decode Step")
    plt.ylabel("Latency (sec)")
    plt.title("Decode Step Latency")
    plt.tight_layout()
    plt.savefig("latency_plot.png")
    plt.close()

    plt.figure()
    plt.plot(steps, batch_sizes)
    plt.xlabel("Decode Step")
    plt.ylabel("Batch Size")
    plt.title("Batch Size Over Time")
    plt.tight_layout()
    plt.savefig("batch_size_plot.png")
    plt.close()

    plt.figure()
    plt.plot(steps, free_blocks)
    plt.xlabel("Decode Step")
    plt.ylabel("Free KV Blocks")
    plt.title("KV Free Blocks Over Time")
    plt.tight_layout()
    plt.savefig("free_blocks_plot.png")
    plt.close()
    